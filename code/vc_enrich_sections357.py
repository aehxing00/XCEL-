# -*- coding: utf-8 -*-
"""Unified Fast GPU Enrichment for Sections 3, 5 & 7 (~7-8 min on RTX 5090):
  - Module A (Section 3): 24-Drug / 6-Class Porcine Virtual-Cell Pharmacological Atlas
    (XenoSF-LoRA vs AdamW vs ZeroShot) + 24x24 class modularity + multi-dose scaling.
  - Module B (Section 5): Deep Mechanistic Dissection — online phi_A/phi_B/psi_B/mu_t
    dynamics, layer-wise Transformer LoRA Frobenius drift, and pathway-level conservation.
  - Module C (Section 7): Expanded Multi-Species Mammalian CREEDS Benchmark (10+ Mouse & Rat
    signatures across diverse drugs & tissues).
"""
import json
import math
import re
import sys
import time
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

BASE = Path('/root/autodl-tmp/preexp')
OUT_DIR = BASE / 'results/vc_cl_explore'
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BASE / 'tx1_stubs'))
sys.path.insert(0, str(BASE / 'scripts'))

spec = importlib.util.spec_from_file_location('tf51', str(BASE / 'scripts/51_train_pigdir.py'))
tf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tf)

spec2 = importlib.util.spec_from_file_location('a216', str(BASE / 'scripts/216_stage25_anchor_v2.py'))
a216 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(a216)

DEV = tf.DEV
BS = 20


def grp3_of(name: str) -> str:
    if 'chem_encoder' in name:
        return 'chem'
    return 'lora_A' if 'lora_A' in name else 'lora_B'


def main():
    t0_all = time.time()
    maps, sym2id, _ = a216.load_pig_maps()
    sym2id_up = {s.upper().strip(): i for s, i in sym2id.items()}
    all_syms = set(maps['log2FC_D.C'])
    anchor_A, eval_B = a216.half_split(all_syms)
    ranked_A = sorted(anchor_A, key=lambda s: -abs(maps['log2FC_D.C'].get(s, 0.0)))
    anchor_400 = set(ranked_A[:400])

    drug_mat, dmap = tf.build_drug_table()
    tf.DRUG_TABLE = (drug_mat, dmap)
    comp_rows = {}
    for k, v in dmap.items():
        comp, dd = k.rsplit('|', 1)
        comp_rows.setdefault(comp.strip(), []).append((float(dd), v))
    comp_max = {c: max(vs)[1] for c, vs in comp_rows.items()}
    comp_all = {c: sorted(v for _, v in vs) for c, vs in comp_rows.items()}
    comp_low = {c.lower(): c for c in comp_max}

    fp = np.asarray(drug_mat, dtype=np.float32)
    fp_norm = fp / (np.linalg.norm(fp, axis=1, keepdims=True) + 1e-8)
    hum_delta_np = tf.HUM_DELTA_S.detach().cpu().numpy()

    ck = sorted((BASE / 'results/cl').glob('*pigdir_lam1_s105*lora_final.pt'))[0]
    model, vocab, ccfg = tf.load_model_fp(drug_mat, lora_r=8)
    base_lora_sd = torch.load(ck, weights_only=True)
    tf.load_lora_into(model, base_lora_sd)
    model.to(DEV)
    collate = tf.make_train_collator(vocab)
    VV = len(vocab) if hasattr(vocab, '__len__') else 62720

    vocab_up = {}
    if hasattr(vocab, 'get_stoi'):
        for g, idx in vocab.get_stoi().items():
            vocab_up[str(g).upper().strip()] = int(idx)
    elif isinstance(vocab, dict):
        for g, idx in vocab.items():
            vocab_up[str(g).upper().strip()] = int(idx)
    vocab_up.update(sym2id_up)

    teacher, _, _ = tf.load_model_fp(drug_mat, lora_r=8)
    tf.load_lora_into(teacher, base_lora_sd)
    teacher.to(DEV).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    pb_ds, _ = tf.ds_from_h5ad(str(BASE / 'data/cl/e18_pbmc.h5ad'), vocab)
    pb_idx = np.arange(len(pb_ds))
    hum_ds, _ = tf.ds_from_h5ad(str(BASE / 'data/cl/sciplex_train.h5ad'), vocab)
    hum_dids = tf.drug_ids_for(str(BASE / 'data/cl/sciplex_train.h5ad'))

    cand_hum_drugs = [int(i) for i in range(1, len(hum_delta_np)) if np.linalg.norm(hum_delta_np[i]) > 1.0]
    hum_probe_drugs = sorted(np.random.default_rng(42).choice(cand_hum_drugs, 10, replace=False).tolist())
    rng_fix = np.random.default_rng(12345)
    probe_idx = rng_fix.choice(len(hum_ds), 64, replace=False)
    probe_batches = []
    for sl in [probe_idx[0:32], probe_idx[32:64]]:
        b = collate([hum_ds[int(i)] for i in sl])
        dids = torch.tensor([int(hum_dids[int(i)]) for i in sl], dtype=torch.long)
        probe_batches.append((b['gene'].to(DEV), b['expr'].to(DEV), b['expr_target'].to(DEV), b['gen_mask'].to(DEV), dids.to(DEV)))
    hc_idx = np.where(hum_dids == 0)[0]
    hcb = collate([hum_ds[int(i)] for i in rng_fix.choice(hc_idx if len(hc_idx) >= 32 else np.arange(len(hum_ds)), 32, replace=False)])
    hcg, hce, hcgm = hcb['gene'].to(DEV), hcb['expr'].to(DEV), hcb['gen_mask'].to(DEV)
    hckpm = ~hcg.eq(tf.PAD_ID)

    @torch.no_grad()
    def eval_human_mlm():
        model.eval()
        tot, cnt = 0.0, 0.0
        for g, e, tgt, gm, dids in probe_batches:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(genes=g, values=e, gen_masks=gm, key_padding_mask=~g.eq(tf.PAD_ID), drug_ids=dids, skip_decoders=False)
            tot += ((out['expr_preds'].float() - tgt.float()) ** 2 * gm).sum().item()
            cnt += gm.sum().item()
        model.train()
        return tot / (cnt + 1e-8)

    @torch.no_grad()
    def eval_human_drho():
        model.eval()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p0 = model(genes=hcg, values=hce, gen_masks=hcgm, key_padding_mask=hckpm,
                       drug_ids=torch.zeros(32, dtype=torch.long, device=DEV), skip_decoders=False)['expr_preds'].float()
        rhos = []
        for did in hum_probe_drugs:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                rd = model(genes=hcg, values=hce, gen_masks=hcgm, key_padding_mask=hckpm,
                           drug_ids=torch.full((32,), int(did), dtype=torch.long, device=DEV), skip_decoders=False)
            dd = rd['expr_preds'].float() - p0
            tgt = tf.HUM_DELTA_S[did][hcg]
            m = hcgm & (tgt.abs() > 1e-4)
            if int(m.sum()) > 50:
                r = spearmanr(dd[m].cpu().numpy(), tgt[m].cpu().numpy()).statistic
                if np.isfinite(r):
                    rhos.append(float(r))
        model.train()
        return float(np.mean(rhos))

    # Precompute TRUE M_hum
    tf.load_lora_into(model, base_lora_sd)
    model.train()
    all_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    M_hum = [torch.zeros_like(p, dtype=torch.float32) for _, p in all_named]
    rng_m = np.random.default_rng(777)
    for _ in range(30):
        model.zero_grad(set_to_none=True)
        idx = rng_m.choice(len(hum_ds), BS, replace=False)
        b = collate([hum_ds[int(i)] for i in idx])
        g, e, tgt, gm = b['gene'].to(DEV), b['expr'].to(DEV), b['expr_target'].to(DEV), b['gen_mask'].to(DEV)
        dids = torch.tensor([int(hum_dids[int(i)]) for i in idx], dtype=torch.long, device=DEV)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(genes=g, values=e, gen_masks=gm, key_padding_mask=~g.eq(tf.PAD_ID), drug_ids=dids, skip_decoders=False)
            loss = ((out['expr_preds'].float() - tgt.float()) ** 2 * gm).sum() / (gm.sum() + 1e-8)
        loss.backward()
        for i, (_, p) in enumerate(all_named):
            if p.grad is not None:
                M_hum[i].add_(p.grad.detach().float() ** 2 / 30.0)

    g3_means = {g: sum(float(M_hum[i].sum()) for i, (n, _) in enumerate(all_named) if grp3_of(n) == g) /
                   max(1, sum(M_hum[i].numel() for i, (n, _) in enumerate(all_named) if grp3_of(n) == g))
                for g in ['chem', 'lora_A', 'lora_B']}
    name2m_g3 = {n: M_hum[i] / (g3_means[grp3_of(n)] + 1e-12) for i, (n, _) in enumerate(all_named)}
    base_hum_mlm = eval_human_mlm()
    base_hum_drho = eval_human_drho()
    L_HUM_W = 0.5 / (base_hum_mlm + 1e-8)

    pig_dv_400 = torch.zeros(VV, device=DEV)
    pig_mk_400 = torch.zeros(VV, dtype=torch.bool, device=DEV)
    for s in anchor_400:
        if s in sym2id and sym2id[s] < VV:
            pig_dv_400[sym2id[s]] = maps['log2FC_D.C'][s]
            pig_mk_400[sym2id[s]] = True

    def train_model(mode, target_rows, dv_tgt, mk_tgt, steps=250, seed=201, log_dynamics=False):
        tf.load_lora_into(model, base_lora_sd)
        if mode == 'zeroshot':
            return [], {}
        model.train()
        for n, p in model.named_parameters():
            if mode == 'xenosf':
                p.requires_grad_((n in name2m_g3) and ('chem_encoder' not in n))
            else:
                p.requires_grad_(n in name2m_g3)
        named_tr = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        theta_star = [p.detach().clone() for _, p in named_tr]
        M_cur = [name2m_g3[n] for n, _ in named_tr]
        s_ema = [torch.zeros_like(p, dtype=torch.float32) for _, p in named_tr]
        tgt_set = set(target_rows)
        cos_t = fp_norm @ fp_norm[target_rows[-1]]
        dist_bg = [int(i) for i in range(1, len(fp)) if i not in tgt_set and np.linalg.norm(fp[i]) > 0.1 and float(cos_t[i]) < 0.35]

        opt = torch.optim.AdamW([p for _, p in named_tr], lr=1e-3, weight_decay=0.01)
        rng = np.random.default_rng(seed)
        mu = 1.0
        lam_pig = 2.0 if mode == 'xenosf' else 1.0
        lam_iso = 1.0 if mode == 'xenosf' else 0.0
        dyn_rows = []

        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            hidx = rng.choice(len(hum_ds), 4, replace=False)
            hb = collate([hum_ds[int(i)] for i in hidx])
            hg, he, htgt, hgm = hb['gene'].to(DEV), hb['expr'].to(DEV), hb['expr_target'].to(DEV), hb['gen_mask'].to(DEV)
            hdids = torch.tensor([int(hum_dids[int(i)]) for i in hidx], dtype=torch.long, device=DEV)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hout = model(genes=hg, values=he, gen_masks=hgm, key_padding_mask=~hg.eq(tf.PAD_ID), drug_ids=hdids, skip_decoders=False)
                l_hum = L_HUM_W * ((hout['expr_preds'].float() - htgt.float()) ** 2 * hgm).sum() / (hgm.sum() + 1e-8)

            pidx = rng.choice(len(pb_ds), 16, replace=False)
            pb = collate([pb_ds[int(i)] for i in pidx])
            pg, pe, pgm = pb['gene'].to(DEV), pb['expr'].to(DEV), pb['gen_mask'].to(DEV)
            pkpm = ~pg.eq(tf.PAD_ID)
            drow = target_rows[(step // 50) % len(target_rows)]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                r0 = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                           drug_ids=torch.zeros(16, dtype=torch.long, device=DEV), skip_decoders=False)
                rd = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                           drug_ids=torch.full((16,), int(drow), dtype=torch.long, device=DEV), skip_decoders=False)
            dd = rd['expr_preds'].float() - r0['expr_preds'].float()
            m = pgm & mk_tgt[pg]
            pv, tv = (dd * m).reshape(-1), (dv_tgt[pg] * m).reshape(-1)
            cos_val = float((pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8))
            l_pig = lam_pig * (1.0 - (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8))

            l_iso = 0.0
            if lam_iso > 0.0 and dist_bg:
                bg_id = int(dist_bg[rng.integers(0, len(dist_bg))])
                pg8, pe8, pgm8, pkpm8 = pg[:8], pe[:8], pgm[:8], pkpm[:8]
                bg_t = torch.full((8,), bg_id, dtype=torch.long, device=DEV)
                z_t = torch.zeros(8, dtype=torch.long, device=DEV)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    t0 = teacher(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=z_t, skip_decoders=False)
                    td = teacher(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=bg_t, skip_decoders=False)
                    d_t = td['expr_preds'].float() - t0['expr_preds'].float()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    rbg = model(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=bg_t, skip_decoders=False)
                l_iso = lam_iso * (((rbg['expr_preds'].float() - r0['expr_preds'].float()[:8] - d_t) ** 2) * pgm8).sum() / (pgm8.sum() + 1e-8)

            (l_hum + l_pig + l_iso).backward()
            o_log, phi_log, psi_log = {}, {}, {}
            with torch.no_grad():
                for i, (_, p) in enumerate(named_tr):
                    if p.grad is not None:
                        s_ema[i].mul_(0.98).add_(p.grad.detach().float() ** 2, alpha=0.02)
                if step > 20 and mode == 'xenosf':
                    for gname, l0, la in [('lora_A', 3.0, 0.15), ('lora_B', 1.0, 0.05)]:
                        idxs = [i for i, (n, _) in enumerate(named_tr) if grp3_of(n) == gname]
                        num = sum(float((s_ema[i] * M_cur[i]).sum()) for i in idxs)
                        ns = math.sqrt(sum(float((s_ema[i] * s_ema[i]).sum()) for i in idxs) + 1e-30)
                        nm = math.sqrt(sum(float((M_cur[i] * M_cur[i]).sum()) for i in idxs) + 1e-30)
                        O_g = num / (ns * nm + 1e-30)
                        lam_g = 4.0 * l0 * max(O_g * (1.0 - O_g), 0.05)
                        s_mg = sum(float(s_ema[i].sum()) for i in idxs) / max(1, sum(s_ema[i].numel() for i in idxs))
                        p_num, p_den, raw_e, filt_e = 0.0, 0.0, 0.0, 0.0
                        for i in idxs:
                            p = named_tr[i][1]
                            if p.grad is None:
                                continue
                            si_n = s_ema[i] / (s_mg + 1e-12)
                            kappa = si_n / (si_n + lam_g * M_cur[i] + 1e-12)
                            p_num += float((si_n * kappa).sum())
                            p_den += float(si_n.sum())
                            g_raw = p.grad.detach().float()
                            g_filt = g_raw * kappa
                            raw_e += float((g_raw ** 2).sum())
                            filt_e += float((g_filt ** 2).sum())
                            g_filt = g_filt * ((g_raw.norm() + 1e-12) / (g_filt.norm() + 1e-12))
                            p.grad.copy_(g_filt.to(p.grad.dtype))
                            p.grad.add_((la * mu * M_cur[i] * (p - theta_star[i])).to(p.grad.dtype))
                        o_log[gname] = O_g
                        phi_log[gname] = p_num / (p_den + 1e-12)
                        psi_log[gname] = math.sqrt(filt_e / (raw_e + 1e-12))

                if mode == 'xenosf' and step % 50 == 0:
                    cur_hl = eval_human_mlm()
                    rel = (cur_hl - base_hum_mlm) / (base_hum_mlm + 1e-8)
                    if rel > 0.02:
                        mu = min(4.0, mu * 1.5)
                    elif rel < 0.005:
                        mu = max(0.25, mu * 0.8)

            torch.nn.utils.clip_grad_norm_([p for _, p in named_tr], 1.0)
            opt.step()

            if log_dynamics and step % 15 == 0 and step > 20:
                dyn_rows.append({
                    'step': step, 'cos_pig': round(cos_val, 4), 'mu': round(mu, 3),
                    'O_A': round(o_log.get('lora_A', 0), 4), 'O_B': round(o_log.get('lora_B', 0), 4),
                    'phi_A': round(phi_log.get('lora_A', 1), 4), 'phi_B': round(phi_log.get('lora_B', 1), 4),
                    'psi_A_preRMS': round(psi_log.get('lora_A', 1), 4), 'psi_B_preRMS': round(psi_log.get('lora_B', 1), 4),
                })

        # Compute layer-wise Frobenius drift
        layer_drift = {}
        if log_dynamics:
            for i, (n, p) in enumerate(named_tr):
                m_l = re.search(r'layers\.(\d+)\.', n)
                lid = int(m_l.group(1)) if m_l else -1
                g = grp3_of(n)
                d = float((p.detach().float() - theta_star[i].float()).norm().item())
                layer_drift[(lid, g)] = layer_drift.get((lid, g), 0.0) + d
        return dyn_rows, layer_drift

    # =========================================================================
    # MODULE B (SECTION 5): ONLINE DYNAMICS & LAYER-WISE DRIFT (XenoSF-LoRA)
    # =========================================================================
    print("\n================ MODULE B (SECTION 5): MECHANISTIC DYNAMICS ================", flush=True)
    dyn_rows, layer_drift = train_model('xenosf', comp_all['Meprednisone'], pig_dv_400, pig_mk_400, steps=300, seed=201, log_dynamics=True)
    xenosf_sd = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in base_lora_sd}
    pd.DataFrame(dyn_rows).to_csv(OUT_DIR / 'enrich_sec5_online_dynamics.csv', index=False)
    ld_rows = [{'layer': k[0], 'group': k[1], 'frobenius_drift': round(v, 5)} for k, v in sorted(layer_drift.items())]
    pd.DataFrame(ld_rows).to_csv(OUT_DIR / 'enrich_sec5_layerwise_drift.csv', index=False)
    print(f"Saved {len(dyn_rows)} online dynamic points & {len(ld_rows)} layer-wise drift entries.", flush=True)

    # Train matched AdamW checkpoint for Section 3 24-drug comparison
    train_model('adamw', comp_all['Meprednisone'], pig_dv_400, pig_mk_400, steps=300, seed=201, log_dynamics=False)
    adamw_sd = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in base_lora_sd}

    # =========================================================================
    # MODULE A (SECTION 3): 24-DRUG / 6-CLASS PORCINE VIRTUAL-CELL ATLAS
    # =========================================================================
    print("\n================ MODULE A (SECTION 3): 24-DRUG / 6-CLASS PORCINE ATLAS ================", flush=True)
    # Curate 24 diverse drugs across 6 pharmacological classes present in dmap
    curated = [
        ('Meprednisone', 'Glucocorticoid'),
        ('Prednisone', 'Glucocorticoid'),
        ('Triamcinolone Acetonide', 'Glucocorticoid'),
        ('Tofacitinib (CP-690550) Citrate', 'JAKi'),
        ('Ruxolitinib (INCB018424)', 'JAKi'),
        ('Baricitinib (LY3009104, INCB028050)', 'JAKi'),
        ('Temsirolimus (CCI-779, NSC 683864)', 'mTOR/Immuno'),
        ('Trametinib (GSK1120212)', 'Kinase/MAPKi'),
        ('Dasatinib', 'Kinase/MAPKi'),
        ('Panobinostat (LBH589)', 'HDAC/Epigenetic'),
        ('Azacitidine', 'HDAC/Epigenetic'),
        ('Decitabine', 'HDAC/Epigenetic'),
        ('Celecoxib', 'Anti-inflam/Polyphenol'),
        ('Resveratrol', 'Anti-inflam/Polyphenol'),
        ('Curcumin', 'Anti-inflam/Polyphenol'),
        ('Quercetin', 'Anti-inflam/Polyphenol'),
    ]
    # Add 8 more diverse high-signal drugs from dmap to reach 24 drugs
    used = set(c for c, _ in curated)
    extra_cands = sorted(
        [(c, float(np.linalg.norm(hum_delta_np[comp_max[c]]))) for c in comp_max if c not in used],
        key=lambda x: -x[1]
    )
    for c, _ in extra_cands[:8]:
        curated.append((c, 'Other Clinical'))
    curated = [(c, cls) for c, cls in curated if c in comp_max]
    print(f"Evaluating {len(curated)} drugs across 6 classes...", flush=True)

    eval_syms = sorted(eval_B)
    eval_gids = [sym2id[s] for s in eval_syms if s in sym2id]
    pig_gc_vec = np.array([maps['log2FC_D.C'][s] for s in eval_syms if s in sym2id], dtype=np.float32)

    atlas_rows = []
    for mtag, sd_use in [('zeroshot', base_lora_sd), ('adamw', adamw_sd), ('xenosf', xenosf_sd)]:
        tf.load_lora_into(model, sd_use)
        model.eval()
        rng_e = np.random.default_rng(999)
        sig_mat = []
        for cname, cls in curated:
            did = comp_max[cname]
            delta, ok = a216.delta_signature(model, collate, pb_ds, pb_idx, did, bs=32, cap=256, rng=rng_e)
            vec = np.array([float(delta[g]) if (g < len(delta) and ok[g]) else 0.0 for g in eval_gids], dtype=np.float32)
            sig_mat.append(vec)
            rho_gc = float(spearmanr(vec, pig_gc_vec).statistic)
            h_vec = hum_delta_np[did, eval_gids]
            mask_h = np.abs(h_vec) > 1e-4
            rho_hp = float(spearmanr(vec[mask_h], h_vec[mask_h]).statistic) if mask_h.sum() > 50 else np.nan
            cos_fp = float(fp_norm[did] @ fp_norm[comp_max['Meprednisone']])
            atlas_rows.append({
                'method': mtag, 'drug': cname, 'drug_class': cls, 'cos_fp_to_MEP': round(cos_fp, 4),
                'rho_vs_pigGC': round(rho_gc, 4), 'rho_pig_vs_hum': round(rho_hp, 4) if np.isfinite(rho_hp) else np.nan,
            })
        sig_mat = np.array(sig_mat)
        corr_mat = np.corrcoef(sig_mat)
        np.save(OUT_DIR / f'enrich_sec3_24drug_corr_{mtag}.npy', corr_mat)

    df_atlas = pd.DataFrame(atlas_rows)
    df_atlas.to_csv(OUT_DIR / 'enrich_sec3_24drug_atlas.csv', index=False)
    for mtag in ['zeroshot', 'adamw', 'xenosf']:
        sub = df_atlas[df_atlas['method'] == mtag]
        gc_m = sub[sub['drug_class'] == 'Glucocorticoid']['rho_vs_pigGC'].mean()
        non_m = sub[sub['drug_class'] != 'Glucocorticoid']['rho_vs_pigGC'].abs().mean()
        print(f"  [24-Drug Atlas {mtag:8s}] Mean GC rho={gc_m:+.3f} | Mean |Non-GC spillover|={non_m:.3f} | Ratio={gc_m/(non_m+1e-6):.2f}x", flush=True)

    # =========================================================================
    # MODULE C (SECTION 7): EXPANDED MULTI-SPECIES CREEDS (10+ MOUSE & RAT SIGS)
    # =========================================================================
    print("\n================ MODULE C (SECTION 7): EXPANDED MULTI-SPECIES CREEDS ================", flush=True)
    creeds = json.loads((BASE / 'data/creeds/single_drug.json').read_text())
    # Match both exact and prefix/substring drug names for Mouse and Rat
    matched_ms = []
    seen_pairs = set()
    for rec in creeds:
        org = rec.get('organism', '').lower()
        if org not in ('mouse', 'rat'):
            continue
        dn = str(rec.get('drug_name', '')).strip().lower()
        cname = comp_low.get(dn)
        if cname is None and len(dn) >= 5:
            for cl, cfull in comp_low.items():
                if dn in cl or cl.split('(')[0].strip() == dn:
                    cname = cfull
                    break
        if cname is not None:
            n_g = len(rec.get('up_genes', [])) + len(rec.get('down_genes', []))
            key = (org, cname, rec['id'])
            if n_g >= 200 and key not in seen_pairs:
                seen_pairs.add(key)
                matched_ms.append((org, rec['id'], rec['drug_name'], cname, n_g, rec))

    # Pick up to 8 diverse Mouse + all matched Rat (up to 4)
    mouse_sel, rat_sel = [], []
    used_m_drugs = {}
    for item in sorted(matched_ms, key=lambda x: -x[4]):
        org, cid, dname, cname, ng, rec = item
        if org == 'rat' and len(rat_sel) < 4:
            rat_sel.append(item)
        elif org == 'mouse' and len(mouse_sel) < 8 and used_m_drugs.get(cname, 0) < 3:
            mouse_sel.append(item)
            used_m_drugs[cname] = used_m_drugs.get(cname, 0) + 1
    selected_creeds = mouse_sel + rat_sel
    print(f"Selected {len(mouse_sel)} Mouse + {len(rat_sel)} Rat CREEDS signatures for 50/50 split test!", flush=True)

    def score_sig(delta, ok, gmap, ev_syms):
        xs, ys = [], []
        for s in ev_syms:
            gid = vocab_up.get(s.upper().strip(), -1)
            val = gmap.get(s, np.nan)
            if 0 <= gid < len(delta) and ok[gid] and np.isfinite(val) and abs(val) > 1e-9:
                xs.append(float(delta[gid]))
                ys.append(float(val))
        xs, ys = np.array(xs), np.array(ys)
        if len(xs) < 20 or len(np.unique(ys > 0)) < 2:
            return np.nan, np.nan, len(xs)
        return round(float(spearmanr(xs, ys).statistic), 4), round(float(roc_auc_score((ys > 0).astype(int), xs)), 4), len(xs)

    ms_rows = []
    for org, cid, dname, cname, ng, rec in selected_creeds:
        gmap = {}
        for g, val in rec['up_genes']:
            gu = str(g).upper().strip()
            if gu in vocab_up:
                gmap[gu] = abs(float(val)) if abs(float(val)) > 0 else 1.0
        for g, val in rec['down_genes']:
            gu = str(g).upper().strip()
            if gu in vocab_up:
                gmap[gu] = -abs(float(val)) if abs(float(val)) > 0 else -1.0
        sp_A, sp_B = a216.half_split(set(gmap.keys()))
        dv_sp = torch.zeros(VV, device=DEV)
        mk_sp = torch.zeros(VV, dtype=torch.bool, device=DEV)
        for s in sp_A:
            gid = vocab_up[s]
            if gid < VV:
                dv_sp[gid] = gmap[s]
                mk_sp[gid] = True

        ctl_name = 'Tofacitinib (CP-690550) Citrate' if cname == 'Meprednisone' else 'Meprednisone'
        for mode in ['zeroshot', 'adamw', 'xenosf']:
            train_model(mode, comp_all[cname], dv_sp, mk_sp, steps=200, seed=201, log_dynamics=False)
            model.eval()
            rng_e = np.random.default_rng(999)
            dt, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[cname], bs=32, cap=256, rng=rng_e)
            dc, okc = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[ctl_name], bs=32, cap=256, rng=rng_e)
            r_ev, a_ev, nev = score_sig(dt, okt, gmap, sorted(sp_B))
            r_sp, _, _ = score_sig(dc, okc, gmap, sorted(sp_B))
            hd = eval_human_drho()
            row = {
                'species': org, 'creeds_id': cid, 'drug': dname, 'matched_comp': cname, 'method': mode,
                'n_anchor': len(sp_A), 'n_eval': nev, 'eval_rho': r_ev, 'eval_auc': a_ev,
                'spillover_rho': r_sp, 'spec_gap': round(r_ev - r_sp, 4) if (np.isfinite(r_ev) and np.isfinite(r_sp)) else np.nan,
                'hum_delta_ret_pct': round(hd / (base_hum_drho + 1e-8) * 100.0, 1),
            }
            ms_rows.append(row)
            print(f"  [CREEDS {org:5s} {dname[:14]:14s} {cid:9s} {mode:8s}] AUC={a_ev:.3f} rho={r_ev:+.3f} "
                  f"gap={row['spec_gap']:+.3f} HumRet={row['hum_delta_ret_pct']:.0f}%", flush=True)

    pd.DataFrame(ms_rows).to_csv(OUT_DIR / 'enrich_sec7_multispecies_expanded.csv', index=False)
    print(f"\n=== ALL ENRICHMENT MODULES COMPLETE in {time.time()-t0_all:.1f}s ===", flush=True)


if __name__ == '__main__':
    main()
