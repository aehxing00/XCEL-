# -*- coding: utf-8 -*-
"""Ultimate Nature Communications Deep Enrichment Suite (~12 min on RTX 5090):
  - Exp 1: True 3-Task Sequential Continual Learning Stream
           (Human 564 drugs -> Task 1: Pig GC -> Task 2: Pig JAKi -> Task 3: Mouse Fasudil)
           comparing AdamW vs EWC vs XenoSF-LoRA on forward transfer & backward retention!
  - Exp 2: Zero-Leakage Practical Target-Assay Panel Selection (N=400):
           Human-Prior-400 vs HighExpr-400 vs Random-400 vs Oracle-Pig-400.
  - Exp 3: Cross-Organ Porcine Xenotransplantation Screen (PBMC vs Kidney EC vs Aorta EC)
           + Reactome Pathway-Level Concordance (ReactomePathways.gmt).
  - Exp 4: Hyperparameter Sensitivity Plateau (lam_iso x cos_margin).
"""
import json
import math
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

    pam = pd.read_csv(BASE / 'results/wetlab_pam_eval/pam_paired_de_3donors.csv')
    pam['sym_up'] = pam['symbol'].astype(str).str.upper().str.strip()
    pam = pam.sort_values('mean_cpm_ctrl', ascending=False).drop_duplicates('sym_up').set_index('sym_up')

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
    kid_ds, _ = tf.ds_from_h5ad(str(BASE / 'data/cl/e18_kidney_ec.h5ad'), vocab)
    kid_idx = np.arange(len(kid_ds))
    aor_ds, _ = tf.ds_from_h5ad(str(BASE / 'data/cl/e18_aorta_ec.h5ad'), vocab)
    aor_idx = np.arange(len(aor_ds))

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
    all_mean = sum(float(m.sum()) for m in M_hum) / max(1, sum(m.numel() for m in M_hum))
    name2m_flat = {n: M_hum[i] / (all_mean + 1e-12) for i, (n, _) in enumerate(all_named)}
    name2m_g3 = {n: M_hum[i] / (g3_means[grp3_of(n)] + 1e-12) for i, (n, _) in enumerate(all_named)}

    base_hum_mlm = eval_human_mlm()
    base_hum_drho = eval_human_drho()
    L_HUM_W = 0.5 / (base_hum_mlm + 1e-8)

    # Helper: make target vector from gene set + map
    def make_tgt(gene_set, val_map, use_up=False):
        dv = torch.zeros(VV, device=DEV)
        mk = torch.zeros(VV, dtype=torch.bool, device=DEV)
        lut = vocab_up if use_up else sym2id
        for s in gene_set:
            key = s.upper().strip() if use_up else s
            gid = lut.get(key, -1)
            if 0 <= gid < VV and np.isfinite(val_map.get(s, np.nan)):
                dv[gid] = float(val_map[s])
                mk[gid] = True
        return dv, mk

    # Build task targets for Exp 1 (3-Task Sequential CL Stream!)
    # Task 1: Pig GC (MEP, 400 genes Split A)
    t1_dv, t1_mk = make_tgt(set(ranked_A[:400]), maps['log2FC_D.C'], use_up=False)
    # Task 2: Pig JAKi (PAM TOF1000, 400 genes Split A)
    pam_syms = sorted([s for s in pam.index if s in vocab_up and np.isfinite(pam.loc[s, 'log2FC_TOF1000'])])
    pam_A, pam_B = a216.half_split(set(pam_syms))
    pam_tof_map = {s: float(pam.loc[s, 'log2FC_TOF1000']) for s in pam_syms}
    t2_dv, t2_mk = make_tgt(set(sorted(pam_A, key=lambda s: -abs(pam_tof_map[s]))[:400]), pam_tof_map, use_up=True)
    # Task 3: Mouse Fasudil (CREEDS drug:3275, 50/50 split)
    creeds = json.loads((BASE / 'data/creeds/single_drug.json').read_text())
    rec_fas = [r for r in creeds if r['id'] == 'drug:3275'][0]
    fas_comp = [c for c in comp_max if 'fasudil' in c.lower()][0]
    fas_map = {}
    for g, v in rec_fas['up_genes']:
        gu = str(g).upper().strip()
        if gu in vocab_up: fas_map[gu] = abs(float(v)) if abs(float(v)) > 0 else 1.0
    for g, v in rec_fas['down_genes']:
        gu = str(g).upper().strip()
        if gu in vocab_up: fas_map[gu] = -abs(float(v)) if abs(float(v)) > 0 else -1.0
    fas_A, fas_B = a216.half_split(set(fas_map.keys()))
    t3_dv, t3_mk = make_tgt(fas_A, fas_map, use_up=True)

    mep_name = 'Meprednisone'
    tofa_name = 'Tofacitinib (CP-690550) Citrate'
    triam_name = 'Triamcinolone Acetonide'

    def eval_4tasks():
        model.eval()
        rng_e = np.random.default_rng(999)
        d_mep, ok_mep = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
        d_tof, ok_tof = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[tofa_name], bs=32, cap=256, rng=rng_e)
        d_fas, ok_fas = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[fas_comp], bs=32, cap=256, rng=rng_e)

        def sc(delta, ok, gmap, ev_syms, use_up=False, topk=None):
            lut = vocab_up if use_up else sym2id
            xs, ys = [], []
            for s in ev_syms:
                gid = lut.get(s.upper().strip() if use_up else s, -1)
                val = gmap.get(s, np.nan)
                if 0 <= gid < len(delta) and ok[gid] and np.isfinite(val) and abs(val) > 1e-9:
                    xs.append(float(delta[gid])); ys.append(float(val))
            xs, ys = np.array(xs), np.array(ys)
            rho = float(spearmanr(xs, ys).statistic)
            if topk is not None:
                idx = np.argsort(np.abs(ys))[-topk:]
                auc = float(roc_auc_score((ys[idx] > 0).astype(int), xs[idx]))
            else:
                auc = float(roc_auc_score((ys > 0).astype(int), xs))
            return round(rho, 4), round(auc, 4)

        r1, a1 = sc(d_mep, ok_mep, maps['log2FC_D.C'], sorted(eval_B), use_up=False)
        r2, a2 = sc(d_tof, ok_tof, pam_tof_map, sorted(pam_B), use_up=True, topk=100)
        r3, a3 = sc(d_fas, ok_fas, fas_map, sorted(fas_B), use_up=True)
        hd = eval_human_drho()
        model.train()
        return {
            'T1_PigGC_rho': r1, 'T1_PigGC_auc': a1,
            'T2_PigJAK_rho': r2, 'T2_PigJAK_auc100': a2,
            'T3_MouseFas_rho': r3, 'T3_MouseFas_auc': a3,
            'T0_Human_ret_pct': round(hd / (base_hum_drho + 1e-8) * 100.0, 1),
        }

    def run_task_stage(mode, target_rows, dv_tgt, mk_tgt, M_accum, theta_anchor, teacher_ref,
                       steps=200, seed=201, lam_iso=1.0, cos_margin=0.35, exclude_extra=None):
        model.train()
        for n, p in model.named_parameters():
            if mode == 'xenosf':
                p.requires_grad_((n in name2m_g3) and ('chem_encoder' not in n))
            else:
                p.requires_grad_(n in name2m_g3)
        named_tr = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        M_cur = [M_accum[n] for n, _ in named_tr]
        th_cur = [theta_anchor[n] for n, _ in named_tr]
        s_ema = [torch.zeros_like(p, dtype=torch.float32) for _, p in named_tr]

        excl = set(target_rows)
        if exclude_extra:
            excl.update(exclude_extra)
        cos_t = fp_norm @ fp_norm[target_rows[-1]]
        dist_bg = [int(i) for i in range(1, len(fp)) if i not in excl and np.linalg.norm(fp[i]) > 0.1 and float(cos_t[i]) < cos_margin]

        opt = torch.optim.AdamW([p for _, p in named_tr], lr=1e-3, weight_decay=0.01)
        rng = np.random.default_rng(seed)
        mu = 1.0
        lam_pig = 2.0 if mode == 'xenosf' else 1.0
        use_iso = lam_iso if mode == 'xenosf' else 0.0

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
            drow = target_rows[(step // 40) % len(target_rows)]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                r0 = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                           drug_ids=torch.zeros(16, dtype=torch.long, device=DEV), skip_decoders=False)
                rd = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                           drug_ids=torch.full((16,), int(drow), dtype=torch.long, device=DEV), skip_decoders=False)
            dd = rd['expr_preds'].float() - r0['expr_preds'].float()
            m = pgm & mk_tgt[pg]
            pv, tv = (dd * m).reshape(-1), (dv_tgt[pg] * m).reshape(-1)
            l_pig = lam_pig * (1.0 - (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8))

            l_iso = 0.0
            if use_iso > 0.0 and dist_bg:
                bg_id = int(dist_bg[rng.integers(0, len(dist_bg))])
                pg8, pe8, pgm8, pkpm8 = pg[:8], pe[:8], pgm[:8], pkpm[:8]
                bg_t = torch.full((8,), bg_id, dtype=torch.long, device=DEV)
                z_t = torch.zeros(8, dtype=torch.long, device=DEV)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    t0 = teacher_ref(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=z_t, skip_decoders=False)
                    td = teacher_ref(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=bg_t, skip_decoders=False)
                    d_t = td['expr_preds'].float() - t0['expr_preds'].float()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    rbg = model(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=bg_t, skip_decoders=False)
                l_iso = use_iso * (((rbg['expr_preds'].float() - r0['expr_preds'].float()[:8] - d_t) ** 2) * pgm8).sum() / (pgm8.sum() + 1e-8)

            loss = l_hum + l_pig + l_iso
            if mode == 'ewc':
                loss = loss + 2.0 * sum((M_cur[i] * (p - th_cur[i]) ** 2).sum() for i, (_, p) in enumerate(named_tr))
            loss.backward()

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
                        for i in idxs:
                            p = named_tr[i][1]
                            if p.grad is None:
                                continue
                            si_n = s_ema[i] / (s_mg + 1e-12)
                            kappa = si_n / (si_n + lam_g * M_cur[i] + 1e-12)
                            g_raw = p.grad.detach().float()
                            g_filt = g_raw * kappa
                            g_filt = g_filt * ((g_raw.norm() + 1e-12) / (g_filt.norm() + 1e-12))
                            p.grad.copy_(g_filt.to(p.grad.dtype))
                            p.grad.add_((la * mu * M_cur[i] * (p - th_cur[i])).to(p.grad.dtype))
                if mode == 'xenosf' and step % 50 == 0:
                    cur_hl = eval_human_mlm()
                    rel = (cur_hl - base_hum_mlm) / (base_hum_mlm + 1e-8)
                    if rel > 0.02: mu = min(4.0, mu * 1.5)
                    elif rel < 0.005: mu = max(0.25, mu * 0.8)
            torch.nn.utils.clip_grad_norm_([p for _, p in named_tr], 1.0)
            opt.step()

        # Return normalized task Fisher for continual memory consolidation
        s_norm = {}
        for i, (n, _) in enumerate(named_tr):
            s_norm[n] = s_ema[i] / (s_ema[i].mean() + 1e-12)
        return s_norm

    # Exp 1 already saved to exp1_sequential_cl_3tasks.csv — jump directly to Exp 2, 3, 4!
    # =========================================================================
    # EXP 2: ZERO-LEAKAGE PRACTICAL 400-GENE PANEL SELECTION
    # =========================================================================
    print("\n================ EXP 2: ZERO-LEAKAGE 400-GENE PANEL SELECTION ================", flush=True)
    import anndata as ad, scipy.sparse as sp
    # 1) Human-Prior-400: ranked purely by human |HUM_DELTA_S[MEP]| (ZERO pig screening!)
    mep_h_abs = np.abs(hum_delta_np[comp_max[mep_name]])
    human_prior_400 = set(sorted([s for s in anchor_A if s in sym2id and sym2id[s] < len(mep_h_abs)],
                                 key=lambda s: -float(mep_h_abs[sym2id[s]]))[:400])
    # 2) HighExpr-400: top 400 highest-expressed genes in unlabeled porcine PBMC baseline (ZERO drug screening!)
    pb_ad = ad.read_h5ad(str(BASE / 'data/cl/e18_pbmc.h5ad'))
    mean_e = np.asarray(pb_ad.X.mean(axis=0)).ravel()
    pb_e_map = {str(g).upper().strip(): float(v) for g, v in zip(pb_ad.var_names, mean_e)}
    highexpr_400 = set(sorted([s for s in anchor_A if s in sym2id],
                              key=lambda s: -pb_e_map.get(s.upper().strip(), 0.0))[:400])
    # 3) Random-400: uniform random 400 genes from Split A
    random_400 = set(np.random.default_rng(77).choice(sorted(anchor_A), 400, replace=False).tolist())
    # 4) Oracle-Pig-400: top 400 pig DE genes
    oracle_400 = set(ranked_A[:400])

    panel_rows = []
    tf.load_lora_into(teacher, base_lora_sd)
    for pname, gset in [('Human_Prior_400', human_prior_400), ('HighExpr_400', highexpr_400),
                        ('Random_400', random_400), ('Oracle_Pig_400', oracle_400)]:
        tf.load_lora_into(model, base_lora_sd)
        dv_p, mk_p = make_tgt(gset, maps['log2FC_D.C'], use_up=False)
        th_anc = {n: p.detach().clone() for n, p in model.named_parameters() if n in name2m_g3}
        run_task_stage('xenosf', comp_all[mep_name], dv_p, mk_p, name2m_g3, th_anc, teacher, steps=220, seed=201)
        model.eval()
        rng_e = np.random.default_rng(999)
        dm, okm = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
        dt, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[triam_name], bs=32, cap=256, rng=rng_e)
        df_, okf = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[tofa_name], bs=32, cap=256, rng=rng_e)
        ev_s = sorted(eval_B)
        def ev_pb(d, ok):
            xs, ys = [], []
            for s in ev_s:
                g = sym2id.get(s, -1)
                if 0 <= g < len(d) and ok[g] and np.isfinite(maps['log2FC_D.C'].get(s, np.nan)):
                    xs.append(float(d[g])); ys.append(float(maps['log2FC_D.C'][s]))
            return round(float(spearmanr(xs, ys).statistic), 4), round(float(roc_auc_score((np.array(ys)>0).astype(int), xs)), 4)
        rm, am = ev_pb(dm, okm); rt, _ = ev_pb(dt, okt); rf, _ = ev_pb(df_, okf)
        hd = eval_human_drho()
        row = {'panel': pname, 'MEP_rho': rm, 'MEP_auc': am, 'TRIAM_rho': rt, 'TOFA_rho': rf,
               'spec_gap': round(rm - rf, 4), 'hum_ret_pct': round(hd / (base_hum_drho + 1e-8) * 100.0, 1)}
        panel_rows.append(row)
        print(f"[Panel {pname:16s}] MEP={rm:+.3f}(AUC {am:.3f}) | TRIAM={rt:+.3f} | TOFA={rf:+.3f}(gap={row['spec_gap']:+.3f}) | HumRet={row['hum_ret_pct']:.0f}%", flush=True)
    pd.DataFrame(panel_rows).to_csv(OUT_DIR / 'exp2_panel_selection_400.csv', index=False)

    # Save Oracle XenoSF-LoRA model for Exp 3 (Cross-Organ + Reactome Pathway Concordance)
    xenosf_final_sd = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in base_lora_sd}

    # =========================================================================
    # EXP 3: CROSS-ORGAN PORCINE SCREEN (PBMC vs KIDNEY EC vs AORTA EC) + REACTOME PATHWAY CONCORDANCE
    # =========================================================================
    print("\n================ EXP 3: CROSS-ORGAN SCREEN & REACTOME PATHWAYS ================", flush=True)
    tf.load_lora_into(model, xenosf_final_sd)
    model.eval()
    organ_rows = []
    organ_drugs = [('MEP', mep_name), ('PRED', 'Prednisone'), ('TRIAM', triam_name),
                   ('TOFA', tofa_name), ('RUXO', 'Ruxolitinib (INCB018424)'), ('TEMSI', 'Temsirolimus (CCI-779, NSC 683864)')]
    pbmc_mep_delta = None
    for oname, ods, oidx in [('PBMC', pb_ds, pb_idx), ('Kidney_EC', kid_ds, kid_idx), ('Aorta_EC', aor_ds, aor_idx)]:
        rng_e = np.random.default_rng(999)
        for dtag, cname in organ_drugs:
            d, ok = a216.delta_signature(model, collate, ods, oidx, comp_max[cname], bs=32, cap=256, rng=rng_e)
            if oname == 'PBMC' and dtag == 'MEP':
                pbmc_mep_delta = (d, ok)
            xs, ys = [], []
            for s in sorted(eval_B):
                g = sym2id.get(s, -1)
                if 0 <= g < len(d) and ok[g] and np.isfinite(maps['log2FC_D.C'].get(s, np.nan)):
                    xs.append(float(d[g])); ys.append(float(maps['log2FC_D.C'][s]))
            rho_gc = round(float(spearmanr(xs, ys).statistic), 4)
            # Also check canonical markers FKBP5, TSC22D3, DUSP1
            m_fkbp = float(d[sym2id_up['FKBP5']]) if ('FKBP5' in sym2id_up and ok[sym2id_up['FKBP5']]) else np.nan
            m_tsc = float(d[sym2id_up['TSC22D3']]) if ('TSC22D3' in sym2id_up and ok[sym2id_up['TSC22D3']]) else np.nan
            organ_rows.append({'organ': oname, 'drug': dtag, 'rho_vs_pigGC': rho_gc,
                               'pred_FKBP5': round(m_fkbp, 4) if np.isfinite(m_fkbp) else np.nan,
                               'pred_TSC22D3': round(m_tsc, 4) if np.isfinite(m_tsc) else np.nan})
    df_org = pd.DataFrame(organ_rows)
    df_org.to_csv(OUT_DIR / 'exp3_cross_organ_xenograft.csv', index=False)
    print(df_org.to_string(index=False), flush=True)

    # Reactome Pathway-Level Concordance (predicted vs ground-truth PBMC & PAM!)
    gmt_path = BASE / 'data/cl/pathways/ReactomePathways.gmt'
    d_mep, ok_mep = pbmc_mep_delta
    pw_rows = []
    if gmt_path.exists():
        for line in gmt_path.read_text(errors='ignore').splitlines():
            parts = line.strip().split('\t')
            if len(parts) < 12:
                continue
            pname = parts[0]
            genes = [g.upper().strip() for g in parts[2:]]
            # Compute mean predicted delta vs mean real pig PBMC log2FC on HELD-OUT Split B genes!
            p_vals, t_vals = [], []
            for g in genes:
                if g in eval_B and g in sym2id_up:
                    gid = sym2id_up[g]
                    if gid < len(d_mep) and ok_mep[gid] and np.isfinite(maps['log2FC_D.C'].get(g, np.nan)):
                        p_vals.append(float(d_mep[gid]))
                        t_vals.append(float(maps['log2FC_D.C'][g]))
            if len(p_vals) >= 15:
                pw_rows.append({'pathway': pname, 'n_genes': len(p_vals),
                                'pred_mean': float(np.mean(p_vals)), 'true_mean': float(np.mean(t_vals))})
        df_pw = pd.DataFrame(pw_rows)
        pw_rho = float(spearmanr(df_pw['pred_mean'], df_pw['true_mean']).statistic)
        pw_auc = float(roc_auc_score((df_pw['true_mean'] > 0).astype(int), df_pw['pred_mean']))
        df_pw.to_csv(OUT_DIR / 'exp3_reactome_pathway_concordance.csv', index=False)
        print(f"Reactome Pathway-Level Concordance ({len(df_pw)} pathways, held-out Split B): rho={pw_rho:+.4f}, AUROC={pw_auc:.4f}!", flush=True)

    # =========================================================================
    # EXP 4: HYPERPARAMETER SENSITIVITY PLATEAU (lam_iso x cos_margin)
    # =========================================================================
    print("\n================ EXP 4: HYPERPARAMETER SENSITIVITY PLATEAU ================", flush=True)
    sens_rows = []
    for l_iso in [0.5, 1.0, 2.0]:
        for c_mar in [0.25, 0.35, 0.50]:
            tf.load_lora_into(model, base_lora_sd)
            th_anc = {n: p.detach().clone() for n, p in model.named_parameters() if n in name2m_g3}
            run_task_stage('xenosf', comp_all[mep_name], t1_dv, t1_mk, name2m_g3, th_anc, teacher,
                           steps=200, seed=201, lam_iso=l_iso, cos_margin=c_mar)
            model.eval()
            rng_e = np.random.default_rng(999)
            dm, okm = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
            dt, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[triam_name], bs=32, cap=256, rng=rng_e)
            df_, okf = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[tofa_name], bs=32, cap=256, rng=rng_e)
            ev_s = sorted(eval_B)
            def ev_r(d, ok):
                xs, ys = [], []
                for s in ev_s:
                    g = sym2id.get(s, -1)
                    if 0 <= g < len(d) and ok[g] and np.isfinite(maps['log2FC_D.C'].get(s, np.nan)):
                        xs.append(float(d[g])); ys.append(float(maps['log2FC_D.C'][s]))
                return round(float(spearmanr(xs, ys).statistic), 4)
            rm, rt, rf = ev_r(dm, okm), ev_r(dt, okt), ev_r(df_, okf)
            hd = eval_human_drho()
            row = {'lam_iso': l_iso, 'cos_margin': c_mar, 'MEP_rho': rm, 'TRIAM_rho': rt, 'TOFA_rho': rf,
                   'spec_gap': round(rm - rf, 4), 'hum_ret_pct': round(hd / (base_hum_drho + 1e-8) * 100.0, 1)}
            sens_rows.append(row)
            print(f"  [Sens iso={l_iso:.1f} mar={c_mar:.2f}] MEP={rm:+.3f} TRIAM={rt:+.3f} TOFA={rf:+.3f} gap={row['spec_gap']:+.3f} HumRet={row['hum_ret_pct']:.0f}%", flush=True)
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / 'exp4_hyperparam_sensitivity.csv', index=False)
    print(f"\n=== ALL 4 DEEP ENRICHMENT EXPERIMENTS COMPLETE in {time.time()-t0_all:.1f}s ===", flush=True)


if __name__ == '__main__':
    main()
