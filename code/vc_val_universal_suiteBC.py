# -*- coding: utf-8 -*-
"""Suite B (Cross-Drug-Class JAKi: Tofacitinib -> Ruxolitinib/Baricitinib) &
Suite C (Multi-Species Mammalian Generality: Mouse & Rat CREEDS 50/50 gene-split anchoring).
Proves XenoSF-LoRA is a universal cross-species, cross-drug-class virtual-cell continual learning paradigm.
"""
import json
import math
import os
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
STEPS = 250
BS = 20
SEED = 201


def grp3_of(name: str) -> str:
    if 'chem_encoder' in name:
        return 'chem'
    return 'lora_A' if 'lora_A' in name else 'lora_B'


def main():
    t0_all = time.time()
    maps, sym2id, _ = a216.load_pig_maps()
    sym2id_up = {s.upper().strip(): i for s, i in sym2id.items()}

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

    ck = sorted((BASE / 'results/cl').glob('*pigdir_lam1_s105*lora_final.pt'))[0]
    model, vocab, ccfg = tf.load_model_fp(drug_mat, lora_r=8)
    base_lora_sd = torch.load(ck, weights_only=True)
    tf.load_lora_into(model, base_lora_sd)
    model.to(DEV)
    collate = tf.make_train_collator(vocab)
    VV = len(vocab) if hasattr(vocab, '__len__') else 62720

    # Also build full vocab uppercase -> id map for CREEDS mouse/rat genes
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

    hum_delta_np = tf.HUM_DELTA_S.detach().cpu().numpy()
    drug_norms = np.linalg.norm(hum_delta_np, axis=1)
    cand_hum_drugs = [int(i) for i in range(1, len(drug_norms)) if drug_norms[i] > 1.0]
    rng_hd = np.random.default_rng(42)
    hum_probe_drugs = sorted(rng_hd.choice(cand_hum_drugs, min(10, len(cand_hum_drugs)), replace=False).tolist())

    rng_fix = np.random.default_rng(12345)
    probe_idx = rng_fix.choice(len(hum_ds), 96, replace=False)
    probe_batches = []
    for sl in [probe_idx[0:32], probe_idx[32:64], probe_idx[64:96]]:
        b = collate([hum_ds[int(i)] for i in sl])
        dids = torch.tensor([int(hum_dids[int(i)]) for i in sl], dtype=torch.long)
        probe_batches.append((
            b['gene'].to(DEV), b['expr'].to(DEV), b['expr_target'].to(DEV),
            b['gen_mask'].to(DEV), dids.to(DEV)
        ))
    hum_ctrl_idx = np.where(hum_dids == 0)[0]
    if len(hum_ctrl_idx) < 32:
        hum_ctrl_idx = np.arange(len(hum_ds))
    hc_sel = rng_fix.choice(hum_ctrl_idx, 32, replace=False)
    hcb = collate([hum_ds[int(i)] for i in hc_sel])
    hcg, hce, hcgm = hcb['gene'].to(DEV), hcb['expr'].to(DEV), hcb['gen_mask'].to(DEV)
    hckpm = ~hcg.eq(tf.PAD_ID)

    @torch.no_grad()
    def eval_human_mlm():
        model.eval()
        tot, cnt = 0.0, 0.0
        for g, e, tgt, gm, dids in probe_batches:
            kpm = ~g.eq(tf.PAD_ID)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(genes=g, values=e, gen_masks=gm, key_padding_mask=kpm, drug_ids=dids, skip_decoders=False)
            tot += ((out['expr_preds'].float() - tgt.float()) ** 2 * gm).sum().item()
            cnt += gm.sum().item()
        model.train()
        return tot / (cnt + 1e-8)

    @torch.no_grad()
    def eval_human_delta_rho():
        model.eval()
        nb = hcg.shape[0]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            r0 = model(genes=hcg, values=hce, gen_masks=hcgm, key_padding_mask=hckpm,
                       drug_ids=torch.zeros(nb, dtype=torch.long, device=DEV), skip_decoders=False)
        p0 = r0['expr_preds'].float()
        rhos = []
        for did in hum_probe_drugs:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                rd = model(genes=hcg, values=hce, gen_masks=hcgm, key_padding_mask=hckpm,
                           drug_ids=torch.full((nb,), int(did), dtype=torch.long, device=DEV), skip_decoders=False)
            dd = (rd['expr_preds'].float() - p0)
            tgt = tf.HUM_DELTA_S[did][hcg]
            m = hcgm & (tgt.abs() > 1e-4)
            if int(m.sum()) > 50:
                r = spearmanr(dd[m].cpu().numpy(), tgt[m].cpu().numpy()).statistic
                if np.isfinite(r):
                    rhos.append(float(r))
        model.train()
        return float(np.mean(rhos)) if rhos else 0.0

    # Precompute TRUE M_hum once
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
        kpm = ~g.eq(tf.PAD_ID)
        dids = torch.tensor([int(hum_dids[int(i)]) for i in idx], dtype=torch.long, device=DEV)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(genes=g, values=e, gen_masks=gm, key_padding_mask=kpm, drug_ids=dids, skip_decoders=False)
            loss = ((out['expr_preds'].float() - tgt.float()) ** 2 * gm).sum() / (gm.sum() + 1e-8)
        loss.backward()
        for i, (_, p) in enumerate(all_named):
            if p.grad is not None:
                gf = p.grad.detach().float()
                M_hum[i].add_(gf * gf / 30.0)

    g3_means = {}
    for gname in ['chem', 'lora_A', 'lora_B']:
        idxs = [i for i, (n, _) in enumerate(all_named) if grp3_of(n) == gname]
        g3_means[gname] = sum(float(M_hum[i].sum()) for i in idxs) / max(1, sum(M_hum[i].numel() for i in idxs))
    name2m_g3 = {n: M_hum[i] / (g3_means[grp3_of(n)] + 1e-12) for i, (n, _) in enumerate(all_named)}

    base_hum_mlm = eval_human_mlm()
    base_hum_drho = eval_human_delta_rho()
    L_HUM_W = 0.5 / (base_hum_mlm + 1e-8)
    print(f"Precomputed M_hum in {time.time()-t0_all:.1f}s | base_hum_mlm={base_hum_mlm:.2f} | base_hum_drho={base_hum_drho:.4f}", flush=True)

    def train_generic(mode, target_drug_rows, dv_tgt, mk_tgt, seed=SEED):
        tf.load_lora_into(model, base_lora_sd)
        if mode == 'zeroshot':
            return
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

        tgt_set = set(target_drug_rows)
        cos_to_tgt = fp_norm @ fp_norm[target_drug_rows[-1]]
        distant_bg = [
            int(i) for i in range(1, len(fp))
            if (i not in tgt_set) and (np.linalg.norm(fp[i]) > 0.1) and (float(cos_to_tgt[i]) < 0.35)
        ]

        opt = torch.optim.AdamW([p for _, p in named_tr], lr=1e-3, weight_decay=0.01)
        rng = np.random.default_rng(seed)
        mu = 1.0
        lam_pig = 2.0 if mode == 'xenosf' else 1.0
        lam_iso = 1.0 if mode == 'xenosf' else 0.0

        for step in range(1, STEPS + 1):
            opt.zero_grad(set_to_none=True)

            hidx = rng.choice(len(hum_ds), 4, replace=False)
            hb = collate([hum_ds[int(i)] for i in hidx])
            hg, he, htgt, hgm = hb['gene'].to(DEV), hb['expr'].to(DEV), hb['expr_target'].to(DEV), hb['gen_mask'].to(DEV)
            hkpm = ~hg.eq(tf.PAD_ID)
            hdids = torch.tensor([int(hum_dids[int(i)]) for i in hidx], dtype=torch.long, device=DEV)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hout = model(genes=hg, values=he, gen_masks=hgm, key_padding_mask=hkpm, drug_ids=hdids, skip_decoders=False)
                l_hum = L_HUM_W * ((hout['expr_preds'].float() - htgt.float()) ** 2 * hgm).sum() / (hgm.sum() + 1e-8)

            pidx = rng.choice(len(pb_ds), 16, replace=False)
            pb = collate([pb_ds[int(i)] for i in pidx])
            pg, pe, pgm = pb['gene'].to(DEV), pb['expr'].to(DEV), pb['gen_mask'].to(DEV)
            pkpm = ~pg.eq(tf.PAD_ID)
            nb = pg.shape[0]
            drow = target_drug_rows[(step // 50) % len(target_drug_rows)]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                r0 = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                           drug_ids=torch.zeros(nb, dtype=torch.long, device=DEV), skip_decoders=False)
                rd = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                           drug_ids=torch.full((nb,), int(drow), dtype=torch.long, device=DEV), skip_decoders=False)
            dd = rd['expr_preds'].float() - r0['expr_preds'].float()
            m = pgm & mk_tgt[pg]
            pv = (dd * m).reshape(-1)
            tv = (dv_tgt[pg] * m).reshape(-1)
            cos = (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8)
            l_pig = lam_pig * (1.0 - cos)

            l_iso = 0.0
            if lam_iso > 0.0 and distant_bg:
                bg_id = int(distant_bg[rng.integers(0, len(distant_bg))])
                pg8, pe8, pgm8, pkpm8 = pg[:8], pe[:8], pgm[:8], pkpm[:8]
                bg_t = torch.full((8,), bg_id, dtype=torch.long, device=DEV)
                z_t = torch.zeros(8, dtype=torch.long, device=DEV)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    t0 = teacher(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=z_t, skip_decoders=False)
                    td = teacher(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=bg_t, skip_decoders=False)
                    d_teach = (td['expr_preds'].float() - t0['expr_preds'].float())
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    rbg = model(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=bg_t, skip_decoders=False)
                d_cur = rbg['expr_preds'].float() - r0['expr_preds'].float()[:8]
                l_iso = lam_iso * (((d_cur - d_teach) ** 2) * pgm8).sum() / (pgm8.sum() + 1e-8)

            loss = l_hum + l_pig + l_iso
            loss.backward()

            with torch.no_grad():
                for i, (_, p) in enumerate(named_tr):
                    if p.grad is not None:
                        g2 = p.grad.detach().float() ** 2
                        s_ema[i].mul_(0.98).add_(g2, alpha=0.02)
                if step > 20 and mode == 'xenosf':
                    for gname, l0, la in [('lora_A', 3.0, 0.15), ('lora_B', 1.0, 0.05)]:
                        idxs = [i for i, (n, _) in enumerate(named_tr) if grp3_of(n) == gname]
                        num = sum(float((s_ema[i] * M_cur[i]).sum()) for i in idxs)
                        ns = math.sqrt(sum(float((s_ema[i] * s_ema[i]).sum()) for i in idxs) + 1e-30)
                        nm = math.sqrt(sum(float((M_cur[i] * M_cur[i]).sum()) for i in idxs) + 1e-30)
                        O_g = num / (ns * nm + 1e-30)
                        lam_g = 4.0 * l0 * max(O_g * (1.0 - O_g), 0.05)
                        s_mean_g = sum(float(s_ema[i].sum()) for i in idxs) / max(1, sum(s_ema[i].numel() for i in idxs))
                        for i in idxs:
                            p = named_tr[i][1]
                            if p.grad is None:
                                continue
                            si_n = s_ema[i] / (s_mean_g + 1e-12)
                            kappa = si_n / (si_n + lam_g * M_cur[i] + 1e-12)
                            g_raw = p.grad.detach().float()
                            g_filt = g_raw * kappa
                            g_filt = g_filt * ((g_raw.norm() + 1e-12) / (g_filt.norm() + 1e-12))
                            p.grad.copy_(g_filt.to(p.grad.dtype))
                            p.grad.add_((la * mu * M_cur[i] * (p - theta_star[i])).to(p.grad.dtype))
                if mode == 'xenosf' and step % 50 == 0:
                    cur_hl = eval_human_mlm()
                    rel = (cur_hl - base_hum_mlm) / (base_hum_mlm + 1e-8)
                    if rel > 0.02:
                        mu = min(4.0, mu * 1.5)
                    elif rel < 0.005:
                        mu = max(0.25, mu * 0.8)

            torch.nn.utils.clip_grad_norm_([p for _, p in named_tr], 1.0)
            opt.step()

    def score_sig(delta, ok, gene_to_val, eval_syms):
        xs, ys = [], []
        for s in eval_syms:
            gid = vocab_up.get(s.upper().strip(), -1)
            val = gene_to_val.get(s, np.nan)
            if 0 <= gid < len(delta) and ok[gid] and np.isfinite(val) and abs(val) > 1e-9:
                xs.append(float(delta[gid]))
                ys.append(float(val))
        xs, ys = np.array(xs), np.array(ys)
        if len(xs) < 20 or len(np.unique(ys > 0)) < 2:
            return np.nan, np.nan, np.nan, len(xs)
        rho = float(spearmanr(xs, ys).statistic)
        auc_all = float(roc_auc_score((ys > 0).astype(int), xs))
        k = min(100, len(xs))
        idxk = np.argsort(np.abs(ys))[-k:]
        auc_top = float(roc_auc_score((ys[idxk] > 0).astype(int), xs[idxk])) if len(np.unique(ys[idxk] > 0)) == 2 else auc_all
        return round(rho, 4), round(auc_all, 4), round(auc_top, 4), len(xs)

    # =========================================================================
    # SUITE B: CROSS-DRUG-CLASS PROOF — WET-LAB PORCINE PAM JAK INHIBITOR (TOFA)
    # =========================================================================
    print("\n================ SUITE B: CROSS-DRUG-CLASS JAKi (PAM TOF1000) ================", flush=True)
    tofa_name = 'Tofacitinib (CP-690550) Citrate'
    ruxo_name = 'Ruxolitinib (INCB018424)'
    baric_name = 'Baricitinib (LY3009104, INCB028050)'
    mep_name = 'Meprednisone'

    pam_syms = sorted([s for s in pam.index if s in vocab_up and np.isfinite(pam.loc[s, 'log2FC_TOF1000'])])
    pam_A, pam_B = a216.half_split(set(pam_syms))
    pam_tof1000_map = {s: float(pam.loc[s, 'log2FC_TOF1000']) for s in pam_syms}
    pam_tof100_map = {s: float(pam.loc[s, 'log2FC_TOF100']) for s in pam_syms}
    pam_mpl100_map = {s: float(pam.loc[s, 'log2FC_MPL100']) for s in pam_syms}
    ranked_pam_A = sorted(pam_A, key=lambda s: -abs(pam_tof1000_map[s]))
    tof_anchor_400 = set(ranked_pam_A[:400])

    dv_tof = torch.zeros(VV, device=DEV)
    mk_tof = torch.zeros(VV, dtype=torch.bool, device=DEV)
    for s in tof_anchor_400:
        gid = vocab_up[s]
        if gid < VV:
            dv_tof[gid] = pam_tof1000_map[s]
            mk_tof[gid] = True

    suiteB_rows = []
    for mode in ['zeroshot', 'adamw', 'xenosf']:
        ta = time.time()
        train_generic(mode, comp_all[tofa_name], dv_tof, mk_tof, seed=SEED)
        model.eval()
        rng_e = np.random.default_rng(999)
        d_tof, ok_tof = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[tofa_name], bs=32, cap=400, rng=rng_e)
        d_rux, ok_rux = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[ruxo_name], bs=32, cap=400, rng=rng_e)
        d_bar, ok_bar = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[baric_name], bs=32, cap=400, rng=rng_e)
        d_mep, ok_mep = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=400, rng=rng_e)

        r_t1000, a_t1000, atop_t1000, n_ev = score_sig(d_tof, ok_tof, pam_tof1000_map, sorted(pam_B))
        r_t100,  a_t100,  atop_t100,  _    = score_sig(d_tof, ok_tof, pam_tof100_map,  sorted(pam_B))
        r_rux,   a_rux,   atop_rux,   _    = score_sig(d_rux, ok_rux, pam_tof1000_map, sorted(pam_B))
        r_bar,   a_bar,   atop_bar,   _    = score_sig(d_bar, ok_bar, pam_tof1000_map, sorted(pam_B))
        # Spillover: does MEP falsely predict TOF1000?
        r_mep_sp, _, _, _ = score_sig(d_mep, ok_mep, pam_tof1000_map, sorted(pam_B))
        h_drho = eval_human_delta_rho()
        row = {
            'method': mode, 'sec': round(time.time() - ta, 1), 'n_eval': n_ev,
            'TOF1000_rho': r_t1000, 'TOF1000_auc': a_t1000, 'TOF1000_auc100': atop_t1000,
            'TOF100_rho': r_t100, 'TOF100_auc100': atop_t100,
            'Unseen_RUXO_rho': r_rux, 'Unseen_BARIC_rho': r_bar,
            'MEP_spillover_rho': r_mep_sp,
            'JAK_spec_gap': round(r_t1000 - r_mep_sp, 4),
            'hum_delta_ret_pct': round(h_drho / (base_hum_drho + 1e-8) * 100.0, 1),
        }
        suiteB_rows.append(row)
        print(f"[SuiteB {mode:8s}] TOF1000={r_t1000:+.3f}(AUC {a_t1000:.3f}, top100 {atop_t1000:.3f}) "
              f"| TOF100={r_t100:+.3f} | RUXO={r_rux:+.3f} | BARIC={r_bar:+.3f} "
              f"| MEP_spill={r_mep_sp:+.3f}(gap={row['JAK_spec_gap']:+.3f}) | HumRet={row['hum_delta_ret_pct']:.0f}%",
              flush=True)

    df_B = pd.DataFrame(suiteB_rows)
    df_B.to_csv(OUT_DIR / 'suiteB_jaki_crossclass.csv', index=False)

    # =========================================================================
    # SUITE C: MULTI-SPECIES MAMMALIAN GENERALITY (CREEDS: MOUSE & RAT)
    # =========================================================================
    print("\n================ SUITE C: MULTI-SPECIES CREEDS (MOUSE & RAT) ================", flush=True)
    creeds = json.loads((BASE / 'data/creeds/single_drug.json').read_text())
    target_cases = [
        ('mouse', 'drug:3466', 'Resveratrol'),
        ('mouse', 'drug:3442', 'Curcumin'),
        ('mouse', 'drug:3432', 'Quercetin'),
        ('rat',   'drug:3409', 'Quercetin'),
    ]
    creeds_by_id = {r['id']: r for r in creeds}
    # Off-target control drug for spillover check
    ctrl_drug_name = 'Meprednisone'

    suiteC_rows = []
    for sp, cid, dname in target_cases:
        rec = creeds_by_id[cid]
        cname = comp_low[dname.lower()]
        # Build signed gene map from up_genes and down_genes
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

        for mode in ['zeroshot', 'adamw', 'xenosf']:
            ta = time.time()
            train_generic(mode, comp_all[cname], dv_sp, mk_sp, seed=SEED)
            model.eval()
            rng_e = np.random.default_rng(999)
            d_tgt, ok_tgt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[cname], bs=32, cap=400, rng=rng_e)
            d_ctl, ok_ctl = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[ctrl_drug_name], bs=32, cap=400, rng=rng_e)
            r_ev, a_ev, _, n_ev = score_sig(d_tgt, ok_tgt, gmap, sorted(sp_B))
            r_sp, _, _, _ = score_sig(d_ctl, ok_ctl, gmap, sorted(sp_B))
            h_drho = eval_human_delta_rho()
            row = {
                'species': sp, 'creeds_id': cid, 'drug': dname, 'method': mode,
                'n_anchor': len(sp_A), 'n_eval': n_ev,
                'eval_rho': r_ev, 'eval_auc': a_ev,
                'spillover_rho': r_sp, 'spec_gap': round(r_ev - r_sp, 4),
                'hum_delta_ret_pct': round(h_drho / (base_hum_drho + 1e-8) * 100.0, 1),
                'sec': round(time.time() - ta, 1),
            }
            suiteC_rows.append(row)
            print(f"[SuiteC {sp:5s} {dname:11s} {mode:8s}] nA={len(sp_A)} nB={n_ev} | "
                  f"rho={r_ev:+.3f}(AUC {a_ev:.3f}) | spill={r_sp:+.3f}(gap={row['spec_gap']:+.3f}) | HumRet={row['hum_delta_ret_pct']:.0f}%",
                  flush=True)

    df_C = pd.DataFrame(suiteC_rows)
    df_C.to_csv(OUT_DIR / 'suiteC_multispecies_creeds.csv', index=False)
    print("\n=== SUITE B & C COMPLETE ===", flush=True)


if __name__ == '__main__':
    main()
