# -*- coding: utf-8 -*-
"""B1 + B2 + B3 Final Reviewer-Proof Bonus Suite (~4.5 min on RTX 5090):
  B1: Label-Permutation Negative Control (AdamW vs XCEL under shuffled 400-gene labels).
  B2: Unlabeled Target Baseline Cell Budget Stress Test (M in {16, 64, 256, 1024} cells).
  B3: Reversed-Order Sequential CL (T0 Human -> T1 Pig JAKi -> T2 Pig GC: AdamW vs XCEL).
"""
import importlib.util
import sys
import time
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


def score_sig(delta, ok, gmap, vocab_up, topk=100):
    xs, ys = [], []
    for g, v in gmap.items():
        gid = vocab_up.get(g.upper().strip(), -1)
        if 0 <= gid < len(delta) and ok[gid] and np.isfinite(v):
            xs.append(float(delta[gid]))
            ys.append(float(v))
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) < 20:
        return np.nan, np.nan, np.nan, len(xs)
    rho = float(spearmanr(xs, ys).statistic)
    auc_all = float(roc_auc_score((ys > 0).astype(int), xs)) if len(np.unique(ys > 0)) == 2 else np.nan
    k = min(topk, len(xs) // 4)
    order = np.argsort(ys)
    sel_x = np.concatenate([xs[order[:k]], xs[order[-k:]]])
    sel_y = np.concatenate([np.zeros(k), np.ones(k)])
    auc_k = float(roc_auc_score(sel_y, sel_x))
    return round(rho, 4), round(auc_all, 4), round(auc_k, 4), len(xs)


def main():
    t0 = time.time()
    maps, sym2id, _ = a216.load_pig_maps()
    sym2id_up = {s.upper().strip(): i for s, i in sym2id.items()}
    all_syms = set(maps['log2FC_D.C'])
    anchor_A, eval_B = a216.half_split(all_syms)
    ranked_A = sorted(anchor_A, key=lambda s: -abs(maps['log2FC_D.C'].get(s, 0.0)))
    anchor_400 = sorted(ranked_A[:400])
    eval_b_dc = {s.upper(): maps['log2FC_D.C'][s] for s in eval_B if s in maps['log2FC_D.C']}

    # Load wet-lab PAM TOF1000 DE for B3
    wl_path = BASE / 'results/vc_cl_explore/wetlab_pam_tof1000_de.csv'
    wl_df = pd.read_csv(wl_path)
    tof_map = {str(r['gene']).upper().strip(): float(r['log2FC_TOF1000']) for _, r in wl_df.iterrows() if np.isfinite(r['log2FC_TOF1000'])}
    tof_A, tof_B = a216.half_split(set(tof_map.keys()))
    tof_400 = sorted(tof_A, key=lambda s: -abs(tof_map[s]))[:400]
    tof_eval_b = {s: tof_map[s] for s in tof_B}

    drug_mat, dmap = tf.build_drug_table()
    tf.DRUG_TABLE = (drug_mat, dmap)
    comp_rows = {}
    for k, v in dmap.items():
        comp, dd = k.rsplit('|', 1)
        comp_rows.setdefault(comp.strip(), []).append((float(dd), v))
    comp_max = {c: max(vs)[1] for c, vs in comp_rows.items()}
    comp_all = {c: sorted(v for _, v in vs) for c, vs in comp_rows.items()}
    comp_low = {c.lower(): c for c in comp_max}

    def find_comp(cands):
        for cand in cands:
            if cand.lower() in comp_low:
                return comp_low[cand.lower()]
        for cand in cands:
            for k, orig in comp_low.items():
                if cand.lower() in k:
                    return orig
        return None

    mep_name = find_comp(['Meprednisone'])
    triam_name = find_comp(['Triamcinolone Acetonide'])
    tofa_name = find_comp(['Tofacitinib (CP-690550) Citrate', 'Tofacitinib'])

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
    pam_ds, _ = tf.ds_from_h5ad(str(BASE / 'data/cl/e18_pam.h5ad'), vocab)
    pam_idx = np.arange(len(pam_ds))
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

    def run_adapt(mode, target_rows, dv_tgt, mk_tgt, tgt_ds, cell_pool=None, steps=200, seed=201, reset=True):
        if reset:
            tf.load_lora_into(model, base_lora_sd)
        model.train()
        for n, p in model.named_parameters():
            if mode == 'xcel':
                p.requires_grad_((n in name2m_g3) and ('chem_encoder' not in n))
            else:
                p.requires_grad_(n in name2m_g3)
        named_tr = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        M_cur = [name2m_g3[n] for n, _ in named_tr]
        s_ema = [torch.zeros_like(p, dtype=torch.float32) for _, p in named_tr]
        tgt_set = set(target_rows)
        cos_t = fp_norm @ fp_norm[target_rows[-1]]
        dist_bg = [int(i) for i in range(1, len(fp)) if i not in tgt_set and np.linalg.norm(fp[i]) > 0.1 and float(cos_t[i]) < 0.35]
        opt = torch.optim.AdamW([p for _, p in named_tr], lr=1e-3, weight_decay=0.01)
        rng = np.random.default_rng(seed)
        mu = 1.0
        lam_pig = 2.0 if mode == 'xcel' else 1.0
        pool = np.arange(len(tgt_ds)) if cell_pool is None else np.asarray(cell_pool)

        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            hidx = rng.choice(len(hum_ds), 4, replace=False)
            hb = collate([hum_ds[int(i)] for i in hidx])
            hg, he, htgt, hgm = hb['gene'].to(DEV), hb['expr'].to(DEV), hb['expr_target'].to(DEV), hb['gen_mask'].to(DEV)
            hdids = torch.tensor([int(hum_dids[int(i)]) for i in hidx], dtype=torch.long, device=DEV)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hout = model(genes=hg, values=he, gen_masks=hgm, key_padding_mask=~hg.eq(tf.PAD_ID), drug_ids=hdids, skip_decoders=False)
                l_hum = L_HUM_W * ((hout['expr_preds'].float() - htgt.float()) ** 2 * hgm).sum() / (hgm.sum() + 1e-8)

            pidx = rng.choice(pool, 16, replace=(len(pool) < 16))
            pb = collate([tgt_ds[int(i)] for i in pidx])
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
            l_pig = lam_pig * (1.0 - (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8))

            l_extra = 0.0
            if mode == 'xcel' and dist_bg:
                bg_id = int(dist_bg[rng.integers(0, len(dist_bg))])
                pg8, pe8, pgm8, pkpm8 = pg[:8], pe[:8], pgm[:8], pkpm[:8]
                bg_t = torch.full((8,), bg_id, dtype=torch.long, device=DEV)
                z_t = torch.zeros(8, dtype=torch.long, device=DEV)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    t0 = teacher(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=z_t, skip_decoders=False)
                    td = teacher(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=bg_t, skip_decoders=False)
                t_d = td['expr_preds'].float() - t0['expr_preds'].float()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    s0 = model(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=z_t, skip_decoders=False)
                    sd = model(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=bg_t, skip_decoders=False)
                s_d = sd['expr_preds'].float() - s0['expr_preds'].float()
                l_extra = 1.0 * ((s_d - t_d) ** 2 * pgm8).sum() / (pgm8.sum() + 1e-8)

            (l_hum + l_pig + l_extra).backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in named_tr], 1.0)
            if mode == 'xcel':
                with torch.no_grad():
                    for i, (n, p) in enumerate(named_tr):
                        if p.grad is None: continue
                        g = p.grad.float()
                        s_ema[i].mul_(0.9).add_(g * g, alpha=0.1)
                        s_norm = s_ema[i] / (s_ema[i].mean() + 1e-12)
                        lam_g = (3.0 if 'lora_A' in n else 1.0) * mu
                        kappa = s_norm / (s_norm + lam_g * M_cur[i] + 1e-12)
                        rms_b = g.pow(2).mean().sqrt().clamp_min(1e-12)
                        g_f = g * kappa
                        rms_a = g_f.pow(2).mean().sqrt().clamp_min(1e-12)
                        p.grad.copy_((g_f * (rms_b / rms_a)).to(p.grad.dtype))
                opt.step()
                if step % 25 == 0:
                    r = eval_human_mlm() / (base_hum_mlm + 1e-8)
                    if r > 1.03: mu = min(4.0, mu * 1.25)
                    elif r < 1.005: mu = max(0.25, mu * 0.90)
            else:
                opt.step()

    # Build true & permuted 400-gene GC anchor vectors
    dv_gc = torch.zeros(VV, device=DEV)
    mk_gc = torch.zeros(VV, dtype=torch.bool, device=DEV)
    vals_400 = [maps['log2FC_D.C'][s] for s in anchor_400 if s in sym2id and sym2id[s] < VV]
    ids_400  = [sym2id[s] for s in anchor_400 if s in sym2id and sym2id[s] < VV]
    for gid, val in zip(ids_400, vals_400):
        dv_gc[gid] = val
        mk_gc[gid] = True

    rng_perm = np.random.default_rng(2026)
    perm_vals = rng_perm.permutation(vals_400)
    dv_perm = torch.zeros(VV, device=DEV)
    for gid, val in zip(ids_400, perm_vals):
        dv_perm[gid] = float(val)

    # =========================================================================
    # B1: Label-Permutation Negative Control (AdamW vs XCEL)
    # =========================================================================
    print("\n=== B1: Label-Permutation Negative Control (Shuffled 400-Gene Labels) ===", flush=True)
    b1_rows = []
    for mode in ['adamw', 'xcel']:
        run_adapt(mode, comp_all[mep_name], dv_perm, mk_gc, pb_ds, steps=200, seed=201, reset=True)
        model.eval()
        rng_e = np.random.default_rng(999)
        dmep, okm = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
        r_m, a_m, _, _ = score_sig(dmep, okm, eval_b_dc, vocab_up)
        hret = round(100.0 * eval_human_drho() / (base_hum_drho + 1e-8), 1)
        b1_rows.append({'method': mode, 'perm_MEP_rho': r_m, 'perm_MEP_auc': a_m, 'hum_ret_pct': hret})
        print(f"  [Permuted {mode:5s}] Split-B MEP={r_m:+.4f} (AUC={a_m:.4f}) | HumRet={hret:.1f}%", flush=True)
    pd.DataFrame(b1_rows).to_csv(OUT_DIR / 'exp_b1_permutation_neg_ctrl.csv', index=False)

    # =========================================================================
    # B2: Unlabeled Target Baseline Cell Budget (M in {16, 64, 256, 1024})
    # =========================================================================
    print("\n=== B2: Unlabeled Target Baseline Cell Budget (M = 16, 64, 256, 1024) ===", flush=True)
    b2_rows = []
    rng_pool = np.random.default_rng(555)
    for M in [16, 64, 256, min(1024, len(pb_ds))]:
        pool = rng_pool.choice(len(pb_ds), M, replace=False)
        run_adapt('xcel', comp_all[mep_name], dv_gc, mk_gc, pb_ds, cell_pool=pool, steps=200, seed=201, reset=True)
        model.eval()
        rng_e = np.random.default_rng(999)
        dmep, okm = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
        dtri, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[triam_name], bs=32, cap=256, rng=rng_e)
        dtof, okf = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[tofa_name], bs=32, cap=256, rng=rng_e)
        r_m, a_m, _, _ = score_sig(dmep, okm, eval_b_dc, vocab_up)
        r_t, _, _, _ = score_sig(dtri, okt, eval_b_dc, vocab_up)
        r_f, _, _, _ = score_sig(dtof, okf, eval_b_dc, vocab_up)
        hret = round(100.0 * eval_human_drho() / (base_hum_drho + 1e-8), 1)
        b2_rows.append({'n_unlabeled_cells': M, 'MEP_rho': r_m, 'MEP_auc': a_m,
                        'TRIAM_rho': r_t, 'TOFA_rho': r_f, 'spec_gap': round(r_m - r_f, 4), 'hum_ret_pct': hret})
        print(f"  [Cells M={M:4d}] MEP={r_m:+.3f} (AUC={a_m:.3f}) TRIAM={r_t:+.3f} gap={r_m-r_f:+.3f} HumRet={hret:.1f}%", flush=True)
    pd.DataFrame(b2_rows).to_csv(OUT_DIR / 'exp_b2_cell_budget_scaling.csv', index=False)

    # =========================================================================
    # B3: Reversed-Order Sequential CL (T0 Human -> T1 Pig JAKi -> T2 Pig GC)
    # =========================================================================
    print("\n=== B3: Reversed-Order Sequential CL (T1 Pig JAKi -> T2 Pig GC) ===", flush=True)
    dv_tof = torch.zeros(VV, device=DEV)
    mk_tof = torch.zeros(VV, dtype=torch.bool, device=DEV)
    for s in tof_400:
        gid = vocab_up.get(s, -1)
        if 0 <= gid < VV:
            dv_tof[gid] = tof_map[s]
            mk_tof[gid] = True

    b3_rows = []
    for mode in ['adamw', 'xcel']:
        # Stage 1: Pig JAKi (TOF1000)
        run_adapt(mode, comp_all[tofa_name], dv_tof, mk_tof, pam_ds, steps=200, seed=201, reset=True)
        model.eval()
        rng_e = np.random.default_rng(999)
        dt1, okt1 = a216.delta_signature(model, collate, pam_ds, pam_idx, comp_max[tofa_name], bs=32, cap=256, rng=rng_e)
        _, _, ak_t1_s1, _ = score_sig(dt1, okt1, tof_eval_b, vocab_up)
        hret_s1 = round(100.0 * eval_human_drho() / (base_hum_drho + 1e-8), 1)
        b3_rows.append({'method': mode, 'stage': 'T1_PigJAKi', 'T1_JAKi_auc100': ak_t1_s1, 'T2_GC_rho': np.nan, 'T2_GC_auc': np.nan, 'HumRet_pct': hret_s1})
        print(f"  [{mode:5s} after T1 Pig JAKi] T1_JAKi_AUC100={ak_t1_s1:.3f} | HumRet={hret_s1:.1f}%", flush=True)

        # Stage 2: Pig GC (MEP) continuing from T1 checkpoint (reset=False)
        run_adapt(mode, comp_all[mep_name], dv_gc, mk_gc, pb_ds, steps=200, seed=201, reset=False)
        model.eval()
        rng_e = np.random.default_rng(999)
        dt2, okt2 = a216.delta_signature(model, collate, pam_ds, pam_idx, comp_max[tofa_name], bs=32, cap=256, rng=rng_e)
        dm2, okm2 = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
        _, _, ak_t1_s2, _ = score_sig(dt2, okt2, tof_eval_b, vocab_up)
        r_gc_s2, a_gc_s2, _, _ = score_sig(dm2, okm2, eval_b_dc, vocab_up)
        hret_s2 = round(100.0 * eval_human_drho() / (base_hum_drho + 1e-8), 1)
        b3_rows.append({'method': mode, 'stage': 'T2_PigGC', 'T1_JAKi_auc100': ak_t1_s2, 'T2_GC_rho': r_gc_s2, 'T2_GC_auc': a_gc_s2, 'HumRet_pct': hret_s2})
        print(f"  [{mode:5s} after T2 Pig GC  ] T1_JAKi_AUC100={ak_t1_s2:.3f} | T2_GC={r_gc_s2:+.3f}(AUC={a_gc_s2:.3f}) | HumRet={hret_s2:.1f}%", flush=True)

    pd.DataFrame(b3_rows).to_csv(OUT_DIR / 'exp_b3_reversed_seq_cl.csv', index=False)
    print(f"\n=== ALL B1+B2+B3 BONUS EXPERIMENTS COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == '__main__':
    main()
