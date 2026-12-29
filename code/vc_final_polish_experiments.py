# -*- coding: utf-8 -*-
"""Final Polish High-Impact Dry-Lab Validation (~3.5 min on RTX 5090):
  1. New Mammalian Species (6-Species Benchmark):
     - Rhesus Macaque (Macaca mulatta, GSE197095, Rapamycin/Sirolimus)
     - Bovine (Bos taurus, GSE326757, Dexamethasone) + Zero-Shot Cross-Artiodactyl Transfer (Pig -> Cow!)
  2. Per-Donor Blind Wet-Lab Validation (Pig 1, Pig 2, Pig 3 x MPL10nM, MPL100nM)
     + 1,000-resample Bootstrap 95% CIs & Exact Paired Permutation p-values
     + Inflammatory context (MEP+LPS, log2FC_DL.L) & Split-B Bootstrap CIs.
  3. Multi-Dose Pharmacodynamic Monotonicity (all doses of MEP, TRIAM, PRED).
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
DATA_NEW = BASE / 'data/cl/geo_new'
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


def boot_ci_rho(x, y, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = spearmanr(x[idx], y[idx]).statistic
        if np.isfinite(r):
            vals.append(r)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_perm_p(x_new, x_old, y, n_perm=1000, seed=42):
    rng = np.random.default_rng(seed)
    obs = spearmanr(x_new, y).statistic - spearmanr(x_old, y).statistic
    ge = 0
    for _ in range(n_perm):
        swap = rng.random(len(y)) < 0.5
        a = np.where(swap, x_old, x_new)
        b = np.where(swap, x_new, x_old)
        diff = spearmanr(a, y).statistic - spearmanr(b, y).statistic
        if diff >= obs:
            ge += 1
    return float((ge + 1) / (n_perm + 1))


def score_top_auc(delta, ok, gmap, vocab_up, topk=100):
    xs, ys, gs = [], [], []
    for g, v in gmap.items():
        gid = vocab_up.get(g.upper().strip(), -1)
        if 0 <= gid < len(delta) and ok[gid] and np.isfinite(v):
            xs.append(float(delta[gid]))
            ys.append(float(v))
            gs.append(g.upper().strip())
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) < 2 * topk:
        topk = max(10, len(xs) // 4)
    rho = float(spearmanr(xs, ys).statistic)
    order = np.argsort(ys)
    dn_idx, up_idx = order[:topk], order[-topk:]
    sel_x = np.concatenate([xs[dn_idx], xs[up_idx]])
    sel_y = np.concatenate([np.zeros(topk), np.ones(topk)])
    auc = float(roc_auc_score(sel_y, sel_x))
    return rho, auc, xs, ys, gs


def main():
    t0 = time.time()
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

    # Find exact Rapamycin / Sirolimus and Dexamethasone names in Tahoe drug table
    def find_comp(cands):
        for cand in cands:
            if cand.lower() in comp_low:
                return comp_low[cand.lower()]
        for cand in cands:
            for k, orig in comp_low.items():
                if cand.lower() in k:
                    return orig
        return None

    rap_name = find_comp(['Rapamycin', 'Sirolimus', 'Everolimus', 'Temsirolimus'])
    dex_name = find_comp(['Dexamethasone', 'Meprednisone', 'Triamcinolone Acetonide'])
    mep_name = find_comp(['Meprednisone'])
    triam_name = find_comp(['Triamcinolone Acetonide'])
    pred_name = find_comp(['Prednisone', 'Prednisolone'])
    tofa_name = find_comp(['Tofacitinib (CP-690550) Citrate', 'Tofacitinib'])
    print(f"Matched compounds: RAP={rap_name} | DEX={dex_name} | MEP={mep_name} | TRIAM={triam_name} | PRED={pred_name} | TOFA={tofa_name}", flush=True)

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

    def train_model(mode, target_rows, dv_tgt, mk_tgt, steps=250, seed=201):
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
        tgt_set = set(target_rows)
        cos_t = fp_norm @ fp_norm[target_rows[-1]]
        dist_bg = [int(i) for i in range(1, len(fp)) if i not in tgt_set and np.linalg.norm(fp[i]) > 0.1 and float(cos_t[i]) < 0.35]

        opt = torch.optim.AdamW([p for _, p in named_tr], lr=1e-3, weight_decay=0.01)
        rng = np.random.default_rng(seed)
        mu = 1.0
        lam_pig = 2.0 if mode == 'xenosf' else 1.0
        lam_iso = 1.0 if mode == 'xenosf' else 0.0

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
                t_d = td['expr_preds'].float() - t0['expr_preds'].float()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    s0 = model(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=z_t, skip_decoders=False)
                    sd = model(genes=pg8, values=pe8, gen_masks=pgm8, key_padding_mask=pkpm8, drug_ids=bg_t, skip_decoders=False)
                s_d = sd['expr_preds'].float() - s0['expr_preds'].float()
                l_iso = lam_iso * ((s_d - t_d) ** 2 * pgm8).sum() / (pgm8.sum() + 1e-8)

            (l_hum + l_pig + l_iso).backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in named_tr], 1.0)

            if mode == 'xenosf':
                with torch.no_grad():
                    for i, (n, p) in enumerate(named_tr):
                        if p.grad is None:
                            continue
                        g = p.grad.float()
                        s_ema[i].mul_(0.9).add_(g * g, alpha=0.1)
                        s_norm = s_ema[i] / (s_ema[i].mean() + 1e-12)
                        lam_g = (3.0 if 'lora_A' in n else 1.0) * mu
                        kappa = s_norm / (s_norm + lam_g * M_cur[i] + 1e-12)
                        rms_before = g.pow(2).mean().sqrt().clamp_min(1e-12)
                        g_filt = g * kappa
                        rms_after = g_filt.pow(2).mean().sqrt().clamp_min(1e-12)
                        p.grad.copy_((g_filt * (rms_before / rms_after)).to(p.grad.dtype))
                opt.step()
                if step % 25 == 0:
                    cur_mlm = eval_human_mlm()
                    ratio = cur_mlm / (base_hum_mlm + 1e-8)
                    if ratio > 1.03:
                        mu = min(4.0, mu * 1.25)
                    elif ratio < 1.005:
                        mu = max(0.25, mu * 0.90)
            else:
                opt.step()

    # =========================================================================
    # MODULE 1: Per-Donor Blind Wet-Lab PAM Validation + Bootstrap CIs + Dose Monotonicity
    # =========================================================================
    print("\n=== MODULE 1: Pig GC -> Split-B, MEP+LPS, Per-Donor PAM Wet-Lab & Dose Monotonicity ===", flush=True)
    pig_dv_400 = torch.zeros(VV, device=DEV)
    pig_mk_400 = torch.zeros(VV, dtype=torch.bool, device=DEV)
    for s in anchor_400:
        if s in sym2id and sym2id[s] < VV:
            pig_dv_400[sym2id[s]] = maps['log2FC_D.C'][s]
            pig_mk_400[sym2id[s]] = True

    pam_df = pd.read_csv(DATA_NEW / 'pam_per_donor_lfc.csv')
    bov_df = pd.read_csv(DATA_NEW / 'bovine_gse326757_dex_de.csv')
    bov_map = dict(zip(bov_df['gene'].str.upper(), bov_df['lfc']))
    bov_matched = [g for g in bov_map if g in vocab_up]
    bov_A, bov_B = a216.half_split(set(bov_matched))
    bov_eval_map = {g: bov_map[g] for g in bov_B}

    preds_splitb_mep, preds_splitb_triam, preds_meplps = {}, {}, {}
    preds_pam = {c: {} for c in ['MPL10_d1','MPL10_d2','MPL10_d3','MPL10_mean','MPL100_d1','MPL100_d2','MPL100_d3','MPL100_mean']}
    dose_rows = []
    cross_artio_rows = []

    for mode in ['zeroshot', 'adamw', 'xenosf']:
        train_model(mode, comp_all[mep_name], pig_dv_400, pig_mk_400, steps=250, seed=201)
        model.eval()
        rng_e = np.random.default_rng(999)
        dmep, okm = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
        dtri, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[triam_name], bs=32, cap=256, rng=rng_e)
        dpam, okp = a216.delta_signature(model, collate, pam_ds, pam_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)

        # Split-B MEP & TRIAM & MEP+LPS
        eval_b_map_dc = {s.upper(): maps['log2FC_D.C'][s] for s in eval_B if s in maps['log2FC_D.C']}
        eval_b_map_dl = {s.upper(): maps['log2FC_LD.L'][s] for s in eval_B if s in maps.get('log2FC_LD.L', {})}
        r_mep, a_mep, xm, ym, gm_ = score_top_auc(dmep, okm, eval_b_map_dc, vocab_up, topk=250)
        r_tri, a_tri, xt, yt, gt_ = score_top_auc(dtri, okt, eval_b_map_dc, vocab_up, topk=250)
        r_lps, a_lps, xl, yl, gl_ = score_top_auc(dmep, okm, eval_b_map_dl, vocab_up, topk=250) if eval_b_map_dl else (np.nan, np.nan, np.array([]), np.array([]), [])
        preds_splitb_mep[mode] = (xm, ym, r_mep, a_mep, gm_)
        preds_splitb_triam[mode] = (xt, yt, r_tri, a_tri, gt_)
        preds_meplps[mode] = (xl, yl, r_lps, a_lps, gl_)

        # Per-donor PAM blind validation
        for col in preds_pam:
            gmap = dict(zip(pam_df['gene'].str.upper(), pam_df[col]))
            r_p, a_p, xp, yp, gp_ = score_top_auc(dpam, okp, gmap, vocab_up, topk=100)
            preds_pam[col][mode] = (xp, yp, r_p, a_p, gp_)

        # BONUS: Zero-Shot Cross-Artiodactyl Transfer (Pig-anchored -> Bovine Dex, 0 bovine genes seen!)
        r_bov_zs, a_bov_zs, _, _, _ = score_top_auc(dmep, okm, bov_eval_map, vocab_up, topk=100)
        cross_artio_rows.append({'transfer': 'Pig400_ZeroShot_to_BovineDex', 'method': mode,
                                 'eval_rho': round(r_bov_zs, 4), 'eval_auc': round(a_bov_zs, 4)})
        print(f"  [Pig->Bovine ZeroShot {mode:8s}] rho={r_bov_zs:+.3f} AUC100={a_bov_zs:.3f}", flush=True)

        # Multi-dose pharmacodynamic monotonicity
        fkbp5_id = vocab_up.get('FKBP5', -1)
        tsc_id = vocab_up.get('TSC22D3', -1)
        for cname in [mep_name, triam_name, pred_name]:
            if cname is None: continue
            for dose_val, drow in sorted(comp_rows[cname]):
                ddose, okd = a216.delta_signature(model, collate, pb_ds, pb_idx, drow, bs=32, cap=128, rng=np.random.default_rng(999))
                r_d, a_d, _, _, _ = score_top_auc(ddose, okd, eval_b_map_dc, vocab_up, topk=250)
                dose_rows.append({
                    'method': mode, 'drug': cname, 'dose': dose_val,
                    'splitb_rho': round(r_d, 4), 'splitb_auc': round(a_d, 4),
                    'delta_l2': round(float(np.linalg.norm(ddose[okd])), 4),
                    'FKBP5_delta': round(float(ddose[fkbp5_id]), 4) if fkbp5_id >= 0 else np.nan,
                    'TSC22D3_delta': round(float(ddose[tsc_id]), 4) if tsc_id >= 0 else np.nan,
                })

    # Compile Bootstrap 95% CIs & Paired Permutation p-values
    boot_rows = []
    def align_pair(t_new, t_old):
        m_new = {g: (x, y) for x, y, g in zip(t_new[0], t_new[1], t_new[4])}
        m_old = {g: x for x, g in zip(t_old[0], t_old[4])}
        common = sorted(set(m_new) & set(m_old))
        xn = np.array([m_new[g][0] for g in common])
        xo = np.array([m_old[g] for g in common])
        yc = np.array([m_new[g][1] for g in common])
        return xn, xo, yc

    def add_boot(task_name, d_dict):
        for mode in ['zeroshot', 'adamw', 'xenosf']:
            x, y, r, a, gs = d_dict[mode]
            if len(x) < 20: continue
            lo, hi = boot_ci_rho(x, y, n_boot=1000, seed=42)
            p_vs_zs, p_vs_aw = np.nan, np.nan
            if mode == 'xenosf':
                xn, xo, yc = align_pair(d_dict['xenosf'], d_dict['zeroshot'])
                p_vs_zs = paired_perm_p(xn, xo, yc, n_perm=1000, seed=42)
                xn2, xo2, yc2 = align_pair(d_dict['xenosf'], d_dict['adamw'])
                p_vs_aw = paired_perm_p(xn2, xo2, yc2, n_perm=1000, seed=42)
            boot_rows.append({
                'benchmark': task_name, 'method': mode, 'n_genes': len(x),
                'rho': round(r, 4), 'ci95_lo': round(lo, 4), 'ci95_hi': round(hi, 4),
                'auc': round(a, 4),
                'perm_p_vs_zs': round(p_vs_zs, 4) if np.isfinite(p_vs_zs) else np.nan,
                'perm_p_vs_adamw': round(p_vs_aw, 4) if np.isfinite(p_vs_aw) else np.nan,
            })

    add_boot('Pig_PBMC_SplitB_MEP', preds_splitb_mep)
    add_boot('Pig_PBMC_SplitB_TRIAM', preds_splitb_triam)
    add_boot('Pig_PBMC_SplitB_MEP_LPS', preds_meplps)
    for col in preds_pam:
        add_boot(f'WetLab_PAM_{col}', preds_pam[col])

    pd.DataFrame(boot_rows).to_csv(OUT_DIR / 'final_per_donor_wetlab_and_bootstrap.csv', index=False)
    pd.DataFrame(dose_rows).to_csv(OUT_DIR / 'final_dose_monotonicity.csv', index=False)
    print(pd.DataFrame(boot_rows)[['benchmark','method','rho','ci95_lo','ci95_hi','auc','perm_p_vs_zs']].to_string(index=False), flush=True)

    # =========================================================================
    # MODULE 2: New Mammalian Species (Rhesus Macaque GSE197095 & Bovine GSE326757)
    # =========================================================================
    print("\n=== MODULE 2: Rhesus Macaque (Rapamycin) & Bovine (Dexamethasone) ===", flush=True)
    mac_df = pd.read_csv(DATA_NEW / 'macaque_gse197095_rapamycin_de.csv')
    mac_map = dict(zip(mac_df['gene'].str.upper(), mac_df['lfc']))
    mac_matched = [g for g in mac_map if g in vocab_up]

    new_sp_rows = list(cross_artio_rows)
    cohorts = [
        ('Rhesus_Macaque', 'GSE197095', 'Rapamycin', rap_name, mep_name, mac_map, mac_matched),
        ('Bovine', 'GSE326757', 'Dexamethasone', dex_name, tofa_name, bov_map, bov_matched),
    ]
    for sp, gse, dlabel, cname, ctl_name, gmap, matched in cohorts:
        sp_A, sp_B = a216.half_split(set(matched))
        ranked_spA = sorted(sp_A, key=lambda s: -abs(gmap[s]))[:400]
        dv_sp = torch.zeros(VV, device=DEV)
        mk_sp = torch.zeros(VV, dtype=torch.bool, device=DEV)
        for s in ranked_spA:
            gid = vocab_up[s]
            if gid < VV:
                dv_sp[gid] = gmap[s]
                mk_sp[gid] = True
        ev_map = {g: gmap[g] for g in sp_B}
        for mode in ['zeroshot', 'adamw', 'xenosf']:
            train_model(mode, comp_all[cname], dv_sp, mk_sp, steps=200, seed=201)
            model.eval()
            rng_e = np.random.default_rng(999)
            dt, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[cname], bs=32, cap=256, rng=rng_e)
            dc, okc = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[ctl_name], bs=32, cap=256, rng=rng_e)
            r_ev, a_ev, xe, ye, _ = score_top_auc(dt, okt, ev_map, vocab_up, topk=100)
            r_sp, _, _, _, _ = score_top_auc(dc, okc, ev_map, vocab_up, topk=100)
            lo, hi = boot_ci_rho(xe, ye, n_boot=500, seed=42)
            hd = eval_human_drho()
            row = {
                'transfer': f'{sp}_{gse}_{dlabel}', 'species': sp, 'gse': gse, 'drug': dlabel,
                'matched_comp': cname, 'method': mode, 'n_anchor': len(ranked_spA), 'n_eval': len(xe),
                'eval_rho': round(r_ev, 4), 'ci95_lo': round(lo, 4), 'ci95_hi': round(hi, 4),
                'eval_auc': round(a_ev, 4), 'spillover_rho': round(r_sp, 4),
                'spec_gap': round(r_ev - r_sp, 4),
                'hum_delta_ret_pct': round(hd / (base_hum_drho + 1e-8) * 100.0, 1),
            }
            new_sp_rows.append(row)
            print(f"  [{sp:14s} {gse} {dlabel:13s} {mode:8s}] rho={r_ev:+.3f} [{lo:+.3f},{hi:+.3f}] "
                  f"AUC100={a_ev:.3f} gap={row['spec_gap']:+.3f} HumRet={row['hum_delta_ret_pct']:.0f}%", flush=True)

    pd.DataFrame(new_sp_rows).to_csv(OUT_DIR / 'final_macaque_bovine_validation.csv', index=False)
    print(f"\n=== ALL FINAL POLISH EXPERIMENTS COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == '__main__':
    main()
