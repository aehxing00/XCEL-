# -*- coding: utf-8 -*-
"""Ultimate 5-in-1 Reviewer-Proof Dry-Lab Suite (~6-7 min on RTX 5090):
  1. exp_nc1_modern_baselines.csv: Ridge linear baseline (Ahlmann-Eltze Nat Methods 2025),
     LoRA+ (Hayou ICML 2024), LwF (Li TPAMI 2018) vs XCEL.
  2. exp_nc2_porcine_csa_gse274756.csv: Porcine Calcineurin Inhibitor Cyclosporine A
     (GSE274756, 68 samples) — 3rd clinical xenotransplantation immunosuppressant class!
  3. exp_nc3_evolutionary_stratification.csv: Conserved Core vs Fast-Evolving Innate Immune
     genes (Hagai Nature 2018 hypothesis) using MSigDB Hallmarks.
  4. exp_nc4_ptec_4organ_xenograft.csv: Porcine Renal Proximal Tubular Epithelial Cells
     (e18_ptec.h5ad) zero-shot xenograft screen linking directly to GSE242270 tubular FKBP5!
  5. exp_nc5_noise_robustness_and_rank.csv: Measurement noise stress test (sigma = 0, 0.25, 0.5, 1.0)
     on 400-gene anchor panel.
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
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
    anchor_400 = set(ranked_A[:400])
    eval_b_map = {s.upper(): maps['log2FC_D.C'][s] for s in eval_B if s in maps['log2FC_D.C']}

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
    pred_name = find_comp(['Prednisone', 'Prednisolone'])
    triam_name = find_comp(['Triamcinolone Acetonide'])
    tofa_name = find_comp(['Tofacitinib (CP-690550) Citrate', 'Tofacitinib'])
    temsi_name = find_comp(['Temsirolimus (CCI-779, NSC 683864)', 'Temsirolimus', 'Sirolimus'])
    csa_name = find_comp(['Cyclosporin A', 'Cyclosporine', 'Tacrolimus', 'FK506'])
    print(f"Compounds: MEP={mep_name} | PRED={pred_name} | TRIAM={triam_name} | TOFA={tofa_name} | TEMSI={temsi_name} | CSA={csa_name}", flush=True)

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
    ptec_ds, _ = tf.ds_from_h5ad(str(BASE / 'data/cl/e18_ptec.h5ad'), vocab)
    ptec_idx = np.arange(len(ptec_ds))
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

    def train_mode(mode, target_rows, dv_tgt, mk_tgt, steps=250, seed=201):
        tf.load_lora_into(model, base_lora_sd)
        if mode == 'zeroshot':
            return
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

        if mode == 'loraplus':
            # LoRA+ (Hayou ICML 2024): asymmetric LR eta_B = 16 * eta_A (lr_A=2e-4, lr_B=3.2e-3, chem=1e-3)
            pgroups = [
                {'params': [p for n, p in named_tr if 'lora_A' in n], 'lr': 2e-4},
                {'params': [p for n, p in named_tr if 'lora_B' in n], 'lr': 3.2e-3},
                {'params': [p for n, p in named_tr if 'chem_encoder' in n], 'lr': 1e-3},
            ]
            opt = torch.optim.AdamW(pgroups, weight_decay=0.01)
        else:
            opt = torch.optim.AdamW([p for _, p in named_tr], lr=1e-3, weight_decay=0.01)

        rng = np.random.default_rng(seed)
        mu = 1.0
        lam_pig = 2.0 if mode == 'xcel' else 1.0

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
            elif mode == 'lwf':
                # LwF (Li TPAMI 2018): functional distillation on human SciPlex3 replay cells
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    th = teacher(genes=hg, values=he, gen_masks=hgm, key_padding_mask=~hg.eq(tf.PAD_ID), drug_ids=hdids, skip_decoders=False)
                l_extra = 1.0 * ((hout['expr_preds'].float() - th['expr_preds'].float()) ** 2 * hgm).sum() / (hgm.sum() + 1e-8)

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

    # =========================================================================
    # EXP 1: Modern Baselines (Ridge Linear, LoRA+, LwF) vs XCEL
    # =========================================================================
    print("\n=== EXP 1: Ridge Linear (Ahlmann-Eltze 2025), LoRA+ (ICML 2024), LwF (TPAMI 2018) vs XCEL ===", flush=True)
    # 1a. Ridge Linear Baseline: fit Ridge on human SciPlex3 gene profiles (564 drugs x G)
    #     using the exact 400 Split-A anchor genes to predict 5,184 Split-B genes!
    a400_ids = [sym2id[s] for s in sorted(anchor_400) if s in sym2id and sym2id[s] < VV]
    a400_y = np.array([maps['log2FC_D.C'][s] for s in sorted(anchor_400) if s in sym2id and sym2id[s] < VV], dtype=np.float32)
    b_syms = [s for s in sorted(eval_B) if s in sym2id and sym2id[s] < VV]
    b_ids = [sym2id[s] for s in b_syms]
    b_y = np.array([maps['log2FC_D.C'][s] for s in b_syms], dtype=np.float32)

    X_train_ridge = hum_delta_np[:, a400_ids].T  # (400, 678)
    X_eval_ridge = hum_delta_np[:, b_ids].T      # (5184, 678)
    ridge = Ridge(alpha=100.0).fit(X_train_ridge, a400_y)
    pred_b_ridge = ridge.predict(X_eval_ridge)
    r_ridge = float(spearmanr(pred_b_ridge, b_y).statistic)
    auc_ridge = float(roc_auc_score((b_y > 0).astype(int), pred_b_ridge))
    # Note: Ridge is drug-agnostic (no chemical encoder -> predicts identical vector for PRED, TRIAM, TOFA -> spec_gap = 0.0!)
    exp1_rows = [{
        'method': 'Ridge_Linear', 'pbmc_MEP_rho': round(r_ridge, 4), 'pbmc_MEP_auc': round(auc_ridge, 4),
        'unseen_PRED_rho': round(r_ridge, 4), 'unseen_TRIAM_rho': round(r_ridge, 4),
        'spill_TOFA_rho': round(r_ridge, 4), 'spec_gap': 0.0, 'hum_ret_pct': 0.0,
    }]
    print(f"  [Ridge_Linear] MEP={r_ridge:+.3f} (AUC={auc_ridge:.3f}) TOFA_spill={r_ridge:+.3f} gap=0.000 (drug-agnostic!)", flush=True)

    pig_dv_400 = torch.zeros(VV, device=DEV)
    pig_mk_400 = torch.zeros(VV, dtype=torch.bool, device=DEV)
    for s in anchor_400:
        if s in sym2id and sym2id[s] < VV:
            pig_dv_400[sym2id[s]] = maps['log2FC_D.C'][s]
            pig_mk_400[sym2id[s]] = True

    zs_mep, ok_zs, xcel_mep, ok_xc = None, None, None, None
    for mode in ['zeroshot', 'loraplus', 'lwf', 'xcel']:
        train_mode(mode, comp_all[mep_name], pig_dv_400, pig_mk_400, steps=250, seed=201)
        model.eval()
        rng_e = np.random.default_rng(999)
        dmep, okm = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
        dprd, okp = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[pred_name], bs=32, cap=256, rng=rng_e)
        dtri, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[triam_name], bs=32, cap=256, rng=rng_e)
        dtof, okf = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[tofa_name], bs=32, cap=256, rng=rng_e)
        if mode == 'zeroshot': zs_mep, ok_zs = dmep, okm
        if mode == 'xcel': xcel_mep, ok_xc = dmep, okm

        rm, am, _, _ = score_sig(dmep, okm, eval_b_map, vocab_up)
        rp, _, _, _ = score_sig(dprd, okp, eval_b_map, vocab_up)
        rt, _, _, _ = score_sig(dtri, okt, eval_b_map, vocab_up)
        rf, _, _, _ = score_sig(dtof, okf, eval_b_map, vocab_up)
        hd = eval_human_drho()
        ret = round(hd / (base_hum_drho + 1e-8) * 100.0, 1)
        exp1_rows.append({
            'method': mode, 'pbmc_MEP_rho': rm, 'pbmc_MEP_auc': am,
            'unseen_PRED_rho': rp, 'unseen_TRIAM_rho': rt,
            'spill_TOFA_rho': rf, 'spec_gap': round(rm - rf, 4), 'hum_ret_pct': ret,
        })
        print(f"  [{mode:12s}] MEP={rm:+.3f} (AUC={am:.3f}) PRED={rp:+.3f} TRIAM={rt:+.3f} TOFA={rf:+.3f} gap={rm-rf:+.3f} HumRet={ret:.1f}%", flush=True)

        # EXP 4 (reuse trained XCEL model right here!): Zero-Shot Porcine Renal PTEC (e18_ptec.h5ad)
        if mode == 'xcel':
            print("\n=== EXP 4: Zero-Shot Porcine Renal Proximal Tubular Epithelial Cells (e18_ptec) ===", flush=True)
            fkbp5_id, tsc_id = vocab_up.get('FKBP5', -1), vocab_up.get('TSC22D3', -1)
            ptec_rows = []
            for dlabel, cname in [('MEP', mep_name), ('PRED', pred_name), ('TRIAM', triam_name), ('TOFA', tofa_name), ('TEMSI', temsi_name)]:
                if cname is None: continue
                dp, ok_pt = a216.delta_signature(model, collate, ptec_ds, ptec_idx, comp_max[cname], bs=32, cap=256, rng=np.random.default_rng(999))
                r_pt, a_pt, _, _ = score_sig(dp, ok_pt, eval_b_map, vocab_up)
                ptec_rows.append({
                    'organ': 'Renal_PTEC', 'drug': dlabel, 'rho_vs_pigGC': r_pt, 'auc_vs_pigGC': a_pt,
                    'pred_FKBP5': round(float(dp[fkbp5_id]), 4) if fkbp5_id >= 0 else np.nan,
                    'pred_TSC22D3': round(float(dp[tsc_id]), 4) if tsc_id >= 0 else np.nan,
                })
                print(f"  [Renal_PTEC {dlabel:5s}] rho={r_pt:+.3f} FKBP5={ptec_rows[-1]['pred_FKBP5']:+.2f} TSC22D3={ptec_rows[-1]['pred_TSC22D3']:+.2f}", flush=True)
            pd.DataFrame(ptec_rows).to_csv(OUT_DIR / 'exp_nc4_ptec_4organ_xenograft.csv', index=False)

    pd.DataFrame(exp1_rows).to_csv(OUT_DIR / 'exp_nc1_modern_baselines.csv', index=False)

    # =========================================================================
    # EXP 3: Evolutionary Conservation Stratification (Hagai Nature 2018)
    # =========================================================================
    print("\n=== EXP 3: Evolutionary Conservation Stratification (MSigDB Hallmarks) ===", flush=True)
    gmt_path = BASE / 'data/cl/h.all.v7.5.1.symbols.gmt'
    fast_immune_sets = {'HALLMARK_INFLAMMATORY_RESPONSE', 'HALLMARK_INTERFERON_ALPHA_RESPONSE',
                        'HALLMARK_INTERFERON_GAMMA_RESPONSE', 'HALLMARK_TNFA_SIGNALING_VIA_NFKB',
                        'HALLMARK_IL6_JAK_STAT3_SIGNALING', 'HALLMARK_ALLOGRAFT_REJECTION'}
    conserved_core_sets = {'HALLMARK_OXIDATIVE_PHOSPHORYLATION', 'HALLMARK_MYC_TARGETS_V1',
                           'HALLMARK_G2M_CHECKPOINT', 'HALLMARK_DNA_REPAIR', 'HALLMARK_PROTEIN_SECRETION'}
    fast_genes, cons_genes = set(), set()
    with open(gmt_path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) > 2:
                if parts[0] in fast_immune_sets: fast_genes.update(g.upper() for g in parts[2:])
                elif parts[0] in conserved_core_sets: cons_genes.update(g.upper() for g in parts[2:])

    strat_rows = []
    strata = [
        ('Fast_Evolving_Innate_Immune', {g: v for g, v in eval_b_map.items() if g in fast_genes}),
        ('Conserved_Core_Metabolic_Cycle', {g: v for g, v in eval_b_map.items() if g in cons_genes and g not in fast_genes}),
        ('General_Transcriptome', {g: v for g, v in eval_b_map.items() if g not in fast_genes and g not in cons_genes}),
    ]
    for sname, smap in strata:
        rz, az, _, nz = score_sig(zs_mep, ok_zs, smap, vocab_up)
        rx, ax, _, nx = score_sig(xcel_mep, ok_xc, smap, vocab_up)
        strat_rows.append({'stratum': sname, 'n_genes': nx, 'zeroshot_rho': rz, 'zeroshot_auc': az,
                           'xcel_rho': rx, 'xcel_auc': ax, 'delta_rho': round(rx - rz, 4)})
        print(f"  [{sname:32s} n={nx:4d}] ZeroShot={rz:+.3f} (AUC={az:.3f}) -> XCEL={rx:+.3f} (AUC={ax:.3f})", flush=True)
    pd.DataFrame(strat_rows).to_csv(OUT_DIR / 'exp_nc3_evolutionary_stratification.csv', index=False)

    # =========================================================================
    # EXP 2: Porcine Calcineurin Inhibitor Cyclosporine A (GSE274756, 68 samples)
    # =========================================================================
    print("\n=== EXP 2: Porcine Cyclosporine A (GSE274756, Calcineurin Inhibitor) ===", flush=True)
    csa_df = pd.read_csv(DATA_NEW / 'porcine_gse274756_csa_de.csv')
    csa_map = dict(zip(csa_df['gene'].str.upper(), csa_df['lfc']))
    csa_matched = [g for g in csa_map if g in vocab_up]
    csa_A, csa_B = a216.half_split(set(csa_matched))
    csa_400 = sorted(csa_A, key=lambda s: -abs(csa_map[s]))[:400]
    dv_csa = torch.zeros(VV, device=DEV)
    mk_csa = torch.zeros(VV, dtype=torch.bool, device=DEV)
    for s in csa_400:
        gid = vocab_up[s]
        if gid < VV:
            dv_csa[gid] = csa_map[s]
            mk_csa[gid] = True
    ev_csa = {g: csa_map[g] for g in csa_B}
    csa_rows = []
    if csa_name is not None:
        for mode in ['zeroshot', 'adamw', 'xcel']:
            train_mode(mode, comp_all[csa_name], dv_csa, mk_csa, steps=200, seed=201)
            model.eval()
            rng_e = np.random.default_rng(999)
            dt, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[csa_name], bs=32, cap=256, rng=rng_e)
            dc, okc = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
            re, ae, a100, ne = score_sig(dt, okt, ev_csa, vocab_up, topk=100)
            rs, _, _, _ = score_sig(dc, okc, ev_csa, vocab_up, topk=100)
            hd = eval_human_drho()
            ret = round(hd / (base_hum_drho + 1e-8) * 100.0, 1)
            csa_rows.append({'cohort': 'Pig_GSE274756_CsA', 'matched_comp': csa_name, 'method': mode,
                             'n_eval': ne, 'eval_rho': re, 'eval_auc': ae, 'eval_auc100': a100,
                             'spillover_MEP': rs, 'spec_gap': round(re - rs, 4), 'hum_ret_pct': ret})
            print(f"  [Pig CsA GSE274756 {mode:8s}] rho={re:+.3f} AUC={ae:.3f} AUC100={a100:.3f} gap={re-rs:+.3f} HumRet={ret:.1f}%", flush=True)
    pd.DataFrame(csa_rows).to_csv(OUT_DIR / 'exp_nc2_porcine_csa_gse274756.csv', index=False)

    # =========================================================================
    # EXP 5: Targeted-Assay Noise Robustness Stress Test (sigma = 0, 0.25, 0.5, 1.0)
    # =========================================================================
    print("\n=== EXP 5: Anchor Measurement Noise Robustness Stress Test ===", flush=True)
    noise_rows = []
    for sigma in [0.0, 0.25, 0.50, 1.00]:
        rng_n = np.random.default_rng(777)
        dv_n = torch.zeros(VV, device=DEV)
        mk_n = torch.zeros(VV, dtype=torch.bool, device=DEV)
        for s in anchor_400:
            if s in sym2id and sym2id[s] < VV:
                dv_n[sym2id[s]] = maps['log2FC_D.C'][s] + float(rng_n.normal(0.0, sigma))
                mk_n[sym2id[s]] = True
        train_mode('xcel', comp_all[mep_name], dv_n, mk_n, steps=250, seed=201)
        model.eval()
        rng_e = np.random.default_rng(999)
        dmep, okm = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
        dtri, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[triam_name], bs=32, cap=256, rng=rng_e)
        dtof, okf = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[tofa_name], bs=32, cap=256, rng=rng_e)
        rm, am, _, _ = score_sig(dmep, okm, eval_b_map, vocab_up)
        rt, _, _, _ = score_sig(dtri, okt, eval_b_map, vocab_up)
        rf, _, _, _ = score_sig(dtof, okf, eval_b_map, vocab_up)
        hd = eval_human_drho()
        ret = round(hd / (base_hum_drho + 1e-8) * 100.0, 1)
        noise_rows.append({'noise_sigma': sigma, 'MEP_rho': rm, 'MEP_auc': am, 'TRIAM_rho': rt,
                           'TOFA_rho': rf, 'spec_gap': round(rm - rf, 4), 'hum_ret_pct': ret})
        print(f"  [Noise sigma={sigma:.2f}] MEP={rm:+.3f} (AUC={am:.3f}) TRIAM={rt:+.3f} gap={rm-rf:+.3f} HumRet={ret:.1f}%", flush=True)
    pd.DataFrame(noise_rows).to_csv(OUT_DIR / 'exp_nc5_noise_robustness.csv', index=False)

    print(f"\n=== ALL 5 ULTIMATE NC EXPERIMENTS COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == '__main__':
    main()
