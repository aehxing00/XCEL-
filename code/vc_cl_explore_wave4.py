# -*- coding: utf-8 -*-
"""Wave 4: Manifold-Locked XenoSF-LoRA — Testing the exact hypothesis that locking chem_encoder
while applying Margin-ChemIso + Asymmetric lora_A/B SPC + SOAP-AC RMS to backbone_lora
simultaneously achieves:
  (1) High MEP & unseen congener TRIAM/PRED transfer (~0.38-0.42),
  (2) Near-zero cross-class TOFA spillover (~0.01, spec_gap >= 0.38+),
  (3) High blind wet-lab 3-donor PAM MPL100 AUC & gap,
  (4) Zero human multi-drug forgetting (HumDRho >= 100%).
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
STEPS = int(os.environ.get('STEPS', '250'))
BS = 20
SEED = int(os.environ.get('SEED', '201'))


def grp3_of(name: str) -> str:
    if 'chem_encoder' in name:
        return 'chem'
    return 'lora_A' if 'lora_A' in name else 'lora_B'


def main():
    t_start = time.time()
    maps, sym2id, _ = a216.load_pig_maps()
    all_syms = set(maps['log2FC_D.C'])
    anchor_A, eval_B = a216.half_split(all_syms)
    ranked_A = sorted(anchor_A, key=lambda s: -abs(maps['log2FC_D.C'].get(s, 0.0)))
    anchor_400 = set(ranked_A[:400])

    pam = pd.read_csv(BASE / 'results/wetlab_pam_eval/pam_paired_de_3donors.csv')
    pam['sym_up'] = pam['symbol'].astype(str).str.upper().str.strip()
    pam = pam.sort_values('mean_cpm_ctrl', ascending=False).drop_duplicates('sym_up').set_index('sym_up')

    csa = pd.read_csv(BASE / 'results/campaign_dec17/c2_gse274756_csa_de.csv')
    csa['sym_up'] = csa['gene'].astype(str).str.upper().str.strip()
    csa_s = csa.drop_duplicates('sym_up').set_index('sym_up')['log2FC_CsA']

    drug_mat, dmap = tf.build_drug_table()
    tf.DRUG_TABLE = (drug_mat, dmap)
    rows = {}
    for k, v in dmap.items():
        comp, dd = k.rsplit('|', 1)
        comp = comp.strip()
        for name, cands in [
            ('PRED', ['Prednisone']),
            ('MEP', ['Meprednisone']),
            ('TRIAM', ['Triamcinolone Acetonide']),
            ('TOFA', ['Tofacitinib (CP-690550) Citrate']),
        ]:
            if comp in cands:
                rows.setdefault(name, []).append((float(dd), v))
    DRUG_ROWS = {k: max(v)[1] for k, v in rows.items()}
    mep_all_doses = sorted(v for _, v in rows['MEP'])
    mep_set = set(mep_all_doses)

    fp = np.asarray(drug_mat, dtype=np.float32)
    fp_norm = fp / (np.linalg.norm(fp, axis=1, keepdims=True) + 1e-8)
    cos_to_mep = fp_norm @ fp_norm[DRUG_ROWS['MEP']]
    distant_bg_drugs = [
        int(i) for i in range(1, len(fp))
        if (i not in mep_set) and (np.linalg.norm(fp[i]) > 0.1) and (float(cos_to_mep[i]) < 0.35)
    ]

    hum_delta_np = tf.HUM_DELTA_S.detach().cpu().numpy()
    drug_norms = np.linalg.norm(hum_delta_np, axis=1)
    cand_hum_drugs = [int(i) for i in range(1, len(drug_norms)) if drug_norms[i] > 1.0 and i not in mep_set]
    rng_hd = np.random.default_rng(42)
    hum_probe_drugs = sorted(rng_hd.choice(cand_hum_drugs, min(10, len(cand_hum_drugs)), replace=False).tolist())

    ck = sorted((BASE / 'results/cl').glob('*pigdir_lam1_s105*lora_final.pt'))[0]
    model, vocab, ccfg = tf.load_model_fp(drug_mat, lora_r=8)
    base_lora_sd = torch.load(ck, weights_only=True)
    tf.load_lora_into(model, base_lora_sd)
    model.to(DEV)
    collate = tf.make_train_collator(vocab)
    VV = len(vocab) if hasattr(vocab, '__len__') else 62720

    teacher, _, _ = tf.load_model_fp(drug_mat, lora_r=8)
    tf.load_lora_into(teacher, base_lora_sd)
    teacher.to(DEV).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    pig_dv_400 = torch.zeros(VV, device=DEV)
    pig_mk_400 = torch.zeros(VV, dtype=torch.bool, device=DEV)
    for s in anchor_400:
        if s in sym2id and sym2id[s] < VV:
            pig_dv_400[sym2id[s]] = maps['log2FC_D.C'][s]
            pig_mk_400[sym2id[s]] = True

    pb_ds, _ = tf.ds_from_h5ad(str(BASE / 'data/cl/e18_pbmc.h5ad'), vocab)
    pb_idx = np.arange(len(pb_ds))
    hum_ds, _ = tf.ds_from_h5ad(str(BASE / 'data/cl/sciplex_train.h5ad'), vocab)
    hum_dids = tf.drug_ids_for(str(BASE / 'data/cl/sciplex_train.h5ad'))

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
    print(f"Precomputed M_hum in {time.time()-t_start:.1f}s | base_hum_mlm={base_hum_mlm:.2f} | base_hum_drho={base_hum_drho:.4f}", flush=True)

    @torch.no_grad()
    def eval_all_metrics():
        model.eval()
        rng_e = np.random.default_rng(999)
        h_mlm = eval_human_mlm()
        h_drho = eval_human_delta_rho()
        res = {
            'hum_mlm_fgt_pct': round((h_mlm - base_hum_mlm) / (base_hum_mlm + 1e-8) * 100.0, 2),
            'hum_delta_rho': round(h_drho, 4),
            'hum_delta_ret_pct': round(h_drho / (base_hum_drho + 1e-8) * 100.0, 1),
        }
        eval_syms = sorted(eval_B)
        deltas = {}
        for dname in ['MEP', 'PRED', 'TRIAM', 'TOFA']:
            delta, ok = a216.delta_signature(model, collate, pb_ds, pb_idx, DRUG_ROWS[dname], bs=32, cap=400, rng=rng_e)
            deltas[dname] = (delta, ok)
            xs, ys = [], []
            for s in eval_syms:
                gid = sym2id.get(s, -1)
                if 0 <= gid < len(delta) and ok[gid] and np.isfinite(maps['log2FC_D.C'].get(s, np.nan)):
                    xs.append(float(delta[gid]))
                    ys.append(float(maps['log2FC_D.C'][s]))
            xs, ys = np.array(xs), np.array(ys)
            res[f'pbmc_{dname}_rho'] = round(float(spearmanr(xs, ys).statistic), 4)
            res[f'pbmc_{dname}_auc'] = round(float(roc_auc_score((ys > 0).astype(int), xs)), 4)

        d_mep, ok_mep = deltas['MEP']
        xs_l, ys_l = [], []
        for s in eval_syms:
            gid = sym2id.get(s, -1)
            if 0 <= gid < len(d_mep) and ok_mep[gid] and np.isfinite(maps['log2FC_LD.L'].get(s, np.nan)):
                xs_l.append(float(d_mep[gid]))
                ys_l.append(float(maps['log2FC_LD.L'][s]))
        res['pbmc_MEP_LPS_rho'] = round(float(spearmanr(xs_l, ys_l).statistic), 4)

        for tgt_col, tag in [('log2FC_MPL100', 'pam_MPL100'), ('log2FC_TOF1000', 'pam_TOF1000')]:
            xp, yp = [], []
            for s, gid in sym2id.items():
                su = s.upper().strip()
                if 0 <= gid < len(d_mep) and ok_mep[gid] and su in pam.index:
                    val = float(pam.loc[su, tgt_col])
                    if np.isfinite(val):
                        xp.append(float(d_mep[gid]))
                        yp.append(val)
            xp, yp = np.array(xp), np.array(yp)
            res[f'{tag}_rho'] = round(float(spearmanr(xp, yp).statistic), 4)
            idx100 = np.argsort(np.abs(yp))[-100:]
            res[f'{tag}_auc100'] = round(float(roc_auc_score((yp[idx100] > 0).astype(int), xp[idx100])), 4)

        xc, yc = [], []
        for s, gid in sym2id.items():
            su = s.upper().strip()
            if 0 <= gid < len(d_mep) and ok_mep[gid] and su in csa_s.index:
                val = float(csa_s.loc[su])
                if np.isfinite(val):
                    xc.append(float(d_mep[gid]))
                    yc.append(val)
        xc, yc = np.array(xc), np.array(yc)
        res['csa_rho'] = round(float(spearmanr(xc, yc).statistic), 4)
        res['spec_gap'] = round(res['pbmc_MEP_rho'] - res['pbmc_TOFA_rho'], 4)
        res['pam_gap'] = round(res['pam_MPL100_auc100'] - res['pam_TOF1000_auc100'], 4)
        model.train()
        return res

    arms = [
        {'name': 'A_ChemLock_Iso04', 'lock_chem': True,  'lam_pig': 1.5, 'lam_iso': 0.4, 'lam_A': 3.0, 'lam_B': 1.0, 'lam_a_A': 0.15, 'lam_a_B': 0.05},
        {'name': 'B_ChemLock_Iso10', 'lock_chem': True,  'lam_pig': 2.0, 'lam_iso': 1.0, 'lam_A': 3.0, 'lam_B': 1.0, 'lam_a_A': 0.15, 'lam_a_B': 0.05},
        {'name': 'C_ChemLock_Iso20', 'lock_chem': True,  'lam_pig': 2.5, 'lam_iso': 2.0, 'lam_A': 3.0, 'lam_B': 1.0, 'lam_a_A': 0.15, 'lam_a_B': 0.05},
        {'name': 'D_SoftChem_Iso10', 'lock_chem': False, 'lam_pig': 2.0, 'lam_iso': 1.0, 'lam_chem': 100.0, 'lam_a_chem': 20.0, 'lam_A': 3.0, 'lam_B': 1.0, 'lam_a_A': 0.15, 'lam_a_B': 0.05},
    ]

    summary = []
    for arm in arms:
        ta = time.time()
        tf.load_lora_into(model, base_lora_sd)
        model.train()
        for n, p in model.named_parameters():
            if arm['lock_chem']:
                p.requires_grad_((n in name2m_g3) and ('chem_encoder' not in n))
            else:
                p.requires_grad_(n in name2m_g3)

        named_tr = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        theta_star = [p.detach().clone() for _, p in named_tr]
        M_cur = [name2m_g3[n] for n, _ in named_tr]
        s_ema = [torch.zeros_like(p, dtype=torch.float32) for _, p in named_tr]

        opt = torch.optim.AdamW([p for _, p in named_tr], lr=1e-3, weight_decay=0.01)
        rng = np.random.default_rng(SEED)
        mu = 1.0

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
            drow = mep_all_doses[(step // 50) % len(mep_all_doses)]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                r0 = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                           drug_ids=torch.zeros(nb, dtype=torch.long, device=DEV), skip_decoders=False)
                rd = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                           drug_ids=torch.full((nb,), int(drow), dtype=torch.long, device=DEV), skip_decoders=False)
            dd = rd['expr_preds'].float() - r0['expr_preds'].float()
            m = pgm & pig_mk_400[pg]
            pv = (dd * m).reshape(-1)
            tv = (pig_dv_400[pg] * m).reshape(-1)
            cos = (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8)
            l_pig = arm['lam_pig'] * (1.0 - cos)

            bg_id = int(distant_bg_drugs[rng.integers(0, len(distant_bg_drugs))])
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
            l_iso = arm['lam_iso'] * (((d_cur - d_teach) ** 2) * pgm8).sum() / (pgm8.sum() + 1e-8)

            loss = l_hum + l_pig + l_iso
            loss.backward()

            with torch.no_grad():
                for i, (_, p) in enumerate(named_tr):
                    if p.grad is not None:
                        g2 = p.grad.detach().float() ** 2
                        s_ema[i].mul_(0.98).add_(g2, alpha=0.02)

                if step > 20:
                    groups = [
                        ('lora_A', arm['lam_A'], arm['lam_a_A'], True),
                        ('lora_B', arm['lam_B'], arm['lam_a_B'], True),
                    ]
                    if not arm['lock_chem']:
                        groups.insert(0, ('chem', arm['lam_chem'], arm['lam_a_chem'], False))
                    for gname, l0, la, do_rms in groups:
                        idxs = [i for i, (n, _) in enumerate(named_tr) if grp3_of(n) == gname]
                        if not idxs:
                            continue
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
                            if do_rms:
                                g_filt = g_filt * ((g_raw.norm() + 1e-12) / (g_filt.norm() + 1e-12))
                            p.grad.copy_(g_filt.to(p.grad.dtype))
                            p.grad.add_((la * mu * M_cur[i] * (p - theta_star[i])).to(p.grad.dtype))

                if step % 50 == 0:
                    cur_hl = eval_human_mlm()
                    rel = (cur_hl - base_hum_mlm) / (base_hum_mlm + 1e-8)
                    if rel > 0.02:
                        mu = min(4.0, mu * 1.5)
                    elif rel < 0.005:
                        mu = max(0.25, mu * 0.8)

            torch.nn.utils.clip_grad_norm_([p for _, p in named_tr], 1.0)
            opt.step()

        res = eval_all_metrics()
        res['arm'] = arm['name']
        res['sec'] = round(time.time() - ta, 1)
        summary.append(res)
        print(f"[{arm['name']:18s}] {res['sec']:5.1f}s | MEP={res['pbmc_MEP_rho']:+.3f}(AUC {res['pbmc_MEP_auc']:.3f}) "
              f"| PRED={res['pbmc_PRED_rho']:+.3f} | TRIAM={res['pbmc_TRIAM_rho']:+.3f} "
              f"| TOFA={res['pbmc_TOFA_rho']:+.3f}(gap={res['spec_gap']:+.3f}) "
              f"| PAM={res['pam_MPL100_rho']:+.3f}(AUC {res['pam_MPL100_auc100']:.3f}, gap={res['pam_gap']:+.3f}) "
              f"| HumDRho={res['hum_delta_rho']:.3f}({res['hum_delta_ret_pct']:.0f}%)",
              flush=True)

    df_out = pd.DataFrame(summary)
    df_out.to_csv(OUT_DIR / 'wave4_chemlock_results.csv', index=False)
    print("\n=== WAVE 4 COMPLETE ===", flush=True)
    cols = ['arm', 'pbmc_MEP_rho', 'pbmc_PRED_rho', 'pbmc_TRIAM_rho', 'pbmc_TOFA_rho', 'spec_gap',
            'pam_MPL100_auc100', 'pam_gap', 'hum_delta_rho']
    print(df_out[cols].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
