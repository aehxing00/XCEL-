# -*- coding: utf-8 -*-
"""Backbone 2 (14x Scale-Up): Tahoe-x1 1B (1-Billion-Parameter Foundation Transformer)
Tests whether the Bipartite Spectral Geometry Law and XenoSF-LoRA Pareto Dominance scale
seamlessly from 70M -> 1B parameters (14x scale-up) in ~6 minutes on RTX 5090!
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
STEPS = 180
BS = 8
SEED = 201


def grp3_of(name: str) -> str:
    if 'chem_encoder' in name:
        return 'chem'
    return 'lora_A' if 'lora_A' in name else 'lora_B'


def erank(vec: torch.Tensor) -> float:
    v = vec.clamp(min=0).double()
    s = float(v.sum())
    if s <= 1e-30:
        return 0.0
    p = v / s
    p = p[p > 1e-18]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def main():
    t0_all = time.time()
    # Switch tf to 1-Billion-Parameter Tahoe-x1 1B!
    tf.MDIR = BASE / 'model_files/tx1_1b'
    maps, sym2id, _ = a216.load_pig_maps()
    all_syms = set(maps['log2FC_D.C'])
    anchor_A, eval_B = a216.half_split(all_syms)
    ranked_A = sorted(anchor_A, key=lambda s: -abs(maps['log2FC_D.C'].get(s, 0.0)))
    anchor_400 = set(ranked_A[:400])

    pam = pd.read_csv(BASE / 'results/wetlab_pam_eval/pam_paired_de_3donors.csv')
    pam['sym_up'] = pam['symbol'].astype(str).str.upper().str.strip()
    pam = pam.sort_values('mean_cpm_ctrl', ascending=False).drop_duplicates('sym_up').set_index('sym_up')

    drug_mat, dmap = tf.build_drug_table()
    tf.DRUG_TABLE = (drug_mat, dmap)
    rows = {}
    for k, v in dmap.items():
        comp, dd = k.rsplit('|', 1)
        comp = comp.strip()
        for name, cands in [
            ('PRED', ['Prednisone']), ('MEP', ['Meprednisone']),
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
    distant_bg = [
        int(i) for i in range(1, len(fp))
        if (i not in mep_set) and (np.linalg.norm(fp[i]) > 0.1) and (float(cos_to_mep[i]) < 0.35)
    ]

    ck = BASE / 'results/cl/fper4_lr0.002_1b_pigdir1b_s121_lora_final.pt'
    print(f"Loading Tahoe-x1 1B from {tf.MDIR} + {ck.name} ...", flush=True)
    model, vocab, ccfg = tf.load_model_fp(drug_mat, lora_r=8)
    tf.enable_grad_ckpt(model)
    base_lora_sd = torch.load(ck, weights_only=True)
    tf.load_lora_into(model, base_lora_sd)
    model.to(DEV)
    collate = tf.make_train_collator(vocab)
    VV = len(vocab) if hasattr(vocab, '__len__') else 62720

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

    hum_delta_np = tf.HUM_DELTA_S.detach().cpu().numpy()
    drug_norms = np.linalg.norm(hum_delta_np, axis=1)
    cand_hum_drugs = [int(i) for i in range(1, len(drug_norms)) if drug_norms[i] > 1.0 and i not in mep_set]
    rng_hd = np.random.default_rng(42)
    hum_probe_drugs = sorted(rng_hd.choice(cand_hum_drugs, min(10, len(cand_hum_drugs)), replace=False).tolist())

    rng_fix = np.random.default_rng(12345)
    probe_idx = rng_fix.choice(len(hum_ds), 48, replace=False)
    probe_batches = []
    for sl in [probe_idx[0:16], probe_idx[16:32], probe_idx[32:48]]:
        b = collate([hum_ds[int(i)] for i in sl])
        dids = torch.tensor([int(hum_dids[int(i)]) for i in sl], dtype=torch.long)
        probe_batches.append((
            b['gene'].to(DEV), b['expr'].to(DEV), b['expr_target'].to(DEV),
            b['gen_mask'].to(DEV), dids.to(DEV)
        ))
    hum_ctrl_idx = np.where(hum_dids == 0)[0]
    if len(hum_ctrl_idx) < 16:
        hum_ctrl_idx = np.arange(len(hum_ds))
    hc_sel = rng_fix.choice(hum_ctrl_idx, 16, replace=False)
    hcb = collate([hum_ds[int(i)] for i in hc_sel])
    hcg, hce, hcgm = hcb['gene'].to(DEV), hcb['expr'].to(DEV), hcb['gen_mask'].to(DEV)
    hckpm = ~hcg.eq(tf.PAD_ID)

    # Pre-cache teacher deltas on 8 fixed pig cells x 24 distant drugs (saves 1B second model VRAM!)
    fix_p = collate([pb_ds[int(i)] for i in rng_fix.choice(len(pb_ds), 8, replace=False)])
    fpg, fpe, fpgm = fix_p['gene'].to(DEV), fix_p['expr'].to(DEV), fix_p['gen_mask'].to(DEV)
    fpkpm = ~fpg.eq(tf.PAD_ID)
    iso_drugs = sorted(rng_fix.choice(distant_bg, 24, replace=False).tolist())
    teacher_iso_cache = {}
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        t0 = model(genes=fpg, values=fpe, gen_masks=fpgm, key_padding_mask=fpkpm,
                   drug_ids=torch.zeros(8, dtype=torch.long, device=DEV), skip_decoders=False)['expr_preds'].float()
        for did in iso_drugs:
            td = model(genes=fpg, values=fpe, gen_masks=fpgm, key_padding_mask=fpkpm,
                       drug_ids=torch.full((8,), int(did), dtype=torch.long, device=DEV), skip_decoders=False)['expr_preds'].float()
            teacher_iso_cache[did] = (td - t0).detach()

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
            p0 = model(genes=hcg, values=hce, gen_masks=hcgm, key_padding_mask=hckpm,
                       drug_ids=torch.zeros(nb, dtype=torch.long, device=DEV), skip_decoders=False)['expr_preds'].float()
        rhos = []
        for did in hum_probe_drugs:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                rd = model(genes=hcg, values=hce, gen_masks=hcgm, key_padding_mask=hckpm,
                           drug_ids=torch.full((nb,), int(did), dtype=torch.long, device=DEV), skip_decoders=False)
            dd = rd['expr_preds'].float() - p0
            tgt = tf.HUM_DELTA_S[did][hcg]
            m = hcgm & (tgt.abs() > 1e-4)
            if int(m.sum()) > 50:
                r = spearmanr(dd[m].cpu().numpy(), tgt[m].cpu().numpy()).statistic
                if np.isfinite(r):
                    rhos.append(float(r))
        model.train()
        return float(np.mean(rhos)) if rhos else 0.0

    # Precompute M_hum & S_pig for 1B spectral diagnostic
    tf.load_lora_into(model, base_lora_sd)
    model.train()
    all_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    M_hum = [torch.zeros_like(p, dtype=torch.float32) for _, p in all_named]
    S_pig = [torch.zeros_like(p, dtype=torch.float32) for _, p in all_named]
    rng_m = np.random.default_rng(777)
    for _ in range(16):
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
                M_hum[i].add_(p.grad.detach().float() ** 2 / 16.0)

    for _ in range(10):
        model.zero_grad(set_to_none=True)
        idx = rng_m.choice(len(pb_ds), BS, replace=False)
        pb = collate([pb_ds[int(i)] for i in idx])
        pg, pe, pgm = pb['gene'].to(DEV), pb['expr'].to(DEV), pb['gen_mask'].to(DEV)
        pkpm = ~pg.eq(tf.PAD_ID)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            r0 = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                       drug_ids=torch.zeros(BS, dtype=torch.long, device=DEV), skip_decoders=False)
            rd = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                       drug_ids=torch.full((BS,), int(DRUG_ROWS['MEP']), dtype=torch.long, device=DEV), skip_decoders=False)
        dd = rd['expr_preds'].float() - r0['expr_preds'].float()
        m = pgm & pig_mk_400[pg]
        pv, tv = (dd * m).reshape(-1), (pig_dv_400[pg] * m).reshape(-1)
        loss = 1.0 - (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8)
        loss.backward()
        for i, (_, p) in enumerate(all_named):
            if p.grad is not None:
                S_pig[i].add_(p.grad.detach().float() ** 2 / 10.0)

    print("\n=== BACKBONE 2 (Tahoe-x1 1B, 14x Scale-Up) SPECTRAL DIAGNOSTIC ===", flush=True)
    spec_rows = []
    for gname in ['chem', 'lora_A', 'lora_B', 'ALL']:
        idxs = [i for i, (n, _) in enumerate(all_named) if gname == 'ALL' or grp3_of(n) == gname]
        mh = torch.cat([M_hum[i].reshape(-1) for i in idxs])
        sp_v = torch.cat([S_pig[i].reshape(-1) for i in idxs])
        nh, np_g = float(mh.sum().sqrt().item()), float(sp_v.sum().sqrt().item())
        o_spec = float((mh * sp_v).sum().item() / (mh.norm().item() * sp_v.norm().item() + 1e-30))
        er_h = erank(mh) / len(mh) * 100.0
        er_p = erank(sp_v) / len(sp_v) * 100.0
        row = {
            'backbone': 'Tahoe-x1-1B', 'group': gname, 'n_params': len(mh),
            'grad_ratio_pig_hum': round(np_g / (nh + 1e-12), 4),
            'O_spec': round(o_spec, 4),
            'erank_hum_pct': round(er_h, 2), 'erank_pig_pct': round(er_p, 2),
        }
        spec_rows.append(row)
        print(f"  [{gname:6s}] params={len(mh):8d} | ||g_pig||/||g_hum||={row['grad_ratio_pig_hum']:.3f} "
              f"| O_spec={row['O_spec']:.4f} | erank_hum={er_h:.2f}% | erank_pig={er_p:.2f}%", flush=True)
    pd.DataFrame(spec_rows).to_csv(OUT_DIR / 'backbone_tx1_1b_spectral.csv', index=False)

    g3_means = {}
    for gname in ['chem', 'lora_A', 'lora_B']:
        idxs = [i for i, (n, _) in enumerate(all_named) if grp3_of(n) == gname]
        g3_means[gname] = sum(float(M_hum[i].sum()) for i in idxs) / max(1, sum(M_hum[i].numel() for i in idxs))
    all_mean = sum(float(m.sum()) for m in M_hum) / max(1, sum(m.numel() for m in M_hum))
    name2m_flat = {n: M_hum[i] / (all_mean + 1e-12) for i, (n, _) in enumerate(all_named)}
    name2m_g3 = {n: M_hum[i] / (g3_means[grp3_of(n)] + 1e-12) for i, (n, _) in enumerate(all_named)}

    base_hum_mlm = eval_human_mlm()
    base_hum_drho = eval_human_delta_rho()
    L_HUM_W = 0.5 / (base_hum_mlm + 1e-8)
    print(f"1B Ready ({time.time()-t0_all:.1f}s) | base_hum_mlm={base_hum_mlm:.2f} | base_hum_drho={base_hum_drho:.4f}", flush=True)

    @torch.no_grad()
    def eval_all():
        model.eval()
        rng_e = np.random.default_rng(999)
        h_drho = eval_human_delta_rho()
        res = {
            'hum_delta_rho': round(h_drho, 4),
            'hum_delta_ret_pct': round(h_drho / (base_hum_drho + 1e-8) * 100.0, 1),
        }
        eval_syms = sorted(eval_B)
        deltas = {}
        for dname in ['MEP', 'PRED', 'TRIAM', 'TOFA']:
            delta, ok = a216.delta_signature(model, collate, pb_ds, pb_idx, DRUG_ROWS[dname], bs=16, cap=256, rng=rng_e)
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
        xp, yp = [], []
        for s, gid in sym2id.items():
            su = s.upper().strip()
            if 0 <= gid < len(d_mep) and ok_mep[gid] and su in pam.index and np.isfinite(pam.loc[su, 'log2FC_MPL100']):
                xp.append(float(d_mep[gid]))
                yp.append(float(pam.loc[su, 'log2FC_MPL100']))
        xp, yp = np.array(xp), np.array(yp)
        idx100 = np.argsort(np.abs(yp))[-100:]
        res['pam_MPL100_auc100'] = round(float(roc_auc_score((yp[idx100] > 0).astype(int), xp[idx100])), 4)
        res['spec_gap'] = round(res['pbmc_MEP_rho'] - res['pbmc_TOFA_rho'], 4)
        model.train()
        return res

    rows_out = []
    zs = eval_all()
    zs.update({'backbone': 'Tahoe-x1-1B', 'method': 'zeroshot', 'sec': 0.0})
    rows_out.append(zs)
    print(f"[1B zeroshot] MEP={zs['pbmc_MEP_rho']:+.3f}(AUC {zs['pbmc_MEP_auc']:.3f}) | TRIAM={zs['pbmc_TRIAM_rho']:+.3f} "
          f"| TOFA={zs['pbmc_TOFA_rho']:+.3f}(gap={zs['spec_gap']:+.3f}) | PAM={zs['pam_MPL100_auc100']:.3f} | HumRet=100%", flush=True)

    for mode in ['adamw', 'ewc', 'cellonly', 'xenosf']:
        ta = time.time()
        tf.load_lora_into(model, base_lora_sd)
        model.train()
        for n, p in model.named_parameters():
            if mode in ('cellonly', 'xenosf'):
                p.requires_grad_((n in name2m_g3) and ('chem_encoder' not in n))
            else:
                p.requires_grad_(n in name2m_g3)

        named_tr = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        theta_star = [p.detach().clone() for _, p in named_tr]
        M_cur = [name2m_flat[n] if mode == 'ewc' else name2m_g3[n] for n, _ in named_tr]
        s_ema = [torch.zeros_like(p, dtype=torch.float32) for _, p in named_tr]
        opt = torch.optim.AdamW([p for _, p in named_tr], lr=1e-3, weight_decay=0.01)
        rng = np.random.default_rng(SEED)
        lam_pig = 2.0 if mode == 'xenosf' else 1.0
        lam_iso = 1.0 if mode == 'xenosf' else 0.0

        for step in range(1, STEPS + 1):
            opt.zero_grad(set_to_none=True)
            hidx = rng.choice(len(hum_ds), 4, replace=False)
            hb = collate([hum_ds[int(i)] for i in hidx])
            hg, he, htgt, hgm = hb['gene'].to(DEV), hb['expr'].to(DEV), hb['expr_target'].to(DEV), hb['gen_mask'].to(DEV)
            hdids = torch.tensor([int(hum_dids[int(i)]) for i in hidx], dtype=torch.long, device=DEV)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hout = model(genes=hg, values=he, gen_masks=hgm, key_padding_mask=~hg.eq(tf.PAD_ID), drug_ids=hdids, skip_decoders=False)
                l_hum = L_HUM_W * ((hout['expr_preds'].float() - htgt.float()) ** 2 * hgm).sum() / (hgm.sum() + 1e-8)

            pidx = rng.choice(len(pb_ds), BS, replace=False)
            pb = collate([pb_ds[int(i)] for i in pidx])
            pg, pe, pgm = pb['gene'].to(DEV), pb['expr'].to(DEV), pb['gen_mask'].to(DEV)
            pkpm = ~pg.eq(tf.PAD_ID)
            drow = mep_all_doses[(step // 40) % len(mep_all_doses)]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                r0 = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                           drug_ids=torch.zeros(BS, dtype=torch.long, device=DEV), skip_decoders=False)
                rd = model(genes=pg, values=pe, gen_masks=pgm, key_padding_mask=pkpm,
                           drug_ids=torch.full((BS,), int(drow), dtype=torch.long, device=DEV), skip_decoders=False)
            dd = rd['expr_preds'].float() - r0['expr_preds'].float()
            m = pgm & pig_mk_400[pg]
            pv, tv = (dd * m).reshape(-1), (pig_dv_400[pg] * m).reshape(-1)
            l_pig = lam_pig * (1.0 - (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8))

            l_iso = 0.0
            if lam_iso > 0.0:
                bg_id = iso_drugs[int(rng.integers(0, len(iso_drugs)))]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    c0 = model(genes=fpg, values=fpe, gen_masks=fpgm, key_padding_mask=fpkpm,
                               drug_ids=torch.zeros(8, dtype=torch.long, device=DEV), skip_decoders=False)['expr_preds'].float()
                    cb = model(genes=fpg, values=fpe, gen_masks=fpgm, key_padding_mask=fpkpm,
                               drug_ids=torch.full((8,), int(bg_id), dtype=torch.long, device=DEV), skip_decoders=False)['expr_preds'].float()
                l_iso = lam_iso * (((cb - c0 - teacher_iso_cache[bg_id]) ** 2) * fpgm).sum() / (fpgm.sum() + 1e-8)

            loss = l_hum + l_pig + l_iso
            if mode == 'ewc':
                loss = loss + 2.0 * sum((M_cur[i] * (p - theta_star[i]) ** 2).sum() for i, (_, p) in enumerate(named_tr))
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
                            p.grad.add_((la * M_cur[i] * (p - theta_star[i])).to(p.grad.dtype))
            torch.nn.utils.clip_grad_norm_([p for _, p in named_tr], 1.0)
            opt.step()

        res = eval_all()
        res.update({'backbone': 'Tahoe-x1-1B', 'method': mode, 'sec': round(time.time() - ta, 1)})
        rows_out.append(res)
        print(f"[1B {mode:8s}] {res['sec']:5.1f}s | MEP={res['pbmc_MEP_rho']:+.3f}(AUC {res['pbmc_MEP_auc']:.3f}) "
              f"| PRED={res['pbmc_PRED_rho']:+.3f} | TRIAM={res['pbmc_TRIAM_rho']:+.3f} "
              f"| TOFA={res['pbmc_TOFA_rho']:+.3f}(gap={res['spec_gap']:+.3f}) "
              f"| PAM={res['pam_MPL100_auc100']:.3f} | HumRet={res['hum_delta_ret_pct']:.0f}%", flush=True)

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT_DIR / 'backbone_tx1_1b_results.csv', index=False)
    print(f"\n=== TAHOE-X1 1B COMPLETE in {time.time()-t0_all:.1f}s ===", flush=True)


if __name__ == '__main__':
    main()
