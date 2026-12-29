# -*- coding: utf-8 -*-
"""Backbone 2 Validation: ChemCPA (Compositional Perturbation Autoencoder / Latent VAE, Lotfollahi et al.)
Tests:
  (1) Bipartite Spectral Geometry Law on a completely non-Transformer VAE architecture
      (drug_embedding_encoder/dosers vs cell encoder/decoder),
  (2) 3-Seed Head-to-Head Benchmark: ZeroShot, AdamW, EWC, SF-LoRA(flat), CellOnly, XenoSF-LoRA,
      anchored on 400 Split-A porcine genes and evaluated on held-out Split-B porcine genes,
      unseen congeners (Prednisone, Triamcinolone), spillover (Tofacitinib), wet-lab 3-donor PAM,
      and true Human Multi-Drug Retention across 10 SciPlex3 drugs!
"""
import copy
import json
import math
import sys
import time
import warnings
import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
BASE = Path('/root/autodl-tmp/preexp')
SOTA = Path('/root/autodl-tmp/sota')
OUT_DIR = BASE / 'results/vc_cl_explore'
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SOTA / 'chemcpa'))
sys.path.insert(0, str(BASE / 'scripts'))

from chemCPA.model import ComPert

spec2 = importlib.util.spec_from_file_location('a216', str(BASE / 'scripts/216_stage25_anchor_v2.py'))
a216 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(a216)

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
STEPS = 300
SEEDS = [201, 202, 203]


def is_chem_param(name: str) -> bool:
    return any(k in name for k in ['drug_embedding', 'doser'])


def is_cell_param(name: str) -> bool:
    return name.startswith('encoder.') or name.startswith('decoder.')


def grp_of(name: str) -> str:
    if is_chem_param(name):
        return 'chem'
    return 'enc' if name.startswith('encoder.') else 'dec'


def erank(vec: torch.Tensor) -> float:
    v = vec.clamp(min=0).double()
    s = float(v.sum())
    if s <= 1e-30:
        return 0.0
    p = v / s
    p = p[p > 1e-18]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def main():
    t0 = time.time()
    # 1. Load ChemCPA 2000-gene complete SciPlex3 pretrained model
    ckpt_path = SOTA / 'chemcpa_assets/models/chemCPA_models/28c172ee2884c3204fa0df4b7223ff93.pt'
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    base_sd = ck[0]
    mp = ck[3]
    emb_dim = int(base_sd['drug_embeddings.weight'].shape[1])
    has_cov = any(k.startswith('covariates_embeddings') for k in base_sd)
    num_cov = mp['num_covariates'] if has_cov else [0]
    hp = copy.deepcopy(mp['hparams'])

    def build_model():
        drug_emb = torch.nn.Embedding(mp['num_drugs'], emb_dim)
        m = ComPert(num_genes=mp['num_genes'], num_drugs=mp['num_drugs'],
                    num_covariates=num_cov, seed=mp['seed'],
                    patience=mp['patience'], doser_type=mp['doser_type'],
                    decoder_activation=mp['decoder_activation'],
                    hparams=hp, use_drugs_idx=mp['use_drugs_idx'],
                    drug_embeddings=drug_emb)
        m.load_state_dict(base_sd)
        m.device = str(DEV)
        return m.to(DEV)

    model = build_model()
    teacher = build_model().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 2. Load SciPlex3 2000-gene metadata, human ctrl & perturbed cells
    h5_path = SOTA / 'chemcpa_assets/sciplex_complete_middle_subset.h5ad'
    A = ad.read_h5ad(str(h5_path))
    cp_genes = [str(g).upper().strip() for g in A.var_names]
    g2i = {g: i for i, g in enumerate(cp_genes)}
    conds = sorted(set(A.obs['condition'].astype(str)))
    cond_idx = {c: i for i, c in enumerate(conds)}
    ctrl_name = 'control'
    ctrl_id = cond_idx[ctrl_name]

    X_all = A.X.toarray().astype(np.float32) if sp.issparse(A.X) else np.asarray(A.X, dtype=np.float32)
    c_arr = A.obs['condition'].astype(str).values
    d_arr = A.obs['dose_val'].astype(np.float32).values if 'dose_val' in A.obs else np.ones(len(A), dtype=np.float32)
    # Human control cells (for computing human multi-drug delta retention & replay)
    hum_ctrl_mask = (c_arr == ctrl_name)
    X_hum_ctrl = torch.from_numpy(X_all[hum_ctrl_mask][:512]).to(DEV)
    # Human perturbed cells for M_hum & human replay
    hum_pert_idx = np.where(~hum_ctrl_mask)[0]
    hum_pert_X = X_all[hum_pert_idx]
    hum_pert_d = np.array([cond_idx[c] for c in c_arr[hum_pert_idx]], dtype=np.int64)
    hum_pert_dose = np.clip(d_arr[hum_pert_idx], 1e-3, 1.0)
    # Empirical human drug deltas for 10 diverse probe drugs (non-GC)
    hum_ctrl_mean = X_all[hum_ctrl_mask].mean(axis=0)
    probe_drugs_names = [c for c in conds if c not in ('control', 'Meprednisone', 'Prednisone', 'Triamcinolone')]
    rng_p = np.random.default_rng(42)
    probe_cands = []
    for c in probe_drugs_names:
        m_c = (c_arr == c)
        if m_c.sum() >= 30:
            delta_emp = X_all[m_c].mean(axis=0) - hum_ctrl_mean
            if np.linalg.norm(delta_emp) > 1.0:
                probe_cands.append((c, cond_idx[c], delta_emp))
    sel_probe = [probe_cands[i] for i in rng_p.choice(len(probe_cands), min(12, len(probe_cands)), replace=False)]

    # 3. Map Porcine PBMC baseline cells (e18_pbmc.h5ad) into ChemCPA's 2000-gene space
    pb_ad = ad.read_h5ad(str(BASE / 'data/cl/e18_pbmc.h5ad'))
    pb_genes = [str(g).upper().strip() for g in pb_ad.var_names]
    pb_g2i = {g: i for i, g in enumerate(pb_genes)}
    pb_raw = pb_ad.X.toarray().astype(np.float32) if sp.issparse(pb_ad.X) else np.asarray(pb_ad.X, dtype=np.float32)
    # Align porcine baseline expression to ChemCPA 2000 genes (log1p-normalized match)
    X_pig = np.zeros((min(600, len(pb_raw)), len(cp_genes)), dtype=np.float32)
    matched_g = 0
    for j, g in enumerate(cp_genes):
        if g in pb_g2i:
            X_pig[:, j] = pb_raw[:len(X_pig), pb_g2i[g]]
            matched_g += 1
    # Match scale to SciPlex3 log1p space if needed
    if X_pig.max() > 25.0:
        X_pig = np.log1p(X_pig)
    X_pig_t = torch.from_numpy(X_pig).to(DEV)
    print(f"ChemCPA loaded: 2000 genes, matched {matched_g} pig PBMC genes, {len(sel_probe)} human probe drugs", flush=True)

    # 4. Load Porcine PBMC DE (strict 50/50 split) & Wet-lab 3-donor PAM DE
    maps, _, _ = a216.load_pig_maps()
    pig_de_up = {s.upper().strip(): float(v) for s, v in maps['log2FC_D.C'].items() if np.isfinite(v)}
    shared_syms = sorted([g for g in cp_genes if g in pig_de_up])
    anchor_A, eval_B = a216.half_split(set(shared_syms))
    ranked_A = sorted(anchor_A, key=lambda s: -abs(pig_de_up[s]))
    anchor_400 = set(ranked_A[:min(400, len(ranked_A))])

    pam = pd.read_csv(BASE / 'results/wetlab_pam_eval/pam_paired_de_3donors.csv')
    pam['sym_up'] = pam['symbol'].astype(str).str.upper().str.strip()
    pam = pam.sort_values('mean_cpm_ctrl', ascending=False).drop_duplicates('sym_up').set_index('sym_up')

    dv_pig = torch.zeros(len(cp_genes), device=DEV)
    mk_pig = torch.zeros(len(cp_genes), dtype=torch.bool, device=DEV)
    for s in anchor_400:
        idx = g2i[s]
        dv_pig[idx] = pig_de_up[s]
        mk_pig[idx] = True

    DRUGS = {
        'MEP': cond_idx['Meprednisone'],
        'PRED': cond_idx['Prednisone'],
        'TRIAM': cond_idx['Triamcinolone'],
        'TOFA': cond_idx['Tofacitinib'],
    }
    # Chemical cosine similarity from ChemCPA's pretrained RDKit drug_embeddings!
    emb_w = base_sd['drug_embeddings.weight'].float().numpy()
    emb_n = emb_w / (np.linalg.norm(emb_w, axis=1, keepdims=True) + 1e-8)
    cos_to_mep = emb_n @ emb_n[DRUGS['MEP']]
    distant_bg = [
        i for i in range(len(conds))
        if i not in (ctrl_id, DRUGS['MEP']) and float(cos_to_mep[i]) < 0.55
    ]
    print(f"ChemCPA RDKit cos_sim to MEP: PRED={cos_to_mep[DRUGS['PRED']]:.3f}, "
          f"TRIAM={cos_to_mep[DRUGS['TRIAM']]:.3f}, TOFA={cos_to_mep[DRUGS['TOFA']]:.3f} | distant_bg={len(distant_bg)}", flush=True)

    def pred_genes(m, x, drug_id, dose_val=1.0):
        b = x.shape[0]
        d_idx = torch.full((b,), int(drug_id), dtype=torch.long, device=DEV)
        dos = torch.full((b,), float(dose_val), dtype=torch.float32, device=DEV)
        latent_basal = m.encoder(x)
        drug_emb = m.compute_drug_embeddings_(drugs_idx=d_idx, dosages=dos)
        latent = latent_basal + drug_emb
        if has_cov:
            for emb, c in zip(m.covariates_embeddings, num_cov):
                latent = latent + emb(torch.zeros((b, c), device=DEV))
        out = m.decoder(latent)
        return out[:, :mp['num_genes']]

    # 5. Precompute TRUE Human Multi-Drug Fisher Memory M_hum & Bipartite Spectral Diagnostic
    model.load_state_dict(base_sd)
    for n, p in model.named_parameters():
        p.requires_grad_(is_chem_param(n) or is_cell_param(n))
    all_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    M_hum = [torch.zeros_like(p, dtype=torch.float32) for _, p in all_named]
    S_pig = [torch.zeros_like(p, dtype=torch.float32) for _, p in all_named]

    rng_d = np.random.default_rng(777)
    for _ in range(30):
        model.zero_grad(set_to_none=True)
        sel = rng_d.choice(len(hum_pert_X), 64, replace=False)
        x_b = X_hum_ctrl[rng_d.choice(len(X_hum_ctrl), 64, replace=False)]
        y_b = torch.from_numpy(hum_pert_X[sel]).to(DEV)
        d_b = torch.from_numpy(hum_pert_d[sel]).to(DEV)
        dos_b = torch.from_numpy(hum_pert_dose[sel]).to(DEV)
        latent = model.encoder(x_b) + model.compute_drug_embeddings_(drugs_idx=d_b, dosages=dos_b)
        pred = model.decoder(latent)[:, :mp['num_genes']]
        loss = ((pred - y_b) ** 2).mean()
        loss.backward()
        for i, (_, p) in enumerate(all_named):
            if p.grad is not None:
                gf = p.grad.detach().float()
                M_hum[i].add_(gf * gf / 30.0)

    for _ in range(20):
        model.zero_grad(set_to_none=True)
        xb = X_pig_t[rng_d.choice(len(X_pig_t), 64, replace=False)]
        p0 = pred_genes(model, xb, ctrl_id, 1.0)
        pd_m = pred_genes(model, xb, DRUGS['MEP'], 1.0)
        dd = (pd_m - p0).mean(dim=0)
        pv = dd[mk_pig]
        tv = dv_pig[mk_pig]
        loss = 1.0 - (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8)
        loss.backward()
        for i, (_, p) in enumerate(all_named):
            if p.grad is not None:
                gf = p.grad.detach().float()
                S_pig[i].add_(gf * gf / 20.0)

    print("\n=== BACKBONE 2 (ChemCPA VAE) SPECTRAL GEOMETRY DIAGNOSTIC ===", flush=True)
    spec_rows = []
    for gname in ['chem', 'enc', 'dec', 'ALL']:
        idxs = [i for i, (n, _) in enumerate(all_named) if gname == 'ALL' or grp_of(n) == gname]
        mh = torch.cat([M_hum[i].reshape(-1) for i in idxs])
        sp_v = torch.cat([S_pig[i].reshape(-1) for i in idxs])
        nh = float(mh.sum().sqrt().item())
        np_g = float(sp_v.sum().sqrt().item())
        o_spec = float((mh * sp_v).sum().item() / (mh.norm().item() * sp_v.norm().item() + 1e-30))
        er_h = erank(mh) / len(mh) * 100.0
        er_p = erank(sp_v) / len(sp_v) * 100.0
        row = {
            'backbone': 'ChemCPA', 'group': gname, 'n_params': len(mh),
            'grad_ratio_pig_hum': round(np_g / (nh + 1e-12), 4),
            'O_spec': round(o_spec, 4),
            'erank_hum_pct': round(er_h, 2),
            'erank_pig_pct': round(er_p, 2),
        }
        spec_rows.append(row)
        print(f"  [{gname:4s}] params={len(mh):8d} | ||g_pig||/||g_hum||={row['grad_ratio_pig_hum']:.3f} "
              f"| O_spec={row['O_spec']:.4f} | erank_hum={er_h:.2f}% | erank_pig={er_p:.2f}%", flush=True)
    pd.DataFrame(spec_rows).to_csv(OUT_DIR / 'backbone2_chemcpa_spectral.csv', index=False)

    g_means = {}
    for gname in ['chem', 'enc', 'dec']:
        idxs = [i for i, (n, _) in enumerate(all_named) if grp_of(n) == gname]
        g_means[gname] = sum(float(M_hum[i].sum()) for i in idxs) / max(1, sum(M_hum[i].numel() for i in idxs))
    all_mean = sum(float(m.sum()) for m in M_hum) / max(1, sum(m.numel() for m in M_hum))
    name2m_flat = {n: M_hum[i] / (all_mean + 1e-12) for i, (n, _) in enumerate(all_named)}
    name2m_grp = {n: M_hum[i] / (g_means[grp_of(n)] + 1e-12) for i, (n, _) in enumerate(all_named)}

    @torch.no_grad()
    def eval_human_delta_rho():
        model.eval()
        p0 = pred_genes(model, X_hum_ctrl[:256], ctrl_id, 1.0).mean(dim=0).cpu().numpy()
        rhos = []
        for cname, did, emp in sel_probe:
            pd_c = pred_genes(model, X_hum_ctrl[:256], did, 1.0).mean(dim=0).cpu().numpy()
            r = spearmanr(pd_c - p0, emp).statistic
            if np.isfinite(r):
                rhos.append(float(r))
        model.train()
        return float(np.mean(rhos))

    base_hum_drho = eval_human_delta_rho()
    print(f"ChemCPA base_hum_drho = {base_hum_drho:.4f}", flush=True)

    @torch.no_grad()
    def eval_all():
        model.eval()
        p0 = pred_genes(model, X_pig_t[:400], ctrl_id, 1.0).mean(dim=0).cpu().numpy()
        res = {}
        eval_list = sorted(eval_B)
        deltas = {}
        for dname, did in DRUGS.items():
            dd = pred_genes(model, X_pig_t[:400], did, 1.0).mean(dim=0).cpu().numpy() - p0
            deltas[dname] = dd
            xs = np.array([dd[g2i[s]] for s in eval_list])
            ys = np.array([pig_de_up[s] for s in eval_list])
            res[f'pbmc_{dname}_rho'] = round(float(spearmanr(xs, ys).statistic), 4)
            res[f'pbmc_{dname}_auc'] = round(float(roc_auc_score((ys > 0).astype(int), xs)), 4)

        # Blind wet-lab 3-donor PAM MPL100
        d_mep = deltas['MEP']
        xp, yp = [], []
        for g, idx in g2i.items():
            if g in pam.index and np.isfinite(pam.loc[g, 'log2FC_MPL100']):
                xp.append(float(d_mep[idx]))
                yp.append(float(pam.loc[g, 'log2FC_MPL100']))
        xp, yp = np.array(xp), np.array(yp)
        idx100 = np.argsort(np.abs(yp))[-100:]
        res['pam_MPL100_auc100'] = round(float(roc_auc_score((yp[idx100] > 0).astype(int), xp[idx100])), 4)
        res['spec_gap'] = round(res['pbmc_MEP_rho'] - res['pbmc_TOFA_rho'], 4)
        h_drho = eval_human_delta_rho()
        res['hum_delta_rho'] = round(h_drho, 4)
        res['hum_delta_ret_pct'] = round(h_drho / (base_hum_drho + 1e-8) * 100.0, 1)
        model.train()
        return res

    rows_out = []
    zs = eval_all()
    zs.update({'backbone': 'ChemCPA', 'method': 'zeroshot', 'seed': 0})
    rows_out.append(zs)
    print(f"[ChemCPA zeroshot] MEP={zs['pbmc_MEP_rho']:+.3f}(AUC {zs['pbmc_MEP_auc']:.3f}) | TRIAM={zs['pbmc_TRIAM_rho']:+.3f} "
          f"| TOFA={zs['pbmc_TOFA_rho']:+.3f}(gap={zs['spec_gap']:+.3f}) | PAM_AUC={zs['pam_MPL100_auc100']:.3f} | HumRet=100%", flush=True)

    for mode in ['adamw', 'ewc', 'sflora', 'cellonly', 'xenosf']:
        for seed in SEEDS:
            model.load_state_dict(base_sd)
            model.train()
            for n, p in model.named_parameters():
                if mode in ('cellonly', 'xenosf'):
                    p.requires_grad_(is_cell_param(n))
                else:
                    p.requires_grad_(is_chem_param(n) or is_cell_param(n))

            named_tr = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            theta_star = [p.detach().clone() for _, p in named_tr]
            M_cur = [name2m_flat[n] if mode in ('ewc', 'sflora') else name2m_grp[n] for n, _ in named_tr]
            s_ema = [torch.zeros_like(p, dtype=torch.float32) for _, p in named_tr]

            opt = torch.optim.AdamW([p for _, p in named_tr], lr=5e-4, weight_decay=1e-4)
            rng = np.random.default_rng(seed)
            lam_pig = 2.0 if mode == 'xenosf' else 1.0
            lam_iso = 1.5 if mode == 'xenosf' else 0.0

            for step in range(1, STEPS + 1):
                opt.zero_grad(set_to_none=True)
                # Human replay
                sel = rng.choice(len(hum_pert_X), 32, replace=False)
                xh = X_hum_ctrl[rng.choice(len(X_hum_ctrl), 32, replace=False)]
                yh = torch.from_numpy(hum_pert_X[sel]).to(DEV)
                dh = torch.from_numpy(hum_pert_d[sel]).to(DEV)
                dosh = torch.from_numpy(hum_pert_dose[sel]).to(DEV)
                lat_h = model.encoder(xh) + model.compute_drug_embeddings_(drugs_idx=dh, dosages=dosh)
                l_hum = 0.5 * ((model.decoder(lat_h)[:, :mp['num_genes']] - yh) ** 2).mean()

                # Pig 400-gene alignment
                xp = X_pig_t[rng.choice(len(X_pig_t), 64, replace=False)]
                p0 = pred_genes(model, xp, ctrl_id, 1.0)
                pm = pred_genes(model, xp, DRUGS['MEP'], 1.0)
                dd = (pm - p0).mean(dim=0)
                pv, tv = dd[mk_pig], dv_pig[mk_pig]
                l_pig = lam_pig * (1.0 - (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8))

                # Margin-gated ChemIso (zero extra pig labels!)
                l_iso = 0.0
                if lam_iso > 0.0:
                    bg_id = int(distant_bg[rng.integers(0, len(distant_bg))])
                    with torch.no_grad():
                        d_teach = pred_genes(teacher, xp, bg_id, 1.0) - pred_genes(teacher, xp, ctrl_id, 1.0)
                    d_cur = pred_genes(model, xp, bg_id, 1.0) - p0
                    l_iso = lam_iso * ((d_cur - d_teach) ** 2).mean()

                loss = l_hum + l_pig + l_iso
                if mode == 'ewc':
                    pen = sum((M_cur[i] * (p - theta_star[i]) ** 2).sum() for i, (_, p) in enumerate(named_tr))
                    loss = loss + 2.0 * pen
                loss.backward()

                with torch.no_grad():
                    for i, (_, p) in enumerate(named_tr):
                        if p.grad is not None:
                            g2 = p.grad.detach().float() ** 2
                            s_ema[i].mul_(0.98).add_(g2, alpha=0.02)
                    if step > 20 and mode == 'sflora':
                        num = sum(float((s_ema[i] * M_cur[i]).sum()) for i in range(len(named_tr)))
                        ns = math.sqrt(sum(float((s_ema[i] * s_ema[i]).sum()) for i in range(len(named_tr))) + 1e-30)
                        nm = math.sqrt(sum(float((M_cur[i] * M_cur[i]).sum()) for i in range(len(named_tr))) + 1e-30)
                        O = num / (ns * nm + 1e-30)
                        lam = 4.0 * 4.0 * O * (1.0 - O)
                        s_m = sum(float(s_ema[i].sum()) for i in range(len(named_tr))) / max(1, sum(s_ema[i].numel() for i in range(len(named_tr))))
                        for i, (_, p) in enumerate(named_tr):
                            if p.grad is None:
                                continue
                            si_n = s_ema[i] / (s_m + 1e-12)
                            kappa = si_n / (si_n + lam * M_cur[i] + 1e-12)
                            p.grad.mul_(kappa.to(p.grad.dtype))
                            p.grad.add_((0.5 * M_cur[i] * (p - theta_star[i])).to(p.grad.dtype))
                    elif step > 20 and mode == 'xenosf':
                        for gname, l0, la in [('enc', 3.0, 0.15), ('dec', 1.0, 0.05)]:
                            idxs = [i for i, (n, _) in enumerate(named_tr) if grp_of(n) == gname]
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
            res.update({'backbone': 'ChemCPA', 'method': mode, 'seed': seed})
            rows_out.append(res)

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT_DIR / 'backbone2_chemcpa_3seed.csv', index=False)
    print(f"\n=== BACKBONE 2 (ChemCPA VAE) 3-SEED SUMMARY ({time.time()-t0:.1f}s) ===", flush=True)
    for m in ['zeroshot', 'adamw', 'ewc', 'sflora', 'cellonly', 'xenosf']:
        sub = df[df['method'] == m]
        print(f"  {m:8s}: MEP={sub['pbmc_MEP_rho'].mean():+.3f}±{sub['pbmc_MEP_rho'].std(ddof=0):.3f} "
              f"(AUC {sub['pbmc_MEP_auc'].mean():.3f}) | PRED={sub['pbmc_PRED_rho'].mean():+.3f} "
              f"| TRIAM={sub['pbmc_TRIAM_rho'].mean():+.3f} | TOFA={sub['pbmc_TOFA_rho'].mean():+.3f} "
              f"| gap={sub['spec_gap'].mean():+.3f}±{sub['spec_gap'].std(ddof=0):.3f} "
              f"| PAM_AUC={sub['pam_MPL100_auc100'].mean():.3f} | HumRet={sub['hum_delta_ret_pct'].mean():+.1f}%±{sub['hum_delta_ret_pct'].std(ddof=0):.1f}%",
              flush=True)


if __name__ == '__main__':
    main()
