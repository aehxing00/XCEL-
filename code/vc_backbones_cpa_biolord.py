# -*- coding: utf-8 -*-
"""Backbones 3 & 4 Validation:
  - Backbone 3: CPA-VAE (Compositional Perturbation Autoencoder, additive latent z_basal + z_drug, Lotfollahi et al.)
  - Backbone 4: Biolord-FiLM (Disentangled FiLM-Modulated Residual Virtual Cell, gamma(d)*h + beta(d), Piran et al.)
Both are pretrained cleanly on all 564 human SciPlex3 drug perturbation signatures, then subjected to:
  (1) Bipartite Spectral Geometry Diagnostic (chem_encoder vs cell_backbone),
  (2) 3-Seed Head-to-Head Benchmark (ZeroShot, AdamW, EWC, SF-LoRA, CellOnly, XenoSF-LoRA)
      on N=400 Split-A porcine genes -> held-out Split-B genes, unseen congeners (PRED, TRIAM),
      anti-spillover (TOFA), blind 3-donor wet-lab PAM, and Human Multi-Drug Retention!
"""
import copy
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
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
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

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEEDS = [201, 202, 203]


class LoRALinear(nn.Module):
    def __init__(self, in_f, out_f, r=16, alpha=32.0):
        super().__init__()
        self.base = nn.Linear(in_f, out_f)
        self.lora_A = nn.Parameter(torch.randn(r, in_f) * (1.0 / math.sqrt(in_f)))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


class CPAVAE(nn.Module):
    """Compositional Perturbation Autoencoder (additive latent composition: z = z_basal + z_drug)."""
    def __init__(self, n_genes, fp_dim, hid=512, lat=256):
        super().__init__()
        self.chem_encoder = nn.Sequential(
            nn.Linear(fp_dim, hid), nn.LayerNorm(hid), nn.GELU(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
            nn.Linear(hid, lat)
        )
        self.enc1 = LoRALinear(n_genes, hid, r=16)
        self.enc2 = LoRALinear(hid, lat, r=16)
        self.dec1 = LoRALinear(lat, hid, r=16)
        self.dec2 = LoRALinear(hid, n_genes, r=16)
        self.ln1 = nn.LayerNorm(hid)
        self.ln2 = nn.LayerNorm(hid)

    def encode_basal(self, x):
        h = F.gelu(self.ln1(self.enc1(x)))
        return self.enc2(h)

    def decode(self, z):
        h = F.gelu(self.ln2(self.dec1(z)))
        return self.dec2(h)

    def forward_delta(self, x, fp):
        zb = self.encode_basal(x)
        zd = self.chem_encoder(fp)
        return self.decode(zb + zd) - self.decode(zb)


class BiolordFiLM(nn.Module):
    """Disentangled FiLM-Modulated Residual Virtual Cell (multiplicative gamma(d)*h + beta(d))."""
    def __init__(self, n_genes, fp_dim, hid=512):
        super().__init__()
        self.chem_encoder = nn.Sequential(
            nn.Linear(fp_dim, hid), nn.LayerNorm(hid), nn.GELU(),
            nn.Linear(hid, hid * 2)  # outputs (gamma, beta)
        )
        self.cell_in = LoRALinear(n_genes, hid, r=16)
        self.res1 = LoRALinear(hid, hid, r=16)
        self.res2 = LoRALinear(hid, hid, r=16)
        self.head = LoRALinear(hid, n_genes, r=16)
        self.ln0 = nn.LayerNorm(hid)
        self.ln1 = nn.LayerNorm(hid)
        self.ln2 = nn.LayerNorm(hid)

    def forward_delta(self, x, fp):
        h0 = F.gelu(self.ln0(self.cell_in(x)))
        gb = self.chem_encoder(fp)
        gamma, beta = gb.chunk(2, dim=-1)
        h = h0 * (1.0 + 0.1 * torch.tanh(gamma)) + beta
        h = h + F.gelu(self.ln1(self.res1(h)))
        h = h + F.gelu(self.ln2(self.res2(h)))
        h_ctrl = h0 + F.gelu(self.ln1(self.res1(h0)))
        h_ctrl = h_ctrl + F.gelu(self.ln2(self.res2(h_ctrl)))
        return self.head(h) - self.head(h_ctrl)


def erank(vec: torch.Tensor) -> float:
    v = vec.clamp(min=0).double()
    s = float(v.sum())
    if s <= 1e-30:
        return 0.0
    p = v / s
    p = p[p > 1e-18]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def grp_of(name: str) -> str:
    if 'chem_encoder' in name:
        return 'chem'
    return 'lora_A' if 'lora_A' in name else 'lora_B'


def main():
    t0_all = time.time()
    maps, sym2id, _ = a216.load_pig_maps()
    drug_mat, dmap = tf.build_drug_table()
    fp_all = np.asarray(drug_mat, dtype=np.float32)
    fp_norm = fp_all / (np.linalg.norm(fp_all, axis=1, keepdims=True) + 1e-8)
    fp_t = torch.from_numpy(fp_all).to(DEV)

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
    cos_to_mep = fp_norm @ fp_norm[DRUG_ROWS['MEP']]
    distant_bg = [
        int(i) for i in range(1, len(fp_all))
        if (i not in mep_set) and (np.linalg.norm(fp_all[i]) > 0.1) and (float(cos_to_mep[i]) < 0.35)
    ]

    # Build aligned 4,000-gene orthologous expression space (top human-perturbed + porcine-mapped genes)
    hum_delta_full = tf.HUM_DELTA_S.detach().cpu().numpy()  # (678, 62720)
    all_pig_syms = sorted(maps['log2FC_D.C'].keys())
    # Rank by human multi-drug variance so gene selection is 100% zero-leakage (pure human!)
    hum_var = np.var(hum_delta_full, axis=0)
    cand_syms = [s for s in all_pig_syms if s in sym2id and sym2id[s] < hum_delta_full.shape[1]]
    cand_syms = sorted(cand_syms, key=lambda s: -float(hum_var[sym2id[s]]))[:4000]
    g2i = {s: i for i, s in enumerate(cand_syms)}
    gids_arr = np.array([sym2id[s] for s in cand_syms], dtype=np.int64)
    NG = len(cand_syms)

    # Strict deterministic 50/50 split on the 4,000 genes
    anchor_A, eval_B = a216.half_split(set(cand_syms))
    ranked_A = sorted(anchor_A, key=lambda s: -abs(maps['log2FC_D.C'][s]))
    anchor_400 = set(ranked_A[:400])

    # Load wet-lab 3-donor PAM DE
    pam = pd.read_csv(BASE / 'results/wetlab_pam_eval/pam_paired_de_3donors.csv')
    pam['sym_up'] = pam['symbol'].astype(str).str.upper().str.strip()
    pam = pam.sort_values('mean_cpm_ctrl', ascending=False).drop_duplicates('sym_up').set_index('sym_up')

    # Extract human control cells & porcine PBMC baseline cells into the 4,000-gene space
    def extract_matrix(h5_path, max_cells=600):
        A = ad.read_h5ad(str(h5_path))
        vn = [str(g).upper().strip() for g in A.var_names]
        v2i = {g: i for i, g in enumerate(vn)}
        n = min(max_cells, A.shape[0])
        X_raw = A[:n].X
        X_raw = X_raw.toarray().astype(np.float32) if sp.issparse(X_raw) else np.asarray(X_raw, dtype=np.float32)
        out = np.zeros((n, NG), dtype=np.float32)
        for j, s in enumerate(cand_syms):
            su = s.upper().strip()
            if su in v2i:
                out[:, j] = X_raw[:, v2i[su]]
        if out.max() > 20.0:
            out = np.log1p(np.maximum(out, 0.0))
        return torch.from_numpy(out).to(DEV)

    X_hum_base = extract_matrix(BASE / 'data/cl/sciplex_train.h5ad', 800)
    X_pig_base = extract_matrix(BASE / 'data/cl/e18_pbmc.h5ad', 600)

    # Human training drug deltas (564 active drugs in HUM_DELTA_S)
    hum_deltas_4k = torch.from_numpy(hum_delta_full[:, gids_arr].astype(np.float32)).to(DEV)
    active_hum_drugs = [
        int(i) for i in range(1, len(fp_all))
        if float(hum_deltas_4k[i].norm()) > 0.5 and float(np.linalg.norm(fp_all[i])) > 0.1
    ]
    # 12 diverse human retention probe drugs (excluding MEP)
    rng_p = np.random.default_rng(42)
    probe_cands = [i for i in active_hum_drugs if i not in mep_set]
    hum_probe_drugs = sorted(rng_p.choice(probe_cands, min(12, len(probe_cands)), replace=False).tolist())

    dv_pig = torch.zeros(NG, device=DEV)
    mk_pig = torch.zeros(NG, dtype=torch.bool, device=DEV)
    for s in anchor_400:
        dv_pig[g2i[s]] = maps['log2FC_D.C'][s]
        mk_pig[g2i[s]] = True

    print(f"Aligned {NG} genes | active_hum_drugs={len(active_hum_drugs)} | distant_bg={len(distant_bg)}", flush=True)

    all_spec_rows = []
    all_bench_rows = []

    for arch_name, ctor in [('CPA-VAE', lambda: CPAVAE(NG, fp_all.shape[1])),
                            ('Biolord-FiLM', lambda: BiolordFiLM(NG, fp_all.shape[1]))]:
        t_arch = time.time()
        print(f"\n================ PRETRAINING HUMAN {arch_name} (564 SciPlex3 drugs) ================", flush=True)
        torch.manual_seed(101)
        model = ctor().to(DEV)
        # Stage 1: Pretrain human virtual cell (base weights + chem_encoder) on 564 human drugs
        for n, p in model.named_parameters():
            p.requires_grad_(('lora_A' not in n) and ('lora_B' not in n))
        opt_pre = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
        rng_pre = np.random.default_rng(101)
        for st in range(1, 501):
            opt_pre.zero_grad(set_to_none=True)
            dids = rng_pre.choice(active_hum_drugs, 32, replace=True)
            xb = X_hum_base[rng_pre.choice(len(X_hum_base), 32, replace=False)]
            pred = model.forward_delta(xb, fp_t[dids])
            tgt = hum_deltas_4k[dids]
            loss = F.mse_loss(pred, tgt) + 0.5 * (1.0 - F.cosine_similarity(pred, tgt, dim=-1).mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_pre.step()

        # Freeze pretrained cellular base weights, enable LoRA + chem_encoder for continual adaptation
        base_sd = copy.deepcopy(model.state_dict())
        teacher = ctor().to(DEV)
        teacher.load_state_dict(base_sd)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        def set_trainable(mode):
            for n, p in model.named_parameters():
                if mode in ('cellonly', 'xenosf'):
                    p.requires_grad_(('lora_A' in n) or ('lora_B' in n))
                else:
                    p.requires_grad_(('chem_encoder' in n) or ('lora_A' in n) or ('lora_B' in n))

        # Spectral geometry diagnostic
        model.load_state_dict(base_sd)
        set_trainable('adamw')
        all_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        M_hum = [torch.zeros_like(p, dtype=torch.float32) for _, p in all_named]
        S_pig = [torch.zeros_like(p, dtype=torch.float32) for _, p in all_named]

        rng_d = np.random.default_rng(777)
        for _ in range(30):
            model.zero_grad(set_to_none=True)
            dids = rng_d.choice(active_hum_drugs, 32, replace=True)
            xb = X_hum_base[rng_d.choice(len(X_hum_base), 32, replace=False)]
            pred = model.forward_delta(xb, fp_t[dids])
            tgt = hum_deltas_4k[dids]
            loss = F.mse_loss(pred, tgt)
            loss.backward()
            for i, (_, p) in enumerate(all_named):
                if p.grad is not None:
                    gf = p.grad.detach().float()
                    M_hum[i].add_(gf * gf / 30.0)

        for _ in range(20):
            model.zero_grad(set_to_none=True)
            xb = X_pig_base[rng_d.choice(len(X_pig_base), 32, replace=False)]
            fp_m = fp_t[DRUG_ROWS['MEP']].unsqueeze(0).expand(32, -1)
            dd = model.forward_delta(xb, fp_m).mean(dim=0)
            pv, tv = dd[mk_pig], dv_pig[mk_pig]
            loss = 1.0 - (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8)
            loss.backward()
            for i, (_, p) in enumerate(all_named):
                if p.grad is not None:
                    gf = p.grad.detach().float()
                    S_pig[i].add_(gf * gf / 20.0)

        print(f"--- {arch_name} SPECTRAL GEOMETRY DIAGNOSTIC ---", flush=True)
        for gname in ['chem', 'lora_A', 'lora_B', 'ALL']:
            idxs = [i for i, (n, _) in enumerate(all_named) if gname == 'ALL' or grp_of(n) == gname]
            mh = torch.cat([M_hum[i].reshape(-1) for i in idxs])
            sp_v = torch.cat([S_pig[i].reshape(-1) for i in idxs])
            nh, np_g = float(mh.sum().sqrt().item()), float(sp_v.sum().sqrt().item())
            o_spec = float((mh * sp_v).sum().item() / (mh.norm().item() * sp_v.norm().item() + 1e-30))
            er_h = erank(mh) / len(mh) * 100.0
            er_p = erank(sp_v) / len(sp_v) * 100.0
            row = {
                'backbone': arch_name, 'group': gname, 'n_params': len(mh),
                'grad_ratio_pig_hum': round(np_g / (nh + 1e-12), 4),
                'O_spec': round(o_spec, 4),
                'erank_hum_pct': round(er_h, 2),
                'erank_pig_pct': round(er_p, 2),
            }
            all_spec_rows.append(row)
            print(f"  [{gname:6s}] params={len(mh):8d} | ||g_pig||/||g_hum||={row['grad_ratio_pig_hum']:.3f} "
                  f"| O_spec={row['O_spec']:.4f} | erank_hum={er_h:.2f}% | erank_pig={er_p:.2f}%", flush=True)

        g3_means = {}
        for gname in ['chem', 'lora_A', 'lora_B']:
            idxs = [i for i, (n, _) in enumerate(all_named) if grp_of(n) == gname]
            g3_means[gname] = sum(float(M_hum[i].sum()) for i in idxs) / max(1, sum(M_hum[i].numel() for i in idxs))
        all_mean = sum(float(m.sum()) for m in M_hum) / max(1, sum(m.numel() for m in M_hum))
        name2m_flat = {n: M_hum[i] / (all_mean + 1e-12) for i, (n, _) in enumerate(all_named)}
        name2m_g3 = {n: M_hum[i] / (g3_means[grp_of(n)] + 1e-12) for i, (n, _) in enumerate(all_named)}

        @torch.no_grad()
        def eval_human_drho():
            model.eval()
            xb = X_hum_base[:128]
            rhos = []
            for did in hum_probe_drugs:
                pred = model.forward_delta(xb, fp_t[did].unsqueeze(0).expand(len(xb), -1)).mean(dim=0).cpu().numpy()
                tgt = hum_deltas_4k[did].cpu().numpy()
                r = spearmanr(pred, tgt).statistic
                if np.isfinite(r):
                    rhos.append(float(r))
            model.train()
            return float(np.mean(rhos))

        base_hum_drho = eval_human_drho()

        @torch.no_grad()
        def eval_all():
            model.eval()
            xb = X_pig_base[:256]
            eval_list = sorted(eval_B)
            res = {}
            deltas = {}
            for dname, did in DRUG_ROWS.items():
                dd = model.forward_delta(xb, fp_t[did].unsqueeze(0).expand(len(xb), -1)).mean(dim=0).cpu().numpy()
                deltas[dname] = dd
                xs = np.array([dd[g2i[s]] for s in eval_list])
                ys = np.array([maps['log2FC_D.C'][s] for s in eval_list])
                res[f'pbmc_{dname}_rho'] = round(float(spearmanr(xs, ys).statistic), 4)
                res[f'pbmc_{dname}_auc'] = round(float(roc_auc_score((ys > 0).astype(int), xs)), 4)

            d_mep = deltas['MEP']
            xp, yp = [], []
            for s, idx in g2i.items():
                su = s.upper().strip()
                if su in pam.index and np.isfinite(pam.loc[su, 'log2FC_MPL100']):
                    xp.append(float(d_mep[idx]))
                    yp.append(float(pam.loc[su, 'log2FC_MPL100']))
            xp, yp = np.array(xp), np.array(yp)
            idx100 = np.argsort(np.abs(yp))[-100:]
            res['pam_MPL100_auc100'] = round(float(roc_auc_score((yp[idx100] > 0).astype(int), xp[idx100])), 4)
            res['spec_gap'] = round(res['pbmc_MEP_rho'] - res['pbmc_TOFA_rho'], 4)
            hd = eval_human_drho()
            res['hum_delta_rho'] = round(hd, 4)
            res['hum_delta_ret_pct'] = round(hd / (base_hum_drho + 1e-8) * 100.0, 1)
            model.train()
            return res

        zs = eval_all()
        zs.update({'backbone': arch_name, 'method': 'zeroshot', 'seed': 0})
        all_bench_rows.append(zs)

        for mode in ['adamw', 'ewc', 'sflora', 'cellonly', 'xenosf']:
            for seed in SEEDS:
                model.load_state_dict(base_sd)
                model.train()
                set_trainable(mode)
                named_tr = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
                theta_star = [p.detach().clone() for _, p in named_tr]
                M_cur = [name2m_flat[n] if mode in ('ewc', 'sflora') else name2m_g3[n] for n, _ in named_tr]
                s_ema = [torch.zeros_like(p, dtype=torch.float32) for _, p in named_tr]

                opt = torch.optim.AdamW([p for _, p in named_tr], lr=2e-3, weight_decay=1e-3)
                rng = np.random.default_rng(seed)
                lam_pig = 2.0 if mode == 'xenosf' else 1.0
                lam_iso = 1.5 if mode == 'xenosf' else 0.0

                for step in range(1, 251):
                    opt.zero_grad(set_to_none=True)
                    dids = rng.choice(active_hum_drugs, 16, replace=True)
                    xh = X_hum_base[rng.choice(len(X_hum_base), 16, replace=False)]
                    l_hum = 0.5 * F.mse_loss(model.forward_delta(xh, fp_t[dids]), hum_deltas_4k[dids])

                    xp = X_pig_base[rng.choice(len(X_pig_base), 32, replace=False)]
                    drow = mep_all_doses[(step // 50) % len(mep_all_doses)]
                    dd = model.forward_delta(xp, fp_t[drow].unsqueeze(0).expand(32, -1)).mean(dim=0)
                    pv, tv = dd[mk_pig], dv_pig[mk_pig]
                    l_pig = lam_pig * (1.0 - (pv * tv).sum() / (pv.norm() * tv.norm() + 1e-8))

                    l_iso = 0.0
                    if lam_iso > 0.0:
                        bg_id = int(distant_bg[rng.integers(0, len(distant_bg))])
                        fp_bg = fp_t[bg_id].unsqueeze(0).expand(32, -1)
                        with torch.no_grad():
                            d_t = teacher.forward_delta(xp, fp_bg)
                        d_c = model.forward_delta(xp, fp_bg)
                        l_iso = lam_iso * F.mse_loss(d_c, d_t)

                    loss = l_hum + l_pig + l_iso
                    if mode == 'ewc':
                        loss = loss + 2.0 * sum((M_cur[i] * (p - theta_star[i]) ** 2).sum() for i, (_, p) in enumerate(named_tr))
                    loss.backward()

                    with torch.no_grad():
                        for i, (_, p) in enumerate(named_tr):
                            if p.grad is not None:
                                s_ema[i].mul_(0.98).add_(p.grad.detach().float() ** 2, alpha=0.02)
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
                            for gname, l0, la in [('lora_A', 3.0, 0.15), ('lora_B', 1.0, 0.05)]:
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
                res.update({'backbone': arch_name, 'method': mode, 'seed': seed})
                all_bench_rows.append(res)

        df_a = pd.DataFrame([r for r in all_bench_rows if r['backbone'] == arch_name])
        print(f"=== {arch_name} 3-SEED SUMMARY ({time.time()-t_arch:.1f}s) ===", flush=True)
        for m in ['zeroshot', 'adamw', 'ewc', 'sflora', 'cellonly', 'xenosf']:
            sub = df_a[df_a['method'] == m]
            print(f"  {m:8s}: MEP={sub['pbmc_MEP_rho'].mean():+.3f}±{sub['pbmc_MEP_rho'].std(ddof=0):.3f} "
                  f"(AUC {sub['pbmc_MEP_auc'].mean():.3f}) | PRED={sub['pbmc_PRED_rho'].mean():+.3f} "
                  f"| TRIAM={sub['pbmc_TRIAM_rho'].mean():+.3f} | TOFA={sub['pbmc_TOFA_rho'].mean():+.3f} "
                  f"| gap={sub['spec_gap'].mean():+.3f}±{sub['spec_gap'].std(ddof=0):.3f} "
                  f"| PAM_AUC={sub['pam_MPL100_auc100'].mean():.3f} | HumRet={sub['hum_delta_ret_pct'].mean():+.1f}%±{sub['hum_delta_ret_pct'].std(ddof=0):.1f}%",
                  flush=True)

    pd.DataFrame(all_spec_rows).to_csv(OUT_DIR / 'backbones_cpa_biolord_spectral.csv', index=False)
    pd.DataFrame(all_bench_rows).to_csv(OUT_DIR / 'backbones_cpa_biolord_3seed.csv', index=False)
    print(f"\nALL CPA-VAE & BIOLORD-FILM VALIDATIONS COMPLETE in {time.time()-t0_all:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
