# -*- coding: utf-8 -*-
"""P1 + P2 + P3 Reviewer-Proof Polish Suite (~5-6 min on RTX 5090):
  P1: 3-seed (101, 201, 301) LoRA+ & LwF for 100% uniform 3-seed Table 1.
  P2: Resting-anchored XCEL -> LPS-inflamed porcine PBMC (log2FC_LD.L) cross-state
      generalization + Hallmark pathway-level concordance (GSEA-like signed mean score).
  P3: Exact Wall-clock (s) & Peak GPU VRAM (GB) profiling: AdamW, EWC, LoRA+, LwF, XCEL.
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


PATHWAY_SETS = {
    'GC_Target_Core': ['FKBP5','TSC22D3','DUSP1','ZBTB16','PER1','ERRFI1','SGK1','KLF9','NFKBIA','KLF15','GILZ','CD163','ANGPTL4','PDK4','DDIT4','CEBPB','PTGER4','IRS2','FOXO1','FOXO3','SOCS1','IL1R2'],
    'IFN_Alpha_Response': ['MX1','MX2','ISG15','IFIT1','IFIT2','IFIT3','OAS1','OAS2','OAS3','OASL','IRF7','STAT1','STAT2','RSAD2','USP18','IFI44','IFI44L','IFI6','ISG20','HERC5','BST2','DDX58','IFIH1','CXCL10','CXCL11'],
    'IFN_Gamma_Response': ['STAT1','IRF1','GBP1','GBP2','GBP4','IDO1','CXCL9','CXCL10','CXCL11','SOCS1','SOCS3','TAP1','TAP2','PSMB8','PSMB9','B2M','HLA-DRA','CD274','ICAM1','VCAM1','CCL2','CCL5','CCL8','TNF','IL15'],
    'TNF_NFkB_Signaling': ['NFKBIA','NFKB1','NFKB2','REL','RELA','RELB','TNFAIP3','TNFAIP2','BIRC3','CCL2','CCL4','CCL5','CXCL1','CXCL2','CXCL8','IL1B','IL6','PTGS2','ICAM1','JUN','JUNB','FOS','FOSB','EGR1','ATF3','CD83','SOD2'],
    'IL6_JAK_STAT3': ['STAT3','STAT1','JAK1','JAK2','JAK3','TYK2','SOCS1','SOCS3','IL6','IL6R','IL6ST','MYC','BCL2','MCL1','PIM1','PIM2','JUNB','CEBPD','CCL2','CXCL10','CSF2RB','IL10RA','IL4R','IFNGR1'],
    'Inflammatory_Response': ['IL1B','IL1A','IL6','TNF','CXCL8','CCL2','CCL3','CCL4','CCL5','CCR1','CCR2','CCR5','TLR2','TLR4','MYD88','NLRP3','CASP1','PTGS2','NFKB1','CD14','CD80','CD86','CD69','MMP9','S100A8','S100A9'],
    'Complement_Coagulation': ['C1QA','C1QB','C1QC','C1R','C1S','C2','C3','C4A','C5AR1','CFB','CFH','CR1','CR2','CD55','CD59','CD46','SERPING1','F3','F5','F10','PLAUR','SERPINE1','THBD','PROCR'],
    'Oxidative_Phosphorylation': ['NDUFA1','NDUFA2','NDUFB1','NDUFS1','NDUFV1','SDHA','SDHB','SDHC','SDHD','UQCRC1','UQCRC2','COX4I1','COX5A','COX6A1','COX7A2','ATP5F1A','ATP5F1B','ATP5MC1','ATP5PD','CS','IDH2','MDH2','CYCS'],
    'Glycolysis_Metabolism': ['HK1','HK2','GPI','PFKM','PFKP','ALDOA','TPI1','GAPDH','PGK1','PGAM1','ENO1','PKM','LDHA','SLC2A1','SLC2A3','PDK1','PDK3','PDK4','PFKFB3','G6PD','PGD','TKT'],
    'Apoptosis_Survival': ['BAX','BAK1','BCL2','BCL2L1','BCL2L11','MCL1','BID','BAD','PUMA','BBC3','PMAIP1','CASP3','CASP7','CASP8','CASP9','FAS','FASLG','TNFRSF10B','XIAP','BIRC2','BIRC3','TP53','CDKN1A','GADD45A'],
    'Cell_Cycle_E2F': ['CDK1','CDK2','CDK4','CDK6','CCNA2','CCNB1','CCND1','CCNE1','E2F1','E2F2','RB1','MKI67','PCNA','MCM2','MCM3','MCM4','MCM5','MCM6','MCM7','TOP2A','BIRC5','AURKA','AURKB','PLK1'],
    'Myc_Ribosome_Translation': ['MYC','MAX','NPM1','NCL','FBL','EIF4E','EIF4A1','EIF4G1','RPL3','RPL4','RPL5','RPL7','RPS2','RPS3','RPS6','EEF1A1','EEF2','NOP56','NOP58','BYSL','ODC1','LDHA'],
    'Hypoxia_Stress': ['HIF1A','VEGFA','LDHA','PDK1','SLC2A1','BNIP3','BNIP3L','DDIT4','NDRG1','PGK1','ENO1','ALDOA','HK2','PFKFB3','ADM','BHLHE40','FOS','JUN','ATF3','GADD45B','HSPA1A','HSP90AA1'],
    'TGFb_Fibrosis_ECM': ['TGFB1','TGFBR1','TGFBR2','SMAD2','SMAD3','SMAD4','SMAD7','SERPINE1','CTGF','CCN2','COL1A1','COL1A2','COL3A1','FN1','ACTA2','TIMP1','MMP2','MMP9','ID1','ID2','ID3','SKIL'],
    'PI3K_AKT_mTOR': ['PIK3CA','PIK3CB','PIK3CD','PIK3R1','AKT1','AKT2','MTOR','RPTOR','RICTOR','RPS6KB1','EIF4EBP1','TSC1','TSC2','PTEN','FOXO1','FOXO3','GSK3B','DDIT4','SGK1','IRS1','IRS2','MAPK1'],
}


def main():
    t0 = time.time()
    maps, sym2id, _ = a216.load_pig_maps()
    sym2id_up = {s.upper().strip(): i for s, i in sym2id.items()}
    all_syms = set(maps['log2FC_D.C'])
    anchor_A, eval_B = a216.half_split(all_syms)
    ranked_A = sorted(anchor_A, key=lambda s: -abs(maps['log2FC_D.C'].get(s, 0.0)))
    anchor_400 = set(ranked_A[:400])
    eval_b_dc  = {s.upper(): maps['log2FC_D.C'][s] for s in eval_B if s in maps['log2FC_D.C']}
    eval_b_ldl = {s.upper(): maps['log2FC_LD.L'][s] for s in eval_B if s in maps['log2FC_LD.L']}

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
    name2m_raw = {n: M_hum[i] for i, (n, _) in enumerate(all_named)}
    base_hum_mlm = eval_human_mlm()
    base_hum_drho = eval_human_drho()
    L_HUM_W = 0.5 / (base_hum_mlm + 1e-8)

    pig_dv_400 = torch.zeros(VV, device=DEV)
    pig_mk_400 = torch.zeros(VV, dtype=torch.bool, device=DEV)
    for s in anchor_400:
        if s in sym2id and sym2id[s] < VV:
            pig_dv_400[sym2id[s]] = maps['log2FC_D.C'][s]
            pig_mk_400[sym2id[s]] = True

    def train_mode(mode, target_rows, dv_tgt, mk_tgt, steps=250, seed=201):
        torch.cuda.reset_peak_memory_stats()
        t_start = time.time()
        tf.load_lora_into(model, base_lora_sd)
        if mode == 'zeroshot':
            return 0.0, 0.0
        model.train()
        for n, p in model.named_parameters():
            if mode == 'xcel':
                p.requires_grad_((n in name2m_g3) and ('chem_encoder' not in n))
            else:
                p.requires_grad_(n in name2m_g3)
        named_tr = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        M_cur = [name2m_g3[n] for n, _ in named_tr]
        M_raw = [name2m_raw[n] for n, _ in named_tr]
        init_p = [p.detach().clone() for _, p in named_tr]
        s_ema = [torch.zeros_like(p, dtype=torch.float32) for _, p in named_tr]
        tgt_set = set(target_rows)
        cos_t = fp_norm @ fp_norm[target_rows[-1]]
        dist_bg = [int(i) for i in range(1, len(fp)) if i not in tgt_set and np.linalg.norm(fp[i]) > 0.1 and float(cos_t[i]) < 0.35]

        if mode == 'loraplus':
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
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    th = teacher(genes=hg, values=he, gen_masks=hgm, key_padding_mask=~hg.eq(tf.PAD_ID), drug_ids=hdids, skip_decoders=False)
                l_extra = 1.0 * ((hout['expr_preds'].float() - th['expr_preds'].float()) ** 2 * hgm).sum() / (hgm.sum() + 1e-8)
            elif mode == 'ewc':
                ewc_pen = 0.0
                for (_, p), p0_i, m_i in zip(named_tr, init_p, M_raw):
                    ewc_pen = ewc_pen + (m_i * (p.float() - p0_i.float()) ** 2).sum()
                l_extra = 50.0 * ewc_pen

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

        torch.cuda.synchronize()
        sec = time.time() - t_start
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        return round(sec, 2), round(vram_gb, 3)

    # =========================================================================
    # P1: 3-Seed LoRA+ and LwF (seeds 101, 201, 301)
    # =========================================================================
    print("\n=== P1: 3-Seed LoRA+ (ICML 2024) & LwF (TPAMI 2018) ===", flush=True)
    p1_rows = []
    for mode in ['loraplus', 'lwf']:
        for seed in [101, 201, 301]:
            sec, vram = train_mode(mode, comp_all[mep_name], pig_dv_400, pig_mk_400, steps=250, seed=seed)
            model.eval()
            rng_e = np.random.default_rng(999)
            dmep, okm = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
            dprd, okp = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[pred_name], bs=32, cap=256, rng=rng_e)
            dtri, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[triam_name], bs=32, cap=256, rng=rng_e)
            dtof, okf = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[tofa_name], bs=32, cap=256, rng=rng_e)
            r_m, a_m, _, _ = score_sig(dmep, okm, eval_b_dc, vocab_up)
            r_p, _, _, _ = score_sig(dprd, okp, eval_b_dc, vocab_up)
            r_t, _, _, _ = score_sig(dtri, okt, eval_b_dc, vocab_up)
            r_f, _, _, _ = score_sig(dtof, okf, eval_b_dc, vocab_up)
            hret = round(100.0 * eval_human_drho() / (base_hum_drho + 1e-8), 1)
            gap = round(r_m - r_f, 4)
            p1_rows.append({'method': mode, 'seed': seed, 'pbmc_MEP_rho': r_m, 'pbmc_MEP_auc': a_m,
                            'unseen_PRED_rho': r_p, 'unseen_TRIAM_rho': r_t, 'spill_TOFA_rho': r_f,
                            'spec_gap': gap, 'hum_ret_pct': hret, 'wall_sec': sec, 'peak_vram_gb': vram})
            print(f"  [{mode:8s} s={seed}] MEP={r_m:+.3f}(AUC={a_m:.3f}) PRED={r_p:+.3f} TRIAM={r_t:+.3f} TOFA={r_f:+.3f} gap={gap:+.3f} HumRet={hret:.1f}% ({sec:.1f}s, {vram:.2f}GB)", flush=True)
    df_p1 = pd.DataFrame(p1_rows)
    df_p1.to_csv(OUT_DIR / 'exp_p1_3seed_modern.csv', index=False)
    for m in ['loraplus', 'lwf']:
        sub = df_p1[df_p1['method'] == m]
        print(f"  >>> {m:8s} 3-SEED MEAN±SD: MEP={sub['pbmc_MEP_rho'].mean():+.3f}±{sub['pbmc_MEP_rho'].std():.3f} "
              f"TRIAM={sub['unseen_TRIAM_rho'].mean():+.3f}±{sub['unseen_TRIAM_rho'].std():.3f} "
              f"TOFA={sub['spill_TOFA_rho'].mean():+.3f}±{sub['spill_TOFA_rho'].std():.3f} "
              f"GAP={sub['spec_gap'].mean():+.3f}±{sub['spec_gap'].std():.3f} "
              f"HumRet={sub['hum_ret_pct'].mean():.1f}±{sub['hum_ret_pct'].std():.1f}%", flush=True)

    # =========================================================================
    # P2 & P3: Compute Profile (AdamW, EWC, XCEL) + LPS Cross-State + Pathway GSEA
    # =========================================================================
    print("\n=== P2 & P3: Compute Profile + LPS-Inflamed Cross-State + Pathway Concordance ===", flush=True)
    p3_rows = []
    # Add LoRA+ and LwF mean compute from P1
    for m in ['loraplus', 'lwf']:
        sub = df_p1[df_p1['method'] == m]
        p3_rows.append({'method': m, 'trainable_params_M': 3.26, 'wall_sec_250steps': round(sub['wall_sec'].mean(), 2),
                        'peak_vram_gb': round(sub['peak_vram_gb'].mean(), 3)})

    deltas_for_p2 = {}
    for mode, n_par in [('zeroshot', 0.0), ('adamw', 3.26), ('ewc', 3.26), ('xcel', 0.79)]:
        sec, vram = train_mode(mode, comp_all[mep_name], pig_dv_400, pig_mk_400, steps=250, seed=201)
        if mode != 'zeroshot':
            p3_rows.append({'method': mode, 'trainable_params_M': n_par, 'wall_sec_250steps': sec, 'peak_vram_gb': vram})
            print(f"  [Compute {mode:6s}] params={n_par:.2f}M | wall={sec:.2f}s | peak_vram={vram:.3f}GB", flush=True)
        model.eval()
        rng_e = np.random.default_rng(999)
        dmep, okm = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[mep_name], bs=32, cap=256, rng=rng_e)
        dtri, okt = a216.delta_signature(model, collate, pb_ds, pb_idx, comp_max[triam_name], bs=32, cap=256, rng=rng_e)
        deltas_for_p2[mode] = (dmep, okm, dtri, okt)

    pd.DataFrame(p3_rows).to_csv(OUT_DIR / 'exp_p3_compute_profile.csv', index=False)

    # Evaluate Resting-anchored -> LPS-Inflamed porcine PBMC (log2FC_LD.L, Split-B)
    p2_lps_rows = []
    for mode in ['zeroshot', 'adamw', 'ewc', 'xcel']:
        dmep, okm, dtri, okt = deltas_for_p2[mode]
        r_dc, a_dc, ak_dc, n_dc = score_sig(dmep, okm, eval_b_dc, vocab_up)
        r_ld, a_ld, ak_ld, n_ld = score_sig(dmep, okm, eval_b_ldl, vocab_up)
        r_ld_tr, a_ld_tr, ak_ld_tr, _ = score_sig(dtri, okt, eval_b_ldl, vocab_up)
        p2_lps_rows.append({'method': mode, 'resting_MEP_rho': r_dc, 'resting_MEP_auc': a_dc,
                            'lps_MEP_rho': r_ld, 'lps_MEP_auc': a_ld, 'lps_MEP_auc100': ak_ld,
                            'lps_TRIAM_rho': r_ld_tr, 'lps_TRIAM_auc': a_ld_tr})
        print(f"  [LPS Cross-State {mode:8s}] Resting_MEP={r_dc:+.3f} -> LPS_MEP={r_ld:+.3f} (AUC={a_ld:.3f}, AUC100={ak_ld:.3f}) | LPS_TRIAM={r_ld_tr:+.3f}", flush=True)
    pd.DataFrame(p2_lps_rows).to_csv(OUT_DIR / 'exp_p2_lps_cross_state.csv', index=False)

    # Pathway-level signed score concordance on strictly held-out Split-B genes (ZeroShot vs XCEL)
    dm_zs, ok_zs, _, _ = deltas_for_p2['zeroshot']
    dm_xc, ok_xc, _, _ = deltas_for_p2['xcel']
    pw_rows = []
    for pw, genes in PATHWAY_SETS.items():
        # Use strictly Split-B genes (or all mapped eval genes in pathway)
        p_zs, p_xc, p_true = [], [], []
        for g in genes:
            gu = g.upper()
            if gu in eval_b_dc:
                gid = vocab_up.get(gu, -1)
                if 0 <= gid < len(dm_xc) and ok_xc[gid] and ok_zs[gid]:
                    p_zs.append(float(dm_zs[gid]))
                    p_xc.append(float(dm_xc[gid]))
                    p_true.append(float(eval_b_dc[gu]))
        if len(p_true) >= 3:
            pw_rows.append({
                'pathway': pw, 'n_splitB_genes': len(p_true),
                'true_mean_log2FC': round(float(np.mean(p_true)), 4),
                'zeroshot_mean_pred': round(float(np.mean(p_zs)), 4),
                'xcel_mean_pred': round(float(np.mean(p_xc)), 4),
            })
    df_pw = pd.DataFrame(pw_rows)
    r_pw_zs = float(spearmanr(df_pw['zeroshot_mean_pred'], df_pw['true_mean_log2FC']).statistic)
    r_pw_xc = float(spearmanr(df_pw['xcel_mean_pred'], df_pw['true_mean_log2FC']).statistic)
    print(f"  [Pathway-Level Concordance ({len(df_pw)} pathways on Split-B)] ZeroShot rho={r_pw_zs:+.3f} -> XCEL rho={r_pw_xc:+.3f}", flush=True)
    df_pw['pw_rho_zeroshot'] = round(r_pw_zs, 4)
    df_pw['pw_rho_xcel'] = round(r_pw_xc, 4)
    df_pw.to_csv(OUT_DIR / 'exp_p2_pathway_concordance.csv', index=False)

    print(f"\n=== ALL P1+P2+P3 POLISH EXPERIMENTS COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == '__main__':
    main()
