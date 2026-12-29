# -*- coding: utf-8 -*-
"""Regenerate all 7 consolidated XCEL figures with 2x LARGER printed-page fonts!
Key optical rule: compact 12-13 inch canvas + 12.5-14.5 pt native fonts so when
placed at \textwidth (~6.7 in) in an A4 PDF, printed text renders at a crisp 7.5-8.5 pt!
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE = r'C:\Users\Administrator\.gemini\antigravity\scratch\xeno_virtual_cell'
RES  = os.path.join(BASE, 'results_vc_cl_explore')
OUT  = os.path.join(BASE, 'figures_nc_v5_7figs')
os.makedirs(OUT, exist_ok=True)

C_XCEL = '#0F4D92'
C_ADAM = '#D95F02'
C_ZERO = '#7F8C8D'
C_EWC  = '#7570B3'
C_CELL = '#E7298A'
C_TEAL = '#1B9E77'
C_GOLD = '#E6AB02'

# 2x LARGER PRINTED FONTS (high font-to-canvas ratio)
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 12.5,
    'axes.titlesize': 14.0,
    'axes.titleweight': 'bold',
    'axes.labelsize': 13.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.labelsize': 11.5,
    'ytick.labelsize': 11.5,
    'legend.fontsize': 10.8,
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42,
})

def save_fig(fig, name):
    fig.savefig(os.path.join(OUT, f'{name}.pdf'))
    fig.savefig(os.path.join(OUT, f'{name}.png'), dpi=300)
    plt.close(fig)
    print(f'Saved {name}.pdf / .png')

# Load CSVs
suiteA = pd.read_csv(os.path.join(RES, 'suiteA_multiseed_300steps.csv'))
gA = suiteA.groupby('method').agg(['mean', 'std'])
suiteB = pd.read_csv(os.path.join(RES, 'suiteB_jaki_crossclass.csv')).set_index('method')
cb = pd.read_csv(os.path.join(RES, 'compact_backbones_universal_3seed.csv'))
tx1b = pd.read_csv(os.path.join(RES, 'backbone_tx1_1b_results.csv')).set_index('method')
tx1b_sp = pd.read_csv(os.path.join(RES, 'backbone_tx1_1b_spectral.csv'))
seq = pd.read_csv(os.path.join(RES, 'exp1_sequential_cl_3tasks.csv'))
atlas = pd.read_csv(os.path.join(RES, 'enrich_sec3_24drug_atlas.csv'))
scale = pd.read_csv(os.path.join(RES, 'suiteA_gene_scaling.csv'))
panels = pd.read_csv(os.path.join(RES, 'exp2_panel_selection_400.csv'))
dose = pd.read_csv(os.path.join(RES, 'final_dose_monotonicity.csv'))
pca = pd.read_csv(os.path.join(RES, 'wetlab_pam_15samples_pca.csv'))
boot = pd.read_csv(os.path.join(RES, 'final_per_donor_wetlab_and_bootstrap.csv'))
dyn = pd.read_csv(os.path.join(RES, 'enrich_sec5_online_dynamics.csv'))
lyr = pd.read_csv(os.path.join(RES, 'enrich_sec5_layerwise_drift.csv'))
hp  = pd.read_csv(os.path.join(RES, 'exp4_hyperparam_sensitivity.csv'))
org = pd.read_csv(os.path.join(RES, 'exp3_cross_organ_xenograft.csv'))
df14 = pd.read_csv(os.path.join(RES, 'summary_14cohorts_6species.csv'))
nc1_mod = pd.read_csv(os.path.join(RES, 'exp_nc1_modern_baselines.csv')).set_index('method')
nc3_evo = pd.read_csv(os.path.join(RES, 'exp_nc3_evolutionary_stratification.csv'))
nc4_ptec = pd.read_csv(os.path.join(RES, 'exp_nc4_ptec_4organ_xenograft.csv'))
nc5_noise = pd.read_csv(os.path.join(RES, 'exp_nc5_noise_robustness.csv'))
p1_3s = pd.read_csv(os.path.join(RES, 'exp_p1_3seed_modern.csv')).groupby('method').agg(['mean', 'std'])

# =====================================================================
# FIGURE 1: Traditional Failures & Spectral Root Causes (3x2 layout for HUGE fonts!)
# =====================================================================
fig, axes = plt.subplots(3, 2, figsize=(12.2, 13.8))

# 1a
ax = axes[0, 0]
labels_1a = ['Human DEX (Infl.)', 'Human DEX (Base)', 'Biolord 3.9M ZS', 'CPA 3.7M ZS',
             'scGPT 68.8M ZS', 'Tahoe 70M ZS', 'Tahoe 1B ZS', 'XCEL (400g)']
vals_1a   = [-0.145, 0.180, 0.026, 0.006, 0.009, 0.013, 0.025, 0.369]
cols_1a   = ['#B0B0B0', '#969696', C_ZERO, C_ZERO, C_ZERO, C_ZERO, C_ZERO, C_XCEL]
y = np.arange(len(labels_1a))
bars = ax.barh(y, vals_1a, color=cols_1a, height=0.66, alpha=0.92)
ax.axvline(0, color='#333333', lw=1.1)
for b, v in zip(bars, vals_1a):
    xpos = v + 0.014 if v >= 0 else v - 0.014
    ax.text(xpos, b.get_y()+b.get_height()/2, f'{v:+.3f}', va='center', ha='left' if v>=0 else 'right',
            fontsize=10.5, fontweight='bold' if v>0.3 else 'normal', color=C_XCEL if v>0.3 else '#222222')
ax.set_yticks(y); ax.set_yticklabels(labels_1a, fontsize=10.8)
ax.set_xlim(-0.27, 0.50); ax.set_xlabel('Porcine Held-Out Spearman $\\rho$')
ax.set_title('a  Zero-Shot & Direct Wet-Lab Failure', loc='left', pad=8)

# 1b
ax = axes[0, 1]
groups = ['Chem\n(75.8%)', 'LoRA-A\n(10.7%)', 'LoRA-B\n(13.5%)']
x = np.arange(3); w = 0.36
b1 = ax.bar(x - w/2, [26.0, 2.0, 2.0], width=w, color=C_ADAM, alpha=0.9, label='Target/Human Grad (%)')
b2 = ax.bar(x + w/2, [1.2, 15.8, 26.1], width=w, color=C_XCEL, alpha=0.9, label='Porcine Eff. Rank (%)')
for b in b1:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.9, f'{b.get_height():.0f}%', ha='center', fontsize=10.8, fontweight='bold', color=C_ADAM)
for b in b2:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.9, f'{b.get_height():.1f}%', ha='center', fontsize=10.8, fontweight='bold', color=C_XCEL)
ax.annotate('13x Hijacking', xy=(-w/2, 26), xytext=(0.48, 30.0), fontsize=10.8, fontweight='bold', color=C_ADAM,
            arrowprops=dict(arrowstyle='->', color=C_ADAM, lw=1.4))
ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(0, 38); ax.set_ylabel('Percentage (%)')
ax.set_title('b  13x Chemical Gradient Hijacking', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

# 1c
ax = axes[1, 0]
ax.bar([0, 1], [1.02e-4, 4.85e-2], width=0.48, color=[C_ADAM, C_XCEL], alpha=0.92)
ax.set_yscale('log'); ax.set_ylim(3e-5, 0.38)
ax.text(0, 1.45e-4, '1.02e-4', ha='center', va='bottom', fontsize=11.5, fontweight='bold', color=C_ADAM)
ax.text(1, 6.8e-2, '4.85e-2\n(473x higher)', ha='center', va='bottom', fontsize=11.0, fontweight='bold', color=C_XCEL)
ax.text(0.5, 0.0022, 'Human Rank: 0.07%\nLoRA-B O_spec = 0.066\n(>99% Free Capacity)',
        ha='center', va='center', fontsize=10.4, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.35', fc='#EEF6FF', ec=C_XCEL))
ax.set_xticks([0, 1]); ax.set_xticklabels(['Chem Fisher', 'Cellular Fisher']); ax.set_ylabel('Mean Fisher (log)')
ax.set_title('c  473x Fisher Scale Mismatch', loc='left', pad=8)

# 1d
ax = axes[1, 1]
meths = ['adamw', 'cellonly', 'ewc', 'sflora', 'xenosf']
m_lbls = ['AdamW', 'CellOnly', 'EWC', 'Flat SF', 'XCEL']
mep_m  = [gA.loc[m, ('pbmc_MEP_rho', 'mean')] for m in meths]
tofa_m = [gA.loc[m, ('pbmc_TOFA_rho', 'mean')] for m in meths]
x5 = np.arange(5); w = 0.36
ax.bar(x5 - w/2, mep_m, width=w, color=C_XCEL, alpha=0.92, label='Target GC (MEP)')
ax.bar(x5 + w/2, tofa_m, width=w, color=C_ADAM, alpha=0.88, label='Off-Target JAKi (↓)')
for i, (mv, tv) in enumerate(zip(mep_m, tofa_m)):
    ax.text(i - w/2, mv+0.012, f'{mv:.2f}', ha='center', fontsize=10.2, fontweight='bold', color=C_XCEL)
    ax.text(i + w/2, tv+0.012, f'{tv:.2f}', ha='center', fontsize=10.2, fontweight='bold', color=C_ADAM)
ax.set_xticks(x5); ax.set_xticklabels(m_lbls); ax.set_ylim(0, 0.52); ax.set_ylabel('Held-Out Spearman $\\rho$')
ax.set_title('d  Target Plasticity vs Off-Target Spillover', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

# 1e
ax = axes[2, 0]
hret_m = [gA.loc[m, ('hum_delta_ret_pct', 'mean')] for m in meths]
hret_s = [gA.loc[m, ('hum_delta_ret_pct', 'std')] for m in meths]
cols_e = [C_ADAM, C_CELL, C_EWC, C_GOLD, C_XCEL]
ax.bar(x5, hret_m, yerr=hret_s, width=0.56, color=cols_e, alpha=0.92, capsize=4, error_kw={'lw': 1.5})
ax.axhline(100, color='#444444', ls='--', lw=1.1); ax.axhline(0, color='#333333', lw=1.0)
for i, (v, s) in enumerate(zip(hret_m, hret_s)):
    ypos = v + s + 8 if v >= 0 else v - s - 22
    ax.text(i, ypos, f'{v:+.0f}%', ha='center', fontsize=10.6, fontweight='bold', color=cols_e[i])
ax.set_xticks(x5); ax.set_xticklabels(m_lbls); ax.set_ylim(-185, 180); ax.set_ylabel('Human Retention (%)')
ax.set_title('e  Catastrophic Forgetting vs Retention', loc='left', pad=8)

# 1f
ax = axes[2, 1]
sp1b = tx1b_sp[tx1b_sp['group'].isin(['chem', 'lora_A', 'lora_B'])].set_index('group')
gr1b = [float(sp1b.loc[k, 'grad_ratio_pig_hum']) for k in ['chem', 'lora_A', 'lora_B']]
os1b = [float(sp1b.loc[k, 'O_spec']) for k in ['chem', 'lora_A', 'lora_B']]
x3 = np.arange(3); w = 0.36
ax.bar(x3 - w/2, gr1b, width=w, color=C_ADAM, alpha=0.9, label='Target/Human Grad')
ax.bar(x3 + w/2, os1b, width=w, color=C_TEAL, alpha=0.9, label='Overlap $O_{\\mathrm{spec}}$')
for i, (v1, v2) in enumerate(zip(gr1b, os1b)):
    ax.text(i - w/2, v1+0.03, f'{v1:.2f}', ha='center', fontsize=10.6, fontweight='bold', color=C_ADAM)
    ax.text(i + w/2, v2+0.03, f'{v2:.2f}', ha='center', fontsize=10.6, fontweight='bold', color=C_TEAL)
ax.set_xticks(x3); ax.set_xticklabels(['Chem (1B)', 'LoRA-A (1B)', 'LoRA-B (1B)']); ax.set_ylim(0, 1.18); ax.set_ylabel('Ratio / Overlap')
ax.set_title('f  Scale-Invariant Law at 1B Scale', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

plt.tight_layout(pad=1.6)
save_fig(fig, 'fig1_traditional_failures')

# =====================================================================
# FIGURE 2: XCEL Innovation, Pareto, Ablation, Bootstrap, 5 Models & Seq CL (3x2)
# =====================================================================
fig, axes = plt.subplots(3, 2, figsize=(12.4, 14.0))

# 2a
ax = axes[0, 0]
ax.set_xlim(0, 10); ax.set_ylim(0, 7.2); ax.axis('off')
ax.set_title('a  XCEL Four-Pillar Continual Framework', loc='left', pad=6)
def sbox(ax, x, y, w, h, txt, fc='#F4F7FB', ec=C_XCEL, lw=1.6, fs=9.8, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.09,rounding_size=0.16', fc=fc, ec=ec, lw=lw)
    ax.add_patch(p)
    ax.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', color='#111111', linespacing=1.22)

sbox(ax, 0.08, 5.45, 9.84, 1.25, 'Human Virtual Cell (3.7M-1B) + 400 Anchor Genes\nUnmasked Fisher M_hum -> Group Conservation', fc='#EAEFF7', ec=C_XCEL, fs=10.0, bold=True)
sbox(ax, 0.08, 3.35, 4.72, 1.60, '1. ChemLock (4.1x Fewer)\nFreeze chem_encoder\nKeeps congener manifold', fc='#FFF5EE', ec=C_ADAM, fs=9.6)
sbox(ax, 5.20, 3.35, 4.72, 1.60, '2. Asym-SPC + Thermostat\nWiener (λ_A=3 > λ_B=1)\nClosed-loop μ_t ∈ [0.25,4]', fc='#EEF6FF', ec=C_XCEL, fs=9.6)
sbox(ax, 0.08, 1.15, 4.72, 1.60, '3. SOAP-AC RMS Closure\nPer-matrix RMS restore\nPrevents starvation', fc='#EEF9F4', ec=C_TEAL, fs=9.6)
sbox(ax, 5.20, 1.15, 4.72, 1.60, '4. Margin-ChemIso (0 Lab.)\nPin 630 drugs (<0.35)\nKills shortcut & blow-up', fc='#F6EFFB', ec=C_EWC, fs=9.6)
sbox(ax, 0.4, 0.05, 9.2, 0.72, 'Pareto-Optimal, Norm-Stable, Zero-Forgetting XCEL', fc=C_XCEL, ec=C_XCEL, fs=10.0, bold=True)
ax.texts[-1].set_color('white')
for (x1,y1,x2,y2) in [(2.4,5.45,2.4,4.95),(7.6,5.45,7.6,4.95),(2.4,3.35,2.4,2.75),(7.6,3.35,7.6,2.75),(2.4,1.15,3.5,0.77),(7.6,1.15,6.5,0.77)]:
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle='-|>', mutation_scale=13, lw=1.4, color='#333333'))

# 2b
ax = axes[0, 1]
pts = [
    ('ZeroShot', -0.003, 0.0, 100.0, 0.0, C_ZERO, 's', (0.012, 16)),
    ('Ridge', 0.000, 0.0, 0.0, 0.0, '#666666', 'X', (0.012, -8)),
    ('AdamW', gA.loc['adamw',('spec_gap','mean')], gA.loc['adamw',('spec_gap','std')], gA.loc['adamw',('hum_delta_ret_pct','mean')], gA.loc['adamw',('hum_delta_ret_pct','std')], C_ADAM, '^', (0.015, 12)),
    ('CellOnly', gA.loc['cellonly',('spec_gap','mean')], gA.loc['cellonly',('spec_gap','std')], gA.loc['cellonly',('hum_delta_ret_pct','mean')], gA.loc['cellonly',('hum_delta_ret_pct','std')], C_CELL, 'D', (0.012, -24)),
    ('EWC', gA.loc['ewc',('spec_gap','mean')], gA.loc['ewc',('spec_gap','std')], gA.loc['ewc',('hum_delta_ret_pct','mean')], gA.loc['ewc',('hum_delta_ret_pct','std')], C_EWC, 'v', (-0.068, 12)),
    ('Flat SF', gA.loc['sflora',('spec_gap','mean')], gA.loc['sflora',('spec_gap','std')], gA.loc['sflora',('hum_delta_ret_pct','mean')], gA.loc['sflora',('hum_delta_ret_pct','std')], C_GOLD, 'P', (-0.032, -32)),
    ('LwF', p1_3s.loc['lwf',('spec_gap','mean')], p1_3s.loc['lwf',('spec_gap','std')], p1_3s.loc['lwf',('hum_ret_pct','mean')], p1_3s.loc['lwf',('hum_ret_pct','std')], '#8C564B', '<', (-0.075, -30)),
    ('LoRA+', p1_3s.loc['loraplus',('spec_gap','mean')], p1_3s.loc['loraplus',('spec_gap','std')], p1_3s.loc['loraplus',('hum_ret_pct','mean')], p1_3s.loc['loraplus',('hum_ret_pct','std')], C_TEAL, '>', (-0.088, -28)),
    ('XCEL', gA.loc['xenosf',('spec_gap','mean')], gA.loc['xenosf',('spec_gap','std')], gA.loc['xenosf',('hum_delta_ret_pct','mean')], gA.loc['xenosf',('hum_delta_ret_pct','std')], C_XCEL, 'o', (-0.068, 22)),
]
for lbl, sx, sxe, ry, rye, col, mk, (dx, dy) in pts:
    ax.errorbar(sx, ry, xerr=sxe, yerr=rye, fmt=mk, color=col, ms=10.5 if lbl=='XCEL' else 8.2, capsize=3.5, lw=1.6, zorder=5 if lbl=='XCEL' else 3)
    ax.text(sx+dx, ry+dy, lbl, fontsize=10.2, fontweight='bold' if lbl=='XCEL' else 'normal', color=col)
ax.axhline(100, color='#666666', ls='--', lw=1.0); ax.axvline(0, color='#999999', ls=':', lw=1.0)
ax.set_xlabel('Specificity Gap (MEP - TOFA)'); ax.set_ylabel('Human Retention (%)')
ax.set_xlim(-0.06, 0.44); ax.set_ylim(-185, 175)
ax.set_title('b  3-Seed Pareto Frontier (9 Methods)', loc='left', pad=8)

# 2c
ax = axes[1, 0]
ab_lbls = ['Full\nXCEL', '-Chem\nIso', '-Chem\nLock', '-RMS\nClos.', 'AdamW']
ab_spec = [0.299, 0.165, 0.118, 0.145, 0.154]
ab_aux  = [0.688, 0.610, 0.560, 0.523, 0.678]
xa = np.arange(5); w = 0.36
ax.bar(xa - w/2, ab_spec, width=w, color=C_XCEL, alpha=0.92, label='Spec. Gap / TRIAM $\\rho$')
ax.bar(xa + w/2, [v - 0.45 for v in ab_aux], width=w, color=C_TEAL, alpha=0.88, label='Blind PAM AUC - 0.45')
for i, (s, a) in enumerate(zip(ab_spec, ab_aux)):
    ax.text(i - w/2, s+0.009, f'{s:.2f}', ha='center', fontsize=10.0, fontweight='bold', color=C_XCEL)
    ax.text(i + w/2, a-0.45+0.009, f'{a:.2f}', ha='center', fontsize=10.0, fontweight='bold', color=C_TEAL)
ax.set_xticks(xa); ax.set_xticklabels(ab_lbls); ax.set_ylim(0, 0.40); ax.set_ylabel('Score / Margin')
ax.set_title('c  Component Ablation Non-Redundancy', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

# 2d
ax = axes[1, 1]
b_tasks = [('Pig_PBMC_SplitB_MEP', 'Pig PBMC\nMEP'), ('Pig_PBMC_SplitB_TRIAM', 'Unseen\nTRIAM')]
yp = np.arange(2)
for m, col, lbl, off in [('zeroshot', C_ZERO, 'ZeroShot', -0.22), ('adamw', C_ADAM, 'AdamW', 0.0), ('xenosf', C_XCEL, 'XCEL', 0.22)]:
    rhos, lo_e, hi_e = [], [], []
    for tk, _ in b_tasks:
        r = boot[(boot['benchmark']==tk) & (boot['method']==m)].iloc[0]
        rhos.append(r['rho']); lo_e.append(r['rho']-r['ci95_lo']); hi_e.append(r['ci95_hi']-r['rho'])
    ax.barh(yp+off, rhos, height=0.20, xerr=[lo_e, hi_e], color=col, alpha=0.92, capsize=4, error_kw={'lw': 1.5}, label=lbl)
ax.axvline(0, color='#333333', lw=1.0)
ax.text(0.415, 0.22, 'p < 0.001', fontsize=10.8, fontweight='bold', color=C_XCEL, va='center')
ax.text(0.398, 1.22, 'p < 0.001', fontsize=10.8, fontweight='bold', color=C_XCEL, va='center')
ax.set_yticks(yp); ax.set_yticklabels([l for _, l in b_tasks])
ax.set_xlim(-0.08, 0.56); ax.set_xlabel('Held-Out $\\rho$ (95% Bootstrap CI)')
ax.set_title('d  Bootstrap 95% CIs & Permutation Tests', loc='left', pad=8)
ax.legend(frameon=False, loc='lower right')

# 2e
ax = axes[2, 0]
cb_m = cb.groupby(['backbone', 'method'])['spec_gap'].mean()
b_names = ['CPA\n3.7M', 'Biolord\n3.9M', 'scGPT\n68.8M', 'Tahoe\n70M', 'Tahoe\n1B']
aw_gaps = [cb_m[('CPA-Factorized-6M','adamw')], cb_m[('Biolord-Factorized-8M','adamw')],
           cb_m[('scGPT-Compact-12M','adamw')], gA.loc['adamw',('spec_gap','mean')], tx1b.loc['adamw','spec_gap']]
xc_gaps = [cb_m[('CPA-Factorized-6M','xenosf')], cb_m[('Biolord-Factorized-8M','xenosf')],
           cb_m[('scGPT-Compact-12M','xenosf')], gA.loc['xenosf',('spec_gap','mean')], tx1b.loc['xenosf','spec_gap']]
gains = ['2.4x', '3.9x', '6.6x', '1.9x', '1.1x\n(2.3xH)']
x5 = np.arange(5); w = 0.36
ax.bar(x5 - w/2, aw_gaps, width=w, color=C_ADAM, alpha=0.88, label='AdamW')
ax.bar(x5 + w/2, xc_gaps, width=w, color=C_XCEL, alpha=0.92, label='XCEL')
for i, (gv, gt) in enumerate(zip(xc_gaps, gains)):
    ax.text(i + w/2, gv + 0.010, gt, ha='center', va='bottom', fontsize=10.0, fontweight='bold', color=C_XCEL)
ax.text(0.03, 0.67, 'Coupling Law:\nCPA +6.7x\nBiolord +11.5x', transform=ax.transAxes, fontsize=9.8, fontweight='bold',
        color=C_TEAL, bbox=dict(boxstyle='round,pad=0.3', fc='#EEF9F4', ec=C_TEAL))
ax.set_xticks(x5); ax.set_xticklabels(b_names); ax.set_ylim(0, 0.38); ax.set_ylabel('Specificity Gap')
ax.set_title('e  5 VC Models (3.7M-1B) & Coupling Law', loc='left', pad=8)
ax.legend(frameon=False, loc='upper left')

# 2f
ax = axes[2, 1]
stages = ['T0\nHuman', 'T1\nPig GC', 'T2\n+JAKi', 'T3\n+Mouse']
xs = np.arange(4)
for m, col, lbl, mk in [('adamw', C_ADAM, 'AdamW', '^'), ('ewc', C_EWC, 'EWC', 'v'), ('xenosf', C_XCEL, 'XCEL', 'o')]:
    sub = seq[seq['method'] == m]
    rets = [100.0, float(sub[sub['stage']=='T1_PigGC']['T0_Human_ret_pct'].iloc[0]),
            float(sub[sub['stage']=='T2_PigJAK']['T0_Human_ret_pct'].iloc[0]),
            float(sub[sub['stage']=='T3_MouseFas']['T0_Human_ret_pct'].iloc[0])]
    ax.plot(xs, rets, marker=mk, lw=2.6, ms=9, color=col, label=lbl)
ax.axhline(100, color='#666666', ls='--', lw=1.0); ax.axhline(0, color='#999999', ls=':', lw=1.0)
ax.text(2.0, 110, 'T1 87% ret\nT2 0.822', ha='center', fontsize=10.0, fontweight='bold', color=C_XCEL)
ax.text(3.0, 42, 'T2 0.832 (0% fgt)\nT3 0.679', ha='right', fontsize=10.0, fontweight='bold', color=C_XCEL)
ax.set_xticks(xs); ax.set_xticklabels(stages); ax.set_ylim(-82, 138); ax.set_ylabel('Human Retention (%)')
ax.set_title('f  3-Task Sequential Continual Learning', loc='left', pad=8)
ax.legend(frameon=False, loc='lower left')

plt.tight_layout(pad=1.6)
save_fig(fig, 'fig2_xcel_innovation_and_universal')

# =====================================================================
# FIGURE 3: Broad Porcine Multi-Drug Generalization, Robustness & Baselines (4x2)
# =====================================================================
fig, axes = plt.subplots(4, 2, figsize=(12.4, 15.6))

# 3a
ax = axes[0, 0]
present = list(atlas['drug_class'].unique())
short_map = {'Glucocorticoid':'GC', 'JAKi':'JAKi', 'mTOR/Immuno':'mTOR',
             'Kinase/MAPK':'Kinase', 'HDAC/Epigenetic':'HDAC',
             'Anti-inflam/Polyphenol':'Anti-\ninf.', 'Other Clinical':'Other'}
cls_lbls = [short_map.get(c, c[:5]) for c in present]
aw_cls = [atlas[(atlas['method']=='adamw') & (atlas['drug_class']==c)]['rho_vs_pigGC'].abs().mean() for c in present]
xc_cls = [atlas[(atlas['method']=='xenosf') & (atlas['drug_class']==c)]['rho_vs_pigGC'].abs().mean() for c in present]
x = np.arange(len(present)); w = 0.36
ax.bar(x - w/2, aw_cls, width=w, color=C_ADAM, alpha=0.88, label='AdamW (1.74x)')
ax.bar(x + w/2, xc_cls, width=w, color=C_XCEL, alpha=0.92, label='XCEL (12.44x)')
ax.set_xticks(x); ax.set_xticklabels(cls_lbls, fontsize=10.2); ax.set_ylim(0, 0.46)
ax.set_ylabel('Mean $|\\rho|$ vs Pig GC')
ax.text(3.3, 0.30, '7.0x lower spillover\n(21 non-GC drugs)', ha='center', fontsize=10.2, fontweight='bold',
        color=C_XCEL, bbox=dict(boxstyle='round,pad=0.3', fc='#EEF6FF', ec=C_XCEL))
ax.set_title('a  24-Drug / 6-Class Porcine Atlas', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

# 3b
ax = axes[0, 1]
mat_xc = np.load(os.path.join(RES, 'enrich_sec3_24drug_corr_xenosf.npy'))
im = ax.imshow(mat_xc, cmap='RdBu_r', vmin=-0.5, vmax=1.0, aspect='auto')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Pairwise $\\rho$')
ax.set_xlabel('24 Clinical Drugs (by Class)'); ax.set_ylabel('24 Clinical Drugs')
ax.set_title('b  XCEL 24x24 Class Modularity Matrix', loc='left', pad=8)

# 3c
ax = axes[1, 0]
ncol = 'n_anchor' if 'n_anchor' in scale.columns else ('N' if 'N' in scale.columns else [c for c in scale.columns if 'n' in c.lower()][0])
mcol = 'method' if 'method' in scale.columns else 'arm'
for m, col, lbl, mk in [('adamw', C_ADAM, 'AdamW (Gap)', '^'), ('xenosf', C_XCEL, 'XCEL (Gap)', 'o')]:
    sub = scale[scale[mcol] == m].sort_values(ncol)
    ax.plot(np.log10(sub[ncol]), sub['spec_gap'], marker=mk, lw=2.6, ms=8.5, color=col, label=lbl)
    if m == 'xenosf':
        ax.plot(np.log10(sub[ncol]), sub['pbmc_MEP_rho'], marker='s', lw=2.2, ls='--', ms=7.5, color=C_TEAL, label='XCEL (MEP)')
ax.axvline(np.log10(400), color='#555555', ls=':', lw=1.4)
ax.text(np.log10(400)+0.07, 0.06, 'N = 400\n(<1%)', fontsize=10.6, fontweight='bold')
ax.set_xticks([np.log10(n) for n in [50,100,200,400,1000,5184]]); ax.set_xticklabels(['50','100','200','400','1k','5.2k'])
ax.set_xlabel('Anchor Genes (N)'); ax.set_ylabel('Held-Out Score'); ax.set_ylim(0, 0.46)
ax.set_title('c  Anchor-Gene Scaling Law', loc='left', pad=8)
ax.legend(frameon=False, loc='lower right')

# 3d
ax = axes[1, 1]
j_lbls = ['TOF1K\nAUC100', 'TOF100\nAUC100', 'GC Spill.\n(↓)', 'Hum. Ret.\n(/100)']
zs_j = [suiteB.loc['zeroshot','TOF1000_auc100'], suiteB.loc['zeroshot','TOF100_auc100'], abs(suiteB.loc['zeroshot','MEP_spillover_rho']), 1.00]
aw_j = [suiteB.loc['adamw','TOF1000_auc100'], suiteB.loc['adamw','TOF100_auc100'], abs(suiteB.loc['adamw','MEP_spillover_rho']), suiteB.loc['adamw','hum_delta_ret_pct']/100.0]
xc_j = [suiteB.loc['xenosf','TOF1000_auc100'], suiteB.loc['xenosf','TOF100_auc100'], abs(suiteB.loc['xenosf','MEP_spillover_rho']), suiteB.loc['xenosf','hum_delta_ret_pct']/100.0]
xj = np.arange(4); w = 0.25
ax.bar(xj - w, zs_j, width=w, color=C_ZERO, alpha=0.82, label='ZeroShot')
ax.bar(xj,     aw_j, width=w, color=C_ADAM, alpha=0.88, label='AdamW')
ax.bar(xj + w, xc_j, width=w, color=C_XCEL, alpha=0.92, label='XCEL')
ax.set_xticks(xj); ax.set_xticklabels(j_lbls); ax.set_ylim(0, 1.44); ax.set_ylabel('AUROC / Ratio')
ax.set_title('d  Symmetric JAKi (TOF1000) Anchoring', loc='left', pad=8)
ax.legend(frameon=False, loc='upper left', ncol=3, fontsize=9.8)

# 3e
ax = axes[2, 0]
p_order = ['Oracle_Pig_400', 'HighExpr_400', 'Random_400', 'Human_Prior_400']
p_lbls  = ['Oracle\n(Top-DE)', 'HighExpr\n(Zero-Scr.)', 'Random\n(Zero-Scr.)', 'Hum-Prior\n(Zero-Scr.)']
pm = panels.set_index('panel')
xp = np.arange(4); w = 0.36
vm = [pm.loc[p, 'MEP_rho'] for p in p_order]; vg = [pm.loc[p, 'spec_gap'] for p in p_order]
ax.bar(xp - w/2, vm, width=w, color=C_XCEL, alpha=0.92, label='MEP $\\rho$')
ax.bar(xp + w/2, vg, width=w, color=C_TEAL, alpha=0.90, label='Spec. Gap')
for i, (a, b) in enumerate(zip(vm, vg)):
    ax.text(i-w/2, a+0.012, f'{a:.2f}', ha='center', fontsize=10.2, fontweight='bold', color=C_XCEL)
    ax.text(i+w/2, b+0.012, f'{b:.2f}', ha='center', fontsize=10.2, fontweight='bold', color=C_TEAL)
ax.set_xticks(xp); ax.set_xticklabels(p_lbls); ax.set_ylim(0, 0.49); ax.set_ylabel('Held-Out Score')
ax.set_title('e  Zero-Screening 400-Gene Panels', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

# 3f
ax = axes[2, 1]
mep_d = dose[dose['drug'] == 'Meprednisone']
for m, col, lbl, mk in [('zeroshot', C_ZERO, 'ZeroShot (AUC~0.50)', 's'),
                        ('adamw', C_ADAM, 'AdamW (4.1x Blow-Up)', '^'),
                        ('xenosf', C_XCEL, 'XCEL (Physiological)', 'o')]:
    sub = mep_d[mep_d['method'] == m].sort_values('dose')
    ax.plot(np.log10(sub['dose']), sub['delta_l2'], marker=mk, lw=2.6, ms=8.5, color=col, label=lbl)
ax.set_xticks([1,2,3,4]); ax.set_xticklabels(['10 nM','100 nM','1 uM','10 uM'])
ax.set_xlabel('Meprednisone Dose'); ax.set_ylabel('Predicted Norm $||\\Delta||_2$'); ax.set_ylim(50, 550)
ax.set_title('f  Multi-Dose Physiological Norm Stability', loc='left', pad=8)
ax.legend(frameon=False, loc='center right')

# 3g: Anchor Measurement Noise Robustness Stress Test (NEW RTX 5090 Exp 5)
ax = axes[3, 0]
sigmas = nc5_noise['noise_sigma'].values
xn = np.arange(len(sigmas))
ax.plot(xn, nc5_noise['MEP_rho'], marker='o', lw=2.6, ms=8.5, color=C_XCEL, label='MEP $\\rho$')
ax.plot(xn, nc5_noise['TRIAM_rho'], marker='s', lw=2.4, ls='--', ms=7.8, color=C_TEAL, label='Unseen TRIAM $\\rho$')
ax.plot(xn, nc5_noise['spec_gap'], marker='^', lw=2.4, ls=':', ms=8.0, color=C_EWC, label='Spec. Gap')
for i, (m_v, h_v) in enumerate(zip(nc5_noise['MEP_rho'], nc5_noise['hum_ret_pct'])):
    ax.text(i, m_v + 0.022, f'{m_v:.2f}\n({h_v:.0f}%H)', ha='center', va='bottom', fontsize=9.2, fontweight='bold', color=C_XCEL)
ax.set_xticks(xn); ax.set_xticklabels([f'$\\sigma={s:.2f}$' for s in sigmas])
ax.set_xlabel('Anchor Gaussian Noise ($\\log_2$FC s.d.)'); ax.set_ylabel('Held-Out Score'); ax.set_ylim(0.10, 0.54)
ax.set_title('g  Assay Measurement Noise Robustness', loc='left', pad=8)
ax.legend(frameon=False, loc='lower left', ncol=2, fontsize=9.5)

# 3h: 3-Seed Modern Baselines (Ridge Linear, LoRA+, LwF vs XCEL)
ax = axes[3, 1]
mb_lbls = ['Ridge\nLinear', 'LwF\n(3-seed)', 'LoRA+\n(3-seed)', 'XCEL\n(3-seed)']
mb_tr = [float(nc1_mod.loc['Ridge_Linear', 'unseen_TRIAM_rho']),
         p1_3s.loc['lwf', ('unseen_TRIAM_rho', 'mean')],
         p1_3s.loc['loraplus', ('unseen_TRIAM_rho', 'mean')],
         gA.loc['xenosf', ('pbmc_TRIAM_rho', 'mean')]]
mb_hr = [0.0,
         p1_3s.loc['lwf', ('hum_ret_pct', 'mean')]/100.0,
         p1_3s.loc['loraplus', ('hum_ret_pct', 'mean')]/100.0,
         gA.loc['xenosf', ('hum_delta_ret_pct', 'mean')]/100.0]
xm3 = np.arange(4); wm3 = 0.36
ax.bar(xm3 - wm3/2, mb_tr, width=wm3, color=C_TEAL, alpha=0.90, label='Unseen TRIAM $\\rho$')
ax.bar(xm3 + wm3/2, mb_hr, width=wm3, color=C_XCEL, alpha=0.92, label='Human Ret. (/100)')
ax.axhline(1.0, color='#555555', ls='--', lw=1.0); ax.axhline(0.0, color='#333333', lw=0.9)
for i, (tv, hv) in enumerate(zip(mb_tr, mb_hr)):
    ax.text(i - wm3/2, tv + 0.03, f'{tv:.2f}', ha='center', fontsize=9.8, fontweight='bold', color=C_TEAL)
    ypos = hv + 0.04 if hv >= 0 else hv - 0.14
    ax.text(i + wm3/2, ypos, f'{hv*100:+.0f}%', ha='center', fontsize=9.8, fontweight='bold', color=C_XCEL if hv>=0 else C_ADAM)
ax.set_xticks(xm3); ax.set_xticklabels(mb_lbls); ax.set_ylim(-0.32, 1.48); ax.set_ylabel('Score / Retention Ratio')
ax.set_title('h  3-Seed Modern Baselines vs XCEL', loc='left', pad=8)
ax.legend(frameon=False, loc='upper left', fontsize=9.8)

plt.tight_layout(pad=1.4)
save_fig(fig, 'fig3_porcine_multidrug_atlas')

# =====================================================================
# FIGURE 4: Multi-Modal 3-Donor Primary Porcine Wet-Lab Validation (3x2)
# =====================================================================
fig, axes = plt.subplots(3, 2, figsize=(12.4, 13.8))

# 4a
ax = axes[0, 0]
cond_style = {'DMSOLPS':('DMSO+LPS',C_ZERO,'s'), 'MPL10':('MPL 10nM','#6BAED6','o'),
              'MPL100':('MPL 100nM',C_XCEL,'o'), 'TOF100':('TOF 100nM','#FDAE6B','^'), 'TOF1K':('TOF 1uM',C_ADAM,'^')}
for key, (lbl, col, mk) in cond_style.items():
    sub = pca[pca['sample'].str.upper().str.contains(key)]
    ax.scatter(sub['PC1'], sub['PC2'], c=col, marker=mk, s=110, edgecolors='black', lw=0.8, label=lbl, zorder=4)
ax.set_xlabel(f'PC1 ({pca["var1_pct"].iloc[0]:.1f}% var.)'); ax.set_ylabel(f'PC2 ({pca["var2_pct"].iloc[0]:.1f}% var.)')
ax.set_title('a  3-Donor PAM RNA-seq PCA (n = 15)', loc='left', pad=8)
ax.legend(frameon=False, loc='best', ncol=2, fontsize=9.8)

# 4b
ax = axes[0, 1]
pairs = ['Pig 1 vs 2', 'Pig 1 vs 3', 'Pig 2 vs 3']
mpl_rep = [0.785, 0.816, 0.753]; tof_rep = [0.562, 0.584, 0.550]
xr = np.arange(3); w = 0.36
ax.bar(xr - w/2, mpl_rep, width=w, color=C_XCEL, alpha=0.92, label='MPL 100 nM')
ax.bar(xr + w/2, tof_rep, width=w, color=C_ADAM, alpha=0.88, label='TOF 1,000 nM')
for i, (m1, t1) in enumerate(zip(mpl_rep, tof_rep)):
    ax.text(i-w/2, m1+0.018, f'{m1:.2f}', ha='center', fontsize=10.6, fontweight='bold', color=C_XCEL)
    ax.text(i+w/2, t1+0.018, f'{t1:.2f}', ha='center', fontsize=10.6, fontweight='bold', color=C_ADAM)
ax.set_xticks(xr); ax.set_xticklabels(pairs); ax.set_ylim(0, 0.98); ax.set_ylabel('Inter-Donor $\\rho$')
ax.set_title('b  Inter-Donor Biological Reproducibility', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

# 4c
ax = axes[1, 0]
markers = ['FKBP5', 'TSC22D3', 'IL6', 'STAT1', 'MX1', 'CXCL10']
mpl_fc  = [2.30, 2.57, -0.62, 0.10, -0.33, -0.08]
tof_fc  = [0.17, 0.17, -0.94, -1.12, -1.89, -2.74]
xm = np.arange(6); w = 0.36
ax.bar(xm - w/2, mpl_fc, width=w, color=C_XCEL, alpha=0.92, label='MPL 100 nM (GC)')
ax.bar(xm + w/2, tof_fc, width=w, color=C_ADAM, alpha=0.88, label='TOF 1 uM (JAKi)')
ax.axhline(0, color='#333333', lw=1.0)
ax.set_xticks(xm); ax.set_xticklabels(markers, style='italic', fontsize=10.4)
ax.set_ylabel('Paired $\\log_2$FC'); ax.set_ylim(-3.4, 3.3)
ax.set_title('c  Wet-Lab Pharmacological Orthogonality', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

# 4d
ax = axes[1, 1]
d_genes = ['FKBP5\n(MPL)', 'TSC22D3\n(MPL)', 'CXCL10\n(TOF)', 'MX1\n(TOF)', 'STAT1\n(TOF)']
low_d  = [1.33, 1.98, -2.47, -1.58, -0.82]; high_d = [2.30, 2.57, -2.74, -1.89, -1.12]
xd2 = np.arange(5); w = 0.36
ax.bar(xd2 - w/2, low_d,  width=w, color='#9ECAE1', edgecolor=C_XCEL, lw=0.9, label='Low Dose (10/100 nM)')
ax.bar(xd2 + w/2, high_d, width=w, color=C_XCEL, alpha=0.92, label='High Dose (100/1K nM)')
ax.axhline(0, color='#333333', lw=1.0)
ax.set_xticks(xd2); ax.set_xticklabels(d_genes, fontsize=10.2); ax.set_ylim(-3.4, 3.2)
ax.set_ylabel('Paired $\\log_2$FC')
ax.set_title('d  Dose-Dependent Wet-Lab Responses', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right', fontsize=9.8)

# 4e
ax = axes[2, 0]
d_tasks = [('WetLab_PAM_MPL100_d1','Pig 1'),('WetLab_PAM_MPL100_d2','Pig 2'),
           ('WetLab_PAM_MPL100_d3','Pig 3'),('WetLab_PAM_MPL100_mean','Pooled')]
xd = np.arange(4)
for m, col, lbl, off in [('zeroshot', C_ZERO, 'ZeroShot', -0.20), ('xenosf', C_XCEL, 'XCEL (Blind)', 0.20)]:
    rhos, lo_e, hi_e = [], [], []
    for tk, _ in d_tasks:
        r = boot[(boot['benchmark']==tk) & (boot['method']==m)].iloc[0]
        rhos.append(r['rho']); lo_e.append(r['rho']-r['ci95_lo']); hi_e.append(r['ci95_hi']-r['rho'])
    ax.bar(xd+off, rhos, width=0.36, yerr=[lo_e, hi_e], color=col, alpha=0.92, capsize=4, error_kw={'lw': 1.5}, label=lbl)
ax.axhline(0, color='#333333', lw=1.0)
ax.text(2.20, 0.097, 'p=0.010', ha='center', fontsize=10.4, fontweight='bold', color=C_XCEL)
ax.text(3.20, 0.087, 'p=0.049', ha='center', fontsize=10.4, fontweight='bold', color=C_XCEL)
ax.set_xticks(xd); ax.set_xticklabels([l for _, l in d_tasks]); ax.set_ylim(-0.03, 0.122)
ax.set_ylabel('Blind PAM $\\rho$ (95% CI)')
ax.set_title('e  Per-Donor Blind PAM Validation', loc='left', pad=8)
ax.legend(frameon=False, loc='upper left')

# 4f
ax = axes[2, 1]
assays = ['PAM\nCXCL10', 'PBMC\nIFNG', 'PAM\nIL10', 'PBMC\nIL6', 'PAM IL-6\n(ELISA)']
supp   = [-93.6, -93.2, -75.7, -69.4, -47.4]
cols_d = [C_XCEL, C_XCEL, C_TEAL, C_TEAL, C_ADAM]
x5 = np.arange(5)
bars = ax.bar(x5, supp, width=0.58, color=cols_d, alpha=0.92)
ax.axhline(0, color='#333333', lw=1.0)
for b, v in zip(bars, supp):
    ax.text(b.get_x()+b.get_width()/2, v-3.2, f'{v:.1f}%', ha='center', va='top', fontsize=10.4, fontweight='bold')
ax.set_xticks(x5); ax.set_xticklabels(assays, fontsize=10.2); ax.set_ylim(-114, 10)
ax.set_ylabel('Suppression vs LPS (%)')
ax.set_title('f  RT-qPCR & ELISA Confirmation', loc='left', pad=8)

plt.tight_layout(pad=1.6)
save_fig(fig, 'fig4_wetlab_3donor_validation')

# =====================================================================
# FIGURE 5: Deep Mechanistic Dissection (3x2)
# =====================================================================
fig, axes = plt.subplots(3, 2, figsize=(12.2, 13.6))

# 5a
ax = axes[0, 0]
ax.plot(dyn['step'], dyn['cos_pig'], color=C_XCEL, lw=2.6, marker='o', ms=5.5)
ax.set_xlabel('Training Step'); ax.set_ylabel('Target Cosine', color=C_XCEL); ax.tick_params(axis='y', labelcolor=C_XCEL)
ax2 = ax.twinx(); ax2.spines['top'].set_visible(False)
ax2.plot(dyn['step'], dyn['mu'], color=C_ADAM, lw=2.4, ls='--', marker='^', ms=5.5)
ax2.set_ylabel('Thermostat $\\mu_t$', color=C_ADAM); ax2.tick_params(axis='y', labelcolor=C_ADAM)
ax.set_title('a  Online Alignment & Thermostat $\\mu_t$', loc='left', pad=8)

# 5b
ax = axes[0, 1]
for col_n, col_c, lbl in [('phi_A', C_TEAL, '$\\varphi_A$ (LoRA-A Conserv.)'),
                          ('phi_B', C_XCEL, '$\\varphi_B$ (LoRA-B Plasticity)')]:
    if col_n in dyn.columns:
        ax.plot(dyn['step'], dyn[col_n], lw=2.6, marker='o', ms=5, color=col_c, label=lbl)
ax.set_xlabel('Training Step'); ax.set_ylabel('Overlap-Bell Telemetry')
ax.set_title('b  Online Overlap-Bell Dynamics', loc='left', pad=8)
ax.legend(frameon=False, loc='best')

# 5c
ax = axes[1, 0]
la = lyr[lyr['group'] == 'lora_A'].sort_values('layer')
lb = lyr[lyr['group'] == 'lora_B'].sort_values('layer')
ax.plot(la['layer'], la['frobenius_drift'], color=C_TEAL, lw=2.6, marker='s', ms=7, label='LoRA-A (Conserved)')
ax.plot(lb['layer'], lb['frobenius_drift'], color=C_XCEL, lw=2.8, marker='o', ms=7.5, label='LoRA-B (Rewired)')
ax.axvspan(8.6, 11.4, color=C_XCEL, alpha=0.11, label='Late Layers 9-11')
ax.set_xlabel('Transformer Layer'); ax.set_ylabel('Frobenius Drift $||\\Delta W||_F$')
ax.set_title('c  Late-Layer Asymmetric LoRA-B Drift', loc='left', pad=8)
ax.legend(frameon=False, loc='upper left')

# 5d
ax = axes[1, 1]
piv = hp.pivot(index='lam_iso', columns='cos_margin', values='spec_gap')
ax.imshow(piv.values, cmap='Blues', vmin=0.15, vmax=0.36, aspect='auto')
ax.set_xticks(range(3)); ax.set_xticklabels([f'{c:.2f}' for c in piv.columns])
ax.set_yticks(range(3)); ax.set_yticklabels([f'{r:.1f}' for r in piv.index])
ax.set_xlabel('Margin $\\cos_{\\mathrm{margin}}$'); ax.set_ylabel('Isolation $\\lambda_{\\mathrm{iso}}$')
for i in range(3):
    for j in range(3):
        v = piv.values[i, j]
        ax.text(j, i, f'+{v:.3f}', ha='center', va='center', fontsize=12.2, fontweight='bold', color='white' if v>0.28 else '#111111')
ax.set_title('d  3x3 Plateau: Specificity Gap (9/9)', loc='left', pad=8)

# 5e
ax = axes[2, 0]
piv_h = hp.pivot(index='lam_iso', columns='cos_margin', values='hum_ret_pct')
ax.imshow(piv_h.values, cmap='Greens', vmin=100, vmax=200, aspect='auto')
ax.set_xticks(range(3)); ax.set_xticklabels([f'{c:.2f}' for c in piv_h.columns])
ax.set_yticks(range(3)); ax.set_yticklabels([f'{r:.1f}' for r in piv_h.index])
ax.set_xlabel('Margin $\\cos_{\\mathrm{margin}}$'); ax.set_ylabel('Isolation $\\lambda_{\\mathrm{iso}}$')
for i in range(3):
    for j in range(3):
        v = piv_h.values[i, j]
        ax.text(j, i, f'{v:.0f}%', ha='center', va='center', fontsize=12.2, fontweight='bold', color='white' if v>155 else '#111111')
ax.set_title('e  3x3 Plateau: Human Retention (>116%)', loc='left', pad=8)

# 5f: Evolutionary Conservation Stratification (NEW RTX 5090 Exp 3, Hagai 2018 hypothesis)
ax = axes[2, 1]
evo_lbls = ['Fast-Evolving\nInnate Immune\n(n=160)', 'Conserved Core\nMetabolic/Cycle\n(n=218)', 'General\nTranscriptome\n(n=2,616)']
zs_e = nc3_evo['zeroshot_rho'].values
xc_e = nc3_evo['xcel_rho'].values
xe = np.arange(3); we = 0.35
ax.bar(xe - we/2, zs_e, width=we, color=C_ZERO, alpha=0.84, label='ZeroShot')
ax.bar(xe + we/2, xc_e, width=we, color=C_XCEL, alpha=0.92, label='XCEL (400g)')
ax.axhline(0, color='#333333', lw=1.0)
for i, (zv, xv) in enumerate(zip(zs_e, xc_e)):
    ax.text(i - we/2, max(zv, 0) + 0.015, f'{zv:+.2f}', ha='center', fontsize=10.2, color='#444444', fontweight='bold')
    ax.text(i + we/2, xv + 0.015, f'{xv:+.2f}', ha='center', fontsize=10.6, color=C_XCEL, fontweight='bold')
ax.set_xticks(xe); ax.set_xticklabels(evo_lbls, fontsize=9.8); ax.set_ylim(-0.05, 0.56)
ax.set_ylabel('Held-Out Spearman $\\rho$')
ax.set_title('f  Evolutionary Conservation Stratification', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right', ncol=2, fontsize=10.0)

plt.tight_layout(pad=1.6)
save_fig(fig, 'fig5_mechanistic_dissection')

# =====================================================================
# FIGURE 6: Clinical Pig-to-Human Xenograft Translation (4-Compartment + Spatial, 2x2)
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.4))
org_all = pd.concat([org[['organ','drug','rho_vs_pigGC','pred_FKBP5','pred_TSC22D3']],
                     nc4_ptec[['organ','drug','rho_vs_pigGC','pred_FKBP5','pred_TSC22D3']]], ignore_index=True)

ax = axes[0, 0]
org_list = ['PBMC', 'Renal_PTEC', 'Kidney_EC', 'Aorta_EC']
org_lbls = ['PBMC\n(Anchor)', 'Renal PTEC\n(Zero-Shot)', 'Kidney EC\n(Zero-Shot)', 'Aorta EC\n(Zero-Shot)']
x = np.arange(4); w = 0.25
for k, (dr, col, lbl) in enumerate([('MEP', C_XCEL, 'MEP (GC)'), ('TOFA', C_ADAM, 'TOFA (JAKi)'), ('TEMSI', C_TEAL, 'TEMSI (mTORi)')]):
    vals = [float(org_all[(org_all['organ']==o) & (org_all['drug']==dr)]['pred_FKBP5'].iloc[0]) for o in org_list]
    bars = ax.bar(x + (k-1)*w, vals, width=w, color=col, alpha=0.92, label=lbl)
    if dr == 'MEP':
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+0.25, f'+{v:.1f}', ha='center', fontsize=9.8, fontweight='bold', color=C_XCEL)
ax.axhline(0, color='#333333', lw=1.0); ax.set_xticks(x); ax.set_xticklabels(org_lbls, fontsize=10.2)
ax.set_ylim(0, 11.4); ax.set_ylabel('Predicted FKBP5 Induction')
ax.set_title('a  4-Compartment Zero-Shot FKBP5 Screen', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

ax = axes[0, 1]
dr_list = ['MEP', 'PRED', 'TRIAM', 'TOFA', 'TEMSI']
dr_lbls = ['MEP\n(GC)', 'PRED\n(GC)', 'TRIAM\n(GC)', 'TOFA\n(JAKi)', 'TEMSI\n(mTORi)']
pbmc_v = [float(org_all[(org_all['organ']=='PBMC') & (org_all['drug']==d)]['rho_vs_pigGC'].iloc[0]) for d in dr_list]
ptec_v = [float(org_all[(org_all['organ']=='Renal_PTEC') & (org_all['drug']==d)]['rho_vs_pigGC'].iloc[0]) for d in dr_list]
kid_v  = [float(org_all[(org_all['organ']=='Kidney_EC') & (org_all['drug']==d)]['rho_vs_pigGC'].iloc[0]) for d in dr_list]
xb = np.arange(5); wb = 0.25
ax.bar(xb - wb, pbmc_v, width=wb, color=C_XCEL, alpha=0.92, label='PBMC (Anchor)')
ax.bar(xb,      ptec_v, width=wb, color=C_EWC,  alpha=0.92, label='Renal PTEC (ZS)')
ax.bar(xb + wb, kid_v,  width=wb, color=C_TEAL, alpha=0.90, label='Kidney EC (ZS)')
ax.axhline(0, color='#333333', lw=1.0); ax.set_xticks(xb); ax.set_xticklabels(dr_lbls, fontsize=10.0)
ax.set_ylabel('Genome-Wide $\\rho$ vs Pig GC'); ax.set_ylim(-0.08, 0.46)
ax.set_title('b  Zero-Shot Tubular & Endothelial Selectivity', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right', fontsize=9.8)

ax = axes[1, 0]
p_tsc = [float(org_all[(org_all['organ']=='PBMC') & (org_all['drug']==d)]['pred_TSC22D3'].iloc[0]) for d in dr_list]
t_tsc = [float(org_all[(org_all['organ']=='Renal_PTEC') & (org_all['drug']==d)]['pred_TSC22D3'].iloc[0]) for d in dr_list]
k_tsc = [float(org_all[(org_all['organ']=='Kidney_EC') & (org_all['drug']==d)]['pred_TSC22D3'].iloc[0]) for d in dr_list]
ax.bar(xb - wb, p_tsc, width=wb, color=C_XCEL, alpha=0.92, label='PBMC (Anchor)')
ax.bar(xb,      t_tsc, width=wb, color=C_EWC,  alpha=0.92, label='Renal PTEC (ZS)')
ax.bar(xb + wb, k_tsc, width=wb, color=C_GOLD, alpha=0.90, label='Kidney EC (ZS)')
ax.axhline(0, color='#333333', lw=1.0); ax.set_xticks(xb); ax.set_xticklabels(dr_lbls, fontsize=10.0)
ax.set_ylabel('Predicted TSC22D3 (GILZ)')
ax.set_title('c  Zero-Shot TSC22D3 Across 3 Niches', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right', fontsize=9.8)

ax = axes[1, 1]
ax.bar([0, 1], [13.15, 45.34], width=0.48, color=[C_XCEL, C_ADAM], alpha=0.92)
ax.text(0, 15.0, 'p = 7.04e-14\n(GC Target)', ha='center', fontsize=11.4, fontweight='bold', color=C_XCEL)
ax.text(1, 47.0, 'p = 4.57e-46\n(JAK/STAT)', ha='center', fontsize=11.4, fontweight='bold', color=C_ADAM)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Renal Tubules\n(Porcine FKBP5)', 'Glomerular/Vasc.\n(Porcine CXCL10)'])
ax.set_ylim(0, 58); ax.set_ylabel('Spatial Enrichment $-\\log_{10}(p)$')
ax.set_title('d  Clinical Spatial Niche (GSE242270)', loc='left', pad=8)

plt.tight_layout(pad=1.6)
save_fig(fig, 'fig6_clinical_xenograft_translation')

# =====================================================================
# FIGURE 7: 14-Cohort, 6-Species Universal Mammalian Paradigm (2x2, 12.6x9.6 in)
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.6))

ax = axes[0, 0]
x = np.arange(len(df14)); w = 0.38
ax.bar(x - w/2, df14['zs_auc'], width=w, color=C_ZERO, alpha=0.82, label='ZeroShot')
ax.bar(x + w/2, df14['xs_auc'], width=w, color=C_XCEL, alpha=0.92, label='XCEL')
ax.axhline(0.5, color='#555555', ls='--', lw=1.1)
ax.set_xticks(x); ax.set_xticklabels([c.replace('\n', ' ') for c in df14['cohort']], rotation=44, ha='right', fontsize=8.6)
ax.set_ylabel('Held-Out AUROC'); ax.set_ylim(0.2, 0.98)
ax.annotate('Cow 0.847', xy=(2+w/2, 0.847), xytext=(3.3, 0.90), fontsize=10.5, fontweight='bold', color=C_XCEL,
            arrowprops=dict(arrowstyle='->', color=C_XCEL, lw=1.3))
ax.set_title('a  14-Cohort, 6-Species AUROC (p=0.0001)', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

ax = axes[0, 1]
for i in range(len(df14)):
    ax.plot([0, 1], [df14['aw_ret'].iloc[i], df14['xs_ret'].iloc[i]], color='#CCCCCC', lw=1.2, zorder=1)
ax.scatter(np.zeros(len(df14)), df14['aw_ret'], color=C_ADAM, s=65, zorder=3)
ax.scatter(np.ones(len(df14)), df14['xs_ret'], color=C_XCEL, s=65, zorder=3)
ax.axhline(100, color='#444444', ls='--', lw=1.1); ax.axhline(0, color='#AAAAAA', ls=':', lw=1.0)
ax.set_xticks([0, 1]); ax.set_xticklabels(['AdamW (LoRA)', 'XCEL'])
ax.set_xlim(-0.35, 1.35); ax.set_ylim(-185, 215)
ax.text(0.34, -155, 'Mean: -5.7%', ha='center', fontsize=11.4, fontweight='bold', color=C_ADAM)
ax.text(0.82, 182, 'Mean: +117.5%', ha='center', fontsize=11.4, fontweight='bold', color=C_XCEL)
ax.set_ylabel('Human Retention (%)')
ax.set_title('b  14/14 Zero Forgetting (p=0.0006)', loc='left', pad=8)

ax = axes[1, 0]
labels_c = ['Human\nZeroShot', 'Pig->Cow\nZeroShot', 'Cow-400\nAdamW', 'Cow-400\nXCEL']
vals_auc = [0.575, 0.577, 0.823, 0.847]; vals_ret = [100, 115, 33, 119]
cols_c = [C_ZERO, C_TEAL, C_ADAM, C_XCEL]
xc = np.arange(4)
bars = ax.bar(xc, vals_auc, width=0.54, color=cols_c, alpha=0.92)
for b, v, r in zip(bars, vals_auc, vals_ret):
    ax.text(b.get_x()+b.get_width()/2, v+0.018, f'{v:.3f}\n({r}% H)', ha='center', va='bottom', fontsize=10.4, fontweight='bold')
ax.axhline(0.5, color='#555555', ls='--', lw=1.1); ax.set_xticks(xc); ax.set_xticklabels(labels_c)
ax.set_ylim(0.4, 1.01); ax.set_ylabel('Bovine DEX AUROC100')
ax.set_title('c  Species-Specific 400-Gene Law', loc='left', pad=8)

ax = axes[1, 1]
ord_map = {'Pig':'Artiodactyla\n(Pig, Cow)', 'Cow':'Artiodactyla\n(Pig, Cow)',
           'Macaque':'Primates\n(Macaque)', 'Mouse':'Rodentia\n(Mouse, Rat)', 'Rat':'Rodentia\n(Mouse, Rat)'}
df14['order'] = df14['species'].map(ord_map)
ord_names = ['Artiodactyla\n(Pig, Cow)', 'Primates\n(Macaque)', 'Rodentia\n(Mouse, Rat)']
zs_o = [df14[df14['order']==o]['zs_auc'].mean() for o in ord_names]
xc_o = [df14[df14['order']==o]['xs_auc'].mean() for o in ord_names]
xo = np.arange(3); w = 0.34
ax.bar(xo - w/2, zs_o, width=w, color=C_ZERO, alpha=0.82, label='ZeroShot')
ax.bar(xo + w/2, xc_o, width=w, color=C_XCEL, alpha=0.92, label='XCEL')
for i, (v1, v2) in enumerate(zip(zs_o, xc_o)):
    ax.text(i-w/2, v1+0.016, f'{v1:.3f}', ha='center', fontsize=10.8, color='#444444', fontweight='bold')
    ax.text(i+w/2, v2+0.016, f'{v2:.3f}', ha='center', fontsize=10.8, color=C_XCEL, fontweight='bold')
ax.axhline(0.5, color='#555555', ls='--', lw=1.1); ax.set_xticks(xo); ax.set_xticklabels(ord_names)
ax.set_ylim(0.35, 0.88); ax.set_ylabel('Mean AUROC by Order')
ax.set_title('d  Cross-Order Generalization', loc='left', pad=8)
ax.legend(frameon=False, loc='upper right')

plt.tight_layout(pad=1.6)
save_fig(fig, 'fig7_multispecies_paradigm')
print('\n=== ALL 7 LARGE-FONT (2X PRINTED READABILITY) FIGURES GENERATED ===')
