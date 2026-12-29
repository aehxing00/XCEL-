# XCEL: Few-shot continual learning for virtual cell modeling of porcine cellular responses to human drugs

Official code, processed multi-modal porcine wet-lab expression data, benchmark results, Source Data, and figure reproduction repository for:

> **Few-shot continual learning for virtual cell modeling of porcine cellular responses to human drugs**  
> Xin He<sup>1,*</sup>, Wenjie Xu<sup>1</sup>, Zengyu Zhang<sup>1</sup>, Mengmei Wang<sup>1</sup>, Hongming Zhang<sup>2,*</sup>, Fuyi Li<sup>2,*</sup>, and Jinlian Hua<sup>1,*</sup>  
> <sup>1</sup>Stem Cell Research Center, College of Veterinary Medicine, Northwest A&F University, Yangling 712100, Shaanxi, China  
> <sup>2</sup>College of Information Engineering, Northwest A&F University, Yangling 712100, Shaanxi, China  
> <sup>*</sup>Corresponding authors

---

## Overview

**XCEL** (*Cross-species Continual Expression Learning*) is a universal four-pillar spectral continual learning framework that transfers pretrained human virtual cell models (spanning **3.7M to 1B parameters**: `CPA-Factorized`, `Biolord-Factorized`, `scGPT-Compact`, `Tahoe-x1 70M`, and `Tahoe-x1 1B`) to porcine and non-model mammalian cells using **only 400 anchor genes (<1% of the transcriptome)** with zero catastrophic forgetting:

1. **Pharmacophore Manifold Locking (`ChemLock`)**: Freezes `chem_encoder` (4.1x fewer trainable parameters) to eliminate 13-fold chemical gradient hijacking and preserve unseen congener generalization.
2. **Group-Normalized Asymmetric Wiener Posterior Conservation (`Asym-SPC`) + Closed-Loop Thermostat**: Removes the 473-fold cross-module Fisher scale mismatch while protecting `lora_A` and releasing >99% orthogonal free capacity in `lora_B`.
3. **SOAP-AC Per-Matrix RMS Signal-Health Closure**: Eliminates Wiener step starvation while preserving optimal orthogonal update directions.
4. **Unlabeled Margin-Gated Pharmacological Isolation (`Margin-ChemIso`)**: Pins distant pharmacophores (`cos < 0.35`) to the frozen human teacher on unlabeled target-species baseline cells without requiring extra target wet-lab labels.

---

## Repository Structure

```text
XCEL-/
├── code/
│   ├── exp_modern_baselines_ptec_evo_noise.py         # Ridge/LoRA+/LwF, Renal PTEC, Evolutionary stratification, Noise stress test
│   ├── exp_3seed_modern_lps_compute.py                # 3-seed LoRA+/LwF, LPS cross-state generalization, RTX 5090 compute/VRAM profile
│   ├── exp_permutation_cellbudget_reversed_seqcl.py   # Label-permutation negative control, 16-cell budget, reversed-order seq CL
│   └── generate_7figs_xcel.py                         # Reproduces all 7 main publication vector figures (Fig. 1–7)
├── data/
│   ├── results/                                       # Complete CSV & NPY benchmark outputs across all 5 VC models & 14 cohorts / 6 species
│   ├── wetlab_processed/                              # 15-library primary porcine PAM RNA-seq processed counts & FPKM (.tsv.gz), RT-qPCR & IL-6/IL-8 ELISA
│   └── source_data/                                   # Consolidated Source_Data_NC_All_Figures.xlsx & GEO metadata template
├── figures/                                           # Publication-grade vector PDFs (Fig. 1–7)
├── LICENSE                                            # MIT License
└── README.md
```

> **Note on Raw Sequencing Data**: Raw multi-gigabyte Illumina NovaSeq FASTQ files for the 15 primary porcine alveolar macrophage (PAM) RNA-seq libraries are excluded from this Git repository due to file-size limits and are deposited in NCBI GEO / GSA (accession provided in the manuscript). Complete processed gene-level count and FPKM matrices (`porcine_pam_15lib_featureCounts.annot.tsv.gz`, `porcine_pam_15lib_fpkm.annot.tsv.gz`) as well as paired RT-qPCR and ELISA measurements are provided directly in `data/wetlab_processed/`.

---

## Reproducing Figures

```bash
pip install numpy pandas matplotlib scipy scikit-learn
python code/generate_7figs_xcel.py
```

---

## Funding

This work was financially supported by National Key Research and Development Program of China (**2022YFD1302201**).
