# Methodological Audit of High-Dimensional Molecular Diagnostic Classifiers (EFLM AI/ML Checklist)

Reproducible analysis pipeline and benchmark results accompanying the manuscript:

> **Methodological pitfalls in validating high-dimensional molecular diagnostic classifiers: a three-cohort empirical audit of data leakage, temporal spectrum bias, feature instability, and cross-platform calibration drift**

---

## Overview

This repository provides a deterministic, leakage-proof Python 3.13.9 workflow (`seed = 42`) auditing key methodological pitfalls in high-dimensional (`p >> n`) transcriptomic machine-learning (ML) classifiers across three public NCBI GEO cohorts:

1. **`GSE166707`** (`GPL13497`, Agilent, `n = 40`, `34,127` raw probes → `21,754` HGNC genes): Time-course *in vitro* Nipah virus (NiV) infection vs. time-matched uninfected controls across 4, 8, 12, and 16 hours post-infection (hpi) in five replicate blocks (A–E).
2. **`GSE101702`** (`GPL21185`, Agilent, `n = 159`, `31,032` raw probes → `21,197` HGNC genes): Human clinical peripheral whole-blood cohort comprising 107 adult patients with acute influenza A virus infection (63 moderate, 44 severe) and 52 healthy controls.
3. **`GSE111368`** (`GPL10558`, Illumina, `n = 239` unique subjects at acute `T1` vs. `HC`, `18,974` probes → `14,859` HGNC genes; plus `n = 50` convalescent `T3` samples): Independent UK MOSAIC human clinical peripheral whole-blood cohort used for bidirectional **same-matrix, cross-platform external validation** (`9,900` shared HGNC genes with `GSE101702`) before and after local logistic recalibration.

### Key Empirical Audits Implemented
- **Experiment 1 (Data Leakage & Permutation Null)**: Strict nested CV vs. pre-CV feature selection across 100 random label permutations in both `GSE166707` (`n = 40`) and `GSE101702` (`n = 159`).
- **Experiment 2 (Temporal Spectrum & Calibration Drift)**: Stage-stratified evaluation, Leave-One-Time-Point-Out CV (LOTO-CV), directional early-vs-late transfer, and exact Clopper–Pearson 95% CIs.
- **Experiment 3 (Multi-Model Benchmark & Clinical Utility)**: L1 LASSO, ElasticNet, L2 Ridge, Linear SVM, and Random Forest with 1,000-bootstrap 95% CIs, Brier score, Expected Calibration Error (ECE), and Decision Curve Analysis (DCA).
- **Experiment 4 (Feature Parsimony & Stability)**: In-fold targeted panel curves (`k = 5–500`) and 50-resample bootstrap Jaccard stability indices across both cohorts.
- **Experiment 5 (Same-Matrix Cross-Platform External Validation & Recalibration)**: Bidirectional transfer between `GSE101702` (Agilent) and `GSE111368` (Illumina) across 9,900 harmonized HGNC genes, local logistic recalibration learning curves (`n_cal = 20, 50, 100`), convalescent `T3` recovery specificity, and extreme cross-matrix boundary contrast (`GSE166707` → `GSE101702`).
- **Experiment 6 (EFLM AI/ML Checklist Self-Audit)**: Structured mapping against the six laboratory-specific domains of the EFLM C-AI checklist.

---

## Repository Structure

```text
├── scripts/
│   ├── fetch_geo.py                             # Download GSE166707 & GPL13497 from NCBI GEO
│   ├── extract_gpl13497.py                      # Extract GPL13497 probe-to-HGNC annotation table
│   ├── run_ml_validation_audit.py               # Experiments 1–4 on GSE166707
│   ├── generate_figures.py                      # Generate Figures 1–4 (300 DPI)
│   ├── fetch_human_cohort.py                    # Download GSE101702 human whole-blood matrix
│   ├── run_human_cohort_validation.py           # GSE101702 internal benchmark & cross-matrix boundary audit
│   ├── fetch_gse111368.py                       # Download GSE111368 Illumina UK blood cohort
│   ├── run_cross_platform_blood_validation.py   # Bidirectional same-matrix cross-platform validation
│   ├── run_recal_learning_curve_and_perm100.py  # 100-permutation audit, recalibration curve & T3 audit
│   ├── compute_bootstrap50_and_ci.py            # Unified 50-bootstrap Jaccard & Clopper-Pearson CIs
│   ├── generate_fig5.py                         # Generate Figure 5 (300 DPI)
│   └── generate_figS1.py                        # Generate Supplementary Figure S1 (300 DPI)
├── results/
│   └── tables/                                  # Summary CSV tables for all experiments
├── requirements.txt                             # Pinned Python package versions (Python 3.13.9)
├── CITATION.cff                                 # Citation metadata (Zenodo-compatible)
└── LICENSE                                      # MIT License
```

Raw NCBI GEO archives (`data/`) and manuscript drafts (`manuscript/`) are intentionally excluded from this repository; GEO files are downloaded automatically from official NCBI endpoints when running the scripts.

---

## Quick Start (Full Reproduction)

```bash
# 1. Create and activate a Python 3.10+ environment (tested on Python 3.13.9)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Download public GEO cohorts and run the full three-cohort audit (fixed seed = 42)
python scripts/fetch_geo.py
python scripts/extract_gpl13497.py
python scripts/run_ml_validation_audit.py
python scripts/generate_figures.py
python scripts/fetch_human_cohort.py
python scripts/run_human_cohort_validation.py
python scripts/fetch_gse111368.py
python scripts/run_cross_platform_blood_validation.py
python scripts/run_recal_learning_curve_and_perm100.py
python scripts/compute_bootstrap50_and_ci.py
python scripts/generate_fig5.py
python scripts/generate_figS1.py
```

---

## Archival & Citation

Upon manuscript acceptance, a versioned release of this repository will be archived on **Zenodo** with a persistent DOI in accordance with FAIR principles.

## License

This code is released under the [MIT License](LICENSE). Original transcriptomic datasets remain governed by NCBI GEO public access terms (`GSE166707`, `GSE101702`, `GSE111368`).
