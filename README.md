# Methodological Audit of High-Dimensional Molecular Diagnostic Classifiers (EFLM AI/ML Checklist)

Reproducible analysis pipeline and benchmark results accompanying the manuscript:

> **Methodological pitfalls in validating high-dimensional molecular diagnostic classifiers: a multi-cohort empirical audit of data leakage, temporal spectrum bias, calibration drift, feature instability, and cross-matrix specificity using the EFLM AI/ML checklist**  
> *Target journal: Biochemia Medica (Croatian Society of Medical Biochemistry and Laboratory Medicine, CSMBLM)*

---

## Overview

This repository provides a deterministic, leakage-proof Python workflow auditing five methodological pitfalls in high-dimensional (`p >> n`) transcriptomic machine-learning (ML) classifiers across three public NCBI GEO cohorts:

1. **`GSE166707`** (`GPL13497`, `n = 40`, `34,127` raw probes → `21,754` HGNC genes): Time-course *in vitro* Nipah virus (NiV) infection vs. time-matched uninfected controls across 4, 8, 12, and 16 hours post-infection (hpi) in five replicate blocks (A–E).
2. **`GSE101702`** (`GPL21185`, Agilent, `n = 159`, `31,032` raw probes → `21,197` HGNC genes): Human clinical peripheral whole-blood cohort comprising 107 adult patients with acute influenza A virus infection (63 moderate, 44 severe) and 52 healthy controls.
3. **`GSE111368`** (`GPL10558`, Illumina, `n = 239` unique subjects at acute `T1` vs. `HC`, `18,974` probes → `14,859` HGNC genes): Independent UK MOSAIC human clinical peripheral whole-blood cohort used for bidirectional **same-matrix, cross-platform external validation** (`9,900` shared HGNC genes with `GSE101702`) before and after local logistic recalibration.

### Key Empirical Audits Implemented
- **Experiment 1 (Data Leakage & Permutation Null)**: Strict nested CV vs. pre-CV feature selection across random label permutations (`GSE166707` `n = 100`; `GSE101702` `n = 50`).
- **Experiment 2 (Temporal Spectrum & Calibration Drift)**: Stage-stratified evaluation, Leave-One-Time-Point-Out CV (LOTO-CV), and directional early-vs-late transfer.
- **Experiment 3 (Multi-Model Benchmark & Clinical Utility)**: L1 LASSO, ElasticNet, L2 Ridge, Linear SVM, and Random Forest with 1,000-bootstrap 95% CIs, Brier score, Expected Calibration Error (ECE), and Decision Curve Analysis (DCA).
- **Experiment 4 (Feature Parsimony & Stability)**: In-fold targeted panel curves (`k = 5–500`) and cross-fold/bootstrap Jaccard stability indices.
- **Experiment 5 (Cross-Matrix Analytical Specificity)**: Bidirectional transfer between *in vitro* cells (`GSE166707`) and human peripheral whole blood (`GSE101702`) across 18,570 harmonized HGNC genes.

---

## Repository Structure

```text
├── scripts/
│   ├── fetch_geo.py                    # Download GSE166707 series matrix from NCBI GEO
│   ├── extract_gpl13497.py             # Extract GPL13497 probe-to-HGNC annotation table
│   ├── run_ml_validation_audit.py      # Experiments 1–4 on GSE166707
│   ├── generate_figures.py             # Generate Figures 1–4 (300 DPI)
│   ├── fetch_human_cohort.py           # Download GSE101702 human whole-blood matrix
│   ├── run_human_cohort_validation.py  # Experiment 5 & human clinical cohort audit
│   └── generate_fig5.py                # Generate Figure 5 (300 DPI)
├── results/
│   └── tables/                         # Summary CSV tables for all experiments
├── requirements.txt                    # Python package dependencies
├── CITATION.cff                        # Citation metadata (Zenodo-compatible)
└── LICENSE                             # MIT License
```

Raw NCBI GEO archives (`data/`) are not redistributed in this repository and are downloaded automatically from official NCBI GEO endpoints when running the scripts.

---

## Quick Start (Full Reproduction)

```bash
# 1. Create and activate a Python 3.10+ environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download public GEO cohorts and run the full audit (fixed seed = 42)
python scripts/fetch_geo.py
python scripts/extract_gpl13497.py
python scripts/run_ml_validation_audit.py
python scripts/generate_figures.py
python scripts/fetch_human_cohort.py
python scripts/run_human_cohort_validation.py
python scripts/generate_fig5.py
```

---

## Archival & Citation

Upon manuscript acceptance, a versioned release of this repository will be archived on **Zenodo** with a persistent DOI in accordance with the EFLM AI/ML Assessment Checklist (Domain 6: FAIR principles and reproducibility).

## License

This code is released under the [MIT License](LICENSE). Original transcriptomic datasets remain governed by NCBI GEO public access terms (`GSE166707`, `GSE101702`).
