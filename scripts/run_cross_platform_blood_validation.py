import gzip
import json
import os
import urllib.request
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    f1_score, matthews_corrcoef, brier_score_loss, confusion_matrix
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
TAB_DIR = os.path.join(RES_DIR, "tables")
SEED = 42
np.random.seed(SEED)


def fetch_gpl10558():
    out_csv = os.path.join(DATA_DIR, "GPL10558_probe_map.csv")
    if os.path.exists(out_csv):
        return pd.read_csv(out_csv, dtype=str).fillna("")
    url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL10558&targ=self&form=text&view=data"
    print(f"Downloading GPL10558 table from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    rows = []
    in_table = False
    header = None
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("!platform_table_begin"):
                in_table = True
                continue
            if in_table:
                if line.startswith("!platform_table_end"):
                    break
                if header is None:
                    header = line.split("\t")
                    print("GPL10558 columns:", header[:15])
                    continue
                parts = line.split("\t")
                if len(parts) < len(header):
                    parts += [""] * (len(header) - len(parts))
                rows.append(parts[:len(header)])
    df = pd.DataFrame(rows, columns=header)
    sym_col = next((c for c in header if c.upper() in ["SYMBOL", "ILMN_GENE", "GENE_SYMBOL"]), None)
    df_small = df[["ID", sym_col]].rename(columns={sym_col: "GENE_SYMBOL"})
    df_small.to_csv(out_csv, index=False)
    print(f"Saved {len(df_small)} GPL10558 probes to {out_csv}")
    return df_small.fillna("")


def load_gse101702_gene():
    mat_path = os.path.join(DATA_DIR, "GSE101702_series_matrix.txt.gz")
    meta = {}
    table_lines = []
    in_table = False
    with gzip.open(mat_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                meta["gsm"] = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
                if vals and vals[0].lower().startswith("diagnosis:"):
                    meta["diagnosis"] = [v.split(":", 1)[1].strip() for v in vals]
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                table_lines.append(line.rstrip("\r\n").split("\t"))
    header = [x.strip('"') for x in table_lines[0]]
    df_expr = pd.DataFrame(table_lines[1:], columns=header)
    df_expr["ID_REF"] = df_expr["ID_REF"].str.strip('"')
    df_expr = df_expr.set_index("ID_REF").astype(float)
    df_meta = pd.DataFrame(meta).set_index("gsm").loc[df_expr.columns]
    df_meta["y"] = df_meta["diagnosis"].apply(lambda s: 1 if "influenza" in s.lower() else 0)

    df_gpl = pd.read_csv(os.path.join(DATA_DIR, "GPL21185_probe_map.csv"), dtype=str).fillna("")
    gmap = df_gpl.set_index("ID")["GENE_SYMBOL"].to_dict()
    syms = pd.Series([gmap.get(p, "") for p in df_expr.index], index=df_expr.index)
    df_a = df_expr[syms != ""].copy()
    df_a["GENE_SYMBOL"] = syms[syms != ""].values
    return df_a.groupby("GENE_SYMBOL").mean(), df_meta


def load_gse111368_gene(df_gpl10558):
    mat_path = os.path.join(DATA_DIR, "GSE111368_series_matrix.txt.gz")
    meta = {}
    table_lines = []
    in_table = False
    with gzip.open(mat_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                meta["gsm"] = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
                if not vals:
                    continue
                key = vals[0].split(":", 1)[0].strip().lower().replace(" ", "_")
                meta[key] = [v.split(":", 1)[1].strip() if ":" in v else v for v in vals]
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                table_lines.append(line.rstrip("\r\n").split("\t"))
    header = [x.strip('"') for x in table_lines[0]]
    df_expr = pd.DataFrame(table_lines[1:], columns=header)
    df_expr["ID_REF"] = df_expr["ID_REF"].str.strip('"')
    df_expr = df_expr.set_index("ID_REF").astype(float)
    df_meta = pd.DataFrame(meta).set_index("gsm").loc[df_expr.columns]

    gmap = df_gpl10558.set_index("ID")["GENE_SYMBOL"].to_dict()
    syms = pd.Series([gmap.get(p, "") for p in df_expr.index], index=df_expr.index)
    n_raw = df_expr.shape[0]
    n_unannot = int((syms == "").sum())
    df_a = df_expr[syms != ""].copy()
    df_a["GENE_SYMBOL"] = syms[syms != ""].values
    df_gene = df_a.groupby("GENE_SYMBOL").mean()
    print(f"GSE111368 raw probes: {n_raw}, unannotated: {n_unannot}, unique HGNC genes: {df_gene.shape[0]}")
    return df_gene, df_meta


def compute_ece(y_true, y_prob, n_bins=5):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.sum(mask) > 0:
            ece += (np.sum(mask) / n) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
    return float(ece)


def compute_metrics(y_true, y_prob, thresh=0.5):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "sens": float(sens),
        "spec": float(spec),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0,
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": compute_ece(y_true, y_prob, n_bins=5),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap_ci(y_true, y_prob, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    res = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        res.append(compute_metrics(y_true[idx], y_prob[idx]))
    df_b = pd.DataFrame(res)
    return {c: [float(np.percentile(df_b[c], 2.5)), float(np.percentile(df_b[c], 97.5))]
            for c in ["auroc", "bal_acc", "sens", "spec", "brier"]}


def oof_platt_recalibration(y_true, raw_prob, seed=SEED):
    # Logistic recalibration (Platt scaling) via 5-fold CV on external cohort logits
    eps = 1e-6
    p_clip = np.clip(raw_prob, eps, 1 - eps)
    logits = np.log(p_clip / (1 - p_clip)).reshape(-1, 1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    recal = np.zeros_like(raw_prob)
    for tr, te in cv.split(logits, y_true):
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(logits[tr], y_true[tr])
        recal[te] = lr.predict_proba(logits[te])[:, 1]
    return recal


def main():
    df_gpl10558 = fetch_gpl10558()
    df_g101, df_m101 = load_gse101702_gene()
    df_g111, df_m111 = load_gse111368_gene(df_gpl10558)

    print("\n--- GSE111368 METADATA BREAKDOWN ---")
    print("Timepoints:\n", df_m111["timepoint"].value_counts())
    print("Flu types:\n", df_m111["flu_type"].value_counts())

    # Select strict 1-sample-per-patient Acute (T1) vs Healthy Control (HC) subset
    mask_t1_hc = df_m111["timepoint"].isin(["T1", "HC"])
    df_m111_t1 = df_m111[mask_t1_hc].copy()
    # Deduplicate by subject_id if any
    if "subject_id" in df_m111_t1.columns:
        df_m111_t1 = df_m111_t1[~df_m111_t1["subject_id"].duplicated(keep="first")]
    df_m111_t1["y"] = (df_m111_t1["timepoint"] == "T1").astype(int)
    print(f"\nGSE111368 Acute T1 vs HC (unique subjects): n = {len(df_m111_t1)} (T1={df_m111_t1['y'].sum()}, HC={(df_m111_t1['y']==0).sum()})")
    print("T1 severity counts:\n", df_m111_t1["t1severity"].value_counts())

    # Also grab T3 convalescent samples (day ~42 recovery) to check post-recovery specificity
    df_m111_t3 = df_m111[df_m111["timepoint"] == "T3"].copy()
    print(f"GSE111368 Convalescent T3 samples: n = {len(df_m111_t3)}")

    # Harmonize shared HGNC genes between Agilent GPL21185 (GSE101702) and Illumina GPL10558 (GSE111368)
    shared_genes = sorted(list(set(df_g101.index) & set(df_g111.index)))
    print(f"Shared HGNC genes (Agilent GPL21185 <-> Illumina GPL10558): {len(shared_genes)}")

    X_101 = df_g101.loc[shared_genes, df_m101.index].T.values
    y_101 = df_m101["y"].values

    X_111_t1 = df_g111.loc[shared_genes, df_m111_t1.index].T.values
    y_111_t1 = df_m111_t1["y"].values
    X_111_t3 = df_g111.loc[shared_genes, df_m111_t3.index].T.values

    # Gene-wise z-score standardization within each platform (standard cross-platform normalization)
    sc_101 = StandardScaler().fit(X_101)
    X_101_z = sc_101.transform(X_101)

    sc_111 = StandardScaler().fit(X_111_t1)
    X_111_t1_z = sc_111.transform(X_111_t1)
    X_111_t3_z = sc_111.transform(X_111_t3)

    rows = []
    prob_store = {}

    for clf_name, clf in [
        ("L2_Ridge", LogisticRegression(C=0.1, penalty="l2", max_iter=2000, random_state=SEED)),
        ("L1_LASSO", LogisticRegression(C=0.5, penalty="l1", solver="liblinear", max_iter=2000, random_state=SEED)),
    ]:
        # Direction 1: Train GSE101702 (Agilent, Australia) -> External Test GSE111368 (Illumina, UK T1 vs HC)
        clf.fit(X_101_z, y_101)
        p_ext_raw = clf.predict_proba(X_111_t1_z)[:, 1]
        p_ext_recal = oof_platt_recalibration(y_111_t1, p_ext_raw)
        p_t3 = clf.predict_proba(X_111_t3_z)[:, 1]

        m_raw = compute_metrics(y_111_t1, p_ext_raw)
        ci_raw = bootstrap_ci(y_111_t1, p_ext_raw)
        m_recal = compute_metrics(y_111_t1, p_ext_recal)
        ci_recal = bootstrap_ci(y_111_t1, p_ext_recal)

        rows.append({
            "Direction": "Train GSE101702 (Agilent) -> Test GSE111368 T1 (Illumina) [Raw]",
            "Classifier": clf_name, **m_raw,
            "auroc_ci_lo": ci_raw["auroc"][0], "auroc_ci_hi": ci_raw["auroc"][1],
            "brier_ci_lo": ci_raw["brier"][0], "brier_ci_hi": ci_raw["brier"][1],
            "t3_convalescent_pos_rate": float(np.mean(p_t3 >= 0.5)),
        })
        rows.append({
            "Direction": "Train GSE101702 (Agilent) -> Test GSE111368 T1 (Illumina) [Recalibrated]",
            "Classifier": clf_name, **m_recal,
            "auroc_ci_lo": ci_recal["auroc"][0], "auroc_ci_hi": ci_recal["auroc"][1],
            "brier_ci_lo": ci_recal["brier"][0], "brier_ci_hi": ci_recal["brier"][1],
            "t3_convalescent_pos_rate": np.nan,
        })

        # Severity-stratified sensitivity in external UK cohort (t1severity 1, 2, 3)
        if clf_name == "L2_Ridge":
            prob_store["y_111_t1"] = y_111_t1.tolist()
            prob_store["p_101_to_111_l2_raw"] = p_ext_raw.tolist()
            prob_store["p_101_to_111_l2_recal"] = p_ext_recal.tolist()
            prob_store["t1severity"] = df_m111_t1["t1severity"].tolist()
            sev_sens = {}
            for sv in ["1", "2", "3"]:
                ms = (df_m111_t1["t1severity"].values == sv)
                sev_sens[f"sev_{sv}_n"] = int(ms.sum())
                sev_sens[f"sev_{sv}_sens_raw"] = float(np.mean(p_ext_raw[ms] >= 0.5))
                sev_sens[f"sev_{sv}_sens_recal"] = float(np.mean(p_ext_recal[ms] >= 0.5))
            prob_store["sev_sens_l2"] = sev_sens

        # Direction 2: Reverse — Train GSE111368 T1 (Illumina, UK) -> External Test GSE101702 (Agilent, Australia)
        clf.fit(X_111_t1_z, y_111_t1)
        p_rev_raw = clf.predict_proba(X_101_z)[:, 1]
        p_rev_recal = oof_platt_recalibration(y_101, p_rev_raw)
        m_rev_raw = compute_metrics(y_101, p_rev_raw)
        ci_rev_raw = bootstrap_ci(y_101, p_rev_raw)
        m_rev_rec = compute_metrics(y_101, p_rev_recal)
        ci_rev_rec = bootstrap_ci(y_101, p_rev_recal)

        rows.append({
            "Direction": "Train GSE111368 T1 (Illumina) -> Test GSE101702 (Agilent) [Raw]",
            "Classifier": clf_name, **m_rev_raw,
            "auroc_ci_lo": ci_rev_raw["auroc"][0], "auroc_ci_hi": ci_rev_raw["auroc"][1],
            "brier_ci_lo": ci_rev_raw["brier"][0], "brier_ci_hi": ci_rev_raw["brier"][1],
            "t3_convalescent_pos_rate": np.nan,
        })
        rows.append({
            "Direction": "Train GSE111368 T1 (Illumina) -> Test GSE101702 (Agilent) [Recalibrated]",
            "Classifier": clf_name, **m_rev_rec,
            "auroc_ci_lo": ci_rev_rec["auroc"][0], "auroc_ci_hi": ci_rev_rec["auroc"][1],
            "brier_ci_lo": ci_rev_rec["brier"][0], "brier_ci_hi": ci_rev_rec["brier"][1],
            "t3_convalescent_pos_rate": np.nan,
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(TAB_DIR, "exp7_same_matrix_cross_platform_blood.csv"), index=False)

    summary_cp = {
        "gse111368_t1_hc": {
            "n_total": int(len(df_m111_t1)),
            "n_acute_t1": int(df_m111_t1["y"].sum()),
            "n_healthy_hc": int((df_m111_t1["y"] == 0).sum()),
            "n_convalescent_t3": int(len(df_m111_t3)),
            "n_shared_genes": int(len(shared_genes)),
        },
        **prob_store,
    }
    with open(os.path.join(RES_DIR, "cross_platform_blood_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_cp, f, indent=2)

    print("\n=== SAME-MATRIX CROSS-PLATFORM EXTERNAL VALIDATION (HUMAN BLOOD <-> HUMAN BLOOD) ===")
    print(df_out[["Direction", "Classifier", "auroc", "bal_acc", "sens", "spec", "brier", "ece"]].to_string(index=False))
    print("\nExternal UK T1 Severity-stratified sensitivity (L2):", prob_store["sev_sens_l2"])


if __name__ == "__main__":
    main()
