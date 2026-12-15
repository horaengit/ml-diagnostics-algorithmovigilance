import gzip
import json
import os
import urllib.request
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    f1_score, matthews_corrcoef, brier_score_loss, confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
TAB_DIR = os.path.join(RES_DIR, "tables")
SEED = 42
np.random.seed(SEED)


def fetch_gpl21185():
    out_csv = os.path.join(DATA_DIR, "GPL21185_probe_map.csv")
    if os.path.exists(out_csv):
        return pd.read_csv(out_csv, dtype=str).fillna("")

    url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL21185&targ=self&form=text&view=data"
    print(f"Downloading GPL21185 table from {url}...")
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
                    print("GPL21185 columns:", header)
                    continue
                parts = line.split("\t")
                if len(parts) < len(header):
                    parts += [""] * (len(header) - len(parts))
                rows.append(parts[:len(header)])

    df = pd.DataFrame(rows, columns=header)
    # Identify gene symbol column
    sym_col = next((c for c in header if "SYMBOL" in c.upper() or c.upper() == "GENE_SYMBOL"), None)
    keep = [c for c in ["ID", sym_col, "GENE_NAME", "REFSEQ"] if c and c in df.columns]
    df_small = df[keep].rename(columns={sym_col: "GENE_SYMBOL"} if sym_col else {})
    df_small.to_csv(out_csv, index=False)
    print(f"Saved {len(df_small)} GPL21185 probes to {out_csv}")
    return df_small.fillna("")


def load_gse101702():
    mat_path = os.path.join(DATA_DIR, "GSE101702_series_matrix.txt.gz")
    meta = {}
    table_lines = []
    in_table = False
    with gzip.open(mat_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                meta["gsm"] = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                meta["title"] = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
                if vals and vals[0].lower().startswith("diagnosis:"):
                    meta["diagnosis"] = [v.split(":", 1)[1].strip() for v in vals]
                elif vals and vals[0].lower().startswith("sex:"):
                    meta["sex"] = [v.split(":", 1)[1].strip() for v in vals]
                elif vals and vals[0].lower().startswith("age:"):
                    meta["age"] = [v.split(":", 1)[1].strip() for v in vals]
                elif vals and vals[0].lower().startswith("severity:"):
                    meta["severity"] = [v.split(":", 1)[1].strip() for v in vals]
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
    df_meta["age_num"] = pd.to_numeric(df_meta["age"], errors="coerce")
    return df_expr, df_meta


def load_gse166707_gene():
    mat_path = os.path.join(DATA_DIR, "GSE166707_series_matrix.txt.gz")
    meta = {}
    table_lines = []
    in_table = False
    with gzip.open(mat_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                meta["gsm"] = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
                if vals and vals[0].startswith("treatment:"):
                    meta["treatment"] = [v.replace("treatment:", "").strip() for v in vals]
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
    df_meta["y"] = df_meta["treatment"].apply(lambda s: 1 if "infected" in s.lower() else 0)

    df_gpl = pd.read_csv(os.path.join(DATA_DIR, "GPL13497_probe_map.csv"), dtype=str).fillna("")
    gmap = df_gpl.set_index("ID")["GENE_SYMBOL"].to_dict()
    syms = pd.Series([gmap.get(p, "") for p in df_expr.index], index=df_expr.index)
    df_a = df_expr[syms != ""].copy()
    df_a["GENE_SYMBOL"] = syms[syms != ""].values
    df_gene = df_a.groupby("GENE_SYMBOL").mean()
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
    lr_pos = sens / (1 - spec) if (1 - spec) > 0 else np.inf
    lr_neg = (1 - sens) / spec if spec > 0 else np.inf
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
        "lr_pos": float(lr_pos) if np.isfinite(lr_pos) else 999.0,
        "lr_neg": float(lr_neg) if np.isfinite(lr_neg) else 999.0,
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
            for c in ["auroc", "auprc", "bal_acc", "sens", "spec", "mcc", "brier"]}


def run_strict_nested_cv(X, y, model_name, outer_splits=5, k_features=None, seed=SEED):
    cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X, y):
        steps = [("scaler", StandardScaler())]
        if k_features is not None and k_features < X.shape[1]:
            steps.append(("select", SelectKBest(f_classif, k=k_features)))
        if model_name == "L2_LogReg":
            steps.append(("clf", LogisticRegression(penalty="l2", max_iter=2000, solver="lbfgs", random_state=seed)))
            grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
        elif model_name == "L1_LASSO":
            steps.append(("clf", LogisticRegression(penalty="l1", max_iter=2000, solver="liblinear", random_state=seed)))
            grid = {"clf__C": [0.05, 0.1, 0.5, 1.0]}
        elif model_name == "Linear_SVM":
            steps.append(("clf", SVC(kernel="linear", probability=True, random_state=seed)))
            grid = {"clf__C": [0.01, 0.1, 1.0]}
        elif model_name == "Random_Forest":
            steps.append(("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)))
            grid = {"clf__max_depth": [3, 6, None], "clf__min_samples_leaf": [1, 2]}
        pipe = Pipeline(steps)
        gs = GridSearchCV(pipe, grid, cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
                          scoring="roc_auc", n_jobs=1)
        gs.fit(X[tr], y[tr])
        oof[te] = gs.predict_proba(X[te])[:, 1]
    return oof


def main():
    df_gpl21185 = fetch_gpl21185()
    df_expr, df_meta = load_gse101702()
    print("\n--- GSE101702 COHORT SUMMARY ---")
    print("Diagnosis counts:\n", df_meta["diagnosis"].value_counts())
    print("Severity counts:\n", df_meta["severity"].value_counts())
    print("Sex counts:\n", df_meta["sex"].value_counts())
    print(f"Age median (IQR): {df_meta['age_num'].median():.1f} ({df_meta['age_num'].quantile(0.25):.1f}-{df_meta['age_num'].quantile(0.75):.1f})")

    # Harmonize GPL21185 probes -> HGNC genes
    gmap = df_gpl21185.set_index("ID")["GENE_SYMBOL"].to_dict()
    syms = pd.Series([gmap.get(p, "") for p in df_expr.index], index=df_expr.index)
    n_raw = df_expr.shape[0]
    n_unannot = int((syms == "").sum())
    df_a = df_expr[syms != ""].copy()
    df_a["GENE_SYMBOL"] = syms[syms != ""].values
    df_gene_hu = df_a.groupby("GENE_SYMBOL").mean()
    n_genes_hu = df_gene_hu.shape[0]
    print(f"GSE101702 Raw probes: {n_raw}, Unannotated: {n_unannot}, Unique HGNC genes: {n_genes_hu}")

    X_hu = df_gene_hu.T.values
    y_hu = df_meta["y"].values
    sev = df_meta["severity"].values

    # 1. Permutation null (50 permutations for speed on n=159) — strict vs leaky
    print("Running GSE101702 Permutation Null Audit (50 permutations)...")
    rng = np.random.default_rng(SEED)
    null_strict, null_leaky = [], []
    for i in range(50):
        yp = rng.permutation(y_hu)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + i)
        # Strict
        ps = np.zeros(len(yp))
        for tr, te in cv.split(X_hu, yp):
            p = Pipeline([("s", StandardScaler()), ("sel", SelectKBest(f_classif, k=50)),
                          ("c", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])
            p.fit(X_hu[tr], yp[tr])
            ps[te] = p.predict_proba(X_hu[te])[:, 1]
        null_strict.append(float(roc_auc_score(yp, ps)))
        # Leaky
        Xs = SelectKBest(f_classif, k=50).fit_transform(X_hu, yp)
        pl = np.zeros(len(yp))
        for tr, te in cv.split(Xs, yp):
            p = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])
            p.fit(Xs[tr], yp[tr])
            pl[te] = p.predict_proba(Xs[te])[:, 1]
        null_leaky.append(float(roc_auc_score(yp, pl)))

    # 2. Multi-model strict nested CV on GSE101702 (Influenza vs Healthy)
    print("Running GSE101702 Multi-Model Benchmark...")
    hu_models = []
    oof_hu_store = {}
    for m in ["L1_LASSO", "L2_LogReg", "Linear_SVM", "Random_Forest"]:
        oof = run_strict_nested_cv(X_hu, y_hu, m, outer_splits=5)
        oof_hu_store[m] = oof.tolist()
        met = compute_metrics(y_hu, oof)
        ci = bootstrap_ci(y_hu, oof, n_boot=1000)
        row = {"Model": m, **met}
        for k_ci, v_ci in ci.items():
            row[f"{k_ci}_ci_lo"], row[f"{k_ci}_ci_hi"] = v_ci[0], v_ci[1]
        hu_models.append(row)
    df_hu_models = pd.DataFrame(hu_models)
    df_hu_models.to_csv(os.path.join(TAB_DIR, "exp6a_human_gse101702_benchmark.csv"), index=False)

    # 3. Clinical Spectrum Test in GSE101702: Train on Severe vs Healthy -> Test on Moderate vs Healthy (and vice versa)
    print("Running GSE101702 Clinical Severity Spectrum Transfer...")
    sev_lower = pd.Series(sev).str.lower().values
    m_ctrl = (y_hu == 0)
    m_mod = np.array(["mod" in s for s in sev_lower]) & (y_hu == 1)
    m_svr = np.array(["svr" in s or "sev" in s for s in sev_lower]) & (y_hu == 1)
    print(f"Severity split: Healthy={m_ctrl.sum()}, Moderate={m_mod.sum()}, Severe={m_svr.sum()}")

    # Also test Severe vs Moderate binary classification (prognostic triage!)
    m_inf = (y_hu == 1)
    y_sev_bin = m_svr[m_inf].astype(int)
    oof_sev = run_strict_nested_cv(X_hu[m_inf], y_sev_bin, "L2_LogReg", outer_splits=5)
    met_sev_triage = compute_metrics(y_sev_bin, oof_sev)

    # Severity-stratified sensitivity of L2_LogReg (Influenza vs Healthy)
    oof_hu_l2 = np.array(oof_hu_store["L2_LogReg"])
    sens_mod = float(np.mean(oof_hu_l2[m_mod] >= 0.5))
    sens_svr = float(np.mean(oof_hu_l2[m_svr] >= 0.5))

    # 4. Bootstrap Top-20 / Top-50 Jaccard Stability in Human Blood Cohort (n=159)
    print("Running GSE101702 Bootstrap Feature Stability...")
    b_sets_20, b_sets_50 = [], []
    rng_b = np.random.default_rng(SEED)
    idx_p = np.where(y_hu == 1)[0]
    idx_n = np.where(y_hu == 0)[0]
    for _ in range(30):
        sp = rng_b.choice(idx_p, size=len(idx_p), replace=True)
        sn = rng_b.choice(idx_n, size=len(idx_n), replace=True)
        _, pv = stats.ttest_ind(X_hu[sp], X_hu[sn], axis=0, equal_var=False)
        pv = np.nan_to_num(pv, nan=1.0)
        b_sets_20.append(set(np.argsort(pv)[:20].tolist()))
        b_sets_50.append(set(np.argsort(pv)[:50].tolist()))

    def mean_jaccard(sets):
        vals = [len(sets[i] & sets[j]) / len(sets[i] | sets[j])
                for i in range(len(sets)) for j in range(i + 1, len(sets))]
        return float(np.mean(vals)), float(np.std(vals))

    hu_j20_m, hu_j20_sd = mean_jaccard(b_sets_20)
    hu_j50_m, hu_j50_sd = mean_jaccard(b_sets_50)

    # 5. CROSS-MATRIX & ANALYTICAL SPECIFICITY AUDIT: GSE166707 (NiV HEK293T) <-> GSE101702 (Human Influenza Blood)
    print("Running Cross-Matrix Analytical Specificity Audit (GSE166707 <-> GSE101702)...")
    df_gene_niv, df_meta_niv = load_gse166707_gene()
    common_genes = sorted(list(set(df_gene_niv.index) & set(df_gene_hu.index)))
    print(f"Shared HGNC genes between GPL13497 (NiV) and GPL21185 (Human Influenza): {len(common_genes)}")

    X_niv_c = df_gene_niv.loc[common_genes].T.values
    y_niv = df_meta_niv["y"].values
    X_hu_c = df_gene_hu.loc[common_genes].T.values

    # Z-score normalize each cohort independently (cross-platform gene-wise standardization)
    X_niv_z = StandardScaler().fit_transform(X_niv_c)
    X_hu_z = StandardScaler().fit_transform(X_hu_c)

    cross_rows = []
    for clf_name, clf in [
        ("L2_Ridge", LogisticRegression(C=0.1, penalty="l2", max_iter=2000, random_state=SEED)),
        ("L1_LASSO", LogisticRegression(C=0.5, penalty="l1", solver="liblinear", max_iter=2000, random_state=SEED)),
    ]:
        # Direction A: Train on GSE166707 (NiV HEK293T) -> Test on GSE101702 (Human Influenza Blood)
        clf.fit(X_niv_z, y_niv)
        p_niv_to_hu = clf.predict_proba(X_hu_z)[:, 1]
        m_a = compute_metrics(y_hu, p_niv_to_hu)
        m_a["Direction"] = "Train GSE166707 (NiV cell) -> Test GSE101702 (Human IAV blood)"
        m_a["Classifier"] = clf_name
        cross_rows.append(m_a)

        # Direction B: Train on GSE101702 (Human Influenza Blood) -> Test on GSE166707 (NiV HEK293T)
        clf.fit(X_hu_z, y_hu)
        p_hu_to_niv = clf.predict_proba(X_niv_z)[:, 1]
        m_b = compute_metrics(y_niv, p_hu_to_niv)
        m_b["Direction"] = "Train GSE101702 (Human IAV blood) -> Test GSE166707 (NiV cell)"
        m_b["Classifier"] = clf_name
        cross_rows.append(m_b)

    df_cross = pd.DataFrame(cross_rows)
    df_cross.to_csv(os.path.join(TAB_DIR, "exp6b_cross_matrix_specificity.csv"), index=False)

    # Save human validation summary JSON
    hu_summary = {
        "cohort": {
            "accession": "GSE101702",
            "platform": "GPL21185",
            "specimen": "Human peripheral whole blood",
            "n_samples": int(len(y_hu)),
            "n_influenza": int(y_hu.sum()),
            "n_healthy": int((y_hu == 0).sum()),
            "n_moderate": int(m_mod.sum()),
            "n_severe": int(m_svr.sum()),
            "age_median": float(df_meta["age_num"].median()),
            "age_q25": float(df_meta["age_num"].quantile(0.25)),
            "age_q75": float(df_meta["age_num"].quantile(0.75)),
            "n_raw_probes": int(n_raw),
            "n_unannotated": int(n_unannot),
            "n_unique_genes": int(n_genes_hu),
            "n_shared_hgnc_genes": int(len(common_genes)),
        },
        "permutation_null": {
            "n_perm": 50,
            "strict_mean": float(np.mean(null_strict)),
            "strict_sd": float(np.std(null_strict)),
            "leaky_mean": float(np.mean(null_leaky)),
            "leaky_sd": float(np.std(null_leaky)),
            "leaky_max": float(np.max(null_leaky)),
            "strict_dist": null_strict,
            "leaky_dist": null_leaky,
        },
        "severity_audit": {
            "sens_moderate_vs_healthy_l2": sens_mod,
            "sens_severe_vs_healthy_l2": sens_svr,
            "severe_vs_moderate_triage_l2": met_sev_triage,
        },
        "bootstrap_stability": {
            "top20_jaccard_mean": hu_j20_m,
            "top20_jaccard_sd": hu_j20_sd,
            "top50_jaccard_mean": hu_j50_m,
            "top50_jaccard_sd": hu_j50_sd,
        },
        "oof_predictions": {
            "y_true": y_hu.tolist(),
            **{f"model_{k}": v for k, v in oof_hu_store.items()},
        },
    }
    with open(os.path.join(RES_DIR, "human_cohort_summary.json"), "w", encoding="utf-8") as f:
        json.dump(hu_summary, f, indent=2)

    # Clean up unused GSE82050 file if present
    gse82050_path = os.path.join(DATA_DIR, "GSE82050_series_matrix.txt.gz")
    if os.path.exists(gse82050_path):
        os.remove(gse82050_path)

    print("\n=== GSE101702 HUMAN CLINICAL COHORT RESULTS ===")
    print(f"Permutation Null (n=50): Strict = {np.mean(null_strict):.3f} ± {np.std(null_strict):.3f} | Leaky = {np.mean(null_leaky):.3f} ± {np.std(null_leaky):.3f} (max={np.max(null_leaky):.3f})")
    print(df_hu_models[["Model", "auroc", "bal_acc", "sens", "spec", "mcc", "brier", "ece"]].to_string(index=False))
    print(f"Severity Sensitivity (L2): Moderate={sens_mod:.3f}, Severe={sens_svr:.3f} | Severe-vs-Moderate Triage AUROC={met_sev_triage['auroc']:.3f} (Brier={met_sev_triage['brier']:.3f})")
    print(f"Bootstrap Gene Stability (n=159): Top-20 Jaccard = {hu_j20_m:.3f} ± {hu_j20_sd:.3f}; Top-50 Jaccard = {hu_j50_m:.3f} ± {hu_j50_sd:.3f}")
    print("\n=== CROSS-MATRIX ANALYTICAL SPECIFICITY AUDIT ===")
    print(df_cross[["Direction", "Classifier", "auroc", "bal_acc", "sens", "spec", "brier"]].to_string(index=False))


if __name__ == "__main__":
    main()
