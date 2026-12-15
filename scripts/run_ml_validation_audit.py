import gzip
import json
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    f1_score, matthews_corrcoef, brier_score_loss, confusion_matrix,
    roc_curve
)
from sklearn.model_selection import StratifiedKFold, GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectKBest, f_classif

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
TAB_DIR = os.path.join(RES_DIR, "tables")
os.makedirs(TAB_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)


def load_gse166707():
    mat_path = os.path.join(DATA_DIR, "GSE166707_series_matrix.txt.gz")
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
                if vals and vals[0].startswith("treatment:"):
                    meta["treatment"] = [v.replace("treatment:", "").strip() for v in vals]
                elif vals and vals[0].startswith("time:"):
                    meta["time"] = [v.replace("time:", "").strip() for v in vals]
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                table_lines.append(line.rstrip("\r\n").split("\t"))

    header = [x.strip('"') for x in table_lines[0]]
    rows = table_lines[1:]
    df_expr = pd.DataFrame(rows, columns=header)
    df_expr["ID_REF"] = df_expr["ID_REF"].str.strip('"')
    df_expr = df_expr.set_index("ID_REF").astype(float)

    df_meta = pd.DataFrame(meta)
    df_meta["y"] = df_meta["treatment"].apply(lambda s: 1 if "infected" in s.lower() else 0)
    df_meta["time_h"] = df_meta["time"].str.replace("h", "", regex=False).astype(int)
    df_meta["replicate"] = df_meta["title"].str.extract(r"_([A-E])$")[0]
    df_meta = df_meta.set_index("gsm").loc[df_expr.columns]
    return df_expr, df_meta


def compute_ece(y_true, y_prob, n_bins=5):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.sum(mask) > 0:
            acc = np.mean(y_true[mask])
            conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n) * abs(acc - conf)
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
    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan
    auprc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan
    return {
        "auroc": float(auroc),
        "auprc": float(auprc),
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
    stats_list = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats_list.append(compute_metrics(y_true[idx], y_prob[idx]))
    df_b = pd.DataFrame(stats_list)
    ci = {}
    for col in ["auroc", "auprc", "bal_acc", "sens", "spec", "f1", "mcc", "brier"]:
        ci[col] = [float(np.percentile(df_b[col], 2.5)), float(np.percentile(df_b[col], 97.5))]
    return ci


def run_strict_nested_cv(X, y, model_name, outer_splits=5, groups=None, k_features=None, seed=SEED):
    if groups is not None:
        outer_cv = GroupKFold(n_splits=len(np.unique(groups)))
        splits = list(outer_cv.split(X, y, groups))
    else:
        outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
        splits = list(outer_cv.split(X, y))

    oof_prob = np.zeros(len(y), dtype=float)
    selected_sets = []

    for tr, te in splits:
        X_tr, y_tr = X[tr], y[tr]
        X_te = X[te]

        steps = [("scaler", StandardScaler())]
        if k_features is not None and k_features < X.shape[1]:
            steps.append(("select", SelectKBest(f_classif, k=k_features)))

        if model_name == "L2_LogReg":
            steps.append(("clf", LogisticRegression(penalty="l2", max_iter=2000, solver="lbfgs", random_state=seed)))
            grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
        elif model_name == "L1_LASSO":
            steps.append(("clf", LogisticRegression(penalty="l1", max_iter=2000, solver="liblinear", random_state=seed)))
            grid = {"clf__C": [0.05, 0.1, 0.5, 1.0, 5.0]}
        elif model_name == "ElasticNet":
            steps.append(("clf", LogisticRegression(penalty="elasticnet", max_iter=2000, solver="saga", random_state=seed)))
            grid = {"clf__C": [0.1, 1.0], "clf__l1_ratio": [0.25, 0.5, 0.75]}
        elif model_name == "Linear_SVM":
            base_svm = SVC(kernel="linear", probability=True, random_state=seed)
            steps.append(("clf", base_svm))
            grid = {"clf__C": [0.01, 0.1, 1.0]}
        elif model_name == "Random_Forest":
            steps.append(("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)))
            grid = {"clf__max_depth": [2, 4, None], "clf__min_samples_leaf": [1, 2]}
        else:
            raise ValueError(model_name)

        pipe = Pipeline(steps)
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        gs = GridSearchCV(pipe, grid, cv=inner_cv, scoring="roc_auc", n_jobs=1)
        gs.fit(X_tr, y_tr)
        oof_prob[te] = gs.predict_proba(X_te)[:, 1]

        if k_features is not None and "select" in gs.best_estimator_.named_steps:
            idx_sel = gs.best_estimator_.named_steps["select"].get_support(indices=True)
            selected_sets.append(set(idx_sel.tolist()))

    return oof_prob, selected_sets


def run_leaky_cv(X, y, k_features=50, outer_splits=5, seed=SEED):
    # Deliberately improper workflow: feature selection on FULL dataset before CV
    sel = SelectKBest(f_classif, k=k_features).fit(X, y)
    X_sel = sel.transform(X)
    cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    oof_prob = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X_sel, y):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed))
        ])
        pipe.fit(X_sel[tr], y[tr])
        oof_prob[te] = pipe.predict_proba(X_sel[te])[:, 1]
    return oof_prob


def main():
    print("Loading GSE166707 and GPL13497...")
    df_expr, df_meta = load_gse166707()
    df_gpl = pd.read_csv(os.path.join(DATA_DIR, "GPL13497_probe_map.csv"), dtype=str).fillna("")
    gpl_map = df_gpl.set_index("ID")["GENE_SYMBOL"].to_dict()

    # 1. QC & Harmonization Audit
    n_probes = df_expr.shape[0]
    n_samples = df_expr.shape[1]
    n_missing = int(df_expr.isna().sum().sum())
    probe_symbols = pd.Series([gpl_map.get(p, "") for p in df_expr.index], index=df_expr.index)
    n_unannotated = int((probe_symbols == "").sum())
    n_control_like = int(df_expr.index.str.startswith("(+)").sum() + df_expr.index.str.startswith("(-)").sum())

    # Gene-level harmonized matrix (collapse duplicate probes per HGNC symbol by mean)
    df_annot = df_expr[probe_symbols != ""].copy()
    df_annot["GENE_SYMBOL"] = probe_symbols[probe_symbols != ""].values
    df_gene = df_annot.groupby("GENE_SYMBOL").mean()
    n_genes = df_gene.shape[0]

    print(f"Samples: {n_samples}, Raw probes: {n_probes}, Missing: {n_missing}, Unannotated probes: {n_unannotated}, Unique genes: {n_genes}")

    X_probe = df_expr.T.values
    X_gene = df_gene.T.values
    y = df_meta["y"].values
    time_h = df_meta["time_h"].values
    replicates = df_meta["replicate"].values
    gene_names = df_gene.index.values

    # PCA on gene-level matrix
    X_gene_scaled = StandardScaler().fit_transform(X_gene)
    pca = PCA(n_components=5, random_state=SEED)
    pcs = pca.fit_transform(X_gene_scaled)
    pca_df = df_meta.copy()
    for i in range(5):
        pca_df[f"PC{i+1}"] = pcs[:, i]
    pca_df.to_csv(os.path.join(TAB_DIR, "pca_coordinates.csv"))

    # ---------------------------------------------------------
    # EXPERIMENT 1: Leakage Audit & Permutation Null Test
    # ---------------------------------------------------------
    print("Running Experiment 1: Leakage & Permutation Null Audit...")
    oof_strict_probe, _ = run_strict_nested_cv(X_probe, y, "L2_LogReg", outer_splits=5)
    oof_strict_gene, _ = run_strict_nested_cv(X_gene, y, "L2_LogReg", outer_splits=5)
    oof_strict_top50, _ = run_strict_nested_cv(X_gene, y, "L2_LogReg", outer_splits=5, k_features=50)
    oof_rep_group, _ = run_strict_nested_cv(X_gene, y, "L2_LogReg", groups=replicates)
    oof_leaky_true = run_leaky_cv(X_gene, y, k_features=50, outer_splits=5)

    # Permutation null (100 permutations) on BOTH strict nested CV (k=50) and leaky CV (k=50)
    n_perm = 100
    rng = np.random.default_rng(SEED)
    null_strict_aurocs = []
    null_leaky_aurocs = []
    for i in range(n_perm):
        y_perm = rng.permutation(y)
        # Fast strict CV with fixed C=1.0 and k=50 inside folds
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + i)
        p_s = np.zeros(len(y))
        for tr, te in cv.split(X_gene, y_perm):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=50)),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))
            ])
            pipe.fit(X_gene[tr], y_perm[tr])
            p_s[te] = pipe.predict_proba(X_gene[te])[:, 1]
        null_strict_aurocs.append(float(roc_auc_score(y_perm, p_s)))

        p_l = run_leaky_cv(X_gene, y_perm, k_features=50, outer_splits=5, seed=SEED + i)
        null_leaky_aurocs.append(float(roc_auc_score(y_perm, p_l)))

    m_strict_top50 = compute_metrics(y, oof_strict_top50)
    p_perm_strict = (1 + sum(a >= m_strict_top50["auroc"] for a in null_strict_aurocs)) / (n_perm + 1)

    exp1_rows = [
        {"Protocol": "Strict nested CV (all 34,127 raw probes, L2)", **compute_metrics(y, oof_strict_probe)},
        {"Protocol": "Strict nested CV (21,755 harmonized genes, L2)", **compute_metrics(y, oof_strict_gene)},
        {"Protocol": "Strict nested CV (top-50 genes inside folds, L2)", **m_strict_top50},
        {"Protocol": "Replicate-blocked CV (Leave-One-Block-Out A-E, L2)", **compute_metrics(y, oof_rep_group)},
        {"Protocol": "Leaky CV (top-50 selected on full data before CV)", **compute_metrics(y, oof_leaky_true)},
    ]
    df_exp1 = pd.DataFrame(exp1_rows)
    df_exp1.to_csv(os.path.join(TAB_DIR, "exp1_leakage_audit.csv"), index=False)

    # ---------------------------------------------------------
    # EXPERIMENT 2: Temporal Spectrum Effect & LOTO-CV
    # ---------------------------------------------------------
    print("Running Experiment 2: Temporal Spectrum & LOTO-CV...")
    # 2a. Time-stratified performance of pooled strict nested CV (gene-level L2)
    time_strat_rows = []
    for t in [4, 8, 12, 16]:
        mask = (time_h == t)
        m_t = compute_metrics(y[mask], oof_strict_gene[mask])
        m_t["time_h"] = t
        m_t["n_samples"] = int(mask.sum())
        m_t["mean_prob_infected"] = float(np.mean(oof_strict_gene[mask & (y == 1)]))
        m_t["mean_prob_control"] = float(np.mean(oof_strict_gene[mask & (y == 0)]))
        time_strat_rows.append(m_t)
    df_time_strat = pd.DataFrame(time_strat_rows)
    df_time_strat.to_csv(os.path.join(TAB_DIR, "exp2a_time_stratified_pooled_cv.csv"), index=False)

    # 2b. Leave-One-Time-Point-Out CV (LOTO-CV)
    oof_loto, _ = run_strict_nested_cv(X_gene, y, "L2_LogReg", groups=time_h)
    loto_rows = []
    for t in [4, 8, 12, 16]:
        mask = (time_h == t)
        m_t = compute_metrics(y[mask], oof_loto[mask])
        m_t["held_out_time_h"] = t
        m_t["mean_prob_infected"] = float(np.mean(oof_loto[mask & (y == 1)]))
        m_t["mean_prob_control"] = float(np.mean(oof_loto[mask & (y == 0)]))
        loto_rows.append(m_t)
    m_loto_all = compute_metrics(y, oof_loto)
    m_loto_all["held_out_time_h"] = "Overall_LOTO"
    loto_rows.append(m_loto_all)
    df_loto = pd.DataFrame(loto_rows)
    df_loto.to_csv(os.path.join(TAB_DIR, "exp2b_loto_cv.csv"), index=False)

    # 2c. Early vs Late directional transfer
    transfer_rows = []
    for name, tr_times, te_times in [
        ("Train Late (12h+16h) -> Test Early (4h)", [12, 16], [4]),
        ("Train Late (12h+16h) -> Test Early (8h)", [12, 16], [8]),
        ("Train Late (12h+16h) -> Test Early (4h+8h)", [12, 16], [4, 8]),
        ("Train Early (4h+8h) -> Test Late (12h+16h)", [4, 8], [12, 16]),
    ]:
        tr_m = np.isin(time_h, tr_times)
        te_m = np.isin(time_h, te_times)
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=2000, random_state=SEED))
        ])
        pipe.fit(X_gene[tr_m], y[tr_m])
        probs = pipe.predict_proba(X_gene[te_m])[:, 1]
        m_tr = compute_metrics(y[te_m], probs)
        m_tr["Transfer_Scenario"] = name
        transfer_rows.append(m_tr)
    df_transfer = pd.DataFrame(transfer_rows)
    df_transfer.to_csv(os.path.join(TAB_DIR, "exp2c_directional_transfer.csv"), index=False)

    # ---------------------------------------------------------
    # EXPERIMENT 3: Multi-Model Comparison, Calibration & Parsimony
    # ---------------------------------------------------------
    print("Running Experiment 3: Multi-Model Benchmarking & Feature Parsimony...")
    models = ["L2_LogReg", "L1_LASSO", "ElasticNet", "Linear_SVM", "Random_Forest"]
    model_rows = []
    oof_store = {}
    for m_name in models:
        # Use top-500 inside CV for ElasticNet speed, full gene set for fast models
        k_use = 500 if m_name == "ElasticNet" else None
        oof_p, _ = run_strict_nested_cv(X_gene, y, m_name, outer_splits=5, k_features=k_use)
        oof_store[m_name] = oof_p.tolist()
        m_res = compute_metrics(y, oof_p)
        ci = bootstrap_ci(y, oof_p, n_boot=1000)
        row = {"Model": m_name, **m_res}
        for k_ci, v_ci in ci.items():
            row[f"{k_ci}_ci_lo"] = v_ci[0]
            row[f"{k_ci}_ci_hi"] = v_ci[1]
        model_rows.append(row)
    df_models = pd.DataFrame(model_rows)
    df_models.to_csv(os.path.join(TAB_DIR, "exp3a_model_benchmark.csv"), index=False)

    # Feature Parsimony Curve (k = 5, 10, 20, 50, 100, 500, All)
    parsimony_rows = []
    for k in [5, 10, 20, 50, 100, 500, n_genes]:
        k_arg = None if k == n_genes else k
        oof_k, sel_sets = run_strict_nested_cv(X_gene, y, "L2_LogReg", outer_splits=5, k_features=k_arg)
        m_k = compute_metrics(y, oof_k)
        # Pairwise Jaccard stability across the 5 CV folds
        jaccards = []
        if len(sel_sets) >= 2:
            for i in range(len(sel_sets)):
                for j in range(i + 1, len(sel_sets)):
                    inter = len(sel_sets[i] & sel_sets[j])
                    union = len(sel_sets[i] | sel_sets[j])
                    jaccards.append(inter / union if union > 0 else 0.0)
        m_k["k_features"] = k
        m_k["jaccard_mean"] = float(np.mean(jaccards)) if jaccards else 1.0
        m_k["jaccard_sd"] = float(np.std(jaccards)) if jaccards else 0.0
        parsimony_rows.append(m_k)
    df_parsimony = pd.DataFrame(parsimony_rows)
    df_parsimony.to_csv(os.path.join(TAB_DIR, "exp3b_feature_parsimony.csv"), index=False)

    # ---------------------------------------------------------
    # EXPERIMENT 4: Consensus Host-Response Genes & Bootstrap Stability
    # ---------------------------------------------------------
    print("Running Experiment 4: Consensus Biomarker & Stability Audit...")
    # Differential expression across all 40 samples + per time point
    inf_mask = (y == 1)
    ctrl_mask = (y == 0)
    t_stats, p_vals = stats.ttest_ind(X_gene[inf_mask], X_gene[ctrl_mask], axis=0, equal_var=False)
    # BH FDR
    order = np.argsort(p_vals)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(p_vals) + 1)
    fdr = np.minimum(1.0, p_vals * len(p_vals) / ranks)
    # enforce monotonicity
    fdr_sorted = np.minimum.accumulate(fdr[order][::-1])[::-1]
    fdr_final = np.empty_like(fdr)
    fdr_final[order] = fdr_sorted

    log2fc_all = X_gene[inf_mask].mean(axis=0) - X_gene[ctrl_mask].mean(axis=0)

    # Bootstrap stability of top-20 and top-50 genes (50 resamples)
    boot_counts_20 = np.zeros(n_genes, dtype=int)
    boot_sets_20 = []
    boot_sets_50 = []
    rng_b = np.random.default_rng(SEED)
    for _ in range(50):
        idx_pos = rng_b.choice(np.where(inf_mask)[0], size=20, replace=True)
        idx_neg = rng_b.choice(np.where(ctrl_mask)[0], size=20, replace=True)
        _, pv = stats.ttest_ind(X_gene[idx_pos], X_gene[idx_neg], axis=0, equal_var=False)
        pv = np.nan_to_num(pv, nan=1.0)
        top20 = np.argsort(pv)[:20]
        top50 = np.argsort(pv)[:50]
        boot_counts_20[top20] += 1
        boot_sets_20.append(set(top20.tolist()))
        boot_sets_50.append(set(top50.tolist()))

    def mean_jaccard(sets):
        vals = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                vals.append(len(sets[i] & sets[j]) / len(sets[i] | sets[j]))
        return float(np.mean(vals)), float(np.std(vals))

    boot_j20_mean, boot_j20_sd = mean_jaccard(boot_sets_20)
    boot_j50_mean, boot_j50_sd = mean_jaccard(boot_sets_50)

    # Top 20 consensus genes
    df_deg = pd.DataFrame({
        "Gene": gene_names,
        "Mean_Diff_All": log2fc_all,
        "Diff_4h": X_gene[(time_h == 4) & inf_mask].mean(axis=0) - X_gene[(time_h == 4) & ctrl_mask].mean(axis=0),
        "Diff_8h": X_gene[(time_h == 8) & inf_mask].mean(axis=0) - X_gene[(time_h == 8) & ctrl_mask].mean(axis=0),
        "Diff_12h": X_gene[(time_h == 12) & inf_mask].mean(axis=0) - X_gene[(time_h == 12) & ctrl_mask].mean(axis=0),
        "Diff_16h": X_gene[(time_h == 16) & inf_mask].mean(axis=0) - X_gene[(time_h == 16) & ctrl_mask].mean(axis=0),
        "Welch_t": t_stats,
        "p_value": p_vals,
        "BH_FDR": fdr_final,
        "Bootstrap_Top20_Freq_Pct": (boot_counts_20 / 50.0) * 100.0
    }).sort_values("p_value")
    df_deg.head(25).to_csv(os.path.join(TAB_DIR, "exp4_top25_consensus_genes.csv"), index=False)

    # Save master summary JSON
    summary = {
        "qc": {
            "n_samples": n_samples,
            "n_infected": int(inf_mask.sum()),
            "n_control": int(ctrl_mask.sum()),
            "time_points": [4, 8, 12, 16],
            "replicates": ["A", "B", "C", "D", "E"],
            "n_raw_probes": n_probes,
            "n_missing": n_missing,
            "n_unannotated_probes": n_unannotated,
            "n_control_probes": n_control_like,
            "n_unique_genes": n_genes,
            "p_to_n_ratio_probes": round(n_probes / n_samples, 1),
            "p_to_n_ratio_genes": round(n_genes / n_samples, 1),
            "pca_var_explained": [float(x) for x in pca.explained_variance_ratio_],
            "n_deg_fdr_005": int((fdr_final < 0.05).sum()),
            "n_deg_fdr_001": int((fdr_final < 0.01).sum()),
        },
        "permutation_null": {
            "n_perm": n_perm,
            "strict_null_auroc_mean": float(np.mean(null_strict_aurocs)),
            "strict_null_auroc_sd": float(np.std(null_strict_aurocs)),
            "strict_null_auroc_95p": float(np.percentile(null_strict_aurocs, 95)),
            "leaky_null_auroc_mean": float(np.mean(null_leaky_aurocs)),
            "leaky_null_auroc_sd": float(np.std(null_leaky_aurocs)),
            "leaky_null_auroc_max": float(np.max(null_leaky_aurocs)),
            "p_perm_strict_top50": float(p_perm_strict),
            "strict_null_dist": null_strict_aurocs,
            "leaky_null_dist": null_leaky_aurocs,
        },
        "bootstrap_stability": {
            "top20_jaccard_mean": boot_j20_mean,
            "top20_jaccard_sd": boot_j20_sd,
            "top50_jaccard_mean": boot_j50_mean,
            "top50_jaccard_sd": boot_j50_sd,
        },
        "oof_predictions": {
            "y_true": y.tolist(),
            "time_h": time_h.tolist(),
            "replicate": replicates.tolist(),
            "strict_probe_l2": oof_strict_probe.tolist(),
            "strict_gene_l2": oof_strict_gene.tolist(),
            "loto_gene_l2": oof_loto.tolist(),
            "leaky_gene_top50": oof_leaky_true.tolist(),
            **{f"model_{k}": v for k, v in oof_store.items()},
        },
    }
    with open(os.path.join(RES_DIR, "audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== QUICK SUMMARY ===")
    print("Exp 1 (Leakage Audit):")
    print(df_exp1[["Protocol", "auroc", "bal_acc", "sens", "spec", "brier", "ece"]].to_string(index=False))
    print(f"\nPermutation Null (n={n_perm}): Strict mean AUROC = {np.mean(null_strict_aurocs):.3f} ± {np.std(null_strict_aurocs):.3f} | Leaky mean AUROC = {np.mean(null_leaky_aurocs):.3f} ± {np.std(null_leaky_aurocs):.3f} (max={np.max(null_leaky_aurocs):.3f})")
    print("\nExp 2a (Pooled CV stratified by time):")
    print(df_time_strat[["time_h", "auroc", "bal_acc", "sens", "spec", "mean_prob_infected", "mean_prob_control"]].to_string(index=False))
    print("\nExp 2b (Leave-One-Time-Point-Out CV):")
    print(df_loto[["held_out_time_h", "auroc", "bal_acc", "sens", "spec", "brier"]].to_string(index=False))
    print("\nExp 2c (Directional Transfer):")
    print(df_transfer[["Transfer_Scenario", "auroc", "bal_acc", "sens", "spec"]].to_string(index=False))
    print("\nExp 3a (Model Benchmark):")
    print(df_models[["Model", "auroc", "bal_acc", "sens", "spec", "mcc", "brier", "ece"]].to_string(index=False))
    print("\nExp 3b (Parsimony & Fold Jaccard):")
    print(df_parsimony[["k_features", "auroc", "bal_acc", "brier", "jaccard_mean"]].to_string(index=False))
    print(f"\nBootstrap Gene Stability: Top-20 Jaccard = {boot_j20_mean:.3f} ± {boot_j20_sd:.3f}; Top-50 Jaccard = {boot_j50_mean:.3f} ± {boot_j50_sd:.3f}")
    print("\nTop 10 Consensus Genes:")
    print(df_deg.head(10)[["Gene", "Mean_Diff_All", "Diff_4h", "Diff_16h", "BH_FDR", "Bootstrap_Top20_Freq_Pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
