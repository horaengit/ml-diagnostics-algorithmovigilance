import gzip
import json
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
TAB_DIR = os.path.join(RES_DIR, "tables")
SEED = 42
np.random.seed(SEED)


def load_gse101702_gene():
    mat_path = os.path.join(DATA_DIR, "GSE101702_series_matrix.txt.gz")
    meta, table_lines, in_table = {}, [], False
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


def load_gse111368_gene():
    mat_path = os.path.join(DATA_DIR, "GSE111368_series_matrix.txt.gz")
    meta, table_lines, in_table = {}, [], False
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
    df_gpl = pd.read_csv(os.path.join(DATA_DIR, "GPL10558_probe_map.csv"), dtype=str).fillna("")
    gmap = df_gpl.set_index("ID")["GENE_SYMBOL"].to_dict()
    syms = pd.Series([gmap.get(p, "") for p in df_expr.index], index=df_expr.index)
    df_a = df_expr[syms != ""].copy()
    df_a["GENE_SYMBOL"] = syms[syms != ""].values
    return df_a.groupby("GENE_SYMBOL").mean(), df_meta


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


def main():
    df_g101, df_m101 = load_gse101702_gene()
    df_g111, df_m111 = load_gse111368_gene()

    # 1. Standardize GSE101702 permutation null to n=100 (matching GSE166707)
    print("Running 100-iteration permutation null on GSE101702 (n=159)...")
    X_hu = df_g101.T.values
    y_hu = df_m101["y"].values
    rng = np.random.default_rng(SEED)
    null_strict, null_leaky = [], []
    for i in range(100):
        yp = rng.permutation(y_hu)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + i)
        ps = np.zeros(len(yp))
        for tr, te in cv.split(X_hu, yp):
            p = Pipeline([("s", StandardScaler()), ("sel", SelectKBest(f_classif, k=50)),
                          ("c", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])
            p.fit(X_hu[tr], yp[tr])
            ps[te] = p.predict_proba(X_hu[te])[:, 1]
        null_strict.append(float(roc_auc_score(yp, ps)))
        Xs = SelectKBest(f_classif, k=50).fit_transform(X_hu, yp)
        pl = np.zeros(len(yp))
        for tr, te in cv.split(Xs, yp):
            p = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])
            p.fit(Xs[tr], yp[tr])
            pl[te] = p.predict_proba(Xs[te])[:, 1]
        null_leaky.append(float(roc_auc_score(yp, pl)))

    print(f"GSE101702 Permutation Null (n=100): Strict = {np.mean(null_strict):.3f} ± {np.std(null_strict):.3f} | Leaky = {np.mean(null_leaky):.3f} ± {np.std(null_leaky):.3f} (max={np.max(null_leaky):.3f})")

    # Update human_cohort_summary.json with 100 permutations
    hu_json_path = os.path.join(RES_DIR, "human_cohort_summary.json")
    with open(hu_json_path, "r", encoding="utf-8") as f:
        hu_sum = json.load(f)
    hu_sum["permutation_null"] = {
        "n_perm": 100,
        "strict_mean": float(np.mean(null_strict)),
        "strict_sd": float(np.std(null_strict)),
        "leaky_mean": float(np.mean(null_leaky)),
        "leaky_sd": float(np.std(null_leaky)),
        "leaky_max": float(np.max(null_leaky)),
        "strict_dist": null_strict,
        "leaky_dist": null_leaky,
    }
    with open(hu_json_path, "w", encoding="utf-8") as f:
        json.dump(hu_sum, f, indent=2)

    # 2. Local Recalibration Sample-Size Learning Curve (n_cal = 20, 50, 100) + T3 Post-Recalibration Audit
    print("Running Recalibration Learning Curve (n_cal = 20, 50, 100) & Convalescent T3 Post-Recalibration...")
    df_m111_t1 = df_m111[df_m111["timepoint"].isin(["T1", "HC"])].copy()
    df_m111_t1 = df_m111_t1[~df_m111_t1["subject_id"].duplicated(keep="first")]
    df_m111_t1["y"] = (df_m111_t1["timepoint"] == "T1").astype(int)
    df_m111_t3 = df_m111[df_m111["timepoint"] == "T3"].copy()

    shared_genes = sorted(list(set(df_g101.index) & set(df_g111.index)))
    X_101_z = StandardScaler().fit_transform(df_g101.loc[shared_genes, df_m101.index].T.values)
    y_101 = df_m101["y"].values

    sc_111 = StandardScaler().fit(df_g111.loc[shared_genes, df_m111_t1.index].T.values)
    X_111_t1_z = sc_111.transform(df_g111.loc[shared_genes, df_m111_t1.index].T.values)
    y_111_t1 = df_m111_t1["y"].values
    X_111_t3_z = sc_111.transform(df_g111.loc[shared_genes, df_m111_t3.index].T.values)

    lc_rows = []
    t3_summary = {}

    for clf_name, clf in [
        ("L2_Ridge", LogisticRegression(C=0.1, penalty="l2", max_iter=2000, random_state=SEED)),
        ("L1_LASSO", LogisticRegression(C=0.5, penalty="l1", solver="liblinear", max_iter=2000, random_state=SEED)),
    ]:
        clf.fit(X_101_z, y_101)
        p_t1_raw = clf.predict_proba(X_111_t1_z)[:, 1]
        p_t3_raw = clf.predict_proba(X_111_t3_z)[:, 1]

        eps = 1e-6
        logits_t1 = np.log(np.clip(p_t1_raw, eps, 1 - eps) / (1 - np.clip(p_t1_raw, eps, 1 - eps))).reshape(-1, 1)
        logits_t3 = np.log(np.clip(p_t3_raw, eps, 1 - eps) / (1 - np.clip(p_t3_raw, eps, 1 - eps))).reshape(-1, 1)

        # Full T1 Platt recalibrator applied to Convalescent T3
        platt_full = LogisticRegression(C=1e6, solver="lbfgs").fit(logits_t1, y_111_t1)
        p_t3_recal = platt_full.predict_proba(logits_t3)[:, 1]
        t3_summary[clf_name] = {
            "raw_pos_rate": float(np.mean(p_t3_raw >= 0.5)),
            "raw_pos_count": int(np.sum(p_t3_raw >= 0.5)),
            "recal_pos_rate": float(np.mean(p_t3_recal >= 0.5)),
            "recal_pos_count": int(np.sum(p_t3_recal >= 0.5)),
            "raw_mean_prob": float(np.mean(p_t3_raw)),
            "recal_mean_prob": float(np.mean(p_t3_recal)),
            "n_t3": int(len(p_t3_raw)),
        }

        # Raw baseline (n_cal = 0)
        tn, fp, fn, tp = confusion_matrix(y_111_t1, (p_t1_raw >= 0.5).astype(int)).ravel()
        lc_rows.append({
            "Classifier": clf_name, "n_cal": 0,
            "ece_mean": compute_ece(y_111_t1, p_t1_raw), "ece_sd": 0.0,
            "brier_mean": float(brier_score_loss(y_111_t1, p_t1_raw)), "brier_sd": 0.0,
            "bal_acc_mean": float(balanced_accuracy_score(y_111_t1, (p_t1_raw >= 0.5).astype(int))), "bal_acc_sd": 0.0,
            "sens_mean": float(tp / (tp + fn)), "spec_mean": float(tn / (tn + fp)),
        })

        # Learning curve: n_cal in {20, 50, 100}, 50 repeated stratified splits
        for n_cal in [20, 50, 100]:
            sss = StratifiedShuffleSplit(n_splits=50, train_size=n_cal, random_state=SEED)
            eces, briers, bals, senss, specs = [], [], [], [], []
            for cal_idx, eval_idx in sss.split(logits_t1, y_111_t1):
                lr = LogisticRegression(C=1e6, solver="lbfgs").fit(logits_t1[cal_idx], y_111_t1[cal_idx])
                p_eval = lr.predict_proba(logits_t1[eval_idx])[:, 1]
                y_eval = y_111_t1[eval_idx]
                yp_eval = (p_eval >= 0.5).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_eval, yp_eval, labels=[0, 1]).ravel()
                eces.append(compute_ece(y_eval, p_eval))
                briers.append(brier_score_loss(y_eval, p_eval))
                bals.append(balanced_accuracy_score(y_eval, yp_eval))
                senss.append(tp / (tp + fn))
                specs.append(tn / (tn + fp))
            lc_rows.append({
                "Classifier": clf_name, "n_cal": n_cal,
                "ece_mean": float(np.mean(eces)), "ece_sd": float(np.std(eces)),
                "brier_mean": float(np.mean(briers)), "brier_sd": float(np.std(briers)),
                "bal_acc_mean": float(np.mean(bals)), "bal_acc_sd": float(np.std(bals)),
                "sens_mean": float(np.mean(senss)), "spec_mean": float(np.mean(specs)),
            })

    df_lc = pd.DataFrame(lc_rows)
    df_lc.to_csv(os.path.join(TAB_DIR, "exp7b_recalibration_learning_curve.csv"), index=False)
    with open(os.path.join(RES_DIR, "t3_convalescent_recal.json"), "w", encoding="utf-8") as f:
        json.dump(t3_summary, f, indent=2)

    print("\n=== RECALIBRATION LEARNING CURVE (Agilent -> Illumina, 50 splits) ===")
    print(df_lc.to_string(index=False))
    print("\n=== CONVALESCENT T3 (n=50) POSITIVITY: RAW vs RECALIBRATED ===")
    print(json.dumps(t3_summary, indent=2))


if __name__ == "__main__":
    main()
