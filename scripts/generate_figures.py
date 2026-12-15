import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(BASE_DIR, "results")
TAB_DIR = os.path.join(RES_DIR, "tables")
FIG_DIR = os.path.join(RES_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

with open(os.path.join(RES_DIR, "audit_summary.json"), "r", encoding="utf-8") as f:
    summary = json.load(f)

df_exp1 = pd.read_csv(os.path.join(TAB_DIR, "exp1_leakage_audit.csv"))
df_time = pd.read_csv(os.path.join(TAB_DIR, "exp2a_time_stratified_pooled_cv.csv"))
df_loto = pd.read_csv(os.path.join(TAB_DIR, "exp2b_loto_cv.csv"))
df_models = pd.read_csv(os.path.join(TAB_DIR, "exp3a_model_benchmark.csv"))
df_pars = pd.read_csv(os.path.join(TAB_DIR, "exp3b_feature_parsimony.csv"))
df_deg = pd.read_csv(os.path.join(TAB_DIR, "exp4_top25_consensus_genes.csv"))

NAVY = "#1B4965"
TEAL = "#2A9D8F"
CORAL = "#E76F51"
AMBER = "#E9C46A"
SLATE = "#6C757D"
PURPLE = "#6D597A"

# ==========================================================
# FIGURE 1: Leakage Illusion & Validation Protocol Audit
# ==========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

strict_null = summary["permutation_null"]["strict_null_dist"]
leaky_null = summary["permutation_null"]["leaky_null_dist"]

ax1.hist(strict_null, bins=15, alpha=0.75, color=NAVY, edgecolor="white",
         label=f"Strict nested CV null\n(mean = {np.mean(strict_null):.3f} ± {np.std(strict_null):.3f})")
ax1.hist(leaky_null, bins=12, alpha=0.75, color=CORAL, edgecolor="white",
         label=f"Leaky pre-CV selection null\n(mean = {np.mean(leaky_null):.3f} ± {np.std(leaky_null):.3f})")
ax1.axvline(0.50, color=SLATE, linestyle=":", linewidth=1.2, label="Chance (0.500)")
ax1.axvline(0.900, color=TEAL, linestyle="--", linewidth=2.0, label="Observed strict CV (0.900, p < 0.01)")
ax1.set_xlabel("Out-of-fold AUROC")
ax1.set_ylabel("Permutations (n = 100)")
ax1.set_title("A. Permutation null test: p >> n leakage trap")
ax1.set_xlim(0.15, 1.04)
ax1.legend(frameon=False, loc="upper left")

# Panel B: Protocol comparison
loto_overall = df_loto[df_loto["held_out_time_h"] == "Overall_LOTO"].iloc[0]
prot_labels = [
    "Leaky CV\n(pre-selected)",
    "Replicate-blocked\nCV (A–E)",
    "Strict nested CV\n(21,754 genes)",
    "Strict nested CV\n(34,127 probes)",
    "Strict nested CV\n(top-50 inside)",
    "Leave-One-Time-\nPoint-Out CV",
]
prot_auroc = [
    df_exp1.iloc[4]["auroc"],
    df_exp1.iloc[3]["auroc"],
    df_exp1.iloc[1]["auroc"],
    df_exp1.iloc[0]["auroc"],
    df_exp1.iloc[2]["auroc"],
    float(loto_overall["auroc"]),
]
prot_bal = [
    df_exp1.iloc[4]["bal_acc"],
    df_exp1.iloc[3]["bal_acc"],
    df_exp1.iloc[1]["bal_acc"],
    df_exp1.iloc[0]["bal_acc"],
    df_exp1.iloc[2]["bal_acc"],
    float(loto_overall["bal_acc"]),
]

y_pos = np.arange(len(prot_labels))
h = 0.36
ax2.barh(y_pos - h/2, prot_auroc, height=h, color=NAVY, label="AUROC")
ax2.barh(y_pos + h/2, prot_bal, height=h, color=TEAL, label="Balanced accuracy")
for i, (a, b) in enumerate(zip(prot_auroc, prot_bal)):
    ax2.text(a + 0.012, i - h/2, f"{a:.3f}", va="center", fontsize=8)
    ax2.text(b + 0.012, i + h/2, f"{b:.3f}", va="center", fontsize=8)
ax2.axvline(0.50, color=SLATE, linestyle=":", linewidth=1.1)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(prot_labels)
ax2.invert_yaxis()
ax2.set_xlim(0.0, 1.12)
ax2.set_xlabel("Performance score")
ax2.set_title("B. Impact of validation design on diagnostic metrics")
ax2.legend(frameon=False, loc="lower right")

plt.tight_layout(w_pad=2.5)
plt.savefig(os.path.join(FIG_DIR, "Fig1_Leakage_and_Permutation_Audit.png"), bbox_inches="tight")
plt.close()

# ==========================================================
# FIGURE 2: Temporal Spectrum Bias & LOTO Calibration Drift
# ==========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

times = [4, 8, 12, 16]
loto_t = df_loto[df_loto["held_out_time_h"] != "Overall_LOTO"].copy()
loto_t["held_out_time_h"] = loto_t["held_out_time_h"].astype(int)
loto_t = loto_t.sort_values("held_out_time_h")

x = np.arange(len(times))
w = 0.22
ax1.bar(x - 1.5*w, df_time["auroc"], width=w, color=NAVY, label="Pooled CV: AUROC")
ax1.bar(x - 0.5*w, df_time["sens"], width=w, color=TEAL, label="Pooled CV: Sensitivity")
ax1.bar(x + 0.5*w, loto_t["auroc"], width=w, color=AMBER, edgecolor="#665500", linewidth=0.6, label="LOTO-CV: AUROC")
ax1.bar(x + 1.5*w, loto_t["sens"], width=w, color=CORAL, label="LOTO-CV: Sensitivity")
ax1.axhline(0.50, color=SLATE, linestyle=":", linewidth=1.1)
ax1.set_xticks(x)
ax1.set_xticklabels([f"{t} hpi" for t in times])
ax1.set_ylim(0, 1.12)
ax1.set_ylabel("Metric value")
ax1.set_xlabel("Post-infection time point")
ax1.set_title("A. Stage-stratified discrimination & sensitivity")
ax1.legend(frameon=False, ncol=2, loc="upper left", fontsize=8)

# Panel B: LOTO-CV predicted probabilities showing threshold drift
y_true = np.array(summary["oof_predictions"]["y_true"])
time_h = np.array(summary["oof_predictions"]["time_h"])
prob_loto = np.array(summary["oof_predictions"]["loto_gene_l2"])

rng = np.random.default_rng(42)
for i, t in enumerate(times):
    m_ctrl = (time_h == t) & (y_true == 0)
    m_inf = (time_h == t) & (y_true == 1)
    jitter_c = rng.uniform(-0.12, -0.04, size=m_ctrl.sum())
    jitter_i = rng.uniform(0.04, 0.12, size=m_inf.sum())
    ax2.scatter(i + jitter_c, prob_loto[m_ctrl], color=NAVY, s=42, alpha=0.85,
                label="Uninfected control" if i == 0 else "")
    ax2.scatter(i + jitter_i, prob_loto[m_inf], color=CORAL, marker="^", s=50, alpha=0.9,
                label="NiV-infected" if i == 0 else "")

ax2.axhline(0.50, color="black", linestyle="--", linewidth=1.2, label="Prespecified cutoff (0.50)")
ax2.set_xticks(x)
ax2.set_xticklabels([f"{t} hpi\n(Brier={b:.2f})" for t, b in zip(times, loto_t["brier"])])
ax2.set_ylim(-0.05, 1.08)
ax2.set_ylabel("Predicted infection probability (LOTO-CV)")
ax2.set_xlabel("Held-out time point")
ax2.set_title("B. Calibration & threshold drift across infection stages")
ax2.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.42))

plt.tight_layout(w_pad=2.5)
plt.savefig(os.path.join(FIG_DIR, "Fig2_Temporal_Spectrum_and_Calibration_Drift.png"), bbox_inches="tight")
plt.close()

# ==========================================================
# FIGURE 3: Multi-Model ROC, Calibration & Decision Curve
# ==========================================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.4))

model_styles = [
    ("L1_LASSO", "L1 LASSO", CORAL, "-"),
    ("ElasticNet", "ElasticNet", PURPLE, "--"),
    ("L2_LogReg", "L2 Ridge", NAVY, "-"),
    ("Linear_SVM", "Linear SVM", TEAL, "-."),
    ("Random_Forest", "Random Forest", AMBER, ":"),
]

# Panel A: ROC
for key, label, col, ls in model_styles:
    probs = np.array(summary["oof_predictions"][f"model_{key}"])
    fpr, tpr, _ = roc_curve(y_true, probs)
    row = df_models[df_models["Model"] == key].iloc[0]
    ax1.plot(fpr, tpr, color=col, linestyle=ls, linewidth=2.0,
             label=f"{label} ({row['auroc']:.3f})")
ax1.plot([0, 1], [0, 1], color=SLATE, linestyle="--", linewidth=1.0)
ax1.set_xlabel("False positive rate (1 − Specificity)")
ax1.set_ylabel("True positive rate (Sensitivity)")
ax1.set_title("A. Strict nested CV ROC curves")
ax1.legend(frameon=False, loc="lower right")

# Panel B: Calibration (5 quantile/uniform bins)
for key, label, col, ls in model_styles[:3] + [model_styles[4]]:
    probs = np.array(summary["oof_predictions"][f"model_{key}"])
    frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=5, strategy="uniform")
    row = df_models[df_models["Model"] == key].iloc[0]
    ax2.plot(mean_pred, frac_pos, marker="o", markersize=5, color=col, linestyle=ls, linewidth=1.7,
             label=f"{label} (Brier={row['brier']:.3f})")
ax2.plot([0, 1], [0, 1], color=SLATE, linestyle="--", linewidth=1.0, label="Ideal calibration")
ax2.set_xlabel("Mean predicted probability")
ax2.set_ylabel("Observed event frequency")
ax2.set_title("B. Out-of-fold reliability diagram")
ax2.legend(frameon=False, loc="upper left", fontsize=8)

# Panel C: Decision Curve Analysis (DCA)
thresholds = np.linspace(0.05, 0.85, 41)
prev = np.mean(y_true)
nb_all = prev - (1 - prev) * (thresholds / (1 - thresholds))
ax3.plot(thresholds, nb_all, color=SLATE, linestyle="--", linewidth=1.2, label="Treat all")
ax3.axhline(0, color="black", linestyle=":", linewidth=1.0, label="Treat none")

for key, label, col, ls in [("L1_LASSO", "L1 LASSO", CORAL, "-"),
                            ("L2_LogReg", "L2 Ridge", NAVY, "-"),
                            ("Random_Forest", "Random Forest", AMBER, "--")]:
    probs = np.array(summary["oof_predictions"][f"model_{key}"])
    nbs = []
    for pt in thresholds:
        pred = (probs >= pt).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        nb = (tp / len(y_true)) - (fp / len(y_true)) * (pt / (1 - pt))
        nbs.append(nb)
    ax3.plot(thresholds, nbs, color=col, linestyle=ls, linewidth=2.0, label=label)

ax3.set_xlim(0.05, 0.85)
ax3.set_ylim(-0.10, 0.55)
ax3.set_xlabel("Threshold probability ($p_t$)")
ax3.set_ylabel("Net benefit")
ax3.set_title("C. Decision curve analysis")
ax3.legend(frameon=False, loc="lower left", fontsize=8)

plt.tight_layout(w_pad=2.2)
plt.savefig(os.path.join(FIG_DIR, "Fig3_Model_Benchmark_Calibration_DCA.png"), bbox_inches="tight")
plt.close()

# ==========================================================
# FIGURE 4: Parsimony vs Stability & Temporal Trajectory
# ==========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

df_p = df_pars[df_pars["k_features"] < 20000].copy()
x_k = np.arange(len(df_p))
k_labels = [str(int(k)) for k in df_p["k_features"]]

l1 = ax1.plot(x_k, df_p["auroc"], marker="o", color=NAVY, linewidth=2.2, label="Nested CV AUROC")
l2 = ax1.plot(x_k, df_p["bal_acc"], marker="s", color=TEAL, linewidth=1.8, linestyle="--", label="Balanced accuracy")
ax1.set_xticks(x_k)
ax1.set_xticklabels(k_labels)
ax1.set_xlabel("Number of top features selected inside each CV fold (k)")
ax1.set_ylabel("Discrimination score", color=NAVY)
ax1.set_ylim(0.60, 1.02)

ax1b = ax1.twinx()
ax1b.spines["top"].set_visible(False)
l3 = ax1b.bar(x_k, df_p["jaccard_mean"], width=0.45, alpha=0.35, color=CORAL,
              label="Cross-fold Jaccard stability")
ax1b.set_ylabel("Feature selection stability (Jaccard index)", color=CORAL)
ax1b.set_ylim(0.0, 0.65)
ax1.set_title("A. High accuracy despite low feature stability")

lines = l1 + l2 + [l3]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, frameon=False, loc="upper left", fontsize=8.2)

# Panel B: Heatmap of top 12 FDR-significant genes across 4h, 8h, 12h, 16h
top12 = df_deg.head(12).copy()
mat = top12[["Diff_4h", "Diff_8h", "Diff_12h", "Diff_16h"]].values
vmax = np.max(np.abs(mat))
im = ax2.imshow(mat, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)
ax2.set_xticks([0, 1, 2, 3])
ax2.set_xticklabels(["4 hpi", "8 hpi", "12 hpi", "16 hpi"])
ax2.set_yticks(np.arange(len(top12)))
ax2.set_yticklabels([f"{g} ({f:.0f}%)" for g, f in zip(top12["Gene"], top12["Bootstrap_Top20_Freq_Pct"])], fontsize=8.5)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        val = mat[i, j]
        txt_col = "white" if abs(val) > 0.55 * vmax else "black"
        ax2.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.5, color=txt_col)
cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_label("Mean expression diff (Infected − Control)", fontsize=8.5)
ax2.set_title("B. Top-12 FDR genes (bootstrap top-20 freq. %)")

plt.tight_layout(w_pad=2.5)
plt.savefig(os.path.join(FIG_DIR, "Fig4_Parsimony_Stability_and_Trajectory.png"), bbox_inches="tight")
plt.close()

print("Successfully generated all 4 publication-grade figures in:", FIG_DIR)
