import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(BASE_DIR, "results")
TAB_DIR = os.path.join(RES_DIR, "tables")
FIG_DIR = os.path.join(RES_DIR, "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

with open(os.path.join(RES_DIR, "audit_summary.json"), "r", encoding="utf-8") as f:
    niv_sum = json.load(f)
with open(os.path.join(RES_DIR, "human_cohort_summary.json"), "r", encoding="utf-8") as f:
    hu_sum = json.load(f)

df_cp = pd.read_csv(os.path.join(TAB_DIR, "exp7_same_matrix_cross_platform_blood.csv"))

NAVY = "#1B4965"
TEAL = "#2A9D8F"
CORAL = "#E76F51"
AMBER = "#E9C46A"
SLATE = "#6C757D"

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 4.6))

# Panel A: Permutation leakage audit in Human Clinical Blood (GSE101702, n=159)
strict_hu = hu_sum["permutation_null"]["strict_dist"]
leaky_hu = hu_sum["permutation_null"]["leaky_dist"]
ax1.hist(strict_hu, bins=12, alpha=0.75, color=NAVY, edgecolor="white",
         label=f"Strict CV null\n({np.mean(strict_hu):.3f} ± {np.std(strict_hu):.3f})")
ax1.hist(leaky_hu, bins=12, alpha=0.75, color=CORAL, edgecolor="white",
         label=f"Leaky CV null\n({np.mean(leaky_hu):.3f} ± {np.std(leaky_hu):.3f})")
ax1.axvline(0.50, color=SLATE, linestyle=":", linewidth=1.2, label="Chance (0.500)")
ax1.axvline(0.996, color=TEAL, linestyle="--", linewidth=1.8, label="Observed L2 CV (0.996)")
ax1.set_xlim(0.25, 1.04)
ax1.set_xlabel("Out-of-fold AUROC")
ax1.set_ylabel("Permutations (n = 100)")
ax1.set_title("A. Leakage trap in human blood (n = 159)")
ax1.legend(frameon=False, loc="upper left")

# Panel B: Cohort size scaling of leakage vs. stability (n=40 vs n=159)
metrics_lbl = ["Leaky null\nAUROC", "Bootstrap Top-20\nJaccard", "Bootstrap Top-50\nJaccard"]
vals_40 = [
    niv_sum["permutation_null"]["leaky_null_auroc_mean"],
    niv_sum["bootstrap_stability"]["top20_jaccard_mean"],
    niv_sum["bootstrap_stability"]["top50_jaccard_mean"],
]
vals_159 = [
    hu_sum["permutation_null"]["leaky_mean"],
    hu_sum["bootstrap_stability"]["top20_jaccard_mean"],
    hu_sum["bootstrap_stability"]["top50_jaccard_mean"],
]
x = np.arange(len(metrics_lbl))
w = 0.34
b1 = ax2.bar(x - w/2, vals_40, width=w, color=AMBER, edgecolor="#665500", linewidth=0.6,
             label="GSE166707 (in vitro, n = 40)")
b2 = ax2.bar(x + w/2, vals_159, width=w, color=NAVY,
             label="GSE101702 (human blood, n = 159)")
for bar in list(b1) + list(b2):
    v = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
ax2.set_xticks(x)
ax2.set_xticklabels(metrics_lbl)
ax2.set_ylim(0, 1.14)
ax2.set_ylabel("Score")
ax2.set_title("B. Cohort size effect: leakage vs. stability")
ax2.legend(frameon=False, loc="upper right")

# Panel C: Same-Matrix Cross-Platform External Validation (Agilent GSE101702 <-> Illumina GSE111368, L2 Ridge)
l2_cp = df_cp[df_cp["Classifier"] == "L2_Ridge"].reset_index(drop=True)
# Rows: 0=101->111 Raw, 1=101->111 Recal, 2=111->101 Raw, 3=111->101 Recal
cats = [
    "Agilent→Illumina\nRaw",
    "Agilent→Illumina\nRecalibrated",
    "Illumina→Agilent\nRaw",
    "Illumina→Agilent\nRecalibrated",
]
xc = np.arange(len(cats))
w3 = 0.25
auroc_v = l2_cp["auroc"].values
bal_v = l2_cp["bal_acc"].values
ece_v = l2_cp["ece"].values

ax3.bar(xc - w3, auroc_v, width=w3, color=NAVY, label="AUROC")
ax3.bar(xc, bal_v, width=w3, color=TEAL, label="Balanced accuracy")
ax3.bar(xc + w3, ece_v, width=w3, color=CORAL, label="Calibration error (ECE)")

for i in range(len(cats)):
    ax3.text(i - w3, auroc_v[i] + 0.015, f"{auroc_v[i]:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax3.text(i, bal_v[i] + 0.015, f"{bal_v[i]:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax3.text(i + w3, ece_v[i] + 0.015, f"{ece_v[i]:.2f}", ha="center", va="bottom", fontsize=7.2)

ax3.set_xticks(xc)
ax3.set_xticklabels(cats, fontsize=7.8)
ax3.set_ylim(0, 1.22)
ax3.set_ylabel("Metric value")
ax3.set_title("C. Same-matrix cross-platform validation (9,900 genes)")
ax3.legend(frameon=False, loc="upper center", ncol=3, fontsize=7.2)

plt.tight_layout(w_pad=2.2)
out_fig = os.path.join(FIG_DIR, "Fig5_External_Human_Clinical_Validation.png")
plt.savefig(out_fig, bbox_inches="tight")
plt.close()
print("Updated Figure 5:", out_fig)
