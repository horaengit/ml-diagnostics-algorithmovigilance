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
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

df_lc = pd.read_csv(os.path.join(TAB_DIR, "exp7b_recalibration_learning_curve.csv"))
with open(os.path.join(RES_DIR, "t3_convalescent_recal.json"), "r", encoding="utf-8") as f:
    t3 = json.load(f)

NAVY = "#1B4965"
CORAL = "#E76F51"
TEAL = "#2A9D8F"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

# Panel A: Recalibration sample-size learning curve (ECE ± SD)
for clf, lbl, col, mk in [("L2_Ridge", "L2 Ridge", NAVY, "o"), ("L1_LASSO", "L1 LASSO", CORAL, "s")]:
    sub = df_lc[df_lc["Classifier"] == clf].sort_values("n_cal")
    ax1.errorbar(sub["n_cal"], sub["ece_mean"], yerr=sub["ece_sd"], marker=mk, color=col,
                 linewidth=2.0, capsize=4, label=lbl)
    for x_v, y_v in zip(sub["n_cal"], sub["ece_mean"]):
        off = 0.008 if clf == "L2_Ridge" else -0.015
        ax1.text(x_v, y_v + off, f"{y_v:.3f}", ha="center", fontsize=8, color=col)

ax1.set_xticks([0, 20, 50, 100])
ax1.set_xticklabels(["0\n(Raw)", "20", "50", "100"])
ax1.set_xlabel("Local calibration sample size ($n_{\\mathrm{cal}}$)")
ax1.set_ylabel("Expected calibration error (ECE ± SD)")
ax1.set_ylim(0.0, 0.21)
ax1.set_title("A. Local recalibration learning curve (Agilent → Illumina)")
ax1.legend(frameon=False, loc="upper right")

# Panel B: Convalescent T3 (n=50) positivity before vs. after local recalibration
models = ["L2 Ridge", "L1 LASSO"]
raw_rates = [t3["L2_Ridge"]["raw_pos_rate"] * 100, t3["L1_LASSO"]["raw_pos_rate"] * 100]
rec_rates = [t3["L2_Ridge"]["recal_pos_rate"] * 100, t3["L1_LASSO"]["recal_pos_rate"] * 100]

x = np.arange(len(models))
w = 0.32
b1 = ax2.bar(x - w/2, raw_rates, width=w, color=CORAL, label="Raw uncalibrated")
b2 = ax2.bar(x + w/2, rec_rates, width=w, color=TEAL, label="Locally recalibrated")
for bar in list(b1) + list(b2):
    v = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
ax2.set_xticks(x)
ax2.set_xticklabels(models)
ax2.set_ylim(0, 100)
ax2.set_ylabel("Convalescent T3 samples flagged positive (%)")
ax2.set_title("B. Post-recovery T3 positivity (n = 50): raw vs. recalibrated")
ax2.legend(frameon=False, loc="upper right")

plt.tight_layout(w_pad=2.4)
out_path = os.path.join(FIG_DIR, "FigS1_Recalibration_Learning_Curve.png")
plt.savefig(out_path, bbox_inches="tight")
plt.close()
print("Saved Supplementary Figure S1:", out_path)
