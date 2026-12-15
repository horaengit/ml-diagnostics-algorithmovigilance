import gzip
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "data")
RES_DIR = os.path.join(BASE, "results")

print("--- Exact Clopper-Pearson 95% CIs for n=5 per class ---")
for k in [0, 1, 2, 3, 4, 5]:
    ci = stats.binomtest(k, 5).proportion_ci(confidence_level=0.95, method="exact")
    print(f"k={k}/5 ({k/5:.3f}): 95% CI {ci.low:.3f}-{ci.high:.3f}")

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

hdr = [x.strip('"') for x in table_lines[0]]
df_e = pd.DataFrame(table_lines[1:], columns=hdr)
df_e["ID_REF"] = df_e["ID_REF"].str.strip('"')
df_e = df_e.set_index("ID_REF").astype(float)
df_m = pd.DataFrame(meta).set_index("gsm").loc[df_e.columns]
y = df_m["diagnosis"].apply(lambda s: 1 if "influenza" in s.lower() else 0).values

gpl = pd.read_csv(os.path.join(DATA_DIR, "GPL21185_probe_map.csv"), dtype=str).fillna("")
gmap = gpl.set_index("ID")["GENE_SYMBOL"].to_dict()
syms = pd.Series([gmap.get(p, "") for p in df_e.index], index=df_e.index)
df_a = df_e[syms != ""].copy()
df_a["G"] = syms[syms != ""].values
X = df_a.groupby("G").mean().T.values

rng = np.random.default_rng(42)
ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
s20, s50 = [], []
for _ in range(50):
    sp = rng.choice(ip, size=len(ip), replace=True)
    sn = rng.choice(ineg, size=len(ineg), replace=True)
    _, pv = stats.ttest_ind(X[sp], X[sn], axis=0, equal_var=False)
    pv = np.nan_to_num(pv, nan=1.0)
    s20.append(set(np.argsort(pv)[:20].tolist()))
    s50.append(set(np.argsort(pv)[:50].tolist()))

def mj(sets):
    v = [len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    return float(np.mean(v)), float(np.std(v))

j20_m, j20_sd = mj(s20)
j50_m, j50_sd = mj(s50)
print(f"GSE101702 50-bootstrap Jaccard: Top-20 = {j20_m:.3f} +/- {j20_sd:.3f} | Top-50 = {j50_m:.3f} +/- {j50_sd:.3f}")

hu_path = os.path.join(RES_DIR, "human_cohort_summary.json")
with open(hu_path, "r", encoding="utf-8") as f:
    hu = json.load(f)
hu["bootstrap_stability"] = {
    "n_boot": 50,
    "top20_jaccard_mean": j20_m,
    "top20_jaccard_sd": j20_sd,
    "top50_jaccard_mean": j50_m,
    "top50_jaccard_sd": j50_sd,
}
with open(hu_path, "w", encoding="utf-8") as f:
    json.dump(hu, f, indent=2)
