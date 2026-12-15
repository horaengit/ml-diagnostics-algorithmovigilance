import gzip
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
soft_path = os.path.join(DATA_DIR, "GPL13497_family.soft.gz")
out_csv = os.path.join(DATA_DIR, "GPL13497_probe_map.csv")

rows = []
in_table = False
header = None

with gzip.open(soft_path, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        if line.startswith("!platform_table_begin"):
            in_table = True
            header = next(f).rstrip("\r\n").split("\t")
            print("GPL13497 columns:", header)
            continue
        if in_table:
            if line.startswith("!platform_table_end"):
                break
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < len(header):
                parts += [""] * (len(header) - len(parts))
            rows.append(parts[:len(header)])

df = pd.DataFrame(rows, columns=header)
keep_cols = [c for c in ["ID", "GENE_SYMBOL", "GENE_NAME", "REFSEQ", "ENSEMBL_ID", "DESCRIPTION"] if c in df.columns]
if not keep_cols:
    keep_cols = header[:5]
df_small = df[keep_cols]
df_small.to_csv(out_csv, index=False)
print(f"Saved {len(df_small)} probes to {out_csv} with columns {keep_cols}")
print(df_small.head(5))

# Clean up the 1.85 GB family soft file now that we have the platform table
os.remove(soft_path)
print("Removed large GPL13497_family.soft.gz to free disk space.")
