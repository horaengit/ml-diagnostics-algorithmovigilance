import os
import gzip
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE111nnn/GSE111368/matrix/GSE111368_series_matrix.txt.gz"
dest = os.path.join(DATA_DIR, "GSE111368_series_matrix.txt.gz")
if not os.path.exists(dest):
    print("Downloading GSE111368...")
    urllib.request.urlretrieve(url, dest)
print(f"GSE111368 size: {os.path.getsize(dest)} bytes")

with gzip.open(dest, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        if line.startswith("!Series_title") or line.startswith("!Series_platform_id") or line.startswith("!Sample_characteristics_ch1") or line.startswith("!Sample_source_name_ch1"):
            print(line.strip()[:350])
        elif line.startswith("!series_matrix_table_begin"):
            header = next(f).strip().split("\t")
            nrows = 0
            for r in f:
                if r.startswith("!series_matrix_table_end"):
                    break
                nrows += 1
            print(f"Columns: {len(header)-1} samples, Rows: {nrows} features")
            break
