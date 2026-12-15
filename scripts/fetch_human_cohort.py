import os
import gzip
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

CANDIDATES = {
    "GSE82050": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE82nnn/GSE82050/matrix/GSE82050_series_matrix.txt.gz",
    "GSE101702": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE101nnn/GSE101702/matrix/GSE101702_series_matrix.txt.gz",
}

for gse, url in CANDIDATES.items():
    dest = os.path.join(DATA_DIR, f"{gse}_series_matrix.txt.gz")
    if not os.path.exists(dest):
        print(f"Downloading {gse}...")
        urllib.request.urlretrieve(url, dest)
    print(f"\n=== {gse} ({os.path.getsize(dest)} bytes) ===")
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
