import os
import urllib.request
import gzip

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

URLS = {
    "GSE166707_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE166nnn/GSE166707/matrix/GSE166707_series_matrix.txt.gz",
    "GPL13497_family.soft.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL13nnn/GPL13497/soft/GPL13497_family.soft.gz",
}

for fname, url in URLS.items():
    dest = os.path.join(DATA_DIR, fname)
    if not os.path.exists(dest):
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"Downloaded {fname}: {os.path.getsize(dest)} bytes")
    else:
        print(f"Already exists: {dest} ({os.path.getsize(dest)} bytes)")
