import requests, zipfile, io
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

print("Downloading dataset (about 45 MB)...")
r = requests.get(URL, timeout=300)
r.raise_for_status()
with zipfile.ZipFile(io.BytesIO(r.content)) as z:
    z.extractall(RAW)
print("Files saved in:", RAW)
for f in RAW.iterdir():
    print(" -", f.name)