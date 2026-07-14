"""
Descarga grabaciones focales de aves para las especies de taxonomy.SPECIES.

1. Lee SOLO las columnas de metadatos (scientific_name, url, rating, type) de los
   11 shards parquet de BirdCLEF 2023 vía HTTP (pyarrow) -> no descarga el audio.
2. Para cada especie objetivo, descarga hasta MAX_PER_SP grabaciones directamente
   desde xeno-canto (sin API key) en birds/data/<key>/*.mp3.
3. Escribe birds/meta/metadata.csv con las mismas columnas que el pipeline de ballenas.

Uso: python birds/download_birds.py
"""

import csv
import time
import urllib.request
from pathlib import Path
from collections import defaultdict

import fsspec
import pyarrow.parquet as pq

BASE = Path(__file__).parent
DATA = BASE / "data"
META = BASE / "meta"
SR = 32000
MAX_PER_SP = 35
MIN_RATING = 2.5

HF_BASE = "https://huggingface.co/datasets/Syoy/birdclef_2023_train/resolve/main/data/"
SHARDS = [
    "train-00000-of-00011-f34e27b27c12680c.parquet",
    "train-00001-of-00011-01e963564e384bb6.parquet",
    "train-00002-of-00011-93fab964d5cb7a68.parquet",
    "train-00003-of-00011-9dd0b7ca33bdcda8.parquet",
    "train-00004-of-00011-770fd4a0a185a24f.parquet",
    "train-00005-of-00011-548a0575b663eaa0.parquet",
    "train-00006-of-00011-3a9817c5e7c12680.parquet",
    "train-00007-of-00011-1e0a0e7f1d0d0e7f.parquet",
    "train-00008-of-00011-2b1b1b1b1b1b1b1b.parquet",
    "train-00009-of-00011-3c3c3c3c3c3c3c3c.parquet",
    "train-00010-of-00011-4d4d4d4d4d4d4d4d.parquet",
]


def build_index(targets):
    """species -> list of (url, rating) leyendo metadatos de todos los shards."""
    fs = fsspec.filesystem("https")
    cols = ["scientific_name", "url", "rating", "type"]
    index = defaultdict(list)
    # listar shards reales (los nombres con hash pueden variar -> usar API tree)
    import json
    tree = json.load(urllib.request.urlopen(
        "https://huggingface.co/api/datasets/Syoy/birdclef_2023_train/tree/main/data", timeout=30))
    shard_files = sorted(x["path"].split("/")[-1] for x in tree if x["path"].endswith(".parquet"))
    print(f"[index] {len(shard_files)} shards")
    for i, fn in enumerate(shard_files):
        try:
            with fs.open(HF_BASE + fn) as f:
                t = pq.ParquetFile(f).read(columns=cols)
        except Exception as e:
            print(f"  WARN shard {fn}: {repr(e)[:80]}")
            continue
        sn = t.column("scientific_name").to_pylist()
        ur = t.column("url").to_pylist()
        rt = t.column("rating").to_pylist()
        for s, u, r in zip(sn, ur, rt):
            if s in targets:
                try: rr = float(r)
                except: rr = 0.0
                if rr >= MIN_RATING and u:
                    index[s].append((u, rr))
        done = sum(1 for s in targets if len(index[s]) >= MAX_PER_SP)
        print(f"  shard {i}: {done}/{len(targets)} especies completas")
    return index


def xc_id(url):
    return "".join(c for c in url.rstrip("/").split("/")[-1] if c.isdigit())


def main():
    from taxonomy import SPECIES, _key
    DATA.mkdir(exist_ok=True); META.mkdir(exist_ok=True)
    targets = set(SPECIES)

    index = build_index(targets)
    print("\n[download] descargando de xeno-canto...")
    rows = []
    for sci in sorted(targets):
        recs = sorted(index.get(sci, []), key=lambda x: -x[1])[: MAX_PER_SP * 2]
        key = _key(sci)
        spdir = DATA / key; spdir.mkdir(exist_ok=True)
        n = 0
        for url, rating in recs:
            if n >= MAX_PER_SP:
                break
            xid = xc_id(url)
            if not xid:
                continue
            out = spdir / f"{key}_{xid}.mp3"
            if not out.exists():
                try:
                    req = urllib.request.Request(
                        f"https://xeno-canto.org/{xid}/download",
                        headers={"User-Agent": "Mozilla/5.0 (research)"})
                    data = urllib.request.urlopen(req, timeout=45).read()
                    if len(data) < 2000:
                        continue
                    out.write_bytes(data)
                    time.sleep(0.4)
                except Exception:
                    continue
            rows.append({"file": f"data/{key}/{out.name}", "species_key": key,
                         "species_label": sci, "samplerate": SR,
                         "source": "xeno-canto (via BirdCLEF2023)", "rating": rating})
            n += 1
        print(f"  {n:3d}  {sci}")

    with open(META / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "species_key", "species_label",
                                          "samplerate", "source", "rating"])
        w.writeheader(); w.writerows(rows)
    print(f"\n[download] {len(rows)} clips en {len(set(r['species_label'] for r in rows))} especies -> {META/'metadata.csv'}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    main()
