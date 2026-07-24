"""
Reduce embeddings de alta dimensión a 2D con UMAP para visualización.
Mismos parámetros que /datos/graysky/ donde aplica.
"""

import numpy as np
from pathlib import Path

BASE = Path(__file__).parent
EMBEDDINGS_DIR = BASE / "embeddings"
META_DIR = BASE / "meta"


def load_embeddings():
    method_file = EMBEDDINGS_DIR / "method.txt"
    if not method_file.exists():
        raise FileNotFoundError("Ejecuta embed.py primero")
    method = method_file.read_text().strip()
    emb_path = EMBEDDINGS_DIR / f"{method}_embeddings.npy"
    embeddings = np.load(str(emb_path))
    print(f"[reduce] Embeddings cargados: {embeddings.shape} (método: {method})")
    return embeddings


def run_umap(embeddings, n_neighbors=15, min_dist=0.1, random_state=42):
    import umap

    n = len(embeddings)
    # Con pocos puntos, n_neighbors debe ser < n
    n_neighbors = min(n_neighbors, n - 1)

    print(f"[reduce] UMAP: n_neighbors={n_neighbors}, min_dist={min_dist} ...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="cosine",
        random_state=random_state,
        verbose=False,
    )
    coords = reducer.fit_transform(embeddings)
    return coords.astype(np.float32)


if __name__ == "__main__":
    META_DIR.mkdir(exist_ok=True)
    embeddings = load_embeddings()
    coords = run_umap(embeddings)
    out_path = META_DIR / "umap_coords.npy"
    np.save(str(out_path), coords)
    print(f"[reduce] UMAP coords: {coords.shape} → {out_path}")
    print("[reduce] Listo.")
