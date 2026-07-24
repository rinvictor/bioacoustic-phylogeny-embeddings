"""
Control de dimensionalidad (respuesta a revisor): la distancia coseno se comporta
distinto en espacios de dimensión dispar. Proyectamos los embeddings fundacionales
a la MISMA dimensión que los MFCC (105 mamíferos / 102 aves) mediante PCA (ajustada
a nivel de clip) y recalculamos la r de Mantel. Si la señal se mantiene, la ventaja
de los modelos fundacionales no es un artefacto de dimensionalidad.

Uso: python pca_control.py
"""
import csv, sys
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.decomposition import PCA

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "mammals"))
from mantel_test import SCIENTIFIC, divergence_time, mantel_test


def run(meta_csv, emb_dir, models, target_dim, phylo_fn, label, name_map=None):
    rows = list(csv.DictReader(open(meta_csv)))
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        idx[r["species_label"]].append(i)
    species = sorted(idx)
    nm = name_map or (lambda s: s)
    n = len(species)
    D_phylo = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D_phylo[i, j] = D_phylo[j, i] = phylo_fn(nm(species[i]), nm(species[j]))

    print(f"\n{'='*66}\n  {label}  (proyección PCA -> {target_dim} dims)\n{'='*66}")
    print(f"  {'modelo':<11}{'dim nat.':>8}{'r nativa':>10}{'r PCA-'+str(target_dim):>11}{'Δr':>8}")
    for key, native in models:
        emb = np.load(emb_dir / f"{key}_embeddings.npy")

        def centroids(mat):
            C = []
            for s in species:
                c = mat[idx[s]].mean(0); nn = np.linalg.norm(c)
                C.append(c / nn if nn else c)
            return np.array(C)

        def mantel_of(mat):
            C = centroids(mat)
            D = np.clip(1 - C @ C.T, 0, 2)
            r, _ = mantel_test(D, D_phylo, n_perm=4999, seed=42)
            return r

        r_native = mantel_of(emb)
        if emb.shape[1] > target_dim:
            proj = PCA(n_components=target_dim, random_state=0).fit_transform(emb)
            r_pca = mantel_of(proj)
            dd = f"{r_pca-r_native:+.3f}"
        else:
            r_pca = r_native
            dd = "(≤dim)"
        print(f"  {key:<11}{native:>8}{r_native:>10.3f}{r_pca:>11.3f}{dd:>8}")


if __name__ == "__main__":
    # Mamíferos marinos
    run(ROOT / "mammals/meta/metadata.csv", ROOT / "mammals/embeddings",
        [("mfcc", 105), ("ast", 768), ("clap", 512), ("beats_bio", 768)],
        105, divergence_time, "MAMÍFEROS MARINOS (32 especies)",
        name_map=lambda s: SCIENTIFIC.get(s, s.replace("_", " ")))

    # Aves (filogenia Jetz)
    sys.path.insert(0, str(ROOT / "birds"))
    import jetz_phylo
    run(ROOT / "birds/meta/metadata.csv", ROOT / "birds/embeddings",
        [("mfcc", 102), ("ast", 768), ("clap", 512), ("beats_bio", 768), ("birdnet", 1024)],
        102, jetz_phylo.divergence_time, "AVES (20 especies, Jetz)")
