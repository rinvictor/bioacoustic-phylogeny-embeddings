"""
Figura 1 del paper: estructura del espacio acústico de 32 especies en embeddings CLAP.
  (a) Dendrograma jerárquico (Ward, distancia coseno sobre centroides CLAP L2-norm).
  (b) Proyección UMAP 2D (n_neighbors=8, min_dist=0.25, métrica coseno) de los mismos centroides.

Especies coloreadas por grupo taxonómico. Reproduce el pie de la Figura 1.

Uso:  python figure1.py
Salida: figures/01_acoustic_space.png
"""

import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path
from collections import defaultdict
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

from mantel_test import SCIENTIFIC, TAXONOMY_GROUP, GROUP_COLOR

BASE = Path(__file__).parent
FIGS = BASE / "figures"
FIGS.mkdir(exist_ok=True)

DARK, PANEL, GRID = "#0d1117", "#161b22", "#21262d"
TEXT, MUTED = "#e6edf3", "#8b949e"


def load_centroids():
    emb = np.load(BASE / "embeddings/clap_embeddings.npy")
    rows = list(csv.DictReader(open(BASE / "meta/metadata.csv")))
    by_sp = defaultdict(list)
    for i, r in enumerate(rows):
        by_sp[r["species_label"]].append(i)
    species, C = [], []
    for sp in sorted(by_sp):
        c = emb[by_sp[sp]].mean(0)
        c /= np.linalg.norm(c)
        species.append(sp)
        C.append(c)
    return species, np.array(C)


def main():
    species, C = load_centroids()
    sci = [SCIENTIFIC.get(s, s.replace("_", " ")) for s in species]
    groups = [TAXONOMY_GROUP.get(c, "Delfínido") for c in sci]
    colors = [GROUP_COLOR[g] for g in groups]
    labels = [s.replace("_", " ") for s in species]

    cos = np.clip(1 - C @ C.T, 0, 2)
    np.fill_diagonal(cos, 0)
    Z = linkage(squareform(cos, checks=False), method="ward")

    fig = plt.figure(figsize=(18, 8), facecolor=DARK)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.18)

    # (a) Dendrograma
    ax1 = fig.add_subplot(gs[0]); ax1.set_facecolor(DARK)
    dd = dendrogram(Z, labels=labels, ax=ax1, orientation="right",
                    color_threshold=0, above_threshold_color=MUTED)
    ax1.set_title("(a) Dendrograma jerárquico (CLAP, Ward · coseno)",
                  color=TEXT, fontsize=12, loc="left")
    for lbl in ax1.get_ymajorticklabels():
        sp = lbl.get_text()
        key = sp.replace(" ", "_")
        g = TAXONOMY_GROUP.get(SCIENTIFIC.get(key, sp), "Delfínido")
        lbl.set_color(GROUP_COLOR[g]); lbl.set_fontsize(8)
    ax1.tick_params(axis="x", colors=MUTED)
    for s in ax1.spines.values(): s.set_visible(False)
    ax1.set_xlabel("Distancia coseno", color=MUTED, fontsize=9)

    # (b) UMAP species-level
    import umap
    reducer = umap.UMAP(n_neighbors=8, min_dist=0.25, metric="cosine",
                        n_components=2, random_state=42)
    xy = reducer.fit_transform(C)

    ax2 = fig.add_subplot(gs[1]); ax2.set_facecolor(DARK)
    ax2.scatter(xy[:, 0], xy[:, 1], c=colors, s=90, alpha=0.9,
                edgecolors=DARK, linewidths=0.8, zorder=3)
    for i, lbl in enumerate(labels):
        ax2.annotate(lbl, (xy[i, 0], xy[i, 1]), fontsize=6.5, color=TEXT,
                     xytext=(4, 3), textcoords="offset points", alpha=0.85)
    ax2.set_title("(b) Proyección UMAP (n_neighbors=8, min_dist=0.25)",
                  color=TEXT, fontsize=12, loc="left")
    ax2.tick_params(colors=MUTED)
    for s in ax2.spines.values(): s.set_color(GRID)
    ax2.set_xlabel("UMAP-1", color=MUTED, fontsize=9)
    ax2.set_ylabel("UMAP-2", color=MUTED, fontsize=9)
    ax2.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLOR.items()],
               facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9,
               loc="best")

    fig.suptitle("Estructura del espacio acústico de 32 especies de mamíferos marinos (CLAP)",
                 color=TEXT, fontsize=13, y=0.99)
    out = FIGS / "01_acoustic_space.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print(f"[figure1] -> {out}")


if __name__ == "__main__":
    main()
