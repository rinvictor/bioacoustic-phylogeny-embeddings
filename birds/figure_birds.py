"""
Figura de aves + resumen cross-taxón.
  (a) r de Mantel por modelo en aves (20 especies) con CI bootstrap.
  (b) Comparación mamíferos marinos vs aves por modelo -> ilustra que el objetivo
      de entrenamiento (contrastivo/SSL vs clasificador) importa más que el dominio.

Salida: figures/12_birds_crosstaxon.png  (en el directorio figures/ del paper)
"""
import csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from pathlib import Path
from collections import defaultdict

BASE = Path(__file__).parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "mammals")); sys.path.insert(0, str(BASE))
from mantel_test import mantel_test, pearson_upper
import taxonomy as tx

DARK, PANEL, GRID, TEXT, MUTED = "#0d1117", "#161b22", "#21262d", "#e6edf3", "#8b949e"

# r de mamíferos marinos (de meta/mantel_comparison.json)
MAMMAL_R = {"mfcc": 0.040, "ast": 0.385, "clap": 0.410, "beats_bio": 0.443}
MODELS = [("mfcc", "MFCC", "#f97316"), ("ast", "AST", "#3fb950"),
          ("clap", "CLAP", "#58a6ff"), ("beats_bio", "BEATs-bio", "#a78bfa"),
          ("birdnet", "BirdNET", "#e3b341")]


def bird_matrices():
    rows = list(csv.DictReader(open(BASE / "meta/metadata.csv")))
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        idx[r["species_label"]].append(i)
    species = sorted(idx)
    n = len(species)
    import jetz_phylo                       # filogenia real (Jetz et al. 2012)
    D_phylo = jetz_phylo.build_matrix(species)
    Dm = {}
    for key, _, _ in MODELS:
        emb = np.load(BASE / f"embeddings/{key}_embeddings.npy")
        C = []
        for s in species:
            c = emb[idx[s]].mean(0); nn = np.linalg.norm(c); C.append(c / nn if nn else c)
        C = np.array(C)
        Dm[key] = np.clip(1 - C @ C.T, 0, 2)
    return Dm, D_phylo


def boot_ci(Da, Dp, nb=2000, seed=1):
    rng = np.random.default_rng(seed); k = Dp.shape[0]; rs = []
    for _ in range(nb):
        ix = rng.choice(k, k, replace=True)
        r = pearson_upper(Da[np.ix_(ix, ix)], Dp[np.ix_(ix, ix)])
        if np.isfinite(r): rs.append(r)
    return np.percentile(rs, 2.5), np.percentile(rs, 97.5)


def main():
    Dm, Dp = bird_matrices()
    res = {}
    for key, lab, col in MODELS:
        r, p = mantel_test(Dm[key], Dp, n_perm=9999, seed=42)
        lo, hi = boot_ci(Dm[key], Dp)
        res[key] = (r, p, lo, hi, lab, col)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor=DARK)

    # (a) aves por modelo
    ax1.set_facecolor(DARK)
    labs = [res[k][4] for k, _, _ in MODELS]
    rs = [res[k][0] for k, _, _ in MODELS]
    cols = [res[k][5] for k, _, _ in MODELS]
    lo = [max(0, res[k][0] - res[k][2]) for k, _, _ in MODELS]
    hi = [max(0, res[k][3] - res[k][0]) for k, _, _ in MODELS]
    bars = ax1.bar(labs, rs, color=cols, alpha=0.85, width=0.6, zorder=3)
    ax1.errorbar(labs, rs, yerr=[lo, hi], fmt="none", color=TEXT, capsize=6, lw=1.4, zorder=4)
    for k, (_, _, _), b in zip([m[0] for m in MODELS], MODELS, bars):
        r, p = res[k][0], res[k][1]
        sig = "***" if p < .001 else ("**" if p < .01 else ("*" if p < .05 else "ns"))
        ax1.text(b.get_x() + b.get_width() / 2, r + 0.01, f"{r:.2f}\n{sig}",
                 ha="center", va="bottom", color=TEXT, fontsize=9,
                 path_effects=[pe.withStroke(linewidth=2, foreground=DARK)])
    ax1.axhline(0, color=MUTED, lw=0.8)
    ax1.set_ylim(0, max(rs) * 1.35)
    ax1.set_ylabel("r de Mantel (aves, 20 especies)", color=MUTED)
    ax1.set_title("(a) Señal filogenética por modelo — Aves", color=TEXT, fontsize=12, loc="left")
    ax1.tick_params(colors=MUTED)
    for s in ax1.spines.values(): s.set_color(GRID)

    # (b) cross-taxón
    ax2.set_facecolor(DARK)
    shared = ["mfcc", "ast", "clap", "beats_bio"]
    x = np.arange(len(shared)); w = 0.38
    mam = [MAMMAL_R[k] for k in shared]
    bird = [res[k][0] for k in shared]
    ax2.bar(x - w / 2, mam, w, label="Mamíferos marinos (32 sp)", color="#58a6ff", alpha=0.85, zorder=3)
    ax2.bar(x + w / 2, bird, w, label="Aves (20 sp)", color="#3fb950", alpha=0.85, zorder=3)
    # BirdNET (solo aves)
    ax2.bar([len(shared)], [res["birdnet"][0]], w, color="#e3b341", alpha=0.85, zorder=3,
            label="BirdNET — solo aves (clasificador)")
    ax2.set_xticks(list(x) + [len(shared)])
    ax2.set_xticklabels(["MFCC", "AST", "CLAP", "BEATs-bio", "BirdNET"], color=MUTED)
    ax2.set_ylabel("r de Mantel", color=MUTED)
    ax2.set_title("(b) Cross-taxón: el objetivo de entrenamiento importa\nmás que el dominio",
                  color=TEXT, fontsize=12, loc="left")
    ax2.tick_params(colors=MUTED)
    for s in ax2.spines.values(): s.set_color(GRID)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8, loc="upper left")
    ax2.annotate("clasificador\ndiscriminativo →\nmenor señal",
                 xy=(len(shared), res["birdnet"][0]), xytext=(len(shared) - 1.1, res["birdnet"][0] + 0.16),
                 color="#e3b341", fontsize=8,
                 arrowprops=dict(arrowstyle="->", color="#e3b341"))

    fig.tight_layout()
    out_dir = BASE / "figures"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "12_birds_crosstaxon.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print(f"[figure_birds] -> {out}")
    for k, _, _ in MODELS:
        print(f"  {res[k][4]:<10} r={res[k][0]:.3f} p={res[k][1]:.4f} CI=[{res[k][2]:.2f},{res[k][3]:.2f}]")


if __name__ == "__main__":
    main()
