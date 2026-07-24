"""
Generate the five figures used in the preprint.

  Fig 1  01_acoustic_stacked.png    dendrogram (top) + UMAP (bottom)
  Fig 2  08b_bars.png                Mantel r by representation, marine mammals
  Fig 3  08a_scatters_stacked.png    scatter grid stacked
  Fig 4  11_partial_mantel.png       partial Mantel + correlation diagram
  Fig 5  12_crosstaxon_stacked.png   bird bars (top) + cross-taxon (bottom)

Numbers are computed from the same core functions used by mantel_compare and
mantel_test, so figure values match the JSON results in meta/ and birds/meta/
exactly. Fig 4 reads partial_mantel_results.json (produced by partial_mantel.py).

Usage: python preprint_figs.py     # writes into figures_en/
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

BASE = Path(__file__).parent
ROOT = BASE.parent
OUT = BASE / "figures_en"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "mammals"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "birds"))

from mantel_compare import load_centroids, cosine_dist_matrix, build_phylo_matrix, bootstrap_ci
from mantel_test import SCIENTIFIC, TAXONOMY_GROUP, GROUP_COLOR, mantel_test

# ── Style (light theme for academic preprint) ────────────────────────────────
DARK = "white"          # figure/axes background
PANEL = "#f5f5f5"       # legend/panel background
GRID = "#dddddd"        # axis grid and spines
TEXT = "black"          # titles and body text
MUTED = "#333333"       # labels, ticks, muted annotations
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.titlecolor": TEXT,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

# Taxonomy label translations (source labels are in Spanish).
GROUP_EN = {"Misticeto": "Mysticete", "Delfínido": "Delphinid",
            "Odontoceto grande": "Large odontocete", "Pinnípedo": "Pinniped"}

# Ordering: baseline first, then general-purpose, then bioacoustic.
MODELS = [
    ("mfcc", "MFCC", "105d", "#f97316"),
    ("ast", "AST", "768d", "#3fb950"),
    ("clap", "CLAP", "512d", "#58a6ff"),
    ("beats_bio", "BEATs-bio", "768d", "#a78bfa"),
]

# Mantel r for the four shared marine-mammal models (from meta/mantel_comparison.json).
MAMMAL_R = {"mfcc": 0.040, "ast": 0.385, "clap": 0.410, "beats_bio": 0.443}


def _sig(p):
    return "***" if p < .001 else ("**" if p < .01 else ("*" if p < .05 else "ns"))


def _compute_marine():
    """Run Mantel + bootstrap CI for the four marine-mammal models."""
    ref_species = None
    D = {}
    for key, *_ in MODELS:
        sp, cen, _ = load_centroids(f"embeddings/{key}_embeddings.npy")
        ref_species = ref_species or sp
        D[key] = cosine_dist_matrix(cen)
    D_phylo, sci = build_phylo_matrix(ref_species)
    res = {}
    for key, *_ in MODELS:
        r, p = mantel_test(D[key], D_phylo, n_perm=9999, seed=42)
        lo, hi = bootstrap_ci(D[key], D_phylo, n_boot=2000, seed=1)
        res[key] = dict(r=r, p=p, lo=lo, hi=hi, D=D[key])
    return ref_species, sci, D_phylo, res


# ── Figure 1: acoustic space (dendrogram + UMAP) ─────────────────────────────
def fig1_acoustic_space():
    import umap
    emb = np.load(ROOT / "mammals/embeddings/clap_embeddings.npy")
    rows = list(csv.DictReader(open(ROOT / "mammals/meta/metadata.csv")))
    by_sp = defaultdict(list)
    for i, r in enumerate(rows):
        by_sp[r["species_label"]].append(i)
    species = sorted(by_sp)
    C = []
    for sp in species:
        c = emb[by_sp[sp]].mean(0)
        C.append(c / np.linalg.norm(c))
    C = np.array(C)

    sci = [SCIENTIFIC.get(s, s.replace("_", " ")) for s in species]
    colors = [GROUP_COLOR[TAXONOMY_GROUP.get(c, "Delfínido")] for c in sci]
    labels = [s.replace("_", " ") for s in species]
    cos = np.clip(1 - C @ C.T, 0, 2); np.fill_diagonal(cos, 0)
    Z = linkage(squareform(cos, checks=False), method="ward")

    fig = plt.figure(figsize=(12, 15), facecolor=DARK)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1], hspace=0.12)

    ax1 = fig.add_subplot(gs[0]); ax1.set_facecolor(DARK)
    dendrogram(Z, labels=labels, ax=ax1, orientation="right",
               color_threshold=0, above_threshold_color=MUTED)
    ax1.set_title("(a) Hierarchical dendrogram (CLAP, Ward · cosine)",
                  color=TEXT, fontsize=13, loc="left")
    for lbl in ax1.get_ymajorticklabels():
        key = lbl.get_text().replace(" ", "_")
        g = TAXONOMY_GROUP.get(SCIENTIFIC.get(key, lbl.get_text()), "Delfínido")
        lbl.set_color(GROUP_COLOR[g]); lbl.set_fontsize(10)
    ax1.tick_params(axis="x", colors=MUTED)
    for sp in ax1.spines.values(): sp.set_visible(False)
    ax1.set_xlabel("Cosine distance", color=MUTED, fontsize=10)

    xy = umap.UMAP(n_neighbors=8, min_dist=0.25, metric="cosine",
                   n_components=2, random_state=42).fit_transform(C)
    ax2 = fig.add_subplot(gs[1]); ax2.set_facecolor(DARK)
    ax2.scatter(xy[:, 0], xy[:, 1], c=colors, s=110, alpha=0.9,
                edgecolors="white", linewidths=1.2, zorder=3)
    # Give the axes some breathing room so labels near the edges do not overflow
    xr = xy[:, 0].max() - xy[:, 0].min()
    yr = xy[:, 1].max() - xy[:, 1].min()
    ax2.set_xlim(xy[:, 0].min() - 0.08 * xr, xy[:, 0].max() + 0.18 * xr)
    ax2.set_ylim(xy[:, 1].min() - 0.10 * yr, xy[:, 1].max() + 0.10 * yr)

    # Use adjustText to place labels without overlapping and keep them inside the axes
    from adjustText import adjust_text
    texts = [ax2.text(xy[i, 0], xy[i, 1], lbl, fontsize=8, color=TEXT, zorder=4)
             for i, lbl in enumerate(labels)]
    adjust_text(
        texts, ax=ax2,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.4, alpha=0.6),
        expand=(1.1, 1.2), force_text=(0.4, 0.6), force_static=(0.3, 0.4),
    )

    ax2.set_title("(b) UMAP projection (n_neighbors = 8, min_dist = 0.25)",
                  color=TEXT, fontsize=13, loc="left")
    ax2.tick_params(colors=MUTED)
    for sp in ax2.spines.values(): sp.set_color(GRID)
    ax2.set_xlabel("UMAP-1", color=MUTED, fontsize=10)
    ax2.set_ylabel("UMAP-2", color=MUTED, fontsize=10)
    ax2.legend(handles=[Patch(color=c, label=GROUP_EN[g]) for g, c in GROUP_COLOR.items()],
               facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=10, loc="best")
    fig.savefig(OUT / "01_acoustic_stacked.png", dpi=145, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print("[fig 1] 01_acoustic_stacked.png")


# ── Figure 2: Mantel r bars ──────────────────────────────────────────────────
def fig2_bars(res):
    fig, ax = plt.subplots(figsize=(9, 6), facecolor=DARK)
    ax.set_facecolor(DARK)
    labs = [f"{lab}\n({dim})" for _, lab, dim, _ in MODELS]
    rs = [res[k]["r"] for k, *_ in MODELS]
    cols = [c for *_, c in MODELS]
    lo = [max(0, res[k]["r"] - res[k]["lo"]) for k, *_ in MODELS]
    hi = [max(0, res[k]["hi"] - res[k]["r"]) for k, *_ in MODELS]
    bars = ax.bar(labs, rs, color=cols, alpha=0.85, width=0.6, zorder=2)
    # Draw errorbars last (high zorder) so their vertical line is not clipped by the bars.
    _, caps, _ = ax.errorbar(labs, rs, yerr=[lo, hi], fmt="none", color="black",
                              capsize=7, lw=1.8, zorder=5)
    for c in caps:
        c.set_zorder(5)
    tops = [res[k]["hi"] for k, *_ in MODELS]
    for b, (k, *_) in zip(bars, MODELS):
        ax.text(b.get_x() + b.get_width() / 2, res[k]["hi"] + 0.015,
                f"r = {res[k]['r']:.3f}\n{_sig(res[k]['p'])}", ha="center", va="bottom",
                color=TEXT, fontsize=11, zorder=6)
    ax.axhline(0, color=MUTED, lw=0.8)
    # Include the lower bound of every CI (MFCC dips below 0, showing the CI
    # crosses zero — the reason it comes out non-significant).
    bottoms = [res[k]["lo"] for k, *_ in MODELS]
    ymin = min(0, min(bottoms))
    ax.set_ylim(ymin - 0.05 if ymin < 0 else 0, max(tops) * 1.18)
    if ymin < 0:
        # Force a -0.1 tick so a reader can immediately locate the CI below zero
        import numpy as _np
        ax.set_yticks(_np.arange(-0.1, max(tops) * 1.18 + 0.05, 0.1))
    ax.set_ylabel("Mantel r  (acoustic vs phylogenetic distance)", color=MUTED, fontsize=11)
    ax.set_title("Phylogenetic signal by representation — marine mammals (32 species)",
                 color=TEXT, fontsize=13)
    ax.tick_params(colors=MUTED, labelsize=10)
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.5, alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "08b_bars.png", dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print("[fig 2] 08b_bars.png")


# ── Figure 3: per-model scatter grid (stacked) ───────────────────────────────
def fig3_scatters(species, sci, D_phylo, res):
    n = len(species); iu = np.triu_indices(n, 1)
    xs = D_phylo[iu]
    cpt = [GROUP_COLOR[TAXONOMY_GROUP.get(sci[i], "Delfínido")] for i in iu[0]]
    xl = np.linspace(xs.min(), xs.max(), 100)
    fig, axes = plt.subplots(4, 1, figsize=(11, 13), facecolor=DARK)
    for ax, (k, lab, dim, c) in zip(axes, MODELS):
        ys = res[k]["D"][iu]
        ax.set_facecolor(DARK); ax.grid(color=GRID, lw=0.5, alpha=0.5)
        for sp in ax.spines.values(): sp.set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=10)
        ax.scatter(xs, ys, c=cpt, s=26, alpha=0.45, linewidths=0, zorder=3)
        ax.plot(xl, np.polyval(np.polyfit(xs, ys, 1), xl), color=c, lw=2.2, ls="--", zorder=4)
        ax.set_title(f"{lab} ({dim}) — r = {res[k]['r']:.3f}, "
                     f"R² = {res[k]['r']**2*100:.1f}%, {_sig(res[k]['p'])}",
                     color=TEXT, fontsize=12)
        ax.set_ylabel("Cosine distance", color=MUTED, fontsize=10)
    axes[-1].set_xlabel("Phylogenetic distance (Myr)", color=MUTED, fontsize=11)
    handles = [Patch(color=col, label=GROUP_EN[g]) for g, col in GROUP_COLOR.items()]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=11,
               facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, bbox_to_anchor=(0.5, 1.015))
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    fig.savefig(OUT / "08a_scatters_stacked.png", dpi=145, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print("[fig 3] 08a_scatters_stacked.png")


# ── Figure 4: partial Mantel + correlation diagram ───────────────────────────
def fig4_partial_mantel():
    path = ROOT / "mammals" / "meta" / "partial_mantel_results.json"
    if not path.exists():
        print(f"[fig 4] SKIP: {path} missing (run partial_mantel.py first)")
        return
    data = json.loads(path.read_text())
    r_simple = data["mantel_simple"]["r"]; p_simple = data["mantel_simple"]["p"]
    r_partial = data["partial_mantel"]["r"]; p_partial = data["partial_mantel"]["p"]
    r_ab = data["bivariate"]["r_clap_phylo"]
    r_ac = data["bivariate"]["r_clap_freq"]
    r_bc = data["bivariate"]["r_phylo_freq"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=DARK)
    fig.suptitle("Partial Mantel: does CLAP capture more than dominant frequency?",
                 color=TEXT, fontsize=12, y=1.02)

    ax = axes[0]; ax.set_facecolor(DARK)
    ax.grid(color=GRID, linewidth=0.5, alpha=0.5, axis="y")
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.tick_params(colors=MUTED)
    labels = ["Simple Mantel\nCLAP vs phylogeny", "Partial Mantel\nCLAP vs phylogeny\n| frequency"]
    rs = [r_simple, r_partial]
    cols = ["#58a6ff", "#3fb950"]
    bars = ax.bar(labels, rs, color=cols, alpha=0.85, width=0.5)
    for bar, r_val, p_val in zip(bars, rs, [p_simple, p_partial]):
        sig = _sig(p_val)
        ax.text(bar.get_x() + bar.get_width() / 2, r_val + 0.01,
                f"r = {r_val:.3f}\np = {p_val:.4f} {sig}",
                ha="center", va="bottom", color=TEXT, fontsize=10,
                path_effects=[pe.withStroke(linewidth=2, foreground=DARK)])
    ax.set_ylim(0, max(rs) * 1.5)
    ax.set_ylabel("Mantel r", color=MUTED)
    ax.set_title("Effect of controlling for dominant frequency", color=TEXT, fontsize=11)

    ax2 = axes[1]; ax2.set_facecolor(DARK); ax2.axis("off")
    ax2.set_xlim(-0.05, 1.05); ax2.set_ylim(-0.05, 1.05); ax2.set_aspect("equal")
    pos = {"CLAP": (0.22, 0.60), "Phylogeny": (0.78, 0.60), "Frequency": (0.50, 0.22)}
    ncol = {"CLAP": "#58a6ff", "Phylogeny": "#3fb950", "Frequency": "#f97316"}
    # Node labels sit outside the small coloured circle: above CLAP/Phylogeny,
    # below Frequency, so nothing is clipped or crossed by an edge.
    node_label_pos = {
        "CLAP":      (0.22, 0.72, "bottom"),
        "Phylogeny": (0.78, 0.72, "bottom"),
        "Frequency": (0.50, 0.10, "top"),
    }
    R = 0.045  # small filled markers; labels are separate

    import numpy as _np
    def edge(a, b, r_val, color, offset_y=0.05):
        x1, y1 = pos[a]; x2, y2 = pos[b]
        dx, dy = x2 - x1, y2 - y1
        d = _np.hypot(dx, dy)
        ux, uy = dx / d, dy / d
        sx, sy = x1 + ux * R, y1 + uy * R
        ex, ey = x2 - ux * R, y2 - uy * R
        ax2.plot([sx, ex], [sy, ey], color=color, lw=2.2, alpha=0.75, zorder=2)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax2.text(mx, my + offset_y, f"r = {r_val:.3f}", ha="center", va="center",
                 color=color, fontsize=10, fontweight="bold", zorder=3,
                 bbox=dict(facecolor=DARK, edgecolor="none", pad=1.0))

    edge("CLAP", "Phylogeny", r_ab, "#58a6ff", offset_y=0.04)
    edge("CLAP", "Frequency", r_ac, "#f97316", offset_y=-0.04)
    edge("Phylogeny", "Frequency", r_bc, "#3fb950", offset_y=-0.04)

    for name, (x, y) in pos.items():
        ax2.add_patch(plt.Circle((x, y), R, color=ncol[name], zorder=4))
        lx, ly, va = node_label_pos[name]
        ax2.text(lx, ly, name, ha="center", va=va, color=ncol[name],
                 fontsize=11, fontweight="bold", zorder=5)

    sig_partial = _sig(p_partial)
    ax2.text(0.5, 0.95,
             f"r partial = {r_partial:.3f}  ({sig_partial})\n"
             f"R² retained = {r_partial**2 / r_simple**2 * 100:.1f}%",
             ha="center", va="center", color=TEXT, fontsize=11, fontweight="bold")
    ax2.set_title("Correlation diagram", color=TEXT, fontsize=11)

    fig.tight_layout()
    fig.savefig(OUT / "11_partial_mantel.png", dpi=145, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print("[fig 4] 11_partial_mantel.png")


# ── Figure 5: bird bars + cross-taxon ────────────────────────────────────────
def fig5_crosstaxon():
    import figure_birds as fb   # birds/figure_birds.py
    Dm, Dp = fb.bird_matrices()
    res = {}
    for key, lab, col in fb.MODELS:
        r, p = mantel_test(Dm[key], Dp, n_perm=9999, seed=42)
        lo, hi = fb.boot_ci(Dm[key], Dp)
        res[key] = dict(r=r, p=p, lo=lo, hi=hi, lab=lab, col=col)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 12), facecolor=DARK)

    ax1.set_facecolor(DARK)
    labs = [res[k]["lab"] for k, *_ in fb.MODELS]
    rs = [res[k]["r"] for k, *_ in fb.MODELS]
    cols = [res[k]["col"] for k, *_ in fb.MODELS]
    lo = [max(0, res[k]["r"] - res[k]["lo"]) for k, *_ in fb.MODELS]
    hi = [max(0, res[k]["hi"] - res[k]["r"]) for k, *_ in fb.MODELS]
    bars = ax1.bar(labs, rs, color=cols, alpha=0.85, width=0.6, zorder=2)
    _, caps5, _ = ax1.errorbar(labs, rs, yerr=[lo, hi], fmt="none", color="black",
                                capsize=7, lw=1.8, zorder=5)
    for c in caps5: c.set_zorder(5)
    tops = [res[k]["hi"] for k, *_ in fb.MODELS]
    for b, (k, *_ ) in zip(bars, fb.MODELS):
        ax1.text(b.get_x() + b.get_width() / 2, res[k]["hi"] + 0.02,
                 f"{res[k]['r']:.2f}\n{_sig(res[k]['p'])}", ha="center", va="bottom",
                 color=TEXT, fontsize=11, zorder=6)
    bottoms1 = [res[k]["lo"] for k, *_ in fb.MODELS]
    ax1.set_ylim(min(0, min(bottoms1)) - 0.03, max(tops) * 1.18)
    ax1.axhline(0, color=MUTED, lw=0.8)
    ax1.set_ylabel("Mantel r (birds, 20 species)", color=MUTED, fontsize=11)
    ax1.set_title("(a) Phylogenetic signal by representation — birds",
                  color=TEXT, fontsize=13, loc="left")
    ax1.tick_params(colors=MUTED, labelsize=10)
    for sp in ax1.spines.values(): sp.set_color(GRID)
    ax1.grid(axis="y", color=GRID, lw=0.5, alpha=0.5)

    ax2.set_facecolor(DARK)
    shared = ["mfcc", "ast", "clap", "beats_bio"]
    x = np.arange(len(shared)); w = 0.38
    ax2.bar(x - w / 2, [MAMMAL_R[k] for k in shared], w,
            label="Marine mammals (32 sp)", color="#58a6ff", alpha=0.85, zorder=3)
    ax2.bar(x + w / 2, [res[k]["r"] for k in shared], w,
            label="Birds (20 sp)", color="#3fb950", alpha=0.85, zorder=3)
    ax2.bar([len(shared)], [res["birdnet"]["r"]], w, color="#e3b341", alpha=0.85, zorder=3,
            label="BirdNET — birds only (classifier)")
    ax2.set_xticks(list(x) + [len(shared)])
    ax2.set_xticklabels(["MFCC", "AST", "CLAP", "BEATs-bio", "BirdNET"],
                        color=MUTED, fontsize=10)
    ax2.set_ylabel("Mantel r", color=MUTED, fontsize=11)
    ax2.set_title("(b) Cross-taxon: domain-specific pretraining does not improve the signal",
                  color=TEXT, fontsize=13, loc="left")
    ax2.tick_params(colors=MUTED, labelsize=10)
    for sp in ax2.spines.values(): sp.set_color(GRID)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "12_crosstaxon_stacked.png", dpi=145, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print("[fig 5] 12_crosstaxon_stacked.png")


if __name__ == "__main__":
    fig1_acoustic_space()
    species, sci, D_phylo, res = _compute_marine()
    fig2_bars(res)
    fig3_scatters(species, sci, D_phylo, res)
    fig4_partial_mantel()
    fig5_crosstaxon()
    print(f"\n[preprint_figs] all 5 figures written to {OUT}/")
