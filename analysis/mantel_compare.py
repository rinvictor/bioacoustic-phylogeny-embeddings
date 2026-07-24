"""
Comparación de tests de Mantel: CLAP vs AST vs MFCC vs filogenia.

CLAP  — embeddings contrastivos audio-texto, 512d (laion/clap-htsat-unfused)
AST   — Audio Spectrogram Transformer, 768d (MIT/ast-finetuned-audioset-10-10-0.4593)
MFCC  — características clásicas manuales, 105d (librosa)

Pregunta: ¿capturan los modelos fundacionales estructura filogenética más allá de los MFCC?
"""

import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from pathlib import Path
from collections import defaultdict

import sys
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "mammals"))
from mantel_test import (
    SCIENTIFIC, TAXONOMY_GROUP, GROUP_COLOR,
    divergence_time, mantel_test, pearson_upper
)

BASE = ROOT / "mammals"
FIGS = BASE / "figures"
FIGS.mkdir(exist_ok=True)

DARK  = "#0d1117"
PANEL = "#161b22"
GRID  = "#21262d"
TEXT  = "#e6edf3"
MUTED = "#8b949e"

MODELS = [
    {"key": "clap",      "label": "CLAP",       "dims": "512d", "color": "#58a6ff",
     "path": "embeddings/clap_embeddings.npy"},
    {"key": "ast",       "label": "AST",        "dims": "768d", "color": "#3fb950",
     "path": "embeddings/ast_embeddings.npy"},
    {"key": "beats_bio", "label": "BEATs-bio",  "dims": "768d", "color": "#a78bfa",
     "path": "embeddings/beats_bio_embeddings.npy"},
    {"key": "mfcc",      "label": "MFCC",       "dims": "105d", "color": "#f97316",
     "path": "embeddings/mfcc_embeddings.npy"},
]


# ── Carga y cálculo ──────────────────────────────────────────────────────────

def load_centroids(emb_path):
    emb  = np.load(BASE / emb_path)
    rows = list(csv.DictReader(open(BASE / "meta/metadata.csv")))
    by_sp = defaultdict(list)
    for i, r in enumerate(rows):
        by_sp[r["species_label"]].append(i)
    species, centroids, n_clips = [], [], []
    for sp in sorted(by_sp):
        idxs = by_sp[sp]
        c = emb[idxs].mean(0)
        norm = np.linalg.norm(c)
        if norm > 0:
            c /= norm
        species.append(sp)
        centroids.append(c)
        n_clips.append(len(idxs))
    return species, np.array(centroids), np.array(n_clips)


def cosine_dist_matrix(centroids):
    sim = centroids @ centroids.T
    return np.clip(1 - sim, 0, 2)


def build_phylo_matrix(species):
    sci_names = [SCIENTIFIC.get(s, s.replace("_", " ")) for s in species]
    n = len(species)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            t = divergence_time(sci_names[i], sci_names[j])
            D[i, j] = t
            D[j, i] = t
    return D, sci_names


def bootstrap_ci(D_acoustic, D_phylo, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = D_acoustic.shape[0]
    rs = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        Da = D_acoustic[np.ix_(idx, idx)]
        Dp = D_phylo[np.ix_(idx, idx)]
        try:
            r = pearson_upper(Da, Dp)
            if np.isfinite(r):
                rs.append(r)
        except Exception:
            pass
    rs = np.array(rs)
    return float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


# ── Figuras ──────────────────────────────────────────────────────────────────

def fig_three_models(species, sci_names, n_clips,
                     model_results, D_phylo):
    """
    4 paneles: scatter por modelo (3) + barras de comparación con CI (1).
    """

    def pair_color(i):
        g = TAXONOMY_GROUP.get(sci_names[i], "Delfínido")
        return GROUP_COLOR[g]

    n = len(species)
    xs, colors = [], []
    for i in range(n):
        for j in range(i + 1, n):
            xs.append(D_phylo[i, j])
            colors.append(pair_color(i))
    xs = np.array(xs)
    xl = np.linspace(xs.min(), xs.max(), 200)

    active = [m for m in model_results if m.get("D") is not None]
    n_scatter = len(active)

    fig = plt.figure(figsize=(6 * (n_scatter + 1), 5), facecolor=DARK)
    gs  = fig.add_gridspec(1, n_scatter + 1, wspace=0.38)
    legend_grp = [Patch(color=c, label=g) for g, c in GROUP_COLOR.items()]

    for col, m in enumerate(active):
        ys = np.array([m["D"][i, j] for i in range(n) for j in range(i+1, n)])
        ax = fig.add_subplot(gs[col])
        ax.set_facecolor(DARK)
        ax.grid(color=GRID, linewidth=0.5, alpha=0.5)
        for sp in ax.spines.values(): sp.set_color(GRID)
        ax.tick_params(colors=MUTED)

        ax.scatter(xs, ys, c=colors, s=16, alpha=0.35, linewidths=0, zorder=3)
        coeff = np.polyfit(xs, ys, 1)
        ax.plot(xl, np.polyval(coeff, xl), color=m["color"], linewidth=1.8,
                linestyle="--", zorder=4)

        sig = "***" if m["p"] < 0.001 else ("**" if m["p"] < 0.01 else ("*" if m["p"] < 0.05 else "ns"))
        ax.set_xlabel("Distancia filogenética (MYA)", color=MUTED, fontsize=9)
        ax.set_ylabel("Distancia coseno (L2-norm)", color=MUTED, fontsize=9)
        ax.set_title(
            f"{m['label']} ({m['dims']})\n"
            f"r={m['r']:.3f}  R²={m['r']**2*100:.1f}%  p={m['p']:.4f} {sig}",
            color=TEXT, fontsize=10)
        ax.legend(handles=legend_grp, fontsize=7, facecolor=PANEL,
                  edgecolor=GRID, labelcolor=TEXT, loc="upper left")

    # Panel de barras
    ax_bar = fig.add_subplot(gs[n_scatter])
    ax_bar.set_facecolor(DARK)
    ax_bar.grid(color=GRID, linewidth=0.5, alpha=0.5, axis="y")
    for sp in ax_bar.spines.values(): sp.set_color(GRID)
    ax_bar.tick_params(colors=MUTED)

    tick_labels = [f"{m['label']}\n({m['dims']})" for m in active]
    rs    = [m["r"]       for m in active]
    cols  = [m["color"]   for m in active]
    ci_lo = [m["r"] - m["ci"][0] for m in active]
    ci_hi = [m["ci"][1] - m["r"] for m in active]

    bars = ax_bar.bar(tick_labels, rs, color=cols, alpha=0.75, width=0.55, zorder=3)
    ax_bar.errorbar(tick_labels, rs,
                    yerr=[ci_lo, ci_hi],
                    fmt="none", color=TEXT, capsize=6, linewidth=1.5, zorder=4)

    for bar, m in zip(bars, active):
        sig = "***" if m["p"] < 0.001 else ("**" if m["p"] < 0.01 else ("*" if m["p"] < 0.05 else "ns"))
        ax_bar.text(bar.get_x() + bar.get_width()/2, m["r"] + 0.005,
                    f"r={m['r']:.3f}\nR²={m['r']**2*100:.1f}%\n{sig}",
                    ha="center", va="bottom", color=TEXT, fontsize=9,
                    path_effects=[pe.withStroke(linewidth=2, foreground=DARK)])

    ax_bar.set_ylim(0, max(rs) * 1.6)
    ax_bar.set_ylabel("Coeficiente r de Mantel", color=MUTED, fontsize=9)
    ax_bar.set_title("Comparación de modelos\n(95% CI bootstrap, 2 000 iter.)",
                     color=TEXT, fontsize=10)

    fig.suptitle(
        "¿Capturan los modelos fundacionales de audio estructura filogenética "
        "más allá de los descriptores clásicos?",
        color=TEXT, fontsize=12, y=1.02)

    fig.tight_layout()
    out = FIGS / "08_model_comparison.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
    plt.close(fig)
    print("  [ok] 08_model_comparison.png")


def fig_scatter_n_weighted(species, sci_names, n_clips, model_results, D_phylo):
    """Scatter con tamaño de punto = mínimo de muestras en el par."""
    n = len(species)
    xs, sizes = [], []
    for i in range(n):
        for j in range(i + 1, n):
            xs.append(D_phylo[i, j])
            sizes.append(min(n_clips[i], n_clips[j]))
    xs    = np.array(xs)
    sizes = np.array(sizes, dtype=float)
    s_viz = np.clip(sizes / sizes.max() * 80, 4, 80)
    xl    = np.linspace(xs.min(), xs.max(), 200)

    active = [m for m in model_results if m.get("D") is not None]
    fig, axes = plt.subplots(1, len(active), figsize=(7 * len(active), 6), facecolor=DARK)
    if len(active) == 1:
        axes = [axes]
    fig.suptitle("Distancias acústicas vs filogenéticas — tamaño = mín(n_clips del par)",
                 color=TEXT, fontsize=11, y=1.01)

    for ax, m in zip(axes, active):
        ys = np.array([m["D"][i, j] for i in range(n) for j in range(i+1, n)])
        low_n = sizes < 15
        ax.set_facecolor(DARK)
        ax.grid(color=GRID, linewidth=0.5, alpha=0.5)
        for sp in ax.spines.values(): sp.set_color(GRID)
        ax.tick_params(colors=MUTED)

        ax.scatter(xs[~low_n], ys[~low_n], s=s_viz[~low_n],
                   color=m["color"], alpha=0.45, linewidths=0, zorder=3,
                   label="n ≥ 15")
        ax.scatter(xs[low_n], ys[low_n], s=s_viz[low_n],
                   color="#ff6b6b", alpha=0.8, linewidths=0.8,
                   edgecolors="#ff0000", zorder=4,
                   label="n < 15 (centroide poco fiable)")

        coeff = np.polyfit(xs, ys, 1)
        ax.plot(xl, np.polyval(coeff, xl), color=m["color"],
                linewidth=1.5, linestyle="--", alpha=0.8, zorder=5)
        ax.set_xlabel("Distancia filogenética (MYA)", color=MUTED, fontsize=9)
        ax.set_ylabel("Distancia coseno", color=MUTED, fontsize=9)
        ax.set_title(f"{m['label']} ({m['dims']})", color=TEXT, fontsize=11)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)

    fig.tight_layout()
    out = FIGS / "09_scatter_n_weighted.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
    plt.close(fig)
    print("  [ok] 09_scatter_n_weighted.png")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    # Detectar qué modelos están disponibles
    available = [m for m in MODELS if (BASE / m["path"]).exists()]
    missing   = [m for m in MODELS if not (BASE / m["path"]).exists()]
    if missing:
        print(f"[compare] AVISO — embeddings no disponibles: "
              f"{[m['key'] for m in missing]}")
        print(f"          Ejecuta embed.py / embed_ast.py para generarlos.")

    if not available:
        print("[compare] No hay embeddings disponibles. Abortando.")
        return

    # Cargar embeddings
    print(f"[compare] Cargando {len(available)} modelos: "
          f"{[m['key'] for m in available]}")
    model_data = {}
    for m in available:
        sp, c, nc = load_centroids(m["path"])
        model_data[m["key"]] = (sp, c, nc)
        print(f"  {m['key']}: {len(sp)} especies, dims={c.shape[1]}")

    # Verificar que las especies coinciden en todos los modelos
    ref_species = None
    for key, (sp, _, _) in model_data.items():
        if ref_species is None:
            ref_species = sp
        else:
            assert sp == ref_species, f"Las especies de {key} no coinciden"
    species = ref_species
    n_clips = model_data[available[0]["key"]][2]

    # Matrices de distancia
    D_matrices = {}
    for m in available:
        _, centroids, _ = model_data[m["key"]]
        D_matrices[m["key"]] = cosine_dist_matrix(centroids)

    D_phylo, sci_names = build_phylo_matrix(species)
    print(f"\n  Filogenia: {D_phylo[D_phylo>0].min():.1f} – {D_phylo.max():.1f} MYA")

    # Tests de Mantel
    print(f"\n[compare] Tests de Mantel (9 999 permutaciones cada uno)...")
    model_results = []
    for m in available:
        D = D_matrices[m["key"]]
        r, p = mantel_test(D, D_phylo, n_perm=9999, seed=42)
        ci   = bootstrap_ci(D, D_phylo, n_boot=2000, seed=1)
        print(f"  {m['label']:<6}  r={r:.4f}  p={p:.4f}  R²={r**2*100:.1f}%"
              f"  95%CI=[{ci[0]:.3f}, {ci[1]:.3f}]")
        model_results.append({**m, "r": r, "p": p, "ci": ci,
                               "r2_pct": r**2*100, "D": D})

    # Figuras
    print("\n[compare] Generando figuras...")
    fig_three_models(species, sci_names, n_clips, model_results, D_phylo)
    fig_scatter_n_weighted(species, sci_names, n_clips, model_results, D_phylo)

    # Guardar JSON (sin la matriz D para no inflar el archivo)
    out_data = {
        m["key"]: {
            "r": m["r"], "p_value": m["p"],
            "r2_pct": m["r2_pct"],
            "ci_95": list(m["ci"]),
            "model_id": m.get("path", ""),
            "dims": m["dims"],
        }
        for m in model_results
    }

    # Añadir metadatos globales
    keys = [m["key"] for m in model_results]
    if "clap" in keys and "mfcc" in keys:
        rc = out_data["clap"]["r"]
        rm = out_data["mfcc"]["r"]
        out_data["clap_vs_mfcc_delta_r"] = rc - rm
    if "ast" in keys and "mfcc" in keys:
        ra = out_data["ast"]["r"]
        rm = out_data["mfcc"]["r"]
        out_data["ast_vs_mfcc_delta_r"] = ra - rm
    if "clap" in keys and "ast" in keys:
        rc = out_data["clap"]["r"]
        ra = out_data["ast"]["r"]
        out_data["clap_vs_ast_delta_r"] = rc - ra

    out = BASE / "meta" / "mantel_comparison.json"
    out.write_text(json.dumps(out_data, indent=2, ensure_ascii=False))
    print(f"\n[compare] Resultados → {out}")

    print(f"\n{'='*65}")
    for m in model_results:
        sig = "***" if m["p"] < 0.001 else ("*" if m["p"] < 0.05 else " ns")
        print(f"  {m['label']:<6} ({m['dims']})  "
              f"r={m['r']:.4f}  R²={m['r2_pct']:.1f}%  "
              f"CI=[{m['ci'][0]:.3f},{m['ci'][1]:.3f}]  {sig}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
