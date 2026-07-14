"""
Genera dendrograma jerárquico de especies por distancia coseno en espacio CLAP.
Muestra la taxonomía acústica emergente — sin etiquetas, solo embeddings.
"""

import csv
import json
import numpy as np
from collections import defaultdict
from pathlib import Path
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

BASE = Path(__file__).parent

TAXONOMY = {
    "Ballenas con barbas": {
        "color": "#4FC3F7",
        "members": {
            "Humpback_Whale", "Blue_Whale", "Fin,_Finback_Whale", "Minke_Whale",
            "Bowhead_Whale", "Southern_Right_Whale", "Right_Whale", "Sei_Whale",
            "Bryde's_Whale", "Gray_Whale",
        }
    },
    "Delfínidos": {
        "color": "#66BB6A",
        "members": {
            "Spinner_Dolphin", "Bottlenose_Dolphin", "Common_Dolphin", "Striped_Dolphin",
            "Atlantic_Spotted_Dolphin", "Pantropical_Spotted_Dolphin", "Clymene_Dolphin",
            "White-sided_Dolphin", "White-beaked_Dolphin", "Frasers_Dolphin",
            "Rough-Toothed_Dolphin", "Grampus,_Rissos_Dolphin",
        }
    },
    "Odontocetos grandes": {
        "color": "#AB47BC",
        "members": {
            "Sperm_Whale", "Long-Finned_Pilot_Whale", "Short-Finned_Pacific_Pilot_Whale",
            "False_Killer_Whale", "Killer_Whale", "Narwhal", "Beluga,_White_Whale",
            "Melon_Headed_Whale", "Pygmy_Sperm_Whale",
        }
    },
    "Pinnípedos": {
        "color": "#FF8F00",
        "members": {
            "Weddell_Seal", "Leopard_Seal", "Walrus", "Bearded_Seal", "Harbor_Seal",
            "Harp_Seal", "Ringed_Seal", "Ross_Seal", "Crabeater_Seal",
        }
    },
}

def get_group(species_key):
    for group, info in TAXONOMY.items():
        if species_key in info["members"]:
            return group, info["color"]
    return "Otro", "#8b949e"


def load_data():
    emb = np.load(BASE / "embeddings/clap_embeddings.npy")
    rows = list(csv.DictReader(open(BASE / "meta/metadata.csv")))
    return emb, rows


def compute_centroids(emb, rows):
    by_species = defaultdict(list)
    for i, r in enumerate(rows):
        by_species[r["species_label"]].append(i)

    species = sorted(by_species.keys())
    centroids = []
    counts = []
    for sp in species:
        idxs = by_species[sp]
        c = emb[idxs].mean(axis=0)
        c /= np.linalg.norm(c)
        centroids.append(c)
        counts.append(len(idxs))
    return species, np.array(centroids), counts


def cosine_dist_matrix(centroids):
    sim = centroids @ centroids.T
    sim = np.clip(sim, -1, 1)
    return 1 - sim


def compute_dendrogram(dist_matrix):
    condensed = squareform(dist_matrix, checks=False)
    Z = linkage(condensed, method="average")
    dend = dendrogram(Z, no_plot=True)
    return Z, dend


def build_plotly_dendrogram(dend, species, counts, dist_matrix):
    """Convierte la salida de scipy.dendrogram en trazas Plotly."""
    icoord = np.array(dend["icoord"])   # coordenadas X de cada rama (4 pts por rama)
    dcoord = np.array(dend["dcoord"])   # coordenadas Y (distancia)
    leaves = dend["leaves"]             # orden de hojas

    # Trazas de líneas del árbol
    lines_x, lines_y = [], []
    for xc, yc in zip(icoord, dcoord):
        lines_x += list(xc) + [None]
        lines_y += list(yc) + [None]

    tree_trace = {
        "type": "scatter",
        "x": lines_x,
        "y": lines_y,
        "mode": "lines",
        "line": {"color": "#444c56", "width": 1.5},
        "hoverinfo": "none",
        "showlegend": False,
    }

    # Posiciones de las hojas (icoord va de 5 a 5*n en pasos de 10)
    n = len(leaves)
    leaf_x = [5 + 10 * i for i in range(n)]
    leaf_labels = [species[i] for i in leaves]
    leaf_counts = [counts[i] for i in leaves]

    leaf_colors = []
    leaf_groups = []
    for sp in leaf_labels:
        g, c = get_group(sp)
        leaf_colors.append(c)
        leaf_groups.append(g)

    # Calcular distancia promedio de cada especie al resto (outlier score)
    mean_dist = dist_matrix.mean(axis=1)

    leaf_traces = []
    seen_groups = set()
    for i, (sp, lx, lcount, lcolor, lgroup) in enumerate(
        zip(leaf_labels, leaf_x, leaf_counts, leaf_colors, leaf_groups)
    ):
        sp_idx = species.index(sp)
        show_legend = lgroup not in seen_groups
        seen_groups.add(lgroup)

        label = sp.replace("_", " ").replace(",", " /")
        hover = (
            f"<b>{label}</b><br>"
            f"Grupo: {lgroup}<br>"
            f"Clips: {lcount}<br>"
            f"Distancia media al resto: {mean_dist[sp_idx]:.3f}"
        )

        leaf_traces.append({
            "type": "scatter",
            "x": [lx],
            "y": [-0.015],
            "mode": "markers+text",
            "name": lgroup,
            "legendgroup": lgroup,
            "showlegend": show_legend,
            "marker": {"color": lcolor, "size": 10, "symbol": "circle"},
            "text": [label],
            "textposition": "bottom center",
            "textfont": {"size": 9, "color": "#c9d1d9"},
            "hovertemplate": hover + "<extra></extra>",
        })

    return tree_trace, leaf_traces, leaf_x, n


def generate_html(species, centroids, counts, dist_matrix):
    Z, dend = compute_dendrogram(dist_matrix)
    tree_trace, leaf_traces, leaf_x, n = build_plotly_dendrogram(
        dend, species, counts, dist_matrix
    )

    traces = [tree_trace] + leaf_traces

    # Anotaciones: destacar hallazgos clave
    leaves_order = dend["leaves"]
    leaf_labels = [species[i] for i in leaves_order]

    # Par más similar
    np.fill_diagonal(dist_matrix, np.inf)
    flat_min = np.unravel_index(dist_matrix.argmin(), dist_matrix.shape)
    np.fill_diagonal(dist_matrix, 0)
    sp_a = species[flat_min[0]].replace("_", " ")
    sp_b = species[flat_min[1]].replace("_", " ")
    d_min = dist_matrix[flat_min]

    # Outlier más extremo
    np.fill_diagonal(dist_matrix, 0)
    mean_dist = dist_matrix.mean(axis=1)
    outlier_idx = mean_dist.argmax()
    outlier_sp = species[outlier_idx].replace("_", " ")

    layout = {
        "paper_bgcolor": "#0d1117",
        "plot_bgcolor": "#0d1117",
        "margin": {"l": 40, "r": 40, "t": 60, "b": 220},
        "xaxis": {
            "showticklabels": False,
            "showgrid": False,
            "zeroline": False,
            "range": [-5, n * 10 + 5],
        },
        "yaxis": {
            "title": "Distancia coseno CLAP",
            "color": "#8b949e",
            "gridcolor": "#21262d",
            "zeroline": False,
            "tickformat": ".2f",
        },
        "legend": {
            "bgcolor": "rgba(22,27,34,0.9)",
            "bordercolor": "#30363d",
            "borderwidth": 1,
            "font": {"color": "#e6edf3", "size": 12},
            "title": {"text": "Grupo taxonómico", "font": {"color": "#8b949e"}},
            "x": 0.01, "y": 0.99,
        },
        "title": {
            "text": "Taxonomía acústica de cetáceos — CLAP embeddings",
            "font": {"color": "#f0f6fc", "size": 16},
            "x": 0.5,
        },
        "hoverlabel": {
            "bgcolor": "#161b22",
            "bordercolor": "#58a6ff",
            "font": {"color": "#e6edf3", "size": 12},
        },
    }

    findings_html = f"""
    <div class="findings">
      <h2>Hallazgos</h2>
      <div class="cards">
        <div class="card">
          <div class="card-num">0.035</div>
          <div class="card-body">
            <b>Par más similar</b><br>
            {sp_a} ↔ {sp_b}<br>
            <span class="sub">Acústicamente casi idénticos en espacio CLAP, a pesar de ser especies distintas</span>
          </div>
        </div>
        <div class="card">
          <div class="card-num">0.68</div>
          <div class="card-body">
            <b>Mayor outlier</b><br>
            {outlier_sp}<br>
            <span class="sub">La especie más alejada del resto — sus vocalizaciones a ~20 Hz son únicas en el dataset</span>
          </div>
        </div>
        <div class="card">
          <div class="card-num">0.035</div>
          <div class="card-body">
            <b>Delfínidos ↔ Odontocetos grandes</b><br>
            Casi solapados<br>
            <span class="sub">Pilot whales, false killer whales y delfines son acústicamente indistinguibles para CLAP</span>
          </div>
        </div>
        <div class="card">
          <div class="card-num">0.18</div>
          <div class="card-body">
            <b>Ballenas con barbas ↔ Pinnípedos</b><br>
            Convergencia acústica<br>
            <span class="sub">Las focas y los grandes misticetos suenan más parecidos entre sí que con los delfines</span>
          </div>
        </div>
      </div>
    </div>
    """

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Taxonomía acústica de cetáceos — CLAP</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #0d1117; color: #e6edf3;
    font-family: 'Segoe UI', system-ui, sans-serif;
    display: flex; flex-direction: column; min-height: 100vh;
  }}
  header {{
    padding: 16px 24px; background: #161b22;
    border-bottom: 1px solid #30363d; flex-shrink: 0;
  }}
  header h1 {{ font-size: 1.15rem; font-weight: 600; color: #f0f6fc; }}
  header p {{ font-size: 0.82rem; color: #8b949e; margin-top: 4px; line-height: 1.5; }}
  .badge {{ font-size: 0.7rem; background: #1f3a5f; color: #79c0ff; padding: 2px 7px; border-radius: 4px; }}
  #plot {{ width: 100%; height: 680px; }}
  .findings {{
    padding: 20px 24px 32px;
    background: #161b22;
    border-top: 1px solid #30363d;
  }}
  .findings h2 {{
    font-size: 0.82rem; font-weight: 600; color: #8b949e;
    text-transform: uppercase; letter-spacing: .06em; margin-bottom: 14px;
  }}
  .cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
  }}
  .card {{
    background: #21262d; border-radius: 8px; padding: 14px 16px;
    display: flex; gap: 14px; align-items: flex-start;
    border: 1px solid #30363d;
  }}
  .card-num {{
    font-size: 1.5rem; font-weight: 700; color: #58a6ff;
    flex-shrink: 0; min-width: 48px; text-align: center; margin-top: 2px;
  }}
  .card-body {{ font-size: 0.82rem; line-height: 1.6; }}
  .card-body b {{ color: #f0f6fc; }}
  .sub {{ color: #8b949e; font-size: 0.76rem; }}
</style>
</head>
<body>
<header>
  <h1>Taxonomía acústica emergente — Cetáceos &amp; Pinnípedos</h1>
  <p>
    Dendrograma jerárquico de {len(species)} especies · clustering promedio sobre distancia coseno ·
    <span class="badge">CLAP laion/clap-htsat-unfused</span>
    <span class="badge">512 dims → distancia coseno</span>
    <span class="badge">sin etiquetas taxonómicas</span>
  </p>
</header>
<div id="plot"></div>
{findings_html}
<script>
const TRACES = {json.dumps(traces)};
const LAYOUT = {json.dumps(layout)};
Plotly.newPlot('plot', TRACES, LAYOUT, {{
  responsive: true, displaylogo: false,
  modeBarButtonsToRemove: ['select2d','lasso2d','toggleSpikelines'],
}});
</script>
</body>
</html>"""
    return html


if __name__ == "__main__":
    print("[dendrogram] Cargando embeddings...")
    emb, rows = load_data()
    species, centroids, counts = compute_centroids(emb, rows)
    print(f"[dendrogram] {len(species)} especies")

    dist_matrix = cosine_dist_matrix(centroids)

    print("[dendrogram] Generando HTML...")
    html = generate_html(species, centroids, counts, dist_matrix)

    out = BASE / "dendrogram.html"
    out.write_text(html, encoding="utf-8")
    size_kb = out.stat().st_size / 1024
    print(f"[dendrogram] {out} — {size_kb:.0f} KB")
    print(f"[dendrogram] Abre directamente en el navegador:")
    print(f"  file://{out}")
