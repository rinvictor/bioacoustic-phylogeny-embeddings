"""
Genera index_lite.html: misma visualización pero sin audio embebido en base64.
Referencia los wavs por ruta relativa → funciona abriendo desde /datos/ballenas/
o con: python3 -m http.server 8080 (y abrir localhost:8080/index_lite.html)

También muestrea max_per_species clips por especie para mayor legibilidad.
"""

import csv
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
import random

BASE = Path(__file__).parent
META_DIR = BASE / "meta"

MAX_PER_SPECIES = 30

SPECIES_COLORS = [
    "#4FC3F7","#1565C0","#E53935","#7B1FA2","#43A047",
    "#FF7043","#FDD835","#00BCD4","#AB47BC","#66BB6A",
    "#EF5350","#29B6F6","#FFCA28","#EC407A","#26A69A",
    "#FF8F00","#5C6BC0","#D81B60","#00897B","#8D6E63",
    "#546E7A","#F48FB1","#80CBC4","#CE93D8","#A5D6A7",
    "#FFCC02","#80DEEA","#BCAAA4","#B0BEC5","#FFAB91",
    "#DCE775","#80CBC4",
]


def load_data():
    with open(META_DIR / "metadata.csv") as f:
        rows = list(csv.DictReader(f))
    coords = np.load(str(META_DIR / "umap_coords.npy"))
    return rows, coords


def sample_rows(rows, coords):
    by_species = defaultdict(list)
    for i, row in enumerate(rows):
        by_species[row["species_label"]].append(i)

    rng = random.Random(42)
    keep = []
    for indices in by_species.values():
        sampled = rng.sample(indices, min(MAX_PER_SPECIES, len(indices)))
        keep.extend(sampled)

    keep_set = set(keep)
    rows_s = [rows[i] for i in range(len(rows)) if i in keep_set]
    coords_s = coords[keep]
    return rows_s, coords_s


def build_traces(rows, coords):
    species_list = list(dict.fromkeys(r["species_label"] for r in rows))
    traces = []
    for i, sp in enumerate(species_list):
        mask = [r["species_label"] == sp for r in rows]
        x = [float(coords[j, 0]) for j, m in enumerate(mask) if m]
        y = [float(coords[j, 1]) for j, m in enumerate(mask) if m]
        files = [rows[j]["file"] for j, m in enumerate(mask) if m]
        durations = [rows[j]["duration_s"] for j, m in enumerate(mask) if m]

        hover = [
            f"<b>{sp.replace('_', ' ')}</b><br>Duración: {durations[k]}s<br><i>Click para reproducir</i>"
            for k in range(len(x))
        ]

        traces.append({
            "type": "scatter",
            "mode": "markers",
            "name": sp.replace("_", " "),
            "x": x, "y": y,
            "text": hover,
            "hovertemplate": "%{text}<extra></extra>",
            "customdata": files,
            "marker": {
                "color": SPECIES_COLORS[i % len(SPECIES_COLORS)],
                "size": 8, "opacity": 0.85,
                "line": {"width": 1, "color": "rgba(255,255,255,0.2)"},
            },
        })
    return traces, species_list


def build_table(rows):
    from collections import Counter
    counts = Counter(r["species_label"] for r in rows)
    html = ""
    for sp, n in sorted(counts.items(), key=lambda x: -x[1]):
        html += f"<tr><td>{sp.replace('_',' ')}</td><td>{n}</td></tr>\n"
    return html


def generate(rows, coords):
    rows_s, coords_s = sample_rows(rows, coords)
    traces, _ = build_traces(rows_s, coords_s)
    table = build_table(rows_s)
    method = (BASE / "embeddings" / "method.txt").read_text().strip()
    method_label = "CLAP" if method == "clap" else "MFCC (librosa)"
    n = len(rows_s)
    n_sp = len(set(r["species_label"] for r in rows_s))

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Vocalizaciones de cetáceos — Embeddings reales</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{background:#0d1117;color:#e6edf3;font-family:'Segoe UI',system-ui,sans-serif;display:flex;flex-direction:column;height:100vh;overflow:hidden}}
  header{{padding:12px 20px;background:#161b22;border-bottom:1px solid #30363d;display:flex;align-items:baseline;gap:16px;flex-shrink:0}}
  header h1{{font-size:1.1rem;font-weight:600;color:#f0f6fc}}
  header p{{font-size:0.8rem;color:#8b949e}}
  .main{{display:flex;flex:1;overflow:hidden}}
  #plot{{flex:1}}
  aside{{width:270px;background:#161b22;border-left:1px solid #30363d;display:flex;flex-direction:column;overflow-y:auto;padding:16px;gap:14px}}
  aside h2{{font-size:0.8rem;font-weight:600;color:#8b949e;text-transform:uppercase;letter-spacing:.05em}}
  .stats{{display:flex;gap:10px}}
  .stat{{background:#21262d;border-radius:6px;padding:8px 10px;flex:1;text-align:center}}
  .stat .num{{font-size:1.3rem;font-weight:700;color:#58a6ff}}
  .stat .lbl{{font-size:0.68rem;color:#8b949e;margin-top:2px}}
  table{{width:100%;border-collapse:collapse;font-size:0.78rem}}
  td{{padding:4px 2px;border-bottom:1px solid #21262d}}
  td:last-child{{text-align:right;color:#8b949e}}
  #player-box{{background:#21262d;border-radius:8px;padding:12px;display:none;flex-direction:column;gap:8px}}
  #player-box.visible{{display:flex}}
  #player-label{{font-size:0.72rem;color:#8b949e;line-height:1.4;word-break:break-all}}
  audio{{width:100%;border-radius:4px}}
  .badge{{font-size:0.7rem;background:#1f3a5f;color:#79c0ff;padding:2px 7px;border-radius:4px}}
  .note{{font-size:0.7rem;color:#6e7681;line-height:1.5}}
  .server-hint{{font-size:0.68rem;color:#f0883e;background:#2d1a00;border-radius:4px;padding:6px 8px;line-height:1.5}}
</style>
</head>
<body>
<header>
  <h1>Vocalizaciones de cetáceos — Watkins Database</h1>
  <p>{n} clips · {n_sp} especies · <span class="badge">{method_label}</span> · <span class="badge">datos reales</span></p>
</header>
<div class="main">
<div id="plot"></div>
<aside>
  <div>
    <h2>Estadísticas</h2>
    <div class="stats">
      <div class="stat"><div class="num">{n}</div><div class="lbl">clips</div></div>
      <div class="stat"><div class="num">{n_sp}</div><div class="lbl">especies</div></div>
    </div>
  </div>
  <div>
    <h2>Especies (máx {MAX_PER_SPECIES}/sp)</h2>
    <table>{table}</table>
  </div>
  <div id="player-box">
    <h2>Reproduciendo</h2>
    <div id="player-label"></div>
    <audio id="audio-player" controls></audio>
  </div>
  <div class="server-hint">
    Audio: ejecuta<br><code>python3 -m http.server 8080</code><br>en /datos/ballenas/ y abre<br>localhost:8080/index_lite.html
  </div>
  <div>
    <p class="note">Cada punto = una vocalización real.<br>¿El espacio refleja taxonomía, tamaño corporal, frecuencia de ecolocalización...?</p>
  </div>
</aside>
</div>
<script>
const TRACES = {json.dumps(traces)};
const layout = {{
  paper_bgcolor:'#0d1117',plot_bgcolor:'#0d1117',
  margin:{{l:40,r:20,t:20,b:40}},
  xaxis:{{title:'UMAP 1',color:'#8b949e',gridcolor:'#21262d',zerolinecolor:'#30363d'}},
  yaxis:{{title:'UMAP 2',color:'#8b949e',gridcolor:'#21262d',zerolinecolor:'#30363d'}},
  legend:{{bgcolor:'rgba(22,27,34,0.85)',bordercolor:'#30363d',borderwidth:1,font:{{color:'#e6edf3',size:11}}}},
  hoverlabel:{{bgcolor:'#161b22',bordercolor:'#58a6ff',font:{{color:'#e6edf3',size:12}}}},
}};
Plotly.newPlot('plot', TRACES, layout, {{responsive:true,displaylogo:false}});

document.getElementById('plot').on('plotly_click', function(data) {{
  const file = data.points[0].customdata;
  const box = document.getElementById('player-box');
  const label = document.getElementById('player-label');
  const player = document.getElementById('audio-player');
  label.textContent = file;
  player.src = file;
  player.play().catch(()=>{{}});
  box.classList.add('visible');
}});
</script>
</body>
</html>"""


if __name__ == "__main__":
    rows, coords = load_data()
    html = generate(rows, coords)
    out = BASE / "index_lite.html"
    out.write_text(html, encoding="utf-8")
    size_kb = out.stat().st_size / 1024
    print(f"[make_lite] {out} — {size_kb:.0f} KB")
    print(f"[make_lite] Abre con:")
    print(f"  cd /datos/ballenas && python3 -m http.server 8080")
    print(f"  → localhost:8080/index_lite.html")
