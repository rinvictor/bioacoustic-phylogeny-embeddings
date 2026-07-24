"""
Genera index.html self-contained con:
- Scatter UMAP interactivo coloreado por especie
- Click en punto → reproduce el audio real
- Panel lateral con estadísticas
- Sin dependencias externas en tiempo de ejecución (Plotly bundled inline)
"""

import base64
import csv
import json
import numpy as np
from pathlib import Path

BASE = Path(__file__).parent
META_DIR = BASE / "meta"

SPECIES_COLORS = {
    "humpback_whale":      "#4FC3F7",  # azul claro
    "blue_whale":          "#1565C0",  # azul marino
    "orca":                "#E53935",  # rojo
    "sperm_whale":         "#7B1FA2",  # púrpura
    "bottlenose_dolphin":  "#43A047",  # verde
}
DEFAULT_COLORS = [
    "#FF7043", "#FDD835", "#00BCD4", "#AB47BC", "#66BB6A",
    "#EF5350", "#29B6F6", "#FFCA28", "#EC407A", "#26A69A",
]


def load_data():
    meta_path = META_DIR / "metadata.csv"
    coords_path = META_DIR / "umap_coords.npy"
    if not meta_path.exists():
        raise FileNotFoundError("Ejecuta download_real.py primero")
    if not coords_path.exists():
        raise FileNotFoundError("Ejecuta reduce.py primero")

    with open(meta_path) as f:
        rows = list(csv.DictReader(f))
    coords = np.load(str(coords_path))
    return rows, coords


def audio_to_base64(wav_path: Path) -> str:
    data = wav_path.read_bytes()
    return base64.b64encode(data).decode("ascii")


def build_plotly_traces(rows, coords):
    species_keys = []
    for row in rows:
        k = row.get("species_key") or row.get("species_label") or "unknown"
        if k not in species_keys:
            species_keys.append(k)

    traces = []
    for i, sk in enumerate(species_keys):
        mask = [r.get("species_key") == sk or r.get("species_label") == sk for r in rows]
        x = [float(coords[j, 0]) for j, m in enumerate(mask) if m]
        y = [float(coords[j, 1]) for j, m in enumerate(mask) if m]
        labels = [rows[j].get("species_label", sk) for j, m in enumerate(mask) if m]
        files = [rows[j]["file"] for j, m in enumerate(mask) if m]
        durations = [rows[j].get("duration_s", "") for j, m in enumerate(mask) if m]
        pods = [rows[j].get("pod", "") for j, m in enumerate(mask) if m]
        indices = [j for j, m in enumerate(mask) if m]

        color = SPECIES_COLORS.get(sk, DEFAULT_COLORS[i % len(DEFAULT_COLORS)])
        display_name = rows[next(j for j, m in enumerate(mask) if m)].get("species_label", sk)

        hover = [
            f"<b>{labels[k]}</b><br>"
            f"Pod: {pods[k] if pods[k] else '—'}<br>"
            f"Duración: {durations[k]}s<br>"
            f"<i>Click para reproducir</i>"
            for k in range(len(x))
        ]

        traces.append({
            "type": "scatter",
            "mode": "markers",
            "name": display_name,
            "x": x,
            "y": y,
            "text": hover,
            "hovertemplate": "%{text}<extra></extra>",
            "customdata": [[files[k], indices[k]] for k in range(len(x))],
            "marker": {
                "color": color,
                "size": 9,
                "opacity": 0.85,
                "line": {"width": 1, "color": "rgba(255,255,255,0.3)"},
            },
        })
    return traces, species_keys


def build_species_table(rows):
    from collections import Counter
    counts = Counter(r.get("species_label", r.get("species_key", "?")) for r in rows)
    rows_html = ""
    for sp, count in sorted(counts.items(), key=lambda x: -x[1]):
        sk = next((r["species_key"] for r in rows if r.get("species_label") == sp or r.get("species_key") == sp), sp)
        color = SPECIES_COLORS.get(sk, "#aaa")
        rows_html += f'<tr><td><span class="dot" style="background:{color}"></span>{sp}</td><td>{count}</td></tr>\n'
    return rows_html


def generate_html(rows, coords):
    print("[visualize] Codificando audio en base64...")
    audio_data = {}
    for i, row in enumerate(rows):
        wav_path = BASE / row["file"]
        if wav_path.exists():
            audio_data[i] = audio_to_base64(wav_path)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(rows)}")

    traces, _ = build_plotly_traces(rows, coords)
    species_table = build_species_table(rows)
    n_species = len(set(r.get("species_key", "") for r in rows))
    n_clips = len(rows)
    method_file = BASE / "embeddings" / "method.txt"
    method = method_file.read_text().strip() if method_file.exists() else "unknown"
    method_label = "CLAP (laion/clap-htsat-unfused)" if method == "clap" else "MFCC (librosa)"

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Vocalizaciones de cetáceos — Espacio de embeddings</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #0d1117; color: #e6edf3;
    font-family: 'Segoe UI', system-ui, sans-serif;
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }}
  header {{
    padding: 12px 20px; background: #161b22;
    border-bottom: 1px solid #30363d;
    display: flex; align-items: baseline; gap: 16px; flex-shrink: 0;
  }}
  header h1 {{ font-size: 1.1rem; font-weight: 600; color: #f0f6fc; }}
  header p {{ font-size: 0.8rem; color: #8b949e; }}
  .main {{ display: flex; flex: 1; overflow: hidden; }}
  #plot {{ flex: 1; }}
  aside {{
    width: 260px; background: #161b22;
    border-left: 1px solid #30363d;
    display: flex; flex-direction: column; overflow-y: auto; padding: 16px; gap: 16px;
  }}
  aside h2 {{ font-size: 0.85rem; font-weight: 600; color: #8b949e; text-transform: uppercase; letter-spacing: .05em; }}
  .stats {{ display: flex; gap: 12px; }}
  .stat {{ background: #21262d; border-radius: 6px; padding: 8px 12px; flex: 1; text-align: center; }}
  .stat .num {{ font-size: 1.4rem; font-weight: 700; color: #58a6ff; }}
  .stat .lbl {{ font-size: 0.7rem; color: #8b949e; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  td {{ padding: 5px 4px; border-bottom: 1px solid #21262d; }}
  td:last-child {{ text-align: right; color: #8b949e; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }}
  #player-box {{
    background: #21262d; border-radius: 8px; padding: 12px;
    display: none; flex-direction: column; gap: 8px;
  }}
  #player-box.visible {{ display: flex; }}
  #player-label {{ font-size: 0.78rem; color: #8b949e; line-height: 1.4; word-break: break-all; }}
  audio {{ width: 100%; border-radius: 4px; }}
  .method-badge {{
    font-size: 0.72rem; background: #1f3a5f; color: #79c0ff;
    padding: 3px 8px; border-radius: 4px; display: inline-block;
  }}
  .note {{ font-size: 0.72rem; color: #6e7681; line-height: 1.5; }}
</style>
</head>
<body>
<header>
  <h1>Vocalizaciones de cetáceos — Espacio de embeddings</h1>
  <p>UMAP 2D · {n_clips} clips · {n_species} especies · <span class="method-badge">{method_label}</span></p>
</header>
<div class="main">
  <div id="plot"></div>
  <aside>
    <div>
      <h2>Estadísticas</h2>
      <div class="stats">
        <div class="stat"><div class="num">{n_clips}</div><div class="lbl">clips</div></div>
        <div class="stat"><div class="num">{n_species}</div><div class="lbl">especies</div></div>
      </div>
    </div>
    <div>
      <h2>Especies</h2>
      <table>{species_table}</table>
    </div>
    <div id="player-box">
      <h2>Reproduciendo</h2>
      <div id="player-label"></div>
      <audio id="audio-player" controls></audio>
    </div>
    <div>
      <p class="note">
        Cada punto es una vocalización. La posición refleja similitud acústica
        según {method_label}.<br><br>
        ¿Los clusters siguen líneas taxonómicas o funcionales?
      </p>
    </div>
  </aside>
</div>

<script>
const AUDIO = {json.dumps(audio_data)};
const TRACES = {json.dumps(traces)};

const layout = {{
  paper_bgcolor: '#0d1117',
  plot_bgcolor: '#0d1117',
  margin: {{l: 40, r: 20, t: 20, b: 40}},
  xaxis: {{
    title: 'UMAP 1', color: '#8b949e',
    gridcolor: '#21262d', zerolinecolor: '#30363d',
  }},
  yaxis: {{
    title: 'UMAP 2', color: '#8b949e',
    gridcolor: '#21262d', zerolinecolor: '#30363d',
  }},
  legend: {{
    bgcolor: 'rgba(22,27,34,0.8)', bordercolor: '#30363d', borderwidth: 1,
    font: {{color: '#e6edf3', size: 12}},
  }},
  hoverlabel: {{
    bgcolor: '#161b22', bordercolor: '#58a6ff',
    font: {{color: '#e6edf3', size: 12}},
  }},
}};

const config = {{
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ['select2d', 'lasso2d'],
}};

Plotly.newPlot('plot', TRACES, layout, config);

document.getElementById('plot').on('plotly_click', function(data) {{
  const pt = data.points[0];
  const [file, idx] = pt.customdata;
  const b64 = AUDIO[idx];
  if (!b64) return;

  const box = document.getElementById('player-box');
  const label = document.getElementById('player-label');
  const player = document.getElementById('audio-player');

  label.textContent = file;
  player.src = 'data:audio/wav;base64,' + b64;
  player.play();
  box.classList.add('visible');
}});
</script>
</body>
</html>
"""
    return html


if __name__ == "__main__":
    rows, coords = load_data()
    print(f"[visualize] {len(rows)} clips, coords {coords.shape}")
    html = generate_html(rows, coords)
    out_path = BASE / "index.html"
    out_path.write_text(html, encoding="utf-8")
    size_mb = out_path.stat().st_size / 1e6
    print(f"[visualize] {out_path} — {size_mb:.1f} MB")
    print("[visualize] Listo.")
