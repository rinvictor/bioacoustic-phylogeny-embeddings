"""
Partial Mantel test: r(CLAP, filogenia | frecuencia dominante)

Pregunta: ¿la correlación entre CLAP y filogenia desaparece cuando controlamos
por las diferencias de frecuencia entre especies?

Si r_partial ≈ 0 → CLAP solo captura frecuencia, que a su vez correlaciona con filogenia.
Si r_partial sigue siendo significativo → CLAP captura estructura más allá de la frecuencia.

Metodología del partial Mantel (Smouse et al. 1986):
  r_partial(AB.C) = (r_AB - r_AC * r_BC) / sqrt((1-r_AC²)(1-r_BC²))
  donde A=CLAP, B=filogenia, C=distancia en frecuencia dominante.
  Permutación de B para el p-valor.
"""

import csv
import json
import numpy as np
import soundfile as sf
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from pathlib import Path
from collections import defaultdict

# Importar funciones del script original
import sys
sys.path.insert(0, str(Path(__file__).parent))
from mantel_test import SCIENTIFIC, load_clap_centroids, mantel_test, pearson_upper, divergence_time

BASE = Path(__file__).parent
FIGS = BASE / "figures"

DARK  = "#0d1117"
PANEL = "#161b22"
GRID  = "#21262d"
TEXT  = "#e6edf3"
MUTED = "#8b949e"


# ── Frecuencia dominante por especie ─────────────────────────────────────────

def peak_frequency(wav_path: str, sr_original: int) -> float | None:
    """
    Frecuencia del pico de potencia espectral de un clip.
    Excluye los primeros 30 Hz para evitar ruido de bajo nivel.
    Devuelve Hz.
    """
    try:
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if len(audio) < 512:
            return None
        # Usar el sr real del archivo (no resamplado) para ver el rango real
        # Limitar a 2 segundos para rapidez
        max_samples = sr * 2
        if len(audio) > max_samples:
            # Tomar el segmento central
            start = (len(audio) - max_samples) // 2
            audio = audio[start:start + max_samples]
        # FFT
        n = len(audio)
        fft_mag = np.abs(np.fft.rfft(audio * np.hanning(n) if n == len(audio) else audio))
        freqs   = np.fft.rfftfreq(n, 1.0 / sr)
        # Excluir < 30 Hz (ruido) y > 90% Nyquist (posible aliasing)
        mask = (freqs >= 30) & (freqs <= sr * 0.45)
        if not mask.any():
            return None
        peak_idx = np.argmax(fft_mag[mask])
        return float(freqs[mask][peak_idx])
    except Exception:
        return None


def compute_dominant_frequencies(rows: list) -> dict[str, float]:
    """
    Para cada especie, calcula la mediana de los picos de frecuencia de todos sus clips.
    Usa mediana (más robusta que media ante clips con ruido dominante).
    """
    by_species = defaultdict(list)
    for r in rows:
        by_species[r["species_label"]].append(r)

    species_freq = {}
    for sp, sp_rows in sorted(by_species.items()):
        peaks = []
        for r in sp_rows:
            path = BASE / r["file"]
            sr   = int(r["samplerate"])
            f    = peak_frequency(str(path), sr)
            if f is not None and f > 0:
                peaks.append(f)
        if peaks:
            # Mediana en escala logarítmica (más robusta)
            log_peaks = np.log2(peaks)
            median_log = np.median(log_peaks)
            species_freq[sp] = float(2 ** median_log)
        else:
            species_freq[sp] = None

    return species_freq


def build_freq_distance_matrix(species_order: list, species_freq: dict) -> np.ndarray:
    """
    Matriz de distancias en frecuencia: |log2(f_i) - log2(f_j)| (diferencia en octavas).
    Escala logarítmica porque la percepción de frecuencia es logarítmica.
    """
    n = len(species_order)
    D = np.zeros((n, n))
    for i, sp_i in enumerate(species_order):
        for j, sp_j in enumerate(species_order):
            fi = species_freq.get(sp_i)
            fj = species_freq.get(sp_j)
            if fi and fj and fi > 0 and fj > 0:
                D[i, j] = abs(np.log2(fi) - np.log2(fj))
    return D


# ── Partial Mantel ─────────────────────────────────────────────────────────

def partial_mantel(D_a, D_b, D_c, n_perm=9999, seed=42):
    """
    Partial Mantel r(A, B | C) con permutaciones de B.
    Retorna (r_partial, p_value).
    """
    rng     = np.random.default_rng(seed)
    idx     = np.triu_indices_from(D_a, k=1)
    a, b, c = D_a[idx], D_b[idx], D_c[idx]

    r_ab = float(np.corrcoef(a, b)[0, 1])
    r_ac = float(np.corrcoef(a, c)[0, 1])
    r_bc = float(np.corrcoef(b, c)[0, 1])

    denom = np.sqrt((1 - r_ac**2) * (1 - r_bc**2))
    r_partial_obs = (r_ab - r_ac * r_bc) / denom if denom > 1e-10 else 0.0

    # Permutación de B (filogenia) para el p-valor
    n    = D_b.shape[0]
    count = 0
    for _ in range(n_perm):
        perm    = rng.permutation(n)
        D_bperm = D_b[np.ix_(perm, perm)]
        bp      = D_bperm[idx]
        r_ab_p  = float(np.corrcoef(a, bp)[0, 1])
        r_bc_p  = float(np.corrcoef(bp, c)[0, 1])
        denom_p = np.sqrt((1 - r_ac**2) * (1 - r_bc_p**2))
        r_p     = (r_ab_p - r_ac * r_bc_p) / denom_p if denom_p > 1e-10 else 0.0
        if r_p >= r_partial_obs:
            count += 1

    p_value = (count + 1) / (n_perm + 1)
    return float(r_partial_obs), float(p_value), r_ab, r_ac, r_bc


# ── Figuras ────────────────────────────────────────────────────────────────

def fig_frequency_profile(species_order, species_freq, sci_names):
    """Bar chart de frecuencia dominante por especie."""
    from mantel_test import TAXONOMY_GROUP, GROUP_COLOR

    labels = [s.replace("_", " ").split(",")[0] for s in species_order]
    freqs  = [species_freq.get(s, 0) or 0 for s in species_order]
    colors = [GROUP_COLOR.get(TAXONOMY_GROUP.get(sci_names[i], "Delfínido"), "#aaa")
              for i in range(len(species_order))]

    order = np.argsort(freqs)
    labels = [labels[i] for i in order]
    freqs  = [freqs[i]  for i in order]
    colors = [colors[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 12), facecolor=DARK)
    ax.set_facecolor(DARK)
    ax.grid(color=GRID, linewidth=0.5, alpha=0.5, axis="x")
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.tick_params(colors=MUTED)

    ys = range(len(labels))
    ax.barh(list(ys), freqs, color=colors, alpha=0.8)
    ax.set_yticks(list(ys))
    ax.set_yticklabels(labels, fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlabel("Frecuencia dominante (Hz, escala log)", color=MUTED)
    ax.set_title("Frecuencia dominante por especie\n(mediana del pico espectral sobre todos los clips)",
                 color=TEXT, fontsize=11)
    ax.tick_params(axis="x", colors=MUTED)

    from matplotlib.patches import Patch
    legend = [Patch(color=c, label=g) for g, c in GROUP_COLOR.items()]
    ax.legend(handles=legend, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)

    fig.tight_layout()
    out = FIGS / "10_dominant_frequency.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
    plt.close(fig)
    print("  [ok] 10_dominant_frequency.png")


def fig_partial_mantel_summary(r_simple, p_simple, r_partial, p_partial,
                                r_ab, r_ac, r_bc):
    """Figura comparando Mantel simple vs partial."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=DARK)
    fig.suptitle("Partial Mantel: ¿CLAP captura algo más allá de la frecuencia?",
                 color=TEXT, fontsize=12, y=1.02)

    # Panel izquierdo: barras de comparación
    ax = axes[0]
    ax.set_facecolor(DARK)
    ax.grid(color=GRID, linewidth=0.5, alpha=0.5, axis="y")
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.tick_params(colors=MUTED)

    labels = ["Mantel simple\nCLAP vs filogenia",
              "Partial Mantel\nCLAP vs filogenia\n| frecuencia"]
    rs     = [r_simple, r_partial]
    cols   = ["#58a6ff", "#f97316" if r_partial < r_simple * 0.7 else "#3fb950"]

    bars = ax.bar(labels, rs, color=cols, alpha=0.8, width=0.5)
    for bar, r_val in zip(bars, rs):
        p_val = p_simple if bar == bars[0] else p_partial
        sig   = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
        ax.text(bar.get_x() + bar.get_width()/2, r_val + 0.01,
                f"r={r_val:.3f}\np={p_val:.4f} {sig}",
                ha="center", va="bottom", color=TEXT, fontsize=9,
                path_effects=[pe.withStroke(linewidth=2, foreground=DARK)])

    ax.set_ylim(0, max(rs) * 1.5)
    ax.set_ylabel("Coeficiente r de Mantel", color=MUTED)
    ax.set_title("Efecto del control por frecuencia", color=TEXT, fontsize=10)

    # Panel derecho: path diagram de correlaciones
    ax2 = axes[1]
    ax2.set_facecolor(DARK)
    for sp in ax2.spines.values(): sp.set_color(GRID)
    ax2.tick_params(colors=MUTED)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_aspect("equal")
    ax2.axis("off")

    # Posiciones de los tres nodos
    pos = {"CLAP": (0.15, 0.5), "Filogenia": (0.85, 0.5), "Frecuencia": (0.5, 0.15)}
    node_col = {"CLAP": "#58a6ff", "Filogenia": "#3fb950", "Frecuencia": "#f97316"}

    for name, (x, y) in pos.items():
        ax2.add_patch(plt.Circle((x, y), 0.1, color=node_col[name], alpha=0.85, zorder=3))
        ax2.text(x, y, name, ha="center", va="center", color="white",
                 fontsize=9, fontweight="bold", zorder=4)

    def draw_edge(a, b, r_val, color="#aaa", above=True):
        x1, y1 = pos[a]; x2, y2 = pos[b]
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-", color=color, lw=2.5, alpha=0.7))
        mx, my = (x1+x2)/2, (y1+y2)/2
        offset = 0.07 if above else -0.07
        ax2.text(mx, my + offset, f"r={r_val:.3f}", ha="center", va="center",
                 color=color, fontsize=9, fontweight="bold",
                 path_effects=[pe.withStroke(linewidth=2, foreground=DARK)])

    draw_edge("CLAP",      "Filogenia",  r_ab, "#58a6ff", above=True)
    draw_edge("CLAP",      "Frecuencia", r_ac, "#f97316", above=False)
    draw_edge("Filogenia", "Frecuencia", r_bc, "#3fb950", above=False)

    sig_partial = "***" if p_partial < 0.001 else ("*" if p_partial < 0.05 else "ns")
    ax2.text(0.5, 0.85,
             f"r partial = {r_partial:.3f}  ({sig_partial})\n"
             f"R² residual = {r_partial**2*100:.1f}%",
             ha="center", va="center", color=TEXT, fontsize=10, fontweight="bold",
             path_effects=[pe.withStroke(linewidth=3, foreground=DARK)])
    ax2.set_title("Diagrama de correlaciones", color=TEXT, fontsize=10)

    fig.tight_layout()
    out = FIGS / "11_partial_mantel.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
    plt.close(fig)
    print("  [ok] 11_partial_mantel.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # 1. Cargar centroides CLAP y metadata
    print("[partial_mantel] Cargando datos...")
    species, centroids = load_clap_centroids()
    sci_names = [SCIENTIFIC.get(s, s.replace("_", " ")) for s in species]
    n = len(species)

    with open(BASE / "meta/metadata.csv") as f:
        rows = list(csv.DictReader(f))

    # 2. Matrices de distancias CLAP y filogenética
    sim    = centroids @ centroids.T
    D_clap = np.clip(1 - sim, 0, 2)

    D_phylo = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            t = divergence_time(sci_names[i], sci_names[j])
            D_phylo[i, j] = t
            D_phylo[j, i] = t

    # 3. Frecuencia dominante por especie
    print("[partial_mantel] Calculando frecuencia dominante por especie...")
    species_freq = compute_dominant_frequencies(rows)

    print("\n  Frecuencias dominantes (Hz):")
    for sp in species:
        f = species_freq.get(sp)
        print(f"    {sp.replace('_',' '):<35} {f:.1f} Hz" if f else f"    {sp:<35} —")

    missing = [s for s in species if not species_freq.get(s)]
    if missing:
        print(f"\n  AVISO: {len(missing)} especies sin frecuencia estimada: {missing}")

    # 4. Matriz de distancias en frecuencia (octavas)
    D_freq = build_freq_distance_matrix(species, species_freq)
    print(f"\n  Distancias en frecuencia: {D_freq[D_freq>0].min():.3f} – {D_freq.max():.3f} octavas")

    # 5. Mantel simple (referencia)
    print("\n[partial_mantel] Mantel simple CLAP vs filogenia (referencia)...")
    r_simple, p_simple = mantel_test(D_clap, D_phylo, n_perm=9999, seed=42)
    print(f"  r = {r_simple:.4f}  p = {p_simple:.4f}  R² = {r_simple**2*100:.1f}%")

    # 6. Partial Mantel controlando por frecuencia
    print("\n[partial_mantel] Partial Mantel CLAP vs filogenia | frecuencia (9 999 perm)...")
    r_partial, p_partial, r_ab, r_ac, r_bc = partial_mantel(
        D_clap, D_phylo, D_freq, n_perm=9999, seed=42)

    print(f"\n{'='*60}")
    print(f"  Mantel simple          r = {r_simple:.4f}  p = {p_simple:.4f}  R² = {r_simple**2*100:.1f}%")
    print(f"  Partial Mantel         r = {r_partial:.4f}  p = {p_partial:.4f}  R² = {r_partial**2*100:.1f}%")
    print(f"  {'='*55}")
    print(f"  Correlaciones bivariadas:")
    print(f"    CLAP vs filogenia        r_AB = {r_ab:.4f}")
    print(f"    CLAP vs frecuencia       r_AC = {r_ac:.4f}")
    print(f"    Filogenia vs frecuencia  r_BC = {r_bc:.4f}")
    print(f"{'='*60}")

    retain_pct = r_partial**2 / r_simple**2 * 100 if r_simple != 0 else 0
    if p_partial < 0.001:
        interp = f"Sigue siendo altamente significativo tras controlar por frecuencia. CLAP captura estructura filogenética más allá de la frecuencia dominante."
    elif p_partial < 0.05:
        interp = f"Sigue siendo significativo (p<0.05) tras controlar por frecuencia."
    else:
        interp = f"NO significativo tras controlar por frecuencia: la señal filogenética de CLAP se explica principalmente por diferencias de frecuencia."

    print(f"\n  Retención de R²: {retain_pct:.1f}% del efecto original")
    print(f"  Interpretación: {interp}")

    # 7. Figuras
    print("\n[partial_mantel] Generando figuras...")
    fig_frequency_profile(species, species_freq, sci_names)
    fig_partial_mantel_summary(r_simple, p_simple, r_partial, p_partial,
                                r_ab, r_ac, r_bc)

    # 8. Guardar resultados
    results = {
        "mantel_simple":  {"r": r_simple,  "p": p_simple,  "r2_pct": r_simple**2*100},
        "partial_mantel": {"r": r_partial, "p": p_partial, "r2_pct": r_partial**2*100},
        "bivariate": {"r_clap_phylo": r_ab, "r_clap_freq": r_ac, "r_phylo_freq": r_bc},
        "r2_retained_pct": retain_pct,
        "interpretation": interp,
        "species_dominant_freq_hz": {
            sp: round(f, 1) if f else None
            for sp, f in species_freq.items()
        },
    }
    out = BASE / "meta" / "partial_mantel_results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n[partial_mantel] Resultados → {out}")

    return results


if __name__ == "__main__":
    main()
