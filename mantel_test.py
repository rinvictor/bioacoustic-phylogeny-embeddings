"""
Test de Mantel: distancias acústicas CLAP vs distancias filogenéticas.

Tiempos de divergencia: McGowen et al. 2020 (Nat. Ecol. Evol.) + Berta et al. 2018.
La distancia entre dos especies = tiempo de divergencia de su ancestro común más reciente.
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

BASE = Path(__file__).parent
FIGS = BASE / "figures"
FIGS.mkdir(exist_ok=True)

DARK  = "#0d1117"
PANEL = "#161b22"
GRID  = "#21262d"
TEXT  = "#e6edf3"
MUTED = "#8b949e"

# ── Mapeo Watkins → nombre científico ────────────────────────────────────────
SCIENTIFIC = {
    "Atlantic_Spotted_Dolphin":          "Stenella frontalis",
    "Bearded_Seal":                       "Erignathus barbatus",
    "Beluga,_White_Whale":                "Delphinapterus leucas",
    "Bottlenose_Dolphin":                 "Tursiops truncatus",
    "Bowhead_Whale":                      "Balaena mysticetus",
    "Clymene_Dolphin":                    "Stenella clymene",
    "Common_Dolphin":                     "Delphinus delphis",
    "False_Killer_Whale":                 "Pseudorca crassidens",
    "Fin,_Finback_Whale":                 "Balaenoptera physalus",
    "Frasers_Dolphin":                    "Lagenodelphis hosei",
    "Grampus,_Rissos_Dolphin":            "Grampus griseus",
    "Harp_Seal":                          "Pagophilus groenlandicus",
    "Humpback_Whale":                     "Megaptera novaeangliae",
    "Killer_Whale":                       "Orcinus orca",
    "Leopard_Seal":                       "Hydrurga leptonyx",
    "Long-Finned_Pilot_Whale":            "Globicephala melas",
    "Melon_Headed_Whale":                 "Peponocephala electra",
    "Minke_Whale":                        "Balaenoptera acutorostrata",
    "Narwhal":                            "Monodon monoceros",
    "Northern_Right_Whale":               "Eubalaena glacialis",
    "Pantropical_Spotted_Dolphin":        "Stenella attenuata",
    "Ross_Seal":                          "Ommatophoca rossii",
    "Rough-Toothed_Dolphin":             "Steno bredanensis",
    "Short-Finned_Pacific_Pilot_Whale":   "Globicephala macrorhynchus",
    "Southern_Right_Whale":              "Eubalaena australis",
    "Sperm_Whale":                        "Physeter macrocephalus",
    "Spinner_Dolphin":                    "Stenella longirostris",
    "Striped_Dolphin":                    "Stenella coeruleoalba",
    "Walrus":                             "Odobenus rosmarus",
    "Weddell_Seal":                       "Leptonychotes weddellii",
    "White-beaked_Dolphin":              "Lagenorhynchus albirostris",
    "White-sided_Dolphin":               "Lagenorhynchus acutus",
}

# ── Árbol filogenético — clados con edad de corona (MYA) ─────────────────────
# Fuente: McGowen et al. 2020, Nat. Ecol. Evol. (cetáceos)
#         Berta et al. 2018 (pinnípedos)
# Cada tupla: (edad_corona_MYA, conjunto_de_nombres_científicos)
# La distancia entre dos especies = edad del clado más pequeño que las contiene a ambas.

CLADES = sorted([
    # ── PINNIPEDIA ────────────────────────────────────────────────────────────
    (6,  frozenset(["Leptonychotes weddellii", "Ommatophoca rossii"])),
    (10, frozenset(["Leptonychotes weddellii", "Ommatophoca rossii",
                    "Hydrurga leptonyx"])),
    (18, frozenset(["Leptonychotes weddellii", "Ommatophoca rossii",
                    "Hydrurga leptonyx", "Pagophilus groenlandicus",
                    "Erignathus barbatus"])),
    (24, frozenset(["Leptonychotes weddellii", "Ommatophoca rossii",
                    "Hydrurga leptonyx", "Pagophilus groenlandicus",
                    "Erignathus barbatus", "Odobenus rosmarus"])),

    # ── MYSTICETI ─────────────────────────────────────────────────────────────
    (5,  frozenset(["Eubalaena glacialis", "Eubalaena australis"])),
    (17, frozenset(["Eubalaena glacialis", "Eubalaena australis",
                    "Balaena mysticetus"])),
    (9,  frozenset(["Balaenoptera physalus", "Balaenoptera acutorostrata"])),
    (13, frozenset(["Megaptera novaeangliae", "Balaenoptera physalus",
                    "Balaenoptera acutorostrata"])),
    (23, frozenset(["Eubalaena glacialis", "Eubalaena australis",
                    "Balaena mysticetus", "Megaptera novaeangliae",
                    "Balaenoptera physalus", "Balaenoptera acutorostrata"])),

    # ── ODONTOCETI — Monodontidae ─────────────────────────────────────────────
    (10, frozenset(["Delphinapterus leucas", "Monodon monoceros"])),

    # ── ODONTOCETI — Delphinidae ──────────────────────────────────────────────
    (2,  frozenset(["Globicephala melas", "Globicephala macrorhynchus"])),
    (7,  frozenset(["Globicephala melas", "Globicephala macrorhynchus",
                    "Pseudorca crassidens", "Peponocephala electra"])),
    (3,  frozenset(["Stenella frontalis", "Stenella attenuata"])),
    (5,  frozenset(["Stenella frontalis", "Stenella attenuata",
                    "Stenella longirostris", "Stenella clymene",
                    "Stenella coeruleoalba"])),
    (3,  frozenset(["Lagenorhynchus albirostris", "Lagenorhynchus acutus"])),
    # Core delphinids sin Orca
    (8,  frozenset(["Globicephala melas", "Globicephala macrorhynchus",
                    "Pseudorca crassidens", "Peponocephala electra",
                    "Tursiops truncatus", "Stenella frontalis", "Stenella attenuata",
                    "Stenella longirostris", "Stenella clymene", "Stenella coeruleoalba",
                    "Delphinus delphis", "Grampus griseus", "Lagenorhynchus albirostris",
                    "Lagenorhynchus acutus", "Lagenodelphis hosei", "Steno bredanensis"])),
    # Delphinidae corona (incluye Orcinus)
    (11, frozenset(["Orcinus orca",
                    "Globicephala melas", "Globicephala macrorhynchus",
                    "Pseudorca crassidens", "Peponocephala electra",
                    "Tursiops truncatus", "Stenella frontalis", "Stenella attenuata",
                    "Stenella longirostris", "Stenella clymene", "Stenella coeruleoalba",
                    "Delphinus delphis", "Grampus griseus", "Lagenorhynchus albirostris",
                    "Lagenorhynchus acutus", "Lagenodelphis hosei", "Steno bredanensis"])),
    # Delphinida: Delphinidae + Monodontidae
    (14, frozenset(["Orcinus orca",
                    "Globicephala melas", "Globicephala macrorhynchus",
                    "Pseudorca crassidens", "Peponocephala electra",
                    "Tursiops truncatus", "Stenella frontalis", "Stenella attenuata",
                    "Stenella longirostris", "Stenella clymene", "Stenella coeruleoalba",
                    "Delphinus delphis", "Grampus griseus", "Lagenorhynchus albirostris",
                    "Lagenorhynchus acutus", "Lagenodelphis hosei", "Steno bredanensis",
                    "Delphinapterus leucas", "Monodon monoceros"])),
    # Odontoceti completo (Delphinida + Sperm Whale)
    (28, frozenset(["Physeter macrocephalus",
                    "Orcinus orca",
                    "Globicephala melas", "Globicephala macrorhynchus",
                    "Pseudorca crassidens", "Peponocephala electra",
                    "Tursiops truncatus", "Stenella frontalis", "Stenella attenuata",
                    "Stenella longirostris", "Stenella clymene", "Stenella coeruleoalba",
                    "Delphinus delphis", "Grampus griseus", "Lagenorhynchus albirostris",
                    "Lagenorhynchus acutus", "Lagenodelphis hosei", "Steno bredanensis",
                    "Delphinapterus leucas", "Monodon monoceros"])),

    # ── CETACEA ───────────────────────────────────────────────────────────────
    (34, frozenset(["Eubalaena glacialis", "Eubalaena australis", "Balaena mysticetus",
                    "Megaptera novaeangliae", "Balaenoptera physalus",
                    "Balaenoptera acutorostrata",
                    "Physeter macrocephalus",
                    "Orcinus orca",
                    "Globicephala melas", "Globicephala macrorhynchus",
                    "Pseudorca crassidens", "Peponocephala electra",
                    "Tursiops truncatus", "Stenella frontalis", "Stenella attenuata",
                    "Stenella longirostris", "Stenella clymene", "Stenella coeruleoalba",
                    "Delphinus delphis", "Grampus griseus", "Lagenorhynchus albirostris",
                    "Lagenorhynchus acutus", "Lagenodelphis hosei", "Steno bredanensis",
                    "Delphinapterus leucas", "Monodon monoceros"])),

    # ── TODO (Cetacea + Pinnipedia) — Laurasiatheria ──────────────────────────
    (90, frozenset(["Eubalaena glacialis", "Eubalaena australis", "Balaena mysticetus",
                    "Megaptera novaeangliae", "Balaenoptera physalus",
                    "Balaenoptera acutorostrata",
                    "Physeter macrocephalus",
                    "Orcinus orca",
                    "Globicephala melas", "Globicephala macrorhynchus",
                    "Pseudorca crassidens", "Peponocephala electra",
                    "Tursiops truncatus", "Stenella frontalis", "Stenella attenuata",
                    "Stenella longirostris", "Stenella clymene", "Stenella coeruleoalba",
                    "Delphinus delphis", "Grampus griseus", "Lagenorhynchus albirostris",
                    "Lagenorhynchus acutus", "Lagenodelphis hosei", "Steno bredanensis",
                    "Delphinapterus leucas", "Monodon monoceros",
                    "Leptonychotes weddellii", "Ommatophoca rossii", "Hydrurga leptonyx",
                    "Pagophilus groenlandicus", "Erignathus barbatus",
                    "Odobenus rosmarus"])),
], key=lambda x: x[0])  # Ordenar por edad ascendente


def divergence_time(sci_a: str, sci_b: str) -> float:
    """Tiempo de divergencia = edad del clado más pequeño que contiene ambas especies."""
    if sci_a == sci_b:
        return 0.0
    for age, members in CLADES:
        if sci_a in members and sci_b in members:
            return float(age)
    return 90.0  # fallback para pares no cubiertos


# ── Taxonomía para colores ────────────────────────────────────────────────────

TAXONOMY_GROUP = {
    "Balaenoptera physalus":       "Misticeto",
    "Balaenoptera acutorostrata":  "Misticeto",
    "Balaena mysticetus":          "Misticeto",
    "Megaptera novaeangliae":      "Misticeto",
    "Eubalaena glacialis":         "Misticeto",
    "Eubalaena australis":         "Misticeto",
    "Stenella frontalis":          "Delfínido",
    "Stenella clymene":            "Delfínido",
    "Stenella attenuata":          "Delfínido",
    "Stenella longirostris":       "Delfínido",
    "Stenella coeruleoalba":       "Delfínido",
    "Delphinus delphis":           "Delfínido",
    "Tursiops truncatus":          "Delfínido",
    "Grampus griseus":             "Delfínido",
    "Lagenorhynchus albirostris":  "Delfínido",
    "Lagenorhynchus acutus":       "Delfínido",
    "Lagenodelphis hosei":         "Delfínido",
    "Steno bredanensis":           "Delfínido",
    "Physeter macrocephalus":      "Odontoceto grande",
    "Delphinapterus leucas":       "Odontoceto grande",
    "Monodon monoceros":           "Odontoceto grande",
    "Orcinus orca":                "Odontoceto grande",
    "Pseudorca crassidens":        "Odontoceto grande",
    "Globicephala melas":          "Odontoceto grande",
    "Globicephala macrorhynchus":  "Odontoceto grande",
    "Peponocephala electra":       "Odontoceto grande",
    "Erignathus barbatus":         "Pinnípedo",
    "Pagophilus groenlandicus":    "Pinnípedo",
    "Hydrurga leptonyx":           "Pinnípedo",
    "Ommatophoca rossii":          "Pinnípedo",
    "Leptonychotes weddellii":     "Pinnípedo",
    "Odobenus rosmarus":           "Pinnípedo",
}

GROUP_COLOR = {
    "Misticeto":         "#4FC3F7",
    "Delfínido":         "#66BB6A",
    "Odontoceto grande": "#AB47BC",
    "Pinnípedo":         "#FF8F00",
}


# ── Cargar embeddings CLAP ────────────────────────────────────────────────────

def load_clap_centroids():
    emb  = np.load(BASE / "embeddings/clap_embeddings.npy")
    rows = list(csv.DictReader(open(BASE / "meta/metadata.csv")))
    by_sp = defaultdict(list)
    for i, r in enumerate(rows):
        by_sp[r["species_label"]].append(i)
    species, centroids = [], []
    for sp in sorted(by_sp):
        c = emb[by_sp[sp]].mean(0)
        c /= np.linalg.norm(c)
        species.append(sp)
        centroids.append(c)
    return species, np.array(centroids)


# ── Test de Mantel ────────────────────────────────────────────────────────────

def pearson_upper(A, B):
    idx = np.triu_indices_from(A, k=1)
    return float(np.corrcoef(A[idx], B[idx])[0, 1])


def mantel_test(D_clap, D_phylo, n_perm=9999, seed=42):
    rng   = np.random.default_rng(seed)
    r_obs = pearson_upper(D_clap, D_phylo)
    n     = D_phylo.shape[0]
    count = 0
    for _ in range(n_perm):
        perm   = rng.permutation(n)
        D_perm = D_phylo[np.ix_(perm, perm)]
        if pearson_upper(D_clap, D_perm) >= r_obs:
            count += 1
    p_value = (count + 1) / (n_perm + 1)
    return r_obs, p_value


# ── Figura scatter ────────────────────────────────────────────────────────────

def fig_scatter(species, sci_names, D_clap, D_phylo, r_obs, p_value):
    n   = len(species)
    xs, ys, colors, pair_info = [], [], [], []

    for i in range(n):
        for j in range(i + 1, n):
            xs.append(D_phylo[i, j])
            ys.append(D_clap[i, j])
            g = TAXONOMY_GROUP.get(sci_names[i], "Delfínido")
            colors.append(GROUP_COLOR[g])
            pair_info.append((i, j))

    xs = np.array(xs)
    ys = np.array(ys)

    # Línea de regresión
    coeffs = np.polyfit(xs, ys, 1)
    x_line = np.linspace(xs.min(), xs.max(), 300)
    y_line = np.polyval(coeffs, x_line)

    # Residuos firmados para identificar outliers
    y_pred      = np.polyval(coeffs, xs)
    res_signed  = ys - y_pred

    # Convergencia acústica: filogenéticamente lejos, acústicamente cerca (residuo muy negativo)
    # Divergencia acústica: filogenéticamente cerca, acústicamente lejos (residuo muy positivo)
    idx_sorted = np.argsort(res_signed)
    convergence = idx_sorted[:5]   # más negativos
    divergence  = idx_sorted[-5:]  # más positivos

    fig, ax = plt.subplots(figsize=(12, 8), facecolor=DARK)
    ax.set_facecolor(DARK)
    ax.grid(color=GRID, linewidth=0.5, alpha=0.5)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=MUTED)

    ax.scatter(xs, ys, c=colors, s=20, alpha=0.4, linewidths=0, zorder=3)
    ax.plot(x_line, y_line, color="#58a6ff", linewidth=1.8, alpha=0.85,
            linestyle="--", zorder=4,
            label=f"r = {r_obs:.3f}    p = {p_value:.4f}")

    def label_name(watkins):
        return watkins.replace("_", " ").split(",")[0].strip()

    # Anotar convergencias (azul pálido) — lejos evolutivamente, cerca acústicamente
    already = set()
    for k in convergence:
        i, j = pair_info[k]
        key  = tuple(sorted([i, j]))
        if key in already or D_phylo[i, j] < 20:
            continue
        already.add(key)
        xi, yi = D_phylo[i, j], D_clap[i, j]
        lab    = f"{label_name(species[i])}\n× {label_name(species[j])}"
        ax.annotate(lab, xy=(xi, yi),
                    xytext=(xi - 8, yi + 0.03),
                    fontsize=6.5, color="#79c0ff", ha="right",
                    arrowprops=dict(arrowstyle="-", color="#79c0ff", lw=0.7),
                    path_effects=[pe.withStroke(linewidth=2, foreground=DARK)])

    # Anotar divergencias (naranja) — cerca evolutivamente, lejos acústicamente
    already2 = set()
    for k in divergence:
        i, j = pair_info[k]
        key  = tuple(sorted([i, j]))
        if key in already2 or D_phylo[i, j] > 25:
            continue
        already2.add(key)
        xi, yi = D_phylo[i, j], D_clap[i, j]
        lab    = f"{label_name(species[i])}\n× {label_name(species[j])}"
        ax.annotate(lab, xy=(xi, yi),
                    xytext=(xi + 3, yi + 0.02),
                    fontsize=6.5, color="#ffa657", ha="left",
                    arrowprops=dict(arrowstyle="-", color="#ffa657", lw=0.7),
                    path_effects=[pe.withStroke(linewidth=2, foreground=DARK)])

    ax.text(0.02, 0.97,
            "← convergencia acústica\n(distintos evolutivamente,\nsuenan parecido)",
            transform=ax.transAxes, va="top", ha="left",
            color="#79c0ff", fontsize=8, linespacing=1.4,
            path_effects=[pe.withStroke(linewidth=2, foreground=DARK)])
    ax.text(0.98, 0.03,
            "divergencia acústica →\n(emparentados,\nsuenan distinto)",
            transform=ax.transAxes, va="bottom", ha="right",
            color="#ffa657", fontsize=8, linespacing=1.4,
            path_effects=[pe.withStroke(linewidth=2, foreground=DARK)])

    legend_grp = [Patch(color=c, label=g) for g, c in GROUP_COLOR.items()]
    l1 = ax.legend(handles=legend_grp, loc="upper left",
                   facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    ax.add_artist(l1)
    ax.legend(loc="lower right", facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    ax.set_xlabel("Distancia filogenética — millones de años de divergencia (MYA)", color=MUTED, fontsize=10)
    ax.set_ylabel("Distancia acústica CLAP (coseno)", color=MUTED, fontsize=10)
    ax.set_title("Test de Mantel: ¿Redescubre CLAP la evolución desde el sonido?",
                 color=TEXT, fontsize=12, pad=10)

    fig.tight_layout()
    out = FIGS / "06_mantel_scatter.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
    plt.close(fig)
    print(f"  [ok] 06_mantel_scatter.png")
    return out, res_signed, pair_info, coeffs


def fig_residuals(species, sci_names, res_signed, pair_info, D_phylo, D_clap):
    idx_sorted = np.argsort(res_signed)
    labels_neg = []
    labels_pos = []

    def label_name(w):
        return w.replace("_", " ").split(",")[0].strip()

    for k in idx_sorted[:6]:
        i, j = pair_info[k]
        if D_phylo[i, j] >= 20:
            labels_neg.append(
                f"{label_name(species[i])} × {label_name(species[j])}\n"
                f"({D_phylo[i,j]:.0f} MYA  |  Δcos={D_clap[i,j]:.3f})"
            )
    for k in idx_sorted[-6:]:
        i, j = pair_info[k]
        if D_phylo[i, j] <= 20:
            labels_pos.append(
                f"{label_name(species[i])} × {label_name(species[j])}\n"
                f"({D_phylo[i,j]:.0f} MYA  |  Δcos={D_clap[i,j]:.3f})"
            )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=DARK)
    fig.suptitle("Análisis de residuos del test de Mantel", color=TEXT, fontsize=12)

    # Histograma de residuos
    ax = axes[0]
    ax.set_facecolor(DARK)
    ax.grid(color=GRID, linewidth=0.5, alpha=0.5)
    for spine in ax.spines.values(): spine.set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.hist(res_signed, bins=40, color="#58a6ff", alpha=0.75, edgecolor="none")
    ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xlabel("Residuo", color=MUTED)
    ax.set_ylabel("Pares de especies", color=MUTED)
    ax.set_title("Distribución de residuos", color=TEXT, fontsize=10)
    ax.text(0.5, 0.96, "← convergencia       divergencia →",
            transform=ax.transAxes, ha="center", va="top", color=MUTED, fontsize=7.5)

    # Top convergencias
    ax = axes[1]
    ax.set_facecolor(DARK)
    for spine in ax.spines.values(): spine.set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.set_title("Convergencia acústica\n(lejos evo, cerca acústicamente)", color="#79c0ff", fontsize=9)
    if labels_neg:
        ys = range(len(labels_neg))
        vals = [res_signed[idx_sorted[k]] for k in range(len(idx_sorted))
                if D_phylo[pair_info[idx_sorted[k]][0], pair_info[idx_sorted[k]][1]] >= 20]
        vals = vals[:len(labels_neg)]
        ax.barh(list(ys), vals, color="#79c0ff", alpha=0.7)
        ax.set_yticks(list(ys))
        ax.set_yticklabels(labels_neg, fontsize=7, color=TEXT)
        ax.set_xlabel("Residuo (negativo = más convergente)", color=MUTED, fontsize=8)
    ax.set_facecolor(DARK)

    # Top divergencias
    ax = axes[2]
    ax.set_facecolor(DARK)
    for spine in ax.spines.values(): spine.set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.set_title("Divergencia acústica\n(cerca evo, lejos acústicamente)", color="#ffa657", fontsize=9)
    if labels_pos:
        ys = range(len(labels_pos))
        vals_pos = [res_signed[idx_sorted[-(k+1)]] for k in range(len(idx_sorted))
                    if D_phylo[pair_info[idx_sorted[-(k+1)]][0],
                               pair_info[idx_sorted[-(k+1)]][1]] <= 20]
        vals_pos = vals_pos[:len(labels_pos)]
        ax.barh(list(ys), vals_pos, color="#ffa657", alpha=0.7)
        ax.set_yticks(list(ys))
        ax.set_yticklabels(labels_pos, fontsize=7, color=TEXT)
        ax.set_xlabel("Residuo (positivo = más divergente)", color=MUTED, fontsize=8)
    ax.set_facecolor(DARK)

    fig.tight_layout()
    out = FIGS / "07_residuals.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
    plt.close(fig)
    print(f"  [ok] 07_residuals.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("[mantel] Cargando centroides CLAP...")
    species, centroids = load_clap_centroids()
    sci_names = [SCIENTIFIC.get(s, s.replace("_", " ")) for s in species]
    n = len(species)
    print(f"  {n} especies cargadas")

    # Matriz de distancias CLAP
    sim    = centroids @ centroids.T
    D_clap = np.clip(1 - sim, 0, 2)

    # Matriz de distancias filogenéticas
    print("[mantel] Calculando distancias filogenéticas (árbol publicado)...")
    D_phylo = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            t = divergence_time(sci_names[i], sci_names[j])
            D_phylo[i, j] = t
            D_phylo[j, i] = t

    print(f"  Rango de distancias filogenéticas: {D_phylo[D_phylo > 0].min():.1f} – {D_phylo.max():.1f} MYA")
    print(f"  Rango de distancias acústicas CLAP: {D_clap[D_clap > 0].min():.4f} – {D_clap.max():.4f}")

    # Test de Mantel
    print("\n[mantel] Ejecutando test de Mantel (9 999 permutaciones)...")
    r_obs, p_value = mantel_test(D_clap, D_phylo)

    if p_value < 0.001:
        sig = "altamente significativo (p < 0.001)"
    elif p_value < 0.01:
        sig = "muy significativo (p < 0.01)"
    elif p_value < 0.05:
        sig = "significativo (p < 0.05)"
    else:
        sig = "NO significativo (p >= 0.05)"

    print(f"\n{'='*55}")
    print(f"  r de Mantel  = {r_obs:.4f}")
    print(f"  p-value      = {p_value:.4f}")
    print(f"  {sig}")
    print(f"  Varianza explicada: {r_obs**2*100:.1f}%")
    print(f"{'='*55}")

    # Figuras
    print("\n[mantel] Generando figuras...")
    _, res_signed, pair_info, _ = fig_scatter(
        species, sci_names, D_clap, D_phylo, r_obs, p_value)
    fig_residuals(species, sci_names, res_signed, pair_info, D_phylo, D_clap)

    # Top casos de convergencia y divergencia para el artículo
    idx_sorted = np.argsort(res_signed)

    def label_pair(k):
        i, j = pair_info[k]
        return {
            "species_a": species[i].replace("_", " "),
            "species_b": species[j].replace("_", " "),
            "phylo_mya": float(D_phylo[i, j]),
            "clap_dist": float(D_clap[i, j]),
            "residual":  float(res_signed[k]),
        }

    results = {
        "r": r_obs,
        "p_value": p_value,
        "n_species": n,
        "n_pairs": n * (n - 1) // 2,
        "variance_explained_pct": r_obs ** 2 * 100,
        "significant": p_value < 0.05,
        "significance_label": sig,
        "convergence_top": [label_pair(k) for k in idx_sorted[:8]],
        "divergence_top":  [label_pair(k) for k in idx_sorted[-8:][::-1]],
    }

    out = BASE / "meta" / "mantel_results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n[mantel] Resultados → {out}")
    print(f"[mantel] Figuras    → figures/06_mantel_scatter.png, 07_residuals.png")

    return results


if __name__ == "__main__":
    main()
