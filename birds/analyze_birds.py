"""
Análisis Mantel para aves, reutilizando la maquinaria del pipeline de ballenas
(mantel_test del directorio raíz). Responde:

  1. ¿Recuperan los modelos fundacionales señal filogenética en aves? (Mantel por modelo)
  2. ¿La recupera mejor el ESPECIALISTA EN AVES (BirdNET)? (bootstrap pareado de Δr)
  3. Robustez: ¿se sostiene dentro de Passeriformes (sin el bloque profundo entre órdenes)?
  4. Mantel parcial controlando por frecuencia dominante.

Uso: python birds/analyze_birds.py
Salida: birds/meta/mantel_birds.json
"""

import csv
import json
import sys
import numpy as np
import librosa
from pathlib import Path
from collections import defaultdict

BASE = Path(__file__).parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "mammals"))
sys.path.insert(0, str(BASE))

from mantel_test import mantel_test, pearson_upper          # maquinaria reutilizada
import taxonomy as tx

MODELS = [
    {"key": "mfcc",      "label": "MFCC",      "dim": "102d"},
    {"key": "ast",       "label": "AST",       "dim": "768d"},
    {"key": "clap",      "label": "CLAP",      "dim": "512d"},
    {"key": "beats_bio", "label": "BEATs-bio", "dim": "768d"},
    {"key": "birdnet",   "label": "BirdNET",   "dim": "1024d"},
]


def load_rows():
    return list(csv.DictReader(open(BASE / "meta/metadata.csv")))


def centroids(emb, idxs_by_sp, species):
    C = []
    for s in species:
        c = emb[idxs_by_sp[s]].mean(0)
        n = np.linalg.norm(c)
        C.append(c / n if n > 0 else c)
    return np.array(C)


def cos_d(C):
    return np.clip(1 - C @ C.T, 0, 2)


def dominant_freq(rows, idxs_by_sp, species):
    """Frecuencia dominante (mediana log2 del pico espectral) por especie."""
    freq = {}
    for s in species:
        peaks = []
        for i in idxs_by_sp[s][:15]:
            try:
                y, sr = librosa.load(str(BASE / rows[i]["file"]), sr=32000, mono=True, duration=8)
                S = np.abs(np.fft.rfft(y * np.hanning(len(y))))
                f = np.fft.rfftfreq(len(y), 1 / 32000)
                m = f > 150
                if m.any():
                    peaks.append(np.log2(f[m][np.argmax(S[m])] + 1e-9))
            except Exception:
                pass
        freq[s] = float(np.median(peaks)) if peaks else 0.0
    return freq


def partial_mantel(D_a, D_b, D_c, n_perm=9999, seed=42):
    def resid(D, Dc):
        ix = np.triu_indices_from(D, 1)
        a, c = D[ix], Dc[ix]
        b = np.polyfit(c, a, 1)
        return a - np.polyval(b, c)
    ra, rc = resid(D_a, D_c), resid(D_b, D_c)
    r_obs = np.corrcoef(ra, rc)[0, 1]
    rng = np.random.default_rng(seed)
    n = D_a.shape[0]
    cnt = 0
    ix = np.triu_indices(n, 1)
    for _ in range(n_perm):
        p = rng.permutation(n)
        Dbp = D_b[np.ix_(p, p)]
        rcp = resid(Dbp, D_c)
        if np.corrcoef(ra, rcp)[0, 1] >= r_obs:
            cnt += 1
    return r_obs, (cnt + 1) / (n_perm + 1)


def boot_delta(Da, Db, D_phylo, n=None, nb=3000, seed=7):
    rng = np.random.default_rng(seed)
    k = D_phylo.shape[0]
    ds = []
    for _ in range(nb):
        ix = rng.choice(k, k, replace=True)
        ra = pearson_upper(Da[np.ix_(ix, ix)], D_phylo[np.ix_(ix, ix)])
        rb = pearson_upper(Db[np.ix_(ix, ix)], D_phylo[np.ix_(ix, ix)])
        if np.isfinite(ra) and np.isfinite(rb):
            ds.append(ra - rb)
    ds = np.array(ds)
    return float(ds.mean()), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def main():
    rows = load_rows()
    idxs = defaultdict(list)
    for i, r in enumerate(rows):
        idxs[r["species_label"]].append(i)
    species = sorted(idxs)
    print(f"[birds] {len(rows)} clips, {len(species)} especies")
    orders = sorted(set(tx.ORDER[s] for s in species))
    print(f"[birds] órdenes ({len(orders)}): {orders}")

    # matriz filogenética: Jetz (real) si se pide y está disponible, si no taxonómica
    n = len(species)
    use_jetz = "jetz" in sys.argv
    if use_jetz:
        import jetz_phylo
        D_phylo = jetz_phylo.build_matrix(species)
        print("[birds] FILOGENIA: Jetz et al. 2012 (posterior Hackett, 100 árboles)")
    else:
        D_phylo = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                t = tx.divergence_time(species[i], species[j])
                D_phylo[i, j] = D_phylo[j, i] = t
        print("[birds] FILOGENIA: esquema taxonómico (grueso)")
    print(f"[birds] divergencias: {D_phylo[D_phylo>0].min():.0f}-{D_phylo.max():.0f} Ma")

    Dm = {}
    for m in MODELS:
        emb = np.load(BASE / f"embeddings/{m['key']}_embeddings.npy")
        Dm[m["key"]] = cos_d(centroids(emb, idxs, species))

    # Passeriformes-only
    pas = np.where([tx.ORDER[s] == "Passeriformes" for s in species])[0]
    Dp_pas = D_phylo[np.ix_(pas, pas)]

    # frecuencia dominante
    freq = dominant_freq(rows, idxs, species)
    fv = np.array([freq[s] for s in species])
    D_freq = np.abs(fv[:, None] - fv[None, :])

    out = {"n_species": n, "n_clips": len(rows), "orders": orders,
           "phylo_range": [float(D_phylo[D_phylo>0].min()), float(D_phylo.max())],
           "models": {}}

    print(f"\n{'='*70}\n  MANTEL POR MODELO (matriz completa {n} especies, {n*(n-1)//2} pares)\n{'='*70}")
    for m in MODELS:
        r, p = mantel_test(Dm[m["key"]], D_phylo, n_perm=9999, seed=42)
        rp, pp = mantel_test(Dm[m["key"]][np.ix_(pas, pas)], Dp_pas, n_perm=9999, seed=42)
        out["models"][m["key"]] = {"label": m["label"], "dim": m["dim"],
                                   "r_full": r, "p_full": p, "r2_pct": r**2*100,
                                   "r_passeriformes": rp, "p_passeriformes": pp}
        sig = "***" if p < .001 else ("**" if p < .01 else ("*" if p < .05 else "ns"))
        print(f"  {m['label']:<10}({m['dim']:>5})  r={r:+.3f} p={p:.4f} R²={r**2*100:4.1f}% {sig:>3}"
              f"   | Passeriformes-solo r={rp:+.3f} p={pp:.4f}")

    print(f"\n{'='*70}\n  ¿BATE EL ESPECIALISTA (BirdNET) A LOS GENERALISTAS? (bootstrap pareado)\n{'='*70}")
    out["paired_delta"] = {}
    for a, b in [("birdnet", "clap"), ("birdnet", "ast"), ("birdnet", "beats_bio"),
                 ("beats_bio", "ast"), ("ast", "mfcc"), ("birdnet", "mfcc")]:
        d, lo, hi = boot_delta(Dm[a], Dm[b], D_phylo)
        dist = bool(lo > 0 or hi < 0)
        out["paired_delta"][f"{a}_vs_{b}"] = {"delta_r": d, "ci": [lo, hi], "distinguishable": dist}
        print(f"  Δr({a:<9}−{b:<9}) = {d:+.3f}  CI=[{lo:+.3f},{hi:+.3f}]  "
              f"{'DISTINGUIBLE' if dist else 'no distinguible'}")

    print(f"\n{'='*70}\n  MANTEL PARCIAL (BirdNET vs filogenia | frecuencia dominante)\n{'='*70}")
    rp_simple = pearson_upper(Dm["birdnet"], D_phylo)
    r_part, p_part = partial_mantel(Dm["birdnet"], D_phylo, D_freq, n_perm=9999)
    r_bf = pearson_upper(Dm["birdnet"], D_freq)
    r_pf = pearson_upper(D_phylo, D_freq)
    out["partial_mantel_birdnet"] = {"r_simple": rp_simple, "r_partial": r_part, "p": p_part,
                                     "r_birdnet_freq": r_bf, "r_phylo_freq": r_pf,
                                     "r2_retained_pct": (r_part**2/rp_simple**2*100) if rp_simple else 0}
    print(f"  r simple={rp_simple:+.3f}  ->  r parcial={r_part:+.3f} (p={p_part:.4f})")
    print(f"  R² retenido: {out['partial_mantel_birdnet']['r2_retained_pct']:.1f}%")
    print(f"  r(BirdNET,freq)={r_bf:+.3f}  r(filo,freq)={r_pf:+.3f}")

    (BASE / "meta").mkdir(exist_ok=True)
    out["phylogeny"] = "jetz2012_hackett_posterior100" if use_jetz else "taxonomy_coarse"
    fname = "mantel_birds_jetz.json" if use_jetz else "mantel_birds.json"
    (BASE / "meta" / fname).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[birds] -> {BASE/'meta'/fname}")


if __name__ == "__main__":
    main()
