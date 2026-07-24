"""
Análisis de robustez del resultado principal (referenciados en el paper, Secciones 3.2/3.4/4.4):

  A. Mantel restringido a cetáceos (elimina el bloque plano de 90 Ma cetáceo-pinnípedo).
  B. ¿Cuánta varianza acústica explica solo la dicotomía cetáceo/pinnípedo?
  C. Confound de frecuencia de muestreo: ¿el coseno traza el ancho de banda de grabación?
  D. ¿Son distinguibles AST/CLAP/BEATs-bio? (bootstrap pareado de Δr de Mantel).

Uso:  python robustness.py
Salida: meta/robustness_results.json
"""

import csv
import json
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter

from mantel_test import SCIENTIFIC, TAXONOMY_GROUP, divergence_time, pearson_upper, mantel_test

BASE = Path(__file__).parent

MODELS = {
    "CLAP":      "embeddings/clap_embeddings.npy",
    "AST":       "embeddings/ast_embeddings.npy",
    "BEATs-bio": "embeddings/beats_bio_embeddings.npy",
    "MFCC":      "embeddings/mfcc_embeddings.npy",
}


def load():
    rows = list(csv.DictReader(open(BASE / "meta/metadata.csv")))
    by_sp, sr_by_sp = defaultdict(list), defaultdict(list)
    for i, r in enumerate(rows):
        by_sp[r["species_label"]].append(i)
        sr_by_sp[r["species_label"]].append(int(r["samplerate"]))
    species = sorted(by_sp)
    sci = [SCIENTIFIC.get(s, s.replace("_", " ")) for s in species]
    groups = [TAXONOMY_GROUP.get(c, "?") for c in sci]
    is_pinniped = np.array([g == "Pinnípedo" for g in groups])
    modal_sr = {s: Counter(sr_by_sp[s]).most_common(1)[0][0] for s in species}
    return rows, by_sp, species, sci, is_pinniped, modal_sr


def centroids(path, by_sp, species):
    emb = np.load(BASE / path)
    C = []
    for s in species:
        c = emb[by_sp[s]].mean(0)
        c /= np.linalg.norm(c)
        C.append(c)
    return np.array(C)


def cos_d(C):
    return np.clip(1 - C @ C.T, 0, 2)


def main():
    rows, by_sp, species, sci, is_pinniped, modal_sr = load()
    n = len(species)

    D_phylo = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            t = divergence_time(sci[i], sci[j])
            D_phylo[i, j] = D_phylo[j, i] = t

    Dm = {k: cos_d(centroids(v, by_sp, species)) for k, v in MODELS.items()}
    out = {}

    # ── A. Mantel solo cetáceos ───────────────────────────────────────────────
    cet = np.where(~is_pinniped)[0]
    Dp_cet = D_phylo[np.ix_(cet, cet)]
    out["within_cetacea"] = {"n_species": int(len(cet)),
                             "phylo_range_myr": [float(Dp_cet[Dp_cet > 0].min()), float(Dp_cet.max())]}
    print(f"[A] Cetáceos: {len(cet)} especies, rango {Dp_cet[Dp_cet>0].min():.0f}-{Dp_cet.max():.0f} Ma")
    for k in MODELS:
        Dc = Dm[k][np.ix_(cet, cet)]
        r_full, _ = mantel_test(Dm[k], D_phylo, n_perm=9999, seed=1)
        r_cet, p_cet = mantel_test(Dc, Dp_cet, n_perm=9999, seed=1)
        out["within_cetacea"][k] = {"r_full": r_full, "r_cetacea": r_cet, "p_cetacea": p_cet}
        print(f"    {k:<10} r_full={r_full:+.3f}  r_cet={r_cet:+.3f} (p={p_cet:.4f})")

    # ── B. Dicotomía cetáceo/pinnípedo ────────────────────────────────────────
    Dbin = (is_pinniped[:, None] != is_pinniped[None, :]).astype(float)
    out["dichotomy"] = {"r_phylo_dichotomy": pearson_upper(D_phylo, Dbin)}
    print(f"[B] r(filogenia, dicotomía) = {out['dichotomy']['r_phylo_dichotomy']:+.3f}")
    for k in MODELS:
        r = pearson_upper(Dm[k], Dbin)
        out["dichotomy"][k] = {"r": r, "r2_pct": r ** 2 * 100}
        print(f"    {k:<10} r(coseno, dicotomía)={r:+.3f} (R²={r**2*100:.1f}%)")

    # ── C. Confound de sample rate ────────────────────────────────────────────
    sr = np.array([modal_sr[s] for s in species], float)
    Dsr = np.abs(np.log2(sr[:, None]) - np.log2(sr[None, :]))
    out["sample_rate"] = {"r_phylo_sr": pearson_upper(D_phylo, Dsr)}
    print(f"[C] r(filogenia, |Δlog2 SR|) = {out['sample_rate']['r_phylo_sr']:+.3f}")
    for k in MODELS:
        r = pearson_upper(Dm[k], Dsr)
        out["sample_rate"][k] = {"r": r, "r2_pct": r ** 2 * 100}
        print(f"    {k:<10} r(coseno, |Δlog2 SR|)={r:+.3f} (R²={r**2*100:.1f}%)")

    # ── D. Bootstrap pareado de Δr ────────────────────────────────────────────
    rng = np.random.default_rng(7)

    def boot_delta(Da, Db, nb=3000):
        ds = []
        for _ in range(nb):
            ix = rng.choice(n, n, replace=True)
            ra = pearson_upper(Da[np.ix_(ix, ix)], D_phylo[np.ix_(ix, ix)])
            rb = pearson_upper(Db[np.ix_(ix, ix)], D_phylo[np.ix_(ix, ix)])
            if np.isfinite(ra) and np.isfinite(rb):
                ds.append(ra - rb)
        ds = np.array(ds)
        return float(ds.mean()), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))

    out["paired_bootstrap_delta_r"] = {}
    print("[D] Bootstrap pareado de Δr (CI 95% que cruza 0 = indistinguible):")
    for a, b in [("BEATs-bio", "AST"), ("BEATs-bio", "CLAP"), ("CLAP", "AST")]:
        m, lo, hi = boot_delta(Dm[a], Dm[b])
        distinguishable = bool(lo > 0 or hi < 0)
        out["paired_bootstrap_delta_r"][f"{a}_vs_{b}"] = {
            "delta_r": m, "ci_95": [lo, hi], "distinguishable": distinguishable}
        print(f"    Δr({a}-{b})={m:+.3f}  CI=[{lo:+.3f},{hi:+.3f}]  "
              f"{'distinguible' if distinguishable else 'NO distinguible'}")

    path = BASE / "meta" / "robustness_results.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[robustness] Resultados → {path}")


if __name__ == "__main__":
    main()
