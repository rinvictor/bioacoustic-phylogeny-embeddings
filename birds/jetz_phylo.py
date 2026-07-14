"""
Matriz de tiempos de divergencia REAL para las aves, a partir de la posterior de
Jetz et al. (2012) (backbone Hackett) descargada de birdtree.org/VertLife.

Lee birds/jetz/output.nex (100 árboles podados a las 20 especies), calcula la
matriz de distancias patrísticas de cada árbol, la convierte a tiempo al ancestro
común (patrística / 2, árboles ultramétricos) y promedia sobre los 100 árboles.

Provee divergence_time(a, b) y build_matrix(species) con la MISMA interfaz que
taxonomy.py, para poder intercambiarla en analyze_birds.py.

Uso: python jetz_phylo.py   (imprime resumen y guarda meta/jetz_divergence_matrix.json)
"""
import json
import numpy as np
from pathlib import Path
import dendropy

BASE = Path(__file__).parent
NEX = BASE / "jetz" / "output.nex"

# mis nombres -> etiqueta de tip en Jetz (sinónimos de 2012)
TO_JETZ = {
    "Chalcomitra amethystina": "Nectarinia amethystina",
    "Lophoceros nasutus":      "Tockus nasutus",
    "Turdus abyssinicus":      "Turdus olivaceus",
}


def _tip(species):
    # dendropy convierte '_' -> ' ' en las etiquetas por defecto
    return TO_JETZ.get(species, species)


def _load_matrix():
    trees = dendropy.TreeList.get(path=str(NEX), schema="nexus")
    taxa = [t.label for t in trees.taxon_namespace]
    n = len(taxa)
    acc = np.zeros((n, n))
    for tr in trees:
        pdm = tr.phylogenetic_distance_matrix()
        for i, ti in enumerate(trees.taxon_namespace):
            for j, tj in enumerate(trees.taxon_namespace):
                if i < j:
                    d = pdm.distance(ti, tj) / 2.0   # patrística -> tiempo al MRCA
                    acc[i, j] += d
                    acc[j, i] += d
    acc /= len(trees)
    return taxa, acc, len(trees)


_TAXA, _MAT, _NTREES = _load_matrix()
_IDX = {t: i for i, t in enumerate(_TAXA)}


def divergence_time(a, b):
    if a == b:
        return 0.0
    ta, tb = _tip(a), _tip(b)
    return float(_MAT[_IDX[ta], _IDX[tb]])


def build_matrix(species):
    n = len(species)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = divergence_time(species[i], species[j])
    return D


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(BASE))
    import taxonomy as tx
    sp = sorted(tx.SPECIES)
    D = build_matrix(sp)
    iu = np.triu_indices(len(sp), 1)
    print(f"[jetz] {_NTREES} árboles, {len(_TAXA)} tips")
    print(f"[jetz] divergencias (Ma): min={D[iu].min():.1f}  mediana={np.median(D[iu]):.1f}  max={D[iu].max():.1f}")
    # comparar con el esquema taxonómico grueso
    Dtax = np.array([[tx.divergence_time(a, b) for b in sp] for a in sp])
    r = np.corrcoef(D[iu], Dtax[iu])[0, 1]
    print(f"[jetz] correlación con matriz taxonómica gruesa: r={r:.3f}")
    print("\n  Ejemplos:")
    for a, b in [("Turdus pelios", "Turdus tephronotus"),
                 ("Turdus pelios", "Muscicapa adusta"),
                 ("Hirundo rustica", "Merops persicus"),
                 ("Turdus pelios", "Mallard" if "Mallard" in sp else "Actophilornis africanus")]:
        if a in sp and b in sp:
            print(f"    {a:24s} × {b:24s} = {divergence_time(a,b):5.1f} Ma "
                  f"(taxonómico: {tx.divergence_time(a,b):.0f})")
    out = {"n_trees": _NTREES, "species": sp, "matrix_myr": build_matrix(sp).tolist()}
    (BASE / "meta" / "jetz_divergence_matrix.json").write_text(json.dumps(out, indent=2))
    print(f"\n[jetz] -> {BASE/'meta'/'jetz_divergence_matrix.json'}")
