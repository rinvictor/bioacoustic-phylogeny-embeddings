"""
Taxonomía y tiempos de divergencia para el subconjunto de aves de África oriental
(BirdCLEF 2023, grabaciones focales de xeno-canto).

Especies seleccionadas para abarcar un amplio rango filogenético: 8 órdenes, con
varios pares congenéricos/confamiliares (3 Turdus, 2 cálaos, 2 rapaces, 2 palomas,
2 monárquidos) que aportan divergencias someras, hasta cruces de orden (~80 Ma).

Tiempos de divergencia aproximados por la profundidad del clado más reciente
compartido, calibrados con filogenómica aviar:
  - Prum et al. (2015) Nature 526:569
  - Jarvis et al. (2014) Science 346:1320
  - Kuhl et al. (2021) Mol Biol Evol 38:108

NOTA: aproximación calibrada por rango taxonómico (igual que el esquema de clados
de los mamíferos marinos). Para el estudio completo se sustituiría por la posterior
de Jetz et al. (2012)/birdtree.org. Suficiente para el piloto.
"""

# scientific_name -> (común, familia, orden, grupo supraordinal)
SPECIES = {
    # --- Passeriformes ---
    "Turdus pelios":            ("African Thrush",            "Turdidae",      "Passeriformes",  "passerida"),
    "Turdus abyssinicus":       ("Abyssinian Thrush",         "Turdidae",      "Passeriformes",  "passerida"),
    "Turdus tephronotus":       ("Bare-eyed Thrush",          "Turdidae",      "Passeriformes",  "passerida"),
    "Muscicapa adusta":         ("African Dusky Flycatcher",  "Muscicapidae",  "Passeriformes",  "passerida"),
    "Chalcomitra amethystina":  ("Amethyst Sunbird",          "Nectariniidae", "Passeriformes",  "passerida"),
    "Ploceus baglafecht":       ("Baglafecht Weaver",         "Ploceidae",     "Passeriformes",  "passerida"),
    "Motacilla aguimp":         ("African Pied Wagtail",      "Motacillidae",  "Passeriformes",  "passerida"),
    "Hirundo rustica":          ("Barn Swallow",              "Hirundinidae",  "Passeriformes",  "sylvioidea"),
    "Terpsiphone viridis":      ("African Paradise Flycatcher","Monarchidae",  "Passeriformes",  "corvides"),
    "Elminia longicauda":       ("Blue-headed Crested Flycatcher","Stenostiridae","Passeriformes","sylvioidea"),
    "Oriolus larvatus":         ("African Black-headed Oriole","Oriolidae",    "Passeriformes",  "corvides"),
    # --- Cuculiformes ---
    "Chrysococcyx cupreus":     ("African Emerald Cuckoo",    "Cuculidae",     "Cuculiformes",   "otidimorphae"),
    # --- Bucerotiformes ---
    "Lophoceros nasutus":       ("African Grey Hornbill",     "Bucerotidae",   "Bucerotiformes", "afroaves"),
    "Bycanistes subcylindricus":("Black-and-white-casqued Hornbill","Bucerotidae","Bucerotiformes","afroaves"),
    # --- Coraciiformes ---
    "Merops persicus":          ("Blue-cheeked Bee-eater",    "Meropidae",     "Coraciiformes",  "afroaves"),
    # --- Accipitriformes ---
    "Haliaeetus vocifer":       ("African Fish Eagle",        "Accipitridae",  "Accipitriformes","afroaves"),
    "Accipiter tachiro":        ("African Goshawk",           "Accipitridae",  "Accipitriformes","afroaves"),
    # --- Columbiformes ---
    "Streptopelia decipiens":   ("African Mourning Dove",     "Columbidae",    "Columbiformes",  "columbaves"),
    "Treron calvus":            ("African Green Pigeon",      "Columbidae",    "Columbiformes",  "columbaves"),
    # --- Charadriiformes ---
    "Actophilornis africanus":  ("African Jacana",            "Jacanidae",     "Charadriiformes","charadriiformes"),
}

def _key(sci): return sci.replace(" ", "_")

SCI_BY_KEY = {_key(s): s for s in SPECIES}
COMMON = {s: v[0] for s, v in SPECIES.items()}
FAMILY = {s: v[1] for s, v in SPECIES.items()}
ORDER = {s: v[2] for s, v in SPECIES.items()}
SUPRA = {s: v[3] for s, v in SPECIES.items()}
GENUS = {s: s.split()[0] for s in SPECIES}

# Color por orden para figuras
GROUP = {s: ORDER[s] for s in SPECIES}
GROUP_COLOR = {
    "Passeriformes":   "#58a6ff",
    "Cuculiformes":    "#f97316",
    "Bucerotiformes":  "#a78bfa",
    "Coraciiformes":   "#3fb950",
    "Accipitriformes": "#f778ba",
    "Columbiformes":   "#e3b341",
    "Charadriiformes": "#56d4dd",
}

FAMILY_AGE = {  # familias con >1 género en el set
    "Turdidae":     12.0,
    "Bucerotidae":  20.0,
    "Accipitridae": 30.0,
    "Columbidae":   25.0,
}

# Edades (Ma) entre grupos supraordinales (Prum et al. 2015, nodos profundos de Neoaves)
SUPRA_PAIR = {
    frozenset(["passerida", "sylvioidea"]):      30.0,   # dentro de oscinos Passerida
    frozenset(["passerida", "corvides"]):        40.0,   # Passerida vs Corvides (oscino basal)
    frozenset(["sylvioidea", "corvides"]):       40.0,
    frozenset(["passerida", "afroaves"]):        62.0,   # Passeriformes vs Afroaves
    frozenset(["sylvioidea", "afroaves"]):       62.0,
    frozenset(["corvides", "afroaves"]):         62.0,
    frozenset(["passerida", "otidimorphae"]):    67.0,
    frozenset(["sylvioidea", "otidimorphae"]):   67.0,
    frozenset(["corvides", "otidimorphae"]):     67.0,
    frozenset(["passerida", "columbaves"]):      70.0,
    frozenset(["sylvioidea", "columbaves"]):     70.0,
    frozenset(["corvides", "columbaves"]):       70.0,
    frozenset(["passerida", "charadriiformes"]): 80.0,
    frozenset(["sylvioidea", "charadriiformes"]):80.0,
    frozenset(["corvides", "charadriiformes"]):  80.0,
    frozenset(["afroaves", "otidimorphae"]):     67.0,
    frozenset(["afroaves", "columbaves"]):       70.0,
    frozenset(["afroaves", "charadriiformes"]):  80.0,
    frozenset(["otidimorphae", "columbaves"]):   68.0,
    frozenset(["otidimorphae", "charadriiformes"]):80.0,
    frozenset(["columbaves", "charadriiformes"]):80.0,
}


def divergence_time(a: str, b: str) -> float:
    """Tiempo de divergencia (Ma) entre dos especies (nombre científico)."""
    if a == b:
        return 0.0
    if GENUS[a] == GENUS[b]:
        return 5.0
    if FAMILY[a] == FAMILY[b]:
        return FAMILY_AGE.get(FAMILY[a], 15.0)
    if ORDER[a] == ORDER[b]:
        # misma orden, distinta familia
        if ORDER[a] == "Passeriformes":
            sa, sb = SUPRA[a], SUPRA[b]
            if sa == sb:
                return 25.0
            return SUPRA_PAIR.get(frozenset([sa, sb]), 35.0)
        return 35.0
    # distinto orden: usar grupos supraordinales
    sa, sb = SUPRA[a], SUPRA[b]
    if sa == sb:                      # p.ej. dos Afroaves de órdenes distintos
        return 58.0
    return SUPRA_PAIR.get(frozenset([sa, sb]), 70.0)
