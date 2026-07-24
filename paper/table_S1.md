# Table S1. Species included in the analysis

**Table S1.** The 32 marine mammal species included in the analysis, with taxonomic classification, number of audio clips, estimated dominant frequency, and data source. Species are ordered by taxonomic group and common name.

HF = Watkins Marine Mammal Sound Database curated subset (HuggingFace, `confit/wmms-parquet`).
FA = Watkins Marine Mammal Sound Database full archive (Archive.org, `watkins-marine-mammal-sound-database-full-cuts`); used to supplement species with fewer than 20 clips in the curated subset.

Dominant frequency = median peak of power spectrum across clips, on a log₂ scale (Hz). Values marked † are likely underestimates due to historical recordings sampled at 1,000–5,000 Hz (Nyquist limit ≤ 2,500 Hz); the true vocalization frequencies of these species extend to higher ranges.

Phylogenetic distances: cetacean divergence times from McGowen et al. (2020); pinniped divergence times from Berta et al. (2018); cetacean–pinniped separation fixed at 90 Myr (Dos Reis et al., 2012).

---

## Mysticeti (baleen whales)

| Common name | Scientific name | n clips | Dom. freq. (Hz) | Source |
|---|---|---|---|---|
| Bowhead Whale | *Balaena mysticetus* | 60 | 224 | HF |
| Fin Whale | *Balaenoptera physalus* | 50 | 53 | HF |
| Humpback Whale | *Megaptera novaeangliae* | 64 | 70 | HF |
| Minke Whale | *Balaenoptera acutorostrata* | 23 | 75 | HF (n=17) + FA (n=6) |
| Northern Right Whale | *Eubalaena glacialis* | 54 | 165 | HF |
| Southern Right Whale | *Eubalaena australis* | 25 | 137 | HF |

## Delphinidae (oceanic dolphins)

| Common name | Scientific name | n clips | Dom. freq. (Hz) | Source |
|---|---|---|---|---|
| Atlantic Spotted Dolphin | *Stenella frontalis* | 58 | 7,468 | HF |
| Bottlenose Dolphin | *Tursiops truncatus* | 24 | 6,490 | HF |
| Clymene Dolphin | *Stenella clymene* | 63 | 208 | HF |
| Common Dolphin | *Delphinus delphis* | 52 | 180 | HF |
| Fraser's Dolphin | *Lagenodelphis hosei* | 87 | 683 | HF |
| Risso's Dolphin | *Grampus griseus* | 67 | 849 | HF |
| Pantropical Spotted Dolphin | *Stenella attenuata* | 66 | 2,588 | HF |
| Rough-toothed Dolphin | *Steno bredanensis* | 50 | 59 † | HF |
| Spinner Dolphin | *Stenella longirostris* | 114 | 60 † | HF |
| Striped Dolphin | *Stenella coeruleoalba* | 81 | 180 | HF |
| White-beaked Dolphin | *Lagenorhynchus albirostris* | 57 | 60 † | HF |
| White-sided Dolphin | *Lagenorhynchus acutus* | 55 | 60 † | HF |

## Non-delphinid Odontoceti (other toothed whales)

| Common name | Scientific name | n clips | Dom. freq. (Hz) | Source |
|---|---|---|---|---|
| Beluga | *Delphinapterus leucas* | 50 | 44 † | HF |
| False Killer Whale | *Pseudorca crassidens* | 59 | 6,776 | HF |
| Killer Whale | *Orcinus orca* | 35 | 781 | HF |
| Long-finned Pilot Whale | *Globicephala melas* | 70 | 52 † | HF |
| Melon-headed Whale | *Peponocephala electra* | 59 | 108 | HF |
| Narwhal | *Monodon monoceros* | 50 | 60 † | HF |
| Short-finned Pilot Whale | *Globicephala macrorhynchus* | 67 | 1,915 | HF |
| Sperm Whale | *Physeter macrocephalus* | 75 | 174 | HF |

## Pinnipedia (seals and walrus)

| Common name | Scientific name | n clips | Dom. freq. (Hz) | Source |
|---|---|---|---|---|
| Bearded Seal | *Erignathus barbatus* | 37 | 319 | HF |
| Harp Seal | *Pagophilus groenlandicus* | 47 | 42 † | HF |
| Leopard Seal | *Hydrurga leptonyx* | 25 | 352 | HF (n=10) + FA (n=15) |
| Ross Seal | *Ommatophoca rossii* | 50 | 325 | HF |
| Walrus | *Odobenus rosmarus* | 38 | 341 | HF |
| Weddell Seal | *Leptonychotes weddellii* | 42 | 120 | HF (n=2) + FA (n=40) |

---

**Summary:** 32 species · 1,754 clips · n per species: min = 23 (Minke Whale), median = 55, max = 114 (Spinner Dolphin).

† Dominant frequency likely underestimated: historical Watkins recordings for these species were sampled at 1,000–5,000 Hz (Nyquist limit 500–2,500 Hz), truncating the visible frequency range. This does not affect the main results: the partial Mantel analysis (Section 2.5) showed that dominant frequency differences explain <3% of the acoustic–phylogenetic correlation.
