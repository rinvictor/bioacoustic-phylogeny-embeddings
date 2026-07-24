# Table S2. Bird species included in the cross-taxon replication

**Table S2.** The 20 bird species used for the avian replication, sourced as focal recordings from the BirdCLEF 2023 metadata (Kahl et al., 2023) and downloaded from xeno-canto. Pairwise divergence times were taken from the time-calibrated phylogeny of Jetz et al. (2012): a posterior sample of 100 Hackett-backbone trees, pruned to these species via birdtree.org, averaged as time since the most recent common ancestor. n = number of recordings (quality rating ≥ 2.5). † = species mapped to its Jetz (2012) tip label.

| Common name | Scientific name | Jetz (2012) tip | Family | Order | n |
|---|---|---|---|---|---|
| Barn Swallow | *Hirundo rustica* | — | Hirundinidae | Passeriformes | 35 |
| African Paradise Flycatcher | *Terpsiphone viridis* | — | Monarchidae | Passeriformes | 35 |
| African Pied Wagtail | *Motacilla aguimp* | — | Motacillidae | Passeriformes | 35 |
| African Dusky Flycatcher | *Muscicapa adusta* | — | Muscicapidae | Passeriformes | 22 |
| Amethyst Sunbird | *Chalcomitra amethystina* | *Nectarinia amethystina* † | Nectariniidae | Passeriformes | 35 |
| African Black-headed Oriole | *Oriolus larvatus* | — | Oriolidae | Passeriformes | 35 |
| Baglafecht Weaver | *Ploceus baglafecht* | — | Ploceidae | Passeriformes | 23 |
| Blue-headed Crested Flycatcher | *Elminia longicauda* | — | Stenostiridae | Passeriformes | 18 |
| Abyssinian Thrush | *Turdus abyssinicus* | *Turdus olivaceus* † | Turdidae | Passeriformes | 26 |
| African Thrush | *Turdus pelios* | — | Turdidae | Passeriformes | 35 |
| Bare-eyed Thrush | *Turdus tephronotus* | — | Turdidae | Passeriformes | 15 |
| African Emerald Cuckoo | *Chrysococcyx cupreus* | — | Cuculidae | Cuculiformes | 35 |
| Black-and-white-casqued Hornbill | *Bycanistes subcylindricus* | — | Bucerotidae | Bucerotiformes | 34 |
| African Grey Hornbill | *Lophoceros nasutus* | *Tockus nasutus* † | Bucerotidae | Bucerotiformes | 35 |
| Blue-cheeked Bee-eater | *Merops persicus* | — | Meropidae | Coraciiformes | 35 |
| African Goshawk | *Accipiter tachiro* | — | Accipitridae | Accipitriformes | 35 |
| African Fish Eagle | *Haliaeetus vocifer* | — | Accipitridae | Accipitriformes | 35 |
| African Mourning Dove | *Streptopelia decipiens* | — | Columbidae | Columbiformes | 32 |
| African Green Pigeon | *Treron calvus* | — | Columbidae | Columbiformes | 23 |
| African Jacana | *Actophilornis africanus* | — | Jacanidae | Charadriiformes | 29 |

**Summary:** 20 species · 607 recordings · 7 orders · n per species: min = 15, median = 35, max = 35.

**Divergence times (Jetz et al. 2012, Myr since MRCA):** range 9 (congeneric *Turdus*) – 83 (inter-order), median 81; the sample is weighted toward deep divergences. The molecular matrix correlates at r = 0.96 with a simpler taxonomy-rank calibration. Processing in `birds/jetz_phylo.py`.