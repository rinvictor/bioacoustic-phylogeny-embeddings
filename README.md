# bioacoustic-phylogeny-embeddings

Code and derived data for the preprint

> **Phylogenetic signal in marine mammal and bird vocalizations captured by audio foundation models: the limited benefit of domain-specific pretraining.**
> Víctor Rincón Yepes (2026). *Preprint*, arXiv:XXXX.XXXXX.

We test whether audio foundation models — CLAP, AST, BEATs-bio, and the bird
specialist BirdNET — recover phylogenetic signal from animal vocalizations,
using Mantel tests against phylogenetic distance matrices. Two independent
radiations: 32 marine mammal species (Watkins MMSD) and 20 bird species
(BirdCLEF 2023 / xeno-canto, with the Jetz et al. 2012 phylogeny).

**Main findings.** Foundation-model embeddings recover strong phylogenetic
signal within cetaceans (r ≈ 0.8) and in birds at the level of orders
(AST r = 0.55, CLAP r = 0.52). MFCC features do so only weakly. Contrary to
what we expected, the domain-specialist BirdNET and the bioacoustic BEATs-bio
do not beat the general-purpose models; by point estimate they come in lower.

## Repository layout

```
mammals/                       Marine mammal pipeline
  download.py                  Fetch WMSD clips → mammals/data/
  embed.py, embed_ast.py       Extract embeddings (CLAP, AST, MFCC)
  embed_beats_bio.py           Extract BEATs-bio embeddings
  mantel_test.py               Single-model CLAP Mantel test
  partial_mantel.py            Partial Mantel controlling for dominant frequency
  robustness.py                Within-cetacean, dichotomy, sample-rate checks
  dendrogram.py, figure_mammals.py, visualize.py, make_lite.py, reduce.py
  embeddings/*.npy             Committed embeddings (CLAP, AST, BEATs-bio, MFCC)
  meta/*.json, metadata.csv    Results + per-clip metadata

birds/                         Bird pipeline (cross-taxon replication)
  download_birds.py            Fetch focal clips from xeno-canto → birds/data/
  embed_birds.py               Bird embeddings for all five models
  taxonomy.py                  20 species, family and order mappings
  jetz_phylo.py                Divergence times from Jetz et al. (2012)
  analyze_birds.py             Mantel + within-order + partial + bootstrap
  figure_birds.py              Bird-side figures
  embeddings/*.npy             Committed embeddings (5 models incl. BirdNET)
  meta/*.json, metadata.csv    Results + per-clip metadata
  jetz/output.nex              100 posterior trees pruned to the 20 species

analysis/                      Cross-taxon shared code
  mantel_compare.py            Four-model Mantel comparison for marine mammals
  pca_control.py               Matched-dimensionality control (both taxa)

paper/                         Manuscript source
  preprint_EN.md               Manuscript (with §8 Supplementary Tables inline)
  preprint_EN.tex              Generated LaTeX (arXiv-ready)
  build_latex.py               md → tex → pdf pipeline (one command)
  latex_template.tex           Minimal LaTeX template
  preprint_figs.py             Renders all 5 preprint figures
  figures_en/*.png             Committed figures used in the manuscript
  table_S1.md, table_S2.md     Standalone versions of the supplementary tables
```

Raw audio (`mammals/data/`, `birds/data/`, ~1.3 GB total) and generated PDFs
are git-ignored. The embeddings and derived matrices are committed, so the
statistical analysis reproduces without any downloads and without a GPU.

## Reproducing the analysis

```bash
pip install -r requirements.txt

# 1. Marine mammal results (all use committed embeddings)
python mammals/mantel_test.py            # → mammals/meta/mantel_results.json
python analysis/mantel_compare.py        # → mammals/meta/mantel_comparison.json
python mammals/partial_mantel.py         # → mammals/meta/partial_mantel_results.json
python mammals/robustness.py             # → mammals/meta/robustness_results.json
python analysis/pca_control.py           # prints matched-dimensionality controls

# 2. Bird results (with the Jetz molecular phylogeny)
python birds/analyze_birds.py jetz       # → birds/meta/mantel_birds_jetz.json

# 3. All five preprint figures at once
python paper/preprint_figs.py            # → paper/figures_en/*.png
```

Every JSON is byte-for-byte identical to what is committed here — the seeds
in the Mantel and bootstrap routines are fixed.

## Building the preprint PDF

```bash
cd paper
python build_latex.py preprint_EN.md
```

`build_latex.py` extracts the YAML header from the Markdown, maps a handful of
Unicode symbols (×, ≈, R², …) to LaTeX-safe forms, calls `pandoc` with the
minimal template `latex_template.tex`, and then runs `pdflatex` twice so the
figure references settle. The `.tex` compiles with both `pdflatex` (arXiv
default) and `lualatex`. Auxiliary files are cleaned at the end.

## Running the full pipeline from raw audio

```bash
# Marine mammals (~780 MB into mammals/data/, GPU recommended)
python mammals/download.py
python mammals/embed.py && python mammals/embed_ast.py && python mammals/embed_beats_bio.py

# Birds (~480 MB into birds/data/)
python birds/download_birds.py
python birds/embed_birds.py

# Then re-run the statistical pipeline above.
```

## Data sources

- **Marine mammals**: [Watkins Marine Mammal Sound Database](https://cis.whoi.edu/science/B/whalesounds/index.cfm)
  (Woods Hole Oceanographic Institution), via HuggingFace `confit/wmms-parquet`
  and Archive.org `watkins-marine-mammal-sound-database-full-cuts`.
  Divergence times: McGowen et al. (2020) and Berta et al. (2018).
- **Birds**: [xeno-canto](https://xeno-canto.org), selected through the
  BirdCLEF 2023 metadata. Divergence times: Jetz et al. (2012), via
  [birdtree.org](https://birdtree.org/).

## Requirements

Python 3.10+. See `requirements.txt`. Notes:

- `torch` should match your CUDA driver
  (`pip install torch --index-url https://download.pytorch.org/whl/cu121`).
- `avex` is on PyPI:
  `pip install avex --index-url https://pypi.org/simple/`.
- `birdnetlib` bundles the BirdNET tflite model; the code resolves its
  location automatically.

## Citing

Please cite the preprint (see `CITATION.cff` for the machine-readable form):

> Rincón Yepes, V. (2026). *Phylogenetic signal in marine mammal and bird
> vocalizations captured by audio foundation models: the limited benefit of
> domain-specific pretraining.* arXiv preprint arXiv:XXXX.XXXXX.

## Licence

- **Code** (all `.py`, `.sh`, and build scripts): MIT — see `LICENSE`.
- **Manuscript, figures, tables, embeddings, and derived data**: CC BY 4.0
  (attribution required). The Watkins recordings, xeno-canto recordings, and
  the Jetz et al. (2012) trees keep their original licenses.
