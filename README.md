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
preprint_EN.md / .tex          Manuscript (arXiv-ready)
latex_template.tex             Minimal LaTeX template used by build_latex.py
build_latex.py                 md → tex → pdf pipeline (one command)
table_S1.md                    Supplementary table (marine mammals, 32 species)
table_S2.md                    Supplementary table (birds, 20 species)
figures_en/                    Figures used in the preprint (5 PNGs)

# Marine mammal pipeline (statistical scripts — no audio, no GPU)
mantel_test.py                 1. CLAP Mantel test (produces meta/mantel_results.json)
mantel_compare.py              2. Four-model Mantel comparison (produces mantel_comparison.json)
partial_mantel.py              3. Partial Mantel controlling for dominant frequency
robustness.py                  4. Within-cetacean, dichotomy, sample-rate checks
pca_control.py                 5. Matched-dimensionality control (PCA)

# Bird pipeline (cross-taxon replication)
birds/jetz_phylo.py            Real divergence times from Jetz et al. (2012)
birds/analyze_birds.py         Bird Mantel + within-order + partial + bootstrap
                               (`python birds/analyze_birds.py jetz` for the
                                molecular phylogeny reported in the paper)

# Figure generation (all five preprint figures in one script)
preprint_figs.py               Renders figures_en/*.png used in the manuscript

# Embedding extraction (requires audio + GPU)
download_real.py               Download WMSD clips → data/
embed.py / embed_ast.py / embed_beats_bio.py    Marine mammal embeddings
birds/download_birds.py        Fetch focal clips from xeno-canto → birds/data/
birds/embed_birds.py           Bird embeddings for all five models

# Optional interactive visualisation (regenerates data/-dependent HTML)
figure1.py, dendrogram.py, reduce.py, visualize.py, make_lite.py

# Committed outputs (reproducible without re-downloading audio)
embeddings/*.npy               Marine mammal embeddings (CLAP, AST, BEATs-bio, MFCC)
meta/*.json + metadata.csv     Marine mammal results + per-clip metadata
birds/embeddings/*.npy         Bird embeddings (five models incl. BirdNET)
birds/meta/*.json              Bird results (Mantel + Jetz divergence matrix)
birds/meta/metadata.csv        Per-clip metadata
birds/jetz/output.nex          100 posterior trees pruned to the 20 species
                               (from birdtree.org, Jetz et al. 2012)
```

Raw audio (`data/`, `birds/data/`, ~1.3 GB total) and generated PDFs are
git-ignored. The embeddings and derived matrices are committed, so the
statistical analysis reproduces without any downloads and without a GPU.

## Reproducing the analysis

```bash
pip install -r requirements.txt

# 1. Marine mammal results (all use committed embeddings)
python mantel_test.py         # → meta/mantel_results.json
python mantel_compare.py      # → meta/mantel_comparison.json
python partial_mantel.py      # → meta/partial_mantel_results.json
python robustness.py          # → meta/robustness_results.json
python pca_control.py         # prints matched-dimensionality controls

# 2. Bird results (with the Jetz molecular phylogeny)
python birds/analyze_birds.py jetz    # → birds/meta/mantel_birds_jetz.json

# 3. All five preprint figures at once
python preprint_figs.py       # → figures_en/*.png
```

Every JSON is byte-for-byte identical to what is committed here — the seeds
in `mantel_test`, `mantel_compare`, `partial_mantel`, `robustness` and
`pca_control` are fixed.

## Building the preprint PDF

```bash
python build_latex.py preprint_EN.md
```

`build_latex.py` extracts the YAML header from the Markdown, maps a handful of
Unicode symbols (×, ≈, R², …) to LaTeX-safe forms, calls `pandoc` with the
minimal template `latex_template.tex`, and then runs `pdflatex` twice so the
figure references settle. The `.tex` compiles with both `pdflatex` (arXiv
default) and `lualatex`. Auxiliary files are cleaned at the end.

## Running the full pipeline from raw audio

```bash
# Marine mammals (~780 MB into data/, GPU recommended)
python download_real.py
python embed.py && python embed_ast.py && python embed_beats_bio.py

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
