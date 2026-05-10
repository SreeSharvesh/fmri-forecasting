# fmri-forecasting

**Forecasting fMRI activation maps from neuroimaging-paper text.**

This repo benchmarks LLM-extracted task tags as a predictor of voxel-wise
brain activation against six published baselines (TF-IDF, Neurosynth,
NeuroQuery, Text2Brain, NeuroConText, GCLDA), on the NeuroStore corpus.
The headline result is **LLM tags + Multi-task Elastic-Net on design-only
study text** — an interpretable model (177 binary features) that beats
much larger neural baselines on prediction accuracy and parameter
efficiency.

This repo is the **artifact** for that paper. It bundles enough code +
precomputed numbers to render the headline figure in 5 seconds, and full
training scripts to retrain every baseline from scratch.

---

## TL;DR — render the headline figure right now

```bash
git clone <this-repo-url> fmri-forecasting
cd fmri-forecasting

# Install dependencies (uv or pip+venv both fine; uv is recommended)
uv sync                                   # or: pip install -e .

# Render the figure from bundled precomputed eval JSON
uv run python src/05_render_figure.py
```

→ Output appears at **`results/figures/baselines_3panel.png`** (and `.pdf`).

This output is **byte-for-byte identical** to the published figure
(verified via `md5sum`).

---

## What's in this repo

```
fmri-forecasting/
├── README.md                            ← you are here
├── pyproject.toml                       ← Python deps (uv-managed)
├── configs/
│   └── tag_schema.json                  ← LLM tag categories + values (v0.2 — 177 features)
├── data/
│   ├── README.md                        ← what to put in here for retraining
│   ├── neurostore/study_pmids.txt       ← PMID order of the Y matrix
│   └── neuroquery/neuroquery_model/
│       └── mask_img.nii.gz              ← MNI152 4 mm brain mask
├── precomputed/
│   ├── eval_results.json                ← all 25 model entries (mean_r, SE, AUC, n_test, per-study r)
│   └── sparsity_v2/
│       ├── cache/llm_tags_eval.json     ← Panel C: LLM-tag sweep at k = 1, 3, 10, 30, 100, 177
│       └── sweep_per_study_r.npz        ← Panel C: per-study r values for bootstrap CI bands
├── src/
│   ├── 01_train_external_baselines.py   ← Mean-map · Neurosynth ·
│   │                                       NeuroQuery (pretrained + retrained from scratch) ·
│   │                                       Text2Brain · GCLDA · LLM tags (abstract-input)
│   ├── 02_train_llm_tag_models.py       ← TF-IDF (abstract + design) · LLM tags Ridge ·
│   │                                       LLM tags Elastic-Net  ← headline model
│   ├── 03_train_neurocontext.py         ← NeuroConText (Mistral-7B + contrastive head)
│   ├── 04_compute_sparsity_sweep.py     ← Panel C: parameter-efficiency sweep
│   │                                       (LLM tags / TF-IDF / Neurosynth at k = 1..1000)
│   └── 05_render_figure.py              ← Renders the 3-panel figure from eval_results.json
└── results/
    └── figures/                         ← figure output goes here
```

---

## What the figure shows

![Headline figure: 3-panel baseline comparison](results/figures/baselines_3panel.png)

Three panels, all sharing the same evaluation: per-study Pearson r between
predicted and CBMA-smoothed actual fMRI activation, on a held-out test set
of NeuroStore studies (year ≥ 2020, n ≈ 7.5–9.8 k depending on which texts
were available for each baseline).

- **(a) Input — Abstract.** 7 baselines that read full PubMed abstracts
  (containing study results, brain-region mentions, p-values, etc.).
  Reference / sanity-check group.
- **(b) Input — Study Design.** 8 baselines reading **design-only**
  rewrites (results stripped — see [Why design-only?](#why-design-only)
  below). The hero result is **LLM tags (design, E-Net)** — gold bar with
  dark border, slight gap to its right to make it pop.
- **(c) Parameter efficiency.** Log-x scatter. Amber line is the LLM-tag
  E-Net sweep (k = 1 → 177 features) with bootstrap-95 % CI band; the four
  marker-only points are the strongest design-input neural / TF / topic
  baselines plotted at their feature counts (k = 100, 768, 768, 3 228).
  Dashed gray line is the Mean-map floor.

### Why design-only?

Standard neuroimaging-paper abstracts mention specific brain regions in
their *Results* section ("...we observed activation in the right
amygdala..."), which leaks the answer to any model trained on them. We
use an LLM to rewrite each abstract as a **design-only** description
(stimuli, paradigm, population — no results). The headline LLM-tags model
predicts brain activation **purely from study design**, which is the
conceptually-meaningful task.

---

## Reproducing the figure from scratch — can it be done?

**Short answer: yes, end-to-end, but it requires the input data (~4 GB)
which is too large for git.** See **[Step 0](#step-0--obtain-the-input-data)**.

### Cost / time budget for full from-scratch reproduction

| Stage | Wall time | $ | GPU |
|---|---|---|---|
| **0. Obtain inputs** (download / symlink) | 5 min – 4 hrs (depending on network) | $0 | – |
| **1. External baselines** (`01_train_external_baselines.py`) | ~3-5 hrs | $0 | optional (CUDA speeds up himalaya RidgeCV; SciBERT for Text2Brain) |
| **2. LLM tag + TF-IDF baselines** (`02_train_llm_tag_models.py`) | ~10-20 min | $0 | optional |
| **3. NeuroConText** (`03_train_neurocontext.py`, both variants) | ~12-24 hrs (one A100) | $0 if you have a local GPU; ~$30 on rented A100 | required (Mistral-7B in fp16 needs ≥ 16 GB VRAM) |
| **4. Sparsity sweep** (`04_compute_sparsity_sweep.py`) | ~30-90 min | $0 | optional |
| **5. Render figure** (`05_render_figure.py --from-results`) | 5 sec | $0 | – |

**Total wall time: ~16-30 hours.** The bottlenecks are NeuroConText
training and the sequential NeuroQuery prediction loop. Everything except
NeuroConText runs fine on CPU.

If you want to retrain LLM tag extraction itself (i.e. starting from raw
NeuroStore abstracts, not the precomputed `parsed_tags.csv`), add ~$160
in Anthropic API costs and ~30 min wall time using
`scripts/12_extract_tags_neurostore.py` from the main `neuro-benchmark`
repo. *Most reviewers will skip this step and just symlink the
precomputed tag CSV.*

---

### Step 0 — obtain the input data

The full data dependency is laid out in **[`data/README.md`](data/README.md)**.
Quick summary of the 6 input files that retraining needs:

| File | Size | Used by |
|---|---|---|
| `data/neurostore/Y_brain_maps.npy` | 3.5 GB | 01, 02, 03, 04 |
| `data/neurostore/corpus_metadata_enriched.csv` | 282 MB | 01, 02, 03, 04 |
| `data/neurostore/coordinates_clean.csv` | 66 MB | 01 (GCLDA only) |
| `results/neurostore_design/rewritten_abstracts.csv` | 98 MB | 01, 02, 03, 04 |
| `results/neurostore_design/tags/parsed_tags.csv` | 6 MB | 02, 04 |
| `results/neurostore_design/tags_abstract/parsed_tags.csv` | 6 MB | 01 (`llm_tags_abstract` only) |

**These are not in this repo.** Two ways to get them:

1. **(Easiest, if you have local access to the main repo.)** Symlink:
   ```bash
   ln -s /path/to/neuro-benchmark/data/neurostore/Y_brain_maps.npy             data/neurostore/
   ln -s /path/to/neuro-benchmark/data/neurostore/corpus_metadata_enriched.csv data/neurostore/
   ln -s /path/to/neuro-benchmark/data/neurostore/coordinates_clean.csv        data/neurostore/
   mkdir -p results/neurostore_design/tags results/neurostore_design/tags_abstract
   ln -s /path/to/neuro-benchmark/results/neurostore_design/rewritten_abstracts.csv         results/neurostore_design/
   ln -s /path/to/neuro-benchmark/results/neurostore_design/tags/parsed_tags.csv            results/neurostore_design/tags/
   ln -s /path/to/neuro-benchmark/results/neurostore_design/tags_abstract/parsed_tags.csv   results/neurostore_design/tags_abstract/
   ```
2. **(If you don't have the main repo.)** Run the data-prep pipeline yourself
   from the [main `neuro-benchmark` repo](https://github.com/arnaumarin/neuro-llm-fmri):
   - `scripts/08_download_neurostore.py` — pulls 82 k studies from NeuroStore API (~30 min)
   - `scripts/09_download_introductions.py` — pulls full-text intros from PMC OA (~2 hrs)
   - `scripts/10b_prepare_neurostore_maps.py` — builds `Y_brain_maps.npy` (~1 hr)
   - `scripts/10_design_rewrite_neurostore.py` — design-only rewrites via Anthropic Haiku (~30 min, ~$80 API)
   - `scripts/12_extract_tags_neurostore.py` — tag extraction via Haiku (~30 min, ~$80 API)
   - `scripts/12_extract_tags_neurostore.py --use-abstract` — tag extraction on raw abstracts (~30 min, ~$80 API)

> A future release will host the data tarball on Zenodo with a DOI for
> reviewer convenience. For now option 1 is the recommended path.

### Step 1 — train all the external baselines

```bash
uv run python src/01_train_external_baselines.py
```

Trains: **Mean-map** (trivial floor), **Neurosynth** (χ² meta-analysis,
abstract + design), **NeuroQuery (pretrained)** (their published model on
both inputs), **NeuroQuery (retrained from scratch)** (TF-IDF + SVD
smoothing + voxel-wise RidgeCV; abstract + design), **Text2Brain**
(SciBERT + their pretrained checkpoint; abstract + design), **GCLDA**
(joint topic model via NiMARE; abstract + design), **LLM tags (abstract)**
(Ridge on abstract-extracted tags).

Subset flags:

```bash
uv run python src/01_train_external_baselines.py --only neurosynth neurosynth_design
uv run python src/01_train_external_baselines.py --skip neuroquery_abstract neuroquery_design gclda gclda_design
```

External-model setup notes:

- **NeuroQuery (pretrained)** auto-downloads via the `neuroquery` package
  on first run.
- **Text2Brain** needs a manual one-time setup: clone
  `https://github.com/ngohgia/text2brain` to `external/text2brain_repo/`,
  download the pretrained checkpoint and SciBERT weights into
  `external/text2brain/`. Script will print the exact missing paths.
- **GCLDA** requires `nimare` (already in `pyproject.toml`).

Output: appended to `results/neurostore_design/predictions/eval_results.json`.

### Step 2 — train the LLM-tag headline model + TF-IDF controls

```bash
uv run python src/02_train_llm_tag_models.py --merge
```

Trains: **TF-IDF (original abstract)**, **TF-IDF (design-only)**, **LLM
tags (design, Ridge)**, **LLM tags (design, Elastic-Net)** ← headline.

The `--merge` flag merges into the existing eval JSON instead of
overwriting (so it keeps results from step 1).

### Step 3 — train NeuroConText (the strongest neural baseline)

```bash
uv run python src/03_train_neurocontext.py                 # abstract input
uv run python src/03_train_neurocontext.py --use-rewrite   # design-only input
```

Auto-clones https://github.com/ghayem/NeuroConText, fetches Mistral-7B
via `transformers` (gated — needs a HuggingFace token with access to
`mistralai/Mistral-7B-v0.1`), trains the contrastive + reconstruction
heads for 50 epochs.

### Step 4 — compute the parameter-efficiency sweep (Panel C)

```bash
uv run python src/04_compute_sparsity_sweep.py
```

For each of LLM tags / TF-IDF (design) / Neurosynth: build feature
matrix → rank features by greedy multi-task OMP on PCA-reduced Y_train →
refit Ridge at k ∈ {1, 3, 10, 30, 100, 300, 1000, all} → record per-study r.

Output: `results/neurostore_design/sparsity_v2/{cache/, sweep_results.csv, sweep_per_study_r.npz}`.

### Step 5 — render the figure from your freshly-trained outputs

```bash
uv run python src/05_render_figure.py --from-results
```

`--from-results` is a shortcut that points the script at the
`results/neurostore_design/...` paths produced by steps 1-4 instead of
the bundled `precomputed/`.

---

## Verifying you reproduced the headline numbers

After running steps 1-4, your `results/neurostore_design/predictions/eval_results.json`
should match these values within rounding (small numerical jitter is
expected from the multi-task Elastic-Net's cross-validation seed):

| Method | Pearson r |
|---|---|
| **LLM tags (design, E-Net)** ← headline | **0.078** |
| LLM tags (design, Ridge) | 0.068 |
| NeuroConText (design) | 0.077 |
| Text2Brain (design) | 0.071 |
| Neurosynth (design) | 0.071 |
| Mean-map (floor) | 0.066 |
| NeuroQuery-scratch (design) | 0.060 |
| GCLDA (design) | 0.042 |
| TF-IDF (design) | 0.030 |

The rendered `baselines_3panel.png` should be visually indistinguishable
from `precomputed/`-based output (and md5-identical when run on the same
machine and matplotlib version).

---

## Citation

```bibtex
@inproceedings{TODO,
    title  = {TODO — paper title},
    author = {TODO — author list},
    year   = {2026},
    booktitle = {EMNLP 2026},
}
```

This artifact derives from the larger
[`neuro-benchmark`](https://github.com/arnaumarin/neuro-llm-fmri) project,
which contains 50+ scripts for ablations, compositional-generalization
checks, causal-experiment validation, and temporal-scaling analyses.

## License

MIT.
