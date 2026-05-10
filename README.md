# fmri-forecasting

**Forecasting fMRI activation maps from neuroimaging-paper text.**

This repo benchmarks LLM-extracted task tags as a predictor of voxel-wise
brain activation against six published baselines (TF-IDF, Neurosynth,
NeuroQuery, Text2Brain, NeuroConText, GCLDA), on the NeuroStore corpus
(83 k studies, year ≥ 2020 test split). The headline result is **LLM tags
+ Multi-task Elastic-Net on design-only study text** — an interpretable
model (177 binary features) that beats much larger neural baselines on
prediction accuracy and parameter efficiency.

This repo is the **artifact** for that paper. It bundles enough code +
precomputed numbers to render the headline figure in 5 seconds, and a
full ten-script pipeline (data → train → figure) so anyone can rebuild
the result end-to-end.

---

## TL;DR — render the headline figure right now

```bash
git clone <this-repo-url> fmri-forecasting
cd fmri-forecasting

# Install dependencies (uv recommended; pip+venv also fine)
uv sync                                    # or:  pip install -e .

# Render the figure from the bundled precomputed eval JSON
uv run python src/render_figure.py
```

→ Output appears at **`results/figures/baselines_3panel.png`** (and `.pdf`).

This output is **byte-for-byte identical** to the published figure
(verified via `md5sum`).

---

## Repo layout

```
fmri-forecasting/
├── README.md                                ← you are here
├── pyproject.toml                           ← Python deps (uv-managed)
├── .env.example                             ← template for ANTHROPIC_API_KEY (LLM scripts only)
├── configs/
│   └── tag_schema.json                      ← LLM tag categories + values (v0.2 — 177 features)
├── data/
│   ├── README.md                            ← what to populate for retraining
│   ├── neurostore/study_pmids.txt           ← row order for the Y matrix
│   └── neuroquery/neuroquery_model/
│       └── mask_img.nii.gz                  ← MNI152 4 mm brain mask
├── precomputed/
│   ├── eval_results.json                    ← all 25 baseline metrics (mean_r, SE, AUC, n_test, per-study r)
│   └── sparsity_v2/
│       ├── cache/llm_tags_eval.json         ← Panel C: LLM-tag sweep at k = 1, 3, 10, 30, 100, 177
│       └── sweep_per_study_r.npz            ← Panel C: per-study r values for bootstrap CI bands
├── src/
│   │── ── data extraction (run first; outputs go to data/ + results/) ──
│   ├── download_neurostore.py               ← Stage 1a: pull 83 k studies from NeuroStore API
│   ├── download_pmc_introductions.py        ← Stage 1b: pull full-text intros from PMC OA
│   ├── build_brain_activation_maps.py       ← Stage 1c: clean coords + build per-study CBMA Y matrix
│   ├── rewrite_abstracts_design_only.py     ← Stage 2a: LLM rewrites stripping results from each abstract
│   ├── extract_llm_tags.py                  ← Stage 2b: LLM extracts 177 binary tags per design rewrite
│   ├── _tag_extraction_lib.py               ← (helper module imported by extract_llm_tags.py)
│   │── ── training (run after data is ready) ──
│   ├── train_external_baselines.py          ← Mean-map · Neurosynth · NeuroQuery (pretrained + retrained) ·
│   │                                          Text2Brain · GCLDA · LLM tags (abstract-input)
│   ├── train_llm_tag_models.py              ← TF-IDF (abstract + design) · LLM tags Ridge ·
│   │                                          LLM tags Elastic-Net  ← headline model
│   ├── train_neurocontext.py                ← NeuroConText (Mistral-7B + contrastive head); --use-rewrite for design
│   ├── compute_sparsity_sweep.py            ← Panel C parameter-efficiency sweep (LLM / TF-IDF / Neurosynth at k = 1..1000)
│   │── ── figure (run last) ──
│   └── render_figure.py                     ← Renders the 3-panel figure from eval_results.json + sweep
└── results/
    └── figures/                             ← figure output goes here
```

---

## What the figure shows

![Headline figure: 3-panel baseline comparison](results/figures/baselines_3panel.png)

Three panels, all sharing the same evaluation: per-study Pearson r between
predicted and CBMA-smoothed actual fMRI activation, on a held-out test set
of NeuroStore studies (year ≥ 2020, n ≈ 7.5–9.8 k depending on which texts
were available for each baseline).

- **(a) Input — Abstract.** 7 baselines that read full PubMed abstracts
  (which contain study results, brain-region mentions, p-values, etc.).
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

## Reproducing the figure end-to-end (no precomputed inputs)

This is the full pipeline anyone can run from a fresh `git clone` plus an
Anthropic API key plus a GPU. **Total wall time: ~24-40 hours, total cost:
~$160 in API + $0-30 in GPU rental.**

The pipeline has 8 scripts in 3 stages. Run them in order; each script's
docstring has flag-level details.

### Stage 1 — pull and preprocess raw data (~4 hrs, $0)

| Step | Script | Wall time | Output |
|---|---|---|---|
| 1a | `src/download_neurostore.py` | ~30 min | `data/neurostore/{corpus_metadata.csv, coordinates.csv, raw_studies.jsonl}` |
| 1b | `src/download_pmc_introductions.py` | ~2 hrs | `data/neurostore/corpus_metadata_enriched.csv` (+ `data/neurostore/introductions/`) |
| 1c | `src/build_brain_activation_maps.py` | ~1 hr | `data/neurostore/{coordinates_clean.csv, Y_brain_maps.npy (3.5 GB), study_pmids.txt}` |

```bash
uv run python src/download_neurostore.py
uv run python src/download_pmc_introductions.py
uv run python src/build_brain_activation_maps.py
```

### Stage 2 — LLM rewrite + tag extraction (~1 hr, ~$160)

> Needs `ANTHROPIC_API_KEY`. Copy `.env.example` to `.env` and paste your key.

| Step | Script | Wall time | Cost | Output |
|---|---|---|---|---|
| 2a | `src/rewrite_abstracts_design_only.py` | ~30 min | ~$80 | `results/neurostore_design/rewritten_abstracts.csv` |
| 2b | `src/extract_llm_tags.py` | ~30 min | ~$80 | `results/neurostore_design/tags/parsed_tags.csv` |
| 2b' | `src/extract_llm_tags.py --use-abstract` | ~30 min | ~$80 | `results/neurostore_design/tags_abstract/parsed_tags.csv` (only if you want the `llm_tags_abstract` baseline in Panel A) |

```bash
cp .env.example .env  # fill in ANTHROPIC_API_KEY
uv run python src/rewrite_abstracts_design_only.py
uv run python src/extract_llm_tags.py
uv run python src/extract_llm_tags.py --use-abstract  # optional
```

### Stage 3 — train all baselines (~17-30 hrs)

| Step | Script | Wall time | GPU | Output keys (in eval_results.json) |
|---|---|---|---|---|
| 3a | `src/train_external_baselines.py` | ~3-5 hrs | optional | mean_map, neurosynth(_design), neuroquery_(scratch_)abstract/design, text2brain_(abstract/design), gclda(_design), llm_tags_abstract |
| 3b | `src/train_llm_tag_models.py --merge` | ~10-20 min | optional | tfidf_original, tfidf_design, design_only_ridge, **design_only_enet** ← headline |
| 3c | `src/train_neurocontext.py` (×2 for both inputs) | ~12-24 hrs | **required** (≥16 GB VRAM) | neurocontext, neurocontext_design |
| 3d | `src/compute_sparsity_sweep.py` | ~30-90 min | optional | (writes to `results/neurostore_design/sparsity_v2/`) |

```bash
uv run python src/train_external_baselines.py
uv run python src/train_llm_tag_models.py --merge
uv run python src/train_neurocontext.py                  # abstract input
uv run python src/train_neurocontext.py --use-rewrite    # design-only input
uv run python src/compute_sparsity_sweep.py
```

### Stage 4 — render the figure from your freshly-trained outputs

```bash
uv run python src/render_figure.py --from-results
```

`--from-results` is a shortcut that points the script at the
`results/neurostore_design/...` paths produced by Stage 3 instead of the
bundled `precomputed/`.

---

## Skipping stages

The stages are independent if you have the inputs they need. Common
shortcuts:

- **Just want the figure?** Skip everything, run `src/render_figure.py`
  (uses bundled `precomputed/`).
- **Have the data but no API budget?** Skip Stage 2, instead symlink
  `results/neurostore_design/rewritten_abstracts.csv` and
  `results/neurostore_design/tags/parsed_tags.csv` from somewhere
  (e.g. the main `neuro-benchmark` repo). Then run Stage 3 + 4.
- **Skip NeuroConText (the slow one)?** Drop step 3c. The figure still
  renders; the two NeuroConText bars just won't appear. Total Stage 3
  drops to ~5 hrs CPU.
- **Need the data but don't want to scrape NeuroStore yourself?** A
  future release will host the input tarball on Zenodo with a DOI. For
  now you can symlink from the main `neuro-benchmark` repo (see
  [`data/README.md`](data/README.md)).

---

## External-model setup notes

- **NeuroQuery (pretrained):** auto-downloads via the `neuroquery` Python
  package on first run.
- **Text2Brain:** needs a manual one-time setup. Clone
  `https://github.com/ngohgia/text2brain` to `external/text2brain_repo/`
  and download the pretrained checkpoint + SciBERT weights into
  `external/text2brain/`. The training script will print exact missing
  paths if anything is absent.
- **NeuroConText:** auto-clones https://github.com/ghayem/NeuroConText
  on first run. Mistral-7B is fetched via `transformers` — needs a
  HuggingFace token with access to gated `mistralai/Mistral-7B-v0.1`.
- **DiFuMo atlas (Text2Brain + NeuroConText):** auto-fetched by `nilearn`.
- **GCLDA:** uses `nimare` (already in `pyproject.toml`).

---

## Verifying you reproduced the headline numbers

After running stages 1-3, your `results/neurostore_design/predictions/eval_results.json`
should match these values within rounding (small numerical jitter is
expected from the multi-task Elastic-Net's cross-validation seed and the
NeuroConText random init):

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
from the precomputed-based output (and md5-identical when run on the
same matplotlib version).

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
