# neuro-fig1-reproducer

Minimal, self-contained reproducer for the **EMNLP 3-panel baseline figure**
(LLM-tag-based brain-activation prediction vs. TF-IDF / NeuroQuery / Neurosynth /
Text2Brain / NeuroConText / GCLDA, on the NeuroStore corpus, year ≥ 2020 test split).

## Quickstart — render the figure (no training, no big data)

```bash
git clone <this-repo>
cd neuro-fig1-reproducer

# Install deps with uv (or use pip + venv if you prefer)
uv sync

# Render the 3-panel figure using the precomputed eval JSON + sparsity sweep
uv run python src/04_plot_bar.py
```

Output in `results/figures/`:

```
baselines_3panel.{png,pdf}    ← Panel (a) Abstract-input bars  •  (b) Design-input bars  •  (c) Parameter efficiency
```

The output is **byte-for-byte identical** to `figures/baselines_3panel.png` in the
main `neuro-benchmark` repo (verified via md5sum). **Total time: ~5 seconds.**

## Repo layout

```
neuro-fig1-reproducer/
├── README.md                        ← you are here
├── pyproject.toml                   ← uv-managed deps
├── configs/
│   └── tag_schema.json              ← LLM tag categories + values (v0.2)
├── data/
│   ├── README.md                    ← how to obtain the big input files
│   ├── neurostore/
│   │   └── study_pmids.txt          ← PMID order for Y matrix
│   └── neuroquery/neuroquery_model/
│       └── mask_img.nii.gz          ← MNI152 4 mm brain mask
├── precomputed/
│   ├── eval_results.json            ← all 25 model entries (mean_r, SE, AUC, n_test, per-study r_values for bootstrap CI)
│   └── sparsity_v2/
│       ├── cache/llm_tags_eval.json ← Panel C: LLM-tag sweep at k = 1, 3, 10, 30, 100, 177
│       └── sweep_per_study_r.npz    ← Panel C: per-study r values for bootstrap CI bands
├── src/
│   ├── 01_train_baselines.py        ← Mean-map, Neurosynth ×2, NeuroQuery ×4, Text2Brain ×2, GCLDA ×2, llm_tags_abstract
│   ├── 02_train_llm_tags.py         ← TF-IDF ×2 + design_only_ridge + design_only_enet
│   ├── 03_train_neurocontext.py     ← NeuroConText (Mistral-7B + contrastive); --use-rewrite for design version
│   └── 04_plot_bar.py               ← Renders the 3-panel figure from eval_results.json + sparsity sweep
└── results/
    └── figures/                     ← figure output
```

## Retraining everything from scratch

> **You need the big input files first.** See `data/README.md` for download
> instructions or how to symlink from the main `neuro-benchmark` repo.

```bash
# 1. Run all baselines except NeuroConText (~3-5 hours; longest are NeuroQuery + GCLDA)
uv run python src/01_train_baselines.py

# 2. Run LLM-tag + TF-IDF baselines (~5-15 min)
uv run python src/02_train_llm_tags.py --merge

# 3. Run NeuroConText (~12-24 hours, needs GPU + Mistral-7B HF access)
uv run python src/03_train_neurocontext.py                    # abstract input
uv run python src/03_train_neurocontext.py --use-rewrite      # design-only input

# 4. Re-render the bar from the freshly-computed JSON
uv run python src/04_plot_bar.py \
    --eval-json results/neurostore_design/predictions/eval_results.json
```

> **Panel C (parameter efficiency)** also needs the LLM-tag sparsity sweep
> (`sparsity_v2/cache/llm_tags_eval.json` + `sweep_per_study_r.npz`).
> The bundled `precomputed/sparsity_v2/` is what the figure script reads by
> default. To regenerate the sweep yourself, see `scripts/15_sparsity_curves.py`
> in the main `neuro-benchmark` repo.

All three training scripts merge their results into the same shared file:

```
results/neurostore_design/predictions/eval_results.json
```

so they can be run independently and in any order. `04_plot_bar.py` will use
whichever keys are present — missing baselines simply don't appear in the bar
plot.

### Run a subset

`01_train_baselines.py` accepts `--only` and `--skip` for subsets:

```bash
# Just Neurosynth + Text2Brain (both variants)
uv run python src/01_train_baselines.py --only neurosynth neurosynth_design text2brain_abstract text2brain_design

# Skip the slow ones
uv run python src/01_train_baselines.py --skip neuroquery_abstract neuroquery_design gclda gclda_design
```

## What the figure shows

Every baseline maps a study's text → predicted voxel-wise brain activation
(28,542 voxels in MNI152 4 mm space). Evaluation:

- **N test = 7,567 – 9,790** studies with year ≥ 2020 (varies per baseline by
  what text was available; subtitle shows the most-common N).
- **Pearson r** = mean per-study voxel-wise correlation between predicted and
  CBMA-smoothed actual map.

Three panels:

- **(a) Input — Abstract** — bar chart, 7 baselines that read full PubMed
  abstracts (which contain study results, brain-region mentions, p-values, etc.).
- **(b) Input — Study Design** — bar chart, 8 baselines that read design-only
  rewrites (results stripped). The hero result is **LLM tags (design, E-Net)** —
  gold bar with dark border, slight gap to the right to make it pop.
- **(c) Parameter efficiency** — log-x scatter. The amber line is the LLM-tag
  E-Net sweep (k = 1 → 177 features) with bootstrap-95% CI band; the four
  marker-only points are the strongest design-input neural / TF / topic
  baselines plotted at their feature counts (k = 100, 768, 768, 3,228). Dashed
  gray line is the Mean-map floor.

## License

Inherits from upstream `neuro-benchmark` (MIT).

## Provenance

This repo is a stripped-down view of [`neuro-benchmark`](https://github.com/arnaumarin/neuro-llm-fmri).
The full project includes 50+ scripts for ablations, compositional generalization,
causal-experiment validation, temporal-scaling, etc. This reproducer keeps only
what's needed for the 3-panel baseline figure.

The plotting code is lifted verbatim from `scripts/56_baselines_3panel_figure.py`
in the main repo, with paths repointed to `precomputed/`. Output verified
byte-for-byte identical via `md5sum`.

For the autoresearch tag-discovery loop, see `autoresearch_wholebrain/` in the
main repo.
