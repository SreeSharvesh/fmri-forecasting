# neuro-fig1-reproducer

Minimal, self-contained reproducer for the **EMNLP methods-comparison bar plot**
(LLM-tag-based brain-activation prediction vs. TF-IDF / NeuroQuery / Neurosynth /
Text2Brain / NeuroConText / GCLDA, on the NeuroStore corpus, year ≥ 2020 test split).

## Quickstart — render the figure (no training, no big data)

```bash
git clone <this-repo>
cd neuro-fig1-reproducer

# Install deps with uv (or use pip + venv if you prefer)
uv sync

# Render the bar plot using the precomputed eval JSON
uv run python src/04_plot_bar.py
```

Outputs in `results/figures/`:

```
fig2_model_comparison.{png,pdf}            ← main bar (all baselines, abstract + design grouped)
fig2_model_comparison_abstract.{png,pdf}   ← abstract-input only
fig2_model_comparison_design.{png,pdf}     ← design-only only
figure2_prediction_accuracy.{png,pdf}      ← single-panel Pearson r view
```

That's it for the figure. **Total time: ~5 seconds.**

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
│   └── eval_results.json            ← all 25 model entries (mean_r, AUC, n_test)
├── src/
│   ├── 01_train_baselines.py        ← Mean-map, Neurosynth ×2, NeuroQuery ×4, Text2Brain ×2, GCLDA ×2, llm_tags_abstract
│   ├── 02_train_llm_tags.py         ← TF-IDF ×2 + design_only_ridge + design_only_enet
│   ├── 03_train_neurocontext.py     ← NeuroConText (Mistral-7B + contrastive); --use-rewrite for design version
│   └── 04_plot_bar.py               ← Renders the bar plot from eval_results.json
└── results/
    └── figures/                     ← bar plot output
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

## What the bar plot shows

Every baseline maps a study's text → predicted voxel-wise brain activation
(28,542 voxels in MNI152 4 mm space). Evaluation:

- **N test = 7,567 – 9,790** studies with year ≥ 2020 (varies per baseline by
  what text was available).
- **Pearson r** = mean per-study voxel-wise correlation between predicted and
  CBMA-smoothed actual map.
- **AUC** = mean per-study ROC-AUC at the 50th-percentile activation threshold.

Bars are split into two groups by whether the input text contains study results
(orange — `Input: Abstract`) or has been rewritten as design-only (blue —
`Input: Study Design`). The headline result is **`design_only_enet`** (LLM tags
+ Multi-task Elastic-Net), highlighted in gold.

## License

Inherits from upstream `neuro-benchmark` (MIT).

## Provenance

This repo is a stripped-down view of [`neuro-benchmark`](https://github.com/arnaumarin/neuro-llm-fmri).
The full project includes 50+ scripts for ablations, compositional generalization,
causal-experiment validation, temporal-scaling, etc. This reproducer keeps only
what's needed for the methods-comparison bar plot.

For the autoresearch tag-discovery loop, see `autoresearch_wholebrain/` in the
main repo.
