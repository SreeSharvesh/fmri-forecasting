# fmri-forecasting

Forecasting fMRI activation maps from neuroimaging-paper text. Benchmarks
LLM-extracted task tags against TF-IDF, Neurosynth, NeuroQuery, Text2Brain,
NeuroConText, and GCLDA on the NeuroStore corpus.

## How to run

### Render the headline figure from precomputed results (~5 sec)

```bash
uv sync
uv run python src/render_figure.py
```

Output: `results/figures/baselines_3panel.png`

### Reproduce end-to-end from scratch

```bash
# 1. Pull and preprocess raw data
uv run python src/download_neurostore.py
uv run python src/download_pmc_introductions.py
uv run python src/build_brain_activation_maps.py

# 2. LLM rewrite + tag extraction (needs ANTHROPIC_API_KEY in .env)
cp .env.example .env
uv run python src/rewrite_abstracts_design_only.py
uv run python src/extract_llm_tags.py
uv run python src/extract_llm_tags.py --use-abstract

# 3. Train all baselines
uv run python src/train_external_baselines.py
uv run python src/train_llm_tag_models.py --merge
uv run python src/train_neurocontext.py
uv run python src/train_neurocontext.py --use-rewrite
uv run python src/compute_sparsity_sweep.py

# 4. Render the figure from your freshly-trained outputs
uv run python src/render_figure.py --from-results
```
