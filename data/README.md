# Data — what to put here

This repo ships only the small files needed to render the bar plot from the
**precomputed** results. To **retrain** any baseline you need the inputs
listed below. They live in the main `neuro-benchmark` repo / NeuroStore mirror
and are too large to commit (~4 GB total).

## Already in this folder

```
data/neurostore/study_pmids.txt                       (~290 KB)  — PMID order for Y matrix
data/neuroquery/neuroquery_model/mask_img.nii.gz      ( ~16 KB)  — MNI152 4 mm brain mask
```

## Need to be downloaded for retraining

| File | Size | Used by | Source |
|---|---|---|---|
| `data/neurostore/Y_brain_maps.npy` | 3.5 GB | 01, 02, 03 | NeuroStore CBMA pipeline (script `10b_prepare_neurostore_maps.py` in main repo) |
| `data/neurostore/corpus_metadata_enriched.csv` | 282 MB | 01, 02, 03 | NeuroStore download (script `08_download_neurostore.py` in main repo) |
| `data/neurostore/coordinates_clean.csv` | 66 MB | 01 (GCLDA only) | NeuroStore peak coordinates after dedup + TAL→MNI |
| `results/neurostore_design/rewritten_abstracts.csv` | 98 MB | 01, 02, 03 | Design-only LLM rewrites (script `10_design_rewrite_neurostore.py`) |
| `results/neurostore_design/tags/parsed_tags.csv` | 6 MB | 02 | LLM tag extraction (script `12_extract_tags_neurostore.py`) |
| `results/neurostore_design/tags_abstract/parsed_tags.csv` | ~6 MB | 01 (`llm_tags_abstract` only) | Same script with `--use-abstract` |

## Where to get them

The canonical source is the partner repo:

- **GitHub:** https://github.com/arnaumarin/neuro-llm-fmri  *(or wherever the main `neuro-benchmark` repo lives)*
- **Local copy on the Lambda machine:** `/lambda/nfs/new-workspace/neuro-benchmark/data/neurostore/` and `/lambda/nfs/new-workspace/neuro-benchmark/results/neurostore_design/`

Quickest setup if you have local access to the main repo:

```bash
cd /path/to/neuro-fig1-reproducer

# Symlink in the big files (no copy)
ln -s /path/to/neuro-benchmark/data/neurostore/Y_brain_maps.npy             data/neurostore/
ln -s /path/to/neuro-benchmark/data/neurostore/corpus_metadata_enriched.csv data/neurostore/
ln -s /path/to/neuro-benchmark/data/neurostore/coordinates_clean.csv        data/neurostore/

mkdir -p results/neurostore_design/tags results/neurostore_design/tags_abstract
ln -s /path/to/neuro-benchmark/results/neurostore_design/rewritten_abstracts.csv results/neurostore_design/
ln -s /path/to/neuro-benchmark/results/neurostore_design/tags/parsed_tags.csv    results/neurostore_design/tags/
ln -s /path/to/neuro-benchmark/results/neurostore_design/tags_abstract/parsed_tags.csv results/neurostore_design/tags_abstract/
```

## What you don't need

If you only want to render the figure (no retraining), you don't need any of
the above — `precomputed/eval_results.json` is bundled and `src/04_plot_bar.py`
reads it by default. See the top-level `README.md`.

## External baselines (Text2Brain, NeuroConText)

`01_train_baselines.py` and `03_train_neurocontext.py` will auto-clone /
auto-download the relevant external models on first use:

- **Text2Brain:** SciBERT + pretrained checkpoint go to `external/text2brain/`
  and `external/text2brain_repo/`. See script docstring for manual setup.
- **NeuroQuery (pretrained):** auto-fetched by the `neuroquery` package.
- **NeuroConText:** auto-clones from
  `https://github.com/ghayem/NeuroConText.git`. Mistral-7B downloaded by the
  `transformers` library on first run (~14 GB, requires HuggingFace login if
  the model is gated).
- **DiFuMo atlas:** auto-fetched by `nilearn`.
