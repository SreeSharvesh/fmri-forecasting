"""
All baselines on NeuroStore — unified, end-to-end pipeline.

Time split (default 2020). Override with --split-year YYYY.
   train: year < SPLIT_YEAR
   test : year >= SPLIT_YEAR

Baselines included:
  1. Mean-map                           — trivial baseline
  2. Neurosynth                         — χ² meta-analysis (vectorized)
  3. NeuroQuery (abstract)              — pretrained, parallelized prediction
  4. NeuroQuery (study design)          — same pretrained model on study-design text
  5. Text2Brain (abstract)              — SciBERT+Ridge on DiFuMo (Text2Brain's architecture)
  6. Text2Brain (study design)          — SciBERT+Ridge on DiFuMo
  7. LLM tags (abstract) + Ridge        — uses existing extractions (auto-extract if missing)
  8. LLM tags (study design) + Ridge    — already in eval_results.json
  9. LLM tags (study design) + E-Net    — already in eval_results.json
  10. GCLDA                             — joint topic model (NiMARE)
  11. NeuroConText                      — separate (script 22, needs 8h GPU)

Run:
    # Full pipeline (~3-5 hrs; longest parts: NeuroQuery prediction, GCLDA)
    uv run python scripts/19_all_baselines.py

    # Run only specific baselines
    uv run python scripts/19_all_baselines.py --only neurosynth neuroquery_abstract

    # Skip some
    uv run python scripts/19_all_baselines.py --skip gclda text2brain_abstract

Output:
    results/neurostore_design/predictions/eval_results.json  (updated in place)
"""

import argparse
import json
import os
import pickle
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
MASK_PATH    = ROOT / "data" / "neuroquery" / "neuroquery_model" / "mask_img.nii.gz"
META_CSV     = ROOT / "data" / "neurostore" / "corpus_metadata_enriched.csv"
Y_CACHE      = ROOT / "data" / "neurostore" / "Y_brain_maps.npy"
PMID_ORDER   = ROOT / "data" / "neurostore" / "study_pmids.txt"
COORDS_CSV   = ROOT / "data" / "neurostore" / "coordinates_clean.csv"
REWRITE_CSV  = ROOT / "results" / "neurostore_design" / "rewritten_abstracts.csv"
TAGS_DESIGN_CSV   = ROOT / "results" / "neurostore_design" / "tags" / "parsed_tags.csv"
TAGS_ABSTRACT_CSV = ROOT / "results" / "neurostore_design" / "tags_abstract" / "parsed_tags.csv"
EVAL_JSON    = ROOT / "results" / "neurostore_design" / "predictions" / "eval_results.json"
EVAL_JSON.parent.mkdir(parents=True, exist_ok=True)
# Reassigned in main() when --split-year != 2020 so the 2020 cache is preserved.

# Cache for Mistral/SciBERT embeddings
EMBED_CACHE = ROOT / "results" / "neurostore_design" / "embeddings"
EMBED_CACHE.mkdir(parents=True, exist_ok=True)

SPLIT_YEAR = 2020

AVAILABLE = [
    "mean_map",
    "neurosynth", "neurosynth_design",
    "neuroquery_abstract", "neuroquery_design",
    "neuroquery_scratch_abstract", "neuroquery_scratch_design",  # NEW: retrained from scratch
    "text2brain_abstract", "text2brain_design",
    "llm_tags_abstract",
    "gclda", "gclda_design",                                      # NEW: gclda design-only
]


# ═══════════════════════════════════════════════════════════════════════════════
# SHARED UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def load_common():
    """Load Y, PMIDs, metadata, time split."""
    Y = np.load(str(Y_CACHE))
    pmids = [line.strip() for line in open(PMID_ORDER)]
    meta = pd.read_csv(META_CSV, dtype={"pmid": str, "study_id": str, "pmcid": str})
    pmid_to_year = dict(zip(meta["pmid"].astype(str), meta["year"]))
    years = np.array([pmid_to_year.get(p, 2000) for p in pmids])
    train_mask = years < SPLIT_YEAR
    test_mask = years >= SPLIT_YEAR
    print(f"  Y: {Y.shape}  |  train={train_mask.sum()}  test={test_mask.sum()}")
    return Y, pmids, meta, years, train_mask, test_mask


def evaluate_predictions(Y_test, Y_pred, label: str) -> dict:
    """Standard evaluation: per-study voxel-wise r + AUC."""
    Y_pred = np.asarray(Y_pred, dtype=np.float32)
    r_vals, auc_vals = [], []
    thresh = np.percentile(Y_test, 50, axis=1, keepdims=True)
    Y_bin = (Y_test > thresh).astype(np.int32)
    for i in range(len(Y_test)):
        a, p = Y_test[i], Y_pred[i]
        if a.std() > 1e-8:
            r_vals.append(float(np.corrcoef(a, p)[0, 1]) if p.std() > 1e-8 else 0.0)
        b = Y_bin[i]
        if 0 < b.sum() < len(b):
            try:
                auc_vals.append(float(roc_auc_score(b, p)))
            except Exception:
                pass
    r = np.array(r_vals)
    result = {
        "label": label,
        "mean_r": float(np.mean(r)),
        "se_r": float(np.std(r) / np.sqrt(len(r))),
        "median_r": float(np.median(r)),
        "mean_auc": float(np.mean(auc_vals)) if auc_vals else 0.5,
        "r_values": r.tolist(),
        "n_test": len(Y_test),
    }
    print(f"  [{label}]  mean_r={result['mean_r']:.4f}  "
          f"se={result['se_r']:.4f}  AUC={result['mean_auc']:.4f}")
    return result


def fit_ridge(X_train, Y_train, label=""):
    try:
        from himalaya.ridge import RidgeCV
        model = RidgeCV(alphas=np.logspace(-3, 10, 20))
        model.fit(X_train, Y_train)
    except Exception:
        from sklearn.linear_model import RidgeCV as SkRidgeCV
        model = SkRidgeCV(alphas=np.logspace(-3, 10, 20))
        model.fit(X_train, Y_train)
    return model


def load_existing_results() -> dict:
    if EVAL_JSON.exists():
        return json.loads(EVAL_JSON.read_text())
    return {}


def save_results(results: dict):
    results["updated"] = datetime.now().isoformat()
    EVAL_JSON.write_text(json.dumps(results, indent=2))
    print(f"  ✓ Saved {EVAL_JSON}")


def get_texts(pmids, meta, use_design: bool):
    """Return list of texts (abstracts or study-design rewrites) per pmid."""
    if use_design:
        rewrite_df = pd.read_csv(REWRITE_CSV, dtype={"pmid": str})
        pmid_to_text = dict(zip(rewrite_df["pmid"].astype(str),
                                rewrite_df["text_design_only"].astype(str).fillna("")))
    else:
        pmid_to_text = dict(zip(meta["pmid"].astype(str),
                                meta["abstract"].astype(str).fillna("")))
    return [pmid_to_text.get(p, "") for p in pmids]


def encode_scibert(texts, cache_name: str, model_name="allenai/scibert_scivocab_uncased"):
    """SciBERT mean-pooled embeddings. Cached on disk."""
    cache = EMBED_CACHE / f"{cache_name}.npy"
    if cache.exists():
        print(f"  Using cached embeddings: {cache}")
        return np.load(str(cache))

    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
    except ImportError:
        print("  torch/transformers missing — uv add torch transformers")
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Encoding {len(texts)} texts with SciBERT on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    batch_size = 64 if device == "cuda" else 8
    embeddings = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="SciBERT"):
            batch = texts[i:i+batch_size]
            enc = tokenizer(batch, return_tensors="pt", truncation=True,
                            padding=True, max_length=512).to(device)
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
            embeddings.append(emb.cpu().float().numpy())
    embeddings = np.concatenate(embeddings, axis=0)
    np.save(str(cache), embeddings)
    return embeddings


# ═══════════════════════════════════════════════════════════════════════════════
# 1. MEAN-MAP
# ═══════════════════════════════════════════════════════════════════════════════

def run_mean_map(Y, pmids, meta, train_mask, test_mask):
    print("\n── Mean-map baseline ──")
    Y_pred = np.tile(Y[train_mask].mean(axis=0), (test_mask.sum(), 1))
    return evaluate_predictions(Y[test_mask], Y_pred, "Mean-map")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. NEUROSYNTH (χ² style, vectorized)
# ═══════════════════════════════════════════════════════════════════════════════

def run_neurosynth(Y, pmids, meta, train_mask, test_mask, use_design: bool = False):
    label = "Neurosynth (study design)" if use_design else "Neurosynth"
    print(f"\n── {label} (χ²) ──")
    from sklearn.feature_extraction.text import CountVectorizer

    texts = get_texts(pmids, meta, use_design=use_design)
    vec = CountVectorizer(max_features=3228, min_df=10, max_df=0.95,
                          stop_words="english", binary=True)
    X = vec.fit_transform(texts).toarray().astype(np.float32)
    print(f"  Features: {X.shape}")

    X_train, Y_train = X[train_mask], Y[train_mask]
    pos_sums = X_train.T @ Y_train
    neg_sums = (1 - X_train).T @ Y_train
    n_pos = X_train.sum(axis=0, keepdims=True).T.clip(min=1)
    n_neg = (1 - X_train).sum(axis=0, keepdims=True).T.clip(min=1)
    term_maps = pos_sums / n_pos - neg_sums / n_neg

    rare = (n_pos < 5).flatten() | (n_neg < 5).flatten()
    term_maps[rare] = 0

    X_test = X[test_mask]
    X_norm = X_test / (X_test.sum(axis=1, keepdims=True) + 1e-8)
    Y_pred = X_norm @ term_maps + Y_train.mean(axis=0)
    return evaluate_predictions(Y[test_mask], Y_pred, label)


# ═══════════════════════════════════════════════════════════════════════════════
# 3-4. NEUROQUERY (pretrained, parallel prediction)
# ═══════════════════════════════════════════════════════════════════════════════

def run_neuroquery(Y, pmids, meta, train_mask, test_mask, use_design: bool):
    label = "NeuroQuery (study design)" if use_design else "NeuroQuery (abstract)"
    print(f"\n── {label} ──")
    try:
        from neuroquery import fetch_neuroquery_model
        from neuroquery.encoding import NeuroQueryModel
    except ImportError:
        print("  neuroquery not installed — uv add neuroquery")
        return None

    texts = get_texts(pmids, meta, use_design=use_design)
    print(f"  Loading NeuroQuery pretrained model ...")
    nq_model = NeuroQueryModel.from_data_dir(fetch_neuroquery_model())

    from nilearn.maskers import NiftiMasker
    from nilearn.image import resample_to_img
    our_mask = nib.load(str(MASK_PATH))
    our_masker = NiftiMasker(mask_img=our_mask, standardize=False, verbose=0)
    our_masker.fit()

    test_idx = np.where(test_mask)[0]
    Y_pred = np.zeros((len(test_idx), Y.shape[1]), dtype=np.float32)

    # Test that nq_model works once first
    test_text = texts[test_idx[0]] if texts[test_idx[0]].strip() else "brain"
    try:
        test_result = nq_model(test_text)
        test_img = resample_to_img(test_result["brain_map"], our_mask,
                                    interpolation="continuous")
        test_vec = np.asarray(our_masker.transform(test_img)).flatten()
        print(f"  Sanity check: first prediction nonzero={(test_vec != 0).sum()}, max={test_vec.max():.4f}")
    except Exception as e:
        print(f"  SANITY CHECK FAILED: {e}")
        import traceback; traceback.print_exc()
        return None

    # nq_model is not thread-safe (calls internal state), use sequential
    print(f"  Predicting {len(test_idx)} studies (sequential, ~20 min) ...")
    n_errors = 0
    for i, idx in enumerate(tqdm(test_idx, desc="NeuroQuery")):
        text = texts[idx] if texts[idx].strip() else "brain"
        try:
            result = nq_model(text)
            nq_img_resampled = resample_to_img(result["brain_map"], our_mask,
                                                interpolation="continuous")
            Y_pred[i] = np.asarray(our_masker.transform(nq_img_resampled)).flatten()
        except Exception as e:
            n_errors += 1
            if n_errors < 3:
                print(f"\n  Error on text[{idx}]: {e}")
    if n_errors:
        print(f"  Total errors: {n_errors}/{len(test_idx)}")

    return evaluate_predictions(Y[test_mask], Y_pred, label)


# ═══════════════════════════════════════════════════════════════════════════════
# 5-6. TEXT2BRAIN (SciBERT + Ridge on DiFuMo — faithful to their architecture)
# ═══════════════════════════════════════════════════════════════════════════════

def get_difumo_atlas():
    """Get DiFuMo atlas projected to our mask space. Cached."""
    cache = EMBED_CACHE / "difumo_atlas_matrix.npy"
    if cache.exists():
        return np.load(str(cache))
    from nilearn.datasets import fetch_atlas_difumo
    from nilearn.image import resample_to_img
    from nilearn.maskers import NiftiMasker
    atlas = fetch_atlas_difumo(dimension=1024, resolution_mm=3)
    our_mask = nib.load(str(MASK_PATH))
    atlas_resampled = resample_to_img(atlas["maps"], our_mask, interpolation="continuous")
    masker = NiftiMasker(mask_img=our_mask, standardize=False, verbose=0)
    masker.fit()
    atlas_matrix = np.asarray(masker.transform(atlas_resampled))  # (1024, n_voxels)
    np.save(str(cache), atlas_matrix)
    return atlas_matrix


def run_text2brain(Y, pmids, meta, train_mask, test_mask, use_design: bool):
    """
    Text2Brain: pretrained model from https://github.com/ngohgia/text2brain
    Loads their Text2BrainModel with best_loss.pth weights, runs inference,
    resamples 46x55x46 output → our mask space.

    Requires files in external/text2brain/:
      - text2brain_checkpoint.pth   (pretrained weights)
      - scibert_scivocab_uncased/   (SciBERT tokenizer/weights)
      - (we also clone their repo into external/text2brain_repo for model code)
    """
    label = "Text2Brain (study design)" if use_design else "Text2Brain (abstract)"
    print(f"\n── {label} ──")

    T2B_ROOT = ROOT / "external" / "text2brain"
    T2B_REPO = ROOT / "external" / "text2brain_repo"
    CKPT     = T2B_ROOT / "text2brain_checkpoint.pth"
    SCIBERT  = T2B_ROOT / "scibert_scivocab_uncased"

    # Check files
    missing = []
    if not CKPT.exists(): missing.append(str(CKPT))
    if not SCIBERT.exists(): missing.append(str(SCIBERT))
    if not (T2B_REPO / "models" / "text2brain_model.py").exists():
        missing.append(f"{T2B_REPO} (git clone required)")
    if missing:
        print(f"  Missing: {missing}")
        return None

    try:
        import torch
    except ImportError:
        print("  torch missing — uv add torch transformers")
        return None

    # Add their repo to import path for Text2BrainModel
    sys.path.insert(0, str(T2B_REPO))
    try:
        from models.text2brain_model import Text2BrainModel
    except ImportError as e:
        print(f"  Could not import Text2BrainModel: {e}")
        return None
    finally:
        # Keep path for later
        pass

    # Build model (same params as their predict.py)
    print(f"  Loading Text2Brain pretrained weights ...")
    model = Text2BrainModel(
        out_channels=1,
        fc_channels=64,
        decoder_filters=32,
        pretrained_bert_dir=str(SCIBERT),
        drop_p=0.55,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(str(CKPT), map_location=device)["state_dict"]
    # Strip keys from older BERT versions that don't exist in newer transformers
    state_dict = {k: v for k, v in state_dict.items()
                  if "position_ids" not in k}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Missing keys ({len(missing)}): {missing[:3]}...")
    if unexpected:
        print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:3]}...")

    # Monkey-patch: newer transformers returns an object, not a tuple.
    # Must bind as method so nn.Module's __call__ dispatch picks it up.
    import types
    from torch.nn.utils.rnn import pad_sequence
    def _patched_forward(self, texts):
        batch = [self._tokenize(x) for x in texts]
        in_mask = self._pad_mask(batch, batch_first=True)
        in_ = pad_sequence(batch, batch_first=True)
        if torch.cuda.is_available():
            in_ = in_.cuda()
            in_mask = in_mask.cuda()
        out = self.encoder(in_, attention_mask=in_mask, return_dict=True)
        embedding = out.pooler_output  # (batch, 768)
        x = self.dropout(embedding)
        x = self.fc(x)
        x = self.dropout(x)
        x = self.relu(x)
        decoder_tensor_shape = [-1, self.fc_channels] + self.decoder_input_shape
        x = x.view(decoder_tensor_shape)
        return self.decoder(x)
    model.forward = types.MethodType(_patched_forward, model)

    model.eval()
    model.to(device)

    # Get texts
    texts = get_texts(pmids, meta, use_design=use_design)

    # Inference on test set
    test_idx = np.where(test_mask)[0]
    print(f"  Predicting {len(test_idx)} test studies ...")

    # Build affine for their output
    affine = np.array([[4., 0., 0., -90.],
                       [0., 4., 0., -126.],
                       [0., 0., 4., -72.],
                       [0., 0., 0., 1.]])

    from nilearn.image import resample_to_img
    from nilearn.maskers import NiftiMasker
    our_mask = nib.load(str(MASK_PATH))
    our_masker = NiftiMasker(mask_img=our_mask, standardize=False, verbose=0)
    our_masker.fit()

    # Text2Brain expects tuples; their model handles batches internally via tokenizer
    Y_pred = np.zeros((len(test_idx), Y.shape[1]), dtype=np.float32)

    # Sanity check first
    test_text = texts[test_idx[0]].replace("/", "")[:2000] or "brain"
    try:
        with torch.no_grad():
            pred = model((test_text,)).cpu().numpy().squeeze(axis=(0, 1))
        print(f"  Sanity check: model output shape={pred.shape}, max={pred.max():.4f}")
    except Exception as e:
        print(f"  SANITY CHECK FAILED: {e}")
        import traceback; traceback.print_exc()
        return None

    n_errors = 0
    with torch.no_grad():
        for i, idx in enumerate(tqdm(test_idx, desc="Text2Brain")):
            text = texts[idx].replace("/", "")[:2000] or "brain"
            try:
                pred = model((text,)).cpu().numpy().squeeze(axis=(0, 1))
                vol_data = np.zeros((46, 55, 46), dtype=np.float32)
                vol_data[3:-3, 3:-4, :-6] = pred

                pred_img = nib.Nifti1Image(vol_data, affine)
                pred_resampled = resample_to_img(pred_img, our_mask,
                                                  interpolation="continuous")
                Y_pred[i] = np.asarray(our_masker.transform(pred_resampled)).flatten()
            except Exception as e:
                n_errors += 1
                if n_errors < 3:
                    print(f"\n  Error on text[{idx}]: {e}")
    if n_errors:
        print(f"  Total errors: {n_errors}/{len(test_idx)}")

    return evaluate_predictions(Y[test_mask], Y_pred, label)


# ═══════════════════════════════════════════════════════════════════════════════
# NeuroQuery, retrained FROM SCRATCH on our (NeuroStore design-only) corpus
#
# We replicate NeuroQuery's prediction architecture in full:
#     1. TF-IDF over the chosen text source (vocab learned on the training set)
#     2. Semantic smoothing  X_smooth = (1-α) X + α (X V V^T) with V learned
#         via TruncatedSVD on the term-document matrix (matches NQ's V.npy
#         construction style; 300 dims)
#     3. Feature selection — top-k features by mean |Pearson correlation| with
#         the per-voxel target Y on the training set (NQ used a different
#         selection rule, but this captures the same goal: keep only terms
#         that have any evidence of predicting brain activation)
#     4. Voxel-wise RidgeCV (himalaya, per-voxel α) → 28,542 voxels
#
# This is a faithful reproduction of NQ's regression pipeline trained on our
# corpus, in contrast to `run_neuroquery` which uses NeuroQuery's *pretrained*
# weights (which were trained on full PubMed abstracts and are therefore
# out-of-distribution for design-only inputs).
# ═══════════════════════════════════════════════════════════════════════════════
def run_neuroquery_from_scratch(Y, pmids, meta, train_mask, test_mask,
                                 use_design: bool,
                                 max_features: int = 7500,
                                 n_components: int = 300,
                                 alpha_smooth: float = 0.5,
                                 k_select:    int = 500):
    label = ("NeuroQuery from scratch (study design)" if use_design
              else "NeuroQuery from scratch (abstract)")
    print(f"\n── {label} ──")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD

    texts = get_texts(pmids, meta, use_design=use_design)
    safe_texts = [t if isinstance(t, str) and t.strip() else "brain"
                  for t in texts]

    # 1. TF-IDF — fit vocab on training subset only to avoid vocab leakage
    train_idx = np.where(train_mask)[0]
    train_texts = [safe_texts[i] for i in train_idx]
    print(f"  Fitting TF-IDF (max_features={max_features}) on "
          f"{len(train_texts):,} training texts ...")
    vec = TfidfVectorizer(max_features=max_features, min_df=5, max_df=0.95,
                           stop_words="english", sublinear_tf=True)
    vec.fit(train_texts)
    X = vec.transform(safe_texts).toarray().astype(np.float32)
    print(f"  X shape = {X.shape}  (n_studies × vocab)")

    # 2. Semantic smoothing via SVD on training term-document matrix
    print(f"  TruncatedSVD on (V × n_train) → {n_components} components ...")
    Xt_train = X[train_mask].T   # (V, n_train)
    n_comp_eff = min(n_components, min(Xt_train.shape) - 1)
    svd = TruncatedSVD(n_components=n_comp_eff, random_state=42)
    V = svd.fit_transform(Xt_train).astype(np.float32)        # (V, m)
    norms = np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    V = V / norms                                             # row-normalise
    XV = X @ V                                                # (n, m)
    X_smooth = ((1 - alpha_smooth) * X
                + alpha_smooth * (XV @ V.T)).astype(np.float32)
    print(f"  X_smooth shape = {X_smooth.shape}")

    # 3. Feature selection — top-k by mean |Pearson r| with Y across voxels
    print(f"  Selecting top-{k_select} features by training-Y correlation ...")
    X_tr = X_smooth[train_mask]
    Y_tr = Y[train_mask]
    X_tr_c = X_tr - X_tr.mean(axis=0, keepdims=True)
    Y_tr_c = Y_tr - Y_tr.mean(axis=0, keepdims=True)
    Xn = np.linalg.norm(X_tr_c, axis=0) + 1e-12               # (V,)
    Yn = np.linalg.norm(Y_tr_c, axis=0) + 1e-12               # (n_voxels,)

    # Stream the (V, n_voxels) correlation in voxel chunks to avoid an
    # 850 MB intermediate.
    feature_score = np.zeros(X_tr.shape[1], dtype=np.float64)
    chunk = 1000
    for v0 in range(0, Y_tr.shape[1], chunk):
        v1 = min(v0 + chunk, Y_tr.shape[1])
        corr_chunk = (X_tr_c.T @ Y_tr_c[:, v0:v1]) \
                       / (Xn[:, None] * Yn[v0:v1][None, :])
        feature_score += np.abs(corr_chunk).sum(axis=1)
    feature_score /= Y_tr.shape[1]
    top_features = np.argsort(feature_score)[-k_select:]
    X_smooth_sel = X_smooth[:, top_features]
    print(f"  selected feature score range: "
          f"[{feature_score[top_features].min():.4f}, "
          f"{feature_score[top_features].max():.4f}]")

    # 4. Voxel-wise RidgeCV
    print("  Fitting voxel-wise RidgeCV (himalaya per-voxel α) ...")
    model = fit_ridge(X_smooth_sel[train_mask], Y[train_mask], label)
    Y_pred = np.asarray(model.predict(X_smooth_sel[test_mask]),
                         dtype=np.float32)
    return evaluate_predictions(Y[test_mask], Y_pred, label)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. LLM TAGS (ABSTRACT)  — auto-trigger extraction if missing
# ═══════════════════════════════════════════════════════════════════════════════

def run_llm_tags_abstract(Y, pmids, meta, train_mask, test_mask):
    print("\n── LLM tags (abstract) ──")

    if not TAGS_ABSTRACT_CSV.exists():
        print(f"  Tags on abstracts not found at {TAGS_ABSTRACT_CSV}")
        print(f"  Auto-triggering extraction (this takes ~20 min + $80):")
        ans = input("  Proceed? [y/N] ").strip().lower()
        if ans != "y":
            print("  Skipped. Run later:")
            print(f"    uv run python scripts/12_extract_tags_neurostore.py --use-abstract")
            return None
        subprocess.run([
            "uv", "run", "python", "scripts/12_extract_tags_neurostore.py",
            "--use-abstract"
        ], check=True, cwd=str(ROOT))

    from sklearn.preprocessing import MultiLabelBinarizer

    tag_df = pd.read_csv(TAGS_ABSTRACT_CSV, dtype={"pmid": str, "study_id": str})
    schema = json.loads((ROOT / "configs" / "tag_schema.json").read_text())
    cats = [k for k, v in schema.items()
            if not k.startswith("_") and k != "brain_region_mentioned"]
    DROP = {"not_mentioned", "uncertain", "ambiguous", "parse_error", "nan", "none", ""}

    rows = []
    for _, row in tag_df.iterrows():
        cons = {"pmid": str(row.get("pmid", ""))}
        for cat in cats:
            col = f"pass_0_{cat}"
            vals = [v for v in str(row.get(col, "")).split("|") if v not in DROP]
            cons[cat] = vals if vals else []
        rows.append(cons)
    cdf = pd.DataFrame(rows)

    all_vecs, feat_names = [], []
    for cat in cats:
        mlb = MultiLabelBinarizer()
        X_cat = mlb.fit_transform(cdf[cat])
        keep = [i for i, v in enumerate(mlb.classes_) if v not in DROP]
        X_cat = X_cat[:, keep]
        all_vecs.append(X_cat)
        feat_names.extend([f"{cat}__{mlb.classes_[i]}" for i in keep])
    X_all = np.hstack(all_vecs).astype(np.float32)

    # Align with pmids
    tag_pmid_to_idx = {p: i for i, p in enumerate(cdf["pmid"].astype(str))}
    aligned_idx = [(i, tag_pmid_to_idx.get(p)) for i, p in enumerate(pmids)
                   if p in tag_pmid_to_idx]
    if len(aligned_idx) < 100:
        print(f"  Too few aligned studies: {len(aligned_idx)}")
        return None

    pmid_idx = np.array([i for i, _ in aligned_idx])
    tag_idx = np.array([ti for _, ti in aligned_idx])
    X_aligned = X_all[tag_idx]
    Y_aligned = Y[pmid_idx]

    # Time split on aligned subset
    pmid_to_year = dict(zip(meta["pmid"].astype(str), meta["year"]))
    years_aligned = np.array([pmid_to_year.get(pmids[i], 2000) for i in pmid_idx])
    tm_a = years_aligned < SPLIT_YEAR
    test_m_a = years_aligned >= SPLIT_YEAR

    print(f"  Aligned: {len(aligned_idx)}  |  train={tm_a.sum()}  test={test_m_a.sum()}")

    model = fit_ridge(X_aligned[tm_a], Y_aligned[tm_a], "LLM tags (abstract)")
    Y_pred = np.asarray(model.predict(X_aligned[test_m_a]), dtype=np.float32)
    return evaluate_predictions(Y_aligned[test_m_a], Y_pred, "LLM tags (abstract)")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. GCLDA (joint topic model via NiMARE)
# ═══════════════════════════════════════════════════════════════════════════════

def run_gclda(Y, pmids, meta, train_mask, test_mask, n_topics: int = 100,
              use_design: bool = False, n_iters: int = 200):
    """
    Generalized Correspondence LDA (Rubin 2017): joint topic model on text + coords.
    Builds count_df (studies × words) and coordinates_df (x,y,z rows) from NS data.

    `use_design=False` (default): trains and tests on full PubMed abstracts.
    `use_design=True`: trains and tests on design-only rewrites
    (`text_design_only` from `rewritten_abstracts.csv`).
    """
    label = "GCLDA (study design)" if use_design else "GCLDA (abstract)"
    print(f"\n── {label} ──")
    try:
        from nimare.annotate.gclda import GCLDAModel
        from sklearn.feature_extraction.text import CountVectorizer
    except ImportError:
        print("  nimare/sklearn missing — uv add nimare")
        return None

    from nilearn.maskers import NiftiMasker
    our_mask = nib.load(str(MASK_PATH))

    coords_df_raw = pd.read_csv(COORDS_CSV, dtype={"pmid": str})
    if use_design:
        rewrite_df = pd.read_csv(REWRITE_CSV, dtype={"pmid": str})
        pmid_to_abstract = dict(zip(rewrite_df["pmid"].astype(str),
                                     rewrite_df["text_design_only"]
                                     .astype(str).fillna("")))
    else:
        pmid_to_abstract = dict(zip(meta["pmid"].astype(str),
                                     meta["abstract"].astype(str).fillna("")))

    train_pmids_set = set(p for i, p in enumerate(pmids) if train_mask[i])
    coords_train = coords_df_raw[coords_df_raw["pmid"].isin(train_pmids_set)].copy()
    coords_train["id"] = coords_train["pmid"].astype(str)

    # Filter to studies with both abstract + coords
    valid_pmids = []
    for p in train_pmids_set:
        if pmid_to_abstract.get(p, "").strip() and len(pmid_to_abstract[p]) > 50:
            valid_pmids.append(p)
    valid_pmids = [p for p in valid_pmids if p in set(coords_train["pmid"])]
    print(f"  Valid training studies (text + coords): {len(valid_pmids)}")

    coords_train = coords_train[coords_train["pmid"].isin(valid_pmids)]
    abstracts = [pmid_to_abstract[p] for p in valid_pmids]

    # Build count_df (studies × words) — binary/counts format for GCLDA
    print("  Building count matrix ...")
    vec = CountVectorizer(max_features=5000, min_df=10, max_df=0.95,
                           stop_words="english")
    X_counts = vec.fit_transform(abstracts).toarray().astype(np.int32)
    word_cols = vec.get_feature_names_out().tolist()
    count_df = pd.DataFrame(X_counts, columns=word_cols, index=valid_pmids)
    count_df.index.name = "id"
    print(f"  count_df: {count_df.shape}")

    # Build coordinates_df
    coords_nimare = coords_train[["id", "x", "y", "z"]].copy().reset_index(drop=True)
    print(f"  coordinates_df: {coords_nimare.shape}")

    try:
        print(f"  Training GCLDA with {n_topics} topics (~30-60 min) ...")
        model = GCLDAModel(
            count_df=count_df,
            coordinates_df=coords_nimare,
            mask=our_mask,
            n_topics=n_topics,
            n_regions=2,
            symmetric=True,
        )
        model.fit(n_iters=n_iters, loglikely_freq=max(10, n_iters // 4))

        # Predict test studies using topic distributions
        # p_word_g_topic_: (n_words, n_topics), p_voxel_g_topic_: (n_voxels, n_topics)
        p_word_topic = model.p_word_g_topic_
        p_brain_topic = model.p_voxel_g_topic_

        # Build word→index from GCLDA's actual vocabulary
        gclda_vocab = [c for c in count_df.columns if c in model.vocabulary] \
                      if hasattr(model, 'vocabulary') else word_cols
        word_to_idx = {w: i for i, w in enumerate(gclda_vocab)}

        # Tokenize test abstracts and predict
        test_idx_arr = np.where(test_mask)[0]
        Y_pred = np.zeros((len(test_idx_arr), Y.shape[1]), dtype=np.float32)
        Y_train_mean = Y[train_mask].mean(axis=0)

        for i, idx in enumerate(tqdm(test_idx_arr, desc="GCLDA predict")):
            abst = pmid_to_abstract.get(pmids[idx], "").lower().split()
            word_ids = [word_to_idx[w] for w in abst if w in word_to_idx]
            if not word_ids:
                Y_pred[i] = Y_train_mean
                continue
            # Topic distribution from words
            topic_dist = p_word_topic[word_ids].mean(axis=0)
            topic_dist = topic_dist / (topic_dist.sum() + 1e-8)
            # Brain map: weighted sum of topic-brain maps
            Y_pred[i] = p_brain_topic @ topic_dist

        return evaluate_predictions(Y[test_mask], Y_pred, label)

    except Exception as e:
        print(f"  GCLDA failed: {e}")
        import traceback; traceback.print_exc()
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", nargs="+", default=[])
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--yes", action="store_true",
                        help="Auto-confirm prompts (for LLM tag extraction)")
    parser.add_argument("--split-year", type=int, default=2020,
                        help="Train: year < SPLIT_YEAR; Test: year >= SPLIT_YEAR. "
                             "Default 2020. Non-default values write results to a "
                             "year-suffixed eval JSON to preserve the 2020 cache.")
    parser.add_argument("--gclda-iters", type=int, default=200,
                        help="GCLDA Gibbs iterations (default 200; use 80-100 for speed).")
    args = parser.parse_args()

    if args.yes:
        # Monkey-patch input() to return 'y'
        import builtins
        builtins.input = lambda *a, **kw: "y"

    global SPLIT_YEAR, EVAL_JSON
    SPLIT_YEAR = args.split_year
    if SPLIT_YEAR != 2020:
        EVAL_JSON = EVAL_JSON.with_name(f"eval_results_split{SPLIT_YEAR}.json")

    print("=" * 65)
    print(f"ALL BASELINES — NEUROSTORE (time split at {SPLIT_YEAR})")
    print(f"  Eval JSON: {EVAL_JSON}")
    print("=" * 65)

    Y, pmids, meta, years, train_mask, test_mask = load_common()
    results = load_existing_results()
    print(f"  Existing: {[k for k in results if k != 'updated']}")

    to_run = set(AVAILABLE) - set(args.skip)
    if args.only:
        to_run = set(args.only)

    runners = {
        "mean_map":            lambda: run_mean_map(Y, pmids, meta, train_mask, test_mask),
        "neurosynth":          lambda: run_neurosynth(Y, pmids, meta, train_mask, test_mask, use_design=False),
        "neurosynth_design":   lambda: run_neurosynth(Y, pmids, meta, train_mask, test_mask, use_design=True),
        "neuroquery_abstract": lambda: run_neuroquery(Y, pmids, meta, train_mask, test_mask, use_design=False),
        "neuroquery_design":   lambda: run_neuroquery(Y, pmids, meta, train_mask, test_mask, use_design=True),
        "neuroquery_scratch_abstract": lambda: run_neuroquery_from_scratch(Y, pmids, meta, train_mask, test_mask, use_design=False),
        "neuroquery_scratch_design":   lambda: run_neuroquery_from_scratch(Y, pmids, meta, train_mask, test_mask, use_design=True),
        "text2brain_abstract": lambda: run_text2brain(Y, pmids, meta, train_mask, test_mask, use_design=False),
        "text2brain_design":   lambda: run_text2brain(Y, pmids, meta, train_mask, test_mask, use_design=True),
        "llm_tags_abstract":   lambda: run_llm_tags_abstract(Y, pmids, meta, train_mask, test_mask),
        "gclda":               lambda: run_gclda(Y, pmids, meta, train_mask, test_mask, use_design=False, n_iters=args.gclda_iters),
        "gclda_design":        lambda: run_gclda(Y, pmids, meta, train_mask, test_mask, use_design=True,  n_iters=args.gclda_iters),
    }

    for name in AVAILABLE:
        if name not in to_run:
            continue
        try:
            result = runners[name]()
            if result is not None:
                results[name] = result
                save_results(results)
        except Exception as e:
            print(f"  [{name}] FAILED: {e}")
            import traceback; traceback.print_exc()

    print(f"\n{'='*65}")
    print(f"BASELINE SUMMARY (NeuroStore, split {SPLIT_YEAR})")
    print(f"{'='*65}")
    print(f"  {'Model':<35s}  {'mean_r':>8s}  {'SE':>8s}  {'AUC':>8s}")
    print(f"  {'-'*67}")
    for k, v in results.items():
        if isinstance(v, dict) and "mean_r" in v:
            print(f"  {v['label']:<35s}  {v['mean_r']:>8.4f}  {v['se_r']:>8.4f}  {v['mean_auc']:>8.4f}")


if __name__ == "__main__":
    main()
