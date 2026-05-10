"""
NeuroConText training + evaluation pipeline on NeuroStore.

NeuroConText: contrastive dual-encoder (text ↔ brain) trained from scratch.
  - Text encoder: Mistral-7B embeddings + trainable projection head
  - Brain encoder: DiFuMo coefficients + trainable projection head
  - InfoNCE contrastive loss
  - 50 epochs, batch size 128, Adam lr=1e-4

Since there are no published pretrained weights, we train from scratch
on our NeuroStore data.

Pipeline:
  1. Clone https://github.com/ghayem/NeuroConText
  2. Extract Mistral-7B embeddings for all 22,906 studies (~45 min, GPU)
  3. Convert Y maps to DiFuMo coefficients
  4. Train NeuroConText model (50 epochs, ~6-12 hours on A100)
  5. Inference on test set
  6. Convert predicted DiFuMo coefficients back to voxel space
  7. Evaluate + save results

Run:
    # Full pipeline (~12-24 hours end-to-end)
    uv run python scripts/22_neurocontext_train_eval.py

    # Skip certain stages (e.g. after interrupted run)
    uv run python scripts/22_neurocontext_train_eval.py --skip-embeddings --skip-difumo

    # Just evaluate an already-trained checkpoint
    uv run python scripts/22_neurocontext_train_eval.py --eval-only --ckpt path/to/ckpt.pt

Output:
    external/neurocontext/                — cloned repo
    results/neurostore_design/neurocontext/
      text_embeddings.npy                 — Mistral-7B embeddings (22,906 × 4096)
      difumo_coefficients.npy             — DiFuMo-reduced Y (22,906 × 1024)
      model/                              — trained NeuroConText weights
      eval_results.json                   — metrics + predictions
    results/neurostore_design/predictions/eval_results.json  — updated with NeuroConText row
"""

import argparse
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent

NC_REPO = ROOT / "external" / "NeuroConText"
NC_OUT = ROOT / "results" / "neurostore_design" / "neurocontext"
NC_OUT.mkdir(parents=True, exist_ok=True)

EMBEDDINGS_FILE = NC_OUT / "text_embeddings.npy"
REWRITE_EMBEDDINGS_FILE = NC_OUT / "text_embeddings_rewrite.npy"
DIFUMO_COEF_FILE = NC_OUT / "difumo_coefficients.npy"
MODEL_CKPT = NC_OUT / "model" / "best_val.pt"
EVAL_RESULTS = NC_OUT / "eval_results.json"

MASK_PATH = ROOT / "data" / "neuroquery" / "neuroquery_model" / "mask_img.nii.gz"
META_CSV = ROOT / "data" / "neurostore" / "corpus_metadata_enriched.csv"
Y_CACHE = ROOT / "data" / "neurostore" / "Y_brain_maps.npy"
PMID_ORDER = ROOT / "data" / "neurostore" / "study_pmids.txt"
REWRITE_CSV = ROOT / "results" / "neurostore_design" / "rewritten_abstracts.csv"
MAIN_EVAL = ROOT / "results" / "neurostore_design" / "predictions" / "eval_results.json"

SPLIT_YEAR = 2020
# Reassigned in main() when --split-year != 2020.
NC_REPO_URL = "https://github.com/ghayem/NeuroConText.git"


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1: CLONE REPO
# ═══════════════════════════════════════════════════════════════════════════════

def clone_repo():
    """Clone NeuroConText repo."""
    if NC_REPO.exists():
        print(f"  NeuroConText already at {NC_REPO}")
        return
    print(f"  Cloning NeuroConText to {NC_REPO} ...")
    NC_REPO.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", NC_REPO_URL, str(NC_REPO)], check=True)


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2: EXTRACT MISTRAL EMBEDDINGS
# ═══════════════════════════════════════════════════════════════════════════════

def extract_mistral_embeddings(texts, out_file: Path, model_name="mistralai/Mistral-7B-v0.1"):
    """
    Extract Mistral-7B embeddings for a list of texts.
    Uses mean-pooled last-hidden-states. Runs on GPU if available.
    """
    if out_file.exists():
        print(f"  Embeddings already exist: {out_file}")
        return np.load(str(out_file))

    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
    except ImportError:
        print("  ERROR: torch/transformers missing. uv add torch transformers")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Loading {model_name} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Use float16 + flash attention if available; larger batch for A100
    kwargs = {"torch_dtype": torch.float16}
    try:
        model = AutoModel.from_pretrained(model_name, attn_implementation="flash_attention_2", **kwargs).to(device)
        print("  Using flash_attention_2")
    except Exception:
        model = AutoModel.from_pretrained(model_name, **kwargs).to(device)
    model.eval()

    # Larger batch for A100 (40GB) — Mistral-7B in fp16 ~14GB, leaves room for batch
    batch_size = 32 if device == "cuda" else 4
    embeddings = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc=f"Mistral embed (bs={batch_size})"):
            batch = texts[i:i+batch_size]
            enc = tokenizer(batch, return_tensors="pt", truncation=True,
                            padding=True, max_length=512).to(device)
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
            embeddings.append(emb.cpu().float().numpy())
    embeddings = np.concatenate(embeddings, axis=0)
    np.save(str(out_file), embeddings)
    print(f"  Saved: {out_file} (shape {embeddings.shape})")
    return embeddings


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3: DIFUMO REDUCTION
# ═══════════════════════════════════════════════════════════════════════════════

def compute_difumo_coefficients(Y):
    """
    Project voxel-wise Y (N, 28542) to DiFuMo atlas coefficients (N, 1024).
    Requires nilearn DiFuMo atlas.
    """
    if DIFUMO_COEF_FILE.exists():
        print(f"  DiFuMo coefficients already exist: {DIFUMO_COEF_FILE}")
        return np.load(str(DIFUMO_COEF_FILE))

    try:
        from nilearn.datasets import fetch_atlas_difumo
        from nilearn.maskers import NiftiMapsMasker
    except ImportError:
        print("  ERROR: nilearn missing")
        sys.exit(1)

    print("  Fetching DiFuMo 1024-dimensional atlas ...")
    atlas = fetch_atlas_difumo(dimension=1024, resolution_mm=3)
    atlas_img = atlas["maps"]

    from nilearn.image import resample_to_img
    from nilearn.maskers import NiftiMasker
    our_mask = nib.load(str(MASK_PATH))

    print("  Resampling DiFuMo atlas to our mask space ...")
    atlas_resampled = resample_to_img(atlas_img, our_mask, interpolation="continuous")

    our_masker = NiftiMasker(mask_img=our_mask, standardize=False, verbose=0)
    our_masker.fit()

    # VECTORIZED: build atlas_matrix (n_voxels × 1024), project via matmul
    # atlas_masked = our_masker.transform(atlas_resampled)  # (1024, n_voxels)
    print("  Extracting atlas as voxel matrix ...")
    atlas_matrix = np.asarray(our_masker.transform(atlas_resampled))
    # atlas_matrix shape: (1024 components, n_voxels)
    print(f"  Atlas matrix: {atlas_matrix.shape}")

    # DiFuMo coefficients via pseudoinverse projection (least-squares regression)
    # Y (N, V) = coefs (N, K) @ atlas_matrix (K, V)
    # coefs = Y @ atlas_matrix.T @ inv(atlas_matrix @ atlas_matrix.T)
    print(f"  Computing pseudoinverse ...")
    pinv = np.linalg.pinv(atlas_matrix @ atlas_matrix.T)  # (1024, 1024)
    print(f"  Projecting {len(Y)} maps via matrix multiplication ...")
    difumo_coefs = (Y @ atlas_matrix.T @ pinv).astype(np.float32)

    np.save(str(DIFUMO_COEF_FILE), difumo_coefs)
    # Also save atlas matrix for inverse transform later
    np.save(str(NC_OUT / "difumo_atlas_matrix.npy"), atlas_matrix)
    print(f"  Saved: {DIFUMO_COEF_FILE}  (shape {difumo_coefs.shape})")
    return difumo_coefs


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4: NEUROCONTEXT MODEL (simplified implementation)
# ═══════════════════════════════════════════════════════════════════════════════

def build_neurocontext_model(text_dim=4096, brain_dim=1024, embed_dim=768,
                              device="cuda"):
    """
    Simplified NeuroConText: separate normalized embedding for contrastive loss,
    UN-normalized embedding for decoder reconstruction.
    """
    import torch
    import torch.nn as nn

    class ProjectionHead(nn.Module):
        def __init__(self, in_dim, out_dim, dropout=0.3):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(out_dim, out_dim),
            )

        def forward(self, x):
            return self.layers(x)

    class NeuroContextModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.text_head = ProjectionHead(text_dim, embed_dim)
            self.brain_head = ProjectionHead(brain_dim, embed_dim)
            self.decoder = nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 2),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(embed_dim * 2, brain_dim),
            )
            self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07)))

        def forward(self, text_emb, brain_emb):
            """For contrastive loss — normalized embeddings."""
            t = nn.functional.normalize(self.text_head(text_emb), dim=-1)
            b = nn.functional.normalize(self.brain_head(brain_emb), dim=-1)
            return t, b

        def decode(self, text_emb):
            """For reconstruction — UN-normalized text features."""
            t = self.text_head(text_emb)  # NO normalization here
            return self.decoder(t)

    return NeuroContextModel().to(device)


def train_neurocontext(text_emb, difumo, train_mask, test_mask, n_epochs=50,
                        batch_size=128, lr=1e-4, device="cuda"):
    """Train NeuroConText with contrastive + decoder loss."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    MODEL_CKPT.parent.mkdir(parents=True, exist_ok=True)

    # Standardize DiFuMo coefficients (zero-mean, unit-variance per feature)
    # so the decoder MSE loss is on the same scale as contrastive loss
    difumo_mean = difumo[train_mask].mean(axis=0, keepdims=True)
    difumo_std = difumo[train_mask].std(axis=0, keepdims=True) + 1e-8
    difumo_norm = (difumo - difumo_mean) / difumo_std
    np.save(str(NC_OUT / "difumo_mean.npy"), difumo_mean)
    np.save(str(NC_OUT / "difumo_std.npy"), difumo_std)

    t_tr = torch.tensor(text_emb[train_mask], dtype=torch.float32)
    b_tr = torch.tensor(difumo_norm[train_mask], dtype=torch.float32)
    ds = TensorDataset(t_tr, b_tr)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2)

    model = build_neurocontext_model(
        text_dim=text_emb.shape[1], brain_dim=difumo.shape[1], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

    print(f"  Training NeuroConText: {n_epochs} epochs on {device} ...")
    print(f"  Loss = 0.1 * contrastive + 1.0 * reconstruction (decoder weighted higher)")
    best_loss = float("inf")
    for epoch in range(n_epochs):
        total_cl, total_rec = 0, 0
        n_batches = 0
        for t, b in loader:
            t, b = t.to(device), b.to(device)

            # Contrastive: normalized embeddings
            t_e, b_e = model(t, b)
            logits = (t_e @ b_e.T) * model.logit_scale.exp().clamp(max=100)
            targets = torch.arange(len(t)).to(device)
            loss_cl = (nn.functional.cross_entropy(logits, targets)
                       + nn.functional.cross_entropy(logits.T, targets)) / 2

            # Reconstruction: UN-normalized text → DiFuMo
            b_pred = model.decode(t)
            loss_rec = nn.functional.mse_loss(b_pred, b)

            # Weight reconstruction higher (decoder is the goal)
            loss = 0.1 * loss_cl + 1.0 * loss_rec

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_cl += loss_cl.item()
            total_rec += loss_rec.item()
            n_batches += 1
        scheduler.step()
        avg_cl = total_cl / n_batches
        avg_rec = total_rec / n_batches
        avg = 0.1 * avg_cl + avg_rec
        print(f"  Epoch {epoch+1}/{n_epochs}  contrastive={avg_cl:.4f}  rec={avg_rec:.4f}  total={avg:.4f}")
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), str(MODEL_CKPT))

    return model


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 5: INFERENCE + EVAL
# ═══════════════════════════════════════════════════════════════════════════════

def predict_and_evaluate(model, text_emb, Y, difumo, test_mask, device="cuda"):
    """Predict brain maps from test text embeddings, evaluate."""
    import torch

    model.eval()
    t_te = torch.tensor(text_emb[test_mask], dtype=torch.float32).to(device)
    with torch.no_grad():
        difumo_pred_norm = model.decode(t_te).cpu().numpy()

    # Un-normalize predictions (training used standardized DiFuMo)
    mean_file = NC_OUT / "difumo_mean.npy"
    std_file = NC_OUT / "difumo_std.npy"
    if mean_file.exists() and std_file.exists():
        difumo_mean = np.load(str(mean_file))
        difumo_std = np.load(str(std_file))
        difumo_pred = difumo_pred_norm * difumo_std + difumo_mean
        print(f"  Predictions un-normalized. Range: [{difumo_pred.min():.2f}, {difumo_pred.max():.2f}]")
    else:
        difumo_pred = difumo_pred_norm
        print(f"  Warning: no normalization stats. Predictions range: [{difumo_pred.min():.4f}, {difumo_pred.max():.4f}]")

    # Vectorized DiFuMo → voxels: Y_pred = coefs @ atlas_matrix
    atlas_matrix_file = NC_OUT / "difumo_atlas_matrix.npy"
    if atlas_matrix_file.exists():
        atlas_matrix = np.load(str(atlas_matrix_file))
        Y_pred = (difumo_pred @ atlas_matrix).astype(np.float32)
    else:
        # Fallback: rebuild atlas matrix
        from nilearn.datasets import fetch_atlas_difumo
        from nilearn.maskers import NiftiMasker
        from nilearn.image import resample_to_img

        atlas = fetch_atlas_difumo(dimension=1024, resolution_mm=3)
        our_mask = nib.load(str(MASK_PATH))
        atlas_resampled = resample_to_img(atlas["maps"], our_mask, interpolation="continuous")
        our_masker = NiftiMasker(mask_img=our_mask, standardize=False, verbose=0)
        our_masker.fit()
        atlas_matrix = np.asarray(our_masker.transform(atlas_resampled))
        Y_pred = (difumo_pred @ atlas_matrix).astype(np.float32)

    # Evaluate
    Y_test = Y[test_mask]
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
    return {
        "label": "NeuroConText",
        "mean_r": float(np.mean(r)),
        "se_r": float(np.std(r) / np.sqrt(len(r))),
        "median_r": float(np.median(r)),
        "mean_auc": float(np.mean(auc_vals)) if auc_vals else 0.5,
        "r_values": r.tolist(),
        "n_test": len(Y_test),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-clone", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--skip-difumo", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--n-epochs", type=int, default=50)
    parser.add_argument("--use-rewrite", action="store_true",
                        help="Train on rewrites instead of original abstracts")
    parser.add_argument("--split-year", type=int, default=2020,
                        help="Train: year < SPLIT_YEAR; Test: year >= SPLIT_YEAR. "
                             "Non-default values write to eval_results_split{YYYY}.json "
                             "and store the trained head under model_split{YYYY}/.")
    args = parser.parse_args()

    global SPLIT_YEAR, MAIN_EVAL, EVAL_RESULTS, MODEL_CKPT
    SPLIT_YEAR = args.split_year
    if SPLIT_YEAR != 2020:
        MAIN_EVAL = MAIN_EVAL.with_name(f"eval_results_split{SPLIT_YEAR}.json")
        EVAL_RESULTS = EVAL_RESULTS.with_name(f"eval_results_split{SPLIT_YEAR}.json")
        MODEL_CKPT = MODEL_CKPT.parent.parent / f"model_split{SPLIT_YEAR}" / MODEL_CKPT.name
        MODEL_CKPT.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(f"NEUROCONTEXT TRAINING + EVAL (split at {SPLIT_YEAR})")
    print(f"  MAIN_EVAL: {MAIN_EVAL}")
    print("=" * 65)

    # Stage 1: Clone
    if not args.skip_clone:
        print("\n[1/5] Cloning NeuroConText repo ...")
        clone_repo()

    # Load data
    print("\nLoading NeuroStore data ...")
    Y = np.load(str(Y_CACHE))
    pmids = [line.strip() for line in open(PMID_ORDER)]
    meta = pd.read_csv(META_CSV, dtype={"pmid": str, "pmcid": str})
    pmid_to_year = dict(zip(meta["pmid"].astype(str), meta["year"]))
    years = np.array([pmid_to_year.get(p, 2000) for p in pmids])
    train_mask = years < SPLIT_YEAR
    test_mask = years >= SPLIT_YEAR
    print(f"  Y: {Y.shape}  |  train={train_mask.sum()}  test={test_mask.sum()}")

    # Get text
    if args.use_rewrite:
        rewrite_df = pd.read_csv(REWRITE_CSV, dtype={"pmid": str})
        pmid_to_text = dict(zip(rewrite_df["pmid"].astype(str),
                                rewrite_df["text_design_only"].astype(str).fillna("")))
        emb_file = REWRITE_EMBEDDINGS_FILE
    else:
        pmid_to_text = dict(zip(meta["pmid"].astype(str),
                                meta["abstract"].astype(str).fillna("")))
        emb_file = EMBEDDINGS_FILE

    texts = [pmid_to_text.get(p, "") for p in pmids]

    # Stage 2: Embed
    if not args.skip_embeddings:
        print("\n[2/5] Extracting Mistral-7B embeddings ...")
        text_emb = extract_mistral_embeddings(texts, emb_file)
    else:
        text_emb = np.load(str(emb_file))
        print(f"\n[2/5] Using cached: {emb_file} (shape {text_emb.shape})")

    # Stage 3: DiFuMo
    if not args.skip_difumo:
        print("\n[3/5] Computing DiFuMo coefficients ...")
        difumo = compute_difumo_coefficients(Y)
    else:
        difumo = np.load(str(DIFUMO_COEF_FILE))
        print(f"\n[3/5] Using cached DiFuMo (shape {difumo.shape})")

    # Stage 4: Train
    print("\n[4/5] Training NeuroConText ...")
    try:
        import torch
    except ImportError:
        print("  ERROR: torch missing. uv add torch")
        sys.exit(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = train_neurocontext(text_emb, difumo, train_mask, test_mask,
                                 n_epochs=args.n_epochs, device=device)

    # Stage 5: Eval
    print("\n[5/5] Evaluating ...")
    result = predict_and_evaluate(model, text_emb, Y, difumo, test_mask, device)
    result["input"] = "rewrite" if args.use_rewrite else "abstract"

    # Save
    EVAL_RESULTS.write_text(json.dumps(result, indent=2))
    print(f"\n  Saved: {EVAL_RESULTS}")

    # Update main eval_results.json
    if MAIN_EVAL.exists():
        main_data = json.loads(MAIN_EVAL.read_text())
    else:
        main_data = {}
    key = "neurocontext_design" if args.use_rewrite else "neurocontext"
    main_data[key] = result
    MAIN_EVAL.write_text(json.dumps(main_data, indent=2))
    print(f"  Updated main eval: {MAIN_EVAL}")

    print(f"\n{'='*50}")
    print(f"NEUROCONTEXT FINAL RESULT")
    print(f"{'='*50}")
    print(f"  Mean r: {result['mean_r']:.4f}")
    print(f"  AUC:    {result['mean_auc']:.4f}")
    print(f"  n_test: {result['n_test']}")


if __name__ == "__main__":
    main()
