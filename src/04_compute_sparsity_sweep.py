"""
37_grouped_bars_feature_budget.py
=================================

One-shot pipeline producing the grouped-bar feature-budget figure that backs
CS's claim:

    "Our interpretable tags approach outperforms other interpretable
     baselines."  (design-only setting; accuracy as a function of the
     number of features.)

For each interpretable design-only model that admits a feature-budget axis
(LLM tags, TF-IDF, Neurosynth term-presence), we:

    1. Build the feature matrix X  (cached on disk).
    2. Rank features by greedy multi-task Orthogonal Matching Pursuit
       (OMP) on PCA-reduced Y_train.  This is the SAME selection
       criterion for every model — fair, reviewer-defensible.
    3. Refit a ridge regression on the top-k columns (himalaya GPU
       when available) for every k in BUDGETS and at "all features",
       and record per-study Pearson r + ROC-AUC.

Reference lines (no budget axis) are pulled from
``results/neurostore_design/predictions/eval_results.json``:

    Mean-map (floor) · GCLDA (canonical K) · NeuroQuery (design, full
    vocab) · NeuroConText (design — non-interpretable ceiling).

Everything is saved.  Caches let any rerun skip work that's already done.

Add a model
-----------
Drop a builder ``build_X_<name>(pmids, pmid_to_text, tag_df)`` returning
``(X: (N, F) float32, feature_names: list[str])`` and register it in
``SWEEP_MODELS`` with a label and color.  No other change required.

Run
---
    uv run python scripts/37_grouped_bars_feature_budget.py
    uv run python scripts/37_grouped_bars_feature_budget.py --force
    uv run python scripts/37_grouped_bars_feature_budget.py --models llm_tags neurosynth
    uv run python scripts/37_grouped_bars_feature_budget.py --budgets 1 5 25 100 500
    uv run python scripts/37_grouped_bars_feature_budget.py --skip-figure

Outputs (results/neurostore_design/sparsity_v2/)
------------------------------------------------
    cache/Y_pca.npz                 PCA(Y_train) — reused across models
    cache/<model>_X.npy             feature matrix
    cache/<model>_feat_names.json   feature names (column order of X)
    cache/<model>_ranking.npy       OMP feature ranking (column indices)
    cache/<model>_eval.json         per-k ridge eval (incl. per-study r)

    sweep_results.csv               long-form table (model, k, mean_r, ...)
    sweep_per_study_r.npz           per-(model,k) r vector for SE / replots
    feature_rankings.json           ranked feature names per model
    references.json                 snapshot of reference values used
    run_config.json                 budgets / models / split / timestamp

Figures (results/neurostore_design/paper_figures/)
--------------------------------------------------
    fig_sparsity_grouped_bars.png / .pdf
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MultiLabelBinarizer
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT             = Path(__file__).resolve().parent.parent
DATA_DIR         = ROOT / "data" / "neurostore"
RESULTS_DIR      = ROOT / "results" / "neurostore_design"

SCHEMA_PATH      = ROOT / "configs" / "tag_schema.json"
TAGS_DESIGN_CSV  = RESULTS_DIR / "tags" / "parsed_tags.csv"
REWRITE_CSV      = RESULTS_DIR / "rewritten_abstracts.csv"
META_CSV         = DATA_DIR / "corpus_metadata_enriched.csv"
Y_CACHE          = DATA_DIR / "Y_brain_maps.npy"
PMID_ORDER       = DATA_DIR / "study_pmids.txt"
EVAL_JSON        = RESULTS_DIR / "predictions" / "eval_results.json"

OUT_DIR          = RESULTS_DIR / "sparsity_v2"
CACHE_DIR        = OUT_DIR / "cache"
FIG_DIR          = RESULTS_DIR / "paper_figures"
# OUT_DIR/CACHE_DIR get suffixed in main() when --split-year != 2020.
for d in (OUT_DIR, CACHE_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ── Config ────────────────────────────────────────────────────────────────────
SPLIT_YEAR        = 2020
EXCLUDE_TAG_CATS  = ["brain_region_mentioned"]
DROP_TAG_VALUES   = {
    "not_mentioned", "uncertain", "ambiguous", "parse_error", "nan", "none", "",
}
DEFAULT_BUDGETS   = [1, 3, 10, 30, 100, 300, 1000]   # plus "all" per-model
RIDGE_ALPHAS      = np.logspace(-3, 10, 20)
PCA_DIMS          = 100   # used to score features in OMP


# Reference lines (pulled from eval_results.json by key)
REFERENCES = {
    "mean_map":           {"label": "Mean-map (floor)",                                  "style": "floor"},
    "gclda":              {"label": "GCLDA (canonical K, full)",                          "style": "ref"},
    "neuroquery_design":  {"label": "NeuroQuery (design, full vocab)",                    "style": "ref"},
    "neurocontext_design":{"label": "NeuroConText (design) — non-interpretable ceiling",  "style": "ceiling"},
}


# =============================================================================
# Sweep model registry
# =============================================================================
def build_X_llm_tags(pmids, pmid_to_text, tag_df):
    schema = json.loads(SCHEMA_PATH.read_text())
    cats = [k for k in schema if not k.startswith("_") and k not in EXCLUDE_TAG_CATS]

    tag_df = tag_df[tag_df["pmid"].astype(str).isin(set(pmids))]
    tag_lookup = {str(r["pmid"]): r for _, r in tag_df.iterrows()}

    rows = []
    for p in pmids:
        rec = tag_lookup.get(p)
        cons = {}
        for cat in cats:
            col = f"pass_0_{cat}"
            if rec is not None and col in tag_df.columns:
                vals = [v for v in str(rec[col]).split("|") if v not in DROP_TAG_VALUES]
            else:
                vals = []
            cons[cat] = vals
        rows.append(cons)
    cdf = pd.DataFrame(rows)

    blocks, feat_names = [], []
    for cat in cats:
        mlb = MultiLabelBinarizer()
        X_cat = mlb.fit_transform(cdf[cat])
        keep = [i for i, v in enumerate(mlb.classes_) if v not in DROP_TAG_VALUES]
        if not keep:
            continue
        blocks.append(X_cat[:, keep])
        feat_names.extend([f"{cat}__{mlb.classes_[i]}" for i in keep])

    X = np.hstack(blocks).astype(np.float32) if blocks else \
        np.zeros((len(pmids), 0), dtype=np.float32)
    return X, feat_names


def build_X_tfidf_design(pmids, pmid_to_text, tag_df):
    texts = [pmid_to_text.get(p, "") for p in pmids]
    vec = TfidfVectorizer(
        max_features=7500, min_df=5, max_df=0.95,
        stop_words="english", sublinear_tf=True,
    )
    X = vec.fit_transform(texts).toarray().astype(np.float32)
    return X, vec.get_feature_names_out().tolist()


def build_X_neurosynth(pmids, pmid_to_text, tag_df):
    """Neurosynth-style features = binary term presence on design-only text."""
    texts = [pmid_to_text.get(p, "") for p in pmids]
    vec = CountVectorizer(
        max_features=3228, min_df=10, max_df=0.95,
        stop_words="english", binary=True,
    )
    X = vec.fit_transform(texts).toarray().astype(np.float32)
    return X, vec.get_feature_names_out().tolist()


# To add a new model: append a builder above and register here.
SWEEP_MODELS = {
    "llm_tags":      {"label": "LLM tags",   "color": "#E91E63", "builder": build_X_llm_tags},
    "tfidf_design":  {"label": "TF-IDF",     "color": "#2196F3", "builder": build_X_tfidf_design},
    "neurosynth":    {"label": "Neurosynth", "color": "#4CAF50", "builder": build_X_neurosynth},
}


# =============================================================================
# Multi-task OMP feature ranking (fast: incremental Gram-Schmidt + rank-1 update)
# =============================================================================
def multi_task_omp_ranking(X: np.ndarray, Y: np.ndarray, k_max: int,
                           desc: str = "OMP") -> np.ndarray:
    """
    Greedy multi-output Orthogonal Matching Pursuit.

    At each step pick the column j whose orthogonal contribution most reduces
    ||Y - X_S B||_F.  Score is ||X_c[:, j].T @ R||_2 where R is the current
    residual (Y projected away from the span of already-selected columns).

    Maintained incrementally:
      - Q  : (n, step) orthonormal basis of selected directions
      - XtR: (p, q)    gradient ; updated by rank-1 subtraction per step

    Per-step cost is O(n p) (one X.T @ v matmul) — far cheaper than refitting
    a full LASSO sweep.

    Returns
    -------
    np.ndarray of feature indices, in order of selection (length ≤ k_max).
    """
    n, p = X.shape
    q = Y.shape[1]
    k_max = int(min(k_max, p))

    Xc = X - X.mean(axis=0, keepdims=True)
    col_norm = np.linalg.norm(Xc, axis=0) + 1e-12
    Xc = (Xc / col_norm).astype(np.float32, copy=False)
    Yc = (Y - Y.mean(axis=0, keepdims=True)).astype(np.float32, copy=False)

    XtR = (Xc.T @ Yc).astype(np.float32)         # (p, q)
    Q   = np.empty((n, k_max), dtype=np.float32) # selected orthonormal basis
    selected: list[int] = []
    sel_mask = np.zeros(p, dtype=bool)

    pbar = tqdm(range(k_max), desc=desc, leave=False)
    for step in pbar:
        scores = np.linalg.norm(XtR, axis=1)
        scores[sel_mask] = -np.inf
        j = int(np.argmax(scores))
        if scores[j] <= 1e-10:
            break
        sel_mask[j] = True
        selected.append(j)

        # Gram-Schmidt: orthogonalize Xc[:, j] against existing Q basis.
        v = Xc[:, j].astype(np.float32, copy=True)
        if step > 0:
            Qp = Q[:, :step]
            v -= Qp @ (Qp.T @ v)
        vn = float(np.linalg.norm(v))
        if vn < 1e-8:
            # Numerically in span of existing selection; rare. Skip update.
            continue
        v /= vn
        Q[:, step] = v

        # Rank-1 update of XtR.  Because v ⟂ all previous Q columns,
        # v.T @ R_old == v.T @ Yc, so we can express the update without
        # materializing R explicitly.
        Xtv = Xc.T @ v          # (p,)
        vtY = v   @ Yc          # (q,)
        XtR -= np.outer(Xtv, vtY).astype(np.float32)

        if (step + 1) % 50 == 0:
            pbar.set_postfix({"k": step + 1, "score": f"{scores[j]:.2f}"})

    return np.asarray(selected, dtype=np.int64)


# =============================================================================
# Ridge fit + per-study evaluation
# =============================================================================
def fit_ridge(X_train, Y_train):
    """RidgeCV — himalaya (GPU-aware) when available, sklearn otherwise."""
    try:
        from himalaya.ridge import RidgeCV  # type: ignore
        m = RidgeCV(alphas=RIDGE_ALPHAS)
    except Exception:
        from sklearn.linear_model import RidgeCV as SkRidgeCV
        m = SkRidgeCV(alphas=RIDGE_ALPHAS)
    m.fit(X_train, Y_train)
    return m


def eval_predictions(Y_test: np.ndarray, Y_pred: np.ndarray) -> dict:
    """Per-study voxel-wise Pearson r + ROC-AUC (median-threshold binarized)."""
    Y_pred = np.asarray(Y_pred, dtype=np.float32)
    r_vals, auc_vals = [], []
    thresh = np.percentile(Y_test, 50, axis=1, keepdims=True)
    Y_bin  = (Y_test > thresh).astype(np.int32)

    for i in range(len(Y_test)):
        a, p = Y_test[i], Y_pred[i]
        if a.std() > 1e-8:
            r_vals.append(float(np.corrcoef(a, p)[0, 1])
                          if p.std() > 1e-8 else 0.0)
        b = Y_bin[i]
        if 0 < b.sum() < len(b):
            try:
                auc_vals.append(float(roc_auc_score(b, p)))
            except Exception:
                pass

    r = np.array(r_vals, dtype=np.float64)
    return {
        "mean_r":   float(r.mean())                        if len(r) else 0.0,
        "se_r":     float(r.std() / np.sqrt(max(len(r), 1))) if len(r) else 0.0,
        "median_r": float(np.median(r))                    if len(r) else 0.0,
        "mean_auc": float(np.mean(auc_vals))               if auc_vals else 0.5,
        "n_test":   int(len(r)),
        "r_values": r,
    }


# =============================================================================
# Main pipeline
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="Recompute caches even when present.")
    parser.add_argument("--models", nargs="+", default=list(SWEEP_MODELS),
                        choices=list(SWEEP_MODELS),
                        help="Subset of sweep models to run.")
    parser.add_argument("--budgets", nargs="+", type=int, default=DEFAULT_BUDGETS,
                        help="Feature-count bins for the bar groups (plus 'all').")
    parser.add_argument("--skip-figure", action="store_true")
    parser.add_argument("--split-year", type=int, default=2020,
                        help="Train: year < SPLIT_YEAR; Test: year >= SPLIT_YEAR. "
                             "Non-default values write to sparsity_v2_split{YYYY}/.")
    args = parser.parse_args()

    global SPLIT_YEAR, OUT_DIR, CACHE_DIR, EVAL_JSON
    SPLIT_YEAR = args.split_year
    if SPLIT_YEAR != 2020:
        OUT_DIR   = OUT_DIR.parent / f"sparsity_v2_split{SPLIT_YEAR}"
        CACHE_DIR = OUT_DIR / "cache"
        EVAL_JSON = EVAL_JSON.with_name(f"eval_results_split{SPLIT_YEAR}.json")
        for d in (OUT_DIR, CACHE_DIR):
            d.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"FEATURE-BUDGET GROUPED-BAR FIGURE (split at {SPLIT_YEAR})")
    print(f"  OUT_DIR: {OUT_DIR}")
    print("=" * 72)

    # ── 1. Load + align data ──────────────────────────────────────────────────
    print("\n[1/6] Loading and aligning data ...")
    Y_full = np.load(str(Y_CACHE))
    y_pmids = [ln.strip() for ln in open(PMID_ORDER)]
    y_pmid_to_idx = {p: i for i, p in enumerate(y_pmids)}

    meta = pd.read_csv(META_CSV, dtype={"pmid": str, "study_id": str, "pmcid": str})
    pmid_to_year = dict(zip(meta["pmid"].astype(str), meta["year"]))

    rewrite_df = pd.read_csv(REWRITE_CSV, dtype={"pmid": str})
    pmid_to_text = dict(zip(
        rewrite_df["pmid"].astype(str),
        rewrite_df["text_design_only"].astype(str).fillna(""),
    ))
    design_pmids = {p for p, t in pmid_to_text.items() if t.strip()}

    tag_df = pd.read_csv(TAGS_DESIGN_CSV, dtype={"pmid": str, "study_id": str})
    tag_pmids = set(tag_df["pmid"].astype(str))

    common = [p for p in y_pmids if p in design_pmids and p in tag_pmids]
    Y      = Y_full[[y_pmid_to_idx[p] for p in common]]
    years  = np.array([pmid_to_year.get(p, 2000) for p in common])
    train_mask = years <  SPLIT_YEAR
    test_mask  = years >= SPLIT_YEAR
    print(f"  Aligned (Y ∩ design rewrite ∩ design tags): {len(common):,}")
    print(f"  train(<{SPLIT_YEAR})={train_mask.sum():,}  "
          f"test={test_mask.sum():,}  voxels={Y.shape[1]:,}")
    Y_train, Y_test = Y[train_mask], Y[test_mask]

    # ── 2. PCA(Y_train) for OMP scoring ──────────────────────────────────────
    pca_path = CACHE_DIR / "Y_pca.npz"
    if pca_path.exists() and not args.force:
        z = np.load(pca_path)
        Y_train_pca = z["Y_pca"]
        explained   = float(z["explained"])
        print(f"\n[2/6] Cached PCA(Y_train, k={Y_train_pca.shape[1]}) "
              f"— {explained:.1%} variance.")
    else:
        n_comp = min(PCA_DIMS, min(Y_train.shape) - 1)
        print(f"\n[2/6] PCA(Y_train) → {n_comp} components ...")
        pca = PCA(n_components=n_comp, random_state=42)
        Y_train_pca = pca.fit_transform(Y_train).astype(np.float32)
        explained   = float(pca.explained_variance_ratio_.sum())
        np.savez(pca_path, Y_pca=Y_train_pca, explained=explained)
        print(f"  PCA: {n_comp} comp ({explained:.1%} variance)  → cached.")

    # ── 3. Sweep each model ──────────────────────────────────────────────────
    print(f"\n[3/6] Sweeping {args.models} over budgets {args.budgets} (+ 'all') ...")

    sweep_rows: list[dict] = []
    r_vector_store: dict[str, np.ndarray] = {}
    rankings_meta: dict[str, dict] = {}

    for mname in args.models:
        info = SWEEP_MODELS[mname]
        print(f"\n  ── {info['label']}  ({mname}) ──")

        # 3a. Feature matrix
        X_path     = CACHE_DIR / f"{mname}_X.npy"
        names_path = CACHE_DIR / f"{mname}_feat_names.json"
        if X_path.exists() and names_path.exists() and not args.force:
            X          = np.load(X_path)
            feat_names = json.loads(names_path.read_text())
            print(f"    Loaded X cache: {X.shape}")
        else:
            print(f"    Building X ...")
            X, feat_names = info["builder"](common, pmid_to_text, tag_df)
            np.save(X_path, X)
            names_path.write_text(json.dumps(feat_names))
            print(f"    X shape: {X.shape}  features: {len(feat_names):,}")

        n_feat   = X.shape[1]
        X_train  = X[train_mask]
        X_test   = X[test_mask]

        # 3b. OMP ranking (cached if it covers what we need)
        rank_path     = CACHE_DIR / f"{mname}_ranking.npy"
        k_max_needed  = min(max(args.budgets), n_feat)
        ranking = None
        if rank_path.exists() and not args.force:
            cached = np.load(rank_path)
            if len(cached) >= k_max_needed:
                ranking = cached
                print(f"    Loaded ranking cache ({len(ranking)} ranked features).")
        if ranking is None:
            print(f"    Multi-task OMP — k_max={k_max_needed} "
                  f"(p={n_feat}, q={Y_train_pca.shape[1]}) ...")
            ranking = multi_task_omp_ranking(
                X_train, Y_train_pca, k_max=k_max_needed,
                desc=f"OMP {mname}",
            )
            np.save(rank_path, ranking)

        ranked_names = [feat_names[i] for i in ranking]
        rankings_meta[mname] = {
            "n_features_total":     n_feat,
            "n_features_ranked":    int(len(ranking)),
            "feature_names_ranked": ranked_names,
        }

        # 3c. Per-k ridge eval (cached per k)
        eval_path = CACHE_DIR / f"{mname}_eval.json"
        existing_eval = (json.loads(eval_path.read_text())
                         if eval_path.exists() and not args.force else {})

        # Build the actual k list this model will run.  Clamp every requested
        # budget to n_feat (skip duplicates) and always include 'all' (= n_feat).
        ks_run = sorted({min(int(k), n_feat) for k in args.budgets if int(k) > 0})
        if n_feat not in ks_run:
            ks_run.append(n_feat)
        ks_run = sorted(set(ks_run))

        for k in ks_run:
            key = str(k)
            if key in existing_eval and not args.force:
                res = existing_eval[key]
                rv  = np.asarray(res.get("r_values", []), dtype=np.float64)
            else:
                sel = ranking[:k] if k <= len(ranking) else np.arange(n_feat)
                X_tr = X_train[:, sel]
                X_te = X_test[:,  sel]
                model = fit_ridge(X_tr, Y_train)
                Y_pred = np.asarray(model.predict(X_te), dtype=np.float32)
                r = eval_predictions(Y_test, Y_pred)
                rv = r.pop("r_values")
                res = {**r, "r_values": rv.tolist()}
                existing_eval[key] = res
                eval_path.write_text(json.dumps(existing_eval, indent=2))
                print(f"    k={k:>5d}  mean_r={r['mean_r']:.4f}  "
                      f"se={r['se_r']:.4f}  AUC={r['mean_auc']:.4f}")

            sweep_rows.append({
                "model":   mname,
                "label":   info["label"],
                "k":       int(k),
                "is_full": bool(k == n_feat),
                "mean_r":  float(res["mean_r"]),
                "se_r":    float(res["se_r"]),
                "mean_auc":float(res["mean_auc"]),
                "n_test":  int(res["n_test"]),
            })
            r_vector_store[f"{mname}__k{k}"] = rv

    # ── 4. Reference lines ────────────────────────────────────────────────────
    print(f"\n[4/6] Loading reference values from {EVAL_JSON.name} ...")
    references: dict[str, dict] = {}
    if EVAL_JSON.exists():
        evj = json.loads(EVAL_JSON.read_text())
        for key, meta_ref in REFERENCES.items():
            v = evj.get(key)
            if isinstance(v, dict) and "mean_r" in v:
                references[key] = {
                    "label":    meta_ref["label"],
                    "style":    meta_ref["style"],
                    "mean_r":   float(v["mean_r"]),
                    "se_r":     float(v.get("se_r",   0.0)),
                    "mean_auc": float(v.get("mean_auc", 0.5)),
                }
                print(f"    {meta_ref['label']:<60s}  r={v['mean_r']:.4f}")
            else:
                print(f"    {meta_ref['label']:<60s}  (missing — skipped)")
    else:
        print(f"    {EVAL_JSON} not found — no reference lines drawn.")

    # ── 5. Save everything ────────────────────────────────────────────────────
    print(f"\n[5/6] Saving results to {OUT_DIR} ...")

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(OUT_DIR / "sweep_results.csv", index=False)
    print(f"  sweep_results.csv  ({len(sweep_df)} rows)")

    np.savez(OUT_DIR / "sweep_per_study_r.npz", **r_vector_store)
    print(f"  sweep_per_study_r.npz  ({len(r_vector_store)} per-(model,k) vectors)")

    (OUT_DIR / "feature_rankings.json").write_text(json.dumps(rankings_meta, indent=2))
    print(f"  feature_rankings.json")

    (OUT_DIR / "references.json").write_text(json.dumps(references, indent=2))
    print(f"  references.json")

    (OUT_DIR / "run_config.json").write_text(json.dumps({
        "timestamp":     datetime.now().isoformat(),
        "split_year":    SPLIT_YEAR,
        "n_aligned":     len(common),
        "n_train":       int(train_mask.sum()),
        "n_test":        int(test_mask.sum()),
        "voxels":        int(Y.shape[1]),
        "budgets":       list(args.budgets),
        "models":        list(args.models),
        "pca_dims":      PCA_DIMS,
        "ridge_alphas":  RIDGE_ALPHAS.tolist(),
        "selection":     "multi-task OMP on PCA(Y_train)",
        "exclude_tag_categories": EXCLUDE_TAG_CATS,
    }, indent=2))
    print(f"  run_config.json")

    # ── 6. Figure ─────────────────────────────────────────────────────────────
    if args.skip_figure:
        print("\nSkipping figure (--skip-figure).")
        return

    print(f"\n[6/6] Generating figure ...")
    make_figure(sweep_df, references, args.budgets, args.models)

    print(f"\nDone.")
    print(f"  Numeric results : {OUT_DIR}")
    print(f"  Figure          : {FIG_DIR}/fig_sparsity_grouped_bars.png")


# =============================================================================
# Figure
# =============================================================================
def make_figure(sweep_df: pd.DataFrame, references: dict,
                budgets: list[int], models_to_plot: list[str]):
    """Two-panel grouped bar chart: mean voxel-wise r and ROC-AUC."""
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 11, "figure.facecolor": "white",
    })

    x_labels  = [str(k) for k in budgets] + ["all"]
    n_groups  = len(x_labels)
    n_models  = len(models_to_plot)
    bar_w     = 0.8 / max(n_models, 1)
    x_centers = np.arange(n_groups)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5))

    def _draw_panel(ax, metric: str, ylabel: str, title: str):
        for mi, mname in enumerate(models_to_plot):
            info = SWEEP_MODELS[mname]
            sub  = sweep_df[sweep_df["model"] == mname]
            if sub.empty:
                continue
            n_feat_full = int(sub["k"].max())

            xs, hs, errs = [], [], []
            for i, lbl in enumerate(x_labels):
                if lbl == "all":
                    k_use = n_feat_full
                else:
                    k_int = int(lbl)
                    if k_int > n_feat_full:
                        # Model has fewer features than this budget → no bar.
                        continue
                    k_use = k_int
                row = sub[sub["k"] == k_use]
                if row.empty:
                    continue
                row = row.iloc[0]
                xs.append(x_centers[i] + (mi - (n_models - 1) / 2) * bar_w)
                hs.append(float(row[metric]))
                errs.append(float(row["se_r"]) if metric == "mean_r" else 0.0)

            ax.bar(
                xs, hs, width=bar_w * 0.95, color=info["color"],
                label=info["label"],
                yerr=errs if metric == "mean_r" else None,
                capsize=2, edgecolor="white", linewidth=0.6,
            )

        # Reference lines
        for key, ref in references.items():
            v = ref["mean_r"] if metric == "mean_r" else ref["mean_auc"]
            style_map = {
                "floor":   ("--", "gray",     "top"),
                "ceiling": ("--", "#1A1A1A",  "bottom"),
                "ref":     (":",  "#555555",  "bottom"),
            }
            ls, color, va = style_map.get(ref["style"], (":", "#555555", "bottom"))
            ax.axhline(v, color=color, lw=1.3, ls=ls, alpha=0.85)
            ax.text(
                n_groups - 0.45, v, f"  {ref['label']} ({v:.3f})",
                fontsize=8, va=va, ha="left", color=color,
            )

        if metric == "mean_auc":
            ax.axhline(0.5, color="gray", lw=0.8, ls=":", alpha=0.5)

        ax.set_xticks(x_centers)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Number of features (top-k by multi-task OMP)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
        ax.grid(axis="y", alpha=0.3)

    _draw_panel(ax1, "mean_r",   "Mean voxel-wise Pearson r", "(a) Prediction accuracy")
    _draw_panel(ax2, "mean_auc", "Mean ROC-AUC",              "(b) Classification accuracy")

    fig.suptitle(
        "Interpretable design-only baselines vs feature budget "
        "(NeuroStore, train < 2020, test ≥ 2020)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    out_png = FIG_DIR / "fig_sparsity_grouped_bars.png"
    out_pdf = FIG_DIR / "fig_sparsity_grouped_bars.pdf"
    fig.savefig(out_png)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"    Saved: {out_png}")
    print(f"    Saved: {out_pdf}")


if __name__ == "__main__":
    main()
