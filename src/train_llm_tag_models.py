"""
LLM-tag and TF-IDF baselines on NeuroStore.

Trains 4 models with the year=2020 train/test split:
  1. tfidf_original    — TF-IDF on original abstracts + Ridge
  2. tfidf_design      — TF-IDF on design-only rewrites + Ridge
  3. design_only_ridge — LLM-extracted binary tags + Ridge
  4. design_only_enet  — LLM-extracted binary tags + Multi-task Elastic-Net (PCA-reduced)

Writes / merges into:
  results/neurostore_design/predictions/eval_results.json

Run:
    uv run python src/02_train_llm_tags.py            # all 4
    uv run python src/02_train_llm_tags.py --skip-tfidf
    uv run python src/02_train_llm_tags.py --split-year 2020 --merge
"""

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MultiLabelBinarizer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent

SCHEMA_PATH = ROOT / "configs" / "tag_schema.json"
TAGS_CSV    = ROOT / "results" / "neurostore_design" / "tags" / "parsed_tags.csv"
REWRITE_CSV = ROOT / "results" / "neurostore_design" / "rewritten_abstracts.csv"
META_CSV    = ROOT / "data" / "neurostore" / "corpus_metadata_enriched.csv"
Y_CACHE     = ROOT / "data" / "neurostore" / "Y_brain_maps.npy"
PMID_ORDER  = ROOT / "data" / "neurostore" / "study_pmids.txt"

PRED_DIR    = ROOT / "results" / "neurostore_design" / "predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)
EVAL_JSON   = PRED_DIR / "eval_results.json"

SPLIT_YEAR     = 2020
EXCLUDE_CATS   = ["brain_region_mentioned"]
RIDGE_ALPHAS   = np.logspace(-3, 10, 20)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_schema():
    schema = json.loads(SCHEMA_PATH.read_text())
    return {k: v for k, v in schema.items()
            if not k.startswith("_") and k not in EXCLUDE_CATS}


def load_and_binarize_tags(schema):
    df = pd.read_csv(TAGS_CSV, dtype={"pmid": str, "study_id": str})
    cats = list(schema.keys())
    DROP = {"not_mentioned", "uncertain", "ambiguous", "parse_error",
            "nan", "none", ""}

    rows = []
    for _, row in df.iterrows():
        cons = {"pmid": str(row.get("pmid", "")),
                "study_id": str(row.get("study_id", ""))}
        for cat in cats:
            col = f"pass_0_{cat}"
            if col in df.columns:
                vals = [v for v in str(row[col]).split("|") if v not in DROP]
                cons[cat] = vals if vals else []
            else:
                cons[cat] = []
        rows.append(cons)

    cdf = pd.DataFrame(rows)
    all_vecs, feat_names = [], []
    for cat in cats:
        mlb = MultiLabelBinarizer()
        X_cat = mlb.fit_transform(cdf[cat])
        keep = [i for i, v in enumerate(mlb.classes_) if v not in DROP]
        X_cat = X_cat[:, keep]
        kept_names = [mlb.classes_[i] for i in keep]
        all_vecs.append(X_cat)
        feat_names.extend([f"{cat}__{v}" for v in kept_names])

    X = np.hstack(all_vecs).astype(np.float32)
    print(f"  Tags: {X.shape} ({len(feat_names)} informative features, {len(cdf)} studies)")
    return X, feat_names, cdf


def align_data(Y, y_pmids, tag_df, meta):
    y_pmid_to_idx = {p: i for i, p in enumerate(y_pmids)}
    tag_pmids = tag_df["pmid"].astype(str).tolist()
    pmid_to_year = dict(zip(meta["pmid"].astype(str), meta["year"]))
    common = [p for p in tag_pmids if p in y_pmid_to_idx]
    print(f"  Alignment: {len(tag_pmids)} tagged, {len(y_pmids)} with maps, "
          f"{len(common)} overlap")
    tag_pmid_to_idx = {p: i for i, p in enumerate(tag_pmids)}
    y_indices  = [y_pmid_to_idx[p] for p in common]
    tag_indices = [tag_pmid_to_idx[p] for p in common]
    years = np.array([pmid_to_year.get(p, 2000) for p in common])
    return common, y_indices, tag_indices, years


# ── Models ────────────────────────────────────────────────────────────────────

def fit_ridge(X_train, Y_train, label):
    try:
        from himalaya.ridge import RidgeCV
        model = RidgeCV(alphas=RIDGE_ALPHAS)
        model.fit(X_train, Y_train)
        best_a = float(np.median(model.best_alphas_))
        print(f"  [{label}] himalaya RidgeCV — median best alpha: {best_a:.2e}")
    except Exception as e:
        from sklearn.linear_model import RidgeCV as SkRidgeCV
        print(f"  [{label}] himalaya unavailable ({e}); using sklearn")
        model = SkRidgeCV(alphas=RIDGE_ALPHAS)
        model.fit(X_train, Y_train)
    return model


class ElasticNetWrapper:
    def __init__(self, coef_voxel, scaler, pca, enet):
        self.coef_ = coef_voxel.T
        self._scaler = scaler
        self._pca = pca
        self._enet = enet

    def predict(self, X):
        X_s = self._scaler.transform(X)
        Y_pca_pred = self._enet.predict(X_s)
        return self._pca.inverse_transform(Y_pca_pred)


def fit_elastic_net(X_train, Y_train, label, n_pca=150):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import MultiTaskElasticNetCV
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)

    n_comp = min(n_pca, X_train.shape[0] - 1, Y_train.shape[1])
    pca = PCA(n_components=n_comp)
    Y_pca = pca.fit_transform(Y_train)
    print(f"  [{label}] PCA: {Y_train.shape[1]} voxels → {n_comp} comps "
          f"(explained var: {pca.explained_variance_ratio_.sum():.2%})")

    enet = MultiTaskElasticNetCV(
        l1_ratio=[0.1, 0.5, 0.9], n_alphas=15, cv=2,
        max_iter=1000, tol=1e-3, n_jobs=-1, verbose=0,
    )
    enet.fit(X_tr_s, Y_pca)
    print(f"  [{label}] ElasticNet — alpha={enet.alpha_:.4e}, "
          f"l1_ratio={enet.l1_ratio_:.1f}")

    coef_pca = enet.coef_.T
    coef_voxel = coef_pca @ pca.components_
    return ElasticNetWrapper(coef_voxel, scaler, pca, enet)


def evaluate(Y_test, Y_pred, label):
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
    out = {
        "label": label,
        "n_test": len(Y_test),
        "mean_r": float(np.mean(r)),
        "se_r": float(np.std(r) / np.sqrt(len(r))),
        "median_r": float(np.median(r)),
        "p25_r": float(np.percentile(r, 25)),
        "p75_r": float(np.percentile(r, 75)),
        "mean_auc": float(np.mean(auc_vals)) if auc_vals else 0.5,
        "r_values": r.tolist(),
    }
    print(f"  [{label}]  mean_r={out['mean_r']:.4f}  "
          f"se={out['se_r']:.4f}  AUC={out['mean_auc']:.4f}")
    return out


def build_tfidf(texts, label=""):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(max_features=7500, min_df=5, max_df=0.95,
                          stop_words="english", sublinear_tf=True)
    X = vec.fit_transform(texts).toarray().astype(np.float32)
    print(f"  TF-IDF {label}: {X.shape} ({len(vec.vocabulary_)} terms)")
    return X


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tfidf", action="store_true")
    parser.add_argument("--split-year", type=int, default=SPLIT_YEAR)
    parser.add_argument("--merge", action="store_true",
                        help="Merge into existing eval JSON instead of overwriting.")
    args = parser.parse_args()

    global SPLIT_YEAR, EVAL_JSON
    SPLIT_YEAR = args.split_year
    if SPLIT_YEAR != 2020:
        EVAL_JSON = EVAL_JSON.with_name(f"eval_results_split{SPLIT_YEAR}.json")

    print("=" * 65)
    print(f"LLM-TAGS + TF-IDF BASELINES (split at {SPLIT_YEAR})")
    print(f"  Eval JSON: {EVAL_JSON}")
    print("=" * 65)

    print("\nLoading data ...")
    schema = load_schema()
    Y = np.load(str(Y_CACHE))
    y_pmids = [line.strip() for line in open(PMID_ORDER)]
    meta = pd.read_csv(META_CSV, dtype={"pmid": str, "study_id": str, "pmcid": str})
    print(f"  Y: {Y.shape}  |  PMIDs: {len(y_pmids)}")

    X, feat_names, tag_df = load_and_binarize_tags(schema)

    common_pmids, y_idx, tag_idx, years = align_data(Y, y_pmids, tag_df, meta)
    X_aligned = X[tag_idx]
    Y_aligned = Y[y_idx]

    train_mask = years < SPLIT_YEAR
    test_mask  = years >= SPLIT_YEAR
    train_idx = np.where(train_mask)[0]
    test_idx  = np.where(test_mask)[0]
    print(f"\n  Time split: train={len(train_idx):,}  test={len(test_idx):,}")

    X_train, X_test = X_aligned[train_idx], X_aligned[test_idx]
    Y_train, Y_test = Y_aligned[train_idx], Y_aligned[test_idx]

    results = {}

    if not args.skip_tfidf:
        print("\n[1/4] TF-IDF on ORIGINAL abstracts (sees results) ...")
        pmid_to_abstract = dict(zip(meta["pmid"].astype(str),
                                    meta["abstract"].astype(str).fillna("")))
        orig = [pmid_to_abstract.get(p, "") for p in common_pmids]
        X_to = build_tfidf(orig, label="(original)")
        m = fit_ridge(X_to[train_idx], Y_train, "TF-IDF (original)")
        Y_pred = np.asarray(m.predict(X_to[test_idx]), dtype=np.float32)
        results["tfidf_original"] = evaluate(Y_test, Y_pred, "TF-IDF (original abstract)")
        results["tfidf_original"]["n_train"] = len(train_idx)
        results["tfidf_original"]["n_features"] = X_to.shape[1]

        print("\n[2/4] TF-IDF on DESIGN-ONLY rewrites ...")
        rdf = pd.read_csv(REWRITE_CSV, dtype={"pmid": str, "study_id": str})
        pmid_to_rew = dict(zip(rdf["pmid"].astype(str),
                                rdf["text_design_only"].astype(str).fillna("")))
        des = [pmid_to_rew.get(p, "") for p in common_pmids]
        X_td = build_tfidf(des, label="(design-only)")
        m = fit_ridge(X_td[train_idx], Y_train, "TF-IDF (design-only)")
        Y_pred = np.asarray(m.predict(X_td[test_idx]), dtype=np.float32)
        results["tfidf_design"] = evaluate(Y_test, Y_pred, "TF-IDF (design-only)")
        results["tfidf_design"]["n_train"] = len(train_idx)
        results["tfidf_design"]["n_features"] = X_td.shape[1]
    else:
        print("\n[skip] TF-IDF baselines (--skip-tfidf)")

    print(f"\n[3/4] Design-only LLM tags — Ridge ({X_train.shape[1]} features) ...")
    m_ridge = fit_ridge(X_train, Y_train, "LLM tags (Ridge)")
    Y_pred = np.asarray(m_ridge.predict(X_test), dtype=np.float32)
    results["design_only_ridge"] = evaluate(Y_test, Y_pred, "Design-only LLM (Ridge)")
    results["design_only_ridge"]["n_train"] = len(train_idx)
    results["design_only_ridge"]["n_features"] = X_train.shape[1]

    print(f"\n[4/4] Design-only LLM tags — Elastic-Net ({X_train.shape[1]} features) ...")
    m_enet = fit_elastic_net(X_train, Y_train, "LLM tags (E-Net)")
    Y_pred = np.asarray(m_enet.predict(X_test), dtype=np.float32)
    results["design_only_enet"] = evaluate(Y_test, Y_pred, "Design-only LLM (ElasticNet)")
    results["design_only_enet"]["n_train"] = len(train_idx)
    results["design_only_enet"]["n_features"] = X_train.shape[1]

    out = {k: {kk: vv for kk, vv in v.items() if kk != "Y_pred"}
           for k, v in results.items()}
    out["split_year"] = SPLIT_YEAR
    out["n_features"] = len(feat_names)
    out["n_studies_total"] = len(common_pmids)
    out["timestamp"] = datetime.now().isoformat()
    if args.merge and EVAL_JSON.exists():
        existing = json.loads(EVAL_JSON.read_text())
        existing.update(out)
        out = existing
    EVAL_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nResults saved to {EVAL_JSON}")

    print(f"\n{'='*55}")
    print(f"SUMMARY (split at {SPLIT_YEAR})")
    print(f"{'='*55}")
    for k, v in results.items():
        print(f"  {v['label']:<28s}  r={v['mean_r']:.4f}  AUC={v['mean_auc']:.4f}")


if __name__ == "__main__":
    main()
