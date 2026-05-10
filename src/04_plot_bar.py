"""
Render the methods-comparison bar plot (Figure 1 for EMNLP).

Reads `eval_results.json` (precomputed by default; or your own re-trained version)
and renders four flavours of the same bar chart:

  fig2_model_comparison.{png,pdf}            — all baselines, abstract + design grouped
  fig2_model_comparison_abstract.{png,pdf}   — abstract-input baselines only
  fig2_model_comparison_design.{png,pdf}     — design-only baselines only
  figure2_prediction_accuracy.{png,pdf}      — single-panel Pearson r view

Run:
    # Uses bundled precomputed JSON (instant; no retraining)
    python src/04_plot_bar.py

    # Render from a JSON you produced yourself by re-running 01-03:
    python src/04_plot_bar.py --eval-json results/predictions/eval_results.json
"""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_JSON = ROOT / "precomputed" / "eval_results.json"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 400, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 13, "font.weight": "medium",
    "axes.titlesize": 16, "axes.titleweight": "bold",
    "axes.labelsize": 14, "axes.labelweight": "bold",
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "legend.title_fontsize": 13,
    "figure.titlesize": 18, "figure.titleweight": "bold",
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.2, "axes.edgecolor": "#222",
    "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.color": "#222", "ytick.color": "#222",
    "text.color": "#111",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
sns.set_theme(style="whitegrid", font_scale=1.15, rc={
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#222", "axes.linewidth": 1.2,
    "grid.color": "#CCC", "grid.linewidth": 0.7,
})


def save_fig(fig, name):
    out_png = FIG_DIR / f"{name}.png"
    out_pdf = FIG_DIR / f"{name}.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"  Saved: {out_png}")
    print(f"  Saved: {out_pdf}")


# ── Color and label maps ──────────────────────────────────────────────────────

_FAMILY_COLORS = {  # (warm — input contains results, cool — design only)
    "neurocontext":  ("#FB8C00", "#039BE5"),
    "text2brain":    ("#E53935", "#43A047"),
    "llmtags":       ("#8D6E63", "#00ACC1"),
    "neurosynth":    ("#F4511E", "#1E88E5"),
    "neuroquery":    ("#FB8C00", "#00ACC1"),
    "tfidf":         ("#8D6E63", "#78909C"),
}
_GCLDA_COLOR     = "#43A047"
_MEANMAP_COLOR   = "#9E9E9E"
_HEADLINE_COLOR  = "#FFB300"
_HEADLINE_KEY    = "design_only_enet"

_FAMILY_OF = {
    "neurocontext":         "neurocontext",
    "neurocontext_design":  "neurocontext",
    "text2brain_abstract":  "text2brain",
    "text2brain_design":    "text2brain",
    "llm_tags_abstract":    "llmtags",
    "design_only_ridge":    "llmtags",
    "design_only_enet":     "llmtags",
    "neurosynth":           "neurosynth",
    "neurosynth_design":    "neurosynth",
    "neuroquery_abstract":  "neuroquery",
    "neuroquery_design":    "neuroquery",
    "neuroquery_scratch_abstract": "neuroquery",
    "neuroquery_scratch_design":   "neuroquery",
    "tfidf_original":       "tfidf",
    "tfidf_design":         "tfidf",
}

_MODEL_LABELS_2L = {
    "mean_map":             ("Mean-map",        "(baseline)"),
    "neurosynth":           ("Neurosynth",      "(abstract)"),
    "neurosynth_design":    ("Neurosynth",      "(design only)"),
    "neuroquery_abstract":  ("NeuroQuery",      "(abstract, pretrained)"),
    "neuroquery_design":    ("NeuroQuery",      "(design only, pretrained)"),
    "neuroquery_scratch_abstract": ("NeuroQuery", "(abstract, retrained)"),
    "neuroquery_scratch_design":   ("NeuroQuery", "(design only, retrained)"),
    "text2brain_abstract":  ("Text2Brain",      "(abstract)"),
    "text2brain_design":    ("Text2Brain",      "(design only)"),
    "gclda":                ("GCLDA",           "(abstract)"),
    "gclda_design":         ("GCLDA",           "(design only)"),
    "tfidf_original":       ("TF-IDF",          "(abstract)"),
    "tfidf_design":         ("TF-IDF",          "(design only)"),
    "llm_tags_abstract":    ("LLM tags",        "(abstract)"),
    "design_only_ridge":    ("LLM tags Ridge",  "(design only)"),
    "design_only_enet":     ("LLM tags E-Net",  "(design only)"),
    "neurocontext":         ("NeuroConText",    "(abstract)"),
    "neurocontext_design":  ("NeuroConText",    "(design only)"),
}

_DEFAULT_GROUP1_KEYS = [  # input contains results
    "neurocontext", "text2brain_abstract", "llm_tags_abstract",
    "neurosynth", "neuroquery_scratch_abstract", "tfidf_original", "gclda",
]
_DEFAULT_GROUP2_KEYS = [  # design only (mean-map folded in)
    "design_only_enet", "neurocontext_design", "text2brain_design",
    "neurosynth_design", "design_only_ridge", "mean_map", "gclda_design",
    "tfidf_design", "neuroquery_scratch_design",
]


def _bar_color(key, group):
    if key == _HEADLINE_KEY:
        return _HEADLINE_COLOR
    if key == "mean_map":
        return _MEANMAP_COLOR
    if key == "gclda":
        return _GCLDA_COLOR
    fam = _FAMILY_OF.get(key)
    if fam is None:
        return "#888888"
    warm, cool = _FAMILY_COLORS[fam]
    return warm if group == "g1" else cool


def _hanley_se_auc(auc, n):
    if not auc or auc <= 0 or auc >= 1 or not n:
        return 0.0
    return float(np.sqrt(auc * (1.0 - auc) / n))


def _two_line_label(key):
    line1, _ = _MODEL_LABELS_2L.get(key, (key, ""))
    return line1


def _bracket(ax, x_lo, x_hi, label, color, y_top, y_bot):
    rng = y_top - y_bot
    arrow_y = y_bot + rng * 0.80
    text_y  = y_bot + rng * 0.87
    ax.annotate("", xy=(x_lo - 0.45, arrow_y), xytext=(x_hi + 0.45, arrow_y),
                 arrowprops=dict(arrowstyle="-", color=color, lw=2.2),
                 annotation_clip=False)
    for x_end in (x_lo - 0.45, x_hi + 0.45):
        ax.plot([x_end, x_end], [arrow_y, arrow_y - rng * 0.025],
                 color=color, lw=2.2, clip_on=False)
    ax.text((x_lo + x_hi) / 2, text_y, label,
             ha="center", va="bottom",
             fontsize=14, fontweight="bold", color=color, clip_on=False)


def _render_model_comparison(data, candidate_keys, title, filename,
                              group1_keys=None, group2_keys=None):
    """Two-panel grouped bar chart: Pearson r (left) + AUC (right)."""
    if group1_keys is None:
        group1_keys = [k for k in _DEFAULT_GROUP1_KEYS if k in candidate_keys]
    if group2_keys is None:
        group2_keys = [k for k in _DEFAULT_GROUP2_KEYS if k in candidate_keys]

    def _present(keys):
        out = []
        for k in keys:
            if k in data and isinstance(data[k], dict) and "mean_r" in data[k]:
                out.append((k, data[k]))
        return sorted(out, key=lambda kv: kv[1]["mean_r"], reverse=True)

    g1 = _present(group1_keys)
    g2 = _present(group2_keys)

    if not g1 and not g2:
        print(f"  [{filename}] No models to plot")
        return

    STEP = 1.40
    GAP  = 1.6
    xs, group_tags, items = [], [], []
    cursor = 0.0
    g1_xs = []
    for k, v in g1:
        xs.append(cursor); g1_xs.append(cursor)
        items.append((k, v)); group_tags.append("g1")
        cursor += STEP
    g2_xs = []
    if g2:
        if g1: cursor += GAP
        for k, v in g2:
            xs.append(cursor); g2_xs.append(cursor)
            items.append((k, v)); group_tags.append("g2")
            cursor += STEP

    keys     = [k for k, _ in items]
    mean_rs  = np.array([v["mean_r"]    for _, v in items])
    se_rs    = np.array([v.get("se_r", 0.0) for _, v in items])
    aucs     = np.array([v["mean_auc"]  for _, v in items])
    n_tests  = np.array([v.get("n_test", 0) for _, v in items])
    se_aucs  = np.array([_hanley_se_auc(a, n) for a, n in zip(aucs, n_tests)])
    colors   = [_bar_color(k, g) for k, g in zip(keys, group_tags)]
    labs     = [_two_line_label(k) for k in keys]
    edgecols = ["black" if k == _HEADLINE_KEY else "white" for k in keys]
    edgew    = [2.2     if k == _HEADLINE_KEY else 1.1     for k in keys]

    n_total = len(items)
    fig_w = max(16.0, 1.15 * n_total + 4.0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, 7.8),
                                    gridspec_kw={"wspace": 0.18})
    xs = np.array(xs)

    if g1_xs:
        ax1.axvspan(min(g1_xs) - 0.55, max(g1_xs) + 0.55,
                     color="#FFE0B2", alpha=0.45, zorder=0)
        ax2.axvspan(min(g1_xs) - 0.55, max(g1_xs) + 0.55,
                     color="#FFE0B2", alpha=0.45, zorder=0)
    if g2_xs:
        ax1.axvspan(min(g2_xs) - 0.55, max(g2_xs) + 0.55,
                     color="#BBDEFB", alpha=0.45, zorder=0)
        ax2.axvspan(min(g2_xs) - 0.55, max(g2_xs) + 0.55,
                     color="#BBDEFB", alpha=0.45, zorder=0)

    y1_top = max(mean_rs + se_rs) * 1.55
    y2_top = 0.80

    ax1.bar(xs, mean_rs, yerr=se_rs, color=colors, edgecolor=edgecols,
            linewidth=edgew, capsize=5, width=0.80, zorder=2,
            error_kw={"ecolor": "#111", "elinewidth": 1.4, "capthick": 1.4})
    for x, mr, se in zip(xs, mean_rs, se_rs):
        ax1.text(x, mr + se + 0.004, f"{mr:.3f}",
                 ha="center", fontsize=12, fontweight="bold", color="#111")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labs, rotation=30, ha="right",
                         fontsize=12, fontweight="bold", color="#111")
    ax1.set_ylabel("Voxel-wise Pearson $r$",
                    fontweight="bold", fontsize=15, color="#111")
    ax1.set_title("(a) Prediction accuracy",
                   fontweight="bold", pad=14, fontsize=16, loc="left", color="#111")
    ax1.set_ylim(0, y1_top)
    ax1.grid(axis="y", alpha=0.35, lw=0.8)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", labelsize=12)

    ax2.bar(xs, aucs, yerr=se_aucs, color=colors, edgecolor=edgecols,
            linewidth=edgew, capsize=5, width=0.80, zorder=2,
            error_kw={"ecolor": "#111", "elinewidth": 1.4, "capthick": 1.4})
    for x, a, se in zip(xs, aucs, se_aucs):
        ax2.text(x, a + se + 0.005, f"{a:.3f}",
                 ha="center", fontsize=12, fontweight="bold", color="#111")
    ax2.axhline(0.5, color="#555", ls=":", lw=1.4)
    x_left = xs.min() - 0.5
    ax2.text(x_left - 0.20, 0.5, "chance",
              ha="right", va="center", fontsize=11, color="#333",
              fontstyle="italic", fontweight="bold", clip_on=False)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labs, rotation=30, ha="right",
                         fontsize=12, fontweight="bold", color="#111")
    ax2.set_ylabel("ROC-AUC", fontweight="bold", fontsize=15, color="#111")
    ax2.set_title("(b) Classification accuracy",
                   fontweight="bold", pad=14, fontsize=16, loc="left", color="#111")
    ax2.set_ylim(0.45, y2_top)
    ax2.grid(axis="y", alpha=0.35, lw=0.8)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", labelsize=12)

    if g1_xs:
        _bracket(ax1, min(g1_xs), max(g1_xs),
                  "Input: Abstract", "#BF360C", y1_top, 0.0)
        _bracket(ax2, min(g1_xs), max(g1_xs),
                  "Input: Abstract", "#BF360C", y2_top, 0.45)
    if g2_xs:
        _bracket(ax1, min(g2_xs), max(g2_xs),
                  "Input: Study Design", "#0D47A1", y1_top, 0.0)
        _bracket(ax2, min(g2_xs), max(g2_xs),
                  "Input: Study Design", "#0D47A1", y2_top, 0.45)

    unique_n = sorted({int(n) for n in n_tests if n})
    if unique_n:
        suffix = f" (N = {unique_n[-1]:,} test studies, year ≥ 2020)"
    else:
        suffix = ""
    fig.suptitle(f"{title}{suffix}",
                  fontsize=19, fontweight="bold", y=1.04, color="#0B0B0B")
    fig.tight_layout()
    save_fig(fig, filename)


def _render_single_metric(data, candidate_keys, title, filename, which,
                            group1_keys=None, group2_keys=None):
    """Single-panel version. `which` ∈ {'r', 'auc'}."""
    if which not in ("r", "auc"):
        raise ValueError(f"which must be 'r' or 'auc', got {which!r}")

    if group1_keys is None:
        group1_keys = [k for k in _DEFAULT_GROUP1_KEYS if k in candidate_keys]
    if group2_keys is None:
        group2_keys = [k for k in _DEFAULT_GROUP2_KEYS if k in candidate_keys]

    def _present(keys):
        out = [(k, data[k]) for k in keys
               if k in data and isinstance(data[k], dict) and "mean_r" in data[k]]
        return sorted(out, key=lambda kv: kv[1]["mean_r"], reverse=True)

    g1 = _present(group1_keys)
    g2 = _present(group2_keys)
    if not g1 and not g2:
        print(f"  [{filename}] No models to plot")
        return

    STEP = 1.40
    GAP  = 1.6
    xs, group_tags, items = [], [], []
    cursor = 0.0
    g1_xs = []
    for k, v in g1:
        xs.append(cursor); g1_xs.append(cursor)
        items.append((k, v)); group_tags.append("g1"); cursor += STEP
    g2_xs = []
    if g2:
        if g1: cursor += GAP
        for k, v in g2:
            xs.append(cursor); g2_xs.append(cursor)
            items.append((k, v)); group_tags.append("g2"); cursor += STEP

    keys     = [k for k, _ in items]
    mean_rs  = np.array([v["mean_r"]    for _, v in items])
    se_rs    = np.array([v.get("se_r", 0.0) for _, v in items])
    aucs     = np.array([v["mean_auc"]  for _, v in items])
    n_tests  = np.array([v.get("n_test", 0) for _, v in items])
    se_aucs  = np.array([_hanley_se_auc(a, n) for a, n in zip(aucs, n_tests)])
    colors   = [_bar_color(k, g) for k, g in zip(keys, group_tags)]
    labs     = [_two_line_label(k) for k in keys]
    edgecols = ["black" if k == _HEADLINE_KEY else "white" for k in keys]
    edgew    = [2.2     if k == _HEADLINE_KEY else 1.1     for k in keys]

    n_total = len(items)
    fig_w = max(11.0, 1.15 * n_total + 4.0)
    fig, ax = plt.subplots(figsize=(fig_w, 7.8))
    xs = np.array(xs)

    if g1_xs:
        ax.axvspan(min(g1_xs) - 0.55, max(g1_xs) + 0.55,
                    color="#FFE0B2", alpha=0.45, zorder=0)
    if g2_xs:
        ax.axvspan(min(g2_xs) - 0.55, max(g2_xs) + 0.55,
                    color="#BBDEFB", alpha=0.45, zorder=0)

    if which == "r":
        values = mean_rs; errors = se_rs
        y_top  = max(mean_rs + se_rs) * 1.55
        y_bot  = 0.0
        ylabel = "Voxel-wise Pearson $r$"
        title_ax = "Prediction accuracy"
    else:
        values = aucs;   errors = se_aucs
        y_top  = 0.90
        y_bot  = 0.45
        ylabel = "ROC-AUC"
        title_ax = "Classification accuracy"

    ax.bar(xs, values, yerr=errors, color=colors, edgecolor=edgecols,
            linewidth=edgew, capsize=5, width=0.80, zorder=2,
            error_kw={"ecolor": "#111", "elinewidth": 1.4, "capthick": 1.4})
    for x, val, err in zip(xs, values, errors):
        ax.text(x, val + err + (0.004 if which == "r" else 0.005),
                f"{val:.3f}", ha="center", fontsize=12, fontweight="bold",
                color="#111")
    if which == "auc":
        ax.axhline(0.5, color="#555", ls=":", lw=1.4)
        x_left = xs.min() - 0.5
        ax.text(x_left - 0.20, 0.5, "chance",
                 ha="right", va="center", fontsize=11, color="#333",
                 fontstyle="italic", fontweight="bold", clip_on=False)
    ax.set_xticks(xs)
    ax.set_xticklabels(labs, rotation=30, ha="right",
                        fontsize=12, fontweight="bold", color="#111")
    ax.set_ylabel(ylabel, fontweight="bold", fontsize=15, color="#111")
    ax.set_title(title_ax, fontweight="bold", pad=14,
                  fontsize=16, loc="left", color="#111")
    ax.set_ylim(y_bot, y_top)
    ax.grid(axis="y", alpha=0.35, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=12)

    if g1_xs:
        _bracket(ax, min(g1_xs), max(g1_xs),
                  "Input: Abstract", "#BF360C", y_top, y_bot)
    if g2_xs:
        _bracket(ax, min(g2_xs), max(g2_xs),
                  "Input: Study Design", "#0D47A1", y_top, y_bot)

    unique_n = sorted({int(n) for n in n_tests if n})
    suffix = f" (N = {unique_n[-1]:,} test studies, year ≥ 2020)" if unique_n else ""
    fig.suptitle(f"{title}{suffix}",
                  fontsize=19, fontweight="bold", y=1.04, color="#0B0B0B")
    fig.tight_layout()
    save_fig(fig, filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", default=str(DEFAULT_EVAL_JSON),
                        help="Path to eval_results.json (default: bundled precomputed).")
    args = parser.parse_args()

    eval_path = Path(args.eval_json)
    if not eval_path.exists():
        raise FileNotFoundError(f"eval json not found: {eval_path}")

    print(f"Reading: {eval_path}")
    data = json.loads(eval_path.read_text())
    n_models = sum(1 for v in data.values() if isinstance(v, dict) and "mean_r" in v)
    print(f"  {n_models} model entries\n")

    order_full = [
        "mean_map",
        "tfidf_original", "tfidf_design",
        "neurosynth", "neurosynth_design",
        "neuroquery_scratch_abstract", "neuroquery_scratch_design",
        "text2brain_abstract", "text2brain_design",
        "gclda", "gclda_design",
        "llm_tags_abstract",
        "design_only_ridge", "design_only_enet",
        "neurocontext", "neurocontext_design",
    ]
    order_abstract = [
        "mean_map", "tfidf_original", "neurosynth",
        "neuroquery_scratch_abstract", "text2brain_abstract",
        "gclda", "llm_tags_abstract", "neurocontext",
    ]
    order_design = [
        "mean_map", "tfidf_design", "neurosynth_design",
        "neuroquery_scratch_design", "text2brain_design",
        "design_only_ridge", "design_only_enet",
        "neurocontext_design", "gclda_design",
    ]

    _render_model_comparison(
        data, order_full,
        "Predicting Brain Activation: Benchmarking Baselines on NeuroStore",
        "fig2_model_comparison")
    _render_model_comparison(
        data, order_abstract,
        "Brain Activation Prediction from Abstracts",
        "fig2_model_comparison_abstract")
    _render_model_comparison(
        data, order_design,
        "Brain Activation Prediction from Study-Design Text",
        "fig2_model_comparison_design")
    _render_single_metric(
        data, order_full,
        "Voxel-wise Prediction Accuracy across Baselines",
        "figure2_prediction_accuracy", which="r")

    print(f"\nFigures written to {FIG_DIR}/")


if __name__ == "__main__":
    main()
