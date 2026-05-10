"""
Render the headline 3-panel baseline comparison figure.

Panel (a) Input: Abstract        — bar chart, mean voxel-wise Pearson r
Panel (b) Input: Study Design    — bar chart, LLM tags (E-Net) highlighted
Panel (c) Parameter efficiency   — log-scale, LLM tags sweep + single-point methods

Reads (defaults — bundled precomputed):
  precomputed/eval_results.json                       eval JSON from scripts 01–03
  precomputed/sparsity_v2/cache/llm_tags_eval.json    Panel C sweep cache
  precomputed/sparsity_v2/sweep_per_study_r.npz       Panel C bootstrap CIs

Output:
  results/figures/baselines_3panel.{png,pdf}

Run:
    # 1. Use the bundled precomputed inputs (instant; no retraining)
    python src/05_render_figure.py

    # 2. Render from results YOU produced via scripts 01-04 (--from-results
    #    swaps both eval JSON and sparsity dir to the results/ tree)
    python src/05_render_figure.py --from-results

    # 3. Or point at custom paths individually
    python src/05_render_figure.py \\
        --eval-json   path/to/eval_results.json \\
        --sparsity-dir path/to/sparsity_v2/
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

ROOT      = Path(__file__).resolve().parent.parent
EVAL_JSON = ROOT / "precomputed" / "eval_results.json"
SP_CACHE  = ROOT / "precomputed" / "sparsity_v2" / "cache"
PER_STUDY = ROOT / "precomputed" / "sparsity_v2" / "sweep_per_study_r.npz"
FIG_DIR   = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Color palette — perceptually distinct, semantically tied to method family.
# Warm gold for the "hero" method (LLM tags), cool blues for analytical
# regression methods, teal for neural baselines, near-black for the
# transformer-context method, orange for term-frequency, violet for the
# probabilistic topic model, neutral gray for the no-input floor.
# ─────────────────────────────────────────────────────────────────────────────
COLOR = {
    "llm_enet":     "#FFB300",   # vivid amber — hero, design E-Net
    "llm_ridge":    "#FFD54F",   # bright pale amber — Ridge variants
    "nq_scratch":   "#2962FF",   # saturated blue — refit-from-scratch NQ
    "text2brain":   "#00BFA5",   # vivid teal-green
    "neurocontext": "#7B1FA2",   # bright violet
    "neurosynth":   "#FF6F00",   # deep vivid orange
    "gclda":        "#C2185B",   # rich crimson-pink
    "mean_map":     "#B0BEC5",   # light cool gray (neutral floor)
}

PANEL_A = [
    ("neuroquery_scratch_abstract", "NQ-scratch (abstract)", COLOR["nq_scratch"],   False),
    ("neurocontext",                "NeuroConText",          COLOR["neurocontext"], False),
    ("text2brain_abstract",         "Text2Brain (abstract)", COLOR["text2brain"],   False),
    ("llm_tags_abstract",           "LLM tags (abstract)",   COLOR["llm_ridge"],    False),
    ("neurosynth",                  "Neurosynth",            COLOR["neurosynth"],   False),
    ("mean_map",                    "Mean-map",              COLOR["mean_map"],     False),
    ("gclda",                       "GCLDA",                 COLOR["gclda"],        False),
]

PANEL_B = [
    ("design_only_enet",          "LLM tags (design, E-Net)", COLOR["llm_enet"],     True),
    ("neurocontext_design",       "NeuroConText (design)",    COLOR["neurocontext"], False),
    ("text2brain_design",         "Text2Brain (design)",      COLOR["text2brain"],   False),
    ("neurosynth_design",         "Neurosynth (design)",      COLOR["neurosynth"],   False),
    ("design_only_ridge",         "LLM tags (design, Ridge)", COLOR["llm_ridge"],    False),
    ("mean_map",                  "Mean-map",                 COLOR["mean_map"],     False),
    ("neuroquery_scratch_design", "NQ-scratch (design)",      COLOR["nq_scratch"],   False),
    ("gclda_design",              "GCLDA (design)",           COLOR["gclda"],        False),
]

LLM_KS = [1, 3, 10, 30, 100, 177]

# (eval-key, label, k, color, marker, marker-size)
SINGLE_POINTS = [
    ("gclda_design",        "GCLDA  (k = 100)",          100,  COLOR["gclda"],        "P", 12),
    ("text2brain_design",   "Text2Brain  (k = 768)",     768,  COLOR["text2brain"],   "X", 13),
    ("neurocontext_design", "NeuroConText  (k = 768)",   768,  COLOR["neurocontext"], "*", 17),
    ("neurosynth_design",   "Neurosynth  (k = 3,228)",   3228, COLOR["neurosynth"],   "^", 12),
]

N_BOOT     = 1000
BOOT_SEED  = 42
BOOT_ALPHA = 0.05


def bootstrap_ci(r):
    r = np.asarray(r, dtype=np.float64)
    if len(r) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(r), size=(N_BOOT, len(r)))
    means = r[idx].mean(axis=1)
    return (float(np.percentile(means, 100 * BOOT_ALPHA / 2)),
            float(np.percentile(means, 100 * (1 - BOOT_ALPHA / 2))))


def load_llm_curve(per_study):
    cache = json.loads((SP_CACHE / "llm_tags_eval.json").read_text())
    out = {"k": [], "mean_r": [], "ci_lo": [], "ci_hi": []}
    for k in LLM_KS:
        rec = cache.get(str(k))
        if rec is None:
            continue
        mean_r = float(rec["mean_r"])
        rs = rec.get("r_values")
        if rs:
            lo, hi = bootstrap_ci(np.asarray(rs, dtype=np.float64))
        elif f"llm_tags__k{k}" in per_study.files:
            lo, hi = bootstrap_ci(per_study[f"llm_tags__k{k}"])
        else:
            se = float(rec.get("se_r", 0.0))
            lo, hi = mean_r - 1.96 * se, mean_r + 1.96 * se
        out["k"].append(k); out["mean_r"].append(mean_r)
        out["ci_lo"].append(lo); out["ci_hi"].append(hi)
    return out


def make_bar_panel(ax, ev, panel_spec, title):
    """Sort by mean_r desc; bar chart with value labels above each bar."""
    rows = []
    for key, label, color, is_star in panel_spec:
        v = ev.get(key)
        if not isinstance(v, dict) or "mean_r" not in v:
            continue
        rows.append({
            "key":   key, "label": label, "color": color,
            "mean":  float(v["mean_r"]),
            "se":    float(v.get("se_r", 0.0)),
            "star":  is_star,
        })
    rows.sort(key=lambda r: -r["mean"])

    n = len(rows)
    # Slight gap to the right of the highlighted bar so it visually pops out
    # from the rest of the cluster.
    xs = np.arange(n, dtype=float)
    star_idx = next((i for i, r in enumerate(rows) if r["star"]), None)
    if star_idx is not None:
        xs[star_idx + 1:] += 0.22

    means = [r["mean"]  for r in rows]
    ses   = [r["se"]    for r in rows]
    cols  = [r["color"] for r in rows]
    edges = ["#5b4500" if r["star"] else "white" for r in rows]
    lws   = [2.6        if r["star"] else 1.0    for r in rows]

    ax.bar(xs, means, yerr=ses, color=cols, edgecolor=edges, linewidth=lws,
           capsize=3.5, width=0.84,
           error_kw={"elinewidth": 1.0, "ecolor": "#444"})

    for x, r in zip(xs, rows):
        weight = "bold" if r["star"] else "semibold"
        size   = 11.5  if r["star"] else 10.5
        ax.text(x, r["mean"] + r["se"] + 0.0030,
                 f"{r['mean']:.3f}",
                 ha="center", va="bottom", fontsize=size, fontweight=weight,
                 color="#1f1f1f")

    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows], rotation=28, ha="right",
                        rotation_mode="anchor", fontsize=11.0)
    ax.set_ylabel("Mean voxel-wise Pearson r", fontsize=12)
    ax.set_title(title, fontweight="bold", pad=11, loc="left", fontsize=13.5)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=10.5)


def make_paramefficiency_panel(ax, ev, per_study):
    llm = load_llm_curve(per_study)
    x  = np.asarray(llm["k"], dtype=float)
    y  = np.asarray(llm["mean_r"], dtype=float)
    lo = np.asarray(llm["ci_lo"], dtype=float)
    hi = np.asarray(llm["ci_hi"], dtype=float)

    ax.fill_between(x, lo, hi, color=COLOR["llm_enet"], alpha=0.18,
                     linewidth=0, zorder=3)
    ax.plot(x, y, color=COLOR["llm_enet"], linewidth=2.4, marker="o",
             markersize=9, markerfacecolor=COLOR["llm_enet"],
             markeredgecolor="white", markeredgewidth=1.3,
             label="LLM tags, E-Net  (k = 1 → 177)", zorder=6)

    for key, label, k, color, marker, ms in SINGLE_POINTS:
        v = ev.get(key)
        if not isinstance(v, dict) or "mean_r" not in v:
            continue
        mean_r = float(v["mean_r"])
        rs = v.get("r_values")
        if rs:
            ci_lo, ci_hi = bootstrap_ci(np.asarray(rs, dtype=np.float64))
        else:
            se = float(v.get("se_r", 0.0))
            ci_lo, ci_hi = mean_r - 1.96 * se, mean_r + 1.96 * se
        ax.errorbar(k, mean_r,
                     yerr=[[mean_r - ci_lo], [ci_hi - mean_r]],
                     fmt=marker, color=color, markersize=ms,
                     markerfacecolor=color, markeredgecolor="white",
                     markeredgewidth=1.2, elinewidth=1.0, capsize=3,
                     ecolor=color, label=label, zorder=6)

    mm = ev.get("mean_map")
    if isinstance(mm, dict) and "mean_r" in mm:
        ax.axhline(float(mm["mean_r"]), color=COLOR["mean_map"],
                   linewidth=1.4, linestyle=(0, (5, 4)), alpha=0.85,
                   zorder=2, label="Mean-map  (no learned input)")

    ax.set_xscale("log")
    ax.set_xlim(0.7, 6.5e3)
    ax.set_xlabel("Number of input features  (log scale)", fontsize=12)
    ax.set_ylabel("Mean voxel-wise Pearson r", fontsize=12)
    ax.set_title("(c)  Parameter efficiency", fontweight="bold",
                 pad=11, loc="left", fontsize=13.5)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.grid(axis="x", which="both", linestyle=":", alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10.5)

    leg = ax.legend(
        loc="upper left", bbox_to_anchor=(0.012, 0.985),
        title="Method  (input features k)",
        title_fontsize=11,
        frameon=True, fancybox=False, edgecolor="#cfcfcf",
        framealpha=0.95, borderpad=0.8,
        handlelength=1.8, borderaxespad=0.0, fontsize=10.5, ncol=1,
    )
    leg.get_title().set_fontweight("bold")
    leg.get_title().set_color("#222")
    leg.get_frame().set_linewidth(0.7)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", default=None,
                        help="Path to eval_results.json (default: bundled precomputed).")
    parser.add_argument("--sparsity-dir", default=None,
                        help="Directory holding cache/llm_tags_eval.json + sweep_per_study_r.npz "
                             "(default: bundled precomputed/sparsity_v2/).")
    parser.add_argument("--from-results", action="store_true",
                        help="Shortcut: read freshly-trained outputs from results/ instead of "
                             "the bundled precomputed/. Equivalent to passing --eval-json "
                             "results/neurostore_design/predictions/eval_results.json + "
                             "--sparsity-dir results/neurostore_design/sparsity_v2/.")
    parser.add_argument("--split-year", type=int, default=2020,
                        help="Subtitle text (also looks up split-suffixed sparsity dir when != 2020).")
    parser.add_argument("--out-suffix", type=str, default="",
                        help="Append to figure filename (e.g. '_split2024').")
    args = parser.parse_args()

    if args.from_results:
        if args.eval_json is None:
            args.eval_json = str(ROOT / "results" / "neurostore_design"
                                  / "predictions" / "eval_results.json")
        if args.sparsity_dir is None:
            args.sparsity_dir = str(ROOT / "results" / "neurostore_design" / "sparsity_v2")

    eval_path = Path(args.eval_json) if args.eval_json else EVAL_JSON
    if not eval_path.exists():
        raise FileNotFoundError(f"eval json not found: {eval_path}")

    global SP_CACHE, PER_STUDY
    if args.sparsity_dir:
        sp_dir    = Path(args.sparsity_dir)
        SP_CACHE  = sp_dir / "cache"
        PER_STUDY = sp_dir / "sweep_per_study_r.npz"
    if args.split_year != 2020:
        sp_dir    = SP_CACHE.parent.parent / f"sparsity_v2_split{args.split_year}"
        SP_CACHE  = sp_dir / "cache"
        PER_STUDY = sp_dir / "sweep_per_study_r.npz"
        if not args.out_suffix:
            args.out_suffix = f"_split{args.split_year}"

    print("=" * 70)
    print(f"BASELINES 3-PANEL FIGURE  (split {args.split_year})")
    print(f"  EVAL_JSON: {eval_path}")
    print(f"  SP_CACHE:  {SP_CACHE}")
    print("=" * 70)

    ev = json.loads(eval_path.read_text())
    per_study = np.load(PER_STUDY) if PER_STUDY.exists() else type("E", (), {"files": []})()

    from collections import Counter
    keys_for_n = [k for k, *_ in PANEL_A] + [k for k, *_ in PANEL_B]
    ns = [int(ev[k]["n_test"]) for k in keys_for_n
          if isinstance(ev.get(k), dict) and "n_test" in ev[k]]
    primary_n = Counter(ns).most_common(1)[0][0] if ns else None
    subtitle_n = f"n = {primary_n:,}" if primary_n else "n = ?"

    plt.rcParams.update({
        "figure.dpi":       150,
        "savefig.dpi":      300,
        "savefig.bbox":     "tight",
        "font.family":      "DejaVu Sans",
        "font.size":        10.5,
        "axes.titlesize":   12.0,
        "axes.labelsize":   11.0,
        "xtick.labelsize":  9.5,
        "ytick.labelsize":  9.5,
        "legend.fontsize":  8.8,
        "figure.facecolor": "white",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.linewidth":    1.0,
    })

    fig = plt.figure(figsize=(20.0, 7.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.05, 1.85], wspace=0.28)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[0, 2])

    fig.suptitle("Voxel-wise Prediction Accuracy across Baselines",
                 fontsize=19, fontweight="bold", y=0.985, color="#0f0f0f")
    fig.text(0.5, 0.915,
             f"Test set: year ≥ {args.split_year}   •   {subtitle_n} studies",
             ha="center", fontsize=14, fontweight="bold", color="#333")

    make_bar_panel(axA, ev, PANEL_A, "(a)  Input — Abstract")
    make_bar_panel(axB, ev, PANEL_B, "(b)  Input — Study Design")
    make_paramefficiency_panel(axC, ev, per_study)

    axA.set_ylim(0.0, 0.118)
    axB.set_ylim(0.0, 0.118)
    axC.set_ylim(0.0, 0.095)

    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.subplots_adjust(top=0.82)

    out_png = FIG_DIR / f"baselines_3panel{args.out_suffix}.png"
    out_pdf = FIG_DIR / f"baselines_3panel{args.out_suffix}.pdf"
    fig.savefig(out_png)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"\n  saved {out_png}")
    print(f"  saved {out_pdf}")


if __name__ == "__main__":
    main()
