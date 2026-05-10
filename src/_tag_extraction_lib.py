"""
LLM tag extraction — pilot (50 studies x 3 passes) or full corpus.

Pipeline:
  1. Load NeuroQuery corpus metadata (PMID, abstract, year)
  2. Select studies (50 pilot with domain diversity, or full corpus)
  3. For each study: call the LLM N passes with temperature=0.7
  4. Save all raw responses + parsed JSON tags
  5. Compute per-category inter-run agreement (Jaccard similarity)
  6. Flag uncertain/low-agreement tags for manual review

Run (pilot):
    uv run python src/_tag_extraction_lib.py

Run (full corpus, 3 passes, v2 schema):
    uv run python src/_tag_extraction_lib.py --full-corpus --passes 3

Requirements:
    ANTHROPIC_API_KEY set in .env or environment
    NeuroQuery data downloaded (run 01_download_neuroquery.py first)

Cost estimate (full corpus, 3 passes, haiku):
    ~13,400 studies × 3 runs × ~900 tokens input × ~400 tokens output
    ≈ 36M input + 16M output tokens
    ≈ $93 at claude-haiku-4-5 pricing (input $0.80/Mtok, output $4/Mtok)
"""

import json
import os
import re
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
NQ_DIR = DATA_DIR / "neuroquery"
RESULTS_DIR = ROOT / "results" / "tags"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SCHEMA_PATH = ROOT / "configs" / "tag_schema.json"
PILOT_ABSTRACTS_PATH = RESULTS_DIR / "pilot_50_abstracts.csv"
RAW_RESPONSES_PATH = RESULTS_DIR / "pilot_raw_responses.jsonl"
PARSED_TAGS_PATH = RESULTS_DIR / "pilot_parsed_tags.csv"
AGREEMENT_PATH = RESULTS_DIR / "pilot_agreement_report.json"

# ── Config ─────────────────────────────────────────────────────────────────────
PILOT_N = 50
PASSES_PER_STUDY = 3
TEMPERATURE = 0.7
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")  # cheap default
MAX_TOKENS = 2048  # v2 schema has 10 categories → longer JSON output
RATE_LIMIT_SLEEP = 0.3  # seconds between API calls

# Domain targets for diversity sampling (label → search keywords)
DOMAIN_TARGETS = {
    "motor": ["finger tapping", "hand movement", "motor execution", "grasping"],
    "visual": ["visual cortex", "visual perception", "object recognition", "face perception"],
    "language": ["language comprehension", "reading", "semantic processing", "naming"],
    "memory": ["working memory", "episodic memory", "recall", "recognition memory"],
    "emotion": ["emotional processing", "fear", "amygdala", "affect"],
    "attention": ["attention", "selective attention", "sustained attention", "cue"],
    "social": ["theory of mind", "mentalizing", "social cognition", "empathy"],
    "reward": ["reward", "decision making", "reinforcement", "monetary"],
    "perception": ["tactile", "somatosensory", "auditory cortex", "pain"],
    "rest_dmn": ["default mode", "resting state", "mind wandering", "self-referential"],
}
STUDIES_PER_DOMAIN = 5


# ── Load schema ────────────────────────────────────────────────────────────────
def load_schema() -> dict:
    with open(SCHEMA_PATH) as f:
        return json.load(f)


def schema_to_prompt_block(schema: dict) -> str:
    """Format the tag schema as a readable prompt block."""
    lines = []
    for cat_key, cat in schema.items():
        if cat_key.startswith("_"):
            continue
        values_str = ", ".join(f'"{v}"' for v in cat["values"])
        lines.append(f"## {cat_key}")
        lines.append(f"Description: {cat['description']}")
        lines.append(f"Selection: {cat['selection']} (select all that apply)")
        lines.append(f"Valid values: [{values_str}]")
        if cat.get("notes"):
            lines.append(f"Notes: {cat['notes']}")
        lines.append("")
    return "\n".join(lines)


# ── Study selection ────────────────────────────────────────────────────────────
def find_neuroquery_metadata() -> Path:
    """
    Locate the enriched corpus metadata (with abstract + year columns).
    Falls back to the raw NeuroQuery metadata if enrichment hasn't been run yet,
    but that file lacks abstracts and years — run 01_download_neuroquery.py first.
    """
    enriched = NQ_DIR / "corpus_metadata_enriched.csv"
    if enriched.exists():
        return enriched
    # Fallback: raw metadata (no abstracts — will fail gracefully below)
    candidates = list(NQ_DIR.rglob("corpus_metadata.csv"))
    if candidates:
        print("WARNING: Using raw corpus_metadata.csv (no abstracts). "
              "Run 01_download_neuroquery.py to fetch abstracts from PubMed.")
        return candidates[0]
    raise FileNotFoundError(
        f"No metadata found under {NQ_DIR}. "
        "Run the NeuroQuery package (auto-fetched) first."
    )


def select_pilot_studies(meta_path: Path, schema: dict) -> pd.DataFrame:
    """
    Select 50 diverse studies from the NeuroQuery corpus.

    Strategy:
    - For each domain, use TF-IDF term matching against the abstract column
      to rank studies by relevance, then take the top-N
    - Deduplicate across domains so no study appears twice
    """
    print(f"Loading metadata from {meta_path} ...")
    meta = pd.read_csv(meta_path)

    # Detect abstract column name
    abs_col = None
    for col in ["abstract", "text", "Abstract", "Text"]:
        if col in meta.columns:
            abs_col = col
            break
    if abs_col is None:
        raise ValueError(f"No abstract column found. Columns: {list(meta.columns)}")

    # Drop rows with empty abstracts
    meta = meta.dropna(subset=[abs_col])
    meta = meta[meta[abs_col].str.strip().str.len() > 50].copy()
    print(f"  Studies with abstracts: {len(meta)}")

    selected_pmids: set = set()
    rows_selected = []

    for domain, keywords in DOMAIN_TARGETS.items():
        # Score each study by keyword count in abstract
        def score(text: str) -> int:
            text_lower = text.lower()
            return sum(kw.lower() in text_lower for kw in keywords)

        meta["_score"] = meta[abs_col].apply(score)
        candidates = meta[meta["_score"] > 0].sort_values("_score", ascending=False)
        candidates = candidates[~candidates["pmid"].isin(selected_pmids)]

        taken = 0
        for _, row in candidates.iterrows():
            if taken >= STUDIES_PER_DOMAIN:
                break
            selected_pmids.add(row["pmid"])
            rows_selected.append({**row.to_dict(), "target_domain": domain})
            taken += 1

        # If not enough keyword matches, take random rows
        if taken < STUDIES_PER_DOMAIN:
            remaining = meta[~meta["pmid"].isin(selected_pmids)]
            fillers = remaining.sample(
                min(STUDIES_PER_DOMAIN - taken, len(remaining)), random_state=42
            )
            for _, row in fillers.iterrows():
                selected_pmids.add(row["pmid"])
                rows_selected.append({**row.to_dict(), "target_domain": domain + "_filler"})

    pilot_df = pd.DataFrame(rows_selected).drop(columns=["_score"], errors="ignore")
    pilot_df = pilot_df.head(PILOT_N)
    pilot_df.to_csv(PILOT_ABSTRACTS_PATH, index=False)
    print(f"  Selected {len(pilot_df)} pilot studies → {PILOT_ABSTRACTS_PATH}")
    print(f"  Domain distribution:\n{pilot_df['target_domain'].value_counts().to_string()}\n")
    return pilot_df


# ── LLM extraction ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are an expert neuroimaging researcher annotating published fMRI studies for \
a structured meta-analysis database. Your task is to extract experimental design \
tags from a study abstract using a fixed schema. Be precise and conservative. \
Use "not_mentioned" when the abstract does not discuss a category at all. \
Use "ambiguous" when the abstract mentions a category but the information is \
vague or contradictory. Use "uncertain" when you recognize relevant information \
but cannot confidently map it to any listed value.\
"""


def build_user_prompt(abstract: str, schema_block: str, schema: dict) -> str:
    # Dynamically build example JSON from schema categories
    example_values = {
        "stimulus_modality": ["visual"],
        "stimulus_type": ["faces", "faces_emotional"],
        "cognitive_domain": ["emotion_recognition", "attention_selective"],
        "task_paradigm": ["emotional_face_task"],
        "task_structure": ["event_related"],
        "response_type": ["button_press_binary"],
        "subject_population": ["healthy_adults"],
        "clinical_condition": ["none_healthy_only"],
        "brain_region_mentioned": ["amygdala", "fusiform_ffa", "prefrontal_vlpfc"],
        "contrast_type": ["task_A_vs_task_B"],
    }
    # Only include categories present in the current schema
    categories = [k for k in schema if not k.startswith("_")]
    example_lines = []
    for cat in categories:
        vals = example_values.get(cat, ["not_mentioned"])
        vals_str = ", ".join(f'"{v}"' for v in vals)
        example_lines.append(f'  "{cat}": [{vals_str}]')
    example_json = "{{\n" + ",\n".join(example_lines) + "\n}}"

    return f"""\
Annotate the following neuroimaging study abstract by extracting tags from each \
category in the schema below. For each category:
- Select ALL values that apply (this is multi-label, not single-choice).
- Use "not_mentioned" if the abstract does not discuss the category at all.
- Use "ambiguous" if the abstract mentions the category but the info is vague.
- Use "uncertain" if you cannot confidently map the info to any listed value.
- Use "none" only if the category genuinely does not apply.

Return ONLY a JSON object with one key per category name. Each value must be a \
JSON array of strings chosen from the valid values list. Do not include any text \
outside the JSON block.

{schema_block}

---
ABSTRACT:
{abstract}
---

Respond with JSON only. Example format:
{example_json}
"""


def extract_json_from_response(text: str) -> dict | None:
    """Parse JSON from LLM response, handling markdown code fences."""
    # Try direct parse first
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    # Try extracting from ```json ... ``` block
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    # Try finding any {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return None


def validate_tags(tags: dict, schema: dict) -> dict:
    """
    Validate extracted tags against the schema.
    Returns a dict with 'valid', 'warnings', and 'cleaned_tags'.
    """
    # Determine fallback value based on schema version
    meta = schema.get("_meta", {})
    schema_version = meta.get("version", "0.1")
    fallback = "not_mentioned" if schema_version >= "0.2" else "uncertain"

    warnings = []
    cleaned = {}
    for cat_key, cat in schema.items():
        if cat_key.startswith("_"):
            continue
        valid_values = set(cat["values"])
        raw = tags.get(cat_key, [fallback])
        if isinstance(raw, str):
            raw = [raw]
        cleaned_vals = []
        for v in raw:
            if v in valid_values:
                cleaned_vals.append(v)
            else:
                warnings.append(
                    f"  [{cat_key}] Unknown value '{v}' — replaced with '{fallback}'"
                )
                cleaned_vals.append(fallback)
        cleaned[cat_key] = cleaned_vals if cleaned_vals else [fallback]
    return {"valid": len(warnings) == 0, "warnings": warnings, "cleaned_tags": cleaned}


def run_extraction(pilot_df: pd.DataFrame, schema: dict,
                    resume: bool = False) -> list[dict]:
    """
    Run LLM extraction on studies, N passes each.
    Saves raw responses to JSONL and returns list of result dicts.

    When resume=True, appends to the existing raw responses file instead
    of overwriting it.
    """
    try:
        import anthropic
    except ImportError:
        print("anthropic not installed — run: uv add anthropic")
        sys.exit(1)

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set. Add it to .env or export it.")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    schema_block = schema_to_prompt_block(schema)

    # Detect abstract column
    abs_col = None
    for col in ["abstract", "text", "Abstract", "Text"]:
        if col in pilot_df.columns:
            abs_col = col
            break

    results = []
    total_calls = len(pilot_df) * PASSES_PER_STUDY

    file_mode = "a" if resume else "w"
    with open(RAW_RESPONSES_PATH, file_mode) as raw_f:
        with tqdm(total=total_calls, desc="LLM extraction") as pbar:
            for _, row in pilot_df.iterrows():
                pmid = str(row.get("pmid", row.name))
                abstract = str(row[abs_col])
                study_title = str(row.get("title", ""))
                domain = str(row.get("target_domain", "unknown"))

                study_results = {
                    "pmid": pmid,
                    "title": study_title,
                    "target_domain": domain,
                    "abstract": abstract[:500] + "..." if len(abstract) > 500 else abstract,
                    "passes": [],
                }

                for pass_idx in range(PASSES_PER_STUDY):
                    user_prompt = build_user_prompt(abstract, schema_block, schema)
                    try:
                        response = client.messages.create(
                            model=MODEL,
                            max_tokens=MAX_TOKENS,
                            temperature=TEMPERATURE,
                            system=SYSTEM_PROMPT,
                            messages=[{"role": "user", "content": user_prompt}],
                        )
                        raw_text = response.content[0].text
                        parsed = extract_json_from_response(raw_text)
                        if parsed:
                            validation = validate_tags(parsed, schema)
                            tags = validation["cleaned_tags"]
                            warnings = validation["warnings"]
                        else:
                            tags = {k: ["parse_error"] for k in schema if not k.startswith("_")}
                            warnings = ["Failed to parse JSON from response"]

                        pass_result = {
                            "pass_idx": pass_idx,
                            "raw_text": raw_text,
                            "tags": tags,
                            "warnings": warnings,
                            "model": MODEL,
                            "temperature": TEMPERATURE,
                        }
                    except Exception as e:
                        pass_result = {
                            "pass_idx": pass_idx,
                            "raw_text": "",
                            "tags": {},
                            "warnings": [f"API error: {e}"],
                            "model": MODEL,
                            "temperature": TEMPERATURE,
                        }

                    study_results["passes"].append(pass_result)

                    # Write raw response immediately
                    raw_f.write(json.dumps({
                        "pmid": pmid,
                        "pass_idx": pass_idx,
                        **pass_result,
                    }) + "\n")
                    raw_f.flush()

                    pbar.update(1)
                    time.sleep(RATE_LIMIT_SLEEP)

                results.append(study_results)

    print(f"\nRaw responses saved to {RAW_RESPONSES_PATH}")
    return results


# ── Agreement analysis ─────────────────────────────────────────────────────────
def compute_agreement(results: list[dict], schema: dict) -> dict:
    """
    Compute inter-run agreement per tag category.

    For multi-label tags, we use:
    - Jaccard similarity between pairs of runs (averaged across all study-pairs)
    - 'Exact match rate': all N runs produce identical tag sets

    Returns a dict: category → {mean_jaccard, exact_match_rate, n_uncertain, ...}
    """
    UNCERTAINTY_TAGS = {"uncertain", "not_mentioned", "ambiguous", "parse_error"}

    report = {}
    categories = [k for k in schema if not k.startswith("_")]
    fallback = "not_mentioned" if schema.get("_meta", {}).get("version", "0.1") >= "0.2" else "uncertain"

    for cat in categories:
        jaccards = []
        exact_matches = 0
        n_uncertain = 0
        n_not_mentioned = 0
        n_ambiguous = 0

        for study in results:
            tag_sets = []
            for p in study["passes"]:
                vals = set(p["tags"].get(cat, [fallback]))
                tag_sets.append(vals)
                if "uncertain" in vals or "parse_error" in vals:
                    n_uncertain += 1
                if "not_mentioned" in vals:
                    n_not_mentioned += 1
                if "ambiguous" in vals:
                    n_ambiguous += 1

            # Pairwise Jaccard
            for s1, s2 in combinations(tag_sets, 2):
                if s1 | s2:
                    jaccards.append(len(s1 & s2) / len(s1 | s2))
                else:
                    jaccards.append(1.0)

            # Exact match across all runs
            if len(set(frozenset(s) for s in tag_sets)) == 1:
                exact_matches += 1

        report[cat] = {
            "mean_jaccard": float(np.mean(jaccards)) if jaccards else 0.0,
            "exact_match_rate": exact_matches / len(results) if results else 0.0,
            "n_uncertain": n_uncertain,
            "n_not_mentioned": n_not_mentioned,
            "n_ambiguous": n_ambiguous,
            "interpretation": _interpret_agreement(
                float(np.mean(jaccards)) if jaccards else 0.0
            ),
        }

    with open(AGREEMENT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nAgreement report saved to {AGREEMENT_PATH}")
    print(f"\n=== Inter-run Agreement (Jaccard similarity across {PASSES_PER_STUDY} runs) ===")
    for cat, stats in sorted(report.items(), key=lambda x: -x[1]["mean_jaccard"]):
        bar = "█" * int(stats["mean_jaccard"] * 20)
        print(
            f"  {cat:<35} {stats['mean_jaccard']:.2f}  {bar:<20}  "
            f"exact={stats['exact_match_rate']:.0%}  "
            f"unc={stats['n_uncertain']}  "
            f"n/m={stats['n_not_mentioned']}  "
            f"amb={stats['n_ambiguous']}"
        )
    return report


def _interpret_agreement(jaccard: float) -> str:
    if jaccard >= 0.8:
        return "HIGH — reliable, minimal manual review needed"
    elif jaccard >= 0.6:
        return "MODERATE — spot-check ~20% of extractions"
    elif jaccard >= 0.4:
        return "LOW — schema may be ambiguous for this category; review all"
    else:
        return "VERY LOW — consider redefining this category"


# ── Flat output table ──────────────────────────────────────────────────────────
def results_to_dataframe(results: list[dict], schema: dict) -> pd.DataFrame:
    """
    Flatten extraction results into a wide CSV for easy review.

    Columns: pmid, target_domain, pass_0_{category}, pass_1_{category}, ...
    """
    categories = [k for k in schema if not k.startswith("_")]
    fallback = "not_mentioned" if schema.get("_meta", {}).get("version", "0.1") >= "0.2" else "uncertain"
    rows = []
    for study in results:
        row = {
            "pmid": study["pmid"],
            "title": study.get("title", ""),
            "target_domain": study.get("target_domain", ""),
        }
        for pass_idx, p in enumerate(study["passes"]):
            for cat in categories:
                vals = p["tags"].get(cat, [fallback])
                row[f"pass_{pass_idx}_{cat}"] = "|".join(vals)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(PARSED_TAGS_PATH, index=False)
    print(f"Parsed tags table saved to {PARSED_TAGS_PATH}")
    return df


# ── Manual review guide ────────────────────────────────────────────────────────
def print_review_guide(results: list[dict], agreement: dict, schema: dict, n_show: int = 5):
    """
    Print the top-N most interesting studies for manual review,
    prioritizing studies with low agreement and flagging uncertain tags.
    """
    categories = [k for k in schema if not k.startswith("_")]
    low_agreement_cats = [c for c, s in agreement.items() if s["mean_jaccard"] < 0.6]

    print("\n" + "=" * 70)
    print("MANUAL REVIEW GUIDE")
    print("=" * 70)
    print(f"\nLow-agreement categories (Jaccard < 0.6): {low_agreement_cats}")
    print("\nTop studies to review (most disagreement across runs):\n")

    # Score studies by variance
    study_scores = []
    for study in results:
        disagreements = 0
        for cat in categories:
            tag_sets = [frozenset(p["tags"].get(cat, ["uncertain"])) for p in study["passes"]]
            if len(set(tag_sets)) > 1:
                disagreements += 1
        study_scores.append((study, disagreements))

    study_scores.sort(key=lambda x: -x[1])
    for study, n_disagree in study_scores[:n_show]:
        print(f"PMID {study['pmid']} ({study['target_domain']}) — {n_disagree} disagreements")
        print(f"  Title: {study.get('title', 'N/A')[:80]}")
        print(f"  Abstract: {study['abstract'][:200]}...")
        for cat in categories:
            tags_per_pass = ["|".join(p["tags"].get(cat, ["uncertain"])) for p in study["passes"]]
            if len(set(tags_per_pass)) > 1:
                print(f"  {cat}:")
                for i, t in enumerate(tags_per_pass):
                    print(f"    run {i}: {t}")
        print()

    print("Questions to ask during review:")
    print("  1. Are the tags correct? Where does the LLM make errors?")
    print("  2. Are there systematic misclassifications (e.g. WM vs episodic)?")
    print("  3. Are there distinctions the schema misses?")
    print("  4. Do value names need renaming for clarity?")
    print("  5. Which categories have poor coverage or are usually 'uncertain'?")


# ── Full-corpus helpers ────────────────────────────────────────────────────────
def select_all_studies(meta_path: Path) -> pd.DataFrame:
    """Load ALL studies that have an abstract (for full-corpus run)."""
    meta = pd.read_csv(meta_path)
    abs_col = next((c for c in ["abstract", "text", "Abstract", "Text"] if c in meta.columns), None)
    if abs_col is None:
        raise ValueError(f"No abstract column found. Columns: {list(meta.columns)}")
    meta = meta.dropna(subset=[abs_col])
    meta = meta[meta[abs_col].str.strip().str.len() > 50].copy()
    meta["target_domain"] = "full_corpus"
    print(f"  All studies with abstracts: {len(meta)}")
    return meta


def estimate_cost(n_studies: int, passes: int, model: str,
                   schema: dict | None = None) -> str:
    # Approximate token counts per study (v2 schema is larger: 10 categories)
    n_categories = len([k for k in (schema or {}) if not k.startswith("_")])
    if n_categories >= 10:  # v2 schema
        in_tok  = 900   # larger schema + abstract + instructions
        out_tok = 400   # 10-category JSON output
    else:  # v1 schema
        in_tok  = 700   # schema + abstract + instructions
        out_tok = 250   # 7-category JSON output
    total_in  = n_studies * passes * in_tok
    total_out = n_studies * passes * out_tok
    # Pricing per million tokens (approximate)
    prices = {
        "claude-haiku-4-5-20251001":   (0.80, 4.00),
        "claude-3-5-haiku-20241022":   (0.80, 4.00),
        "claude-sonnet-4-6":           (3.00, 15.00),
        "claude-opus-4-6":             (15.00, 75.00),
    }
    in_price, out_price = prices.get(model, (1.00, 5.00))
    cost = (total_in / 1e6) * in_price + (total_out / 1e6) * out_price
    api_calls = n_studies * passes
    return (f"  Model         : {model}\n"
            f"  Studies       : {n_studies:,}\n"
            f"  Passes/study  : {passes}\n"
            f"  API calls     : {api_calls:,}\n"
            f"  Est. tokens   : {total_in/1e6:.1f}M in  +  {total_out/1e6:.1f}M out\n"
            f"  Est. cost     : ~${cost:.0f} USD\n"
            f"  Est. time     : ~{api_calls * 0.5 / 3600:.1f} hr (0.5s/call)")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LLM tag extraction (pilot or full corpus)")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show prompts and cost estimate without calling the API"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip PMIDs already present in the raw responses file"
    )
    parser.add_argument(
        "--full-corpus", action="store_true",
        help="Run on ALL studies (not just 50 pilot). Default: 1 pass."
    )
    parser.add_argument(
        "--passes", type=int, default=None,
        help="Number of LLM passes per study (default: 3 for pilot, 1 for full-corpus)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help=f"Override the Claude model (default: {MODEL})"
    )
    args = parser.parse_args()

    # ── Apply overrides ────────────────────────────────────────────────────────
    model = args.model or MODEL
    if args.passes is not None:
        passes = args.passes
    elif args.full_corpus:
        passes = 1          # 1 pass default for full run (cost-efficient)
    else:
        passes = PASSES_PER_STUDY

    # ── Set output paths (separate for full-corpus vs pilot, versioned) ─────
    # Detect schema version for output path naming
    _schema_tmp = load_schema()
    schema_ver = _schema_tmp.get("_meta", {}).get("version", "0.1")
    ver_suffix = f"_v{schema_ver.replace('.', '')}"  # e.g., "_v02"

    if args.full_corpus:
        abstracts_path  = RESULTS_DIR / f"full_corpus{ver_suffix}_abstracts.csv"
        raw_path        = RESULTS_DIR / f"full_corpus{ver_suffix}_raw_responses.jsonl"
        parsed_path     = RESULTS_DIR / f"full_corpus{ver_suffix}_parsed_tags.csv"
        agreement_path  = RESULTS_DIR / f"full_corpus{ver_suffix}_agreement_report.json"
    else:
        abstracts_path  = PILOT_ABSTRACTS_PATH
        raw_path        = RAW_RESPONSES_PATH
        parsed_path     = PARSED_TAGS_PATH
        agreement_path  = AGREEMENT_PATH

    # Monkey-patch globals used by run_extraction / compute_agreement / results_to_dataframe
    globals().update({
        "MODEL": model,
        "PASSES_PER_STUDY": passes,
        "RAW_RESPONSES_PATH": raw_path,
        "PARSED_TAGS_PATH": parsed_path,
        "AGREEMENT_PATH": agreement_path,
    })

    schema = load_schema()
    print(f"Tag schema loaded: {len([k for k in schema if not k.startswith('_')])} categories\n")

    # ── Load / select studies ──────────────────────────────────────────────────
    if abstracts_path.exists() and not args.dry_run and not args.full_corpus:
        print(f"Loading existing study list from {abstracts_path}")
        study_df = pd.read_csv(abstracts_path)
    elif args.full_corpus:
        meta_path = find_neuroquery_metadata()
        study_df = select_all_studies(meta_path)
        study_df.to_csv(abstracts_path, index=False)
        print(f"  Saved study list → {abstracts_path}")
    else:
        meta_path = find_neuroquery_metadata()
        study_df = select_pilot_studies(meta_path, schema)

    print(f"\nStudies to process: {len(study_df):,}")
    print(f"Schema version: {schema_ver} ({len([k for k in schema if not k.startswith('_')])} categories)")
    print(f"Output prefix: {'full_corpus' + ver_suffix if args.full_corpus else 'pilot'}")
    print("\nCost estimate:")
    print(estimate_cost(len(study_df), passes, model, schema))

    # ── Resume: drop already-processed PMIDs ──────────────────────────────────
    if args.resume and raw_path.exists():
        done_pmids = set()
        with open(raw_path) as f:
            for line in f:
                try:
                    done_pmids.add(str(json.loads(line)["pmid"]))
                except Exception:
                    pass
        # Count unique PMIDs that have all passes done
        from collections import Counter
        pass_counts = Counter()
        with open(raw_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    pass_counts[str(rec["pmid"])] += 1
                except Exception:
                    pass
        fully_done = {pmid for pmid, cnt in pass_counts.items() if cnt >= passes}
        before = len(study_df)
        study_df = study_df[~study_df["pmid"].astype(str).isin(fully_done)].copy()
        print(f"\nResume: {len(fully_done):,} studies already complete, "
              f"{len(study_df):,} remaining (of {before:,})")

    if args.dry_run:
        print("\n=== DRY RUN — showing first prompt ===\n")
        abs_col = next(c for c in ["abstract", "text", "Abstract"] if c in study_df.columns)
        sample_abstract = study_df[abs_col].iloc[0]
        schema_block = schema_to_prompt_block(schema)
        print("SYSTEM:", SYSTEM_PROMPT[:200], "...\n")
        print("USER:", build_user_prompt(sample_abstract, schema_block, schema)[:1500], "...\n")
        sys.exit(0)

    # ── Run extraction ─────────────────────────────────────────────────────────
    results = run_extraction(study_df, schema, resume=args.resume)

    # Agreement analysis (meaningful for pilot 3-pass; informational for 1-pass full)
    agreement = compute_agreement(results, schema)

    # Save flat table
    results_to_dataframe(results, schema)

    if not args.full_corpus:
        print_review_guide(results, agreement, schema)

    print(f"\nAll outputs saved to {RESULTS_DIR}")
    if args.full_corpus:
        print("Next step: uv run python src/train_llm_tag_models.py")
