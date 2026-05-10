"""
Design-only rewriting for NeuroStore studies (abstract + introduction).

Rewrites each study's abstract and introduction together, stripping all
results/findings and focusing on experimental design (task, stimuli,
population, paradigm, contrast, imaging method).

Prerequisites:
    Run src/download_neurostore.py and 09_download_introductions.py first.

Run:
    # Prototype with 100 studies
    uv run python src/rewrite_abstracts_design_only.py --n-abstracts 100

    # Dry run (show prompt + cost estimate)
    uv run python src/rewrite_abstracts_design_only.py --n-abstracts 100 --dry-run

    # Full corpus (~25k studies)
    uv run python src/rewrite_abstracts_design_only.py

    # Resume interrupted run
    uv run python src/rewrite_abstracts_design_only.py --resume

Output:
    results/neurostore_design/rewritten_abstracts.csv
    results/neurostore_design/rewrite_raw_responses.jsonl
    results/neurostore_design/rewrite_stats.json
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR   = ROOT / "data" / "neurostore"
META_PATH  = DATA_DIR / "corpus_metadata_enriched.csv"
OUT_DIR    = ROOT / "results" / "neurostore_design"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REWRITE_CSV   = OUT_DIR / "rewritten_abstracts.csv"
REWRITE_JSONL = OUT_DIR / "rewrite_raw_responses.jsonl"
REWRITE_STATS = OUT_DIR / "rewrite_stats.json"

# ── Config ────────────────────────────────────────────────────────────────────
MODEL       = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
MAX_TOKENS  = 2048      # detailed design summaries
TEMPERATURE = 0.0       # deterministic, faithful rewriting
CONCURRENCY = 30        # parallel API requests

# Brain-region keywords for post-hoc leakage check
BRAIN_REGION_KEYWORDS = [
    "prefrontal", "frontal", "parietal", "temporal", "occipital", "cingulate",
    "insula", "amygdala", "hippocampus", "thalamus", "striatum", "putamen",
    "caudate", "cerebellum", "precuneus", "fusiform", "broca", "wernicke",
    "motor cortex", "visual cortex", "auditory cortex", "somatosensory",
    "basal ganglia", "brainstem", "supplementary motor", "inferior frontal",
    "superior temporal", "angular gyrus", "supramarginal", "parahippocampal",
    "orbitofrontal", "dorsolateral", "ventrolateral", "anterior cingulate",
    "posterior cingulate", "medial prefrontal", "lateral prefrontal",
]

# ── Prompts ───────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = "You are an expert neuroimaging researcher."


def build_rewrite_prompt(abstract: str, introduction: str) -> str:
    """Build the rewrite prompt combining abstract + introduction."""
    text = f"ABSTRACT:\n{abstract}"
    if introduction and len(introduction.strip()) > 100:
        text += f"\n\nINTRODUCTION:\n{introduction}"

    return f"""\
Read this neuroimaging study's abstract and introduction. Write a detailed \
summary of ONLY the experimental design. Be thorough — include every \
design detail you can find. Include:
- Imaging modality (fMRI, PET, EEG, etc.) and acquisition details
- Participant population (healthy adults, patients, age, sample size, \
inclusion/exclusion criteria)
- Task or paradigm (what did participants do during scanning? describe \
the trial structure, timing, instructions)
- Stimuli (what did they see, hear, or respond to? describe in detail)
- Conditions and contrasts (what was compared? how many conditions?)
- Experimental design (block, event-related, resting-state, number of \
runs, session structure)
- Response collection (button press, verbal, passive viewing, etc.)
- Any behavioral measures collected

Do NOT include ANY of the following:
- Results, findings, or outcomes from this study
- Results from other studies cited in the introduction
- Hypotheses about specific brain regions or neural mechanisms
- Background neuroscience or literature review
- Names of brain regions, brain areas, or neural circuits
- Statistical methods or analysis pipelines
- Conclusions or interpretations

Write only about WHAT was done, not WHAT was found or WHERE in the brain.

---
{text}
---

Experimental design summary:"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_studies(n_abstracts: int = None) -> pd.DataFrame:
    """Load enriched metadata, filter to studies with abstract + introduction."""
    if not META_PATH.exists():
        print(f"ERROR: metadata not found at {META_PATH}")
        print("Run src/download_neurostore.py and 09_download_introductions.py first.")
        sys.exit(1)

    meta = pd.read_csv(META_PATH, dtype={"pmid": str, "pmcid": str, "study_id": str})

    # Filter to studies with both abstract and introduction
    has_abstract = meta["abstract"].astype(str).str.strip().str.len() > 50
    has_intro = meta["introduction"].astype(str).str.strip().str.len() > 100
    meta = meta[has_abstract & has_intro].copy()
    print(f"  Studies with abstract + introduction: {len(meta):,}")

    # Sort by study_id for reproducibility
    meta = meta.sort_values("study_id").reset_index(drop=True)

    if n_abstracts is not None:
        meta = meta.head(n_abstracts).copy()
        print(f"  Selected first {len(meta)} studies")

    return meta


def check_leakage(text: str) -> list[str]:
    """Check if rewritten text still contains brain-region keywords."""
    text_lower = text.lower()
    return [kw for kw in BRAIN_REGION_KEYWORDS if kw in text_lower]


def estimate_cost(n_studies: int, model: str) -> str:
    """Estimate API cost for rewriting."""
    # Abstract (~300 tok) + intro (~1500 tok) + prompt (~50 tok) = ~1850 input
    # Output: ~500 tok (rewritten passage, shorter than combined input)
    in_tok = 1850
    out_tok = 500
    total_in = n_studies * in_tok
    total_out = n_studies * out_tok

    prices = {
        "claude-haiku-4-5-20251001":   (0.80, 4.00),
        "claude-3-5-haiku-20241022":   (0.80, 4.00),
        "claude-sonnet-4-6":           (3.00, 15.00),
        "claude-opus-4-6":             (15.00, 75.00),
    }
    in_price, out_price = prices.get(model, (1.00, 5.00))
    cost = (total_in / 1e6) * in_price + (total_out / 1e6) * out_price

    return (f"  Model         : {model}\n"
            f"  Studies       : {n_studies:,}\n"
            f"  Est. tokens   : {total_in/1e6:.1f}M in  +  {total_out/1e6:.1f}M out\n"
            f"  Est. cost     : ~${cost:.0f} USD")


def get_done_pmids() -> set:
    """Load study IDs successfully processed from the JSONL file."""
    done = set()
    if REWRITE_JSONL.exists():
        with open(REWRITE_JSONL) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    # Only count successful rewrites, not errors
                    if rec.get("status") == "ok":
                        done.add(str(rec["study_id"]))
                except Exception:
                    pass
    return done


def run_rewrite(meta: pd.DataFrame, model: str, resume: bool = False) -> list[dict]:
    """Rewrite all studies via LLM with concurrent requests."""
    try:
        import anthropic
    except ImportError:
        print("anthropic not installed — run: uv add anthropic")
        sys.exit(1)

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set. Add it to .env or export it.")
        sys.exit(1)

    async_client = anthropic.AsyncAnthropic(api_key=api_key)

    # Prepare all rows
    rows = [row for _, row in meta.iterrows()]
    results = []
    file_mode = "a" if resume else "w"

    async def process_one(row, semaphore, pbar, raw_f, lock):
        study_id = str(row.get("study_id", ""))
        pmid = str(row.get("pmid", ""))
        abstract = str(row["abstract"])
        introduction = str(row.get("introduction", ""))
        user_prompt = build_rewrite_prompt(abstract, introduction)

        async with semaphore:
            try:
                response = await async_client.messages.create(
                    model=model,
                    max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                raw_text = response.content[0].text.strip()
                status = "ok"
                rewritten = raw_text
                leaked_kw = check_leakage(rewritten)

            except Exception as e:
                raw_text = f"ERROR: {e}"
                status = "error"
                rewritten = ""
                leaked_kw = []

        result = {
            "study_id": study_id,
            "pmid": pmid,
            "abstract_original": abstract,
            "introduction_original": introduction[:500] + "..." if len(introduction) > 500 else introduction,
            "text_design_only": rewritten,
            "rewrite_status": status,
            "leaked_keywords": leaked_kw,
            "year": row.get("year"),
        }

        jsonl_record = json.dumps({
            "study_id": study_id,
            "pmid": pmid,
            "raw_text": raw_text,
            "status": status,
            "leaked_keywords": leaked_kw,
            "model": model,
            "input_length": len(abstract) + len(introduction),
            "output_length": len(rewritten),
            "timestamp": datetime.now().isoformat(),
        })

        async with lock:
            raw_f.write(jsonl_record + "\n")
            raw_f.flush()
            results.append(result)
            pbar.update(1)

    async def run_all():
        semaphore = asyncio.Semaphore(CONCURRENCY)
        lock = asyncio.Lock()

        with open(REWRITE_JSONL, file_mode) as raw_f:
            with tqdm(total=len(rows), desc=f"Rewriting ({CONCURRENCY} concurrent)") as pbar:
                tasks = [process_one(row, semaphore, pbar, raw_f, lock)
                         for row in rows]
                await asyncio.gather(*tasks)

    asyncio.run(run_all())
    return results


def save_results(results: list[dict]):
    """Save rewritten studies to CSV and stats to JSON."""
    df = pd.DataFrame(results)
    # Drop leaked_keywords and long intro from CSV
    df_csv = df.drop(columns=["leaked_keywords", "introduction_original"], errors="ignore")
    df_csv.to_csv(REWRITE_CSV, index=False)
    print(f"\nRewritten studies saved to {REWRITE_CSV}")

    # Compute stats
    n_total = len(results)
    n_ok = sum(1 for r in results if r["rewrite_status"] == "ok")
    n_error = sum(1 for r in results if r["rewrite_status"] == "error")
    n_leaked = sum(1 for r in results if r.get("leaked_keywords"))

    orig_lens = [len(r["abstract_original"]) + len(r.get("introduction_original", ""))
                 for r in results if r["rewrite_status"] == "ok"]
    rewrite_lens = [len(r["text_design_only"])
                    for r in results if r["rewrite_status"] == "ok"]

    stats = {
        "n_total": n_total,
        "n_rewritten": n_ok,
        "n_errors": n_error,
        "n_with_leakage": n_leaked,
        "pct_rewritten": round(100 * n_ok / max(n_total, 1), 1),
        "mean_input_length": round(sum(orig_lens) / max(len(orig_lens), 1)),
        "mean_rewrite_length": round(sum(rewrite_lens) / max(len(rewrite_lens), 1)),
        "model": MODEL,
        "timestamp": datetime.now().isoformat(),
    }
    REWRITE_STATS.write_text(json.dumps(stats, indent=2))
    print(f"Rewrite stats saved to {REWRITE_STATS}")

    print(f"\n{'='*50}")
    print(f"REWRITE SUMMARY")
    print(f"{'='*50}")
    print(f"  Total studies         : {n_total:,}")
    print(f"  Successfully rewritten: {n_ok:,} ({stats['pct_rewritten']}%)")
    print(f"  Errors                : {n_error:,}")
    print(f"  With leakage          : {n_leaked:,}")
    if orig_lens:
        print(f"  Mean input length     : {stats['mean_input_length']:,} chars")
        print(f"  Mean rewrite length   : {stats['mean_rewrite_length']:,} chars "
              f"({round(100*stats['mean_rewrite_length']/max(stats['mean_input_length'],1))}%)")


def rebuild_csv_from_jsonl():
    """Rebuild the CSV from the JSONL file (for recovery after interruption)."""
    if not REWRITE_JSONL.exists():
        print("No JSONL file found — nothing to rebuild.")
        return

    print(f"Rebuilding CSV from {REWRITE_JSONL} ...")

    # Load original metadata for cross-reference
    meta = pd.read_csv(META_PATH, dtype={"pmid": str, "pmcid": str, "study_id": str})
    id_to_row = {str(row.get("study_id", "")): row for _, row in meta.iterrows()}

    records = []
    with open(REWRITE_JSONL) as f:
        for line in f:
            try:
                rec = json.loads(line)
                study_id = str(rec["study_id"])
                orig_row = id_to_row.get(study_id, {})

                if rec.get("status") == "ok":
                    rewritten = rec.get("raw_text", "")
                else:
                    rewritten = ""

                records.append({
                    "study_id": study_id,
                    "pmid": rec.get("pmid", ""),
                    "abstract_original": orig_row.get("abstract", "") if isinstance(orig_row, dict) else str(orig_row.get("abstract", "")),
                    "text_design_only": rewritten,
                    "rewrite_status": rec.get("status", "error"),
                    "year": orig_row.get("year") if isinstance(orig_row, dict) else None,
                })
            except Exception:
                pass

    df = pd.DataFrame(records)
    df.to_csv(REWRITE_CSV, index=False)
    print(f"  Rebuilt {len(df)} rows → {REWRITE_CSV}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rewrite NeuroStore abstracts + introductions to design-only")
    parser.add_argument("--n-abstracts", type=int, default=None,
                        help="Process only first N studies (for prototyping)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show prompt + cost estimate without calling API")
    parser.add_argument("--resume", action="store_true",
                        help="Skip studies already in the JSONL file")
    parser.add_argument("--model", type=str, default=None,
                        help=f"Override Claude model (default: {MODEL})")
    parser.add_argument("--rebuild-csv", action="store_true",
                        help="Rebuild CSV from existing JSONL (recovery mode)")
    args = parser.parse_args()

    model = args.model or MODEL

    if args.rebuild_csv:
        rebuild_csv_from_jsonl()
        sys.exit(0)

    print("=" * 65)
    print("DESIGN-ONLY REWRITING (ABSTRACT + INTRODUCTION)")
    print("=" * 65)

    # Load studies
    meta = load_studies(args.n_abstracts)

    # Cost estimate
    print(f"\nCost estimate:")
    print(estimate_cost(len(meta), model))

    # Resume: filter out already-done studies
    if args.resume:
        done_ids = get_done_pmids()
        before = len(meta)
        meta = meta[~meta["study_id"].astype(str).isin(done_ids)].copy()
        print(f"\nResume: {len(done_ids):,} already done, "
              f"{len(meta):,} remaining (of {before:,})")

    if len(meta) == 0:
        print("\nAll studies already processed. Nothing to do.")
        print("Use --rebuild-csv to regenerate the CSV from JSONL if needed.")
        sys.exit(0)

    if args.dry_run:
        print("\n=== DRY RUN — showing first prompt ===\n")
        sample_abs = str(meta["abstract"].iloc[0])
        sample_intro = str(meta["introduction"].iloc[0])
        print("SYSTEM:", SYSTEM_PROMPT)
        print()
        prompt = build_rewrite_prompt(sample_abs, sample_intro)
        print("USER:", prompt[:3000])
        if len(prompt) > 3000:
            print(f"... ({len(prompt)} chars total)")
        sys.exit(0)

    # Run rewriting
    print(f"\nStarting rewrite of {len(meta):,} studies ...")
    results = run_rewrite(meta, model, resume=args.resume)

    # If resuming, rebuild full CSV from JSONL
    if args.resume:
        rebuild_csv_from_jsonl()
    else:
        save_results(results)

    print(f"\nAll outputs saved to {OUT_DIR}")
