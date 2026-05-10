"""
Extract structured tags from NeuroStore design-only rewrites.

Uses the v0.2 tag schema (excluding brain_region_mentioned) to extract
experimental design tags from rewritten passages. Concurrent async requests.

Prerequisites:
    Run src/rewrite_abstracts_design_only.py first.

Run:
    # Test with 100 studies
    uv run python src/extract_llm_tags.py --limit 100

    # Full extraction (~25k studies)
    uv run python src/extract_llm_tags.py

    # Resume interrupted run
    uv run python src/extract_llm_tags.py --resume

    # Dry run (show prompt + cost estimate)
    uv run python src/extract_llm_tags.py --dry-run

    # Use only screened-clean rewrites
    uv run python src/extract_llm_tags.py --clean-only

Output:
    results/neurostore_design/tags/parsed_tags.csv
    results/neurostore_design/tags/raw_responses.jsonl
    results/neurostore_design/tags/extraction_stats.json
"""

import argparse
import asyncio
import importlib.util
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

SCHEMA_PATH   = ROOT / "configs" / "tag_schema.json"
REWRITE_CSV   = ROOT / "results" / "neurostore_design" / "rewritten_abstracts.csv"
SCREENING_CSV = ROOT / "results" / "neurostore_design" / "screening_flagged.csv"

OUT_DIR  = ROOT / "results" / "neurostore_design" / "tags"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PARSED_CSV   = OUT_DIR / "parsed_tags.csv"
RAW_JSONL    = OUT_DIR / "raw_responses.jsonl"
STATS_JSON   = OUT_DIR / "extraction_stats.json"

# Import extraction helpers — schema_to_prompt_block, build_user_prompt,
# extract_json_from_response, validate_tags — from the sibling library module.
_spec_lib = importlib.util.spec_from_file_location(
    "extraction", str(Path(__file__).resolve().parent / "_tag_extraction_lib.py"))
extraction = importlib.util.module_from_spec(_spec_lib)
_spec_lib.loader.exec_module(extraction)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL       = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
MAX_TOKENS  = 600          # tool-use response is ~150-300 tokens; 600 = safe headroom
TEMPERATURE = 0.0
CONCURRENCY = 30
EXCLUDE_CATS = ["brain_region_mentioned"]
RETRY_ATTEMPTS  = 3
RETRY_BACKOFF_S = 2.0      # 2s, 4s, 8s between retries
TOOL_NAME       = "extract_tags"


def prepare_schema() -> dict:
    """Load schema and exclude brain_region_mentioned."""
    schema = json.loads(SCHEMA_PATH.read_text())
    filtered = {}
    for k, v in schema.items():
        if k.startswith("_"):
            filtered[k] = v
        elif k not in EXCLUDE_CATS:
            filtered[k] = v
    n_orig = len([k for k in schema if not k.startswith("_")])
    n_filt = len([k for k in filtered if not k.startswith("_")])
    print(f"  Schema: {n_filt} categories, {sum(len(v['values']) for k, v in filtered.items() if not k.startswith('_'))} values")
    print(f"  Excluded: {EXCLUDE_CATS}")
    return filtered


def load_rewrites(limit: int = None, clean_only: bool = False,
                   use_abstract: bool = False) -> pd.DataFrame:
    """Load rewritten passages, or original abstracts if use_abstract=True."""
    if use_abstract:
        # Load original abstracts from NeuroStore metadata
        META_CSV = ROOT / "data" / "neurostore" / "corpus_metadata_enriched.csv"
        if not META_CSV.exists():
            print(f"ERROR: {META_CSV} not found.")
            sys.exit(1)
        df = pd.read_csv(META_CSV, dtype={"pmid": str, "pmcid": str, "study_id": str})
        total = len(df)
        # Rename abstract → text_design_only so downstream code works unchanged
        df["text_design_only"] = df["abstract"].astype(str).fillna("")
        df["rewrite_status"] = "ok"  # synthetic for code compatibility
        df = df[df["text_design_only"].str.strip().str.len() > 50].copy()
        print(f"  Using original abstracts: {len(df):,} (of {total:,})")
    else:
        if not REWRITE_CSV.exists():
            print(f"ERROR: {REWRITE_CSV} not found.")
            print("Run src/rewrite_abstracts_design_only.py first.")
            sys.exit(1)

        df = pd.read_csv(REWRITE_CSV, dtype={"pmid": str, "study_id": str})
        total = len(df)

        df = df[df["rewrite_status"] == "ok"].copy()
        df = df[df["text_design_only"].astype(str).str.strip().str.len() > 50].copy()
        print(f"  Successful rewrites: {len(df):,} (of {total:,})")

        if clean_only and SCREENING_CSV.exists():
            flagged = pd.read_csv(SCREENING_CSV, dtype={"study_id": str})
            high_concern = set(flagged[flagged["severity"] == "high"]["study_id"].astype(str))
            before = len(df)
            df = df[~df["study_id"].astype(str).isin(high_concern)].copy()
            print(f"  Excluded {before - len(df)} high-concern studies (clean-only mode)")

    if limit:
        df = df.head(limit).copy()
        print(f"  Limited to first {len(df)}")

    return df


def get_done_ids() -> set:
    """Get study IDs already successfully extracted."""
    done = set()
    if RAW_JSONL.exists():
        with open(RAW_JSONL) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if rec.get("status") == "ok":
                        done.add(str(rec["study_id"]))
                except Exception:
                    pass
    return done


def estimate_cost(n_studies: int, model: str) -> str:
    """Estimate extraction cost."""
    in_tok = 2500    # rewrite (~500 tok) + schema prompt (~2000 tok)
    out_tok = 300    # JSON response
    total_in = n_studies * in_tok
    total_out = n_studies * out_tok

    prices = {
        # Anthropic (USD per 1M tokens, in/out)
        "claude-haiku-4-5-20251001":   (0.80, 4.00),
        "claude-sonnet-4-5":           (3.00, 15.00),
        "claude-sonnet-4-6":           (3.00, 15.00),
        "claude-opus-4-5":             (15.00, 75.00),
        "claude-opus-4-6":             (15.00, 75.00),
        "claude-opus-4-7":             (15.00, 75.00),
        # OpenAI (rough placeholders — confirm against current pricing)
        "gpt-5":                       (1.25, 10.00),
        "gpt-5.2":                     (1.25, 10.00),
    }
    in_price, out_price = prices.get(model, (1.00, 5.00))
    cost = (total_in / 1e6) * in_price + (total_out / 1e6) * out_price

    return (f"  Model         : {model}\n"
            f"  Studies       : {n_studies:,}\n"
            f"  Est. tokens   : {total_in/1e6:.1f}M in  +  {total_out/1e6:.1f}M out\n"
            f"  Est. cost     : ~${cost:.0f} USD")


def _is_openai_model(model: str) -> bool:
    return model.lower().startswith("gpt-") or model.lower().startswith("o1") \
           or model.lower().startswith("o3")


# ── Tool-use / structured-output helpers ──────────────────────────────────────
def build_tool_spec(schema: dict) -> dict:
    """Anthropic tool definition: each category is an array<enum>."""
    properties = {}
    required   = []
    for cat_key, cat in schema.items():
        if cat_key.startswith("_") or cat_key in EXCLUDE_CATS:
            continue
        properties[cat_key] = {
            "type":  "array",
            "items": {"type": "string", "enum": cat["values"]},
            "description": cat.get("description", "") or
                           f"Tags for {cat_key}.  Multi-label.",
        }
        required.append(cat_key)
    return {
        "name": TOOL_NAME,
        "description": (
            "Annotate the study abstract with multi-label tags from the fixed "
            "schema.  For each category, return ALL applicable values from "
            "its enum.  Use 'not_mentioned' if the category is not discussed, "
            "'ambiguous' if mentioned but vague, 'uncertain' if you cannot "
            "confidently map the information."),
        "input_schema": {
            "type":       "object",
            "properties": properties,
            "required":   required,
            "additionalProperties": False,
        },
    }


def build_openai_response_format(schema: dict) -> dict:
    """OpenAI Structured Outputs (response_format) — same JSON Schema."""
    tool = build_tool_spec(schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name":   TOOL_NAME,
            "schema": tool["input_schema"],
            "strict": True,
        },
    }


def make_cached_system(schema: dict) -> list[dict]:
    """System content block list with `cache_control` on the long schema text.

    The system prompt + schema block is identical for every request, so we
    let Anthropic cache it (read cost ~10% of the normal input rate after
    the first hit).
    """
    schema_block = extraction.schema_to_prompt_block(schema)
    return [
        {
            "type": "text",
            "text": (extraction.SYSTEM_PROMPT
                      + "\n\nSchema reference (the tool above encodes these "
                        "enums; the prose is for context):\n\n"
                      + schema_block),
            "cache_control": {"type": "ephemeral"},
        },
    ]


def parse_tool_response_anthropic(response) -> tuple[dict | None, str]:
    """Pull the extract_tags tool_use block out of an Anthropic response.

    Returns (tags_dict_or_None, raw_text_for_logging).
    """
    raw_chunks = []
    tool_input = None
    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and block.name == TOOL_NAME:
            tool_input = block.input
        elif getattr(block, "type", None) == "text":
            raw_chunks.append(getattr(block, "text", ""))
    raw_text = "\n".join(raw_chunks) if raw_chunks else json.dumps(tool_input or {})
    return tool_input, raw_text


def run_extraction(df: pd.DataFrame, schema: dict, model: str,
                   resume: bool = False):
    """Extract tags from all rewrites with concurrent async requests.

    Dispatches to the Anthropic or OpenAI client based on the model ID prefix
    (`gpt-*` / `o1-*` / `o3-*` → OpenAI; `claude-*` → Anthropic).
    """
    use_openai = _is_openai_model(model)

    if use_openai:
        try:
            from openai import AsyncOpenAI
        except ImportError:
            print("openai not installed — run: uv add openai")
            sys.exit(1)
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("ERROR: OPENAI_API_KEY not set.")
            sys.exit(1)
        async_client = AsyncOpenAI(api_key=api_key)
    else:
        try:
            import anthropic
        except ImportError:
            print("anthropic not installed — run: uv add anthropic")
            sys.exit(1)
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            print("ERROR: ANTHROPIC_API_KEY not set.")
            sys.exit(1)
        async_client = anthropic.AsyncAnthropic(api_key=api_key)

    categories = [k for k in schema
                   if not k.startswith("_") and k not in EXCLUDE_CATS]
    tool_spec = build_tool_spec(schema)
    cached_system_anthropic = make_cached_system(schema)
    openai_response_format  = build_openai_response_format(schema)

    rows = [row for _, row in df.iterrows()]
    results = []
    file_mode = "a" if resume else "w"

    USER_INSTRUCTION = (
        "Annotate the following neuroimaging study abstract by calling the "
        f"`{TOOL_NAME}` tool.  For each category, return ALL applicable values "
        "from its enum.\n\n---\nABSTRACT:\n{abstract}\n---"
        if not use_openai else
        "Annotate the following neuroimaging study abstract.  For each category "
        "in the JSON schema, return ALL applicable values.\n\n"
        "---\nABSTRACT:\n{abstract}\n---"
    )

    async def _call_with_retry(make_call):
        """Run `make_call()` with up to RETRY_ATTEMPTS exponential-backoff retries
        on transient errors (rate limits, overloaded, 5xx)."""
        last_err = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                return await make_call(), None
            except Exception as e:
                msg = str(e).lower()
                is_transient = any(s in msg for s in (
                    "rate limit", "overloaded", "429", "500", "502", "503", "504",
                    "timeout", "connection",
                ))
                if not is_transient or attempt == RETRY_ATTEMPTS - 1:
                    return None, e
                await asyncio.sleep(RETRY_BACKOFF_S * (2 ** attempt))
                last_err = e
        return None, last_err  # unreachable

    async def process_one(row, semaphore, pbar, raw_f, lock):
        study_id = str(row.get("study_id", ""))
        pmid = str(row.get("pmid", ""))
        text = str(row["text_design_only"])

        async with semaphore:
            if use_openai:
                async def _do():
                    # GPT-5 / o-series models renamed max_tokens →
                    # max_completion_tokens and don't support temperature=0.
                    return await async_client.chat.completions.create(
                        model=model,
                        max_completion_tokens=MAX_TOKENS,
                        response_format=openai_response_format,
                        messages=[
                            {"role": "system", "content": extraction.SYSTEM_PROMPT},
                            {"role": "user",
                             "content": USER_INSTRUCTION.format(abstract=text)},
                        ],
                    )
                response, err = await _call_with_retry(_do)
                if err is not None:
                    raw_text, parsed = str(err), None
                else:
                    raw_text = response.choices[0].message.content
                    parsed   = extraction.extract_json_from_response(raw_text)
            else:
                async def _do():
                    return await async_client.messages.create(
                        model=model,
                        max_tokens=MAX_TOKENS,
                        temperature=TEMPERATURE,
                        system=cached_system_anthropic,
                        tools=[tool_spec],
                        tool_choice={"type": "tool", "name": TOOL_NAME},
                        messages=[{"role": "user",
                                   "content": USER_INSTRUCTION.format(abstract=text)}],
                    )
                response, err = await _call_with_retry(_do)
                if err is not None:
                    raw_text, parsed = str(err), None
                else:
                    parsed, raw_text = parse_tool_response_anthropic(response)

            if parsed:
                validation = extraction.validate_tags(parsed, schema)
                tags     = validation["cleaned_tags"]
                warnings = validation["warnings"]
                status   = "ok"
            else:
                tags     = {k: ["parse_error"] for k in categories}
                warnings = [f"Failed to parse: {raw_text[:200] if raw_text else ''}"]
                status   = "error" if err is not None else "parse_error"

        record = {
            "study_id": study_id,
            "pmid": pmid,
            "tags": tags,
            "warnings": warnings,
            "status": status,
            "raw_text": raw_text,
            "model": model,
            "timestamp": datetime.now().isoformat(),
        }

        # Build CSV row
        csv_row = {"study_id": study_id, "pmid": pmid}
        for cat in categories:
            vals = tags.get(cat, ["not_mentioned"])
            csv_row[f"pass_0_{cat}"] = "|".join(vals) if isinstance(vals, list) else str(vals)

        async with lock:
            raw_f.write(json.dumps(record) + "\n")
            raw_f.flush()
            results.append(csv_row)
            pbar.update(1)

    async def run_all():
        semaphore = asyncio.Semaphore(CONCURRENCY)
        lock = asyncio.Lock()

        with open(RAW_JSONL, file_mode) as raw_f:
            with tqdm(total=len(rows), desc=f"Extracting tags ({CONCURRENCY} concurrent)") as pbar:
                tasks = [process_one(row, semaphore, pbar, raw_f, lock)
                         for row in rows]
                await asyncio.gather(*tasks)

    asyncio.run(run_all())
    return results


# =============================================================================
# Batch API (Anthropic Message Batches) — 50% discount, async, up to 24h SLA.
# =============================================================================
def run_extraction_batch(df: pd.DataFrame, schema: dict, model: str,
                          resume: bool = False, poll_interval: int = 60):
    """Submit a single Anthropic message batch for the entire dataframe and
    poll until completion.  Writes the same JSONL/CSV outputs as the streaming
    path so downstream code is unchanged.

    Notes
    -----
    - Anthropic batch limit: 100,000 requests / 256 MB per batch.  Our 25k × 3KB
      requests fit comfortably.
    - `custom_id` for each request is the study_id; results come back in any
      order and are matched by that id.
    - On `errored` rows, we record the same `error` status the streaming path
      would record.
    """
    if _is_openai_model(model):
        raise NotImplementedError(
            "--batch is only wired up for the Anthropic API right now.  "
            "For OpenAI, drop --batch (the streaming path uses concurrency=30 "
            "and prompt caching is automatic for prompts > 1024 tokens).")

    try:
        import anthropic
    except ImportError:
        print("anthropic not installed — run: uv add anthropic"); sys.exit(1)
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set."); sys.exit(1)
    client = anthropic.Anthropic(api_key=api_key)

    categories = [k for k in schema
                   if not k.startswith("_") and k not in EXCLUDE_CATS]
    tool_spec = build_tool_spec(schema)
    cached_system_anthropic = make_cached_system(schema)
    user_instr = ("Annotate the following neuroimaging study abstract by "
                  f"calling the `{TOOL_NAME}` tool.  For each category, return "
                  "ALL applicable values from its enum.\n\n"
                  "---\nABSTRACT:\n{abstract}\n---")

    # Build batch requests.  Anthropic accepts a list of {custom_id, params}.
    requests = []
    for _, row in df.iterrows():
        sid = str(row.get("study_id", ""))
        text = str(row["text_design_only"])
        requests.append({
            "custom_id": sid,
            "params": {
                "model":      model,
                "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE,
                "system":     cached_system_anthropic,
                "tools":      [tool_spec],
                "tool_choice":{"type": "tool", "name": TOOL_NAME},
                "messages":   [{"role": "user",
                                 "content": user_instr.format(abstract=text)}],
            },
        })
    print(f"  Built {len(requests):,} batch requests.  Submitting ...")

    batch = client.messages.batches.create(requests=requests)
    print(f"  Submitted batch {batch.id}  (status={batch.processing_status})")

    # Persist the batch id so a future --resume can re-attach if interrupted
    (OUT_DIR / "batch_id.txt").write_text(batch.id)

    # Poll
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        counts = batch.request_counts
        print(f"  [{datetime.now().strftime('%H:%M:%S')}] "
              f"status={batch.processing_status}  "
              f"processing={counts.processing}  "
              f"succeeded={counts.succeeded}  errored={counts.errored}  "
              f"canceled={counts.canceled}  expired={counts.expired}")
        if batch.processing_status == "ended":
            break
        time.sleep(poll_interval)

    # Stream results
    print("  Pulling batch results ...")
    file_mode = "a" if resume else "w"
    raw_f = open(RAW_JSONL, file_mode)
    rows_csv = []
    n_ok = n_err = 0
    for r in client.messages.batches.results(batch.id):
        sid = r.custom_id
        meta_row = df[df["study_id"].astype(str) == sid]
        pmid = str(meta_row["pmid"].iloc[0]) if not meta_row.empty else ""

        if r.result.type == "succeeded":
            response = r.result.message
            parsed, raw_text = parse_tool_response_anthropic(response)
            if parsed:
                validation = extraction.validate_tags(parsed, schema)
                tags     = validation["cleaned_tags"]
                warnings = validation["warnings"]
                status   = "ok"; n_ok += 1
            else:
                tags     = {k: ["parse_error"] for k in categories}
                warnings = ["Tool block missing in successful response"]
                status   = "parse_error"; n_err += 1
                raw_text = raw_text or json.dumps(parsed or {})
        else:
            tags = {k: ["parse_error"] for k in categories}
            warnings = [f"Batch error: {r.result.type}"]
            status   = "error"; n_err += 1
            raw_text = json.dumps({"type": r.result.type,
                                    "error": getattr(r.result, "error", None)},
                                   default=str)

        record = {"study_id": sid, "pmid": pmid, "tags": tags,
                  "warnings": warnings, "status": status, "raw_text": raw_text,
                  "model": model, "timestamp": datetime.now().isoformat()}
        raw_f.write(json.dumps(record) + "\n")

        csv_row = {"study_id": sid, "pmid": pmid}
        for cat in categories:
            vals = tags.get(cat, ["not_mentioned"])
            csv_row[f"pass_0_{cat}"] = ("|".join(vals) if isinstance(vals, list)
                                          else str(vals))
        rows_csv.append(csv_row)

    raw_f.close()
    print(f"  Done.  succeeded={n_ok:,}  errored={n_err:,}")
    return rows_csv


def save_results(results: list[dict], schema: dict):
    """Save parsed tags CSV and stats."""
    df = pd.DataFrame(results)
    df.to_csv(PARSED_CSV, index=False)
    print(f"\n  Parsed tags: {len(df):,} studies → {PARSED_CSV}")

    # Stats
    categories = [k for k in schema if not k.startswith("_")]
    n_total = len(results)

    # Count tag distributions
    tag_counts = {}
    for cat in categories:
        col = f"pass_0_{cat}"
        if col in df.columns:
            all_vals = df[col].astype(str).str.split("|").explode()
            tag_counts[cat] = all_vals.value_counts().to_dict()

    stats = {
        "n_total": n_total,
        "n_categories": len(categories),
        "categories": categories,
        "tag_value_counts": tag_counts,
        "model": MODEL,
        "timestamp": datetime.now().isoformat(),
    }
    STATS_JSON.write_text(json.dumps(stats, indent=2))
    print(f"  Stats → {STATS_JSON}")


def rebuild_from_jsonl(schema: dict):
    """Rebuild parsed_tags.csv from JSONL."""
    if not RAW_JSONL.exists():
        print("No JSONL found.")
        return

    categories = [k for k in schema if not k.startswith("_")]
    results = []

    with open(RAW_JSONL) as f:
        for line in f:
            try:
                rec = json.loads(line)
                if rec.get("status") != "ok":
                    continue
                csv_row = {
                    "study_id": rec["study_id"],
                    "pmid": rec.get("pmid", ""),
                }
                tags = rec.get("tags", {})
                for cat in categories:
                    vals = tags.get(cat, ["not_mentioned"])
                    csv_row[f"pass_0_{cat}"] = "|".join(vals) if isinstance(vals, list) else str(vals)
                results.append(csv_row)
            except Exception:
                pass

    df = pd.DataFrame(results)
    df.to_csv(PARSED_CSV, index=False)
    print(f"  Rebuilt {len(df):,} rows → {PARSED_CSV}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract tags from NeuroStore design-only rewrites")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N studies")
    parser.add_argument("--resume", action="store_true",
                        help="Resume interrupted extraction")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show prompt + cost estimate")
    parser.add_argument("--model", type=str, default=None,
                        help=f"Override model (default: {MODEL})")
    parser.add_argument("--clean-only", action="store_true",
                        help="Exclude high-concern flagged studies")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild CSV from existing JSONL")
    parser.add_argument("--use-abstract", action="store_true",
                        help="Use original abstracts instead of rewrites (for baseline)")
    parser.add_argument("--output-suffix", type=str, default=None,
                        help="Write to results/neurostore_design/tags_<suffix>/ "
                             "(e.g., 'sonnet45', 'opus45', 'gpt52'). Combines "
                             "with --use-abstract → tags_abstract_<suffix>/.")
    parser.add_argument("--batch", action="store_true",
                        help="Use Anthropic's Message Batches API (50%% cheaper, "
                             "up to 24h SLA).  Anthropic models only.")
    args = parser.parse_args()

    # Resolve output directory: abstract/design × optional model suffix
    base = "tags_abstract" if args.use_abstract else "tags"
    if args.output_suffix:
        base = f"{base}_{args.output_suffix}"
    if base != "tags":
        _out = ROOT / "results" / "neurostore_design" / base
        _out.mkdir(parents=True, exist_ok=True)
        globals()["OUT_DIR"]    = _out
        globals()["PARSED_CSV"] = _out / "parsed_tags.csv"
        globals()["RAW_JSONL"]  = _out / "raw_responses.jsonl"
        globals()["STATS_JSON"] = _out / "extraction_stats.json"
        print(f"  Output dir: {_out.relative_to(ROOT)}")

    model = args.model or MODEL

    print("=" * 65)
    mode = "ABSTRACT" if args.use_abstract else "DESIGN-ONLY REWRITE"
    print(f"TAG EXTRACTION — NEUROSTORE {mode}")
    print("=" * 65)

    # Load schema
    schema = prepare_schema()

    if args.rebuild:
        rebuild_from_jsonl(schema)
        sys.exit(0)

    # Load text
    df = load_rewrites(limit=args.limit, clean_only=args.clean_only,
                        use_abstract=args.use_abstract)

    # Cost estimate
    print(f"\nCost estimate:")
    print(estimate_cost(len(df), model))

    # Resume
    if args.resume:
        done = get_done_ids()
        before = len(df)
        df = df[~df["study_id"].astype(str).isin(done)].copy()
        print(f"\n  Resume: {len(done):,} done, {len(df):,} remaining")

    if len(df) == 0:
        print("\n  All studies already extracted.")
        sys.exit(0)

    if args.dry_run:
        print("\n=== DRY RUN ===\n")
        schema_block = extraction.schema_to_prompt_block(schema)
        sample = str(df["text_design_only"].iloc[0])
        prompt = extraction.build_user_prompt(sample, schema_block, schema)
        print("SYSTEM:", extraction.SYSTEM_PROMPT[:300])
        print()
        print("USER:", prompt[:3000])
        if len(prompt) > 3000:
            print(f"... [{len(prompt)} chars total]")
        sys.exit(0)

    # Run extraction (batch API or streaming async)
    if args.batch:
        print(f"\n  [BATCH] Submitting {len(df):,} studies to Anthropic "
              f"Message Batches API ...")
        results = run_extraction_batch(df, schema, model, resume=args.resume)
    else:
        print(f"\n  Extracting tags from {len(df):,} studies "
              f"(streaming, concurrency={CONCURRENCY}) ...")
        results = run_extraction(df, schema, model, resume=args.resume)

    # If resuming, rebuild full CSV from JSONL
    if args.resume:
        print("\n  Rebuilding full CSV from JSONL ...")
        rebuild_from_jsonl(schema)
    else:
        save_results(results, schema)

    print(f"\nAll outputs saved to {OUT_DIR}")
