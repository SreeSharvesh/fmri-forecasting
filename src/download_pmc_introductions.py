"""
Download introduction sections from PubMed Central for NeuroStore studies.

For studies with PMCIDs, fetches full-text JATS XML from PMC in batches
and extracts the introduction section. Enriches corpus metadata with an
'introduction' column.

Prerequisites:
    Run src/download_neurostore.py first.

Run:
    # Download intros for all studies with PMCIDs (~37k, ~20 min)
    uv run python src/download_pmc_introductions.py

    # Test with 100 studies
    uv run python src/download_pmc_introductions.py --limit 100

    # Resume interrupted download
    uv run python src/download_pmc_introductions.py --resume

    # Rebuild enriched CSV from JSONL
    uv run python src/download_pmc_introductions.py --rebuild

Output:
    data/neurostore/introductions_raw.jsonl
    data/neurostore/corpus_metadata_enriched.csv
    data/neurostore/introduction_stats.json
"""

import argparse
import json
import re
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "neurostore"

META_CSV      = DATA_DIR / "corpus_metadata.csv"
ENRICHED_CSV  = DATA_DIR / "corpus_metadata_enriched.csv"
INTRO_JSONL   = DATA_DIR / "introductions_raw.jsonl"
STATS_JSON    = DATA_DIR / "introduction_stats.json"

# ── Config ────────────────────────────────────────────────────────────────────
EFETCH_BASE  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
TOOL_NAME    = "neuro-benchmark"
TOOL_EMAIL   = "neuro-benchmark@research.org"
BATCH_SIZE   = 50        # PMC IDs per API call (efetch supports up to ~200)
REQUEST_DELAY = 0.35     # NCBI rate limit: ~3 req/sec without API key


# ── XML parsing helpers ──────────────────────────────────────────────────────

def strip_xml_tags(text: str) -> str:
    """Remove XML/HTML tags and normalize whitespace."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_intro_from_article(article_xml: str) -> tuple:
    """
    Extract introduction section from a single <article> XML block.

    Tries multiple strategies:
      1. <sec sec-type="intro"> tag
      2. <title>Introduction</title> within a <sec>
      3. <title>Background</title> within a <sec>
      4. <title> containing "Introduction" within a <sec>
      5. First <sec> inside <body> (if title looks intro-like or is absent)

    Returns (intro_text, method) or ("", reason).
    """
    if "does not allow downloading" in article_xml:
        return "", "not_allowed"

    if "<body>" not in article_xml:
        return "", "no_body"

    strategies = [
        # 1: sec-type="intro"
        (r'<sec[^>]*sec-type="intro(?:duction)?"[^>]*>(.*?)</sec>',
         "sec_type"),
        # 2: <title>Introduction</title>
        (r'<sec[^>]*>\s*<title>\s*(?:\d+\.?\s*)?[Ii]ntroduction\s*</title>(.*?)</sec>',
         "title_introduction"),
        # 3: <title>Background</title>
        (r'<sec[^>]*>\s*<title>\s*(?:\d+\.?\s*)?[Bb]ackground\s*</title>(.*?)</sec>',
         "title_background"),
        # 4: Title containing "Introduction"
        (r'<sec[^>]*>\s*<title>[^<]*[Ii]ntroduction[^<]*</title>(.*?)</sec>',
         "title_intro_variant"),
    ]

    for pattern, method in strategies:
        m = re.search(pattern, article_xml, re.DOTALL)
        if m:
            text = strip_xml_tags(m.group(1))
            if len(text) > 100:
                return text, method

    # 5: First section in body
    m = re.search(r'<body>\s*<sec[^>]*>(.*?)</sec>', article_xml, re.DOTALL)
    if m:
        title_m = re.search(r'<title>([^<]*)</title>', m.group(1))
        title = title_m.group(1).lower().strip() if title_m else ""
        if (not title or title in ("1", "1.", "i") or
                "intro" in title or "background" in title or
                "overview" in title):
            text = strip_xml_tags(m.group(1))
            if len(text) > 100:
                return text, "first_section"

    return "", "not_found"


def extract_pmcid_from_article(article_xml: str) -> str:
    """Extract PMC ID from an article XML block."""
    # Try <article-id pub-id-type="pmc">
    m = re.search(r'<article-id[^>]*pub-id-type="pmc"[^>]*>(\d+)</article-id>',
                  article_xml)
    if m:
        return m.group(1)
    # Try pmcid in meta
    m = re.search(r'<article-id[^>]*pub-id-type="pmcid"[^>]*>(PMC\d+)</article-id>',
                  article_xml)
    if m:
        return m.group(1).replace("PMC", "")
    return ""


# ── Batch fetching ───────────────────────────────────────────────────────────

def fetch_batch(pmc_ids: list) -> str:
    """Fetch JATS XML for a batch of PMC IDs in one API call."""
    id_str = ",".join(pmc_ids)
    url = (f"{EFETCH_BASE}?db=pmc&id={id_str}"
           f"&rettype=xml&retmode=xml"
           f"&tool={TOOL_NAME}&email={TOOL_EMAIL}")
    req = urllib.request.Request(url)

    for attempt in range(3):
        try:
            resp = urllib.request.urlopen(req, timeout=60)
            return resp.read().decode("utf-8", errors="replace")
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            if attempt < 2:
                wait = 2 ** attempt * 3
                time.sleep(wait)
            else:
                raise


def split_articles(batch_xml: str) -> list:
    """Split a batch XML response into individual article XML strings."""
    # PMC efetch returns <pmc-articleset><article>...</article><article>...</article></pmc-articleset>
    articles = re.findall(
        r'<article[^>]*>.*?</article>',
        batch_xml, re.DOTALL)
    return articles


def process_batch(pmc_ids: list, pmcid_to_pmid: dict) -> list:
    """Fetch and process a batch of PMC articles. Returns list of result dicts."""
    results = []
    try:
        batch_xml = fetch_batch(pmc_ids)
        articles = split_articles(batch_xml)

        # Build a set of PMC IDs we got back
        processed_ids = set()
        for article_xml in articles:
            pmc_num = extract_pmcid_from_article(article_xml)
            if not pmc_num:
                continue

            processed_ids.add(pmc_num)
            intro_text, method = extract_intro_from_article(article_xml)

            if method in ("not_allowed", "no_body"):
                status = method
            elif intro_text:
                status = "ok"
            else:
                status = "not_found"

            pmid = pmcid_to_pmid.get(pmc_num,
                   pmcid_to_pmid.get(f"PMC{pmc_num}", ""))

            results.append({
                "pmcid": f"PMC{pmc_num}",
                "pmid": pmid,
                "introduction": intro_text,
                "extraction_method": method,
                "status": status,
                "intro_length": len(intro_text),
                "timestamp": datetime.now().isoformat(),
            })

        # Mark any IDs not in the response as errors
        for pmc_id in pmc_ids:
            clean_id = pmc_id.replace("PMC", "")
            if clean_id not in processed_ids:
                pmid = pmcid_to_pmid.get(pmc_id,
                       pmcid_to_pmid.get(clean_id, ""))
                results.append({
                    "pmcid": f"PMC{clean_id}" if not pmc_id.startswith("PMC") else pmc_id,
                    "pmid": pmid,
                    "introduction": "",
                    "extraction_method": None,
                    "status": "not_in_response",
                    "intro_length": 0,
                    "timestamp": datetime.now().isoformat(),
                })

    except Exception as e:
        # Whole batch failed — mark all as errors
        for pmc_id in pmc_ids:
            clean_id = pmc_id.replace("PMC", "")
            pmid = pmcid_to_pmid.get(pmc_id,
                   pmcid_to_pmid.get(clean_id, ""))
            results.append({
                "pmcid": f"PMC{clean_id}" if not pmc_id.startswith("PMC") else pmc_id,
                "pmid": pmid,
                "introduction": "",
                "extraction_method": None,
                "status": f"batch_error",
                "intro_length": 0,
                "timestamp": datetime.now().isoformat(),
            })

    return results


# ── Resume helpers ───────────────────────────────────────────────────────────

def get_done_pmcids(jsonl_path: Path) -> set:
    """Get PMCIDs already processed."""
    done = set()
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done.add(rec["pmcid"])
                    # Also add without PMC prefix
                    done.add(rec["pmcid"].replace("PMC", ""))
                except Exception:
                    pass
    return done


# ── Main download ────────────────────────────────────────────────────────────

def download_introductions(meta: pd.DataFrame, limit: int = None,
                           resume: bool = False):
    """Download introduction sections in batches."""
    # Filter to studies with PMCIDs
    meta_clean = meta.copy()
    meta_clean["pmcid_str"] = meta_clean["pmcid"].astype(str).str.strip()
    has_pmcid = (meta_clean["pmcid_str"].str.len() > 0) & \
                (meta_clean["pmcid_str"] != "nan") & \
                (meta_clean["pmcid_str"] != "None")
    pmc_studies = meta_clean[has_pmcid].copy()
    print(f"  Studies with PMCID: {len(pmc_studies):,}")

    if limit:
        pmc_studies = pmc_studies.head(limit).copy()
        print(f"  Limited to first {len(pmc_studies):,}")

    # Build PMCID → PMID mapping
    pmcid_to_pmid = {}
    for _, row in pmc_studies.iterrows():
        pmcid = str(row["pmcid_str"])
        pmid = str(row.get("pmid", ""))
        pmcid_to_pmid[pmcid] = pmid
        pmcid_to_pmid[pmcid.replace("PMC", "")] = pmid

    # Get PMC IDs to process
    pmc_ids = pmc_studies["pmcid_str"].tolist()
    # Normalize: strip PMC prefix for API calls
    pmc_ids_clean = [pid.replace("PMC", "") for pid in pmc_ids]

    # Resume
    file_mode = "a" if resume else "w"
    if resume:
        done = get_done_pmcids(INTRO_JSONL)
        before = len(pmc_ids_clean)
        pmc_ids_clean = [pid for pid in pmc_ids_clean if pid not in done]
        print(f"  Resume: {before - len(pmc_ids_clean):,} done, "
              f"{len(pmc_ids_clean):,} remaining")

    if len(pmc_ids_clean) == 0:
        print("  All studies already processed.")
        return

    # Process in batches
    n_batches = (len(pmc_ids_clean) + BATCH_SIZE - 1) // BATCH_SIZE
    n_ok = 0
    n_blocked = 0
    n_not_found = 0
    n_error = 0

    print(f"\n  Fetching {len(pmc_ids_clean):,} articles in {n_batches:,} batches "
          f"(batch_size={BATCH_SIZE}) ...")

    with open(INTRO_JSONL, file_mode) as f:
        with tqdm(total=len(pmc_ids_clean), desc="Downloading intros") as pbar:
            for batch_start in range(0, len(pmc_ids_clean), BATCH_SIZE):
                batch = pmc_ids_clean[batch_start:batch_start + BATCH_SIZE]

                batch_results = process_batch(batch, pmcid_to_pmid)

                for rec in batch_results:
                    f.write(json.dumps(rec) + "\n")

                    if rec["status"] == "ok":
                        n_ok += 1
                    elif rec["status"] == "not_allowed":
                        n_blocked += 1
                    elif rec["status"] == "not_found":
                        n_not_found += 1
                    else:
                        n_error += 1

                f.flush()
                pbar.update(len(batch))
                pbar.set_postfix({
                    "ok": n_ok, "blocked": n_blocked,
                    "no_intro": n_not_found, "err": n_error
                })
                time.sleep(REQUEST_DELAY)

    total = n_ok + n_blocked + n_not_found + n_error
    print(f"\n  Results saved to {INTRO_JSONL}")
    print(f"  Success: {n_ok:,}  |  XML blocked: {n_blocked:,}  |  "
          f"No intro: {n_not_found:,}  |  Errors: {n_error:,}")
    if total > 0:
        print(f"  Success rate: {100*n_ok/total:.1f}%")


def rebuild_enriched_csv():
    """Build enriched metadata CSV by joining introductions with metadata."""
    if not META_CSV.exists():
        print(f"ERROR: {META_CSV} not found. Run 08_download_neurostore.py first.")
        sys.exit(1)

    meta = pd.read_csv(META_CSV, dtype={"pmid": str, "pmcid": str})
    print(f"  Loaded metadata: {len(meta):,} studies")

    # Load introductions from JSONL
    intros = {}
    if INTRO_JSONL.exists():
        with open(INTRO_JSONL) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if rec.get("status") == "ok" and rec.get("introduction"):
                        pmcid = str(rec.get("pmcid", "")).strip()
                        if pmcid:
                            intros[pmcid] = rec["introduction"]
                            # Also map without PMC prefix
                            intros[pmcid.replace("PMC", "")] = rec["introduction"]
                except Exception:
                    pass
    print(f"  Introductions loaded: {len(intros) // 2:,}")

    # Join on PMCID
    meta["_pmcid_clean"] = meta["pmcid"].astype(str).str.strip()
    meta["introduction"] = meta["_pmcid_clean"].map(intros).fillna("")
    meta = meta.drop(columns=["_pmcid_clean"])

    has_intro = meta["introduction"].str.len() > 100
    has_abstract = meta["abstract"].astype(str).str.strip().str.len() > 50

    meta.to_csv(ENRICHED_CSV, index=False)
    print(f"  Enriched CSV: {len(meta):,} studies → {ENRICHED_CSV}")

    # Stats
    n_total = len(meta)
    n_intro = int(has_intro.sum())
    n_abstract = int(has_abstract.sum())
    n_both = int((has_intro & has_abstract).sum())

    intro_lens = meta.loc[has_intro, "introduction"].str.len()
    abstract_lens = meta.loc[has_abstract, "abstract"].astype(str).str.len()

    # Year distribution
    years = meta["year"].dropna()
    year_min = int(years.min()) if len(years) > 0 else 0
    year_max = int(years.max()) if len(years) > 0 else 0

    intro_years = meta.loc[has_intro, "year"].dropna()
    train_all = int((years < 2015).sum()) if len(years) > 0 else 0
    test_all = int((years >= 2015).sum()) if len(years) > 0 else 0
    train_intro = int((intro_years < 2015).sum()) if len(intro_years) > 0 else 0
    test_intro = int((intro_years >= 2015).sum()) if len(intro_years) > 0 else 0

    stats = {
        "total_studies": n_total,
        "with_abstract": n_abstract,
        "with_introduction": n_intro,
        "with_both_abstract_and_intro": n_both,
        "pct_with_intro": round(100 * n_intro / max(n_total, 1), 1),
        "mean_intro_length_chars": int(intro_lens.mean()) if len(intro_lens) > 0 else 0,
        "mean_abstract_length_chars": int(abstract_lens.mean()) if len(abstract_lens) > 0 else 0,
        "median_intro_length_chars": int(intro_lens.median()) if len(intro_lens) > 0 else 0,
        "year_range": f"{year_min}-{year_max}",
        "all_studies_train_lt2015": train_all,
        "all_studies_test_gte2015": test_all,
        "intro_studies_train_lt2015": train_intro,
        "intro_studies_test_gte2015": test_intro,
        "timestamp": datetime.now().isoformat(),
    }
    STATS_JSON.write_text(json.dumps(stats, indent=2))

    print(f"\n{'='*55}")
    print(f"DATASET SUMMARY")
    print(f"{'='*55}")
    print(f"  Total studies           : {n_total:,}")
    print(f"  With abstract           : {n_abstract:,} ({100*n_abstract/n_total:.0f}%)")
    print(f"  With introduction       : {n_intro:,} ({100*n_intro/n_total:.0f}%)")
    print(f"  With both               : {n_both:,} ({100*n_both/n_total:.0f}%)")
    print(f"  Year range              : {year_min}-{year_max}")
    print(f"  Mean abstract length    : {stats['mean_abstract_length_chars']:,} chars")
    print(f"  Mean intro length       : {stats['mean_intro_length_chars']:,} chars")
    print(f"\n  ALL studies split:")
    print(f"    Train (< 2015)        : {train_all:,}")
    print(f"    Test  (>= 2015)       : {test_all:,}")
    print(f"\n  INTRO studies split:")
    print(f"    Train (< 2015)        : {train_intro:,}")
    print(f"    Test  (>= 2015)       : {test_intro:,}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download introduction sections from PMC for NeuroStore studies")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N studies with PMCIDs")
    parser.add_argument("--resume", action="store_true",
                        help="Resume interrupted download")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild enriched CSV from existing JSONL")
    args = parser.parse_args()

    print("=" * 65)
    print("INTRODUCTION DOWNLOAD FROM PUBMED CENTRAL")
    print("=" * 65)

    if args.rebuild:
        rebuild_enriched_csv()
        sys.exit(0)

    if not META_CSV.exists():
        print(f"ERROR: {META_CSV} not found.")
        print("Run src/download_neurostore.py first.")
        sys.exit(1)

    meta = pd.read_csv(META_CSV, dtype={"pmid": str, "pmcid": str})
    print(f"  Total studies in metadata: {len(meta):,}")

    download_introductions(meta, limit=args.limit, resume=args.resume)

    print("\nBuilding enriched metadata CSV ...")
    rebuild_enriched_csv()

    print(f"\nAll outputs saved to {DATA_DIR}")
