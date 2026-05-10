"""
Download neuroimaging studies from NeuroStore API.

Downloads all studies with brain activation coordinates, including:
  - Study metadata (PMID, PMCID, title, abstract, year, authors)
  - Brain coordinates (x, y, z, space) per study

Run:
    # Download all studies (~83,000)
    uv run python src/download_neurostore.py

    # Download first 1000 (for testing)
    uv run python src/download_neurostore.py --limit 1000

    # Resume interrupted download
    uv run python src/download_neurostore.py --resume

    # Show stats only (no download)
    uv run python src/download_neurostore.py --stats-only

Output:
    data/neurostore/corpus_metadata.csv
    data/neurostore/coordinates.csv
    data/neurostore/raw_studies.jsonl
    data/neurostore/download_stats.json
"""

import argparse
import json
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
OUT_DIR = ROOT / "data" / "neurostore"
OUT_DIR.mkdir(parents=True, exist_ok=True)

META_CSV    = OUT_DIR / "corpus_metadata.csv"
COORDS_CSV  = OUT_DIR / "coordinates.csv"
RAW_JSONL   = OUT_DIR / "raw_studies.jsonl"
STATS_JSON  = OUT_DIR / "download_stats.json"

# ── Config ────────────────────────────────────────────────────────────────────
API_BASE     = "https://neurostore.org/api"
PAGE_SIZE    = 100       # max allowed by API
REQUEST_DELAY = 0.3      # seconds between API calls


def fetch_page(page: int, page_size: int = PAGE_SIZE) -> dict:
    """Fetch one page of studies from NeuroStore API."""
    url = (f"{API_BASE}/studies/?page={page}&page_size={page_size}"
           f"&nested=true&has_coordinates=1")
    req = urllib.request.Request(url)
    req.add_header("Accept", "application/json")

    for attempt in range(3):
        try:
            resp = urllib.request.urlopen(req, timeout=30)
            return json.loads(resp.read().decode())
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            if attempt < 2:
                wait = 2 ** attempt * 2
                time.sleep(wait)
            else:
                raise


def parse_study(study: dict) -> tuple:
    """Parse a study dict into metadata row + coordinate rows."""
    pmid = study.get("pmid") or ""
    pmcid = study.get("pmcid") or ""
    doi = study.get("doi") or ""
    title = study.get("name") or ""
    abstract = study.get("description") or ""
    year = study.get("year")
    authors = study.get("authors") or ""
    study_id = study.get("id") or ""

    meta_row = {
        "study_id": study_id,
        "pmid": str(pmid),
        "pmcid": str(pmcid),
        "doi": str(doi),
        "title": title,
        "abstract": abstract,
        "year": year,
        "authors": authors,
    }

    # Extract coordinates from all analyses
    coord_rows = []
    for analysis in study.get("analyses", []):
        analysis_name = analysis.get("name") or ""
        for point in analysis.get("points", []):
            coords = point.get("coordinates", [])
            if len(coords) >= 3:
                coord_rows.append({
                    "study_id": study_id,
                    "pmid": str(pmid),
                    "x": coords[0],
                    "y": coords[1],
                    "z": coords[2],
                    "space": point.get("space") or "UNKNOWN",
                    "analysis_name": analysis_name,
                })

    return meta_row, coord_rows


def get_done_ids(jsonl_path: Path) -> set:
    """Get study IDs already downloaded."""
    done = set()
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    return done


def get_total_count() -> int:
    """Get total number of studies with coordinates from API."""
    url = f"{API_BASE}/studies/?page=1&page_size=1&has_coordinates=1"
    req = urllib.request.Request(url)
    req.add_header("Accept", "application/json")
    resp = urllib.request.urlopen(req, timeout=30)
    data = json.loads(resp.read().decode())
    return data.get("metadata", {}).get("total_count", 0)


def download_studies(limit: int = None, resume: bool = False):
    """Download all studies from NeuroStore API."""
    total = get_total_count()
    print(f"  NeuroStore reports {total:,} studies with coordinates")

    if limit:
        total = min(total, limit)
        print(f"  Limited to first {total:,}")

    total_pages = (total + PAGE_SIZE - 1) // PAGE_SIZE

    # Resume logic
    done_ids = set()
    file_mode = "a" if resume else "w"
    if resume:
        done_ids = get_done_ids(RAW_JSONL)
        print(f"  Resume: {len(done_ids):,} already downloaded")

    all_meta = []
    all_coords = []
    n_downloaded = 0
    n_skipped = 0
    n_errors = 0

    with open(RAW_JSONL, file_mode) as raw_f:
        with tqdm(total=total, desc="Downloading studies") as pbar:
            for page in range(1, total_pages + 1):
                try:
                    data = fetch_page(page, PAGE_SIZE)
                except Exception as e:
                    print(f"\n  Error fetching page {page}: {e}")
                    n_errors += 1
                    continue

                results = data.get("results", [])
                if not results:
                    break

                for study in results:
                    study_id = study.get("id", "")

                    if resume and study_id in done_ids:
                        n_skipped += 1
                        pbar.update(1)
                        continue

                    meta_row, coord_rows = parse_study(study)
                    all_meta.append(meta_row)
                    all_coords.extend(coord_rows)

                    # Save raw JSON
                    raw_f.write(json.dumps(study) + "\n")
                    raw_f.flush()

                    n_downloaded += 1
                    pbar.update(1)

                    if limit and (n_downloaded + n_skipped) >= limit:
                        break

                if limit and (n_downloaded + n_skipped) >= limit:
                    break

                time.sleep(REQUEST_DELAY)

    # If resuming, reload all from JSONL
    if resume and RAW_JSONL.exists():
        print("\n  Rebuilding full dataset from JSONL ...")
        all_meta = []
        all_coords = []
        with open(RAW_JSONL) as f:
            for line in f:
                try:
                    study = json.loads(line)
                    meta_row, coord_rows = parse_study(study)
                    all_meta.append(meta_row)
                    all_coords.extend(coord_rows)
                except Exception:
                    pass

    return all_meta, all_coords, n_downloaded, n_skipped, n_errors


def save_results(all_meta, all_coords, n_downloaded, n_skipped, n_errors):
    """Save metadata CSV, coordinates CSV, and stats."""
    # Metadata CSV
    meta_df = pd.DataFrame(all_meta)
    # Deduplicate by study_id
    meta_df = meta_df.drop_duplicates(subset=["study_id"])
    meta_df.to_csv(META_CSV, index=False)
    print(f"\n  Metadata: {len(meta_df):,} studies → {META_CSV}")

    # Coordinates CSV
    coords_df = pd.DataFrame(all_coords)
    coords_df.to_csv(COORDS_CSV, index=False)
    print(f"  Coordinates: {len(coords_df):,} points → {COORDS_CSV}")

    # Stats
    n_with_pmid = meta_df["pmid"].astype(str).str.strip().str.len().gt(0).sum()
    n_with_pmcid = meta_df["pmcid"].astype(str).str.strip().str.len().gt(0).sum()
    n_with_abstract = meta_df["abstract"].astype(str).str.strip().str.len().gt(50).sum()
    year_min = meta_df["year"].dropna().min()
    year_max = meta_df["year"].dropna().max()

    stats = {
        "total_studies": len(meta_df),
        "total_coordinates": len(coords_df),
        "n_with_pmid": int(n_with_pmid),
        "n_with_pmcid": int(n_with_pmcid),
        "n_with_abstract": int(n_with_abstract),
        "year_range": f"{int(year_min)}-{int(year_max)}" if pd.notna(year_min) else "?",
        "mean_coords_per_study": round(len(coords_df) / max(len(meta_df), 1), 1),
        "n_downloaded": n_downloaded,
        "n_skipped": n_skipped,
        "n_errors": n_errors,
        "timestamp": datetime.now().isoformat(),
    }
    STATS_JSON.write_text(json.dumps(stats, indent=2))
    print(f"  Stats → {STATS_JSON}")

    print(f"\n{'='*50}")
    print(f"DOWNLOAD SUMMARY")
    print(f"{'='*50}")
    print(f"  Total studies     : {stats['total_studies']:,}")
    print(f"  Total coordinates : {stats['total_coordinates']:,}")
    print(f"  With PMID         : {stats['n_with_pmid']:,}")
    print(f"  With PMCID        : {stats['n_with_pmcid']:,} (can fetch full text)")
    print(f"  With abstract     : {stats['n_with_abstract']:,}")
    print(f"  Year range        : {stats['year_range']}")
    print(f"  Coords/study      : {stats['mean_coords_per_study']}")


def show_stats():
    """Show stats from existing download."""
    if not STATS_JSON.exists():
        print("No download found. Run without --stats-only first.")
        return
    stats = json.loads(STATS_JSON.read_text())
    print(f"\n{'='*50}")
    print(f"NEUROSTORE DATASET")
    print(f"{'='*50}")
    for k, v in stats.items():
        print(f"  {k:25s}: {v}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download neuroimaging studies from NeuroStore API")
    parser.add_argument("--limit", type=int, default=None,
                        help="Download only first N studies (for testing)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume interrupted download")
    parser.add_argument("--stats-only", action="store_true",
                        help="Show stats from existing download")
    args = parser.parse_args()

    if args.stats_only:
        show_stats()
        sys.exit(0)

    print("=" * 65)
    print("NEUROSTORE DATASET DOWNLOAD")
    print("=" * 65)

    all_meta, all_coords, n_dl, n_skip, n_err = download_studies(
        limit=args.limit, resume=args.resume)

    save_results(all_meta, all_coords, n_dl, n_skip, n_err)

    print(f"\nAll outputs saved to {OUT_DIR}")
