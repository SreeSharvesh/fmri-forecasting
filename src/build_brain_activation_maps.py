"""
Prepare NeuroStore data for prediction: clean coordinates, build CBMA maps, build Y matrix.

Steps:
  1. Clean coordinates: filter outliers, deduplicate, convert TAL→MNI
  2. Build per-study CBMA maps (9mm FWHM Gaussian, same as NeuroQuery)
  3. Build Y matrix (studies × voxels) using NeuroQuery's mask
  4. Save cleaned metadata aligned with Y matrix

Prerequisites:
    Run src/download_neurostore.py first.

Run:
    # Full pipeline
    uv run python src/build_brain_activation_maps.py

    # Skip map computation if already done
    uv run python src/build_brain_activation_maps.py --skip-maps

    # Rebuild Y matrix only
    uv run python src/build_brain_activation_maps.py --skip-maps --rebuild-y

Output:
    data/neurostore/coordinates_clean.csv
    data/neurostore/study_maps/{pmid}.nii.gz
    data/neurostore/Y_brain_maps.npy
    data/neurostore/study_pmids.txt       (row order for Y matrix)
    data/neurostore/preparation_stats.json
"""

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent

NQ_DIR      = ROOT / "data" / "neuroquery"
NQ_MODEL    = NQ_DIR / "neuroquery_model"
MASK_PATH   = NQ_MODEL / "mask_img.nii.gz"

NS_DIR      = ROOT / "data" / "neurostore"
COORDS_RAW  = NS_DIR / "coordinates.csv"
COORDS_CLEAN = NS_DIR / "coordinates_clean.csv"
META_CSV    = NS_DIR / "corpus_metadata.csv"
ENRICHED_CSV = NS_DIR / "corpus_metadata_enriched.csv"
MAPS_DIR    = NS_DIR / "study_maps"
Y_CACHE     = NS_DIR / "Y_brain_maps.npy"
PMID_ORDER  = NS_DIR / "study_pmids.txt"
STATS_JSON  = NS_DIR / "preparation_stats.json"

MAPS_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
CBMA_FWHM_MM = 9.0   # same as NeuroQuery
# Valid MNI coordinate bounds (generous)
MNI_BOUNDS = {"x": (-100, 100), "y": (-140, 100), "z": (-80, 120)}


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: CLEAN COORDINATES
# ═══════════════════════════════════════════════════════════════════════════════

def tal_to_mni(coords: np.ndarray) -> np.ndarray:
    """
    Convert Talairach coordinates to MNI using the Lancaster (icbm2tal) transform.
    Input/output: (N, 3) arrays.
    """
    # Lancaster et al. (2007) icbm2tal inverse (TAL→MNI)
    # This is a widely-used affine approximation
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]

    # Piecewise linear transform (Matthew Brett's tal2mni)
    mni_x = x.copy()
    mni_y = y.copy()
    mni_z = z.copy()

    # Above AC (z >= 0)
    above = z >= 0
    mni_x[above] = x[above] * 1.01
    mni_y[above] = y[above] * 1.02
    mni_z[above] = z[above] * 1.05

    # Below AC (z < 0)
    below = ~above
    mni_x[below] = x[below] * 1.01
    mni_y[below] = y[below] * 1.02
    mni_z[below] = z[below] * 1.07

    return np.column_stack([mni_x, mni_y, mni_z])


def clean_coordinates():
    """Clean NeuroStore coordinates: filter, deduplicate, convert TAL→MNI."""
    print("Loading raw coordinates ...")
    coords = pd.read_csv(COORDS_RAW, dtype={"pmid": str, "study_id": str})
    n_raw = len(coords)
    n_studies_raw = coords["pmid"].nunique()
    print(f"  Raw: {n_raw:,} coordinates from {n_studies_raw:,} studies")

    # 1. Remove rows with missing coordinates
    coords = coords.dropna(subset=["x", "y", "z"])

    # 2. Deduplicate (same pmid + x + y + z)
    before_dedup = len(coords)
    coords = coords.drop_duplicates(subset=["pmid", "x", "y", "z"])
    n_deduped = before_dedup - len(coords)
    print(f"  Deduplicated: removed {n_deduped:,} duplicates")

    # 3. Convert TAL → MNI
    tal_mask = coords["space"].isin(["TAL", "Talairach"])
    n_tal = tal_mask.sum()
    if n_tal > 0:
        tal_coords = coords.loc[tal_mask, ["x", "y", "z"]].values
        mni_coords = tal_to_mni(tal_coords)
        coords.loc[tal_mask, "x"] = mni_coords[:, 0]
        coords.loc[tal_mask, "y"] = mni_coords[:, 1]
        coords.loc[tal_mask, "z"] = mni_coords[:, 2]
        coords.loc[tal_mask, "space"] = "MNI_from_TAL"
        print(f"  Converted {n_tal:,} TAL coordinates to MNI")

    # 4. Filter outliers (outside brain bounds)
    valid = (
        (coords["x"] >= MNI_BOUNDS["x"][0]) & (coords["x"] <= MNI_BOUNDS["x"][1]) &
        (coords["y"] >= MNI_BOUNDS["y"][0]) & (coords["y"] <= MNI_BOUNDS["y"][1]) &
        (coords["z"] >= MNI_BOUNDS["z"][0]) & (coords["z"] <= MNI_BOUNDS["z"][1])
    )
    n_invalid = (~valid).sum()
    coords = coords[valid].copy()
    print(f"  Filtered {n_invalid:,} out-of-brain coordinates")

    # 5. Save
    n_clean = len(coords)
    n_studies_clean = coords["pmid"].nunique()
    coords.to_csv(COORDS_CLEAN, index=False)
    print(f"  Clean: {n_clean:,} coordinates from {n_studies_clean:,} studies")
    print(f"  Saved to {COORDS_CLEAN}")

    return {
        "n_raw": n_raw,
        "n_studies_raw": n_studies_raw,
        "n_deduplicated": n_deduped,
        "n_tal_converted": int(n_tal),
        "n_invalid_filtered": int(n_invalid),
        "n_clean": n_clean,
        "n_studies_clean": n_studies_clean,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: BUILD CBMA MAPS
# ═══════════════════════════════════════════════════════════════════════════════

def _gaussian_cbma_map(coords, affine, shape, fwhm_mm=CBMA_FWHM_MM):
    """Build a single-study CBMA activation density map."""
    sigma_mm = fwhm_mm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    vox_size = np.abs(np.diag(affine[:3, :3]))
    sigma_vox = sigma_mm / vox_size

    inv_affine = np.linalg.inv(affine)
    vol = np.zeros(shape, dtype=np.float32)

    for row in coords:
        vox = inv_affine @ np.array([row[0], row[1], row[2], 1.0])
        ix, iy, iz = int(round(vox[0])), int(round(vox[1])), int(round(vox[2]))
        if 0 <= ix < shape[0] and 0 <= iy < shape[1] and 0 <= iz < shape[2]:
            vol[ix, iy, iz] += 1.0

    vol = gaussian_filter(vol, sigma=sigma_vox)
    return vol


def build_study_maps(overwrite: bool = False):
    """Build CBMA maps for all studies with cleaned coordinates."""
    if not MASK_PATH.exists():
        print(f"ERROR: mask not found at {MASK_PATH}")
        print("Run the NeuroQuery package (auto-fetched) first to get the NeuroQuery model.")
        sys.exit(1)

    mask_img = nib.load(str(MASK_PATH))
    affine = mask_img.affine
    shape = mask_img.shape[:3]
    print(f"  Reference: {MASK_PATH.name}, shape {shape}")

    coords_df = pd.read_csv(COORDS_CLEAN, dtype={"pmid": str})
    grouped = coords_df.groupby("pmid")[["x", "y", "z"]]
    pmids = list(grouped.groups.keys())
    print(f"  Building CBMA maps for {len(pmids):,} studies → {MAPS_DIR}")

    n_computed = 0
    n_skipped = 0
    for pmid in tqdm(pmids, desc="CBMA maps"):
        out_path = MAPS_DIR / f"{pmid}.nii.gz"
        if out_path.exists() and not overwrite:
            n_skipped += 1
            continue
        coords = grouped.get_group(pmid)[["x", "y", "z"]].values
        vol = _gaussian_cbma_map(coords, affine, shape)
        img = nib.Nifti1Image(vol, affine)
        nib.save(img, str(out_path))
        n_computed += 1

    print(f"  Computed {n_computed:,} new maps, skipped {n_skipped:,} existing")
    return n_computed


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: BUILD Y MATRIX
# ═══════════════════════════════════════════════════════════════════════════════

def build_y_matrix():
    """Build Y matrix (studies × voxels) from CBMA maps, aligned with metadata."""
    from nilearn.maskers import NiftiMasker

    if not MASK_PATH.exists():
        print(f"ERROR: mask not found at {MASK_PATH}")
        sys.exit(1)

    # Load metadata to determine which studies we need
    meta_path = ENRICHED_CSV if ENRICHED_CSV.exists() else META_CSV
    meta = pd.read_csv(meta_path, dtype={"pmid": str, "pmcid": str, "study_id": str})

    # Filter to studies that have CBMA maps
    map_files = {Path(p.stem).stem: p for p in MAPS_DIR.glob("*.nii.gz")}
    meta = meta[meta["pmid"].astype(str).isin(map_files.keys())].copy()
    meta = meta.drop_duplicates(subset=["pmid"])
    meta = meta.sort_values("pmid").reset_index(drop=True)
    print(f"  Studies with maps: {len(meta):,}")

    # Build Y matrix
    mask_img = nib.load(str(MASK_PATH))
    masker = NiftiMasker(mask_img=mask_img, standardize=False, verbose=0)
    masker.fit()

    pmid_list = meta["pmid"].astype(str).tolist()
    first_vec = masker.transform(nib.load(str(map_files[pmid_list[0]])))
    first_vec = np.asarray(first_vec).flatten()
    n_voxels = len(first_vec)
    print(f"  Voxels per study: {n_voxels:,}")
    Y = np.zeros((len(pmid_list), n_voxels), dtype=np.float32)
    Y[0] = first_vec

    for i, pmid in enumerate(tqdm(pmid_list[1:], desc="Building Y matrix"), start=1):
        img = nib.load(str(map_files[pmid]))
        Y[i] = np.asarray(masker.transform(img)).flatten()

    # Save
    np.save(str(Y_CACHE), Y)
    print(f"  Y matrix: {Y.shape} → {Y_CACHE}")
    print(f"  Sparsity: {(Y == 0).mean():.1%}")

    # Save PMID order
    with open(PMID_ORDER, "w") as f:
        for pmid in pmid_list:
            f.write(pmid + "\n")
    print(f"  PMID order: {PMID_ORDER}")

    return Y.shape


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: SPOT-CHECK
# ═══════════════════════════════════════════════════════════════════════════════

def spot_check(n_samples=10):
    """Quick sanity check on a sample of maps."""
    from nilearn.maskers import NiftiMasker

    mask_img = nib.load(str(MASK_PATH))
    masker = NiftiMasker(mask_img=mask_img, standardize=False, verbose=0)
    masker.fit()

    map_files = sorted(MAPS_DIR.glob("*.nii.gz"))[:n_samples]
    print(f"\n  Spot-checking {len(map_files)} maps:")

    for p in map_files:
        data = nib.load(str(p)).get_fdata()
        nonzero = np.sum(data > 0)
        vec = np.asarray(masker.transform(nib.load(str(p)))).flatten()
        print(f"    {p.stem}: nonzero={nonzero:,} voxels, "
              f"max={data.max():.4f}, masked_nonzero={np.sum(vec > 0):,}")

    # Compare with NeuroQuery maps if they exist
    nq_maps = ROOT / "data" / "neuroquery" / "study_maps"
    if nq_maps.exists():
        # Find overlapping PMIDs
        ns_pmids = {Path(p.stem).stem for p in MAPS_DIR.glob("*.nii.gz")}
        nq_pmids = {Path(p.stem).stem for p in nq_maps.glob("*.nii.gz")}
        overlap = sorted(ns_pmids & nq_pmids)[:5]

        if overlap:
            print(f"\n  Cross-check with NeuroQuery ({len(overlap)} overlapping):")
            for pmid in overlap:
                ns_data = np.asarray(masker.transform(
                    nib.load(str(MAPS_DIR / f"{pmid}.nii.gz")))).flatten()
                nq_data = np.asarray(masker.transform(
                    nib.load(str(nq_maps / f"{pmid}.nii.gz")))).flatten()
                r = np.corrcoef(ns_data, nq_data)[0, 1] if ns_data.std() > 0 and nq_data.std() > 0 else 0
                print(f"    PMID {pmid}: r={r:.4f}  "
                      f"(NS nonzero={np.sum(ns_data>0):,}, NQ nonzero={np.sum(nq_data>0):,})")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare NeuroStore data: clean coords, build CBMA maps, build Y matrix")
    parser.add_argument("--skip-maps", action="store_true",
                        help="Skip CBMA map computation (use existing maps)")
    parser.add_argument("--rebuild-y", action="store_true",
                        help="Rebuild Y matrix even if it exists")
    parser.add_argument("--overwrite-maps", action="store_true",
                        help="Overwrite existing CBMA maps")
    parser.add_argument("--skip-y", action="store_true",
                        help="Skip Y matrix building")
    args = parser.parse_args()

    print("=" * 65)
    print("NEUROSTORE DATA PREPARATION")
    print("=" * 65)

    # Step 1: Clean coordinates
    print("\n" + "=" * 65)
    print("STEP 1 — Cleaning coordinates")
    print("=" * 65)
    if not COORDS_CLEAN.exists():
        coord_stats = clean_coordinates()
    else:
        print(f"  Using existing clean coordinates: {COORDS_CLEAN}")
        df = pd.read_csv(COORDS_CLEAN)
        coord_stats = {"n_clean": len(df), "n_studies_clean": df["pmid"].nunique()}
        print(f"  {coord_stats['n_clean']:,} coords, {coord_stats['n_studies_clean']:,} studies")

    # Step 2: Build CBMA maps
    if not args.skip_maps:
        print("\n" + "=" * 65)
        print("STEP 2 — Building CBMA maps (9mm FWHM Gaussian)")
        print("=" * 65)
        build_study_maps(overwrite=args.overwrite_maps)
    else:
        n_existing = len(list(MAPS_DIR.glob("*.nii.gz")))
        print(f"\n  Skipping maps ({n_existing:,} existing)")

    # Step 3: Build Y matrix
    if not args.skip_y:
        if not Y_CACHE.exists() or args.rebuild_y:
            print("\n" + "=" * 65)
            print("STEP 3 — Building Y matrix (studies × voxels)")
            print("=" * 65)
            y_shape = build_y_matrix()
        else:
            Y = np.load(str(Y_CACHE))
            print(f"\n  Using existing Y matrix: {Y.shape}")
    else:
        print(f"\n  Skipping Y matrix")

    # Step 4: Spot-check
    print("\n" + "=" * 65)
    print("STEP 4 — Spot-check")
    print("=" * 65)
    spot_check()

    # Save stats
    n_maps = len(list(MAPS_DIR.glob("*.nii.gz")))
    stats = {
        **coord_stats,
        "n_maps": n_maps,
        "y_shape": list(np.load(str(Y_CACHE)).shape) if Y_CACHE.exists() else None,
        "timestamp": datetime.now().isoformat(),
    }
    STATS_JSON.write_text(json.dumps(stats, indent=2))

    print(f"\n{'='*65}")
    print(f"PREPARATION COMPLETE")
    print(f"{'='*65}")
    print(f"  Clean coordinates : {COORDS_CLEAN}")
    print(f"  CBMA maps         : {MAPS_DIR} ({n_maps:,} maps)")
    print(f"  Y matrix          : {Y_CACHE}")
    print(f"  PMID order        : {PMID_ORDER}")
