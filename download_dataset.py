"""
download_dataset.py — Downloads a Real Palm Dataset for Training
=================================================================
Run this ONCE before train_model.py to populate roi/ with thousands of
palm images from real public datasets.

It tries multiple sources in order. The first one that succeeds wins:

  Source 1: 11k Hands Dataset via kagglehub
            (jonathanoheix/11k-hands) — ~11,000 images, 190 subjects
            * Best option. Needs Kaggle API key (one-time setup).

  Source 2: Hands and Palm Images via kagglehub
            (shyambhu/hands-and-palm-images-dataset) — palmar images per subject

  Source 3: Tongji Palmprint via kagglehub
            (mohamedsohaill/tongji-palmprint-database)

  Source 4: GitHub palm recognition mirror (no auth needed)
            ~30 subjects, palmar images

KAGGLE API KEY SETUP (one-time, ~30 seconds):
   1. Go to https://www.kaggle.com → log in
   2. Click your avatar → Settings → scroll to API → "Create New Token"
   3. A 'kaggle.json' file downloads. Move it to:
        Linux/Mac:  ~/.kaggle/kaggle.json
        Windows:    C:\\Users\\<YourName>\\.kaggle\\kaggle.json
   4. Done. Re-run this script.

If you don't want to set up Kaggle, the script automatically falls
back to the GitHub mirror (smaller, ~30 subjects but still usable).
"""

import os
import sys
import cv2
import shutil
import zipfile
import subprocess
import urllib.request
from pathlib import Path

ROI_DIR      = Path("roi")
DATASET_DIR  = Path("dataset")
DOWNLOAD_DIR = Path("downloads")
IMG_SIZE     = (128, 128)
MAX_PER_USER = 50          # cap images per subject (avoids memory explosion)
TARGET_USERS = 20          # stop downloading more once we have this many

ROI_DIR.mkdir(exist_ok=True)
DATASET_DIR.mkdir(exist_ok=True)
DOWNLOAD_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def count_users():
    return sum(1 for d in ROI_DIR.iterdir()
               if d.is_dir() and len(list(d.glob("*.jpg"))) >= 3)


def pip_install(pkg):
    print(f"  Installing {pkg} ...")
    return subprocess.call(
        [sys.executable, "-m", "pip", "install", "-q", pkg]
    ) == 0


def preprocess_save(img_bgr, out_path):
    if img_bgr is None:
        return False
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
    gray = cv2.resize(gray, IMG_SIZE)
    gray = cv2.equalizeHist(gray)
    cv2.imwrite(str(out_path), gray)
    return True


# ══════════════════════════════════════════════════════════════════════════════
#  INGESTION — turn an arbitrary downloaded folder into roi/<subject>/...
# ══════════════════════════════════════════════════════════════════════════════

# Generic folder names that aren't subject IDs
SKIP_NAMES = {
    "images", "data", "train", "test", "val", "validation",
    "extracted", "dataset", "datasets", "hands", "palmar", "palm",
    "left", "right", "downloads", "archive", "zip", "main",
    "all", "full", "raw", "processed"
}


def ingest_11k_hands(extract_root):
    """
    11k Hands has structure:
        Hands/                  <- folder of 11k flat images
        HandInfo.csv            <- metadata mapping image → subject id

    Each filename looks like: Hand_0000002.jpg
    HandInfo.csv has columns: id, age, gender, ... aspectOfHand, imageName
    aspectOfHand = "palmar left", "palmar right", "dorsal left", "dorsal right"

    We want only PALMAR images, grouped by subject id.
    """
    root = Path(extract_root)
    csv = None
    for c in root.rglob("HandInfo.csv"):
        csv = c
        break
    if csv is None:
        return 0   # not the 11k Hands structure

    # Find Hands/ folder
    hands_folder = None
    for c in root.rglob("Hands"):
        if c.is_dir():
            hands_folder = c
            break
    if hands_folder is None:
        return 0

    print(f"  Detected 11k Hands dataset. Parsing {csv.name} ...")

    # Parse CSV
    import csv as csvlib
    subj_images = {}   # {subject_id: [image_filenames]}
    with open(csv, "r") as f:
        reader = csvlib.DictReader(f)
        for row in reader:
            aspect = row.get("aspectOfHand", "").lower()
            if "palmar" not in aspect:
                continue
            subj = row.get("id", "").strip()
            img  = row.get("imageName", "").strip()
            if subj and img:
                subj_images.setdefault(subj, []).append(img)

    print(f"  Found {len(subj_images)} palmar subjects.")

    ingested = 0
    for subj, imgs in subj_images.items():
        if ingested >= TARGET_USERS:
            break
        if len(imgs) < 3:
            continue

        subj_name = f"sub_{subj}"
        roi_dir = ROI_DIR / subj_name
        raw_dir = DATASET_DIR / subj_name

        if roi_dir.exists() and len(list(roi_dir.glob("*.jpg"))) >= 3:
            continue

        roi_dir.mkdir(exist_ok=True)
        raw_dir.mkdir(exist_ok=True)

        count = 0
        for fname in imgs[:MAX_PER_USER]:
            src = hands_folder / fname
            if not src.exists():
                continue
            img = cv2.imread(str(src))
            if img is None:
                continue
            if preprocess_save(img, roi_dir / f"palm_{count}.jpg"):
                shutil.copy(str(src), str(raw_dir / f"palm_{count}.jpg"))
                count += 1

        if count >= 3:
            ingested += 1
            if ingested % 5 == 0:
                print(f"    ... {ingested} subjects ingested")

    print(f"  ✔ Ingested {ingested} subjects from 11k Hands.")
    return ingested


def ingest_generic_folder_tree(extract_root, source_tag=""):
    """
    For datasets where each subject is its own folder containing images.
    Walks the tree, finds folders with >=3 images, treats each as one subject.
    """
    root = Path(extract_root)
    ingested = 0

    for subj_dir in sorted(root.rglob("*")):
        if ingested >= TARGET_USERS:
            break
        if not subj_dir.is_dir():
            continue

        # Skip dorsal hand images
        parts_lower = [p.lower() for p in subj_dir.parts]
        if "dorsal" in parts_lower:
            continue

        # Skip generic container folder names
        if subj_dir.name.lower() in SKIP_NAMES:
            continue

        imgs = sorted([
            f for f in subj_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
        ])
        if len(imgs) < 3:
            continue

        subj_name = subj_dir.name.replace(" ", "_").replace("-", "_")
        if source_tag:
            subj_name = f"{source_tag}_{subj_name}"

        roi_dir = ROI_DIR / subj_name
        raw_dir = DATASET_DIR / subj_name

        if roi_dir.exists() and len(list(roi_dir.glob("*.jpg"))) >= 3:
            continue

        roi_dir.mkdir(exist_ok=True)
        raw_dir.mkdir(exist_ok=True)

        count = 0
        for img_path in imgs[:MAX_PER_USER]:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            if preprocess_save(img, roi_dir / f"palm_{count}.jpg"):
                shutil.copy(str(img_path), str(raw_dir / f"palm_{count}.jpg"))
                count += 1

        if count >= 3:
            ingested += 1
            print(f"    ✔ {subj_name}: {count} images")

    return ingested


def ingest_any(extract_root, source_tag=""):
    """Try 11k Hands format first, fall back to generic per-folder ingestion."""
    n = ingest_11k_hands(extract_root)
    if n == 0:
        n = ingest_generic_folder_tree(extract_root, source_tag)
    return n


# ══════════════════════════════════════════════════════════════════════════════
#  SOURCE 1 — KAGGLEHUB (simplest, official)
# ══════════════════════════════════════════════════════════════════════════════

KAGGLE_DATASETS = [
    # (kaggle slug, friendly name, source_tag)
    ("jonathanoheix/11k-hands",                  "11k Hands",          "11k"),
    ("shyambhu/hands-and-palm-images-dataset",   "Hands & Palm",       "hp"),
    ("mohamedsohaill/tongji-palmprint-database", "Tongji Palmprint",   "tongji"),
]


def try_kagglehub():
    print("\n[Source 1] Trying kagglehub (Kaggle's official Python SDK) ...")

    try:
        import kagglehub
    except ImportError:
        print("  kagglehub not installed.")
        if not pip_install("kagglehub"):
            print("  Could not install kagglehub. Skipping.")
            return False
        try:
            import kagglehub
        except ImportError:
            return False

    # Check if Kaggle credentials exist
    home = Path.home()
    kaggle_json = home / ".kaggle" / "kaggle.json"
    has_creds = kaggle_json.exists() or (
        os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    )
    if not has_creds:
        print(f"  ⚠ No Kaggle API key found at {kaggle_json}.")
        print(f"    Setup: kaggle.com → Settings → API → Create New Token")
        print(f"    Place the downloaded kaggle.json at {kaggle_json}")
        print(f"    Then re-run this script.")
        print(f"  Skipping Kaggle sources for now.")
        return False

    for slug, name, tag in KAGGLE_DATASETS:
        print(f"\n  Trying: {name} ({slug}) ...")
        try:
            path = kagglehub.dataset_download(slug)
            print(f"  ✔ Downloaded to: {path}")
            n = ingest_any(path, source_tag=tag)
            if n > 0:
                print(f"  ✔ Got {n} subjects from {name}.")
                return True
            print(f"  ⚠ Downloaded but couldn't extract subjects.")
        except Exception as e:
            print(f"  ✗ Failed: {e}")

    return False


# ══════════════════════════════════════════════════════════════════════════════
#  SOURCE 2 — DIRECT HTTP FALLBACK (no auth needed)
# ══════════════════════════════════════════════════════════════════════════════

HTTP_FALLBACKS = [
    # GitHub mirror of palm recognition dataset (subset of real palm images)
    ("https://github.com/akanametov/palm-recognition-dataset/archive/refs/heads/main.zip",
     "GitHub palm-recognition mirror"),
]


def try_http_fallback():
    print("\n[Source 2] Trying direct HTTP downloads (no auth needed) ...")

    for url, name in HTTP_FALLBACKS:
        print(f"\n  Trying: {name}")
        print(f"  URL: {url}")
        zip_path = DOWNLOAD_DIR / "github_palm.zip"
        try:
            urllib.request.urlretrieve(url, zip_path)
            print(f"  ✔ Downloaded {zip_path.stat().st_size // 1024} KB")
        except Exception as e:
            print(f"  ✗ Download failed: {e}")
            continue

        extract_to = DOWNLOAD_DIR / "github_extracted"
        try:
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(extract_to)
            print(f"  ✔ Extracted to {extract_to}")
        except Exception as e:
            print(f"  ✗ Extract failed: {e}")
            continue

        n = ingest_any(extract_to, source_tag="gh")
        if n > 0:
            print(f"  ✔ Got {n} subjects from {name}.")
            return True

    return False


# ══════════════════════════════════════════════════════════════════════════════
#  SOURCE 3 — OPENDATASETS (alternative Kaggle wrapper, uses same kaggle.json)
# ══════════════════════════════════════════════════════════════════════════════

def try_opendatasets():
    print("\n[Source 3] Trying opendatasets ...")
    try:
        import opendatasets as od
    except ImportError:
        if not pip_install("opendatasets"):
            return False
        try:
            import opendatasets as od
        except ImportError:
            return False

    for slug, name, tag in KAGGLE_DATASETS:
        url = f"https://www.kaggle.com/datasets/{slug}"
        print(f"\n  Trying: {name}")
        try:
            od.download(url, data_dir=str(DOWNLOAD_DIR))
            n = ingest_any(DOWNLOAD_DIR, source_tag=tag)
            if n > 0:
                print(f"  ✔ Got {n} subjects from {name}.")
                return True
        except Exception as e:
            print(f"  ✗ Failed: {e}")
    return False


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("   PALM DATASET DOWNLOADER")
    print("=" * 70)

    initial = count_users()
    print(f"\n  Starting with {initial} users in roi/")
    if initial >= TARGET_USERS:
        print(f"  Already have {initial} users (>= {TARGET_USERS}). Nothing to do.")
        print(f"  To force re-download, delete the roi/ folder.\n")
        return

    # Try sources in priority order
    success = (
        try_kagglehub()
        or try_opendatasets()
        or try_http_fallback()
    )

    final = count_users()
    new_users = final - initial

    print("\n" + "=" * 70)
    print(f"  RESULT: roi/ now has {final} users  (+{new_users} new)")
    print("=" * 70)

    if final < 5:
        print("""
  ⚠  Warning: very few users available. The Siamese model needs at
     least 5 distinct people to learn meaningful palm features.

     Options:
       1. Set up your Kaggle API key (see top of this file) and re-run
       2. Run capture_palm/capture_palm.py multiple times with different
          people's hands to build up real users
""")
    else:
        print(f"\n  ✔ Ready to train. Run:  python train_model.py\n")


if __name__ == "__main__":
    main()
