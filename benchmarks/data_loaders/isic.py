# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
ISIC Archive Data Loader
========================
Loads dermatology images and diagnosis labels from a local ISIC Archive download
(https://www.isic-archive.com/).

If ISIC_DIR is not set (or path does not exist), a set of 10 synthetic
dermatology placeholder images is used so the benchmark can run without
the real dataset.

Expected on-disk layout::

    <ISIC_DIR>/
        images/
            ISIC_0024306.jpg
            ISIC_0024307.jpg
            ...
        metadata.csv   (columns: isic_id, diagnosis)
"""

import csv
import logging
import random
from pathlib import Path
from typing import List, NamedTuple, Optional

from PIL import Image

logger = logging.getLogger(__name__)

# ── Built-in synthetic dermatology labels ─────────────────────────────────────
_SYNTHETIC_LABELS = [
    "Melanoma",
    "Melanocytic Nevi",
    "Basal Cell Carcinoma",
    "Actinic Keratosis",
    "Benign Keratosis",
    "Dermatofibroma",
    "Vascular Lesion",
    "Squamous Cell Carcinoma",
    "Melanoma",
    "Melanocytic Nevi",
]


class ISICSample(NamedTuple):
    image: Image.Image
    diagnosis: str
    isic_id: str
    source: str       # "isic" or "synthetic"
    modality: str = "dermatology"
    reference_report: str = ""  # no paired report for ISIC


def _make_synthetic_derm_image(label: str = "lesion", size: int = 224) -> Image.Image:
    """Generate a simple colored patch to stand in for a real dermoscopy image."""
    import numpy as np
    rng = random.Random(hash(label) % (2 ** 32))
    # Random skin-tone background
    bg = (rng.randint(180, 230), rng.randint(140, 190), rng.randint(120, 170))
    arr = np.full((size, size, 3), bg, dtype=np.uint8)
    # Draw a dark circular lesion
    cx, cy = size // 2, size // 2
    r = size // 5
    for y in range(size):
        for x in range(size):
            if (x - cx) ** 2 + (y - cy) ** 2 < r ** 2:
                arr[y, x] = [rng.randint(30, 80)] * 3
    return Image.fromarray(arr, mode="RGB")


def load_samples(n: int = 20, seed: int = 42) -> List[ISICSample]:
    """
    Load up to `n` ISIC dermatology samples.

    Priority:
      1. Real ISIC images + metadata.csv (if ISIC_DIR is set and valid)
      2. Synthetic images + built-in labels (fallback)

    Returns a list of ISICSample namedtuples.
    """
    from benchmarks.config import ISIC_DIR

    samples: List[ISICSample] = []

    if ISIC_DIR and Path(ISIC_DIR).exists():
        samples = _load_from_isic(ISIC_DIR, n, seed)
        if samples:
            logger.info("Loaded %d real ISIC samples.", len(samples))
            return samples
        logger.warning("ISIC_DIR set but no samples found — using synthetic fallback.")

    logger.info("Using synthetic dermatology samples (ISIC_DIR not set).")
    random.seed(seed)
    pool = _SYNTHETIC_LABELS * ((n // len(_SYNTHETIC_LABELS)) + 1)
    selected = pool[:n]
    for i, label in enumerate(selected):
        img = _make_synthetic_derm_image(label)
        samples.append(ISICSample(
            image=img,
            diagnosis=label,
            isic_id=f"SYNTHETIC_{i:04d}",
            source="synthetic",
        ))
    return samples


def _load_from_isic(isic_dir: str, n: int, seed: int) -> List[ISICSample]:
    """Attempt to load real ISIC samples from local disk."""
    base = Path(isic_dir)
    images_dir = base / "images"
    metadata_csv = base / "metadata.csv"

    # Build id → diagnosis mapping if metadata.csv exists
    diagnosis_map: dict = {}
    if metadata_csv.exists():
        with open(metadata_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            # Accept various column name conventions
            for row in reader:
                isic_id = row.get("isic_id") or row.get("image_id") or ""
                diagnosis = (
                    row.get("diagnosis")
                    or row.get("label")
                    or row.get("dx")
                    or "Unknown"
                )
                if isic_id:
                    diagnosis_map[isic_id.strip()] = diagnosis.strip()

    # Find image files
    img_dir = images_dir if images_dir.exists() else base
    jpg_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.jpeg"))
    if not jpg_files:
        return []

    random.seed(seed)
    random.shuffle(jpg_files)
    selected = jpg_files[:n]

    samples = []
    for img_file in selected:
        try:
            img = Image.open(img_file).convert("RGB")
        except Exception as exc:
            logger.debug("Cannot open %s: %s", img_file, exc)
            continue

        isic_id = img_file.stem
        diagnosis = diagnosis_map.get(isic_id, "Unknown")
        samples.append(ISICSample(
            image=img,
            diagnosis=diagnosis,
            isic_id=isic_id,
            source="isic",
        ))

    return samples
