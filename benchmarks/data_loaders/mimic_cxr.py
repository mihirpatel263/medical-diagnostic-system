# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
MIMIC-CXR Data Loader
=====================
Loads chest X-ray images and paired reference radiology reports from a local
MIMIC-CXR download (https://physionet.org/content/mimic-cxr/).

If MIMIC_CXR_DIR is not set (or the path does not exist), a built-in set of
10 synthetic chest X-ray reference reports is used so the benchmark can run
without the real dataset.

Expected on-disk layout after PhysioNet download::

    <MIMIC_CXR_DIR>/
        files/
            p10/  p11/  ...  (patient sub-dirs)
                <study_id>/  *.jpg
        mimic-cxr-2.0.0-split.csv
        mimic-cxr-2.0.0-metadata.csv

    <MIMIC_CXR_REPORTS_DIR>/   (separate or same as above)
        files/
            p10/  ...
                <study_id>/  *.txt
"""

import logging
import os
import random
from pathlib import Path
from typing import List, NamedTuple, Optional

from PIL import Image

logger = logging.getLogger(__name__)

# ── Built-in synthetic reference reports (used when real dataset unavailable) ──
_SYNTHETIC_REPORTS = [
    {
        "text": (
            "FINDINGS: The lungs are clear bilaterally. No focal consolidation, "
            "pleural effusion, or pneumothorax is identified. The heart size is "
            "within normal limits. Mediastinal contours are unremarkable. "
            "No acute bony abnormalities.\n"
            "IMPRESSION: Normal chest radiograph."
        ),
        "modality": "chest_xray",
        "label": "Normal",
    },
    {
        "text": (
            "FINDINGS: There is a right lower lobe airspace opacity consistent "
            "with pneumonia. Mild blunting of the right costophrenic angle "
            "suggesting a small pleural effusion. Heart size is mildly enlarged. "
            "No pneumothorax.\n"
            "IMPRESSION: Right lower lobe pneumonia with small parapneumonic effusion."
        ),
        "modality": "chest_xray",
        "label": "Pneumonia",
    },
    {
        "text": (
            "FINDINGS: Bilateral perihilar opacities and interstitial markings "
            "consistent with pulmonary oedema. Cardiomegaly is present. "
            "Small bilateral pleural effusions. No pneumothorax.\n"
            "IMPRESSION: Congestive heart failure with pulmonary oedema."
        ),
        "modality": "chest_xray",
        "label": "Heart Failure",
    },
    {
        "text": (
            "FINDINGS: Hyperinflation of the lungs with flattened diaphragms "
            "and increased AP diameter. Peribronchial thickening noted. "
            "No focal consolidation or pleural effusion.\n"
            "IMPRESSION: Findings consistent with chronic obstructive pulmonary disease."
        ),
        "modality": "chest_xray",
        "label": "COPD",
    },
    {
        "text": (
            "FINDINGS: Miliary nodules distributed throughout both lung fields. "
            "No pleural effusion. Mediastinal lymphadenopathy is present. "
            "Heart size within normal limits.\n"
            "IMPRESSION: Miliary pattern suspicious for tuberculosis or sarcoidosis."
        ),
        "modality": "chest_xray",
        "label": "Tuberculosis",
    },
    {
        "text": (
            "FINDINGS: Left-sided pneumothorax with approximately 30% lung "
            "collapse. Tracheal deviation to the right. No contralateral findings. "
            "Heart size is normal.\n"
            "IMPRESSION: Moderate left-sided pneumothorax."
        ),
        "modality": "chest_xray",
        "label": "Pneumothorax",
    },
    {
        "text": (
            "FINDINGS: A 2.3 cm spiculated right upper lobe mass with associated "
            "hilar lymphadenopathy. No pleural effusion. No rib involvement.\n"
            "IMPRESSION: Right upper lobe mass highly suspicious for primary "
            "lung malignancy. CT and biopsy recommended."
        ),
        "modality": "chest_xray",
        "label": "Lung Cancer",
    },
    {
        "text": (
            "FINDINGS: Diffuse bilateral ground-glass opacities in a peripheral "
            "distribution. No pleural effusion. Heart size is normal.\n"
            "IMPRESSION: Bilateral ground-glass opacities; differential includes "
            "viral pneumonia (COVID-19), atypical pneumonia, or early pulmonary fibrosis."
        ),
        "modality": "chest_xray",
        "label": "COVID-19 Pneumonia",
    },
    {
        "text": (
            "FINDINGS: Blunting of the right costophrenic angle. Moderate right "
            "pleural effusion. Underlying lung parenchyma partially obscured. "
            "No pneumothorax.\n"
            "IMPRESSION: Moderate right pleural effusion."
        ),
        "modality": "chest_xray",
        "label": "Pleural Effusion",
    },
    {
        "text": (
            "FINDINGS: Prominent interstitial markings in the lower lobes "
            "bilaterally with bilateral pleural effusions. Cardiomegaly present. "
            "No pneumothorax.\n"
            "IMPRESSION: Cardiomegaly with bilateral effusions, likely cardiogenic."
        ),
        "modality": "chest_xray",
        "label": "Cardiomegaly",
    },
]


class CXRSample(NamedTuple):
    image: Image.Image
    reference_report: str
    modality: str
    label: str
    source: str  # "mimic-cxr" or "synthetic"


def _make_synthetic_image(label: str = "synthetic", size: int = 224) -> Image.Image:
    """Generate a simple grayscale image to stand in for a real X-ray."""
    import numpy as np
    rng = random.Random(hash(label) % (2 ** 32))
    arr = np.zeros((size, size), dtype=np.uint8)
    # Draw a light ellipse resembling a chest silhouette
    cx, cy = size // 2, size // 2
    for y in range(size):
        for x in range(size):
            dx, dy = (x - cx) / (size * 0.38), (y - cy) / (size * 0.48)
            if dx ** 2 + dy ** 2 < 1:
                arr[y, x] = rng.randint(160, 220)
    # Add noise
    noise = np.array([rng.randint(-15, 15) for _ in range(size * size)],
                     dtype=np.int16).reshape(size, size)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def load_samples(n: int = 20, seed: int = 42) -> List[CXRSample]:
    """
    Load up to `n` CXR samples.

    Priority:
      1. Real MIMIC-CXR images + reports (if MIMIC_CXR_DIR is set and valid)
      2. Synthetic images + built-in reference reports (fallback)

    Returns a list of CXRSample namedtuples.
    """
    from benchmarks.config import MIMIC_CXR_DIR, MIMIC_CXR_REPORTS_DIR

    samples: List[CXRSample] = []

    if MIMIC_CXR_DIR and Path(MIMIC_CXR_DIR).exists():
        samples = _load_from_mimic(MIMIC_CXR_DIR, MIMIC_CXR_REPORTS_DIR, n, seed)
        if samples:
            logger.info("Loaded %d real MIMIC-CXR samples.", len(samples))
            return samples
        logger.warning("MIMIC_CXR_DIR set but no samples found — using synthetic fallback.")

    # Fallback: synthetic
    logger.info("Using synthetic chest X-ray samples (MIMIC_CXR_DIR not set).")
    random.seed(seed)
    pool = _SYNTHETIC_REPORTS * ((n // len(_SYNTHETIC_REPORTS)) + 1)
    selected = random.sample(pool, min(n, len(pool)))
    for item in selected:
        img = _make_synthetic_image(item["label"])
        samples.append(CXRSample(
            image=img,
            reference_report=item["text"],
            modality=item["modality"],
            label=item["label"],
            source="synthetic",
        ))
    return samples


def _load_from_mimic(
    cxr_dir: str,
    reports_dir: str,
    n: int,
    seed: int,
) -> List[CXRSample]:
    """Attempt to load real MIMIC-CXR samples from local disk."""
    cxr_path = Path(cxr_dir)
    rep_path  = Path(reports_dir) if reports_dir else cxr_path

    # Find all .jpg image files
    jpg_files = list(cxr_path.rglob("*.jpg")) + list(cxr_path.rglob("*.jpeg"))
    if not jpg_files:
        return []

    random.seed(seed)
    random.shuffle(jpg_files)
    selected_images = jpg_files[:n]

    samples = []
    for img_file in selected_images:
        try:
            img = Image.open(img_file).convert("RGB")
        except Exception as exc:
            logger.debug("Cannot open %s: %s", img_file, exc)
            continue

        # Try to find paired report (.txt with same stem)
        report_text = ""
        txt_candidates = [
            img_file.with_suffix(".txt"),
            rep_path / img_file.relative_to(cxr_path).with_suffix(".txt"),
        ]
        for txt in txt_candidates:
            if txt.exists():
                report_text = txt.read_text(encoding="utf-8", errors="ignore")
                break

        samples.append(CXRSample(
            image=img,
            reference_report=report_text,
            modality="chest_xray",
            label="",
            source="mimic-cxr",
        ))

    return samples
