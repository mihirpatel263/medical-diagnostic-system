# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Benchmark Configuration
=======================
Edit the paths below to point to your local dataset downloads before running.
All paths can also be overridden via environment variables.
"""

import os
from pathlib import Path

# ─────────────────────────── Repository root ──────────────────────────────────
REPO_ROOT = Path(__file__).parent.parent
BENCH_DIR = Path(__file__).parent
RESULTS_DIR = BENCH_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ─────────────────────────── HuggingFace token ────────────────────────────────
HF_TOKEN: str = os.getenv("HF_TOKEN", "")

# ─────────────────────────── Dataset paths ────────────────────────────────────

# MIMIC-CXR  ─ https://physionet.org/content/mimic-cxr/
#   After downloading, set to the directory that contains:
#     files/  (DICOM/JPEG images)
#     mimic-cxr-2.0.0-split.csv
#     mimic-cxr-2.0.0-metadata.csv
#   and a paired reports directory (e.g. mimic-cxr-reports/).
#   Set to "" to use synthetic fallback data.
MIMIC_CXR_DIR: str = os.getenv("MIMIC_CXR_DIR", "")
MIMIC_CXR_REPORTS_DIR: str = os.getenv("MIMIC_CXR_REPORTS_DIR", "")

# ISIC Archive  ─ https://www.isic-archive.com/
#   Download a subset of images and the metadata CSV.
#   Expected structure:
#     <ISIC_DIR>/images/  *.jpg
#     <ISIC_DIR>/metadata.csv  with columns: isic_id, diagnosis
#   Set to "" to use synthetic fallback data.
ISIC_DIR: str = os.getenv("ISIC_DIR", "")

# Kaggle Symptom-Disease  ─ https://www.kaggle.com/datasets/kundanbedmutha/healthcare-symptomsdisease-classification-dataset
#   Download and set path to the CSV file.
#   Expected columns: symptom (or symptoms), disease (or label / prognosis)
#   Set to "" to use built-in fallback examples.
KAGGLE_SYMPTOM_CSV: str = os.getenv("KAGGLE_SYMPTOM_CSV", "")

# ─────────────────────────── Benchmark settings ───────────────────────────────

# Number of images/queries to evaluate per model (reduce for quick runs)
N_IMAGES: int = int(os.getenv("N_IMAGES", "20"))
N_SYMPTOM_QUERIES: int = int(os.getenv("N_SYMPTOM_QUERIES", "100"))

# Models to benchmark (comment out any you want to skip)
VLM_MODELS = [
    "llava-med",
    "medgemma",
    "med-flamingo",
]

# Image modalities to sample from datasets
MODALITIES = [
    "chest_xray",   # from MIMIC-CXR
    "dermatology",  # from ISIC
]

# VLM generation settings
MAX_NEW_TOKENS: int = 600
WARMUP_RUNS: int = 1       # number of warm-up calls before measuring latency

# ─────────────────────────── Model cache ──────────────────────────────────────
# Override to use a different HF cache directory
HF_CACHE_DIR: str = os.getenv(
    "HF_HOME",
    str(Path.home() / ".cache" / "huggingface")
)
