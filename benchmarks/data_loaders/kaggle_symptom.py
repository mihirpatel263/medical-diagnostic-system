# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Kaggle Symptom-Disease Data Loader
=====================================
Loads symptom-disease pairs from the Kaggle Healthcare Symptom-Disease
Classification dataset (CSV format).

Dataset URL:
  https://www.kaggle.com/datasets/kundanbedmutha/healthcare-symptomsdisease-classification-dataset

If KAGGLE_SYMPTOM_CSV is not set (or path does not exist), a built-in set of
50 symptom-disease pairs is used so the benchmark can run without downloading
the real dataset.

Expected CSV columns (case-insensitive, any order):
  symptom  / symptoms / Symptom      → symptom description string
  disease  / label    / prognosis    → disease name string
"""

import csv
import logging
import random
from pathlib import Path
from typing import List, NamedTuple

logger = logging.getLogger(__name__)

# ── Built-in symptom-disease pairs (fallback) ─────────────────────────────────
# Format: (symptom_string, disease_label)
_BUILTIN_PAIRS = [
    ("fever cough shortness of breath chest pain", "Community-Acquired Pneumonia"),
    ("fever dry cough anosmia fatigue myalgia", "COVID-19"),
    ("crushing chest pain radiating to arm jaw diaphoresis nausea", "Acute Myocardial Infarction"),
    ("sudden dyspnoea pleuritic chest pain haemoptysis tachycardia", "Pulmonary Embolism"),
    ("severe headache blurred vision chest pain elevated blood pressure", "Hypertensive Crisis"),
    ("periumbilical pain right iliac fossa anorexia fever rebound tenderness", "Acute Appendicitis"),
    ("dysuria urinary frequency urgency suprapubic pain cloudy urine", "Urinary Tract Infection"),
    ("unilateral throbbing headache photophobia nausea visual aura", "Migraine"),
    ("chronic cough haemoptysis night sweats weight loss low grade fever", "Pulmonary Tuberculosis"),
    ("wheeze shortness of breath chest tightness nocturnal cough", "Asthma Exacerbation"),
    ("fatigue pallor exertional dyspnoea palpitations dizziness", "Anemia"),
    ("fatigue cold intolerance weight gain constipation dry skin bradycardia", "Hypothyroidism"),
    ("weight loss heat intolerance palpitations tremor anxiety exophthalmos", "Hyperthyroidism"),
    ("polyuria polydipsia weight loss blurred vision fatigue", "Type 2 Diabetes Mellitus"),
    ("symmetric joint swelling morning stiffness fatigue rheumatoid nodules", "Rheumatoid Arthritis"),
    ("sudden facial drooping arm weakness slurred speech gait disturbance", "Acute Stroke"),
    ("severe headache neck rigidity photophobia fever altered consciousness", "Meningitis"),
    ("fever tachycardia tachypnoea altered mental status infection", "Sepsis"),
    ("persistent low mood anhedonia fatigue insomnia poor concentration", "Depression"),
    ("heartburn acid regurgitation epigastric discomfort chronic cough", "Gastroesophageal Reflux Disease"),
    ("abdominal cramps bloating alternating diarrhoea constipation", "Irritable Bowel Syndrome"),
    ("severe flank pain radiating to groin nausea haematuria", "Kidney Stone"),
    ("dyspnoea exertion orthopnoea ankle oedema fatigue reduced exercise", "Heart Failure"),
    ("progressive dyspnoea chronic productive cough wheeze respiratory infections", "Chronic Obstructive Pulmonary Disease"),
    ("recurrent palpitations chest tightness dyspnoea diaphoresis fear of dying", "Panic Disorder"),
    # Additional variations to increase diversity
    ("productive cough fever chills pleuritic pain dyspnoea", "Community-Acquired Pneumonia"),
    ("loss of smell taste fever fatigue body aches", "COVID-19"),
    ("chest pressure left arm pain sweating nausea shortness breath", "Acute Myocardial Infarction"),
    ("sudden breathlessness leg swelling hypoxia hemoptysis", "Pulmonary Embolism"),
    ("very high blood pressure severe headache vision changes", "Hypertensive Crisis"),
    ("right lower quadrant pain nausea vomiting fever", "Acute Appendicitis"),
    ("burning urination frequent urge blood in urine", "Urinary Tract Infection"),
    ("one sided headache light sensitivity sound sensitivity vomiting", "Migraine"),
    ("persistent cough blood in sputum weight loss fever sweats", "Pulmonary Tuberculosis"),
    ("shortness of breath at night wheezing coughing exercise", "Asthma Exacerbation"),
    ("tired pale breathless on exertion racing heart", "Anemia"),
    ("slow heart rate weight gain feeling cold hair loss depression", "Hypothyroidism"),
    ("rapid heart beat sweating weight loss nervousness bulging eyes", "Hyperthyroidism"),
    ("excessive thirst frequent urination tiredness blurred vision", "Type 2 Diabetes Mellitus"),
    ("swollen painful joints stiffness morning fatigue", "Rheumatoid Arthritis"),
    ("sudden weakness on one side face drooping difficulty speaking", "Acute Stroke"),
    ("stiff neck headache sensitivity light fever vomiting", "Meningitis"),
    ("high temperature fast heart rate confusion organ failure", "Sepsis"),
    ("sadness hopelessness loss of interest sleep problems fatigue", "Depression"),
    ("burning chest after eating reflux sour taste throat", "Gastroesophageal Reflux Disease"),
    ("bloating gas diarrhoea constipation cramping", "Irritable Bowel Syndrome"),
    ("sudden severe back pain radiating groin hematuria", "Kidney Stone"),
    ("swollen legs breathless lying down fluid retention", "Heart Failure"),
    ("breathlessness worsening over months cough with mucus", "Chronic Obstructive Pulmonary Disease"),
    ("sudden intense fear chest pain trembling sweating", "Panic Disorder"),
]


class SymptomSample(NamedTuple):
    symptoms: str       # free-text symptom description
    disease: str        # ground-truth disease label
    source: str         # "kaggle" or "builtin"


def load_samples(n: int = 100, seed: int = 42) -> List[SymptomSample]:
    """
    Load up to `n` symptom-disease pairs.

    Priority:
      1. Real Kaggle CSV (if KAGGLE_SYMPTOM_CSV is set and valid)
      2. Built-in pairs (fallback)

    Returns a list of SymptomSample namedtuples.
    """
    from benchmarks.config import KAGGLE_SYMPTOM_CSV

    samples: List[SymptomSample] = []

    if KAGGLE_SYMPTOM_CSV and Path(KAGGLE_SYMPTOM_CSV).exists():
        samples = _load_from_csv(KAGGLE_SYMPTOM_CSV, n, seed)
        if samples:
            logger.info("Loaded %d symptom samples from Kaggle CSV.", len(samples))
            return samples
        logger.warning("KAGGLE_SYMPTOM_CSV set but no rows found — using built-in fallback.")

    logger.info("Using built-in symptom-disease pairs (%d pairs).", len(_BUILTIN_PAIRS))
    random.seed(seed)
    pool = list(_BUILTIN_PAIRS) * ((n // len(_BUILTIN_PAIRS)) + 1)
    selected = random.sample(pool, min(n, len(pool)))
    return [
        SymptomSample(symptoms=s, disease=d, source="builtin")
        for s, d in selected
    ]


def _load_from_csv(csv_path: str, n: int, seed: int) -> List[SymptomSample]:
    """Load symptom-disease pairs from CSV file."""
    rows = []
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Normalise column names to lower-case
                row_lower = {k.lower().strip(): v for k, v in row.items()}

                symptom_val = (
                    row_lower.get("symptom")
                    or row_lower.get("symptoms")
                    or row_lower.get("symptom_text")
                    or ""
                ).strip()

                disease_val = (
                    row_lower.get("disease")
                    or row_lower.get("label")
                    or row_lower.get("prognosis")
                    or row_lower.get("diagnosis")
                    or ""
                ).strip()

                if symptom_val and disease_val:
                    rows.append(SymptomSample(
                        symptoms=symptom_val,
                        disease=disease_val,
                        source="kaggle",
                    ))
    except Exception as exc:
        logger.error("Failed to read Kaggle CSV %s: %s", csv_path, exc)
        return []

    if not rows:
        return []

    random.seed(seed)
    random.shuffle(rows)
    return rows[:n]
