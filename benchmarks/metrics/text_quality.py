# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Text Quality Metrics
====================
BLEU-1/2/4, ROUGE-1/ROUGE-2/ROUGE-L, section completeness, and
clinical keyword hit-rate for evaluating VLM-generated medical reports
against reference radiology reports.
"""

import re
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ── lazy imports to avoid hard dependency at collection time ──────────────────
def _nltk_bleu():
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    # Download punkt quietly on first use
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    return sentence_bleu, SmoothingFunction


def _rouge_scorer():
    from rouge_score import rouge_scorer as rs
    return rs.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


# ── Medical keyword sets per modality ─────────────────────────────────────────
_CLINICAL_KEYWORDS: Dict[str, List[str]] = {
    "chest_xray": [
        "consolidation", "effusion", "pneumothorax", "cardiomegaly",
        "infiltrate", "opacity", "atelectasis", "bilateral", "lung",
        "mediastinum", "pleural", "trachea", "hilar", "nodule",
    ],
    "dermatology": [
        "lesion", "melanoma", "nevus", "erythema", "papule", "macule",
        "plaque", "ulcer", "vesicle", "dermis", "epidermis", "pigmentation",
        "border", "asymmetry", "skin",
    ],
    "ct_scan": [
        "density", "attenuation", "enhancement", "mass", "nodule",
        "lymph node", "calcification", "contrast", "axial", "coronal",
    ],
    "mri": [
        "signal", "T1", "T2", "FLAIR", "hyperintense", "hypointense",
        "enhancement", "lesion", "white matter", "cortex",
    ],
    "pathology": [
        "cells", "tissue", "stain", "neoplasm", "carcinoma", "mitosis",
        "necrosis", "inflammation", "biopsy", "histology",
    ],
    "default": [
        "findings", "diagnosis", "assessment", "normal", "abnormal",
        "recommend", "follow", "clinical",
    ],
}

# Section headers expected in a complete VLM report
_EXPECTED_SECTIONS = [
    "findings",
    "primary_diagnosis",
    "severity",
    "differential_diagnoses",
    "treatment",
]


# ─────────────────────────── Public API ───────────────────────────────────────

def compute_bleu(hypothesis: str, reference: str) -> Dict[str, float]:
    """
    Compute BLEU-1, BLEU-2, and BLEU-4 for a single hypothesis/reference pair.
    Returns scores in [0, 1].
    """
    sentence_bleu, SmoothingFunction = _nltk_bleu()
    import nltk

    hyp_tokens = nltk.word_tokenize(hypothesis.lower())
    ref_tokens  = nltk.word_tokenize(reference.lower())

    smoother = SmoothingFunction().method1

    scores: Dict[str, float] = {}
    for n, weights in [
        ("bleu1", (1, 0, 0, 0)),
        ("bleu2", (0.5, 0.5, 0, 0)),
        ("bleu4", (0.25, 0.25, 0.25, 0.25)),
    ]:
        try:
            scores[n] = sentence_bleu(
                [ref_tokens], hyp_tokens, weights=weights,
                smoothing_function=smoother,
            )
        except Exception:
            scores[n] = 0.0
    return scores


def compute_rouge(hypothesis: str, reference: str) -> Dict[str, float]:
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L F1 scores.
    Returns scores in [0, 1].
    """
    scorer = _rouge_scorer()
    if not hypothesis.strip() or not reference.strip():
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    result = scorer.score(reference, hypothesis)
    return {
        "rouge1": result["rouge1"].fmeasure,
        "rouge2": result["rouge2"].fmeasure,
        "rougeL": result["rougeL"].fmeasure,
    }


def section_completeness(vlm_report: Dict) -> Dict[str, float]:
    """
    Given a vlm_report dict (with keys: findings, primary_diagnosis, severity,
    differential_diagnoses, treatment), return:
      - per-section presence flags (0/1)
      - overall completeness score (fraction of non-empty sections)
    """
    result: Dict[str, float] = {}
    filled = 0
    for sec in _EXPECTED_SECTIONS:
        val = vlm_report.get(sec, "")
        present = 1.0 if (val and str(val).strip()) else 0.0
        result[f"has_{sec}"] = present
        filled += present
    result["completeness_score"] = filled / len(_EXPECTED_SECTIONS)
    return result


def report_word_count(vlm_report: Dict) -> int:
    """Total word count across all text sections of the report."""
    total = 0
    for sec in _EXPECTED_SECTIONS:
        val = vlm_report.get(sec, "")
        if val:
            total += len(str(val).split())
    return total


def keyword_hit_rate(vlm_report: Dict, modality: str) -> float:
    """
    Fraction of expected clinical keywords (for the given modality) that
    appear anywhere in the generated report text.
    """
    keywords = _CLINICAL_KEYWORDS.get(modality, _CLINICAL_KEYWORDS["default"])
    all_text = " ".join(
        str(vlm_report.get(sec, "")).lower()
        for sec in _EXPECTED_SECTIONS
    )
    hits = sum(1 for kw in keywords if kw.lower() in all_text)
    return hits / len(keywords) if keywords else 0.0


def compute_all_text_metrics(
    vlm_report: Dict,
    reference_text: Optional[str],
    modality: str,
) -> Dict[str, float]:
    """
    Convenience wrapper: compute all text quality metrics for one report.

    Args:
        vlm_report:      dict with keys findings/primary_diagnosis/severity/etc.
        reference_text:  ground-truth radiology report string (or None for no-ref metrics only)
        modality:        e.g. "chest_xray"

    Returns flat dict of all metric values.
    """
    metrics: Dict[str, float] = {}

    # Section completeness
    metrics.update(section_completeness(vlm_report))
    metrics["word_count"] = float(report_word_count(vlm_report))
    metrics["keyword_hit_rate"] = keyword_hit_rate(vlm_report, modality)

    # BLEU + ROUGE require a reference
    if reference_text and reference_text.strip():
        hypothesis = "\n".join(
            str(vlm_report.get(sec, ""))
            for sec in ["findings", "primary_diagnosis", "differential_diagnoses"]
        )
        metrics.update(compute_bleu(hypothesis, reference_text))
        metrics.update(compute_rouge(hypothesis, reference_text))
    else:
        # No reference available
        for k in ["bleu1", "bleu2", "bleu4", "rouge1", "rouge2", "rougeL"]:
            metrics[k] = float("nan")

    return metrics
