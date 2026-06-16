# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Embedding Model Evaluation Metrics
====================================
Top-k accuracy, macro F1, and cosine similarity statistics for evaluating
BiomedCLIP's symptom-to-disease classification performance.
"""

import logging
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────── Cosine similarity ────────────────────────────────

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    a = a.flatten().astype(np.float32)
    b = b.flatten().astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def pairwise_cosine(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity of `query` (shape [D]) against each row of
    `candidates` (shape [N, D]).  Returns array of shape [N].
    """
    q = query.flatten().astype(np.float32)
    c = candidates.astype(np.float32)
    norms = np.linalg.norm(c, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-9, norms)
    c_normed = c / norms
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return np.zeros(len(c))
    q_normed = q / q_norm
    return c_normed @ q_normed


# ─────────────────────────── Classification metrics ───────────────────────────

def topk_accuracy(
    predictions: List[List[str]],
    labels: List[str],
    k: int = 1,
) -> float:
    """
    Compute top-k accuracy.

    Args:
        predictions: list of ranked predicted disease labels per query
                     (most confident first)
        labels:      ground-truth disease label per query
        k:           top-k threshold

    Returns:
        fraction of queries where the correct label is in top-k predictions
    """
    if not labels:
        return 0.0
    correct = sum(
        1 for pred_list, true_label in zip(predictions, labels)
        if true_label.lower() in [p.lower() for p in pred_list[:k]]
    )
    return correct / len(labels)


def macro_f1(
    predictions: List[str],
    labels: List[str],
) -> float:
    """
    Compute macro-averaged F1 score (top-1 predictions vs ground truth).

    Args:
        predictions: predicted disease label per query (top-1)
        labels:      ground-truth disease label per query
    """
    from collections import defaultdict

    classes = list(set(labels))
    f1_scores = []

    for cls in classes:
        tp = sum(1 for p, l in zip(predictions, labels)
                 if p.lower() == cls.lower() and l.lower() == cls.lower())
        fp = sum(1 for p, l in zip(predictions, labels)
                 if p.lower() == cls.lower() and l.lower() != cls.lower())
        fn = sum(1 for p, l in zip(predictions, labels)
                 if p.lower() != cls.lower() and l.lower() == cls.lower())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        f1_scores.append(f1)

    return float(np.mean(f1_scores)) if f1_scores else 0.0


def cosine_similarity_stats(
    correct_sims: List[float],
    incorrect_sims: List[float],
) -> Dict[str, float]:
    """
    Summarise cosine similarity distributions for correct vs incorrect matches.

    Returns:
        mean_correct, mean_incorrect, gap (mean_correct - mean_incorrect)
    """
    def _safe_mean(lst):
        return float(np.mean(lst)) if lst else float("nan")

    mean_correct   = _safe_mean(correct_sims)
    mean_incorrect = _safe_mean(incorrect_sims)
    gap = (mean_correct - mean_incorrect) if (
        mean_correct == mean_correct and mean_incorrect == mean_incorrect
    ) else float("nan")

    return {
        "mean_cosine_correct":   mean_correct,
        "mean_cosine_incorrect": mean_incorrect,
        "cosine_gap":            gap,
    }


def compute_all_embedding_metrics(
    ranked_predictions: List[List[str]],
    labels: List[str],
    correct_sims: List[float],
    incorrect_sims: List[float],
) -> Dict[str, float]:
    """
    Convenience wrapper: compute all embedding quality metrics.

    Args:
        ranked_predictions: per-query ranked disease list (top-1 first)
        labels:             ground-truth disease per query
        correct_sims:       cosine similarities for correct (top-1) matches
        incorrect_sims:     cosine similarities for all incorrect predictions

    Returns flat dict of all metric values.
    """
    top1_preds = [p[0] if p else "" for p in ranked_predictions]
    metrics: Dict[str, float] = {
        "top1_accuracy": topk_accuracy(ranked_predictions, labels, k=1),
        "top3_accuracy": topk_accuracy(ranked_predictions, labels, k=3),
        "macro_f1":      macro_f1(top1_preds, labels),
    }
    metrics.update(cosine_similarity_stats(correct_sims, incorrect_sims))
    return metrics
