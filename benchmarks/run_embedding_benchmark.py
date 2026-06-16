#!/usr/bin/env python3
# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
BiomedCLIP Embedding Benchmark Script
=======================================
Evaluates BiomedCLIP's symptom-to-disease classification accuracy and
system performance, writing results to CSV.

Usage::

    cd /home/intel/Project/medical-diagnostic-system
    source .venv/bin/activate

    # Quick run (50 queries, built-in data)
    python -m benchmarks.run_embedding_benchmark --n-queries 50

    # Full run with Kaggle CSV
    KAGGLE_SYMPTOM_CSV=/data/symptom_disease.csv \\
    python -m benchmarks.run_embedding_benchmark --n-queries 200
"""

import argparse
import csv
import gc
import logging
import sys
from pathlib import Path
from typing import Dict, List

_REPO = Path(__file__).parent.parent
sys.path.insert(0, str(_REPO))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────── Core logic ───────────────────────────────────────

def run_embedding_benchmark(n_queries: int = 100) -> tuple:
    """
    Run the BiomedCLIP embedding benchmark.

    Returns (system_row: dict, per_query_rows: List[dict]).
    """
    from benchmarks.metrics.system_perf import (
        model_load_timer, current_memory_mb, latency_stats, LatencyTimer,
    )
    from benchmarks.metrics.embedding_eval import (
        pairwise_cosine, compute_all_embedding_metrics,
    )
    import benchmarks.data_loaders.kaggle_symptom as symptom_loader
    from app.symptom_analyzer import _DISEASE_PROMPTS, _BiomedCLIPEncoder

    import numpy as np

    logger.info("=" * 60)
    logger.info("Benchmarking: BiomedCLIP  (n_queries=%d)", n_queries)
    logger.info("=" * 60)

    # ── Load model ────────────────────────────────────────────────────────────
    mem_before = current_memory_mb()
    with model_load_timer() as load_t:
        encoder = _BiomedCLIPEncoder.get()

    if encoder is None:
        raise RuntimeError("BiomedCLIP failed to load. Check HF_TOKEN and network.")

    load_time_sec = load_t.elapsed_sec
    model_ram_mb  = max(0.0, current_memory_mb() - mem_before)
    logger.info("BiomedCLIP loaded in %.1f s  (+%.0f MB RAM)", load_time_sec, model_ram_mb)

    # ── Pre-encode all disease descriptions ──────────────────────────────────
    disease_labels  = [label for label, _ in _DISEASE_PROMPTS]
    disease_texts   = [text  for _, text  in _DISEASE_PROMPTS]

    logger.info("Encoding %d disease description prompts…", len(disease_labels))
    disease_embeddings = encoder.encode(disease_texts)   # shape [N_diseases, D]

    # ── Load symptom queries ──────────────────────────────────────────────────
    samples = symptom_loader.load_samples(n=n_queries)
    logger.info("Loaded %d symptom queries.", len(samples))

    # ── Run queries ───────────────────────────────────────────────────────────
    latencies_ms:      List[float] = []
    ranked_preds:      List[List[str]] = []
    true_labels:       List[str] = []
    correct_sims:      List[float] = []
    incorrect_sims:    List[float] = []
    per_query_rows:    List[Dict] = []

    for i, sample in enumerate(samples):
        query_text = f"patient presenting with {sample.symptoms}"

        timer = LatencyTimer()
        with timer:
            query_emb = encoder.encode([query_text])   # shape [1, D]

        latencies_ms.append(timer.elapsed_ms)

        sims = pairwise_cosine(query_emb[0], disease_embeddings)
        ranked_indices = np.argsort(sims)[::-1]
        ranked_diseases = [disease_labels[j] for j in ranked_indices]
        top1_disease = ranked_diseases[0]
        top1_sim     = float(sims[ranked_indices[0]])

        ranked_preds.append(ranked_diseases)
        true_labels.append(sample.disease)

        # Cosine stats
        # Check if true label appears in disease_labels
        true_lower = sample.disease.lower()
        matched_idx = next(
            (j for j, d in enumerate(disease_labels) if d.lower() == true_lower),
            None,
        )
        if matched_idx is not None:
            correct_sims.append(float(sims[matched_idx]))
            for j in ranked_indices:
                if j != matched_idx:
                    incorrect_sims.append(float(sims[j]))
                    break
        else:
            # True label not in disease_labels (out-of-vocabulary)
            pass

        is_top1 = top1_disease.lower() == true_lower
        is_top3 = true_lower in [d.lower() for d in ranked_diseases[:3]]

        per_query_rows.append({
            "model_key":       "biomedclip",
            "query_symptoms":  sample.symptoms[:120],
            "true_disease":    sample.disease,
            "pred_top1":       top1_disease,
            "pred_top2":       ranked_diseases[1] if len(ranked_diseases) > 1 else "",
            "pred_top3":       ranked_diseases[2] if len(ranked_diseases) > 2 else "",
            "top1_correct":    int(is_top1),
            "top3_correct":    int(is_top3),
            "top1_similarity": round(top1_sim, 4),
            "latency_ms":      round(timer.elapsed_ms, 2),
            "source":          sample.source,
        })

        if (i + 1) % 20 == 0:
            logger.info("  [%d/%d] top1_acc so far: %.1f%%",
                        i + 1, len(samples),
                        100 * sum(r["top1_correct"] for r in per_query_rows) / (i + 1))

    # ── Aggregate ─────────────────────────────────────────────────────────────
    lat_stats = latency_stats(latencies_ms)

    import statistics
    throughput_qps = (
        1000.0 / statistics.mean(latencies_ms)
        if latencies_ms else 0.0
    )

    quality = compute_all_embedding_metrics(
        ranked_preds, true_labels, correct_sims, incorrect_sims,
    )

    sys_row = {
        "model_key":          "biomedclip",
        "model_id":           "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        "n_queries":          len(samples),
        "n_disease_classes":  len(disease_labels),
        "load_time_sec":      round(load_time_sec, 2),
        "model_ram_mb":       round(model_ram_mb, 1),
        **{k: round(v, 2) for k, v in lat_stats.items()},
        "throughput_qps":     round(throughput_qps, 2),
        **{k: round(v, 4) for k, v in quality.items()},
    }

    logger.info(
        "Results: top1=%.1f%% top3=%.1f%% F1=%.4f | "
        "latency=%.1f ms (p95=%.1f ms) | throughput=%.1f q/s",
        sys_row["top1_accuracy"] * 100,
        sys_row["top3_accuracy"] * 100,
        sys_row["macro_f1"],
        sys_row["mean_ms"], sys_row["p95_ms"],
        sys_row["throughput_qps"],
    )

    return sys_row, per_query_rows


# ─────────────────────────── CSV writers ─────────────────────────────────────

def write_csv(rows: List[Dict], out_path: Path) -> None:
    if not rows:
        return
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    logger.info("CSV → %s", out_path)


# ─────────────────────────── Main ─────────────────────────────────────────────

def main(args):
    from benchmarks.config import RESULTS_DIR

    sys_row, per_query_rows = run_embedding_benchmark(n_queries=args.n_queries)

    write_csv([sys_row],      RESULTS_DIR / "embedding_system_perf.csv")
    write_csv(per_query_rows, RESULTS_DIR / "embedding_accuracy.csv")

    logger.info("\nDone. Results saved to: %s", RESULTS_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BiomedCLIP embedding benchmark")
    parser.add_argument("--n-queries", type=int, default=100,
                        help="Number of symptom queries to evaluate (default: 100)")
    args = parser.parse_args()
    main(args)
