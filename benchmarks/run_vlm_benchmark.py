#!/usr/bin/env python3
# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
VLM Benchmark Script
=====================
Evaluates all three VLM models on medical images and writes results to CSV files.

Usage::

    cd /home/intel/Project/medical-diagnostic-system
    source .venv/bin/activate

    # Quick run (5 images, synthetic data)
    python -m benchmarks.run_vlm_benchmark --n-images 5

    # Full run with real datasets
    MIMIC_CXR_DIR=/data/mimic-cxr ISIC_DIR=/data/isic \\
    python -m benchmarks.run_vlm_benchmark --n-images 20

    # Benchmark only MedGemma
    python -m benchmarks.run_vlm_benchmark --models medgemma --n-images 10
"""

import argparse
import csv
import gc
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

# Ensure repo root is on path
_REPO = Path(__file__).parent.parent
sys.path.insert(0, str(_REPO))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────── Helpers ──────────────────────────────────────────

def _save_image_tmp(image) -> str:
    """Save a PIL Image to a temp file; caller is responsible for cleanup."""
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    image.save(tmp.name, format="JPEG")
    return tmp.name


def _run_one(
    analyze_fn,
    image_path: str,
    modality: str,
    clinical_notes: str = "",
) -> tuple:
    """
    Run a single VLM inference call and return (vlm_report, elapsed_ms).
    Returns (None, elapsed_ms) on error.
    """
    from benchmarks.metrics.system_perf import LatencyTimer

    timer = LatencyTimer()
    with timer:
        try:
            result = analyze_fn(
                image_path=image_path,
                modality=modality,
                clinical_notes=clinical_notes or None,
            )
        except Exception as exc:
            logger.error("Inference error: %s", exc)
            result = None

    return result, timer.elapsed_ms


def _report_to_dict(vlm_report) -> Dict:
    """Convert a VLMReport (or None) to a plain dict."""
    if vlm_report is None:
        return {
            "findings": "",
            "primary_diagnosis": "",
            "severity": "",
            "differential_diagnoses": "",
            "treatment": "",
            "raw": "",
            "model_id": "",
        }
    return {
        "findings":               vlm_report.findings or "",
        "primary_diagnosis":      vlm_report.primary_diagnosis or "",
        "severity":               vlm_report.severity or "",
        "differential_diagnoses": vlm_report.differential_diagnoses or "",
        "treatment":              vlm_report.treatment or "",
        "raw":                    vlm_report.raw or "",
        "model_id":               vlm_report.model_id or "",
    }


# ─────────────────────────── Per-model runner ────────────────────────────────

def benchmark_model(
    model_key: str,
    samples,
    warmup_runs: int = 1,
) -> Dict:
    """
    Benchmark a single VLM model.

    Returns a dict with system + quality metrics aggregated across all samples.
    """
    from benchmarks.metrics.system_perf import (
        latency_stats, model_load_timer, current_memory_mb,
        tokens_per_second, estimate_output_tokens,
    )
    from benchmarks.metrics.text_quality import compute_all_text_metrics

    logger.info("=" * 60)
    logger.info("Benchmarking: %s  (%d samples, %d warm-up)", model_key, len(samples), warmup_runs)
    logger.info("=" * 60)

    # ── Load model ────────────────────────────────────────────────────────────
    mem_before_load = current_memory_mb()

    with model_load_timer() as load_t:
        analyze_fn = _get_analyze_fn(model_key)

    load_time_sec = load_t.elapsed_sec
    mem_after_load = current_memory_mb()
    model_ram_mb   = max(0.0, mem_after_load - mem_before_load)

    logger.info("Model loaded in %.1f s  (+%.0f MB RAM)", load_time_sec, model_ram_mb)

    # ── Warm-up runs ─────────────────────────────────────────────────────────
    if samples and warmup_runs > 0:
        logger.info("Running %d warm-up inference(s)…", warmup_runs)
        for s in samples[:warmup_runs]:
            tmp = _save_image_tmp(s.image)
            try:
                _run_one(analyze_fn, tmp, s.modality)
            finally:
                os.unlink(tmp)

    # ── Measured runs ─────────────────────────────────────────────────────────
    latencies_ms: List[float] = []
    tps_list:     List[float] = []
    quality_rows: List[Dict]  = []

    for i, sample in enumerate(samples):
        logger.info("  [%d/%d] %s — %s", i + 1, len(samples),
                    getattr(sample, "label", None) or getattr(sample, "diagnosis", "?"),
                    sample.modality)
        tmp = _save_image_tmp(sample.image)
        try:
            report_raw, elapsed_ms = _run_one(analyze_fn, tmp, sample.modality)
        finally:
            os.unlink(tmp)

        report_dict = _report_to_dict(report_raw)
        latencies_ms.append(elapsed_ms)

        # Throughput
        n_toks = estimate_output_tokens(report_dict.get("raw", ""))
        tps_list.append(tokens_per_second(n_toks, elapsed_ms))

        # Text quality
        ref = getattr(sample, "reference_report", "") or ""
        quality = compute_all_text_metrics(report_dict, ref or None, sample.modality)
        quality["latency_ms"]   = elapsed_ms
        quality["tokens_per_s"] = tps_list[-1]
        quality["label"]        = getattr(sample, "label", "") or getattr(sample, "diagnosis", "")
        quality["modality"]     = sample.modality
        quality["model_key"]    = model_key
        quality["model_id"]     = report_dict.get("model_id", model_key)
        quality_rows.append(quality)

    # ── Aggregate ─────────────────────────────────────────────────────────────
    lat_stats = latency_stats(latencies_ms)

    import statistics
    avg_tps = statistics.mean(tps_list) if tps_list else 0.0

    # Average quality metrics (ignore NaN)
    import math
    def _avg(key):
        vals = [r[key] for r in quality_rows if not math.isnan(r.get(key, float("nan")))]
        return sum(vals) / len(vals) if vals else float("nan")

    result = {
        "model_key":             model_key,
        "n_samples":             len(samples),
        "load_time_sec":         round(load_time_sec, 2),
        "model_ram_mb":          round(model_ram_mb, 1),
        **{k: round(v, 1) for k, v in lat_stats.items()},
        "avg_tokens_per_s":      round(avg_tps, 2),
        # Quality averages
        "avg_completeness":      round(_avg("completeness_score"), 4),
        "avg_word_count":        round(_avg("word_count"), 1),
        "avg_keyword_hit_rate":  round(_avg("keyword_hit_rate"), 4),
        "avg_bleu1":             round(_avg("bleu1"), 4),
        "avg_bleu2":             round(_avg("bleu2"), 4),
        "avg_bleu4":             round(_avg("bleu4"), 4),
        "avg_rouge1":            round(_avg("rouge1"), 4),
        "avg_rouge2":            round(_avg("rouge2"), 4),
        "avg_rougeL":            round(_avg("rougeL"), 4),
    }

    logger.info(
        "Results: latency=%.0f ms (p95=%.0f ms) | completeness=%.2f | rouge-L=%.4f",
        result["mean_ms"], result["p95_ms"],
        result["avg_completeness"], result["avg_rougeL"],
    )

    return result, quality_rows


def _get_analyze_fn(model_key: str):
    """Return the analyze function for the given model key."""
    if model_key == "llava-med":
        from app.vlm_analyzer import analyze_with_llava_med
        return analyze_with_llava_med
    elif model_key == "medgemma":
        from app.vlm_analyzer import analyze_with_medgemma
        return analyze_with_medgemma
    elif model_key == "med-flamingo":
        from app.vlm_analyzer import analyze_with_med_flamingo
        return analyze_with_med_flamingo
    else:
        raise ValueError(f"Unknown model key: {model_key!r}")


# ─────────────────────────── CSV writers ─────────────────────────────────────

def write_system_perf_csv(rows: List[Dict], out_path: Path) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    logger.info("System perf CSV → %s", out_path)


def write_quality_csv(rows: List[Dict], out_path: Path) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    logger.info("Quality CSV → %s", out_path)


# ─────────────────────────── Main ─────────────────────────────────────────────

def main(args):
    from benchmarks.config import RESULTS_DIR, WARMUP_RUNS
    import benchmarks.data_loaders.mimic_cxr as mimic_loader
    import benchmarks.data_loaders.isic as isic_loader

    n_images  = args.n_images
    models    = args.models or ["llava-med", "medgemma", "med-flamingo"]

    # Load samples
    logger.info("Loading dataset samples (n=%d)…", n_images)
    cxr_n  = max(1, n_images // 2)
    derm_n = n_images - cxr_n

    cxr_samples  = mimic_loader.load_samples(n=cxr_n)
    derm_samples = isic_loader.load_samples(n=derm_n)
    all_samples  = cxr_samples + derm_samples
    logger.info("Total samples: %d (CXR: %d, Derm: %d)", len(all_samples), len(cxr_samples), len(derm_samples))

    sys_rows:     List[Dict] = []
    quality_rows: List[Dict] = []

    for model_key in models:
        logger.info("\n>>> Starting model: %s", model_key)
        try:
            sys_result, q_rows = benchmark_model(
                model_key=model_key,
                samples=all_samples,
                warmup_runs=WARMUP_RUNS,
            )
            sys_rows.append(sys_result)
            quality_rows.extend(q_rows)
        except Exception as exc:
            logger.error("Benchmark failed for %s: %s", model_key, exc, exc_info=True)
            sys_rows.append({
                "model_key": model_key,
                "error": str(exc),
            })
        finally:
            # Free model memory before loading the next
            gc.collect()

    # Write CSVs
    write_system_perf_csv(sys_rows,     RESULTS_DIR / "vlm_system_perf.csv")
    write_quality_csv(quality_rows,      RESULTS_DIR / "vlm_text_quality.csv")

    logger.info("\nDone. Results saved to: %s", RESULTS_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VLM performance benchmarking")
    parser.add_argument("--n-images", type=int, default=10,
                        help="Number of images per model (default: 10)")
    parser.add_argument("--models", nargs="+",
                        choices=["llava-med", "medgemma", "med-flamingo"],
                        help="Which models to benchmark (default: all)")
    args = parser.parse_args()
    main(args)
