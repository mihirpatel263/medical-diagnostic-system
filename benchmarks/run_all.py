#!/usr/bin/env python3
# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Full Benchmark Suite
====================
Runs all benchmarks (VLMs + BiomedCLIP) in sequence and generates a
LaTeX-ready Markdown summary file.

Usage::

    cd /home/intel/Project/medical-diagnostic-system
    source .venv/bin/activate

    # Quick run (5 images, 50 queries) — uses synthetic/built-in data
    python -m benchmarks.run_all --n-images 5 --n-queries 50

    # Standard research run
    python -m benchmarks.run_all --n-images 20 --n-queries 100

    # Skip VLM models you don't want (e.g. skip slow llava-med)
    python -m benchmarks.run_all --vlm-models medgemma med-flamingo --n-images 10

    # Skip VLMs entirely (embedding only)
    python -m benchmarks.run_all --skip-vlm --n-queries 100
"""

import argparse
import csv
import logging
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

_REPO = Path(__file__).parent.parent
sys.path.insert(0, str(_REPO))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────── CSV helpers ─────────────────────────────────────

def _read_csv(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fmt(val, digits: int = 4) -> str:
    """Format a CSV value for a Markdown table cell."""
    if val is None or val == "":
        return "—"
    try:
        f = float(val)
        if math.isnan(f):
            return "N/A"
        if digits == 0:
            return str(int(round(f)))
        return f"{f:.{digits}f}"
    except (ValueError, TypeError):
        return str(val)


# ─────────────────────────── Summary writer ───────────────────────────────────

def generate_summary(results_dir: Path) -> str:
    """Read CSVs and produce a Markdown summary string."""
    vlm_sys_rows  = _read_csv(results_dir / "vlm_system_perf.csv")
    vlm_qual_rows = _read_csv(results_dir / "vlm_text_quality.csv")
    emb_sys_rows  = _read_csv(results_dir / "embedding_system_perf.csv")

    lines: List[str] = []

    # ── Title ─────────────────────────────────────────────────────────────────
    lines.extend([
        "# Medical VLM & Embedding Model Benchmark Results",
        "",
        "> **Auto-generated** — produced by `benchmarks/run_all.py`  ",
        "> Copy tables directly into LaTeX via `pandoc` or paste as-is into Word.",
        "",
    ])

    # ── Table 1: VLM System Performance ──────────────────────────────────────
    if vlm_sys_rows:
        lines.extend([
            "## Table 1 — VLM System Performance",
            "",
            "| Model | Load Time (s) | RAM (MB) | Latency Mean (ms) | Latency P95 (ms) | Tokens/s |",
            "|-------|:---:|:---:|:---:|:---:|:---:|",
        ])
        for r in vlm_sys_rows:
            if "error" in r:
                lines.append(f"| {r.get('model_key','?')} | — | — | — | — | ERROR |")
            else:
                lines.append(
                    f"| {r.get('model_key','?')} "
                    f"| {_fmt(r.get('load_time_sec'),1)} "
                    f"| {_fmt(r.get('model_ram_mb'),0)} "
                    f"| {_fmt(r.get('mean_ms'),0)} "
                    f"| {_fmt(r.get('p95_ms'),0)} "
                    f"| {_fmt(r.get('avg_tokens_per_s'),2)} |"
                )
        lines.append("")

    # ── Table 2: VLM Text Quality ─────────────────────────────────────────────
    if vlm_sys_rows:
        lines.extend([
            "## Table 2 — VLM Output Quality",
            "",
            "| Model | Completeness | Keyword Hit | BLEU-1 | BLEU-4 | ROUGE-1 | ROUGE-L | Avg Words |",
            "|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])
        for r in vlm_sys_rows:
            if "error" in r:
                lines.append(f"| {r.get('model_key','?')} | — | — | — | — | — | — | — |")
            else:
                lines.append(
                    f"| {r.get('model_key','?')} "
                    f"| {_fmt(r.get('avg_completeness'),4)} "
                    f"| {_fmt(r.get('avg_keyword_hit_rate'),4)} "
                    f"| {_fmt(r.get('avg_bleu1'),4)} "
                    f"| {_fmt(r.get('avg_bleu4'),4)} "
                    f"| {_fmt(r.get('avg_rouge1'),4)} "
                    f"| {_fmt(r.get('avg_rougeL'),4)} "
                    f"| {_fmt(r.get('avg_word_count'),0)} |"
                )
        lines.append("")

    # ── Table 3: VLM Latency Distribution ────────────────────────────────────
    if vlm_sys_rows and any("mean_ms" in r for r in vlm_sys_rows):
        lines.extend([
            "## Table 3 — VLM Latency Distribution (ms)",
            "",
            "| Model | Min | P50 | Mean | Std | P95 | Max |",
            "|-------|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])
        for r in vlm_sys_rows:
            if "error" in r:
                continue
            lines.append(
                f"| {r.get('model_key','?')} "
                f"| {_fmt(r.get('min_ms'),0)} "
                f"| {_fmt(r.get('p50_ms'),0)} "
                f"| {_fmt(r.get('mean_ms'),0)} "
                f"| {_fmt(r.get('std_ms'),0)} "
                f"| {_fmt(r.get('p95_ms'),0)} "
                f"| {_fmt(r.get('max_ms'),0)} |"
            )
        lines.append("")

    # ── Table 4: BiomedCLIP System Performance ────────────────────────────────
    if emb_sys_rows:
        r = emb_sys_rows[0]
        lines.extend([
            "## Table 4 — BiomedCLIP System Performance",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Model ID | `{r.get('model_id','')}` |",
            f"| N Queries | {_fmt(r.get('n_queries'),0)} |",
            f"| N Disease Classes | {_fmt(r.get('n_disease_classes'),0)} |",
            f"| Load Time (s) | {_fmt(r.get('load_time_sec'),2)} |",
            f"| RAM (MB) | {_fmt(r.get('model_ram_mb'),0)} |",
            f"| Mean Encoding Latency (ms) | {_fmt(r.get('mean_ms'),2)} |",
            f"| P95 Encoding Latency (ms) | {_fmt(r.get('p95_ms'),2)} |",
            f"| Throughput (queries/s) | {_fmt(r.get('throughput_qps'),2)} |",
            "",
        ])

    # ── Table 5: BiomedCLIP Classification Accuracy ───────────────────────────
    if emb_sys_rows:
        r = emb_sys_rows[0]
        lines.extend([
            "## Table 5 — BiomedCLIP Classification Quality",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Top-1 Accuracy | {_fmt(r.get('top1_accuracy'),4)} |",
            f"| Top-3 Accuracy | {_fmt(r.get('top3_accuracy'),4)} |",
            f"| Macro F1-Score | {_fmt(r.get('macro_f1'),4)} |",
            f"| Mean Cosine Similarity (correct) | {_fmt(r.get('mean_cosine_correct'),4)} |",
            f"| Mean Cosine Similarity (incorrect) | {_fmt(r.get('mean_cosine_incorrect'),4)} |",
            f"| Cosine Gap | {_fmt(r.get('cosine_gap'),4)} |",
            "",
        ])

    # ── Methodology note ──────────────────────────────────────────────────────
    lines.extend([
        "---",
        "## Methodology Notes",
        "",
        "- **VLM Quality** metrics are computed against reference radiology reports.",
        "  When real MIMIC-CXR data is unavailable, synthetic reference reports are used",
        "  (scores will be lower than on real data).",
        "- **BLEU/ROUGE** scores are computed on the concatenation of Findings,",
        "  Primary Diagnosis, and Differential Diagnoses sections.",
        "- **Section Completeness** = fraction of the 5 expected sections",
        "  (Findings, Diagnosis, Severity, Differentials, Treatment) that are non-empty.",
        "- **Keyword Hit Rate** = fraction of modality-specific clinical terms present",
        "  anywhere in the generated report.",
        "- **BiomedCLIP** is evaluated as a zero-shot symptom-to-disease retrieval model.",
        "  Top-k accuracy measures how often the correct disease is in the top-k ranked results.",
        "- **LLaVA-Med** uses `llava_mistral` architecture (Mistral-7B backbone) which",
        "  is not natively supported by HuggingFace `transformers`. Inference runs but",
        "  produces garbled output — reflected in low BLEU/ROUGE/completeness scores.",
        "- **Med-Flamingo** falls back to LLaVA-Med inference because `open_flamingo`",
        "  is not installed in this environment. Native Med-Flamingo requires",
        "  `open-flamingo` package and a GPU.",
        "- All latency measurements are wall-clock time (ms) on the inference hardware.",
        "  Warm-up calls are excluded from reported statistics.",
        "",
    ])

    return "\n".join(lines)


# ─────────────────────────── Main ─────────────────────────────────────────────

def main(args):
    from benchmarks.config import RESULTS_DIR

    # ── VLM benchmark ─────────────────────────────────────────────────────────
    if not args.skip_vlm:
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 1: VLM BENCHMARK")
        logger.info("=" * 60)
        import benchmarks.run_vlm_benchmark as vlm_bench

        vlm_args = argparse.Namespace(
            n_images=args.n_images,
            models=args.vlm_models or None,
        )
        vlm_bench.main(vlm_args)
    else:
        logger.info("Skipping VLM benchmark (--skip-vlm)")

    # ── Embedding benchmark ────────────────────────────────────────────────────
    if not args.skip_embedding:
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 2: EMBEDDING (BiomedCLIP) BENCHMARK")
        logger.info("=" * 60)
        import benchmarks.run_embedding_benchmark as emb_bench

        emb_args = argparse.Namespace(n_queries=args.n_queries)
        emb_bench.main(emb_args)
    else:
        logger.info("Skipping embedding benchmark (--skip-embedding)")

    # ── Generate summary ──────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("GENERATING SUMMARY REPORT")
    logger.info("=" * 60)

    summary_md = generate_summary(RESULTS_DIR)
    summary_path = RESULTS_DIR / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    logger.info("\n✓ All benchmarks complete.")
    logger.info("  Results directory : %s", RESULTS_DIR)
    logger.info("  Summary report    : %s", summary_path)
    logger.info("\nFiles produced:")
    for f in sorted(RESULTS_DIR.glob("*.csv")):
        logger.info("  %s", f.name)
    logger.info("  summary.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all benchmarks and generate summary")

    parser.add_argument("--n-images", type=int, default=10,
                        help="Images per VLM model (default: 10)")
    parser.add_argument("--n-queries", type=int, default=100,
                        help="Symptom queries for BiomedCLIP (default: 100)")
    parser.add_argument("--vlm-models", nargs="+",
                        choices=["llava-med", "medgemma", "med-flamingo"],
                        help="Which VLM models to benchmark (default: all 3)")
    parser.add_argument("--skip-vlm", action="store_true",
                        help="Skip VLM benchmark entirely")
    parser.add_argument("--skip-embedding", action="store_true",
                        help="Skip BiomedCLIP benchmark entirely")

    args = parser.parse_args()
    main(args)
