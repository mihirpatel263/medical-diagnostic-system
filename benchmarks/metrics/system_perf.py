# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
System Performance Metrics
===========================
Latency timing, peak memory profiling, and throughput measurement
for benchmarking model inference.
"""

import gc
import time
import logging
from contextlib import contextmanager
from typing import Dict, List, Optional

import psutil

logger = logging.getLogger(__name__)

_process = psutil.Process()


# ─────────────────────────── Memory ───────────────────────────────────────────

def current_memory_mb() -> float:
    """Current RSS memory of this process in MB."""
    return _process.memory_info().rss / (1024 ** 2)


def peak_memory_mb(func, *args, **kwargs):
    """
    Call `func(*args, **kwargs)`, polling RSS every 10 ms.
    Returns (result, peak_mb).
    """
    import threading

    peak = [current_memory_mb()]
    stop_event = threading.Event()

    def _poll():
        while not stop_event.is_set():
            peak[0] = max(peak[0], current_memory_mb())
            time.sleep(0.01)

    t = threading.Thread(target=_poll, daemon=True)
    t.start()
    try:
        result = func(*args, **kwargs)
    finally:
        stop_event.set()
        t.join(timeout=1.0)

    return result, peak[0]


# ─────────────────────────── Latency ──────────────────────────────────────────

class LatencyTimer:
    """
    Context manager that records wall-clock elapsed time in milliseconds.

    Usage::

        timer = LatencyTimer()
        with timer:
            result = model.generate(...)
        print(timer.elapsed_ms)
    """

    def __init__(self):
        self.elapsed_ms: float = 0.0
        self._start: float = 0.0

    def __enter__(self):
        gc.collect()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


def latency_stats(measurements_ms: List[float]) -> Dict[str, float]:
    """
    Compute summary statistics for a list of latency measurements (ms).

    Returns:
        mean_ms, std_ms, min_ms, max_ms, p50_ms, p95_ms
    """
    if not measurements_ms:
        return {k: float("nan") for k in
                ["mean_ms", "std_ms", "min_ms", "max_ms", "p50_ms", "p95_ms"]}

    import statistics
    sorted_ms = sorted(measurements_ms)
    n = len(sorted_ms)

    def _percentile(p: float) -> float:
        idx = int(p / 100 * n)
        return sorted_ms[min(idx, n - 1)]

    mean = statistics.mean(sorted_ms)
    std  = statistics.stdev(sorted_ms) if n > 1 else 0.0

    return {
        "mean_ms": mean,
        "std_ms":  std,
        "min_ms":  sorted_ms[0],
        "max_ms":  sorted_ms[-1],
        "p50_ms":  _percentile(50),
        "p95_ms":  _percentile(95),
    }


# ─────────────────────────── Throughput ───────────────────────────────────────

def tokens_per_second(n_tokens: int, elapsed_ms: float) -> float:
    """
    Compute token generation throughput.

    Args:
        n_tokens:   number of newly generated tokens
        elapsed_ms: inference wall time in milliseconds

    Returns:
        tokens/second  (0.0 if elapsed_ms <= 0)
    """
    if elapsed_ms <= 0:
        return 0.0
    return n_tokens / (elapsed_ms / 1000.0)


def estimate_output_tokens(text: str) -> int:
    """
    Rough token count estimate from output text (≈ words * 1.3).
    Used when the exact token count is not returned by the model.
    """
    return max(1, int(len(text.split()) * 1.3))


# ─────────────────────────── Model load timer ─────────────────────────────────

@contextmanager
def model_load_timer():
    """
    Context manager to time model loading.

    Usage::

        with model_load_timer() as t:
            model = load_model(...)
        print(t.elapsed_sec)
    """
    class _Timer:
        elapsed_sec: float = 0.0

    timer = _Timer()
    start = time.perf_counter()
    try:
        yield timer
    finally:
        timer.elapsed_sec = time.perf_counter() - start
