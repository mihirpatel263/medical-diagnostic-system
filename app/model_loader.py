# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Background Model Loader
=======================
Tracks and drives the download + memory-loading of all four ML models
used by the medical diagnostic system:

  • llava-med       (microsoft/llava-med-v1.5-mistral-7b)
  • medgemma        (google/medgemma-4b-it)
  • med-flamingo    (med-flamingo/med-flamingo)
  • biomedclip      (microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)

API
---
  trigger_load(model_key)  → start a background thread if not already running
  get_status(model_key)    → {"state": str, "message": str}
  all_statuses()           → {model_key: {"state": str, "message": str}, ...}

ModelState values (also the "state" string in status dicts):
  idle          Model has never been requested.
  downloading   Fetching weights from HuggingFace Hub.
  loading       Weights on disk; instantiating model in memory.
  ready         Model is loaded and ready for inference.
  error         Loading failed (message contains the reason).
"""

import enum
import threading
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class ModelState(str, enum.Enum):
    IDLE        = "idle"
    DOWNLOADING = "downloading"
    LOADING     = "loading"
    READY       = "ready"
    ERROR       = "error"


# All known model keys
ALL_MODELS = ["llava-med", "medgemma", "med-flamingo", "biomedclip"]

_status: Dict[str, dict] = {
    m: {"state": ModelState.IDLE, "message": "Not started yet."} for m in ALL_MODELS
}
_lock = threading.Lock()
_threads: Dict[str, Optional[threading.Thread]] = {m: None for m in ALL_MODELS}


# ──────────────────────── Internal state helpers ──────────────────────────────

def _set_state(model_key: str, state: ModelState, message: str = "") -> None:
    with _lock:
        _status[model_key] = {"state": state, "message": message}
    logger.info("[model_loader] %-14s → %-12s  %s", model_key, state.value, message)


# ──────────────────────── Public API ──────────────────────────────────────────

def get_status(model_key: str) -> dict:
    """Return current status dict for *model_key*."""
    with _lock:
        return dict(_status.get(model_key, {"state": ModelState.ERROR, "message": "Unknown model key."}))


def all_statuses() -> dict:
    """Return a snapshot of all model statuses."""
    with _lock:
        return {k: dict(v) for k, v in _status.items()}


def trigger_load(model_key: str) -> bool:
    """
    Ensure the model is being loaded.

    * If the model is already READY, DOWNLOADING or LOADING → no-op, returns False.
    * If IDLE or ERROR → start a background daemon thread, returns True.

    Special shortcut: medgemma (when Med-Gemma not natively loaded) and
    med-flamingo both fall back to LLaVA-Med for inference.  If LLaVA-Med is
    already READY we mark them READY immediately without spinning up a thread.
    """
    if model_key not in ALL_MODELS:
        logger.warning("[model_loader] Unknown model key: %s", model_key)
        return False

    with _lock:
        current_state = _status[model_key]["state"]
        if current_state in (ModelState.READY, ModelState.DOWNLOADING, ModelState.LOADING):
            return False

        # Shortcut: if this model delegates to llava-med and llava-med is ready,
        # mark it as ready immediately.
        if model_key in ("medgemma", "med-flamingo"):
            llm_state = _status.get("llava-med", {}).get("state")
            if llm_state == ModelState.READY:
                _status[model_key] = {
                    "state": ModelState.READY,
                    "message": "Ready (via LLaVA-Med backend).",
                }
                logger.info(
                    "[model_loader] '%s' marked READY immediately (LLaVA-Med already loaded).",
                    model_key,
                )
                return False

        # Mark downloading immediately inside the lock to prevent double-triggers
        _status[model_key] = {"state": ModelState.DOWNLOADING, "message": "Queued for background loading…"}

    t = threading.Thread(
        target=_load_worker,
        args=(model_key,),
        daemon=True,
        name=f"model-loader-{model_key}",
    )
    with _lock:
        _threads[model_key] = t
    t.start()
    logger.info("[model_loader] Background thread started for '%s'", model_key)
    return True


# ──────────────────────── Per-model worker ────────────────────────────────────

def _load_worker(model_key: str) -> None:
    """Background thread: download then load the requested model."""
    try:
        if model_key == "biomedclip":
            _load_biomedclip()
        elif model_key == "llava-med":
            _load_llava_med()
        elif model_key == "medgemma":
            _load_medgemma()
        elif model_key == "med-flamingo":
            _load_med_flamingo()
        else:
            raise ValueError(f"Unrecognised model key: {model_key!r}")

        _set_state(model_key, ModelState.READY, "Model loaded and ready.")

    except Exception as exc:
        logger.exception("[model_loader] Error loading '%s': %s", model_key, exc)
        _set_state(model_key, ModelState.ERROR, str(exc)[:300])


# ──────────────────────── Model-specific loaders ──────────────────────────────

def _load_llava_med() -> None:
    from app.vlm_analyzer import _get_hf_token, _ensure_downloaded, _LLAVA_MED_MODEL_ID

    token = _get_hf_token()

    _set_state("llava-med", ModelState.DOWNLOADING,
               "Downloading LLaVA-Med weights from HuggingFace (~14 GB, may take a while)…")
    _ensure_downloaded(_LLAVA_MED_MODEL_ID, token)

    _set_state("llava-med", ModelState.LOADING,
               "Weights downloaded — loading LLaVA-Med into memory…")
    from app.vlm_analyzer import _LlavaMedModel
    inst = _LlavaMedModel.get()
    if inst is None:
        raise RuntimeError("_LlavaMedModel.get() returned None — check server logs.")


def _load_medgemma() -> None:
    from app.vlm_analyzer import _get_hf_token, _ensure_downloaded, _MEDGEMMA_MODEL_ID

    token = _get_hf_token()

    # Try native Med-Gemma first.
    _set_state("medgemma", ModelState.DOWNLOADING,
               "Downloading Med-Gemma weights from HuggingFace (google/medgemma-4b-it)…")
    try:
        _ensure_downloaded(_MEDGEMMA_MODEL_ID, token)
        _set_state("medgemma", ModelState.LOADING,
                   "Weights downloaded — loading Med-Gemma into memory…")
        from app.vlm_analyzer import _MedGemmaModel
        inst = _MedGemmaModel.get()
        if inst is not None:
            return  # Native Med-Gemma loaded successfully
        logger.warning(
            "[model_loader] Med-Gemma .get() returned None; falling back to LLaVA-Med."
        )
    except Exception as exc:
        logger.warning(
            "[model_loader] Med-Gemma download/load failed (%s); "
            "ensure HF_TOKEN is set and license accepted at "
            "https://huggingface.co/google/medgemma-4b-it — falling back to LLaVA-Med.",
            exc,
        )

    # Fallback: use LLaVA-Med as backend for Med-Gemma inference.
    from app.vlm_analyzer import _LLAVA_MED_MODEL_ID
    _set_state("medgemma", ModelState.DOWNLOADING,
               "Med-Gemma unavailable — loading LLaVA-Med as fallback backend…")
    _ensure_downloaded(_LLAVA_MED_MODEL_ID, token)

    _set_state("medgemma", ModelState.LOADING,
               "Weights downloaded — loading LLaVA-Med for Med-Gemma inference…")
    from app.vlm_analyzer import _LlavaMedModel
    inst = _LlavaMedModel.get()
    if inst is None:
        raise RuntimeError("LLaVA-Med (Med-Gemma fallback) failed to load — check server logs.")


def _load_med_flamingo() -> None:
    from app.vlm_analyzer import _get_hf_token, _ensure_downloaded, _LLAVA_MED_MODEL_ID

    token = _get_hf_token()

    # Try native Med-Flamingo if open_flamingo is available
    try:
        import open_flamingo  # noqa: F401
        from app.vlm_analyzer import _MED_FLAMINGO_MODEL_ID

        _set_state("med-flamingo", ModelState.DOWNLOADING,
                   "Downloading Med-Flamingo weights from HuggingFace…")
        _ensure_downloaded(_MED_FLAMINGO_MODEL_ID, token)

        _set_state("med-flamingo", ModelState.LOADING,
                   "Weights downloaded — loading Med-Flamingo into memory…")
        from app.vlm_analyzer import _MedFlamingoModel
        inst = _MedFlamingoModel.get()
        if inst is None:
            raise RuntimeError("_MedFlamingoModel.get() returned None.")
        return  # native path succeeded

    except ImportError:
        logger.info(
            "[model_loader] open_flamingo not installed; Med-Flamingo will "
            "use LLaVA-Med as backend — install open-flamingo for native inference."
        )

    # Fallback: ensure LLaVA-Med is loaded (Med-Flamingo delegates to it)
    _set_state("med-flamingo", ModelState.DOWNLOADING,
               "Downloading LLaVA-Med weights (Med-Flamingo fallback — open_flamingo not installed)…")
    _ensure_downloaded(_LLAVA_MED_MODEL_ID, token)

    _set_state("med-flamingo", ModelState.LOADING,
               "Weights downloaded — loading LLaVA-Med for Med-Flamingo inference…")
    from app.vlm_analyzer import _LlavaMedModel
    inst = _LlavaMedModel.get()
    if inst is None:
        raise RuntimeError("LLaVA-Med (used as Med-Flamingo fallback) failed to load — check server logs.")


def _load_biomedclip() -> None:
    _set_state("biomedclip", ModelState.DOWNLOADING,
               "Downloading BiomedCLIP from HuggingFace (open_clip)…")
    # open_clip downloads automatically on first create_model_and_transforms call;
    # we trigger it here so the download happens before any request arrives.
    from app.symptom_analyzer import _BiomedCLIPEncoder
    # The singleton is lazy — calling .get() will download + load.
    _set_state("biomedclip", ModelState.LOADING,
               "Weights downloaded — loading BiomedCLIP into memory…")
    inst = _BiomedCLIPEncoder.get()
    if inst is None:
        raise RuntimeError("_BiomedCLIPEncoder.get() returned None — check server logs.")
