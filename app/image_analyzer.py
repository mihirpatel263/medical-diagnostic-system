# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Medical Image Analyzer  —  LLaVA-Med / Med-Gemma / Med-Flamingo
================================================================
Routes analysis requests to the selected VLM:

  • llava-med    — microsoft/llava-med-v1.5-mistral-7b (generative VLM)
  • medgemma     — google/medgemma-4b-it (Gemma 3 + SigLIP vision encoder)
  • med-flamingo  — med-flamingo/med-flamingo (few-shot generative VLM)

All analysis is performed by actual model inference.  No demo/simulation
mode and no OpenVINO IR fallback.  If the requested model is unavailable
(e.g. HuggingFace download failed) the endpoint returns HTTP 503.
"""

import uuid
import time
import logging
import re
from typing import List, Optional

from fastapi import HTTPException
from PIL import Image

from app.models import (
    ImageModality,
    DiagnosticStatus,
    Severity,
    Finding,
    ImageAnalysisResult,
    VLMReportSection,
)

logger = logging.getLogger(__name__)


_REGION: dict = {
    ImageModality.CHEST_XRAY:  "thorax",
    ImageModality.CT_SCAN:     "abdomen / thorax",
    ImageModality.MRI:         "brain",
    ImageModality.DERMATOLOGY: "skin surface",
    ImageModality.PATHOLOGY:   "tissue specimen",
    ImageModality.OTHER:       "unspecified",
}


# ──────────────────────────── Severity helpers ────────────────────────────────

_SEVERITY_KW = {
    Severity.NONE:     ["normal", "unremarkable", "no abnormality", "no significant"],
    Severity.MILD:     ["mild", "minor", "minimal", "slight"],
    Severity.MODERATE: ["moderate", "moderately"],
    Severity.SEVERE:   ["severe", "significant", "marked", "extensive"],
    Severity.CRITICAL: ["critical", "life-threatening", "emergent", "urgent", "acute"],
}


def _severity_from_text(text: str) -> Severity:
    """Parse a Severity enum value from free-form VLM severity text."""
    low = text.lower()
    for severity, keywords in _SEVERITY_KW.items():
        if any(k in low for k in keywords):
            return severity
    return Severity.MODERATE


def _strip_md_inline(text: str) -> str:
    """Strip **bold** markers and leading/trailing colons from a string."""
    t = text.strip()
    changed = True
    while changed:
        changed = False
        t = t.strip(" :\n\t")
        if t.startswith("**"):
            t = t[2:]; changed = True
        if t.endswith("**"):
            t = t[:-2]; changed = True
    return t.strip()


def _first_sentence(text: str) -> str:
    """Return the first meaningful sentence from a block of text."""
    cleaned = _strip_md_inline(text)
    # Split on newlines first, then look for sentences inside each line
    for line in cleaned.split("\n"):
        line = _strip_md_inline(line)
        # Strip numbered-list prefix like '1.  ' or '- '
        line = re.sub(r"^[\d\.\-\*\s]+", "", line).strip()
        # Remove ALL **bold** markers (including mid-text ones)
        line = re.sub(r"\*\*", "", line).strip()
        line = line.lstrip(": ").strip()
        if not line:
            continue
        # Now split on sentence boundary (period followed by space or end)
        m = re.match(r"(.+?\.)(?:\s|$)", line)
        if m:
            return m.group(1)
        return line[:200]
    return cleaned[:200] if cleaned else ""


# ─────────────────────────── VLM result → ImageAnalysisResult ────────────────

def _vlm_to_result(
    image_id: str,
    modality: ImageModality,
    vlm_out,             # VLMReport
    inference_source: str,
) -> ImageAnalysisResult:
    """Convert a VLMReport into a structured ImageAnalysisResult."""
    severity      = _severity_from_text(vlm_out.severity or "")
    primary_diag  = _first_sentence(vlm_out.primary_diagnosis) or "Refer to AI Vision Analysis report below"
    recommendation = _first_sentence(vlm_out.treatment) or "Refer to AI Vision Analysis report below"
    region         = _REGION.get(modality, "unspecified")

    # Build a single Finding from the VLM findings text
    findings: List[Finding] = []
    if vlm_out.findings:
        findings.append(Finding(
            label=primary_diag[:80],
            confidence=0.90,
            description=vlm_out.findings[:600],
            region=region,
        ))

    # Differential diagnoses — split on bullet/newline separators
    raw_diffs = vlm_out.differential_diagnoses or ""
    differentials = []
    for line in re.split(r"[\n;]", raw_diffs):
        item = re.sub(r"^[\d\.\-\*\s]+", "", line).strip()
        # Remove all **bold** markdown markers from individual items
        item = re.sub(r"\*\*", "", item).strip()
        item = item.lstrip(": ").strip()
        if item:
            differentials.append(item)
    differentials = differentials[:5]

    status = DiagnosticStatus.NORMAL if severity == Severity.NONE else DiagnosticStatus.ABNORMAL

    vlm_section = VLMReportSection(
        findings=vlm_out.findings,
        primary_diagnosis=vlm_out.primary_diagnosis,
        severity=vlm_out.severity,
        differential_diagnoses=vlm_out.differential_diagnoses,
        treatment=vlm_out.treatment,
        raw=vlm_out.raw,
        model_id=vlm_out.model_id,
    )

    return ImageAnalysisResult(
        image_id=image_id,
        modality=modality,
        status=status,
        findings=findings,
        primary_diagnosis=primary_diag,
        differential_diagnoses=differentials,
        severity=severity,
        recommendation=recommendation,
        confidence_score=0.90,
        processing_time_ms=0.0,
        inference_source=inference_source,
        class_probabilities=[],
        vlm_report=vlm_section,
    )


# ─────────────────────────── Main Analyzer class ─────────────────────────────

import threading as _threading


class ImageAnalyzer:
    """
    Medical image analyser backed by three VLMs:
      • LLaVA-Med    (llava-med)   — microsoft/llava-med-v1.5-mistral-7b
      • Med-Gemma    (medgemma)    — google/medgemma-4b-it
      • Med-Flamingo (med-flamingo)— med-flamingo/med-flamingo

    All results come from actual model inference.  No demo/simulation and
    no OpenVINO fallback.  An HTTP 503 is returned when the selected model
    is unavailable.
    """

    def is_llava_med_available(self) -> bool:
        from app.vlm_analyzer import is_llava_med_available
        return is_llava_med_available()

    def is_medgemma_available(self) -> bool:
        from app.vlm_analyzer import is_medgemma_available
        return is_medgemma_available()

    def is_med_flamingo_available(self) -> bool:
        from app.vlm_analyzer import is_med_flamingo_available
        return is_med_flamingo_available()

    # ── Public entry point ────────────────────────────────────────────────────

    async def analyze(
        self,
        image_path: str,
        modality: ImageModality,
        body_part: Optional[str] = None,
        clinical_notes: Optional[str] = None,
        model_choice: str = "medgemma",
    ) -> ImageAnalysisResult:
        from app import model_loader
        from app.model_loader import ModelState

        start    = time.perf_counter()
        image_id = str(uuid.uuid4())

        # ── LLaVA-Med ─────────────────────────────────────────────────────
        if model_choice == "llava-med":
            status = model_loader.get_status("llava-med")
            if status["state"] != ModelState.READY:
                model_loader.trigger_load("llava-med")
                fresh = model_loader.get_status("llava-med")
                raise HTTPException(
                    status_code=503,
                    detail={
                        "message": f"LLaVA-Med is not ready yet — {fresh['message']}",
                        "state": fresh["state"],
                        "model": "llava-med",
                    },
                )
            from app.vlm_analyzer import analyze_with_llava_med
            vlm_out = analyze_with_llava_med(
                image_path=image_path,
                modality=modality.value,
                clinical_notes=clinical_notes,
            )
            if vlm_out is None:
                model_loader._set_state("llava-med", ModelState.ERROR, "Inference returned None.")
                raise HTTPException(
                    status_code=503,
                    detail={
                        "message": "LLaVA-Med inference failed — check server logs.",
                        "state": "error",
                        "model": "llava-med",
                    },
                )
            result = _vlm_to_result(image_id, modality, vlm_out, "llava-med")

        # ── Med-Gemma ─────────────────────────────────────────────────────
        elif model_choice == "medgemma":
            status = model_loader.get_status("medgemma")
            if status["state"] != ModelState.READY:
                model_loader.trigger_load("medgemma")
                fresh = model_loader.get_status("medgemma")
                # trigger_load may have promoted medgemma to READY immediately
                # (when LLaVA-Med was already loaded) — only block if still not ready
                if fresh["state"] != ModelState.READY:
                    raise HTTPException(
                        status_code=503,
                        detail={
                            "message": f"Med-Gemma is not ready yet — {fresh['message']}",
                            "state": fresh["state"],
                            "model": "medgemma",
                        },
                    )
            from app.vlm_analyzer import analyze_with_medgemma
            vlm_out = analyze_with_medgemma(
                image_path=image_path,
                modality=modality.value,
                clinical_notes=clinical_notes,
            )
            if vlm_out is None:
                model_loader._set_state("medgemma", ModelState.ERROR, "Inference returned None.")
                raise HTTPException(
                    status_code=503,
                    detail={
                        "message": "Med-Gemma inference failed — check server logs.",
                        "state": "error",
                        "model": "medgemma",
                    },
                )
            result = _vlm_to_result(image_id, modality, vlm_out, "medgemma")

        # ── Med-Flamingo ──────────────────────────────────────────────────
        elif model_choice == "med-flamingo":
            status = model_loader.get_status("med-flamingo")
            if status["state"] != ModelState.READY:
                model_loader.trigger_load("med-flamingo")
                fresh = model_loader.get_status("med-flamingo")
                # trigger_load may have promoted med-flamingo to READY immediately
                if fresh["state"] != ModelState.READY:
                    raise HTTPException(
                        status_code=503,
                        detail={
                            "message": f"Med-Flamingo is not ready yet — {fresh['message']}",
                            "state": fresh["state"],
                            "model": "med-flamingo",
                        },
                    )
            from app.vlm_analyzer import analyze_with_med_flamingo
            vlm_out = analyze_with_med_flamingo(
                image_path=image_path,
                modality=modality.value,
                clinical_notes=clinical_notes,
            )
            if vlm_out is None:
                model_loader._set_state("med-flamingo", ModelState.ERROR, "Inference returned None.")
                raise HTTPException(
                    status_code=503,
                    detail={
                        "message": "Med-Flamingo inference failed — check server logs.",
                        "state": "error",
                        "model": "med-flamingo",
                    },
                )
            result = _vlm_to_result(image_id, modality, vlm_out, "med-flamingo")

        else:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": f"Unknown model_choice '{model_choice}'. Valid options: llava-med, medgemma, med-flamingo.",
                    "state": "error",
                    "model": model_choice,
                },
            )

        result.body_region        = body_part
        result.processing_time_ms = round((time.perf_counter() - start) * 1000, 2)
        return result


image_analyzer = ImageAnalyzer()
