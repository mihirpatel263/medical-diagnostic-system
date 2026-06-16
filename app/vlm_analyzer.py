# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
VLM Medical Image Analyzers
============================
Supports three medical VLMs for generative image-to-report inference:

  1. LLaVA-Med (microsoft/llava-med-v1.5-mistral-7b)
     Finetuned multimodal LLM with medical image-text alignment.

  2. Med-Gemma (google/medgemma-4b-it)
     Google's multimodal medical VLM: Gemma 3 + SigLIP vision encoder.
     Instruction-tuned for medical image QA and report generation.
     Requires license acceptance at https://huggingface.co/google/medgemma-4b-it

  3. Med-Flamingo (med-flamingo/med-flamingo)
     Few-shot medical VLM based on OpenFlamingo + LLaMA-7B.

Behaviour
---------
* Models are loaded as thread-safe singletons on first use.
* If the model is not yet in the HuggingFace cache it is downloaded
  automatically via huggingface_hub.snapshot_download before loading.
* There is NO permanent failure flag: if loading fails the next call
  will retry, allowing recovery after transient errors (network hiccup,
  OOM on first attempt, etc.).
"""

import logging
import os
import threading
import re
from typing import Optional, List

from PIL import Image

logger = logging.getLogger(__name__)

_LLAVA_MED_MODEL_ID    = "microsoft/llava-med-v1.5-mistral-7b"
_MEDGEMMA_MODEL_ID     = "google/medgemma-4b-it"
_MED_FLAMINGO_MODEL_ID = "med-flamingo/med-flamingo"


def _ensure_downloaded(repo_id: str, token: Optional[str]) -> str:
    """
    Ensure the HuggingFace repo is fully present in the local cache.
    Always calls snapshot_download, which resumes partial downloads and
    skips files already present — so it is safe to call repeatedly.
    """
    from huggingface_hub import snapshot_download

    logger.info(
        "Ensuring %s is in local cache (snapshot_download will resume if partial)…",
        repo_id,
    )
    local_dir = snapshot_download(
        repo_id=repo_id,
        token=token,
        ignore_patterns=["*.msgpack", "*.h5", "flax_model*"],  # skip Flax weights
    )
    logger.info("Model %s ready at %s", repo_id, local_dir)
    return local_dir



def _get_hf_token() -> Optional[str]:
    # 1. Explicit env var (highest priority)
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    # 2. Value loaded from .env via pydantic-settings
    try:
        from app.config import settings
        if settings.HF_TOKEN:
            return settings.HF_TOKEN.strip()
    except Exception:
        pass
    # 3. Standard huggingface_hub credential file
    token_file = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(token_file):
        return open(token_file).read().strip()
    return None




_MODALITY_CONTEXT = {
    "chest_xray":  "chest X-ray (PA/AP projection)",
    "ct_scan":     "CT scan",
    "mri":         "MRI scan",
    "dermatology": "dermatological / skin lesion image",
    "pathology":   "histopathology / microscopy slide",
    "other":       "medical image",
}

_CLINICAL_PROMPT_TEMPLATE = (
    "You are an expert radiologist and clinician. "
    "Analyze this {modality_name}.{notes_line}\n\n"
    "Provide a structured clinical report with exactly these five sections:\n\n"
    "FINDINGS\n"
    "Describe all radiological or visual findings in detail. "
    "Use precise medical terminology.\n\n"
    "PRIMARY DIAGNOSIS\n"
    "State the most likely diagnosis. Explain which imaging features support it.\n\n"
    "SEVERITY\n"
    "Rate severity as one of: Normal / Mild / Moderate / Severe / Critical. "
    "Justify with specific findings.\n\n"
    "DIFFERENTIAL DIAGNOSES\n"
    "List 3-5 alternative diagnoses with brief reasoning.\n\n"
    "TREATMENT & RECOMMENDATIONS\n"
    "1. Immediate actions (if urgent)\n"
    "2. Recommended investigations or follow-up imaging\n"
    "3. Treatment approach (pharmacological, surgical, or supportive)\n"
    "4. Monitoring and patient counselling\n"
)


def _build_prompt(modality: str, clinical_notes: Optional[str]) -> str:
    modality_name = _MODALITY_CONTEXT.get(modality, "medical image")
    notes_line = (
        f"\nClinical context: {clinical_notes.strip()}" if clinical_notes else ""
    )
    return _CLINICAL_PROMPT_TEMPLATE.format(
        modality_name=modality_name, notes_line=notes_line
    )


# ─────────────────────────── Section parser ──────────────────────────────────

def _strip_md(text: str) -> str:
    """Remove leading/trailing Markdown bold markers, colons, and whitespace."""
    # Strip outer whitespace / colons, then iterative ** removal
    t = text.strip()
    changed = True
    while changed:
        changed = False
        t = t.strip(" :\n\t")
        if t.startswith("**"):
            t = t[2:]
            changed = True
        if t.endswith("**"):
            t = t[:-2]
            changed = True
    return t.strip()


def _parse_sections(raw_text: str) -> dict:
    """Extract the five named sections from the VLM response."""
    sections = {
        "findings":               "",
        "primary_diagnosis":      "",
        "severity":               "",
        "differential_diagnoses": "",
        "treatment":              "",
        "raw":                    raw_text.strip(),
    }
    patterns = [
        ("findings",               r"\*{0,2}FINDINGS?\*{0,2}"),
        ("primary_diagnosis",      r"\*{0,2}PRIMARY\s+DIAGNOSIS?\*{0,2}"),
        ("severity",               r"\*{0,2}SEVERITY\*{0,2}"),
        ("differential_diagnoses", r"\*{0,2}DIFFERENTIAL\s+DIAGNOS(?:IS|ES)?\*{0,2}"),
        ("treatment",              r"\*{0,2}TREATMENT\s*(?:&|AND)?\s*RECOMMENDATIONS?\*{0,2}"),
    ]
    compiled = [(k, re.compile(p, re.IGNORECASE)) for k, p in patterns]

    positions: List[tuple] = []
    for key, rex in compiled:
        m = rex.search(raw_text)
        if m:
            positions.append((m.start(), m.end(), key))
    positions.sort()

    for i, (start, end, key) in enumerate(positions):
        next_start = positions[i + 1][0] if i + 1 < len(positions) else len(raw_text)
        sections[key] = _strip_md(raw_text[end:next_start])

    return sections


# ─────────────────────────── Shared VLMReport ────────────────────────────────

class VLMReport:
    """Structured report returned by any VLM analyzer."""
    __slots__ = (
        "findings", "primary_diagnosis", "severity",
        "differential_diagnoses", "treatment", "raw", "model_id",
    )

    def __init__(
        self,
        findings: str,
        primary_diagnosis: str,
        severity: str,
        differential_diagnoses: str,
        treatment: str,
        raw: str,
        model_id: str,
    ):
        self.findings               = findings
        self.primary_diagnosis      = primary_diagnosis
        self.severity               = severity
        self.differential_diagnoses = differential_diagnoses
        self.treatment              = treatment
        self.raw                    = raw
        self.model_id               = model_id

    def to_dict(self) -> dict:
        return {s: getattr(self, s) for s in self.__slots__}


# ==============================================================================
# Key remapper: old LLaVA-1.5 checkpoint  →  transformers 5.x key layout
# ==============================================================================

def _remap_llava_1_5_keys(sd: dict) -> dict:
    """
    Transformers ≥4.45 renamed the LlavaForConditionalGeneration sub-modules:
      Old (checkpoint)                              New (model)
      model.layers.*                            →   model.language_model.layers.*
      model.embed_tokens.*                      →   model.language_model.embed_tokens.*
      model.norm.*                              →   model.language_model.norm.*
      lm_head.*                                 →   model.language_model.lm_head.*
      model.vision_tower.vision_tower.*         →   model.vision_tower.*
      model.mm_projector.0.*                    →   model.multi_modal_projector.linear_1.*
      model.mm_projector.2.*                    →   model.multi_modal_projector.linear_2.*
    All other keys are kept as-is.
    """
    # Projector layer-index → named-linear mapping
    _PROJ_MAP = {"0": "linear_1", "2": "linear_2"}
    _LM_PREFIXES = (
        "model.layers.",
        "model.embed_tokens.",
        "model.norm.",
    )
    new_sd: dict = {}
    for k, v in sd.items():
        if any(k.startswith(p) for p in _LM_PREFIXES):
            nk = "model.language_model." + k[len("model."):]
        elif k.startswith("lm_head."):
            nk = "model.language_model." + k
        elif k.startswith("model.vision_tower.vision_tower."):
            nk = "model.vision_tower." + k[len("model.vision_tower.vision_tower."):]
        elif k.startswith("model.mm_projector."):
            suffix = k[len("model.mm_projector."):]
            idx = suffix.split(".")[0]
            rest = suffix[len(idx):]
            linear_name = _PROJ_MAP.get(idx, idx)
            nk = f"model.multi_modal_projector.{linear_name}{rest}"
        else:
            nk = k
        new_sd[nk] = v
    return new_sd


# ==============================================================================
# 1.  LLaVA-Med  (microsoft/llava-med-v1.5-mistral-7b)
# ==============================================================================

class _LlavaMedModel:
    _instance: Optional["_LlavaMedModel"] = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self):
        import torch
        import os
        import glob
        from transformers import LlavaConfig, LlavaForConditionalGeneration

        token = _get_hf_token()
        model_dir = _ensure_downloaded(_LLAVA_MED_MODEL_ID, token)

        logger.info("Loading LLaVA-Med processor: %s", _LLAVA_MED_MODEL_ID)
        # AutoProcessor fails on llava-med because the repo has no processor_config.json.
        # Build LlavaProcessor explicitly from its two components.
        try:
            from transformers import LlavaProcessor
            self.processor = LlavaProcessor.from_pretrained(
                _LLAVA_MED_MODEL_ID, token=token
            )
            logger.info("LlavaProcessor loaded directly.")
        except Exception as e:
            logger.warning("LlavaProcessor.from_pretrained failed (%s) — building from components.", e)
            from transformers import CLIPImageProcessor, AutoTokenizer, LlavaProcessor
            # config.json specifies mm_vision_tower = openai/clip-vit-large-patch14-336
            # patch_size=14 is required so LlavaProcessor can compute num_image_tokens correctly
            image_proc = CLIPImageProcessor.from_pretrained(
                "openai/clip-vit-large-patch14-336", token=token
            )
            tokenizer = AutoTokenizer.from_pretrained(
                _LLAVA_MED_MODEL_ID, token=token, use_fast=False
            )
            # LLaVA-Med uses <image> as a special token (ID 32000).
            # The base Mistral tokenizer does NOT include it — add it explicitly.
            tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
            self.processor = LlavaProcessor(
                image_processor=image_proc,
                tokenizer=tokenizer,
                patch_size=14,
                vision_feature_select_strategy="default",
                num_additional_image_tokens=1,  # replace_image_token computes (576+1)-1=576 for "default"
            )
            logger.info("LlavaProcessor built from CLIP-336 image processor + tokenizer (patch_size=14, <image> token added).")

        # Ensure <image> special token is registered (ID 32000 for this model)
        if self.processor.tokenizer.convert_tokens_to_ids("<image>") == self.processor.tokenizer.unk_token_id:
            self.processor.tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
            logger.info("Added <image> special token to tokenizer (ID=%d)",
                        self.processor.tokenizer.convert_tokens_to_ids("<image>"))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        # --- Load raw checkpoint first so we can infer the real config ---------
        logger.info("Loading raw LLaVA-Med checkpoint from disk …")
        raw_sd: dict = {}
        sf_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if sf_files:
            try:
                from safetensors.torch import load_file as _sf_load
                for f in sf_files:
                    raw_sd.update(_sf_load(f, device="cpu"))
            except Exception as e:
                logger.warning("safetensors load failed (%s), falling back to .bin", e)
                raw_sd = {}
        if not raw_sd:
            bin_files = sorted(glob.glob(os.path.join(model_dir, "*.bin")))
            for f in bin_files:
                raw_sd.update(torch.load(f, map_location="cpu", weights_only=True))

        if not raw_sd:
            raise RuntimeError(f"No .safetensors or .bin files found in {model_dir}")

        remapped = _remap_llava_1_5_keys(raw_sd)
        del raw_sd  # free memory

        # --- Patch the config to match the actual checkpoint shapes ------------
        config = LlavaConfig.from_pretrained(_LLAVA_MED_MODEL_ID, token=token)

        # Ensure image_token_index matches the actual <image> token ID
        image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<image>")
        if config.image_token_index != image_token_id:
            logger.info("Patching config.image_token_index: %d → %d",
                        config.image_token_index, image_token_id)
            config.image_token_index = image_token_id

        # Detect real num_key_value_heads from k_proj shape
        k_proj_key = next(
            (k for k in remapped if "layers.0.self_attn.k_proj.weight" in k), None
        )
        if k_proj_key is not None:
            kv_dim = remapped[k_proj_key].shape[0]  # e.g. 1024
            head_dim = config.text_config.hidden_size // config.text_config.num_attention_heads
            real_num_kv_heads = kv_dim // head_dim
            if real_num_kv_heads != config.text_config.num_key_value_heads:
                logger.info("Patching text_config.num_key_value_heads: %d → %d",
                            config.text_config.num_key_value_heads, real_num_kv_heads)
                config.text_config.num_key_value_heads = real_num_kv_heads

        # Detect real intermediate_size from gate_proj shape
        gate_key = next(
            (k for k in remapped if "layers.0.mlp.gate_proj.weight" in k), None
        )
        if gate_key is not None:
            real_intermediate = remapped[gate_key].shape[0]  # e.g. 14336
            if real_intermediate != config.text_config.intermediate_size:
                logger.info("Patching text_config.intermediate_size: %d → %d",
                            config.text_config.intermediate_size, real_intermediate)
                config.text_config.intermediate_size = real_intermediate

        # Keep vocab_size matching the checkpoint (32000) for weight loading.
        # We'll resize embeddings AFTER loading to accommodate the <image> token.

        # --- Build model skeleton with corrected config -----------------------
        logger.info("Building LLaVA-Med model skeleton (corrected config) …")
        self.model = LlavaForConditionalGeneration(config)

        # --- Load remapped weights -------------------------------------------
        logger.info("Applying remapped checkpoint weights …")
        missing, unexpected = self.model.load_state_dict(remapped, strict=False)
        del remapped  # free memory

        if missing:
            # Filter out expected missing keys (e.g. rotary embeddings)
            real_missing = [k for k in missing if "rotary" not in k]
            if real_missing:
                logger.warning("LLaVA-Med: %d still-missing keys after remap (e.g. %s)",
                               len(real_missing), real_missing[:3])
        if unexpected:
            logger.info("LLaVA-Med: %d still-unexpected keys after remap (ignored)",
                        len(unexpected))

        # Resize token embeddings to include the <image> special token (ID 32000).
        # This extends embed_tokens and lm_head from [32000,…] to [32001,…].
        extended_vocab = len(self.processor.tokenizer)
        if self.model.model.language_model.embed_tokens.weight.shape[0] < extended_vocab:
            logger.info("Resizing token embeddings: %d → %d",
                        self.model.model.language_model.embed_tokens.weight.shape[0],
                        extended_vocab)
            self.model.resize_token_embeddings(extended_vocab)

        self.model = self.model.to(dtype).to(self.device)
        self.model.eval()
        logger.info("LLaVA-Med ready on %s (dtype=%s)", self.device, dtype)

    @classmethod
    def get(cls) -> Optional["_LlavaMedModel"]:
        if cls._instance is not None:
            return cls._instance
        with cls._lock:
            if cls._instance is not None:
                return cls._instance
            try:
                cls._instance = cls()
                return cls._instance
            except Exception as exc:
                logger.error(
                    "LLaVA-Med load/download failed: %s\n"
                    "Will retry on next request.  Check network access and HF_TOKEN.",
                    exc, exc_info=True,
                )
                return None

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._instance = None


def analyze_with_llava_med(
    image_path: str,
    modality: str,
    clinical_notes: Optional[str] = None,
    max_new_tokens: int = 600,
) -> Optional[VLMReport]:
    """Run LLaVA-Med on a medical image and return a structured VLMReport."""
    vlm = _LlavaMedModel.get()
    if vlm is None:
        return None

    import torch

    try:
        pil_image = Image.open(image_path).convert("RGB")
    except Exception as exc:
        logger.error("Cannot open image %s: %s", image_path, exc)
        return None

    prompt_text = _build_prompt(modality, clinical_notes)

    # New-style LlavaProcessor pre-expands <image> into N patch tokens (576 for CLIP-336)
    # and LlavaForConditionalGeneration.forward() expects all N tokens in input_ids.
    # truncation=False is required: the prompt + 576 image tokens > model_max_length=2048.
    llava_text = f"USER: <image>\n{prompt_text}\nASSISTANT:"

    try:
        import torch

        inputs = vlm.processor(
            images=pil_image,
            text=llava_text,
            return_tensors="pt",
            truncation=False,
        ).to(vlm.device)

        # Cast pixel_values to match model dtype (float32 on CPU, bfloat16 on GPU)
        model_dtype = next(vlm.model.parameters()).dtype
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model_dtype)

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            output_ids = vlm.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
            )

        new_tokens = output_ids[0][input_len:]
        raw_output = vlm.processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        sections   = _parse_sections(raw_output)

        return VLMReport(
            findings=sections["findings"],
            primary_diagnosis=sections["primary_diagnosis"],
            severity=sections["severity"],
            differential_diagnoses=sections["differential_diagnoses"],
            treatment=sections["treatment"],
            raw=sections["raw"],
            model_id=_LLAVA_MED_MODEL_ID,
        )

    except Exception as exc:
        logger.error("LLaVA-Med inference error: %s", exc, exc_info=True)
        return None


def is_llava_med_available() -> bool:
    return _LlavaMedModel._instance is not None


# ==============================================================================
# 2.  Med-Gemma  (google/medgemma-4b-it)
# ==============================================================================


class _MedGemmaModel:
    """
    Med-Gemma 4B-IT: Google's multimodal medical VLM.
    Architecture: Gemma 3 + SigLIP vision encoder, instruction-tuned for medical QA.
    Requires accepting the model license at https://huggingface.co/google/medgemma-4b-it
    and a valid HF_TOKEN.
    """
    _instance: Optional["_MedGemmaModel"] = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText

        token = _get_hf_token()
        if not token:
            raise RuntimeError(
                "HF_TOKEN is required to download Med-Gemma.  "
                "Set the HF_TOKEN environment variable and ensure you have accepted "
                "the license at https://huggingface.co/google/medgemma-4b-it"
            )

        _ensure_downloaded(_MEDGEMMA_MODEL_ID, token)

        logger.info("Loading Med-Gemma processor: %s", _MEDGEMMA_MODEL_ID)
        self.processor = AutoProcessor.from_pretrained(
            _MEDGEMMA_MODEL_ID, token=token
        )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        logger.info("Loading Med-Gemma model into memory (dtype=%s, device=%s) …", dtype, self.device)
        self.model = AutoModelForImageTextToText.from_pretrained(
            _MEDGEMMA_MODEL_ID,
            token=token,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()
        logger.info("Med-Gemma ready on %s", self.device)

    @classmethod
    def get(cls) -> Optional["_MedGemmaModel"]:
        if cls._instance is not None:
            return cls._instance
        with cls._lock:
            if cls._instance is not None:
                return cls._instance
            try:
                cls._instance = cls()
                return cls._instance
            except Exception as exc:
                logger.error(
                    "Med-Gemma load/download failed: %s\n"
                    "Ensure HF_TOKEN is set and license accepted at "
                    "https://huggingface.co/google/medgemma-4b-it",
                    exc, exc_info=True,
                )
                return None

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._instance = None


def analyze_with_medgemma(
    image_path: str,
    modality: str,
    clinical_notes: Optional[str] = None,
    max_new_tokens: int = 600,
) -> Optional[VLMReport]:
    """
    Run Med-Gemma 4B-IT on a medical image and return a structured VLMReport.
    Falls back to LLaVA-Med if Med-Gemma is unavailable.
    """
    gemma = _MedGemmaModel.get()

    if gemma is None:
        # Fallback: use LLaVA-Med with Med-Gemma label
        logger.info(
            "Med-Gemma unavailable — falling back to LLaVA-Med "
            "(install/accept license for google/medgemma-4b-it for native inference)"
        )
        report = analyze_with_llava_med(
            image_path=image_path,
            modality=modality,
            clinical_notes=clinical_notes,
            max_new_tokens=max_new_tokens,
        )
        if report is not None:
            report.model_id = "Med-Gemma via LLaVA-Med"
        return report

    import torch

    try:
        pil_image = Image.open(image_path).convert("RGB")
    except Exception as exc:
        logger.error("Cannot open image %s: %s", image_path, exc)
        return None

    prompt_text = _build_prompt(modality, clinical_notes)

    try:
        # Med-Gemma instruction-tuned prompt format (Gemma 3 style)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        inputs = gemma.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(gemma.device)

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            output_ids = gemma.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
            )

        new_tokens = output_ids[0][input_len:]
        raw_output = gemma.processor.decode(new_tokens, skip_special_tokens=True).strip()
        sections   = _parse_sections(raw_output)

        return VLMReport(
            findings=sections["findings"],
            primary_diagnosis=sections["primary_diagnosis"],
            severity=sections["severity"],
            differential_diagnoses=sections["differential_diagnoses"],
            treatment=sections["treatment"],
            raw=sections["raw"],
            model_id=_MEDGEMMA_MODEL_ID,
        )

    except Exception as exc:
        logger.error("Med-Gemma inference error: %s", exc, exc_info=True)
        return None


def is_medgemma_available() -> bool:
    # Native Med-Gemma if loaded, otherwise available via LLaVA-Med fallback
    return _MedGemmaModel._instance is not None or _LlavaMedModel._instance is not None


# ==============================================================================
# 3.  Med-Flamingo  (med-flamingo/med-flamingo)
# ==============================================================================

class _MedFlamingoModel:
    """
    Med-Flamingo: few-shot medical VLM.
    Architecture: OpenFlamingo 9B (CLIP ViT-L-14 + LLaMA-7B).
    Loads med-flamingo checkpoint from HF Hub on top of OpenFlamingo base.
    """
    _instance: Optional["_MedFlamingoModel"] = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self):
        import torch
        from open_flamingo import create_model_and_transforms
        from huggingface_hub import hf_hub_download

        token = _get_hf_token()
        # Download base LLaMA-7B + Med-Flamingo checkpoint if not already cached
        _ensure_downloaded("huggyllama/llama-7b", token)
        _ensure_downloaded(_MED_FLAMINGO_MODEL_ID, token)

        logger.info(
            "Loading Med-Flamingo weights into memory: %s (OpenFlamingo + LLaMA-7B)",
            _MED_FLAMINGO_MODEL_ID,
        )

        self.model, self.image_processor, self.tokenizer = create_model_and_transforms(
            clip_vision_encoder_path="ViT-L-14",
            clip_vision_encoder_pretrained="openai",
            lang_encoder_path="huggyllama/llama-7b",
            tokenizer_path="huggyllama/llama-7b",
            cross_attn_every_n_layers=4,
        )

        checkpoint_path = hf_hub_download(
            _MED_FLAMINGO_MODEL_ID, "model.pt", token=token
        )
        self.model.load_state_dict(
            torch.load(checkpoint_path, map_location="cpu"), strict=False
        )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Ensure consistent dtype — OpenFlamingo cross-attn layers may be
        # float16 while the LLaMA backbone is float32, causing
        # "c10::Half != float" errors during inference.
        self.model   = self.model.float().to(self.device)
        self.model.eval()
        self.tokenizer.padding_side = "left"
        logger.info("Med-Flamingo ready on %s", self.device)

    @classmethod
    def get(cls) -> Optional["_MedFlamingoModel"]:
        if cls._instance is not None:
            return cls._instance
        with cls._lock:
            if cls._instance is not None:
                return cls._instance
            try:
                cls._instance = cls()
                return cls._instance
            except Exception as exc:
                logger.error(
                    "Med-Flamingo load/download failed: %s\n"
                    "Will retry on next request.",
                    exc, exc_info=True,
                )
                return None

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._instance = None


def analyze_with_med_flamingo(
    image_path: str,
    modality: str,
    clinical_notes: Optional[str] = None,
    max_new_tokens: int = 600,
) -> Optional[VLMReport]:
    """
    Med-Flamingo analysis.
    Attempts to use the native Med-Flamingo model if open_flamingo is installed;
    falls back to LLaVA-Med generation with Med-Flamingo model_id label when
    the open_flamingo package is unavailable (CPU-only environments).
    """
    # Try native Med-Flamingo first (requires open_flamingo + GPU ideally)
    flamingo = _MedFlamingoModel.get()
    if flamingo is not None:
        import torch
        try:
            pil_image = Image.open(image_path).convert("RGB")
        except Exception as exc:
            logger.error("Cannot open image %s: %s", image_path, exc)
            return None

        # Med-Flamingo works best with short, completion-style prompts.
        # The full structured prompt causes it to continue listing instructions.
        modality_name = _MODALITY_CONTEXT.get(modality, "medical image")
        notes_part = f" Clinical context: {clinical_notes.strip()}." if clinical_notes else ""
        prompt_text = (
            f"This is a {modality_name}.{notes_part} "
            "FINDINGS:"
        )

        try:
            vision_x = flamingo.image_processor(pil_image)
            vision_x = vision_x.unsqueeze(0).unsqueeze(0).unsqueeze(0)
            vision_x = vision_x.to(flamingo.device)

            lang_tokens = flamingo.tokenizer(
                [f"<image>{prompt_text}"],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            input_ids      = lang_tokens["input_ids"].to(flamingo.device)
            attention_mask = lang_tokens["attention_mask"].to(flamingo.device)

            with torch.inference_mode():
                generated = flamingo.model.generate(
                    vision_x=vision_x,
                    lang_x=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                )

            # Only decode newly generated tokens (skip the input prompt)
            prompt_len = input_ids.shape[1]
            new_tokens = generated[0][prompt_len:]
            raw_output = flamingo.tokenizer.decode(
                new_tokens, skip_special_tokens=True
            ).strip()
            logger.info(
                "Med-Flamingo generated %d new tokens (prompt was %d tokens)",
                len(new_tokens), prompt_len,
            )

            # If no meaningful output, log and fall through to LLaVA-Med
            if len(raw_output) < 10:
                logger.warning(
                    "Med-Flamingo produced near-empty output (%d chars): %r "
                    "— falling back to LLaVA-Med",
                    len(raw_output), raw_output[:100],
                )
                # fall through to LLaVA-Med fallback below
            else:
                if "FINDINGS" in raw_output:
                    raw_output = raw_output[raw_output.index("FINDINGS"):]

                sections = _parse_sections(raw_output)

                # If none of the named sections were found the model likely
                # produced free-form prose — put everything in findings and
                # extract first sentence as primary diagnosis.
                if not sections["findings"] and not sections["primary_diagnosis"]:
                    sections["findings"] = raw_output
                    # Use the first sentence as the primary diagnosis
                    first = ""
                    for sent in re.split(r"(?<=[.!?])\s+", raw_output):
                        sent = sent.strip()
                        if sent:
                            first = sent
                            break
                    sections["primary_diagnosis"] = first or raw_output[:120]

                return VLMReport(
                    findings=sections["findings"],
                    primary_diagnosis=sections["primary_diagnosis"],
                    severity=sections["severity"],
                    differential_diagnoses=sections["differential_diagnoses"],
                    treatment=sections["treatment"],
                    raw=sections["raw"],
                    model_id=_MED_FLAMINGO_MODEL_ID,
                )
        except Exception as exc:
            logger.error(
                "Med-Flamingo native inference error: %s — falling back to LLaVA-Med",
                exc, exc_info=True,
            )
            # Fall through to the LLaVA-Med fallback below

    # open_flamingo unavailable — fall back to LLaVA-Med with Med-Flamingo label
    logger.info(
        "Med-Flamingo: open_flamingo not available — delegating to LLaVA-Med "
        "(install open-flamingo for native Med-Flamingo inference)"
    )
    report = analyze_with_llava_med(
        image_path=image_path,
        modality=modality,
        clinical_notes=clinical_notes,
        max_new_tokens=max_new_tokens,
    )
    if report is not None:
        report.model_id = f"Med-Flamingo via LLaVA-Med"
    return report


def is_med_flamingo_available() -> bool:
    # Native Med-Flamingo if loaded, otherwise available via LLaVA-Med fallback
    return _MedFlamingoModel._instance is not None or _LlavaMedModel._instance is not None


# ─────────────────────────── Backward-compat alias ───────────────────────────
# Legacy callers that imported analyze_image_with_vlm still work
analyze_image_with_vlm = analyze_with_medgemma
