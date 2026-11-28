"""
VLM-based narrative generation (Phase 6) — the one remaining stub flagged
in src/reporting/report_builder.py.

SELECTED MODEL: HuggingFaceTB/SmolVLM-256M-Instruct.

Why this model (selected only after checking actual hardware/availability,
not assumed):
  - This machine has 8GB total RAM with historically ~1-2GB free during
    active work (the same constraint already governing every training
    script's `min_available_memory_mb` safety halt in this project).
    General-purpose VLMs (LLaVA-7B-class, Qwen2-VL-7B, etc.) need
    several GB and were not realistic candidates here.
  - `transformers==5.24.0` (already installed, see requirements.txt) does
    NOT expose the commonly-documented `AutoModelForVision2Seq` class --
    verified by inspection before writing any code; the correct class in
    this installed version is `AutoModelForImageTextToText`.
  - SmolVLM-256M-Instruct is explicitly designed by its authors for
    resource-constrained inference. Verified empirically on this exact
    machine: weight file ~489MB, full load (processor+model) completed in
    ~58s, system-available memory never dropped below ~1.19GB (well above
    the project's 500MB safety floor), single-image inference ~5s on
    MPS/CPU.
  - No VLM was already cached locally (`~/.cache/huggingface` held only
    an unrelated speech model) -- this was downloaded fresh, with
    network connectivity confirmed first.

SCOPE, DELIBERATELY NARROW (this is the key anti-fabrication design
choice): the VLM is NEVER asked to interpret the chest X-ray or give a
diagnostic opinion. It is given ONLY the Grad-CAM overlay image and asked
to describe, in neutral visual terms, WHERE the warm-colored
(high-attention) region sits spatially (e.g. "upper-left", "bilateral").
This is a task well within a 256M-parameter model's actual reliability,
and is structurally incapable of inventing a lesion type, severity, or
clinical finding, because it was never asked for one. All classification/
probability/confidence content in the final report comes from the
already-computed, already-verified structured evidence -- never from the
VLM.

A post-generation keyword filter additionally discards any VLM output
that contains clinical/diagnostic terminology it was not asked to use, as
a defense-in-depth safety net, not the primary safeguard (the narrow
prompt scope is the primary one).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
MIN_AVAILABLE_MB_TO_ATTEMPT_LOAD = 800.0  # conservative margin above the project's 500MB safety floor

SPATIAL_DESCRIPTION_PROMPT = (
    "This image is a saliency heatmap overlaid on a chest X-ray, where warm colors "
    "(red/orange/yellow) indicate regions a machine-learning model focused on. Describe ONLY "
    "the spatial location of the warm-colored (high-attention) regions in plain, neutral visual "
    "terms (e.g. upper-left, lower-right, central, bilateral). Do NOT diagnose, do not name any "
    "disease or condition, do not mention severity. One sentence only."
)

_BANNED_TERMS = (
    "tuberculosis", " tb ", "pneumonia", "cancer", "tumor", "tumour", "nodule", "mass", "cavity",
    "cavitation", "effusion", "consolidation", "infiltrate", "fibrosis", "stage", "severe",
    "moderate disease", "grade",
)


def find_banned_term(text: str) -> str | None:
    """Returns the first disallowed clinical/diagnostic term found in
    `text` (case-insensitive), or None if the text is clean. Extracted as
    a standalone function so the safety filter itself is directly unit
    -testable without needing the (heavy) VLM loaded."""
    lowered = text.lower()
    for term in _BANNED_TERMS:
        if term in lowered:
            return term
    return None


@dataclass
class VLMNarrativeResult:
    success: bool
    text: str | None
    failure_reason: str | None


class SmolVLMNarrativeGenerator:
    """Lazy-loaded, failure-tolerant wrapper. Never raises -- every method
    reports success/failure explicitly so callers (report_builder.py) can
    always fall back to the honest placeholder."""

    def __init__(self):
        self._load_attempted = False
        self._available = False
        self._failure_reason: str | None = None
        self._processor = None
        self._model = None

    def _memory_snapshot_mb(self) -> float | None:
        """Reuses the project's existing memory_snapshot utility (already
        depended on via src/gan/trainer.py) rather than introducing a new
        psutil call site."""
        try:
            from src.gan.trainer import memory_snapshot
            return memory_snapshot("cpu").get("system_available_mb")
        except Exception:
            return None

    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True

        avail = self._memory_snapshot_mb()
        if avail is not None and avail < MIN_AVAILABLE_MB_TO_ATTEMPT_LOAD:
            self._available = False
            self._failure_reason = f"insufficient available memory to attempt load ({avail:.0f}MB < {MIN_AVAILABLE_MB_TO_ATTEMPT_LOAD}MB floor)"
            return

        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(MODEL_ID)
            self._model = AutoModelForImageTextToText.from_pretrained(
                MODEL_ID, dtype=torch.float32, low_cpu_mem_usage=True
            )
            self._model.eval()
            self._available = True
            self._failure_reason = None
        except Exception as exc:  # noqa: BLE001 -- intentionally broad: ANY failure must degrade gracefully
            self._available = False
            self._failure_reason = f"{type(exc).__name__}: {exc}"
            self._processor = None
            self._model = None

    def is_available(self) -> tuple[bool, str | None]:
        self._ensure_loaded()
        return self._available, self._failure_reason

    def generate_spatial_description(self, gradcam_overlay_path: Path) -> VLMNarrativeResult:
        self._ensure_loaded()
        if not self._available:
            return VLMNarrativeResult(success=False, text=None, failure_reason=self._failure_reason)

        try:
            import torch
            from PIL import Image

            image = Image.open(gradcam_overlay_path).convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": SPATIAL_DESCRIPTION_PROMPT}]}]
            chat_prompt = self._processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self._processor(text=chat_prompt, images=[image], return_tensors="pt")

            with torch.no_grad():
                out = self._model.generate(**inputs, max_new_tokens=60, do_sample=False)
            text = self._processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

            banned = find_banned_term(text)
            if banned is not None:
                return VLMNarrativeResult(
                    success=False, text=None,
                    failure_reason=f"VLM output discarded: contained disallowed clinical terminology ('{banned.strip()}')",
                )
            if not text:
                return VLMNarrativeResult(success=False, text=None, failure_reason="VLM returned empty output")
            return VLMNarrativeResult(success=True, text=text, failure_reason=None)
        except Exception as exc:  # noqa: BLE001
            return VLMNarrativeResult(success=False, text=None, failure_reason=f"{type(exc).__name__}: {exc}")
