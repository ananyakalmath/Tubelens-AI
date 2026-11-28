"""Unit tests for src/reporting/vlm_narrative.py (Phase 6).

Deliberately does NOT load the real SmolVLM model in these tests (slow,
~500MB download/load) -- the memory-guard and safety-filter logic are
each extracted into standalone, directly-testable units for exactly this
reason. A separate, manual integration check (not part of the fast test
suite) confirmed the real model loads and runs on this machine -- see the
development log.
"""

from __future__ import annotations

from unittest.mock import patch

from src.reporting.vlm_narrative import (
    MIN_AVAILABLE_MB_TO_ATTEMPT_LOAD,
    SmolVLMNarrativeGenerator,
    find_banned_term,
)


def test_find_banned_term_detects_disallowed_clinical_language():
    assert find_banned_term("The findings are consistent with tuberculosis.") == "tuberculosis"
    assert find_banned_term("There is a nodule in the upper lobe.") == "nodule"


def test_find_banned_term_allows_clean_spatial_description():
    assert find_banned_term("The warm-colored region is concentrated in the upper-left area.") is None


def test_generator_aborts_before_load_when_memory_insufficient():
    gen = SmolVLMNarrativeGenerator()
    with patch.object(gen, "_memory_snapshot_mb", return_value=MIN_AVAILABLE_MB_TO_ATTEMPT_LOAD - 1):
        available, reason = gen.is_available()
    assert available is False
    assert "insufficient available memory" in reason
    # Confirms the memory guard runs BEFORE any import/load is attempted (no model/processor set).
    assert gen._model is None and gen._processor is None


def test_generator_reports_unavailable_on_import_or_load_failure():
    gen = SmolVLMNarrativeGenerator()
    with patch.object(gen, "_memory_snapshot_mb", return_value=10_000.0):
        with patch("transformers.AutoProcessor.from_pretrained", side_effect=OSError("network unreachable")):
            available, reason = gen.is_available()
    assert available is False
    assert "OSError" in reason


def test_generate_spatial_description_falls_back_when_unavailable():
    gen = SmolVLMNarrativeGenerator()
    with patch.object(gen, "_memory_snapshot_mb", return_value=1.0):
        result = gen.generate_spatial_description("does_not_matter.png")
    assert result.success is False
    assert result.text is None
    assert result.failure_reason is not None


def test_load_is_only_attempted_once_even_if_called_repeatedly():
    gen = SmolVLMNarrativeGenerator()
    with patch.object(gen, "_memory_snapshot_mb", return_value=1.0) as mock_mem:
        gen.is_available()
        gen.is_available()
        gen.generate_spatial_description("x.png")
    assert mock_mem.call_count == 1  # _ensure_loaded short-circuits after the first attempt
