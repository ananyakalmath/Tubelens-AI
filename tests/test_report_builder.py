"""Unit tests for src/reporting/report_builder.py (Phase 6)."""

from __future__ import annotations

from pathlib import Path

from src.reporting.report_builder import ClassificationEvidence, build_report, generate_narrative_impression

TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "configs" / "report_template.yaml"


def _sample_evidence() -> ClassificationEvidence:
    return ClassificationEvidence(
        image_id="tb0584.png",
        predicted_probability_raw=0.9999,
        predicted_probability_calibrated=0.998,
        deployed_threshold=0.5,
        predicted_label="Active TB-related",
        gradcam_overlay_path="outputs/visualizations/gradcam/tb0584_gradcam.png",
        gradcam_summary={"peak_activation_pixel_yx": [80, 60], "fraction_of_image_with_high_activation(>=0.7)": 0.12},
        calibration_context={"brier_after": 0.0099, "ece_after": 0.0091},
    )


def test_build_report_contains_all_template_sections():
    report = build_report(_sample_evidence(), TEMPLATE_PATH)
    for title in ["Study Information", "Classification Summary", "Abnormality Localization",
                  "Visual Evidence (Grad-CAM)", "Confidence Assessment", "Narrative Impression", "Disclaimer"]:
        assert title in report


def test_localization_section_explicitly_not_fabricated():
    report = build_report(_sample_evidence(), TEMPLATE_PATH)
    assert "Not available" in report
    assert "empty module" in report or "not exposed at inference" in report


def test_narrative_impression_is_honest_placeholder_not_fabricated_text():
    text = generate_narrative_impression(_sample_evidence())
    assert "not generated" in text.lower()
    assert "vision-language model" in text.lower()


def test_classification_summary_uses_real_probability_values():
    evidence = _sample_evidence()
    report = build_report(evidence, TEMPLATE_PATH)
    assert "0.9999" in report
    assert "0.998" in report
    assert "Active TB-related" in report


def test_disclaimer_section_present_verbatim():
    report = build_report(_sample_evidence(), TEMPLATE_PATH)
    assert "NOT a clinical diagnostic output" in report


def test_extra_notes_appear_exactly_once_not_duplicated_per_section():
    evidence = _sample_evidence()
    evidence.extra_notes = ["ground truth: positive"]
    report = build_report(evidence, TEMPLATE_PATH)
    assert report.count("ground truth: positive") == 1


class _FakeVLMResult:
    def __init__(self, success, text=None, failure_reason=None):
        self.success, self.text, self.failure_reason = success, text, failure_reason


class _FakeVLMGenerator:
    def __init__(self, result):
        self._result = result

    def generate_spatial_description(self, path):
        return self._result


def test_narrative_uses_vlm_output_when_generator_succeeds():
    evidence = _sample_evidence()
    gen = _FakeVLMGenerator(_FakeVLMResult(True, text="concentrated in the upper-left area"))
    report = build_report(evidence, TEMPLATE_PATH, vlm_generator=gen)
    assert "AI-GENERATED NARRATIVE" in report
    assert "upper-left area" in report
    assert "not an independent diagnosis" in report.lower() or "not the classifier" in report.lower()


def test_narrative_falls_back_honestly_when_vlm_generator_fails():
    evidence = _sample_evidence()
    gen = _FakeVLMGenerator(_FakeVLMResult(False, failure_reason="model unavailable: OSError"))
    report = build_report(evidence, TEMPLATE_PATH, vlm_generator=gen)
    assert "Narrative impression not generated" in report
    assert "model unavailable: OSError" in report
    assert "AI-GENERATED NARRATIVE" not in report
