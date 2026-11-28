#!/usr/bin/env python3
"""
Generates one structured, evidence-grounded report per image, from the
Grad-CAM structured-evidence JSON produced by
scripts/generate_gradcam_explanations.py (which must be run first). Pure
template-filling -- no model inference, no VLM call. Read-only with
respect to the checkpoint and the test set (neither is touched here).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.reporting.report_builder import ClassificationEvidence, build_report  # noqa: E402

TEMPLATE_PATH = PROJECT_ROOT / "configs/report_template.yaml"
EVIDENCE_PATH = PROJECT_ROOT / "outputs/reports/structured_evidence/gradcam_pilot_structured_evidence.json"
CALIBRATION_METRICS_PATH = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/threshold_calibration_analysis/threshold_calibration_metrics.json"
REPORTS_OUT_DIR = PROJECT_ROOT / "outputs/reports/generated"


def main() -> int:
    if not EVIDENCE_PATH.is_file():
        print(f"STOPPED: {EVIDENCE_PATH} not found -- run scripts/generate_gradcam_explanations.py first.", file=sys.stderr)
        return 1
    REPORTS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    evidence_data = json.loads(EVIDENCE_PATH.read_text())
    calibration = json.loads(CALIBRATION_METRICS_PATH.read_text())["temperature_scaling"]
    calibration_context = {"brier_after": calibration["brier_score"]["after"], "ece_after": calibration["ece_10bin"]["after"]}
    T = calibration["fitted_temperature"]

    written = []
    for rec in evidence_data["records"]:
        prob = rec["predicted_probability_raw"]
        import math
        logit = math.log(prob / (1 - prob)) if 0 < prob < 1 else (50.0 if prob >= 1 else -50.0)
        calibrated_prob = 1 / (1 + math.exp(-logit / T))

        evidence = ClassificationEvidence(
            image_id=rec["filename"],
            predicted_probability_raw=prob,
            predicted_probability_calibrated=calibrated_prob,
            deployed_threshold=rec["deployed_threshold"],
            predicted_label="Active TB-related" if rec["predicted_label_at_deployed_threshold"] == 1 else "Non-TB",
            gradcam_overlay_path=rec["gradcam_overlay_path"],
            gradcam_summary=rec["gradcam_summary"],
            calibration_context=calibration_context,
            extra_notes=[f"Ground-truth label for this pilot image (val set, known from the dataset split, "
                         f"NOT used by the model at inference): {'positive (Active TB-related)' if rec['true_label'] == 1 else 'negative (Non-TB)'}"],
        )
        report_md = build_report(evidence, TEMPLATE_PATH)
        out_path = REPORTS_OUT_DIR / f"{rec['filename'].rsplit('.', 1)[0]}_report.md"
        out_path.write_text(report_md)
        written.append(str(out_path.relative_to(PROJECT_ROOT)))

    print(f"Wrote {len(written)} structured reports to {REPORTS_OUT_DIR}")
    for w in written:
        print(" -", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
