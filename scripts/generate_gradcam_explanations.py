#!/usr/bin/env python3
"""
Generates Grad-CAM visual explanations + structured evidence for the
SELECTED model (Original Hybrid V2 + 2-point SWA), on a handful of
representative VALIDATION images. Read-only with respect to the
checkpoint (never modified) and the test set (never loaded -- this
script references only `val.csv`).

Target layer: model.cnn_branch.stage4 (see src/explainability/gradcam.py
docstring for the justification). Does not retrain, redesign, or change
the classifier in any way.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.gradcam import compute_gradcam, overlay_heatmap_on_image  # noqa: E402
from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2  # noqa: E402
from src.training.classifier_dataset import resolve_processed_image_path  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

logger = get_logger("generate_gradcam_explanations")

SELECTED_CKPT = PROJECT_ROOT / "outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt"
VAL_PREDICTIONS_CSV = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/threshold_calibration_analysis/val_predictions_selected_model.csv"
VIZ_OUT_DIR = PROJECT_ROOT / "outputs/visualizations/gradcam"
EVIDENCE_OUT_DIR = PROJECT_ROOT / "outputs/reports/structured_evidence"
EXPERIMENT_LOG_DIR = PROJECT_ROOT / "experiments/explainability_and_reporting/gradcam_pilot"

DEPLOYED_THRESHOLD = 0.5  # unchanged -- the 0.475 recommendation has NOT been applied, per instruction


def select_examples(df: pd.DataFrame, n_per_bucket: int = 2) -> pd.DataFrame:
    pred = (df["predicted_probability"] >= DEPLOYED_THRESHOLD).astype(int)
    df = df.copy()
    df["bucket"] = np.select(
        [(df.true_label == 1) & (pred == 1), (df.true_label == 0) & (pred == 0),
         (df.true_label == 1) & (pred == 0), (df.true_label == 0) & (pred == 1)],
        ["TP", "TN", "FN", "FP"], default="?",
    )
    rows = []
    for bucket in ("TP", "TN", "FN", "FP"):
        sub = df[df.bucket == bucket]
        if bucket in ("TP",):
            sub = sub.sort_values("predicted_probability", ascending=False)   # most confident TP
        elif bucket == "TN":
            sub = sub.sort_values("predicted_probability", ascending=True)    # most confident TN
        elif bucket == "FN":
            sub = sub.sort_values("predicted_probability", ascending=True)    # most confidently-wrong FN first
        elif bucket == "FP":
            sub = sub.sort_values("predicted_probability", ascending=False)   # most confidently-wrong FP first
        rows.append(sub.head(n_per_bucket))
    return pd.concat(rows, ignore_index=True)


def load_rgb_uint8(path: Path, target_size: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[0] != target_size or image.shape[1] != target_size:
        image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return image


def to_model_input(rgb_uint8: np.ndarray, mean, std) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(rgb_uint8)).permute(2, 0, 1).float() / 255.0
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    return (t - mean_t) / std_t


def main() -> int:
    VIZ_OUT_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_LOG_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config("configs/hybrid_cnn_vit_v2.yaml")
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    input_size = hcfg["input_size"]
    processed_dir = resolve_path(hcfg["processed_dir"])

    model = HybridCNNViTV2(
        img_size=hcfg["input_size"], cnn_base_channels=hcfg["cnn_base_channels"],
        vit_embed_dim=hcfg["vit_embed_dim"], vit_depth=hcfg["vit_depth"], vit_num_heads=hcfg["vit_num_heads"],
        vit_mlp_ratio=hcfg["vit_mlp_ratio"], vit_attn_dropout=hcfg["vit_attn_dropout"],
        vit_drop_path_rate=hcfg["vit_drop_path_rate"], head_hidden_dim=hcfg["head_hidden_dim"],
        head_dropout=hcfg["head_dropout"], initial_vit_gate=hcfg["initial_vit_gate"],
    ).to(device)
    ckpt = torch.load(SELECTED_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info("Loaded SELECTED checkpoint (Original Hybrid V2 + 2-point SWA): %s", SELECTED_CKPT)

    df = pd.read_csv(VAL_PREDICTIONS_CSV)
    examples = select_examples(df, n_per_bucket=2)
    logger.info("Selected %d representative validation images (2 each of TP/TN/FN/FP, threshold=%.2f, "
                "deployed threshold UNCHANGED, test set never loaded).", len(examples), DEPLOYED_THRESHOLD)

    evidence_records = []
    for _, row in examples.iterrows():
        img_path = resolve_processed_image_path(processed_dir, row["source_folder"], row["filename"])
        rgb = load_rgb_uint8(img_path, input_size)
        tensor = to_model_input(rgb, tuple(hcfg["normalize_mean"]), tuple(hcfg["normalize_std"]))

        result = compute_gradcam(model, tensor, model.cnn_branch.stage4, input_size=input_size)
        overlay = overlay_heatmap_on_image(rgb, result.heatmap)

        overlay_path = VIZ_OUT_DIR / f"{row['filename'].rsplit('.', 1)[0]}_gradcam.png"
        cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        # Simple, descriptive (not diagnostic-claiming) heatmap summary stats.
        hm = result.heatmap
        peak_y, peak_x = np.unravel_index(np.argmax(hm), hm.shape)
        high_activation_fraction = float((hm >= 0.7).mean())

        predicted_label_at_deployed_threshold = int(result.predicted_probability >= DEPLOYED_THRESHOLD)
        record = {
            "filename": row["filename"], "class_name": row["class_name"], "bucket": row["bucket"],
            "true_label": int(row["true_label"]),
            "predicted_probability_raw": result.predicted_probability,
            "predicted_probability_matches_saved_value": bool(
                abs(result.predicted_probability - row["predicted_probability"]) < 1e-4
            ),
            "deployed_threshold": DEPLOYED_THRESHOLD,
            "predicted_label_at_deployed_threshold": predicted_label_at_deployed_threshold,
            "gradcam_overlay_path": str(overlay_path.relative_to(PROJECT_ROOT)),
            "gradcam_summary": {
                "peak_activation_pixel_yx": [int(peak_y), int(peak_x)],
                "fraction_of_image_with_high_activation(>=0.7)": high_activation_fraction,
            },
        }
        evidence_records.append(record)
        logger.info("%s (%s/%s): prob=%.4f pred@0.5=%d gradcam->%s",
                    row["filename"], row["bucket"], row["class_name"],
                    result.predicted_probability, predicted_label_at_deployed_threshold, overlay_path.name)

    (EVIDENCE_OUT_DIR / "gradcam_pilot_structured_evidence.json").write_text(
        json.dumps({"selected_checkpoint": str(SELECTED_CKPT.relative_to(PROJECT_ROOT)),
                    "target_layer": "model.cnn_branch.stage4", "deployed_threshold": DEPLOYED_THRESHOLD,
                    "n_images": len(evidence_records), "records": evidence_records}, indent=2)
    )

    all_match = all(r["predicted_probability_matches_saved_value"] for r in evidence_records)
    logger.info("Sanity check — fresh forward-pass probabilities match the previously-saved CSV values "
                "for all %d images: %s", len(evidence_records), all_match)

    print(f"\nGenerated {len(evidence_records)} Grad-CAM overlays -> {VIZ_OUT_DIR}")
    print(f"Structured evidence -> {EVIDENCE_OUT_DIR / 'gradcam_pilot_structured_evidence.json'}")
    print(f"Probability sanity check (fresh forward pass vs. saved CSV): {'PASSED' if all_match else 'FAILED'}")
    return 0 if all_match else 1


if __name__ == "__main__":
    sys.exit(main())
