#!/usr/bin/env python3
"""
Live conference demo for the frozen Hybrid CNN-ViT V2 (SWA) TB classifier.

Three tabs, all backed by real project artifacts (no mocked numbers):
  1. How it was built   -- the pipeline: TBX11K -> preprocessing -> Hybrid
     CNN-ViT V2 architecture -> SWA -> frozen test evaluation -> prevalence
     correction -> 5-fold CV. Narration material, not just a diagram.
  2. Live demo           -- run the actual checkpoint on an uploaded X-ray
     or a labeled TBX11K test example, with an "under the hood" breakdown
     (CNN branch, ViT branch, learned fusion gate, final prediction) using
     the model's real intermediate tensors via return_extras.
  3. Results             -- the four frozen evaluation artifacts: test
     metrics + confusion matrix, Rogan-Gladen prevalence estimate, the
     method-comparison evidence that justified it, and the 5-fold CV
     summary.

This is a demo surface, not a diagnostic tool: predictions are not
clinical advice.

Usage:
    streamlit run scripts/demo_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2  # noqa: E402
from src.utils.config import load_config  # noqa: E402

CKPT_PATH = PROJECT_ROOT / "outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt"
TEST_METRICS_PATH = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/final_evaluation_swa_model/test_metrics.json"
PREVALENCE_PATH = PROJECT_ROOT / "experiments/prevalence_estimation/frozen_method_test_evaluation.json"
METHOD_COMPARISON_PATH = PROJECT_ROOT / "experiments/prevalence_estimation/cross_fit_method_comparison/cross_fit_comparison_metrics.json"
CV_SUMMARY_PATH = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/cross_validation/cv_summary.json"
TEST_MANIFEST_PATH = PROJECT_ROOT / "data/splits/tbx11k_binary_v1_with_test/test.csv"
PROCESSED_DIR = PROJECT_ROOT / "data/processed/tbx11k_binary_v1"
N_EXAMPLES_PER_CLASS = 3

st.set_page_config(page_title="Tubelens Demo", page_icon="\U0001FAC1", layout="wide")

st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap">
<style>
:root{
  --ink:#16231d; --ink-soft:#526059; --accent:#0e6e5c; --accent-soft:#dcefe9;
  --good:#1e7a4c; --good-soft:#e1f1e7; --critical:#ae4530; --critical-soft:#f6e3dd;
  --warn:#9c6b1f; --warn-soft:#f5ead2; --line:#dce3dd;
}
@media (prefers-color-scheme: dark){
  :root{ --ink:#e7eeea; --ink-soft:#9fb0a8; --accent:#3fbfa0; --accent-soft:#1c3832;
         --good:#4cae7d; --good-soft:#163024; --critical:#e07a5f; --critical-soft:#341f17;
         --warn:#d9a441; --warn-soft:#332710; --line:#2a3832; }
}
html, body, [class*="css"]  { font-family: "IBM Plex Sans", sans-serif; }
h1, h2, h3 { font-family: "Source Serif 4", Georgia, serif !important; }
.tl-eyebrow{ font-family:"IBM Plex Mono",monospace; font-size:11.5px; letter-spacing:0.09em;
  text-transform:uppercase; color:var(--accent); }
.tl-pill{ display:inline-flex; align-items:center; gap:7px; font-family:"IBM Plex Mono",monospace;
  font-size:13px; letter-spacing:0.02em; padding:6px 14px; border-radius:999px; font-weight:600; }
.tl-pill.pos{ background:var(--critical-soft); color:var(--critical); }
.tl-pill.neg{ background:var(--good-soft); color:var(--good); }
.tl-metrics{ font-family:"IBM Plex Mono",monospace; font-size:12.5px; color:var(--ink-soft);
  display:flex; gap:18px; flex-wrap:wrap; margin-top:6px; }
.tl-metrics b{ color:var(--ink); }
.tl-step{ border-left:3px solid var(--accent); padding:2px 0 2px 14px; margin-bottom:14px; }
.tl-step .n{ font-family:"IBM Plex Mono",monospace; font-size:11px; color:var(--accent); }
.tl-step .t{ font-weight:600; font-size:15px; }
.tl-internal{ font-family:"IBM Plex Mono",monospace; font-size:13px; color:var(--ink-soft);
  background:var(--accent-soft); border-radius:8px; padding:10px 14px; margin:4px 0; }
.tl-internal b{ color:var(--ink); }
.tl-verdict{ display:inline-flex; font-family:"IBM Plex Mono",monospace; font-size:10.5px;
  letter-spacing:0.03em; text-transform:uppercase; padding:3px 9px; border-radius:5px; }
.tl-verdict.sel{ background:var(--good-soft); color:var(--good); }
.tl-verdict.rej{ background:var(--critical-soft); color:var(--critical); }
.tl-verdict.flag{ background:var(--warn-soft); color:var(--warn); }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- loaders
@st.cache_resource(show_spinner="Loading frozen checkpoint...")
def load_model() -> tuple[torch.nn.Module, str]:
    cfg = load_config(PROJECT_ROOT / "configs" / "hybrid_cnn_vit_v2.yaml")
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = HybridCNNViTV2(
        img_size=hcfg["input_size"], cnn_base_channels=hcfg["cnn_base_channels"],
        vit_embed_dim=hcfg["vit_embed_dim"], vit_depth=hcfg["vit_depth"], vit_num_heads=hcfg["vit_num_heads"],
        vit_mlp_ratio=hcfg["vit_mlp_ratio"], vit_attn_dropout=hcfg["vit_attn_dropout"],
        vit_drop_path_rate=hcfg["vit_drop_path_rate"], head_hidden_dim=hcfg["head_hidden_dim"],
        head_dropout=hcfg["head_dropout"], initial_vit_gate=hcfg["initial_vit_gate"],
    ).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, device


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


@st.cache_data
def load_examples() -> list[dict]:
    df = pd.read_csv(TEST_MANIFEST_PATH, dtype={"duplicate_group_id": str})
    examples = []
    for label in ("positive", "negative"):
        rows = df[df["binary_label"] == label].head(N_EXAMPLES_PER_CLASS)
        for _, row in rows.iterrows():
            resolved = None
            for subtree in ("train", "val"):
                candidate = PROCESSED_DIR / subtree / row["source_folder"] / row["filename"]
                if candidate.is_file():
                    resolved = candidate
                    break
            if resolved is not None:
                examples.append({
                    "label": "TB" if label == "positive" else "Not TB",
                    "filename": row["filename"],
                    "path": resolved,
                })
    return examples


def preprocess(image_rgb: np.ndarray) -> torch.Tensor:
    resized = cv2.resize(image_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor((0.5, 0.5, 0.5)).view(3, 1, 1)
    std = torch.tensor((0.5, 0.5, 0.5)).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


def run_inference_detailed(image_rgb: np.ndarray) -> dict:
    """Runs the real forward pass branch-by-branch so the demo can show
    the CNN branch, ViT branch, learned fusion gate, and final head
    output as separate, genuinely-computed steps."""
    model, device = load_model()
    batch = preprocess(image_rgb).to(device)
    with torch.no_grad():
        cnn_feat = model.cnn_branch(batch)
        vit_feat = model.vit_branch(batch)
        fused, gate, vit_norm_feat = model.fusion(cnn_feat, vit_feat)
        main_logits = model.head(fused)
        aux_logits = model.aux_vit_head(vit_norm_feat).squeeze(-1)
    return {
        "main_prob": torch.sigmoid(main_logits).item(),
        "vit_only_prob": torch.sigmoid(aux_logits).item(),
        "gate": gate.item(),
        "cnn_feat_std": cnn_feat.std().item(),
        "vit_feat_std": vit_feat.std().item(),
    }


metrics = load_json(TEST_METRICS_PATH)

st.markdown('<div class="tl-eyebrow">Frozen checkpoint &middot; TBX11K</div>', unsafe_allow_html=True)
st.title("Tubelens")
st.caption("Hybrid CNN-ViT V2 (SWA) tuberculosis screener — build, demo, and results in one place. Not a diagnostic tool.")

tab_build, tab_demo, tab_results = st.tabs(["How it was built", "Live demo", "Results"])

# ============================================================= TAB 1
with tab_build:
    st.markdown("### Pipeline")
    steps = [
        ("01", "Preprocess TBX11K",
         "6,608 chest X-rays, deduplicated by MD5/perceptual hash, resized to 224x224, "
         "relabeled into binary Active-TB vs. non-TB from the dataset's XML bounding boxes."),
        ("02", "Hybrid CNN-ViT V2 architecture",
         "Two independent branches on the same 224x224 input: a CNN branch (32 base channels) "
         "for local texture, and a ViT branch (embed dim 192, depth 6, 3 heads) for global structure. "
         "V1 showed the ViT branch alone reaches 0.87 PR-AUC, but collapses to ~0.12 when jointly "
         "trained undiluted — V2 exists to fix that."),
        ("03", "Gated fusion",
         "Each branch's pooled feature is LayerNorm'd (fixing a ~80x raw-scale mismatch — CNN std "
         "~0.385 vs. ViT std ~0.0049), then a learnable per-sample gate controls how much of the "
         "normalized ViT feature reaches the classifier head. The gate starts CNN-dominant "
         "(~0.12) and is free to move during training; an auxiliary head on the raw ViT feature "
         "gives it a direct gradient signal during training only."),
        ("04", "Stochastic Weight Averaging",
         "The deployed checkpoint averages 2 late-training checkpoints (SWA) rather than taking a "
         "single best-epoch snapshot, for a flatter, less overfit minimum."),
        ("05", "Freeze, then test once",
         "Decision threshold (0.5) is fixed from validation predictions only, written to disk "
         "before the 944-image held-out test set is loaded. Test labels are used only to compute "
         "metrics at that frozen threshold — never to pick or adjust it."),
        ("06", "Correct population prevalence",
         "Raw classifier output over-/under-estimates true prevalence under imperfect "
         "sensitivity/specificity. A Rogan-Gladen correction is applied — the specific variant was "
         "chosen on a validation-only 2-fold cross-fit, before the test set was touched for this "
         "either."),
        ("07", "5-fold cross-validation",
         "StratifiedGroupKFold over the 5,664-image train partition only, to check the frozen "
         "test result isn't a lucky split."),
    ]
    for n, t, d in steps:
        st.markdown(f'<div class="tl-step"><div class="n">{n}</div><div class="t">{t}</div><div>{d}</div></div>', unsafe_allow_html=True)

# ============================================================= TAB 2
with tab_demo:
    with st.sidebar:
        st.markdown("### Frozen test-set performance")
        st.markdown(f"""
        <div class="tl-metrics">
          <span><b>{metrics['roc_auc']:.4f}</b> ROC-AUC</span>
          <span><b>{metrics['pr_auc']:.4f}</b> PR-AUC</span>
          <span><b>{metrics['recall_sensitivity']*100:.1f}%</b> sensitivity</span>
          <span><b>{metrics['specificity']*100:.1f}%</b> specificity</span>
        </div>
        """, unsafe_allow_html=True)
        st.divider()
        st.caption(f"Checkpoint: `{CKPT_PATH.name}`")

    st.subheader("Try it")
    examples = load_examples()
    example_labels = ["Upload my own image"] + [f"{e['label']} — {e['filename']} (test-set example)" for e in examples]
    choice = st.selectbox("Image source", example_labels)
    show_internals = st.checkbox("Show model internals (for narrating the pipeline)", value=True)

    image_rgb, ground_truth, source_name = None, None, None

    if choice == "Upload my own image":
        uploaded = st.file_uploader("Chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            file_bytes = np.frombuffer(uploaded.read(), np.uint8)
            bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            source_name = uploaded.name
    else:
        idx = example_labels.index(choice) - 1
        example = examples[idx]
        bgr = cv2.imread(str(example["path"]), cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ground_truth = example["label"]
        source_name = example["filename"]

    if image_rgb is not None:
        col1, col2 = st.columns([1, 1.1])
        with col1:
            st.image(image_rgb, caption=source_name, width="stretch")
        with col2:
            result = run_inference_detailed(image_rgb)
            prob = result["main_prob"]
            is_tb = prob >= 0.5
            pill_class = "pos" if is_tb else "neg"
            pill_text = "TB suspected" if is_tb else "Not TB"
            st.markdown(f'<span class="tl-pill {pill_class}">{pill_text}</span>', unsafe_allow_html=True)
            st.write("")
            st.progress(min(max(prob, 0.0), 1.0), text=f"P(TB) = {prob:.4f}")
            st.caption("Decision threshold: 0.5 (frozen, not tuned per-image)")
            if ground_truth is not None:
                correct = (ground_truth == "TB") == is_tb
                st.markdown(
                    f"Ground truth: **{ground_truth}** — {'matches prediction' if correct else 'does not match prediction'}",
                    unsafe_allow_html=True,
                )

        if show_internals:
            st.divider()
            st.markdown("**Under the hood** — the same forward pass, split by branch:")
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                st.markdown(f"""<div class="tl-internal">
                <b>CNN branch</b><br>feature std: {result['cnn_feat_std']:.3f}<br>
                sees local texture/edges</div>""", unsafe_allow_html=True)
            with ic2:
                st.markdown(f"""<div class="tl-internal">
                <b>ViT branch</b><br>feature std: {result['vit_feat_std']:.4f}<br>
                ViT-only P(TB): {result['vit_only_prob']:.4f}</div>""", unsafe_allow_html=True)
            with ic3:
                st.markdown(f"""<div class="tl-internal">
                <b>Fusion gate</b><br>ViT weight: {result['gate']:.3f}<br>
                (starts at ~0.12, learned from there)</div>""", unsafe_allow_html=True)
            st.caption(
                "The gate controls how much of the ViT branch's (normalized) opinion reaches the "
                "final head alongside the CNN branch's — it's why the ViT-only probability above "
                "can disagree with the final fused prediction."
            )
    else:
        st.info("Pick a test-set example above, or upload a chest X-ray, to run the model.")

# ============================================================= TAB 3
with tab_results:
    st.markdown("### 01 — Classification performance, frozen test set (n=944)")
    st.caption("Single evaluation on the 944-image held-out partition. Bootstrap 95% CIs: 5,000 stratified resamples, seed 42.")
    rcol1, rcol2 = st.columns([1.3, 1])
    with rcol1:
        metrics_df = pd.DataFrame([
            {"Metric": "ROC-AUC", "Value": f"{metrics['roc_auc']:.4f}", "95% CI": f"{metrics['bootstrap_95ci']['roc_auc']['ci95'][0]:.4f} – {metrics['bootstrap_95ci']['roc_auc']['ci95'][1]:.4f}"},
            {"Metric": "PR-AUC", "Value": f"{metrics['pr_auc']:.4f}", "95% CI": f"{metrics['bootstrap_95ci']['pr_auc']['ci95'][0]:.4f} – {metrics['bootstrap_95ci']['pr_auc']['ci95'][1]:.4f}"},
            {"Metric": "Accuracy", "Value": f"{metrics['accuracy']*100:.2f}%", "95% CI": "—"},
            {"Metric": "Precision", "Value": f"{metrics['precision']*100:.2f}%", "95% CI": "—"},
            {"Metric": "Recall / sensitivity", "Value": f"{metrics['recall_sensitivity']*100:.2f}%", "95% CI": "—"},
            {"Metric": "Specificity", "Value": f"{metrics['specificity']*100:.2f}%", "95% CI": "—"},
            {"Metric": "F1", "Value": f"{metrics['f1']:.4f}", "95% CI": "—"},
        ])
        st.dataframe(metrics_df, hide_index=True, width="stretch")
    with rcol2:
        cm = metrics["confusion_matrix"]
        cm_df = pd.DataFrame([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]],
                              index=["Actual +", "Actual −"], columns=["Pred +", "Pred −"])
        st.dataframe(cm_df, width="stretch")
        st.caption(f"{cm['fn']} missed TB cases, {cm['fp']} false alarms, out of {metrics['n_total']} radiographs.")

    st.markdown("### 02 — Population prevalence estimate (Rogan-Gladen)")
    prevalence = load_json(PREVALENCE_PATH)
    r = prevalence["frozen_method_test_result"]
    pcol1, pcol2, pcol3, pcol4 = st.columns(4)
    pcol1.metric("True prevalence", "8.05%")
    pcol2.metric("RG estimate", f"{r['estimate']*100:.2f}%")
    pcol3.metric("Signed rel. error", f"{r['signed_relative_error']*100:+.2f}%")
    pcol4.metric("PEA score", f"{r['PEA_score']:.4f}")
    st.caption(f"95% CI: {r['bootstrap_95ci'][0]*100:.2f}% – {r['bootstrap_95ci'][1]*100:.2f}%")

    st.markdown("### 03 — Method comparison (validation cross-fit, selection evidence)")
    comparison = load_json(METHOD_COMPARISON_PATH)["summary"]
    rows = [
        ("1 · Rogan-Gladen @ 0.5", comparison["method1_rg_0.5"], "sel", "Frozen"),
        ("2 · RG, Youden-optimal", comparison["method2_rg_youden_optimal"], "rej", "Rejected"),
        ("3 · RG @ 0.475", comparison["method3_rg_0.475_NOT_INDEPENDENT"], "flag", "Not independent"),
        ("4 · Saerens EM", comparison["method4_saerens_em"], "rej", "Rejected"),
    ]
    comp_df = pd.DataFrame([{
        "Method": name,
        "Avg abs. rel. error": f"{d['average_absolute_relative_error_pct']:.3f}%",
        "Avg PEA": f"{d['average_PEA']:.4f}",
        "Outcome": outcome,
    } for name, d, _, outcome in rows])
    st.dataframe(comp_df, hide_index=True, width="stretch")
    st.caption(
        "Method 2's threshold swung from 0.704 to 0.314 depending on which half calibrated it — "
        "overfitting a ~827/825-image split, not a better operating point. Method 3 matches "
        "method 1 only because its threshold was fit on the full validation set including the "
        "eval half shown here."
    )

    st.markdown("### 04 — 5-fold cross-validation (train partition)")
    cv = load_json(CV_SUMMARY_PATH)
    cv_rows = [{
        "Fold": str(f["fold"]), "PR-AUC": f"{f['pr_auc']:.4f}", "ROC-AUC": f"{f['roc_auc']:.4f}",
        "Accuracy": f"{f['accuracy']*100:.2f}%", "Precision": f"{f['precision']*100:.2f}%",
        "Recall": f"{f['recall']*100:.2f}%", "Specificity": f"{f['specificity']*100:.2f}%", "F1": f"{f['f1']:.4f}",
    } for f in cv["cross_validation_summary"]["per_fold"]]
    s = cv["cross_validation_summary"]
    cv_rows.append({
        "Fold": "Mean±SD", "PR-AUC": f"{s['pr_auc_mean']:.4f}±{s['pr_auc_std']:.4f}",
        "ROC-AUC": f"{s['roc_auc_mean']:.4f}±{s['roc_auc_std']:.4f}",
        "Accuracy": f"{s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
        "Precision": f"{s['precision_mean']*100:.2f}±{s['precision_std']*100:.2f}%",
        "Recall": f"{s['recall_mean']*100:.2f}±{s['recall_std']*100:.2f}%",
        "Specificity": f"{s['specificity_mean']*100:.2f}±{s['specificity_std']*100:.2f}%",
        "F1": f"{s['f1_mean']:.4f}±{s['f1_std']:.4f}",
    })
    cv_rows.append({
        "Fold": "Test ref. (n=944)", "PR-AUC": f"{metrics['pr_auc']:.4f}", "ROC-AUC": f"{metrics['roc_auc']:.4f}",
        "Accuracy": f"{metrics['accuracy']*100:.2f}%", "Precision": f"{metrics['precision']*100:.2f}%",
        "Recall": f"{metrics['recall_sensitivity']*100:.2f}%", "Specificity": f"{metrics['specificity']*100:.2f}%",
        "F1": f"{metrics['f1']:.4f}",
    })
    st.dataframe(pd.DataFrame(cv_rows), hide_index=True, width="stretch")
    st.caption("Precision is the volatile metric across folds (65–91%, ~90 positives per fold); recall and specificity stay tight.")
