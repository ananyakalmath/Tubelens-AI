"""
Unit tests for src/training/classifier_trainer_v2.py (Prompt 22):
monitoring instrumentation, checkpoint resume, and a regression test for
the MPS scaled_dot_product_attention/dropout-under-no_grad issue found
while smoke-testing this module (see `_run_epoch_train`'s monitoring
block, which now toggles eval()/train() around the no-grad feature
extraction rather than calling the ViT branch under no_grad while still
in train() mode).
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset

from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2
from src.training.classifier_trainer_v2 import HybridV2Trainer


class _TinyDataset(Dataset):
    def __init__(self, n=8):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        torch.manual_seed(idx)
        return {"image": torch.randn(3, 224, 224), "label": torch.tensor(float(idx % 2))}


def _make_loader(n=8, batch_size=4):
    return DataLoader(_TinyDataset(n), batch_size=batch_size, shuffle=False, drop_last=True)


def test_run_epoch_train_does_not_raise_under_no_grad_monitoring_block():
    """Regression test: the per-batch monitoring block used to call
    self.model.vit_branch(images) under torch.no_grad() while the model
    was still in train() mode, which crashes on MPS (SDPA does not
    support dropout under no_grad there). Must run cleanly regardless of
    device/backend."""
    model = HybridCNNViTV2(cnn_base_channels=8, vit_embed_dim=32, vit_depth=2, vit_num_heads=2)
    trainer = HybridV2Trainer(model=model, device="cpu", pos_weight=1.0, total_epochs=1,
                               checkpoint_dir="/tmp/_unused_test_ckpt_dir", experiment_name="regression_test")
    stats = trainer._run_epoch_train(_make_loader())
    assert "cnn_feature_std" in stats and "vit_feature_std_pre_norm" in stats


def test_run_epoch_train_restores_train_mode_after_monitoring_block():
    model = HybridCNNViTV2(cnn_base_channels=8, vit_embed_dim=32, vit_depth=2, vit_num_heads=2)
    trainer = HybridV2Trainer(model=model, device="cpu", pos_weight=1.0, total_epochs=1,
                               checkpoint_dir="/tmp/_unused_test_ckpt_dir", experiment_name="regression_test2")
    trainer._run_epoch_train(_make_loader())
    assert trainer.model.training is True


def test_fit_produces_monitoring_fields_every_epoch(tmp_path):
    model = HybridCNNViTV2(cnn_base_channels=8, vit_embed_dim=32, vit_depth=2, vit_num_heads=2)
    trainer = HybridV2Trainer(model=model, device="cpu", pos_weight=1.0, total_epochs=2,
                               checkpoint_dir=tmp_path, experiment_name="monitor_test", early_stopping_patience=99)
    history = trainer.fit(_make_loader(), _make_loader())
    assert len(history) == 2
    for record in history:
        assert record.gate_mean >= 0.0 and record.gate_mean <= 1.0
        assert record.cnn_grad_norm >= 0.0
        assert record.vit_grad_norm >= 0.0
        assert record.vit_feature_std_pre_norm >= 0.0


def test_v2_checkpoint_resume_restores_state(tmp_path):
    model1 = HybridCNNViTV2(cnn_base_channels=8, vit_embed_dim=32, vit_depth=2, vit_num_heads=2)
    trainer1 = HybridV2Trainer(model=model1, device="cpu", pos_weight=1.0, total_epochs=3,
                                checkpoint_dir=tmp_path, experiment_name="resume_v2_test",
                                early_stopping_patience=99)
    trainer1.fit(_make_loader(), _make_loader())
    assert len(trainer1.history) == 3

    model2 = HybridCNNViTV2(cnn_base_channels=8, vit_embed_dim=32, vit_depth=2, vit_num_heads=2)
    trainer2 = HybridV2Trainer(model=model2, device="cpu", pos_weight=1.0, total_epochs=3,
                                checkpoint_dir=tmp_path, experiment_name="resume_v2_test",
                                early_stopping_patience=99)
    resumed_epoch = trainer2.load_checkpoint_for_resume(tmp_path / "resume_v2_test_last.pt")
    assert resumed_epoch == 2
    assert len(trainer2.history) == 3


def test_compute_class_separation_detects_strong_vs_weak_separation():
    from src.training.classifier_trainer_v2 import compute_class_separation
    import numpy as np

    rng = np.random.RandomState(0)
    labels = np.array([0] * 50 + [1] * 50)
    strongly_separated = np.concatenate([rng.randn(50, 10) - 3, rng.randn(50, 10) + 3])
    weakly_separated = rng.randn(100, 10) * 5  # labels uncorrelated with features

    strong_sep = compute_class_separation(strongly_separated, labels)
    weak_sep = compute_class_separation(weakly_separated, labels)
    assert strong_sep > weak_sep * 5


def test_detect_sustained_vit_deterioration_flags_real_decline():
    from src.training.classifier_trainer_v2 import detect_sustained_vit_deterioration

    declining = [0.30, 0.28, 0.20, 0.15, 0.10, 0.08]  # sustained, steep decline
    assert detect_sustained_vit_deterioration(declining, window=5, ratio_threshold=0.3) is True


def test_detect_sustained_vit_deterioration_does_not_flag_healthy_noise():
    from src.training.classifier_trainer_v2 import detect_sustained_vit_deterioration

    noisy_but_stable = [0.30, 0.32, 0.29, 0.31, 0.30, 0.33, 0.29]
    assert detect_sustained_vit_deterioration(noisy_but_stable, window=5, ratio_threshold=0.3) is False


def test_detect_sustained_vit_deterioration_requires_minimum_history():
    from src.training.classifier_trainer_v2 import detect_sustained_vit_deterioration

    assert detect_sustained_vit_deterioration([0.3, 0.1], window=5) is False


def test_run_epoch_eval_returns_dict_with_branch_metrics_and_separation():
    from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2
    from src.training.classifier_trainer_v2 import HybridV2Trainer

    model = HybridCNNViTV2(cnn_base_channels=8, vit_embed_dim=32, vit_depth=2, vit_num_heads=2)
    trainer = HybridV2Trainer(model=model, device="cpu", pos_weight=1.0, total_epochs=1,
                               checkpoint_dir="/tmp/_unused_test_ckpt_dir3", experiment_name="eval_dict_test")
    eval_stats = trainer._run_epoch_eval(_make_loader())
    for key in ["val_loss", "main_metrics", "val_pr_auc_vit_branch", "val_pr_auc_cnn_branch",
                "cnn_feature_std_val", "vit_feature_std_pre_norm_val", "vit_feature_std_post_norm_val",
                "cnn_class_separation_val", "vit_class_separation_val"]:
        assert key in eval_stats


def test_fit_epoch_record_includes_collapse_warning_field(tmp_path):
    from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2
    from src.training.classifier_trainer_v2 import HybridV2Trainer

    model = HybridCNNViTV2(cnn_base_channels=8, vit_embed_dim=32, vit_depth=2, vit_num_heads=2)
    trainer = HybridV2Trainer(model=model, device="cpu", pos_weight=1.0, total_epochs=2,
                               checkpoint_dir=tmp_path, experiment_name="collapse_field_test",
                               early_stopping_patience=99)
    history = trainer.fit(_make_loader(), _make_loader())
    for record in history:
        assert isinstance(record.vit_collapse_warning, bool)
        assert isinstance(record.val_pr_auc_vit_branch, float)
        assert isinstance(record.val_pr_auc_cnn_branch, float)
