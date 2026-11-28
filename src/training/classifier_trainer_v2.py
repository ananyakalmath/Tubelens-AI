"""
Training loop for Hybrid CNN-ViT V2 (Prompt 22/23) - adds auxiliary ViT
supervision, per-branch learning-rate/weight-decay groups, and extensive
per-epoch monitoring of feature variance (raw AND normalized), gradient
norms, gate behavior, class separation, and per-branch validation
metrics, directly targeting the V1 diagnostic's root-cause finding (ViT
branch representation collapse during joint training) and the explicit
monitoring requirements for the full V2 run (Prompt 23).

Model selection and early stopping still use validation PR-AUC on the
MAIN (fused) head only (the auxiliary head is a training-time aid /
monitoring probe, not part of the task metric) - same convention as V1's
ClassifierTrainer, which this module deliberately does not modify (V1 is
preserved as-is; see src/training/classifier_trainer.py).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.classifier_metrics import compute_metrics_at_threshold
from src.utils.training_helpers import memory_snapshot, warmup_cosine_lr_lambda
from src.utils.logging_utils import get_logger

logger = get_logger("src.training.classifier_trainer_v2", log_to_file=False)


class TrainingHaltedSafely(Exception):
    """Raised when the trainer stops itself due to measured memory
    pressure - a deliberate safety stop, not a crash."""


@dataclass
class EpochRecordV2:
    epoch: int
    train_loss: float
    train_main_loss: float
    train_aux_loss: float
    val_loss: float
    val_accuracy: float
    val_precision: float
    val_recall: float
    val_specificity: float
    val_f1: float
    val_roc_auc: float
    val_pr_auc: float
    # Per-branch validation PR-AUC, computed from the SAME trained model
    # every epoch (no extra probe fitting): the auxiliary head gives a
    # direct ViT-branch-alone metric; the CNN-branch-alone metric is
    # obtained by zeroing the gated ViT contribution before the main head
    # (same ablation technique used in the V1 diagnostic, now tracked
    # live during V2 training rather than only post-hoc).
    val_pr_auc_vit_branch: float
    val_pr_auc_cnn_branch: float
    cnn_lr: float
    vit_lr: float
    # TRAIN-side feature stats (per-batch, averaged over the epoch).
    cnn_feature_std: float
    vit_feature_std_pre_norm: float
    vit_feature_std_post_norm: float
    # VAL-side feature stats + class separation (computed once per epoch
    # over the full validation set) - the primary "did it collapse again"
    # signal, since it is unaffected by train-time dropout/augmentation
    # noise and is measured on data never used for gradient updates.
    cnn_feature_std_val: float
    vit_feature_std_pre_norm_val: float
    vit_feature_std_post_norm_val: float
    cnn_class_separation_val: float
    vit_class_separation_val: float
    gate_mean: float
    gate_std: float
    cnn_grad_norm: float
    vit_grad_norm: float
    system_available_mb: float | None
    vit_collapse_warning: bool


def build_param_groups_v2(model: nn.Module, cnn_lr: float, cnn_wd: float,
                           vit_lr: float, vit_wd: float,
                           other_lr: float, other_wd: float) -> list[dict]:
    """Three parameter groups with INDEPENDENT learning rates AND weight
    decays: cnn_branch.*, vit_branch.*, everything else (fusion LayerNorms
    + gate + head + aux head)."""
    cnn_params, vit_params, other_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("cnn_branch."):
            cnn_params.append(param)
        elif name.startswith("vit_branch."):
            vit_params.append(param)
        else:
            other_params.append(param)
    return [
        {"params": cnn_params, "lr": cnn_lr, "weight_decay": cnn_wd},
        {"params": vit_params, "lr": vit_lr, "weight_decay": vit_wd},
        {"params": other_params, "lr": other_lr, "weight_decay": other_wd},
    ]


def compute_branch_grad_norms(model: nn.Module) -> dict:
    """L2 norm of gradients, computed SEPARATELY for cnn_branch and
    vit_branch parameters. Must be called AFTER loss.backward() and
    BEFORE optimizer.zero_grad()/step() to reflect this step's gradient."""
    cnn_sq, vit_sq = 0.0, 0.0
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        g_norm_sq = float(param.grad.detach().pow(2).sum().item())
        if name.startswith("cnn_branch."):
            cnn_sq += g_norm_sq
        elif name.startswith("vit_branch."):
            vit_sq += g_norm_sq
    return {"cnn_grad_norm": cnn_sq ** 0.5, "vit_grad_norm": vit_sq ** 0.5}


def compute_feature_variance_stats(cnn_feat: torch.Tensor, vit_feat: torch.Tensor,
                                    vit_feat_norm: torch.Tensor) -> dict:
    """Cross-SAMPLE (between-image) standard deviation, per feature dim,
    averaged over dims. A collapse shows up as `vit_feature_std_pre_norm`
    shrinking toward ~0 across training, as it did in V1 (final observed
    value ~0.0049 vs CNN's ~0.385)."""
    with torch.no_grad():
        return {
            "cnn_feature_std": float(cnn_feat.std(dim=0).mean().item()),
            "vit_feature_std_pre_norm": float(vit_feat.std(dim=0).mean().item()),
            "vit_feature_std_post_norm": float(vit_feat_norm.std(dim=0).mean().item()),
        }


def compute_class_separation(feats: np.ndarray, labels: np.ndarray) -> float:
    """Mean, over feature dims, of |class-mean difference| / overall std
    - the same "standardized class separation" metric used in the V1
    diagnostic (src/evaluation via scripts/diagnose_hybrid_v1.py). V1's
    collapsed ViT features measured ~0.17 here vs the CNN branch's ~2.22
    - this is the direct instrumentation for Prompt 23's requirement 2
    ("track between-image variance AND class separation to detect
    representation collapse")."""
    labels = np.asarray(labels)
    pos = feats[labels == 1]
    neg = feats[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    class_mean_diff = pos.mean(axis=0) - neg.mean(axis=0)
    overall_std = feats.std(axis=0) + 1e-8
    return float(np.mean(np.abs(class_mean_diff) / overall_std))


def detect_sustained_vit_deterioration(std_history: list[float], window: int = 5,
                                        ratio_threshold: float = 0.3) -> bool:
    """Flags a SUSTAINED decline in the ViT branch's raw (pre-norm)
    feature std - Prompt 23 requirement 6 ("flag sustained deterioration
    ... for investigation"). Deliberately a soft flag, not an abort: logs
    a loud warning and lets training continue, since a human should
    decide what to do about it, not the trainer itself.

    Triggers when the last `window` epochs are (near-)monotonically
    non-increasing AND the most recent value has fallen below
    `ratio_threshold` of the FIRST epoch's value - i.e. a real, sustained
    decline of at least 70% from where training started, not ordinary
    epoch-to-epoch noise."""
    if len(std_history) < window + 1:
        return False
    baseline = std_history[0]
    if baseline <= 1e-8:
        return False
    recent = std_history[-window:]
    monotonic_non_increasing = all(recent[i] >= recent[i + 1] - 1e-9 for i in range(len(recent) - 1))
    below_threshold = recent[-1] < ratio_threshold * baseline
    return monotonic_non_increasing and below_threshold


class HybridV2Trainer:
    def __init__(self, model: nn.Module, device: str, pos_weight: float,
                 cnn_lr: float = 2e-4, cnn_weight_decay: float = 1e-4,
                 vit_lr: float = 3e-4, vit_weight_decay: float = 5e-3,
                 other_lr: float = 2e-4, other_weight_decay: float = 1e-4,
                 aux_loss_weight: float = 0.4,
                 warmup_epochs: int = 3, total_epochs: int = 80,
                 checkpoint_dir: Path | str = "outputs/checkpoints/classifier_v2/hybrid_v2",
                 experiment_name: str = "hybrid_v2",
                 early_stopping_patience: int = 12,
                 min_available_memory_mb: float = 500.0,
                 trailing_checkpoint_window: int = 0):
        self.model = model.to(device)
        self.device = device
        self.total_epochs = total_epochs
        self.early_stopping_patience = early_stopping_patience
        self.min_available_memory_mb = min_available_memory_mb
        self.checkpoint_dir = Path(checkpoint_dir)
        self.experiment_name = experiment_name
        self.aux_loss_weight = aux_loss_weight
        # Additive, default-off (0) feature: when > 0, also persist a
        # trailing window of per-epoch checkpoints (pruning older ones as
        # training progresses) so a later, SEPARATE script can perform
        # genuine multi-checkpoint SWA. Does not change "best"/"last"
        # behavior at all, and is a no-op (identical to the original
        # trainer) whenever this is left at its default of 0 -- existing
        # callers (scripts/train_classifier_v2.py) are unaffected.
        self.trailing_checkpoint_window = trailing_checkpoint_window

        pw = torch.tensor(pos_weight, device=device)
        self.main_criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.aux_criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

        param_groups = build_param_groups_v2(model, cnn_lr, cnn_weight_decay,
                                              vit_lr, vit_weight_decay, other_lr, other_weight_decay)
        self.optimizer = torch.optim.AdamW(param_groups)
        self.base_lrs = [g["lr"] for g in param_groups]
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=lambda e: warmup_cosine_lr_lambda(e, warmup_epochs, total_epochs)
        )
        self.history: list[EpochRecordV2] = []
        self.best_val_pr_auc = -1.0
        self.best_epoch = -1
        self.epochs_without_improvement = 0
        self._vit_std_val_history: list[float] = []

    def _forward_internals(self, images: torch.Tensor) -> dict:
        """Mirrors HybridCNNViTV2.forward(return_extras=True) but ALSO
        exposes the raw (pre-LayerNorm) branch features and a
        CNN-only-ablated logit (ViT contribution zeroed before the main
        head) - all monitoring/diagnostic reads that the approved V2
        model's forward() signature does not itself expose, obtained by
        calling its submodules directly rather than modifying the already
        -approved model architecture."""
        cnn_feat = self.model.cnn_branch(images)
        vit_feat = self.model.vit_branch(images)
        fused, gate, vit_norm_feat = self.model.fusion(cnn_feat, vit_feat)
        main_logits = self.model.head(fused)
        aux_logits = self.model.aux_vit_head(vit_norm_feat).squeeze(-1)

        cnn_norm_feat = self.model.fusion.cnn_norm(cnn_feat)
        fused_cnn_only = torch.cat([cnn_norm_feat, torch.zeros_like(vit_norm_feat)], dim=1)
        cnn_only_logits = self.model.head(fused_cnn_only)

        return {
            "cnn_feat": cnn_feat, "vit_feat": vit_feat, "vit_norm_feat": vit_norm_feat,
            "main_logits": main_logits, "aux_logits": aux_logits, "gate": gate,
            "cnn_only_logits": cnn_only_logits,
        }

    def _run_epoch_train(self, loader: DataLoader) -> dict:
        self.model.train()
        total_loss, total_main, total_aux, n = 0.0, 0.0, 0.0, 0
        cnn_std_sum, vit_std_pre_sum, vit_std_post_sum = 0.0, 0.0, 0.0
        cnn_grad_sum, vit_grad_sum, gate_mean_sum, gate_std_sum, n_batches = 0.0, 0.0, 0.0, 0.0, 0

        for batch in loader:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            self.optimizer.zero_grad()

            main_logits, aux_logits, gate = self.model(images, return_extras=True)
            main_loss = self.main_criterion(main_logits, labels)
            aux_loss = self.aux_criterion(aux_logits, labels)
            loss = main_loss + self.aux_loss_weight * aux_loss
            loss.backward()

            grad_norms = compute_branch_grad_norms(self.model)
            cnn_grad_sum += grad_norms["cnn_grad_norm"]
            vit_grad_sum += grad_norms["vit_grad_norm"]

            self.optimizer.step()

            # Monitoring-only forward pass in eval() mode: disables attention/
            # drop-path dropout (gives a cleaner read of TRUE feature variance
            # and avoids an MPS backend limitation where
            # scaled_dot_product_attention under torch.no_grad() does not
            # support dropout - see tests/test_classifier_trainer_v2.py).
            self.model.eval()
            with torch.no_grad():
                cnn_feat = self.model.cnn_branch(images)
                vit_feat = self.model.vit_branch(images)
                vit_feat_norm = self.model.fusion.vit_norm(vit_feat)
                stats = compute_feature_variance_stats(cnn_feat, vit_feat, vit_feat_norm)
            self.model.train()
            cnn_std_sum += stats["cnn_feature_std"]
            vit_std_pre_sum += stats["vit_feature_std_pre_norm"]
            vit_std_post_sum += stats["vit_feature_std_post_norm"]
            gate_mean_sum += float(gate.mean().item())
            gate_std_sum += float(gate.std().item())
            n_batches += 1

            bs = images.size(0)
            total_loss += loss.item() * bs
            total_main += main_loss.item() * bs
            total_aux += aux_loss.item() * bs
            n += bs

        return {
            "train_loss": total_loss / max(1, n),
            "train_main_loss": total_main / max(1, n),
            "train_aux_loss": total_aux / max(1, n),
            "cnn_feature_std": cnn_std_sum / max(1, n_batches),
            "vit_feature_std_pre_norm": vit_std_pre_sum / max(1, n_batches),
            "vit_feature_std_post_norm": vit_std_post_sum / max(1, n_batches),
            "gate_mean": gate_mean_sum / max(1, n_batches),
            "gate_std": gate_std_sum / max(1, n_batches),
            "cnn_grad_norm": cnn_grad_sum / max(1, n_batches),
            "vit_grad_norm": vit_grad_sum / max(1, n_batches),
        }

    @torch.no_grad()
    def _run_epoch_eval(self, loader: DataLoader) -> dict:
        self.model.eval()
        total_loss, n = 0.0, 0
        all_main_probs, all_labels = [], []
        all_cnn_feat, all_vit_feat, all_vit_feat_norm = [], [], []
        all_aux_probs, all_cnnonly_probs = [], []

        for batch in loader:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            internals = self._forward_internals(images)
            loss = self.main_criterion(internals["main_logits"], labels)
            total_loss += loss.item() * images.size(0)
            n += images.size(0)

            all_main_probs.append(torch.sigmoid(internals["main_logits"]).cpu().numpy())
            all_aux_probs.append(torch.sigmoid(internals["aux_logits"]).cpu().numpy())
            all_cnnonly_probs.append(torch.sigmoid(internals["cnn_only_logits"]).cpu().numpy())
            all_cnn_feat.append(internals["cnn_feat"].cpu().numpy())
            all_vit_feat.append(internals["vit_feat"].cpu().numpy())
            all_vit_feat_norm.append(internals["vit_norm_feat"].cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        y_true = np.concatenate(all_labels)
        main_probs = np.concatenate(all_main_probs)
        aux_probs = np.concatenate(all_aux_probs)
        cnnonly_probs = np.concatenate(all_cnnonly_probs)
        cnn_feat = np.concatenate(all_cnn_feat)
        vit_feat = np.concatenate(all_vit_feat)
        vit_feat_norm = np.concatenate(all_vit_feat_norm)

        main_metrics = compute_metrics_at_threshold(y_true, main_probs, threshold=0.5)
        vit_branch_metrics = compute_metrics_at_threshold(y_true, aux_probs, threshold=0.5)
        cnn_branch_metrics = compute_metrics_at_threshold(y_true, cnnonly_probs, threshold=0.5)

        return {
            "val_loss": total_loss / max(1, n),
            "main_metrics": main_metrics,
            "val_pr_auc_vit_branch": vit_branch_metrics.pr_auc,
            "val_pr_auc_cnn_branch": cnn_branch_metrics.pr_auc,
            "cnn_feature_std_val": float(cnn_feat.std(axis=0).mean()),
            "vit_feature_std_pre_norm_val": float(vit_feat.std(axis=0).mean()),
            "vit_feature_std_post_norm_val": float(vit_feat_norm.std(axis=0).mean()),
            "cnn_class_separation_val": compute_class_separation(cnn_feat, y_true),
            "vit_class_separation_val": compute_class_separation(vit_feat, y_true),
        }

    def _save_checkpoint(self, epoch: int, tag: str) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / f"{self.experiment_name}_{tag}.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_pr_auc": self.best_val_pr_auc,
            "best_epoch": self.best_epoch,
            "epochs_without_improvement": self.epochs_without_improvement,
        }, path)
        return path

    def _prune_trailing_checkpoints(self, current_epoch: int) -> None:
        """Keep only the most recent `trailing_checkpoint_window` per-epoch
        checkpoint files (tag starting with 'epoch'); delete older ones.
        Never touches 'best' or 'last' files -- only its own 'epochNNN'
        tag."""
        keep_from = current_epoch - self.trailing_checkpoint_window + 1
        for p in self.checkpoint_dir.glob(f"{self.experiment_name}_epoch*.pt"):
            try:
                ep = int(p.stem.rsplit("epoch", 1)[-1])
            except ValueError:
                continue
            if ep < keep_from:
                p.unlink()

    def load_checkpoint_for_resume(self, checkpoint_path: Path) -> int:
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.best_val_pr_auc = ckpt.get("best_val_pr_auc", -1.0)
        self.best_epoch = ckpt.get("best_epoch", -1)
        self.epochs_without_improvement = ckpt.get("epochs_without_improvement", 0)
        resumed_epoch = ckpt["epoch"]
        logger.info("Resumed V2 model/optimizer/scheduler state from %s (epoch %d, best_val_pr_auc=%.4f).",
                    checkpoint_path, resumed_epoch, self.best_val_pr_auc)

        history_path = self.checkpoint_dir / f"{self.experiment_name}_history.json"
        if history_path.is_file():
            existing = json.loads(history_path.read_text())
            self.history = [EpochRecordV2(**r) for r in existing.get("history", [])]
            self._vit_std_val_history = [r.vit_feature_std_pre_norm_val for r in self.history]
            logger.info("Loaded %d existing epoch record(s) for continuity.", len(self.history))
        return resumed_epoch

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, start_epoch: int = 0) -> list[EpochRecordV2]:
        logger.info("Starting V2 training: experiment=%s, device=%s, start_epoch=%d, total_epochs=%d, "
                    "early_stopping_patience=%d, aux_loss_weight=%.2f", self.experiment_name, self.device,
                    start_epoch, self.total_epochs, self.early_stopping_patience, self.aux_loss_weight)
        logger.info("Memory safety threshold: halt if system_available_mb < %.0f MB",
                    self.min_available_memory_mb)

        for epoch in range(start_epoch, self.total_epochs):
            mem = memory_snapshot(self.device)
            available_mb = mem.get("system_available_mb")
            if available_mb is not None and available_mb < self.min_available_memory_mb:
                logger.warning("HALTING SAFELY: system_available_mb=%.0f below threshold %.0f at epoch %d",
                                available_mb, self.min_available_memory_mb, epoch)
                self._save_checkpoint(epoch, "emergency_halt")
                self._write_history_log()
                raise TrainingHaltedSafely(f"available_mb={available_mb:.0f} < {self.min_available_memory_mb:.0f}")

            train_stats = self._run_epoch_train(train_loader)
            eval_stats = self._run_epoch_eval(val_loader)
            m = eval_stats["main_metrics"]
            self.scheduler.step()

            self._vit_std_val_history.append(eval_stats["vit_feature_std_pre_norm_val"])
            collapse_warning = detect_sustained_vit_deterioration(self._vit_std_val_history)
            if collapse_warning:
                logger.warning(
                    "VIT COLLAPSE WARNING at epoch %d: raw ViT feature std has declined "
                    "sustainedly to %.5f (from %.5f at epoch 1) - INVESTIGATE before trusting "
                    "further ViT-branch contribution. Training continues; this is a flag, not a halt.",
                    epoch + 1, self._vit_std_val_history[-1], self._vit_std_val_history[0],
                )

            record = EpochRecordV2(
                epoch=epoch, train_loss=train_stats["train_loss"],
                train_main_loss=train_stats["train_main_loss"], train_aux_loss=train_stats["train_aux_loss"],
                val_loss=eval_stats["val_loss"], val_accuracy=m.accuracy, val_precision=m.precision,
                val_recall=m.recall, val_specificity=m.specificity, val_f1=m.f1, val_roc_auc=m.roc_auc,
                val_pr_auc=m.pr_auc,
                val_pr_auc_vit_branch=eval_stats["val_pr_auc_vit_branch"],
                val_pr_auc_cnn_branch=eval_stats["val_pr_auc_cnn_branch"],
                cnn_lr=self.optimizer.param_groups[0]["lr"], vit_lr=self.optimizer.param_groups[1]["lr"],
                cnn_feature_std=train_stats["cnn_feature_std"],
                vit_feature_std_pre_norm=train_stats["vit_feature_std_pre_norm"],
                vit_feature_std_post_norm=train_stats["vit_feature_std_post_norm"],
                cnn_feature_std_val=eval_stats["cnn_feature_std_val"],
                vit_feature_std_pre_norm_val=eval_stats["vit_feature_std_pre_norm_val"],
                vit_feature_std_post_norm_val=eval_stats["vit_feature_std_post_norm_val"],
                cnn_class_separation_val=eval_stats["cnn_class_separation_val"],
                vit_class_separation_val=eval_stats["vit_class_separation_val"],
                gate_mean=train_stats["gate_mean"], gate_std=train_stats["gate_std"],
                cnn_grad_norm=train_stats["cnn_grad_norm"], vit_grad_norm=train_stats["vit_grad_norm"],
                system_available_mb=available_mb,
                vit_collapse_warning=collapse_warning,
            )
            self.history.append(record)
            logger.info("Epoch %d/%d | loss=%.4f (main=%.4f aux=%.4f) | val_loss=%.4f | val_pr_auc=%.4f "
                        "(cnn_branch=%.4f vit_branch=%.4f) | vit_std_val=%.4f (sep=%.3f) | "
                        "cnn_std_val=%.4f (sep=%.3f) | gate=%.3f+-%.3f | grad(cnn=%.3f,vit=%.3f) | "
                        "avail_mem=%s%s",
                        epoch + 1, self.total_epochs, record.train_loss, record.train_main_loss,
                        record.train_aux_loss, record.val_loss, m.pr_auc, record.val_pr_auc_cnn_branch,
                        record.val_pr_auc_vit_branch, record.vit_feature_std_pre_norm_val,
                        record.vit_class_separation_val, record.cnn_feature_std_val,
                        record.cnn_class_separation_val, record.gate_mean, record.gate_std,
                        record.cnn_grad_norm, record.vit_grad_norm,
                        f"{available_mb:.0f}MB" if available_mb else "n/a",
                        " [VIT COLLAPSE WARNING]" if collapse_warning else "")

            if m.pr_auc > self.best_val_pr_auc:
                self.best_val_pr_auc = m.pr_auc
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, "best")
            else:
                self.epochs_without_improvement += 1

            self._save_checkpoint(epoch, "last")
            if self.trailing_checkpoint_window > 0:
                self._save_checkpoint(epoch, f"epoch{epoch:03d}")
                self._prune_trailing_checkpoints(epoch)
            self._write_history_log()

            if self.epochs_without_improvement >= self.early_stopping_patience:
                logger.info("Early stopping at epoch %d. Best epoch=%d, best val_pr_auc=%.4f",
                            epoch + 1, self.best_epoch, self.best_val_pr_auc)
                break

        return self.history

    def _write_history_log(self) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / f"{self.experiment_name}_history.json"
        payload = {
            "generated": datetime.now(timezone.utc).isoformat(),
            "experiment_name": self.experiment_name,
            "best_epoch": self.best_epoch,
            "best_val_pr_auc": self.best_val_pr_auc,
            "history": [asdict(r) for r in self.history],
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
