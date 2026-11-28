"""Shared runtime and learning-rate scheduling helpers."""

import math


def memory_snapshot(device: str) -> dict:
    """Capture MPS allocator and system/process memory diagnostics."""
    import torch

    snap: dict = {}
    if device == "mps" and hasattr(torch, "mps"):
        snap["mps_current_allocated_mb"] = torch.mps.current_allocated_memory() / (1024 ** 2)
        snap["mps_driver_allocated_mb"] = torch.mps.driver_allocated_memory() / (1024 ** 2)
    try:
        import psutil
        snap["process_rss_mb"] = psutil.Process().memory_info().rss / (1024 ** 2)
        snap["system_available_mb"] = psutil.virtual_memory().available / (1024 ** 2)
        snap["system_total_mb"] = psutil.virtual_memory().total / (1024 ** 2)
    except ImportError:
        pass
    return snap


def warmup_cosine_lr_lambda(epoch: int, warmup_epochs: int, total_epochs: int) -> float:
    """Multiplicative LR factor: linear warmup, then cosine decay to ~0."""
    if epoch < warmup_epochs:
        return (epoch + 1) / max(1, warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
