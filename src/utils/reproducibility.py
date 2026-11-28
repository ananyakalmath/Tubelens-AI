"""
Reproducibility utilities.

Seeds every relevant RNG (Python's `random`, NumPy, PyTorch CPU/CUDA/MPS) so
experiments can be reproduced, and optionally records the exact environment
a run was executed in (package versions, device, git commit) alongside its
outputs. No training is triggered here — this module only provides the
scaffolding that training code will call later.
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and (if installed) PyTorch RNGs.

    Parameters
    ----------
    seed:
        The seed value, typically read from `configs/config.yaml` ->
        `project.seed`.
    deterministic:
        If True and PyTorch is installed, request deterministic algorithms
        where available. This can reduce performance and PyTorch may still
        raise for ops without a deterministic implementation; callers that
        need to disable it can pass `deterministic=False`.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True)
            except Exception:
                # Some ops (e.g. certain MPS/CUDA kernels) do not have a
                # deterministic implementation yet; fail soft rather than
                # crashing a run over this.
                pass
    except ImportError:
        # PyTorch not installed yet — Python/NumPy seeding above still applies.
        pass


def get_git_commit_hash() -> Optional[str]:
    """Return the current git commit hash, or None if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_environment_snapshot() -> dict[str, Any]:
    """Collect a snapshot of the runtime environment for experiment logging."""
    snapshot: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "git_commit": get_git_commit_hash(),
    }

    try:
        import torch

        snapshot["torch_version"] = torch.__version__
        snapshot["cuda_available"] = torch.cuda.is_available()
        snapshot["mps_available"] = (
            torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False
        )
    except ImportError:
        snapshot["torch_version"] = None
        snapshot["cuda_available"] = False
        snapshot["mps_available"] = False

    return snapshot


def save_environment_snapshot(output_path: str | Path) -> Path:
    """Write the environment snapshot (see `get_environment_snapshot`) to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(get_environment_snapshot(), f, indent=2)
    return path
