"""
Logging utilities shared across scripts, notebooks, and experiments.

Centralizing logger construction here means every module gets consistent
formatting and every run writes to both the console and a per-run log file
under `logs/`, instead of each script inventing its own ad-hoc logging.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    log_dir: Optional[str | Path] = None,
    level: str = "INFO",
    log_to_file: bool = True,
) -> logging.Logger:
    """Create (or fetch) a logger that writes to console and, optionally, a file.

    Parameters
    ----------
    name:
        Logger name, typically `__name__` of the calling module, or an
        experiment/run name for top-level scripts.
    log_dir:
        Directory for the log file. Defaults to `logs/` at the project root.
    level:
        Logging level name, e.g. "DEBUG", "INFO", "WARNING".
    log_to_file:
        If True, also writes to `<log_dir>/<name>_<timestamp>.log`.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if the logger has already been configured
    # (e.g. called multiple times within the same notebook session).
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_to_file:
        log_dir_path = Path(log_dir) if log_dir is not None else DEFAULT_LOG_DIR
        log_dir_path.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = name.replace("/", "_").replace(".", "_")
        log_file = log_dir_path / f"{safe_name}_{timestamp}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
