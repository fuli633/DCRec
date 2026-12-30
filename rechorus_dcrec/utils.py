"""Utility functions matching ReChorus Utils: seeding, logging, checkpoints, and metric stats."""

import json
import logging
import os
import random
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import torch


def init_seed(seed: int = 2020, deterministic: bool = False) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def setup_logger(log_dir: str, exp_name: str) -> logging.Logger:
    """Create a file + console logger with unique timestamped filename."""
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{exp_name}_{ts}.log")

    logger = logging.getLogger(f"rechorus.{exp_name}.{ts}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def save_json(obj: Any, path: str) -> None:
    """Save JSON safely with parent directory creation."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str) -> Any:
    """Load JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_seed_results(results: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Compute mean and std across repeated seed runs (ReChorus Section 2.5)."""
    if not results:
        return {}
    keys = list(results[0].keys())
    summary = {}
    for k in keys:
        vals = np.array([r[k] for r in results], dtype=np.float64)
        summary[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary
