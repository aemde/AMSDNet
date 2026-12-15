"""Shared configuration tables and lightweight utilities for active scripts.

Keeps runtime dependencies minimal (Python stdlib + NumPy) so both Colab GPU
workflows and lightweight CPU verification environments can import it safely.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


CANONICAL_DATASET_PROFILES: Dict[str, Dict[str, Any]] = {
    "DRIVE": {"full_size": (608, 608), "test_split": "test", "val_split": "val", "require_fov": True},
    "STARE": {"full_size": (704, 704), "test_split": "val", "val_split": "val", "require_fov": False},
    "CHASE_DB1": {"full_size": (960, 960), "test_split": "val", "val_split": "val", "require_fov": False},
    "HRF": {"full_size": (1344, 1344), "test_split": "val", "val_split": "val", "require_fov": False},
}

VARIANT_DISPLAY_NAMES: Dict[str, str] = {
    "M2_plus_fsf_grm_no_mhca": "AMSD-Net (Proposed M2)",
    "M3_full_e27_vnext": "AMSD-Net + MHCA (M3 Ablation)",
    "fsgnet_official": "FSG-Net (Official Baseline)",
}

VARIANT_ALIASES: Dict[str, str] = {
    "FSGNet": "fsgnet_official",
}

CANONICAL_VARIANT_CONFIGS: Dict[str, Dict[str, Any]] = {
    "M2_plus_fsf_grm_no_mhca": {
        "display_name": VARIANT_DISPLAY_NAMES["M2_plus_fsf_grm_no_mhca"],
        "model": {
            "name": "AMSDNet",
            "in_channels": 3,
            "n_classes": 1,
            "base_c": 48,
            "depths": [1, 1, 2, 1],
            "kernel_size": 7,
            "attn_heads": 4,
            "attn_ds": 2,
            "grm_alpha": 0.05,
            "use_mhca": False,
            "use_fsf": True,
            "use_grm": True,
            "convnext_lite": True,
            "deep_supervision": True,
        },
    },
    "M3_full_e27_vnext": {
        "display_name": VARIANT_DISPLAY_NAMES["M3_full_e27_vnext"],
        "model": {
            "name": "AMSDNet",
            "in_channels": 3,
            "n_classes": 1,
            "base_c": 48,
            "depths": [1, 1, 2, 1],
            "kernel_size": 7,
            "attn_heads": 4,
            "attn_ds": 2,
            "grm_alpha": 0.05,
            "use_mhca": True,
            "use_fsf": True,
            "use_grm": True,
            "convnext_lite": True,
            "deep_supervision": True,
        },
    },
    "fsgnet_official": {
        "display_name": VARIANT_DISPLAY_NAMES["fsgnet_official"],
        "model": {
            "name": "FSGNet",
            "in_channels": 3,
            "n_classes": 1,
            "base_c": 64,
            "depths": [3, 3, 9, 3],
            "kernel_size": 3,
            "deep_supervision": True,
        },
    },
}


def resolve_variant_name(variant: str) -> str:
    """Resolves canonical or aliased model variant names."""
    canonical = VARIANT_ALIASES.get(variant, variant)
    if canonical not in CANONICAL_VARIANT_CONFIGS:
        raise ValueError(f"Unknown variant name: {variant}")
    return canonical


def get_model_config(variant: str) -> Dict[str, Any]:
    """Returns a deep copy of the model configuration dictionary for a variant."""
    canonical = resolve_variant_name(variant)
    return copy.deepcopy(CANONICAL_VARIANT_CONFIGS[canonical]["model"])


def file_sha256(
    file_path: Path,
    prefix_len: Optional[int] = None,
    missing_value: str = "missing",
) -> str:
    """Computes full or prefixed SHA-256 hex digest using streaming 1 MiB reads."""
    if not file_path.exists():
        return missing_value
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    hex_digest = digest.hexdigest()
    return hex_digest[:prefix_len] if prefix_len is not None else hex_digest


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0.0 else 0.0


def compute_confusion_counts(
    pred_bool: np.ndarray,
    gt_bool: np.ndarray,
    mask_bool: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """Computes binary segmentation confusion counts and summary metrics inside optional FOV."""
    p = np.asarray(pred_bool, dtype=bool)
    g = np.asarray(gt_bool, dtype=bool)
    if mask_bool is not None:
        m = np.asarray(mask_bool, dtype=bool)
        p = p[m]
        g = g[m]
        active_pixels = int(m.sum())
    else:
        p = p.reshape(-1)
        g = g.reshape(-1)
        active_pixels = int(p.size)

    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, np.logical_not(g)).sum())
    fn = int(np.logical_and(np.logical_not(p), g).sum())
    tn = int(np.logical_and(np.logical_not(p), np.logical_not(g)).sum())

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "active_pixels": active_pixels,
        "f1": _safe_ratio(2.0 * tp, 2.0 * tp + fp + fn + eps),
        "iou": _safe_ratio(float(tp), tp + fp + fn + eps),
        "sensitivity": _safe_ratio(float(tp), tp + fn + eps),
        "specificity": _safe_ratio(float(tn), tn + fp + eps),
        "accuracy": _safe_ratio(float(tp + tn), tp + tn + fp + fn + eps),
    }


def build_error_map_rgb(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    threshold: float = 0.5,
    tp_color: Tuple[int, int, int] = (34, 197, 94),
    fp_color: Tuple[int, int, int] = (239, 68, 68),
    fn_color: Tuple[int, int, int] = (59, 130, 246),
    tn_color: Optional[Tuple[int, int, int]] = (20, 26, 38),
    eps: float = 1e-8,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Builds a uint8 RGB segmentation error map and returns confusion counts inside FOV."""
    h, w = pred.shape[:2]
    p = pred > threshold
    g = gt > threshold
    m = (mask > threshold) if mask is not None else np.ones((h, w), dtype=bool)

    error_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    if tn_color is not None:
        error_rgb[m & (~p) & (~g)] = tn_color
    error_rgb[m & p & g] = tp_color
    error_rgb[m & p & (~g)] = fp_color
    error_rgb[m & (~p) & g] = fn_color

    counts = compute_confusion_counts(p, g, m, eps=eps)
    return error_rgb, counts
