"""How good a cutout is: overlap, edge quality, thin parts kept, shadow left in."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def iou(pred: np.ndarray, true: np.ndarray) -> float:
    union = np.logical_or(pred, true).sum()
    return float(np.logical_and(pred, true).sum() / union) if union else 1.0


def edge(m: np.ndarray) -> np.ndarray:
    return m & ~ndimage.binary_erosion(m)


def boundary_f1(pred: np.ndarray, true: np.ndarray, tol: int = 1) -> float:
    """Share of edge pixels within `tol` pixels of the other mask's edge, both ways."""
    ep, et = edge(pred), edge(true)
    if not ep.any() and not et.any():
        return 1.0
    if not ep.any() or not et.any():
        return 0.0
    dp, dt = ndimage.binary_dilation(ep, iterations=tol), ndimage.binary_dilation(et, iterations=tol)
    precision = (ep & dt).sum() / ep.sum()
    recall = (et & dp).sum() / et.sum()
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def thin_recall(pred: np.ndarray, thin: np.ndarray) -> float | None:
    return float((pred & thin).sum() / thin.sum()) if thin.any() else None


def shadow_kept(pred: np.ndarray, shadow: np.ndarray) -> float | None:
    return float((pred & shadow).sum() / shadow.sum()) if shadow.any() else None
