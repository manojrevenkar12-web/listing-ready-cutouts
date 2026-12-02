"""Turns a seller photo and a cutout into a marketplace main image (white background, product filling the frame)
and checks it the way a marketplace would. `truth_check` scores the result against the true product."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from cutouts.core.settings import settings


@dataclass(frozen=True)
class Crop:
    y0: float
    x0: float
    side: float


def crop_for(mask: np.ndarray) -> Crop | None:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    side = max(h, w) / float(settings().marketplace["fill_target"])
    cy, cx = (ys.max() + ys.min() + 1) / 2, (xs.max() + xs.min() + 1) / 2
    return Crop(cy - side / 2, cx - side / 2, side)


def _warp(arr: np.ndarray, c: Crop, n: int, mode: str) -> np.ndarray:
    """Resample a [C, H, W] array into the crop window, n x n; outside the photo is 0."""
    t = torch.from_numpy(arr.astype(np.float32))[None]
    h, w = arr.shape[1:]
    lin = torch.linspace(0, 1, n)
    ys = (c.y0 + lin * c.side) / (h - 1) * 2 - 1
    xs = (c.x0 + lin * c.side) / (w - 1) * 2 - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([gx, gy], -1)[None]
    return F.grid_sample(t, grid, mode=mode, align_corners=True, padding_mode="zeros")[0].numpy()


def make_listing(image: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """White background, product centred and filling the frame. None if the cutout is empty."""
    c = crop_for(mask)
    if c is None:
        return None
    n = image.shape[1]
    img = _warp(image, c, n, "bilinear")
    m = _warp(mask[None].astype(np.float32), c, n, "bilinear")
    return np.clip(img * m + (1 - m), 0, 1)


def marketplace_checks(listing: np.ndarray | None) -> dict[str, bool]:
    """What a marketplace can check on the image alone."""
    if listing is None:
        return {"has_product": False, "white_background": False, "fills_frame": False, "not_cut_off": False}
    mk = settings().marketplace
    white = (listing >= mk["white_level"]).all(axis=0)
    border = np.concatenate([white[0], white[-1], white[:, 0], white[:, -1]])
    ys, xs = np.nonzero(~white)
    if len(ys) == 0:
        return {"has_product": False, "white_background": True, "fills_frame": False, "not_cut_off": True}
    fill = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) / listing.shape[1]
    lo, hi = mk["fill_range"]
    return {
        "has_product": True,
        "white_background": bool(border.mean() > 0.98),
        "fills_frame": bool(lo <= fill <= hi),
        "not_cut_off": bool(border.mean() > 0.98),
    }


@dataclass(frozen=True)
class Verdict:
    rejected: bool
    missing: float
    leftover: float
    fill: float


def truth_check(pred: np.ndarray, true: np.ndarray) -> Verdict:
    """Would the listing built from `pred` be rejected? Missing product, leftover background, or the true product
    not filling the frame (a stray blob in the cutout shrinks it)."""
    mk = settings().marketplace
    area = max(int(true.sum()), 1)
    # A one-pixel shift of the edge is invisible at listing size; a lost handle or a kept shadow is not.
    near_pred = ndimage.binary_dilation(pred, iterations=int(mk["edge_tolerance_px"]))
    near_true = ndimage.binary_dilation(true, iterations=int(mk["edge_tolerance_px"]))
    missing = float((true & ~near_pred).sum() / area)
    leftover = float((pred & ~near_true).sum() / area)
    c = crop_for(pred)
    if c is None:
        return Verdict(True, 1.0, 0.0, 0.0)
    ys, xs = np.nonzero(true)
    fill = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) / c.side
    lo, hi = mk["fill_range"]
    rejected = missing > mk["max_missing_product"] or leftover > mk["max_leftover"] or not (lo - 0.05 <= fill <= hi + 0.05)
    return Verdict(bool(rejected), missing, leftover, float(fill))
