"""Simulated seller photos with their true product masks. The truth (mask, thin parts, shadow) is used to train and
score; designs only ever see the image and the category the seller picked."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from cutouts.core.rng import rng
from cutouts.core.settings import settings

CATEGORIES = ("shoes", "bottles", "bags", "jewellery", "apparel")


@dataclass
class Photo:
    id: str
    category: str
    image: np.ndarray  # float32 [3, H, W] in [0, 1]
    mask: np.ndarray  # bool [H, W], the product
    thin: np.ndarray  # bool [H, W], product pixels that belong to thin parts
    shadow: np.ndarray  # bool [H, W], cast shadow (background)
    low_contrast: bool


def _grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    return y, x


def _ellipse(y: np.ndarray, x: np.ndarray, cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    return ((y - cy) / max(ry, 0.5)) ** 2 + ((x - cx) / max(rx, 0.5)) ** 2 <= 1.0


def _rect(y: np.ndarray, x: np.ndarray, y0: float, y1: float, x0: float, x1: float) -> np.ndarray:
    return (y >= y0) & (y <= y1) & (x >= x0) & (x <= x1)


def _shape(category: str, r: np.random.Generator, n: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """A product silhouette centred in the frame, and which of its pixels are thin parts."""
    y, x = _grid(n)
    c = n / 2 + r.uniform(-n * 0.08, n * 0.08, size=2)
    s = scale * n
    thin = np.zeros((n, n), bool)
    if category == "shoes":
        body = _ellipse(y, x, c[0], c[1], s * 0.22, s * 0.5)
        collar = _ellipse(y, x, c[0] - s * 0.22, c[1] - s * 0.12, s * 0.12, s * 0.18)
        sole = _rect(y, x, c[0] + s * 0.12, c[0] + s * 0.24, c[1] - s * 0.5, c[1] + s * 0.48)
        m = (body & ~collar) | (sole & _ellipse(y, x, c[0], c[1], s * 0.3, s * 0.52))
    elif category == "bottles":
        body = _rect(y, x, c[0] - s * 0.15, c[0] + s * 0.5, c[1] - s * 0.17, c[1] + s * 0.17)
        shoulder = _ellipse(y, x, c[0] - s * 0.15, c[1], s * 0.12, s * 0.17)
        neck = _rect(y, x, c[0] - s * 0.5, c[0] - s * 0.15, c[1] - s * 0.055, c[1] + s * 0.055)
        m = body | shoulder | neck
        thin = neck & ~shoulder
    elif category == "bags":
        body = _rect(y, x, c[0] - s * 0.05, c[0] + s * 0.45, c[1] - s * 0.4, c[1] + s * 0.4)
        ring = _ellipse(y, x, c[0] - s * 0.05, c[1], s * 0.42, s * 0.26) & ~_ellipse(
            y, x, c[0] - s * 0.05, c[1], s * 0.42 - 1.6, s * 0.26 - 1.6
        )
        handle = ring & (y < c[0] - s * 0.05)
        m = body | handle
        thin = handle
    elif category == "jewellery":
        ro = s * r.uniform(0.25, 0.4)
        ring = _ellipse(y, x, c[0], c[1], ro, ro) & ~_ellipse(y, x, c[0], c[1], ro - r.uniform(1.2, 2.4), ro - r.uniform(1.2, 2.4))
        gem = _ellipse(y, x, c[0] - ro, c[1], s * 0.08, s * 0.08)
        chain = (np.abs((x - c[1]) - 0.4 * (y - c[0])) < 0.7) & (y < c[0] - ro) & (y > c[0] - ro - s * 0.3)
        m = ring | gem | chain
        thin = (ring | chain) & ~gem
    elif category == "apparel":
        body = _rect(y, x, c[0] - s * 0.3, c[0] + s * 0.5, c[1] - s * 0.27, c[1] + s * 0.27)
        sleeves = _rect(y, x, c[0] - s * 0.3, c[0] - s * 0.02, c[1] - s * 0.5, c[1] + s * 0.5) & (
            np.abs(x - c[1]) > s * 0.27 - (y - (c[0] - s * 0.3))
        )
        neck = _ellipse(y, x, c[0] - s * 0.3, c[1], s * 0.1, s * 0.12)
        m = (body | sleeves | _rect(y, x, c[0] - s * 0.3, c[0] - s * 0.1, c[1] - s * 0.5, c[1] + s * 0.5)) & ~neck
    else:  # generic shapes for pretraining
        k = int(r.integers(1, 4))
        m = np.zeros((n, n), bool)
        for _ in range(k):
            cy, cx = c + r.uniform(-s * 0.25, s * 0.25, size=2)
            if r.random() < 0.5:
                m |= _ellipse(y, x, cy, cx, s * r.uniform(0.1, 0.35), s * r.uniform(0.1, 0.35))
            else:
                h, w = s * r.uniform(0.1, 0.35, size=2)
                m |= _rect(y, x, cy - h, cy + h, cx - w, cx + w)
    return m, thin & m


def _colour(r: np.random.Generator) -> np.ndarray:
    return r.uniform(0.05, 0.95, size=3).astype(np.float32)


def photo(seed: int, idx: int, category: str | None = None, generic: bool = False) -> Photo:
    w = settings().world
    n = int(w["size"])
    r = rng(seed, "photo", idx, generic)
    if category is None:
        keys = list(w["categories"])
        p = np.array([w["categories"][k] for k in keys])
        category = "generic" if generic else keys[int(r.choice(len(keys), p=p / p.sum()))]
    scale = float(np.sqrt(r.uniform(*w["fill"])))
    mask, thin = _shape(category, r, n, scale)
    y, x = _grid(n)

    product = _colour(r)
    low = bool(r.random() < w["low_contrast"])
    bg = np.clip(product + r.normal(0, 0.07, 3), 0, 1).astype(np.float32) if low else _colour(r)
    img = np.empty((3, n, n), np.float32)
    grad = (y / n)[None] * r.uniform(-0.25, 0.25, size=(3, 1, 1)).astype(np.float32)
    img[:] = bg[:, None, None] + grad
    for _ in range(int(r.integers(w["clutter"][0], w["clutter"][1] + 1))):
        cy, cx = r.uniform(0, n, size=2)
        blob = _ellipse(y, x, cy, cx, r.uniform(2, n * 0.25), r.uniform(2, n * 0.25))
        img[:, blob] = _colour(r)[:, None]
    if r.random() < 0.3:  # wood grain or tablecloth stripes
        img *= (1 + 0.08 * np.sin(x / r.uniform(1.5, 4) + r.uniform(0, 6)))[None]
    shadow = np.zeros((n, n), bool)
    if r.random() < w["shadow"]:
        dy, dx = r.uniform(2, 6), r.uniform(-6, 6)
        shadow = ndimage.binary_dilation(ndimage.shift(mask.astype(float), (dy, dx), order=0) > 0.5, iterations=2) & ~mask
        img[:, shadow] *= r.uniform(0.45, 0.7)
    # product: base colour, shading, a highlight and a texture
    shade: np.ndarray = 1 - 0.25 * ((y - y[mask].mean()) / n if mask.any() else np.zeros_like(y))
    tex = 1 + 0.06 * np.sin((x + y) / r.uniform(1.5, 3.0)) if category == "apparel" else 1.0
    prod = product[:, None, None] * shade[None] * tex
    hl = _ellipse(y, x, y[mask].mean() - 3 if mask.any() else 0, x[mask].mean() - 3 if mask.any() else 0, 3, 5) & mask
    prod[:, hl] = np.minimum(1, prod[:, hl] + 0.25)
    img[:, mask] = prod[:, mask]
    img += r.normal(0, w["noise_sd"], img.shape).astype(np.float32)
    img = ndimage.gaussian_filter(img, sigma=(0, 0.5, 0.5))
    return Photo(f"{seed}-{idx}", category, np.clip(img, 0, 1).astype(np.float32), mask, thin, shadow, low)


def catalog(seed: int, n: int, generic: bool = False) -> list[Photo]:
    return [photo(seed, i, generic=generic) for i in range(n)]
