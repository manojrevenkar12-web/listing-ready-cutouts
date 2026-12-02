"""External background-removal APIs. `simulate` stands in for them in experiments, with the failure rates in
config/services.yaml; `CutoutClient` is the real HTTP client the product would call."""

from __future__ import annotations

import base64
import io

import httpx
import numpy as np
from PIL import Image
from scipy import ndimage

from cutouts.core.rng import rng
from cutouts.core.settings import settings
from cutouts.marketplace.metrics import edge
from cutouts.world.catalog import Photo


def simulate(api: str, p: Photo, seed: int) -> tuple[np.ndarray, float]:
    """The mask an external API returns for this photo, and its latency in ms."""
    cfg = settings().services["external"][api]
    r = rng(seed, "api", api, p.id)
    m = p.mask.copy()
    e = edge(p.mask)
    ring = ndimage.binary_dilation(p.mask) & ~p.mask
    m[e & (r.random(m.shape) < cfg["edge_jitter"])] = False
    m[ring & (r.random(m.shape) < cfg["edge_jitter"])] = True
    if p.thin.any() and r.random() < cfg["thin_drop"]:
        m &= ~p.thin
    if p.low_contrast and r.random() < cfg["low_contrast_bleed"]:
        spill = ndimage.binary_dilation(p.mask, iterations=3) & ~p.mask
        side = np.zeros_like(m)
        side[:, : m.shape[1] // 2] = True
        m |= spill & (side if r.random() < 0.5 else ~side)
    if p.shadow.any() and r.random() < cfg["shadow_kept"]:
        m |= p.shadow
    lo, hi = cfg["latency_ms"]
    return m, float(r.uniform(lo, hi))


class CutoutClient:
    """Calls a background-removal API that takes an image and returns a PNG with an alpha channel."""

    def __init__(self, base_url: str, api_key: str, transport: httpx.BaseTransport | None = None, timeout: float = 5.0) -> None:
        self.http = httpx.Client(base_url=base_url, headers={"x-api-key": api_key}, transport=transport, timeout=timeout)

    def cutout(self, image: np.ndarray) -> np.ndarray:
        """image: float [3, H, W]; returns a bool mask [H, W] from the returned alpha channel."""
        buf = io.BytesIO()
        Image.fromarray((image.transpose(1, 2, 0) * 255).astype(np.uint8)).save(buf, format="PNG")
        r = self.http.post("/v1/segment", files={"image_file": ("photo.png", buf.getvalue(), "image/png")})
        r.raise_for_status()
        alpha = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA"))[:, :, 3]
        if alpha.shape != image.shape[1:]:
            raise ValueError(f"API returned {alpha.shape}, expected {image.shape[1:]}")
        return alpha >= 128


def png_b64(arr: np.ndarray) -> str:
    """[3, H, W] float or [H, W] bool to base64 PNG."""
    a = (arr.transpose(1, 2, 0) * 255).astype(np.uint8) if arr.ndim == 3 else (arr.astype(np.uint8) * 255)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
