"""Training: pretrain on generic shapes, then fine-tune on product photos, with extra weight on edge pixels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from cutouts.core.settings import settings
from cutouts.model.unet import UNet
from cutouts.world.catalog import Photo, catalog


@dataclass
class Trained:
    model: UNet
    name: str
    seconds: float


def tensors(photos: list[Photo]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(np.stack([p.image for p in photos]))
    y = torch.from_numpy(np.stack([p.mask for p in photos]).astype(np.float32))[:, None]
    edge = np.stack([ndimage.binary_dilation(p.mask) ^ ndimage.binary_erosion(p.mask) for p in photos]).astype(np.float32)
    return x, y, torch.from_numpy(edge)[:, None]


def loss_fn(logits: torch.Tensor, y: torch.Tensor, edge: torch.Tensor, boundary_weight: float) -> torch.Tensor:
    w = 1.0 + boundary_weight * edge
    bce = F.binary_cross_entropy_with_logits(logits, y, weight=w)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def fit(model: UNet, photos: list[Photo], epochs: int, seed: int, boundary_weight: float) -> UNet:
    cfg = settings().model
    torch.manual_seed(seed)
    x, y, edge = tensors(photos)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    g = torch.Generator().manual_seed(seed)
    bs = int(cfg["batch"])
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), bs):
            idx = order[i : i + bs]
            xb, yb, eb = x[idx], y[idx], edge[idx]
            if torch.rand(1, generator=g).item() < 0.5:  # horizontal flip
                xb, yb, eb = xb.flip(-1), yb.flip(-1), eb.flip(-1)
            opt.zero_grad()
            loss_fn(model(xb), yb, eb, boundary_weight).backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def train(variant: str = "finetuned", scale: float = 1.0) -> Trained:
    """variant: generic (pretraining only), finetuned (the in-house model), no_boundary (fine-tuned without edge weight)."""
    import time

    cfg = settings().model
    seed = int(settings().engine["training_seed"])
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model = UNet(tuple(cfg["channels"]))
    bw = 0.0 if variant == "no_boundary" else float(cfg["boundary_weight"])
    pre = catalog(seed, max(64, int(cfg["pretrain"]["images"] * scale)), generic=True)
    fit(model, pre, int(cfg["pretrain"]["epochs"]), seed, bw)
    if variant != "generic":
        prod = catalog(seed + 100, max(64, int(cfg["finetune"]["images"] * scale)))
        fit(model, prod, int(cfg["finetune"]["epochs"]), seed + 1, bw)
    return Trained(model, variant, time.perf_counter() - t0)


@torch.no_grad()
def predict(model: UNet, photos: list[Photo], batch: int = 256) -> np.ndarray:
    """Foreground probability per pixel, [N, H, W]."""
    model.eval()
    out = []
    for i in range(0, len(photos), batch):
        x = torch.from_numpy(np.stack([p.image for p in photos[i : i + batch]]))
        out.append(torch.sigmoid(model(x))[:, 0].numpy())
    return np.concatenate(out)


def save(model: UNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load(path: Path) -> UNet:
    model = UNet(tuple(settings().model["channels"]))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model
