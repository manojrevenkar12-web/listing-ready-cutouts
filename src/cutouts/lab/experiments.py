"""Trains (or loads) the in-house models, fits the quality estimator, and runs every design on a split."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np
import torch

from cutouts.core.settings import CONFIG, ROOT, config_hash, settings
from cutouts.lab.designs import DESIGNS, metrics, run
from cutouts.marketplace.listing import truth_check
from cutouts.model import quality
from cutouts.model.quality import QualityEstimator
from cutouts.model.train import load, predict, save, train
from cutouts.model.unet import UNet
from cutouts.world.catalog import catalog

VARIANTS = ("generic", "finetuned", "no_boundary")
MODELS = ROOT / "models"


def training_hash() -> str:
    h = hashlib.sha256()
    for name in ("world.yaml", "model.yaml", "engine.yaml"):
        h.update((CONFIG / name).read_bytes())
    return h.hexdigest()[:16]


def models() -> dict[str, tuple[UNet, float]]:
    """Loads the trained models if they match the training config, otherwise trains and saves them."""
    meta_path = MODELS / "models.json"
    th = training_hash()
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    out: dict[str, tuple[UNet, float]] = {}
    for v in VARIANTS:
        path = MODELS / f"{v}.pt"
        if meta.get("training_hash") == th and path.exists():
            out[v] = (load(path), float(meta["seconds"][v]))
            continue
        t = train(v)
        save(t.model, path)
        out[v] = (t.model, t.seconds)
    meta_path.write_text(json.dumps({"training_hash": th, "seconds": {v: round(s, 1) for v, (_, s) in out.items()}}, indent=2) + "\n")
    return out


def measured_latency_ms(model: UNet) -> float:
    """Median single-photo inference time on this machine's CPU."""
    torch.set_num_threads(int(settings().model["torch_threads"]))
    x = torch.from_numpy(catalog(0, 1)[0].image)[None]
    times = []
    with torch.no_grad():
        for _ in range(30):
            t = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def estimator(model: UNet) -> tuple[QualityEstimator, float]:
    eng = settings().engine
    seed = int(eng["estimator_seed"])
    photos = catalog(seed, int(settings().model["quality_estimator"]["images"]))
    probs = predict(model, photos)
    rejected = np.array([truth_check(p > settings().model["threshold"], ph.mask).rejected for p, ph in zip(probs, photos, strict=True)])
    return quality.fit(probs, [p.category for p in photos], rejected, seed), float(rejected.mean())


def run_split(split: str) -> dict[str, Any]:
    eng = settings().engine
    seeds = [int(s) for s in eng["seeds"][split]]
    ms = models()
    est, est_base_rate = estimator(ms["finetuned"][0])
    latency = measured_latency_ms(ms["finetuned"][0])
    rows: dict[str, list] = {n: [] for n in DESIGNS}
    for seed in seeds:
        photos = catalog(seed, int(eng["images_per_seed"]))
        probs = {v: predict(m, photos) for v, (m, _) in ms.items()}
        cascade = run(DESIGNS["cascade"], photos, probs, est, latency, seed)
        rate = float(np.mean([r.route == "api" for r in cascade]))
        for name, d in DESIGNS.items():
            rows[name] += cascade if name == "cascade" else run(d, photos, probs, est, latency, seed, rate)
    designs = {n: metrics(r) for n, r in rows.items()}
    return {
        "split": split,
        "seeds": seeds,
        "config_hash": config_hash(),
        "photos": int(designs["cascade"]["photos"]),
        "in_house_latency_ms": latency,
        "training_seconds": {v: s for v, (_, s) in ms.items()},
        "escalation_threshold": quality.escalation_threshold(),
        "estimator_training_reject_rate": est_base_rate,
        "designs": designs,
    }


def write(split: str) -> dict[str, Any]:
    res = run_split(split)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{split}.json").write_text(json.dumps(res, indent=2) + "\n")
    return res
