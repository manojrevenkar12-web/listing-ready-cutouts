"""Writes ui/public/snapshot.json and before/after sample images from held-out photos."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from PIL import Image

from cutouts.core.settings import ROOT, settings
from cutouts.lab.experiments import estimator, models
from cutouts.marketplace.listing import make_listing, truth_check
from cutouts.model.quality import escalation_threshold
from cutouts.model.train import predict
from cutouts.services.external import simulate
from cutouts.world.catalog import CATEGORIES, catalog

UI = ROOT / "ui" / "public"


def _save(arr: np.ndarray, name: str, scale: int = 4) -> str:
    a = (arr.transpose(1, 2, 0) * 255).astype(np.uint8)
    img = Image.fromarray(a).resize((a.shape[1] * scale, a.shape[0] * scale), Image.Resampling.NEAREST)
    (UI / "samples").mkdir(parents=True, exist_ok=True)
    img.save(UI / "samples" / name)
    return f"samples/{name}"


def samples() -> list[dict[str, Any]]:
    eng = settings().engine
    seed = int(eng["seeds"]["heldout"][0])
    ms = models()
    est, _ = estimator(ms["finetuned"][0])
    photos = catalog(seed, 200)
    probs = predict(ms["finetuned"][0], photos)
    risk = est.reject_risk(probs, [p.category for p in photos])
    t = escalation_threshold()
    by_cat: dict[str, list[int]] = {c: [i for i, p in enumerate(photos) if p.category == c] for c in CATEGORIES}
    order: list[int] = []
    while len(order) < int(eng["samples_for_dashboard"]) and any(by_cat.values()):
        for c in CATEGORIES:
            if by_cat[c] and len(order) < int(eng["samples_for_dashboard"]):
                order.append(by_cat[c].pop(0))
    out: list[dict[str, Any]] = []
    for i in order:
        p = photos[i]
        go = bool(risk[i] > t)
        own = probs[i] > settings().model["threshold"]
        mask = simulate("premium", p, seed)[0] if go else own
        listing = make_listing(p.image, mask)
        if listing is None:
            continue
        cut = np.where(mask[None], p.image, np.float32(0.92))
        out.append(
            {
                "id": p.id,
                "category": p.category,
                "route": "api" if go else "in_house",
                "reject_risk": round(float(risk[i]), 3),
                "in_house_would_be_rejected": truth_check(own, p.mask).rejected,
                "rejected": truth_check(mask, p.mask).rejected,
                "photo": _save(p.image, f"{p.id}-photo.png"),
                "cutout": _save(cut, f"{p.id}-cutout.png"),
                "listing": _save(listing, f"{p.id}-listing.png"),
            }
        )
    return out


def write_snapshot() -> None:
    r = json.loads((ROOT / "results" / "heldout.json").read_text())
    keep = (
        "rejected_per_1k",
        "iou",
        "boundary_f1",
        "thin_parts_kept",
        "sent_to_api",
        "processing_eur_per_1k",
        "total_eur_per_1k",
        "p50_latency_ms",
        "p95_latency_ms",
        "by_category",
    )
    snap = {
        "seeds": r["seeds"],
        "config_hash": r["config_hash"],
        "photos": r["photos"],
        "in_house_latency_ms": r["in_house_latency_ms"],
        "escalation_threshold": r["escalation_threshold"],
        "rejected_listing_cost_eur": settings().marketplace["rejected_listing_cost_eur"],
        "designs": {k: {m: v[m] for m in keep} for k, v in r["designs"].items()},
        "samples": samples(),
    }
    UI.mkdir(parents=True, exist_ok=True)
    (UI / "snapshot.json").write_text(json.dumps(snap, indent=1) + "\n")
