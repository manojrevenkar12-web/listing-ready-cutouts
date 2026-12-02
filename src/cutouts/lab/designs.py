"""Build, buy, or both. Every design cuts out the same photos; the truth scores what reaches the marketplace.

- buy_premium / buy_budget: every photo goes to an external API.
- build_generic: the in-house model trained on generic shapes only.
- build_finetuned: the in-house model fine-tuned on product photos.
- cascade: the fine-tuned model on every photo; photos the quality estimator flags go to the premium API.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from cutouts.core.rng import rng
from cutouts.core.settings import settings
from cutouts.marketplace.listing import truth_check
from cutouts.marketplace.metrics import boundary_f1, iou, shadow_kept, thin_recall
from cutouts.model.quality import QualityEstimator, escalation_threshold
from cutouts.services.external import simulate
from cutouts.world.catalog import Photo


@dataclass(frozen=True)
class Design:
    name: str
    model: str | None  # in-house model variant, or None
    api: str | None = None  # external API used for every photo, or for escalations
    escalate: str = "none"  # none | estimator | random


DESIGNS: dict[str, Design] = {
    "buy_premium": Design("buy_premium", None, "premium"),
    "buy_budget": Design("buy_budget", None, "budget"),
    "build_generic": Design("build_generic", "generic"),
    "build_finetuned": Design("build_finetuned", "finetuned"),
    "cascade": Design("cascade", "finetuned", "premium", "estimator"),
    "cascade_random_escalation": Design("cascade_random_escalation", "finetuned", "premium", "random"),
    "cascade_to_budget_api": Design("cascade_to_budget_api", "finetuned", "budget", "estimator"),
    "finetuned_without_edge_loss": Design("finetuned_without_edge_loss", "no_boundary"),
}


@dataclass
class Row:
    photo: Photo
    mask: np.ndarray
    route: str  # in_house | api
    cost_eur: float
    latency_ms: float
    rejected: bool


def run(
    d: Design,
    photos: list[Photo],
    probs: dict[str, np.ndarray],
    estimator: QualityEstimator,
    model_ms: float,
    seed: int,
    random_rate: float = 0.0,
) -> list[Row]:
    cfg = settings()
    own_cost = float(cfg.model["cost_per_image_eur"])
    thr = float(cfg.model["threshold"])
    risk = estimator.reject_risk(probs["finetuned"], [p.category for p in photos]) if d.escalate == "estimator" else None
    t = escalation_threshold()
    rows = []
    for i, p in enumerate(photos):
        if d.model is None:
            assert d.api is not None
            m, ms = simulate(d.api, p, seed)
            rows.append(Row(p, m, "api", float(cfg.services["external"][d.api]["price_eur"]), ms, False))
            continue
        m = probs[d.model][i] > thr
        cost, ms, route = own_cost, model_ms, "in_house"
        go = False
        if d.escalate == "estimator":
            assert risk is not None
            go = bool(risk[i] > t)
        elif d.escalate == "random":
            go = bool(rng(seed, "random-escalation", p.id).random() < random_rate)
        if go and d.api:
            m, api_ms = simulate(d.api, p, seed)
            cost += float(cfg.services["external"][d.api]["price_eur"])
            ms += api_ms
            route = "api"
        rows.append(Row(p, m, route, cost, ms, False))
    for r in rows:
        r.rejected = truth_check(r.mask, r.photo.mask).rejected
    return rows


def metrics(rows: list[Row]) -> dict[str, Any]:
    reject_cost = float(settings().marketplace["rejected_listing_cost_eur"])
    n = len(rows)
    thin = [x for r in rows if (x := thin_recall(r.mask, r.photo.thin)) is not None]
    shadow = [x for r in rows if (x := shadow_kept(r.mask, r.photo.shadow)) is not None]
    by_cat: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_cat[r.photo.category].append(r)
    processing = sum(r.cost_eur for r in rows)
    rejected = sum(r.rejected for r in rows)
    return {
        "photos": float(n),
        "iou": float(np.mean([iou(r.mask, r.photo.mask) for r in rows])),
        "boundary_f1": float(np.mean([boundary_f1(r.mask, r.photo.mask) for r in rows])),
        "thin_parts_kept": float(np.mean(thin)) if thin else 0.0,
        "shadow_kept": float(np.mean(shadow)) if shadow else 0.0,
        "rejected_per_1k": 1000 * rejected / n,
        "rejected_low_contrast_per_1k": 1000 * float(np.mean([float(r.rejected) for r in rows if r.photo.low_contrast] or [0.0])),
        "sent_to_api": float(np.mean([r.route == "api" for r in rows])),
        "processing_eur_per_1k": 1000 * processing / n,
        "total_eur_per_1k": 1000 * (processing + reject_cost * rejected) / n,
        "p50_latency_ms": float(np.percentile([r.latency_ms for r in rows], 50)),
        "p95_latency_ms": float(np.percentile([r.latency_ms for r in rows], 95)),
        "by_category": {
            c: {
                "rejected_per_1k": 1000 * float(np.mean([r.rejected for r in rs])),
                "iou": float(np.mean([iou(r.mask, r.photo.mask) for r in rs])),
                "sent_to_api": float(np.mean([r.route == "api" for r in rs])),
            }
            for c, rs in sorted(by_cat.items())
        },
    }
