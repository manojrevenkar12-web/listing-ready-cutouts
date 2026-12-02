"""Predicts, from the in-house model's own output, whether a listing built from it would be rejected. It reads only
the probability map and the category the seller picked, so it runs on every photo for free."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from sklearn.ensemble import GradientBoostingClassifier

from cutouts.core.settings import settings
from cutouts.world.catalog import CATEGORIES

FEATURES = (
    "uncertain_share",
    "mean_entropy",
    "edge_to_area",
    "area_share",
    "components",
    "border_touch",
    "thin_share",
    *(f"cat_{c}" for c in CATEGORIES),
)


def features(prob: np.ndarray, category: str) -> np.ndarray:
    m = prob > settings().model["threshold"]
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    area = max(int(m.sum()), 1)
    edge = m & ~ndimage.binary_erosion(m)
    _, comps = ndimage.label(m)
    border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]).mean()
    thin = m & ~ndimage.binary_opening(m, iterations=1)
    return np.array(
        [((prob > 0.2) & (prob < 0.8)).mean(), ent.mean(), edge.sum() / area, m.mean(), comps, border, thin.sum() / area]
        + [float(category == c) for c in CATEGORIES],
        dtype=float,
    )


@dataclass
class QualityEstimator:
    model: GradientBoostingClassifier

    def reject_risk(self, probs: np.ndarray, categories: list[str]) -> np.ndarray:
        x = np.stack([features(p, c) for p, c in zip(probs, categories, strict=True)])
        out: np.ndarray = self.model.predict_proba(x)[:, 1]
        return out


def fit(probs: np.ndarray, categories: list[str], rejected: np.ndarray, seed: int) -> QualityEstimator:
    cfg = settings().model["quality_estimator"]
    x = np.stack([features(p, c) for p, c in zip(probs, categories, strict=True)])
    clf = GradientBoostingClassifier(n_estimators=int(cfg["n_estimators"]), max_depth=int(cfg["max_depth"]), random_state=seed)
    clf.fit(x, rejected.astype(int))
    return QualityEstimator(clf)


def escalation_threshold() -> float:
    """Escalate when the expected cost of a rejection the API would have prevented exceeds the API price."""
    mk = settings().marketplace
    price = settings().services["external"][mk["escalation"]["api"]]["price_eur"]
    return float(price / (mk["rejected_listing_cost_eur"] * mk["escalation"]["expected_fix_rate"]))
