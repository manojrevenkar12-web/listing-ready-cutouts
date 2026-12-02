"""Cutout API: a product photo in, a marketplace-ready image out, with the route and the checks that decided it."""

from __future__ import annotations

import base64
import io
import os
import time
from functools import cache
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from PIL import Image, UnidentifiedImageError
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from cutouts.core.settings import ROOT, settings
from cutouts.marketplace.listing import make_listing, marketplace_checks
from cutouts.model.quality import QualityEstimator, escalation_threshold
from cutouts.model.train import load, predict
from cutouts.model.unet import UNet
from cutouts.services.external import CutoutClient, png_b64
from cutouts.world.catalog import CATEGORIES, Photo

app = FastAPI(title="Listing-ready cutouts", version="0.1.0")
REG = CollectorRegistry()
ROUTES = Counter("cutouts_requests_total", "Cutouts served", ["route", "category"], registry=REG)
SECONDS = Histogram("cutouts_request_seconds", "Time to serve a cutout", registry=REG)


@cache
def model() -> UNet:
    return load(ROOT / "models" / "finetuned.pt")


@cache
def quality() -> QualityEstimator:
    from cutouts.lab.experiments import estimator

    return estimator(model())[0]


@cache
def external() -> CutoutClient | None:
    url = os.environ.get("EXTERNAL_CUTOUT_URL")
    return CutoutClient(url, os.environ.get("EXTERNAL_CUTOUT_KEY", "")) if url else None


class CutoutIn(BaseModel):
    image_png_base64: str = Field(min_length=8)
    category: str


def _decode(b64: str) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(base64.b64decode(b64, validate=True))).convert("RGB")
    except (ValueError, UnidentifiedImageError) as e:
        raise HTTPException(422, "image_png_base64 is not a readable image") from e
    n = int(settings().world["size"])
    if img.size != (n, n):
        img = img.resize((n, n), Image.Resampling.BILINEAR)
    return (np.asarray(img).astype(np.float32) / 255).transpose(2, 0, 1)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return generate_latest(REG).decode()


@app.post("/v1/cutouts")
def cutout(body: CutoutIn) -> dict[str, Any]:
    if body.category not in CATEGORIES:
        raise HTTPException(422, f"category must be one of {', '.join(CATEGORIES)}")
    t0 = time.perf_counter()
    image = _decode(body.image_png_base64)
    n = image.shape[1]
    photo = Photo("request", body.category, image, np.zeros((n, n), bool), np.zeros((n, n), bool), np.zeros((n, n), bool), False)
    prob = predict(model(), [photo])[0]
    risk = float(quality().reject_risk(prob[None], [body.category])[0])
    route = "in_house"
    mask = prob > settings().model["threshold"]
    if risk > escalation_threshold():
        client = external()
        if client is None:
            route = "needs_api"  # no API configured: return the in-house result, flagged
        else:
            mask = client.cutout(image)
            route = "api"
    listing = make_listing(image, mask)
    checks = marketplace_checks(listing)
    ROUTES.labels(route, body.category).inc()
    SECONDS.observe(time.perf_counter() - t0)
    return {
        "route": route,
        "reject_risk": round(risk, 4),
        "escalation_threshold": round(escalation_threshold(), 4),
        "checks": checks,
        "listing_ready": all(checks.values()) and route != "needs_api",
        "mask_png_base64": png_b64(mask),
        "listing_png_base64": png_b64(listing) if listing is not None else None,
    }
