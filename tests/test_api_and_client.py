import base64
import io

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cutouts.api import app as api
from cutouts.services.external import CutoutClient, png_b64
from cutouts.world.catalog import photo


@pytest.fixture
def client(tiny_model, monkeypatch):
    from cutouts.marketplace.listing import truth_check
    from cutouts.model import quality
    from cutouts.model.train import predict
    from cutouts.world.catalog import catalog

    photos = catalog(15, 120)
    probs = predict(tiny_model, photos)
    rej = np.array([truth_check(p > 0.5, ph.mask).rejected for p, ph in zip(probs, photos, strict=True)])
    est = quality.fit(probs, [p.category for p in photos], rej, 0)
    monkeypatch.setattr(api, "model", lambda: tiny_model)
    monkeypatch.setattr(api, "quality", lambda: est)
    monkeypatch.setattr(api, "external", lambda: None)
    return TestClient(api.app)


def test_cutout_endpoint_returns_listing_route_and_checks(client):
    p = photo(41, 0, "bottles")
    r = client.post("/v1/cutouts", json={"image_png_base64": png_b64(p.image), "category": "bottles"})
    assert r.status_code == 200
    body = r.json()
    assert body["route"] in ("in_house", "needs_api")
    assert set(body["checks"]) == {"has_product", "white_background", "fills_frame", "not_cut_off"}
    listing = Image.open(io.BytesIO(base64.b64decode(body["listing_png_base64"])))
    assert listing.size == (64, 64)
    assert b"cutouts_requests_total" in client.get("/metrics").content


def test_bad_requests(client):
    assert client.post("/v1/cutouts", json={"image_png_base64": "bm90IGFuIGltYWdl", "category": "shoes"}).status_code == 422
    assert client.post("/v1/cutouts", json={"image_png_base64": png_b64(photo(1, 1).image), "category": "cars"}).status_code == 422


def test_external_client_reads_the_alpha_channel():
    p = photo(2, 2, "shoes")

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers["x-api-key"] == "k" and b"image_file" in req.content
        rgba = np.zeros((64, 64, 4), np.uint8)
        rgba[..., 3] = p.mask * 255
        buf = io.BytesIO()
        Image.fromarray(rgba).save(buf, format="PNG")
        return httpx.Response(200, content=buf.getvalue())

    c = CutoutClient("https://api.example", "k", transport=httpx.MockTransport(handler))
    assert np.array_equal(c.cutout(p.image), p.mask)

    def wrong_size(req: httpx.Request) -> httpx.Response:
        buf = io.BytesIO()
        Image.new("RGBA", (10, 10)).save(buf, format="PNG")
        return httpx.Response(200, content=buf.getvalue())

    with pytest.raises(ValueError):
        CutoutClient("https://api.example", "k", transport=httpx.MockTransport(wrong_size)).cutout(p.image)
