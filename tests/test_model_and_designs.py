import numpy as np
import torch

from cutouts.lab.designs import DESIGNS, metrics, run
from cutouts.marketplace.listing import truth_check
from cutouts.model import quality
from cutouts.model.train import loss_fn, predict, save
from cutouts.model.unet import UNet
from cutouts.services.external import simulate
from cutouts.world.catalog import catalog


def test_unet_shapes_and_edge_weighted_loss():
    m = UNet((8, 16, 32))
    x = torch.rand(2, 3, 64, 64)
    assert m(x).shape == (2, 1, 64, 64)
    y = torch.zeros(2, 1, 64, 64)
    edge = torch.ones(2, 1, 64, 64)
    logits = torch.zeros(2, 1, 64, 64)
    assert loss_fn(logits, y, edge, 4.0) > loss_fn(logits, y, edge, 0.0)


def test_training_lowers_the_loss_and_round_trips(tmp_path):
    from cutouts.model.train import fit, tensors

    torch.manual_seed(0)
    photos = catalog(11, 48)
    x, y, edge = tensors(photos)
    m = UNet((8, 16, 32))
    m.eval()
    with torch.no_grad():
        before = float(loss_fn(m(x), y, edge, 4.0))
    fit(m, photos, epochs=10, seed=0, boundary_weight=4.0)
    with torch.no_grad():
        after = float(loss_fn(m(x), y, edge, 4.0))
    assert after < before
    save(m, tmp_path / "m.pt")
    probs = predict(m, photos[:3])
    assert probs.shape == (3, 64, 64)


def test_committed_model_cuts_out_products(tiny_model):
    photos = catalog(11, 60)
    probs = predict(tiny_model, photos)
    acc = np.mean([((p > 0.5) == ph.mask).mean() for p, ph in zip(probs, photos, strict=True)])
    assert acc > 0.95


def test_simulated_apis_are_reproducible_and_budget_is_worse():
    photos = catalog(12, 200)
    a = [simulate("budget", p, 1)[0] for p in photos]
    assert all(np.array_equal(x, simulate("budget", p, 1)[0]) for x, p in zip(a, photos, strict=True))
    rej = {api: np.mean([truth_check(simulate(api, p, 1)[0], p.mask).rejected for p in photos]) for api in ("premium", "budget")}
    assert rej["budget"] > rej["premium"]


def test_escalation_threshold_is_priced():
    assert abs(quality.escalation_threshold() - 0.02 / (0.6 * 0.85)) < 1e-9


def test_cascade_beats_its_parts_on_total_cost(tiny_model):
    train_photos = catalog(13, 200)
    probs_t = predict(tiny_model, train_photos)
    rejected = np.array([truth_check(p > 0.5, ph.mask).rejected for p, ph in zip(probs_t, train_photos, strict=True)])
    est = quality.fit(probs_t, [p.category for p in train_photos], rejected, 0)
    photos = catalog(14, 200)
    probs = {"finetuned": predict(tiny_model, photos)}
    res = {n: metrics(run(DESIGNS[n], photos, probs, est, 5.0, 14)) for n in ("buy_premium", "build_finetuned", "cascade")}
    assert res["cascade"]["total_eur_per_1k"] < res["build_finetuned"]["total_eur_per_1k"]
    assert res["cascade"]["processing_eur_per_1k"] < res["buy_premium"]["processing_eur_per_1k"]
    assert 0 < res["cascade"]["sent_to_api"] < 1
