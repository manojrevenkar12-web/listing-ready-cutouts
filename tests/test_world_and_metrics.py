import numpy as np

from cutouts.marketplace.metrics import boundary_f1, iou, shadow_kept, thin_recall
from cutouts.world.catalog import CATEGORIES, catalog, photo


def test_photos_are_reproducible_and_valid():
    a, b = photo(3, 5), photo(3, 5)
    assert np.array_equal(a.image, b.image) and np.array_equal(a.mask, b.mask)
    assert a.image.shape == (3, 64, 64) and a.image.min() >= 0 and a.image.max() <= 1
    assert a.mask.any() and not (a.mask & a.shadow).any() and not (a.thin & ~a.mask).any()


def test_every_category_appears_and_thin_parts_exist_where_expected():
    ps = catalog(4, 300)
    assert {p.category for p in ps} == set(CATEGORIES)
    assert all(p.thin.any() for p in ps if p.category in ("bags", "jewellery"))
    assert any(p.low_contrast for p in ps) and any(p.shadow.any() for p in ps)


def test_metrics():
    m = np.zeros((10, 10), bool)
    m[2:8, 2:8] = True
    assert iou(m, m) == 1.0 and boundary_f1(m, m) == 1.0
    shifted = np.roll(m, 1, axis=1)
    assert 0.6 < iou(shifted, m) < 1.0 and boundary_f1(shifted, m, tol=1) > 0.9
    thin = np.zeros_like(m)
    thin[2, 2:8] = True
    assert thin_recall(m & ~thin, thin) == 0.0 and thin_recall(m, thin) == 1.0
    assert shadow_kept(m, np.zeros_like(m)) is None
