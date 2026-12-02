import numpy as np

from cutouts.marketplace.listing import make_listing, marketplace_checks, truth_check
from cutouts.world.catalog import photo


def test_perfect_cutout_makes_a_compliant_listing():
    p = photo(5, 1, "shoes")
    listing = make_listing(p.image, p.mask)
    assert listing is not None
    checks = marketplace_checks(listing)
    assert all(checks.values()), checks
    assert not truth_check(p.mask, p.mask).rejected


def test_one_pixel_edge_shift_is_tolerated_but_lost_parts_and_blobs_are_not():
    p = photo(5, 2, "bags")
    assert not truth_check(np.roll(p.mask, 1, axis=1), p.mask).rejected
    assert truth_check(p.mask & ~p.thin, p.mask).rejected  # handle lost
    blob = p.mask.copy()
    blob[:6, :6] = True  # stray background blob in a corner shrinks the product in the frame
    assert truth_check(blob, p.mask).rejected


def test_empty_cutout():
    p = photo(5, 3)
    empty = np.zeros_like(p.mask)
    assert make_listing(p.image, empty) is None
    assert marketplace_checks(None)["has_product"] is False
    assert truth_check(empty, p.mask).rejected
