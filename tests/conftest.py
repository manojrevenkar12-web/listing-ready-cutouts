from __future__ import annotations

import pytest

from cutouts.core.settings import ROOT
from cutouts.model.train import load
from cutouts.model.unet import UNet


@pytest.fixture(scope="session")
def tiny_model() -> UNet:
    """The committed fine-tuned weights (models/finetuned.pt); training itself is tested separately."""
    return load(ROOT / "models" / "finetuned.pt")
