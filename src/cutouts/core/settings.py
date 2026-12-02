"""Every tunable lives in config/. Code reads it here and nowhere else."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml

# A source checkout finds config/ next to src/; an installed package (the container image) sets CUTOUTS_ROOT.
ROOT = Path(os.environ.get("CUTOUTS_ROOT") or Path(__file__).resolve().parents[3])
CONFIG = ROOT / "config"


def load_yaml(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((CONFIG / name).read_text())
    return data


@dataclass(frozen=True)
class Settings:
    world: dict[str, Any]
    model: dict[str, Any]
    services: dict[str, Any]
    marketplace: dict[str, Any]
    engine: dict[str, Any]


@cache
def settings() -> Settings:
    return Settings(*(load_yaml(f"{n}.yaml") for n in ("world", "model", "services", "marketplace", "engine")))


def config_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(CONFIG.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(CONFIG)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]
