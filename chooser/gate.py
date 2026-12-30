from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

from . import rater
from .ratings import BARS, NEAR, unsure

BAR = 0.0


def _cells(shot: bytes) -> rater.Cells:
    with Image.open(io.BytesIO(shot)) as view:
        return rater.view_cells(np.asarray(view.convert("RGB")))


def patches(module: Any) -> int:
    return sum(len(_cells(shot)[1]) for shot in module.shots)


def _rate(photo: bytes, modules: list[Any], exact: bool = False) -> None:
    for module, number in zip(modules, rater.rated(photo, [[_cells(shot) for shot in module.shots] for module in modules], exact=exact) if modules else [], strict=True):
        module.rating = number


def order(photo: bytes, modules: list[Any]) -> None:
    _rate(photo, [module for module in modules if module.rating is None])
    _rate(photo, [modules[k] for k in unsure([module.rating for module in modules], BARS[:1])], exact=True)


def closer(photo: bytes, before: Any, after: Any, lead: float = BAR) -> bool:
    _rate(photo, [module for module in (before, after) if module.rating is None])
    if abs(after.rating - before.rating - lead) < NEAR:
        _rate(photo, [before, after], exact=True)
    return after.rating > before.rating + lead
