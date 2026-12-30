from __future__ import annotations

import base64
import io
import json
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import photo_lean, switches

SIDES = (-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75)
HEIGHTS = (-5, 0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60)
PAPER, COLUMNS, TILE = "e6e6e2", 4, 330
LONGEST = 768
THIN, LOW, TALL = 0.25, 0.5, 0.65
STEPS = {"low": (0, 15, 22, 30, 38), "mid": (0, 8, 15, 22), "tall": (0, 8, 15)}
LESS = {"low": 0, "mid": 8, "tall": 8}
TALL_LESS, LEAST, MOST = 9, 3, 38


def shown(picture: Image.Image) -> dict[str, Any]:
    data = io.BytesIO()
    picture.save(data, "PNG")
    return {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii"), "detail": "high"}


def content(photo: bytes, question: str, page: Image.Image | None = None) -> list[dict[str, Any]]:
    picture = Image.open(io.BytesIO(photo)).convert("RGB")
    picture.thumbnail((LONGEST, LONGEST))
    return [{"type": "input_text", "text": question}, shown(picture)] + ([] if page is None else [shown(page)])


def sheet(renders: bytes, marks: tuple[str, ...], trim: float) -> Image.Image:
    source = Image.open(io.BytesIO(renders)).convert("RGB")
    size = source.width // COLUMNS
    edge, rows = round(size * trim), (len(marks) + COLUMNS - 1) // COLUMNS
    page = Image.new("RGB", (COLUMNS * TILE, rows * TILE), "#" + PAPER)
    pen, font = ImageDraw.Draw(page), ImageFont.load_default(26)
    for k, mark in enumerate(marks):
        row, column = divmod(k, COLUMNS)
        left, top = column * size, row * size
        x, y = column * TILE, row * TILE
        page.paste(source.crop((left + edge, top + edge, left + size - edge, top + size - edge)).resize((TILE, TILE), Image.LANCZOS), (x, y))
        pen.text((x + 10, y + 8), mark, fill="#c00000", font=font)
        pen.rectangle((x, y, x + TILE - 1, y + TILE - 1), outline="#888888")
    return page


def form(name: str, **kinds: Any) -> dict[str, Any]:
    return {"format": {"type": "json_schema", "name": name, "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": list(kinds), "properties": {key: kind if isinstance(kind, dict) else {"type": kind} for key, kind in kinds.items()}}}}


PHOTO_FORM = form("camera", measurements={"type": "array", "items": {"type": "string"}}, elevation="number", least="number", most="number", top={"type": "string", "enum": ["hidden", "sliver", "clear", "wide"]})
SIDE_FORM = form("direction", evidence="string", angle="number", sure="integer", same_all_round="boolean")
HEIGHT_FORM = form("height", evidence="string", elevation="number", sure="integer")


def degrees(answer: str, name: str = "elevation") -> float | None:
    try:
        value = float(json.loads(answer)[name])
    except (ValueError, TypeError, KeyError):
        return None
    return value if -90 <= value <= 90 else None


def side(answer: str) -> float | None:
    angle = degrees(answer, "angle")
    return 0.0 if angle is not None and json.loads(answer).get("same_all_round") else angle


def shape(pair: bytes) -> str | None:
    px = np.asarray(Image.open(io.BytesIO(pair)).convert("RGB"))
    half, high, wide = px.shape[1] // 2, [], []
    for tile in (px[:, :half], px[:, half:]):
        rows, columns = np.nonzero((tile < 245).any(axis=-1))
        if not rows.size:
            return None
        high.append(int(rows.max() - rows.min()) + 1)
        wide.append(int(columns.max() - columns.min()) + 1)
    if min(wide) < THIN * max(wide):
        return None
    ratio = max(high) / max(wide)
    return "tall" if ratio >= TALL else "low" if ratio < LOW else "mid"


def lean(kind: str, above: float, compared: float | None = None) -> int:
    if kind == "tall" and compared is not None:
        goal = (above + compared) / 2 - TALL_LESS
        return round(min(MOST, goal)) if goal >= LEAST else 0
    if switches.LEAN_AS_READ and kind != "tall" and above >= photo_lean.FULL:
        return min(MOST, int(above + 0.5))
    return min(STEPS[kind], key=lambda step: (abs(step - (above - LESS[kind])), step))
