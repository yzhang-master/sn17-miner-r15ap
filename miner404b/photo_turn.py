from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from decimal import ROUND_HALF_EVEN, Decimal

import numpy as np
from PIL import Image, UnidentifiedImageError
from witness_client import RenderRejected

from . import measure_own, photo_lean

TURNS = (-60, -45, -30, -15, 0, 15, 30, 45, 60)
FIRST, SIDE_OF = (-30, 0, 30), {1: (15, 45, 60), -1: (-15, -45, -60)}
SMALLEST, LARGEST = 20, 40
GAIN = 110
LEAST = 800
ALIKE = 20
COLOURS = 85
CELL = 8
STEP = 5
SIDE, GROUND = 384, "ff00ff"
RADIUS, FIELD = 4.0, 30.0
EDGE = 3
_SIZE, _BAKE = photo_lean._SIZE, photo_lean._BAKE
Draw = Callable[[str, tuple[int, ...], float], bytes]


def camera_height(heights: Sequence[Decimal]) -> float | None:
    if not heights or sum(heights) > photo_lean.FLAT * len(heights):
        return None
    return float((sum(heights) / len(heights)).quantize(Decimal("0.1"), ROUND_HALF_EVEN))


def photo_outline(photo: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    found = measure_own.photo_mask(photo)
    if found is None:
        return None
    mask = np.asarray(found[0], bool)
    if mask[:EDGE].any() or mask[-EDGE:].any() or mask[:, :EDGE].any() or mask[:, -EDGE:].any():
        return None
    return filled(mask), np.asarray(found[1]).astype(np.int64)


def _reached(free: np.ndarray) -> np.ndarray:
    seen = np.zeros_like(free)
    seen[0], seen[-1], seen[:, 0], seen[:, -1] = free[0], free[-1], free[:, 0], free[:, -1]
    while True:
        more = seen.copy()
        more[1:] |= seen[:-1]
        more[:-1] |= seen[1:]
        more[:, 1:] |= seen[:, :-1]
        more[:, :-1] |= seen[:, 1:]
        more &= free
        if np.array_equal(more, seen):
            return seen
        seen = more


def _pieces(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    none = mask.size
    label = np.where(mask, np.arange(none).reshape(mask.shape), none)
    while True:
        more = label.copy()
        more[1:] = np.minimum(more[1:], label[:-1])
        more[:-1] = np.minimum(more[:-1], label[1:])
        more[:, 1:] = np.minimum(more[:, 1:], label[:, :-1])
        more[:, :-1] = np.minimum(more[:, :-1], label[:, 1:])
        more[~mask] = none
        if np.array_equal(more, label):
            break
        label = more
    count = np.bincount(label[mask], minlength=none + 1)
    return mask & (25 * count[label] >= count.max())


def off_ground(rgb: np.ndarray, ground: np.ndarray, noise: float, near: float, rims: bool, soft: float) -> np.ndarray:
    share = rgb / np.maximum(ground, 1.0)
    light, blue = share.mean(-1), share[..., 2] - share[..., 0]
    line = (light < 1.0) & (light > 0.42) & (blue > -0.04 - 0.1 * (1.0 - light)) & (blue < 1.15 * (1.0 - light) + 0.03) & (np.abs(share[..., 1] - (share[..., 0] + share[..., 2]) / 2) < 0.025)
    grey, slope = rgb.mean(-1), np.zeros(rgb.shape[:2])
    slope[:, 1:-1] = np.abs(grey[:, 2:] - grey[:, :-2])
    slope[1:-1] = np.maximum(slope[1:-1], np.abs(grey[2:] - grey[:-2]))
    smooth, plain = slope <= soft, np.abs(rgb - ground).max(-1) <= near * max(18.0, 3 * noise + 8)
    thin = lambda mask: mask & ~measure_own._morph(measure_own._morph(mask, 0, 2), 2, 0)
    free = plain | line & smooth
    if rims:
        free |= thin(line & ~smooth)
    reached = _reached(free)
    rest = ~reached
    rest &= ~(thin(rest) & (line | plain))
    return _pieces(measure_own._fill(measure_own._morph(measure_own._morph(rest, 0, 1), 4, 3)))


def photo_outlines(photo: bytes) -> tuple[tuple[np.ndarray, np.ndarray], ...] | None:
    rgb = measure_own.rgb256(photo)
    ground, noise, border = measure_own._plane(rgb)
    inside = lambda mask: not (mask[:EDGE].any() or mask[-EDGE:].any() or mask[:, :EDGE].any() or mask[:, -EDGE:].any())
    alike = lambda one, other: bool(other.any()) and measure_own.iou(one, other) >= 0.8
    colours = rgb.astype(np.int64)
    for soft in (9.0, 14.0):
        over, short = ([off_ground(rgb, ground, noise, near, rims, soft) for near in (1.0, 0.7, 1.4)] for rims in (True, False))
        for masks in (over, short):
            if masks[0].sum() >= 80 and all(inside(mask) and alike(masks[0], mask) for mask in masks) and alike(masks[0], short[0]):
                return (filled(masks[1]), colours), (filled(masks[2]), colours)
    if photo_outline(photo) is None:
        return None
    outer = [measure_own._seg(rgb, ground, noise, border, near) for near in (0.75, 1.25)]
    return tuple((filled(mask), colours) for mask in outer) if all(mask is not None and inside(mask) for mask in outer) else None


def tiles(picture: bytes, count: int) -> list[tuple[np.ndarray, np.ndarray]] | None:
    with Image.open(io.BytesIO(picture)) as image:
        rgb = np.asarray(image.convert("RGB")).astype(np.int64)
    columns = math.isqrt(count - 1) + 1
    rows = -(-count // columns)
    if rgb.shape != (rows * SIDE, columns * SIDE, 3):
        return None
    ground = np.array([int(GROUND[i:i + 2], 16) for i in (0, 2, 4)], np.int64)
    found = []
    for k in range(count):
        y, x = k // columns * SIDE, k % columns * SIDE
        tile = rgb[y:y + SIDE, x:x + SIDE]
        mask = np.abs(tile - ground).max(-1) > 8
        if mask.sum() < 400 or mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            return None
        found.append((mask, tile))
    return found


def filled(mask: np.ndarray) -> np.ndarray:
    reach = np.logical_or.accumulate
    rows = reach(mask, 1) & reach(mask[:, ::-1], 1)[:, ::-1]
    columns = reach(mask, 0) & reach(mask[::-1], 0)[::-1]
    return rows & columns


def _middle(mask: np.ndarray) -> tuple[float, float]:
    out = []
    for axis in (0, 1):
        reach = np.cumsum(mask.sum(axis))
        total = int(reach[-1])
        out.append((int(np.searchsorted(reach * 100, total)) + int(np.searchsorted(reach * 100, 99 * total)) + 1) / 2)
    return out[0], out[1]


def laid(outline: np.ndarray, target: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    side, size = len(target), len(outline)
    padded = np.zeros((size + 1, size + 1), bool)
    padded[:size, :size] = outline
    area, grid = int(target.sum()), np.arange(side) + 0.5
    (ax, ay), (bx, by) = _middle(outline), _middle(target)

    def under(place: list[float]) -> tuple[np.ndarray, np.ndarray]:
        scale, dx, dy = place
        ix = np.floor((grid - bx - dx) / scale + ax)
        iy = np.floor((grid - by - dy) / scale + ay)
        return np.where((ix < 0) | (ix >= size), size, ix).astype(np.int64), np.where((iy < 0) | (iy >= size), size, iy).astype(np.int64)

    def common(place: list[float]) -> float:
        ix, iy = under(place)
        there = padded[iy][:, ix]
        both = int(np.count_nonzero(there & target))
        return both / (int(np.count_nonzero(there)) + area - both)

    place = [math.sqrt(area / int(outline.sum())), 0.0, 0.0]
    best, grow, move = common(place), 1.0625, 6.0
    for _ in range(5):
        while True:
            before = best
            for index in range(3):
                for sign in (1, -1):
                    while True:
                        other = list(place)
                        if index:
                            other[index] += sign * move
                        else:
                            other[0] = other[0] * grow if sign > 0 else other[0] / grow
                        value = common(other)
                        if value <= best:
                            break
                        best, place = value, other
            if best - before < 0.0001:
                break
        grow, move = 1.0 + (grow - 1.0) / 2, move / 2
    return math.floor(best * 1000 + 0.5), *under(place)


def colour_gap(mask: np.ndarray, colours: np.ndarray, ix: np.ndarray, iy: np.ndarray, target: np.ndarray, photo: np.ndarray) -> int | None:
    padded, painted = np.zeros((SIDE + 1, SIDE + 1), bool), np.zeros((SIDE + 1, SIDE + 1, 3), np.int64)
    padded[:SIDE, :SIDE], painted[:SIDE, :SIDE] = mask, colours
    both = (padded[iy][:, ix] & target)[..., None]
    cells = len(target) // CELL
    summed = lambda x: x.reshape(cells, CELL, cells, CELL, -1).sum((1, 3)).reshape(cells * cells, -1)
    count, off = summed(both.astype(np.int64)), summed((painted[iy][:, ix] - photo) * both)
    use = count[:, 0] >= CELL * CELL // 2
    if int(use.sum()) < 20:
        return None
    count, off = count[use], off[use]
    total = int(count.sum())
    return 100 * int(np.abs(off * total - count * off.sum(0)).sum()) // (3 * total * total)


def standing(values: dict[int, int]) -> int:
    return max(values[0], *((values[0] + 2 * values[side]) // 3 for side in (-15, 15)))


def best_turn(values: dict[int, int]) -> int:
    best = max(TURNS, key=lambda turn: (values[turn], -abs(turn), turn))
    if best in (TURNS[0], TURNS[-1]) or values[best] < LEAST or values[best] - standing(values) < GAIN:
        return 0
    if any(values[best] - values[turn] <= ALIKE for turn in TURNS if abs(turn - best) >= 30):
        return 0
    left, right = values[best - 15], values[best + 15]
    bend = 2 * (2 * values[best] - left - right)
    steps = (6 * abs(right - left) + bend) // (2 * bend) if bend > 0 else 0
    turn = best + STEP * (steps if right > left else -steps)
    return turn if SMALLEST <= abs(turn) <= LARGEST else 0


def level(source: str) -> str | None:
    if photo_lean.leaned(source, 0) is None:
        return None
    start, end = source.rfind(_SIZE) + len(_SIZE), source.rfind(_BAKE)
    return source[:start] + source[end:]


def turned(source: str, angle: int) -> str:
    start = source.rfind(_SIZE) + len(_SIZE)
    return source[:start] + f"  root.rotation.y = {angle} * Math.PI / 180;\n" + source[start:]


def needed(photo: bytes, source: str, heights: Sequence[Decimal], draw: Draw) -> int:
    height, flat = camera_height(heights), level(source)
    if height is None or flat is None:
        return 0
    found = photo_outline(photo)
    if found is None:
        return 0
    target, colours = found

    def look(tile: tuple[np.ndarray, np.ndarray]) -> tuple[int, int | None]:
        value, ix, iy = laid(filled(tile[0]), target)
        return value, colour_gap(*tile, ix, iy, target, colours)

    def views(turns: tuple[int, ...]) -> bool:
        drawn = tiles(draw(source, turns, height), len(turns))
        for turn, tile in zip(turns, drawn or (), strict=False):
            seen[turn] = look(tile)
            if turn == 0:
                stands.append(tile[0])
        return drawn is not None

    def closer(gap: int | None) -> bool:
        return gap is not None and now is not None and 100 * gap <= COLOURS * now

    seen: dict[int, tuple[int, int | None]] = {}
    stands: list[np.ndarray] = []
    if not views(FIRST):
        return 0
    now, toward = seen[0][1], 1 if seen[30][0] > seen[-30][0] else -1
    if seen[30 * toward][0] - seen[0][0] < GAIN:
        return 0
    side, values = 0, {}
    for turns in (SIDE_OF[toward], SIDE_OF[-toward]):
        if not views(turns):
            return 0
        values = {turn: seen[turn][0] if turn in seen else 0 for turn in TURNS}
        side = best_turn(values)
        if side * toward <= 0 or not closer(seen[max(TURNS, key=lambda turn: values[turn])][1]):
            return 0
    upright = tiles(draw(flat, (0,), height), 1)
    if upright is None or not np.array_equal(upright[0][0], stands[0]):
        return 0
    last = tiles(draw(turned(source, -side), (0,), height), 1)
    if last is None:
        return 0
    value, gap = look(last[0])
    return -side if value >= LEAST and value - standing(values) >= GAIN and closer(gap) else 0


FURTHEST = 50
NEAR = 15
OUTLINE, COLOUR = 150, 2.5
CLEAR = 0.35
BETTER = 1.0
BROADER = 130
COVERS, STANDS = 800, 700
_FIT = "  const box = new THREE.Box3().setFromObject(root);\n"


def unleaned(source: str) -> str | None:
    start = source.rfind(_SIZE)
    ends = [end for end in (source.find(_BAKE, start), source.find(_FIT, start)) if end >= 0]
    if start < 0 or not ends:
        return None
    start, end = start + len(_SIZE), min(ends)
    return source[:start] + "".join(line for line in source[start:end].splitlines(True) if "root.rotation.x" not in line) + source[end:]


class PhotoSide:

    def __init__(self, photo: bytes, heights: Sequence[Decimal], draw: Draw) -> None:
        self.photo, self.height, self.draw = photo, camera_height(heights), draw
        self.readings: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None
        self.read = False
        self.answers: dict[str, int | None] = {}
        self.widths: dict[str, list[int]] = {}

    def off(self, source: str) -> int | None:
        if source not in self.answers:
            self.answers[source] = self._off(source)
        return self.answers[source]

    def agrees(self, source: str, turn: int = 0) -> bool | None:
        off = self.off(source)
        if off is None or turn and abs(off) == TURNS[-1]:
            return None
        return abs(off + turn) <= NEAR + 2

    def turn(self, source: str) -> int:
        off = self.off(source)
        if off is None or not SMALLEST <= abs(off) <= FURTHEST:
            return 0
        below, more = divmod(off - TURNS[0], TURNS[1] - TURNS[0])
        widths = self.widths[source]
        broad = widths[below] * (TURNS[1] - TURNS[0] - more) + widths[below + 1] * more
        return -off if 100 * broad >= BROADER * widths[TURNS.index(0)] * (TURNS[1] - TURNS[0]) and self.off(turned(source, -off)) == 0 else 0

    def _off(self, source: str) -> int | None:
        level = unleaned(source)
        if self.height is None or level is None:
            return None
        if not self.read:
            self.readings, self.read = photo_outlines(self.photo), True
        if self.readings is None:
            return None
        try:
            seen = tiles(self.draw(level, TURNS, self.height), len(TURNS))
        except (RenderRejected, UnidentifiedImageError):
            return None
        if seen is None:
            return None
        outlines = [filled(tile[0]) for tile in seen]
        self.widths[source] = [int(np.flatnonzero(outline.any(0))[-1] - np.flatnonzero(outline.any(0))[0]) + 1 for outline in outlines]
        one, other = (self._answer(target, colours, seen, outlines) for target, colours in self.readings)
        return min(one, other, key=abs) if one is not None and other is not None and abs(one - other) <= 10 and (one == 0) == (other == 0) else None

    @staticmethod
    def _answer(target: np.ndarray, colours: np.ndarray, seen: list[tuple[np.ndarray, np.ndarray]], outlines: list[np.ndarray]) -> int | None:
        covers, costs = {}, {}
        for turn, tile, outline in zip(TURNS, seen, outlines, strict=True):
            covers[turn], ix, iy = laid(outline, target)
            gap = colour_gap(*tile, ix, iy, target, colours)
            costs[turn] = math.floor(1000 * (COLOUR * math.log(max(1, 20_000 if gap is None else gap)) - covers[turn] / OUTLINE) + 0.5)
        best = min(TURNS, key=lambda turn: (costs[turn], abs(turn), turn))
        if min(costs[turn] for turn in TURNS if abs(turn - best) >= 30) - costs[best] < 1000 * CLEAR:
            return None
        at = best
        if best not in (TURNS[0], TURNS[-1]):
            left, right = costs[best - 15] - costs[best], costs[best + 15] - costs[best]
            steps = (3 * abs(left - right) + left + right) // (2 * (left + right)) if left + right else 0
            at += STEP * (steps if left > right else -steps)
        if abs(at) <= NEAR:
            return 0 if covers[0] >= STANDS else None
        return at if covers[best] >= COVERS and costs[0] - costs[best] >= 1000 * BETTER else None
