from __future__ import annotations

import importlib
import math
import re
from typing import Any

from . import gate, merge, patch, pose

TURN = 10.0
UPRIGHT = 45.0
ALIKE, FURTHEST = 15.0, 60.0
SIDE_LEAD = 0.1
MERGES, MERGE_LEAD = 2, 0.02
_TURNS = re.compile(r"rotat|quaternion|lookAt|applyMatrix|\breturn\b|\.add\(")
_NAME = re.compile(r"[A-Za-z_$][\w$]*")


def moved(stretch: Any, one: str, other: str) -> tuple[float | None, float] | None:
    if pose.turn(stretch, one) is None and pose.turn(stretch, other) is None:
        return None
    found = pose.between(stretch, one, other)
    if found is None:
        return None, 0.0
    turn, lean = round(found[0], 1), round(found[1], 1)
    return (turn, lean) if max(abs(turn), lean) >= TURN else None


def alike(turns: list[float]) -> list[float]:
    pairs = sorted((abs(a - b), a, b) for i, a in enumerate(turns) for b in turns[i + 1:])
    if not pairs or pairs[0][0] > ALIKE:
        return []
    middle = (pairs[0][1] + pairs[0][2]) / 2
    return sorted(turn for turn in turns if abs(turn - middle) <= ALIKE)


def alike_stance(stretch: Any, one: str, other: str) -> bool:
    found = pose.between(stretch, one, other)
    return found is not None and max(abs(round(found[0], 1)), round(found[1], 1)) <= ALIKE


def _drawn(p: Any, pipeline: Any, parent: Any, child: Any, name: str, raw: str, edits: str) -> Any:
    made = pipeline.render_module(f"{child.name} {name}", pipeline.wrap(raw), raw)
    if not isinstance(made, p.Candidate):
        return None
    made.edits, made.notes, made.parent = edits, child.notes, parent
    return made


def without_turn(p: Any, pipeline: Any, stretch: Any, parent: Any, child: Any) -> Any:
    lines, spans = parent.raw.split("\n"), merge.places(parent.raw, child.edits)
    texts = {number: found.group(0) + "\n".join(lines[slice(spans[number][0], spans[number][1] + 1)]) for number, found in enumerate(patch._RANGE.finditer(child.edits or "")) if number in spans}

    def code(keep: list[int]) -> str:
        return patch.apply_lines(parent.raw, merge.chosen(child.edits, keep), p.extract_source).code or ""
    for asked in ([k for k, text in texts.items() if _TURNS.search(text)], list(texts)):
        rest = [k for k in texts if k not in asked or pose.same(stretch, parent.raw, code([k]))]
        if rest and len(rest) < len(texts):
            raw = pipeline.mended(code(rest))
            if p._EXPORT.search(raw) and pose.same(stretch, parent.raw, raw):
                return _drawn(p, pipeline, parent, child, "level", raw, merge.chosen(child.edits, rest))
    return None


def turned_by(p: Any, pipeline: Any, stretch: Any, parent: Any, child: Any, degrees: float, name: str = "turned") -> Any:
    text = stretch._Module(child.raw)
    ends = text.returns(text.main())
    if len(ends) != 1:
        return None
    whole, at = child.raw[slice(*ends[0])].strip(), child.raw.rfind("return", 0, ends[0][0])
    if not _NAME.fullmatch(whole) or child.raw[:at].rstrip()[-1:] not in tuple(";{}"):
        return None
    raw = f"{child.raw[:at]}{whole}.rotation.y += {math.radians(degrees):.4f};\n  {child.raw[at:]}"
    found = pose.between(stretch, child.raw, raw)
    return _drawn(p, pipeline, parent, child, name, raw, "") if found is not None and abs(found[0] - degrees) < 0.5 and found[1] < 0.5 else None


def quarter(turn: float) -> bool:
    return abs(turn) >= 80 and abs((turn + 45) % 90 - 45) <= TURN


def straight(p: Any, pipeline: Any, drawn: Any) -> Any:
    stretch = importlib.import_module(p.__package__ + ".stretch")
    own = pose.turn(stretch, drawn.raw)
    if own is None or own[1] or own[0][1, 1] < math.cos(math.radians(TURN)):
        return drawn
    turn = round(math.degrees(math.atan2(own[0][0, 2] - own[0][2, 0], own[0][0, 0] + own[0][2, 2])), 1)
    left = 0.0 if abs(turn) < 65 else 90.0 * round(turn / 90)
    more = round(turn - left, 1)
    if abs(more) < TURN / 2:
        return drawn
    text = stretch._Module(drawn.raw)
    ends = text.returns(text.main())
    whole = drawn.raw[slice(*ends[0])].strip() if len(ends) == 1 else ""
    writes = list(re.finditer(rf"\b{re.escape(whole)}\.rotation\.y\s*=\s*[^;\n=][^;\n]*;", drawn.raw)) if _NAME.fullmatch(whole) else []
    if len(writes) == 1:
        raw = f"{drawn.raw[:writes[0].start()]}{whole}.rotation.y = {math.radians(left):.4f};{drawn.raw[writes[0].end():]}"
        found = pose.between(stretch, drawn.raw, raw)
        if found is not None and abs(found[0] + more) < 0.5 and found[1] < 0.5:
            return _drawn(p, pipeline, drawn.parent, drawn, "straight", raw, "") or drawn
    return turned_by(p, pipeline, stretch, drawn.parent, drawn, -more, "straight") or drawn


def as_shown(p: Any, pipeline: Any, parent: Any, children: list[Any], level: bool = False) -> list[Any]:
    stretch = importlib.import_module(p.__package__ + ".stretch")
    moves = [None if child is None else moved(stretch, parent.raw, child.raw) for child in children]
    straight_on = level or p.switches.STRAIGHT
    shown: list[bool | None] = [None if move is None or move[1] >= TURN or straight_on and move[0] is None else quarter(move[0]) if straight_on else pipeline.shown_so(child.source) for child, move in zip(children, moves, strict=True)]
    shown = [pipeline.shown_so(parent.source, round(move[0])) if not straight_on and told is None and move is not None and move[1] < TURN and move[0] is not None else told for move, told in zip(moves, shown, strict=True)]
    for k, (child, move) in enumerate(zip(children, moves, strict=True)):
        if move is not None and move[1] >= UPRIGHT:
            shown[k] = (pipeline.fo_pending and pipeline.stands(child.source)
                        or any(i != k and other is not None and other[1] >= UPRIGHT and alike_stance(stretch, child.raw, children[i].raw) for i, other in enumerate(moves)))
    read = [None if move is None or move[1] >= TURN or told is False or move[0] is None or abs(move[0]) > FURTHEST else move[0] for move, told in zip(moves, shown, strict=True)]
    same = alike([turn for turn in read if turn is not None])
    out = []
    for child, move, told, turn in zip(children, moves, shown, read, strict=True):
        if child is None or move is None or told:
            out.append(child)
            continue
        made = None
        if told is None and turn is not None and turn in same:
            more = round(sum(same) / len(same) - turn, 1)
            made = child if abs(more) < pose.NEAR else turned_by(p, pipeline, stretch, parent, child, more)
        if made is None:
            made = without_turn(p, pipeline, stretch, parent, child)
        if made is None and move[0] is not None and move[1] < TURN:
            made = turned_by(p, pipeline, stretch, parent, child, -move[0], "level")
        out.append(made)
    return out


def best(p: Any, pipeline: Any, parent: Any, children: list[Any], merges: bool) -> Any:
    photo = pipeline.image
    fit = [child for child in as_shown(p, pipeline, parent, children) if child is not None and len(child.shots) > 1 and (not p._flagged(child.raw) or p._flagged(parent.raw))]
    stretch = importlib.import_module(p.__package__ + ".stretch")
    turned = [child for child in fit if (move := moved(stretch, parent.raw, child.raw)) and (not p.switches.STRAIGHT or move[1] >= TURN)]
    upright = [child for child in turned if pipeline.fo_pending and pipeline.stands(child.source)]
    if upright:
        pipeline.fo_pending, fit, turned = False, upright, upright
    if fit:
        gate.order(photo, [parent, *fit])
    pick, right = parent, None
    for child in fit:
        if any(child is one for one in turned):
            right = child if right is None or gate.closer(photo, right, child) else right
        elif gate.closer(photo, pick, child):
            pick = child
    if right is not None:
        clearly = gate.closer(photo, right, pick, SIDE_LEAD)
        if upright or not clearly:
            pick = right
    if not merges or pick is parent or not pick.edits:
        return pick
    others = sorted((child for child in fit if child is not pick and child.edits and child.rating > parent.rating), key=lambda child: -child.rating)
    seen = {child.raw for child in fit}
    for other in others[:MERGES]:
        both = merge.together(parent.raw, pick.edits, other.edits)
        code = both and patch.apply_lines(parent.raw, both, p.extract_source).code
        raw = pipeline.mended(code) if code and p._EXPORT.search(code) else ""
        if not raw or raw in seen or p._flagged(raw) and not p._flagged(parent.raw) or pipeline.renderer.over(p.CHAIN_ROOM + 3) or not pose.same(stretch, pick.raw, raw):
            continue
        seen.add(raw)
        made = pipeline.render_module(f"{pick.name}+{other.name}", pipeline.wrap(raw), raw)
        if not isinstance(made, p.Candidate):
            continue
        made.edits, made.notes, made.parent = both, pick.notes, parent
        if gate.closer(photo, pick, made, MERGE_LEAD):
            pick = made
    return pick
