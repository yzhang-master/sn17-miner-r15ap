from __future__ import annotations

import io
import json
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
from chooser import fan, passes, pose, rater
from chooser.ratings import Ratings
from openai import APIConnectionError, APIStatusError
from PIL import Image
from witness_client import ExchangePending, RenderRejected, RenderUnavailable, WitnessError

from . import camera, measure_own, photo_lean, prompts, switches, texts56
from .images import data_url, to_jpeg

TERRA, LUNA = "gpt-6.1-terra", "gpt-6-luna"
REVIEW = 1
SOL_EDITS, SOL_ID = (1, 2), 110
SOL_LEAST, SOL_COUNTED = 10_000, 12_000
SOL_QUESTION, LATE_QUESTION = 9012, 9050
SOL_KEEPS, LATE_DROPS, FIRST_LEAST = -0.7, -1.5, -0.25
LATE_ID = 500
FIRST_CAPS, ONLY_MOST, STEP = (14_000, 11_500), 22_000, 500
SECOND_CAPS = (11_500, 10_000, 0)
CHARS, THINKS = 2.85, 5_500
SECOND_LEAST, SECOND_GROWN = 10_000, 4_500
TOLD, FIRST_TOLD, THOUGHT = 12_000, 8_000, 4_500
LEAN_PICTURES = 7
SIDE_ROOM = 14_500, 6_000
CAMERA_ID, CAMERA_CAP, SHEET_CAP = 9963, 2_500, 3_000
TRIM = 70 / 512
LUNA_HELD, LUNA_ALONE = 6, 3
WORK = 60_000
BEST, LEAD = 4, 0.1


def mixed(numbers: dict[str, int]) -> list[str]:
    return [name for names in (("PLAIN", "STRICT", "MATERIALS", "TEN"), ("PLACE", "SIZE")) for turn in range(max(numbers.values())) for name in names if numbers[name] > turn]


LUNAS = tuple((LUNA, "xhigh", getattr(texts56, name), False) for name in mixed(switches.PASS_MIX))
TERRAS = (*((TERRA, "high", texts56.DETAILS + texts56.ORDER, True),) * 3, *((TERRA, "xhigh", texts56.DETAILS + texts56.ORDER, True),) * 3)
MORE_PASSES = tuple((TERRA, "xhigh", wording + texts56.ORDER, True) for wording in (texts56.STRICT, texts56.MATERIALS))
OLDER_PASSES = (*LUNAS[:8], *((TERRA, "xhigh", texts56.DETAILS + texts56.ORDER, True),) * 4, *((TERRA, "high", texts56.DETAILS + texts56.ORDER, True),) * 2,
                *((TERRA, "xhigh", wording + texts56.ORDER, True) for wording in (texts56.STRICT, texts56.MATERIALS)))
NEXT_WORK = 20_000
PASS_CAP = {LUNA: 22_000, TERRA: 6_000}
LINE_QUESTION = 9200
LINE_VIEWS = ("slightly left of the front", "slightly right of the front", "the front, from slightly below", "the front, from slightly above")
MEDIUM_CAPS, SOL_CAPS = (11_000, 6_000), (14_000, 9_000)
MARK = "@@WORDS@@"
LATE_WORDS = (texts56.DETAILS + texts56.ORDER, texts56.PARTS + texts56.ORDER)
assert all(prompts.FAC_DOC.count(old) == 1 for old, _ in texts56.FINER)


def ready() -> None:
    for name in switches.RATERS:
        rater.net(name)


def quarters(photo: bytes) -> list[bytes]:
    picture = Image.open(io.BytesIO(photo)).convert("RGB")
    small = np.asarray(picture.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    rim = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    far = np.sqrt(((small - np.median(rim, axis=0)) ** 2).sum(axis=2)) > 30.0
    left, top, right, bottom = 0.0, 0.0, 1.0, 1.0
    if 0.002 < far.mean() < 0.9:
        rows, columns = np.flatnonzero(far.any(axis=1)), np.flatnonzero(far.any(axis=0))
        pad = 0.04 * max(int(columns[-1] - columns[0]), int(rows[-1] - rows[0]))
        left, right = max(0.0, columns[0] - pad) / 256, min(256.0, columns[-1] + 1 + pad) / 256
        top, bottom = max(0.0, rows[0] - pad) / 256, min(256.0, rows[-1] + 1 + pad) / 256
    width, height = (right - left) * picture.width, (bottom - top) * picture.height
    wide, high = width * (0.5 + 0.12 / 2), height * (0.5 + 0.12 / 2)
    if min(wide, high) < 8:
        return []
    parts = []
    for row in (0, 1):
        for column in (0, 1):
            x, y = left * picture.width + column * (width - wide), top * picture.height + row * (height - high)
            part = picture.crop((int(x), int(y), int(round(x + wide)), int(round(y + high))))
            scale = 1024 / max(part.size)
            parts.append(to_jpeg(part.resize((max(1, round(part.width * scale)), max(1, round(part.height * scale))), Image.Resampling.LANCZOS)))
    return parts


def stands_straight(chain: Any) -> bool:
    return switches.STRAIGHT_WORDS and not chain.older and (switches.SLANTED_TOO or not chain.slant_routed)


def posed(chain: Any, number: int, text: str) -> str:
    if stands_straight(chain):
        return texts56.stands_straight(text, chain.slant_routed)
    return texts56.keeps_stand(text) if switches.OLDER_PASSES_STAND and chain.older and number in sys.modules[type(chain).__module__].PASS_IDS else text


def edit(chain: Any, number: int, model: str, effort: str, module: Any, words: str, near: bool = False) -> Any:
    if chain.sample[0] is not module:
        chain.sample = module, chain.rewrite_call(0, sys.modules[type(chain).__module__].SOL, "high", module, "", MARK, True, True)
    one, shown = chain.sample[1], []
    if near:
        if chain.quarters is None:
            chain.quarters = [{"type": "input_image", "image_url": data_url(part), "detail": "high"} for part in quarters(chain.image)]
        if chain.quarters:
            shown, words = [{"type": "input_text", "text": texts56.QUARTERS_NOTE}, *chain.quarters], words + texts56.QUARTERS_FOCUS
    at, (*before, last) = 2 + len(chain.closeup), one.content
    call = replace(one, request_id=number, model=model, effort=effort, content=[*before[:at], *shown, *before[at:], {**last, "text": posed(chain, number, last["text"]).replace(MARK, words)}], hard=True)
    call.oc_kind = "patch"
    return call


class Steps:

    def __init__(self, chain: Any, pool: ThreadPoolExecutor) -> None:
        self.chain, self.pool, self.p = chain, pool, sys.modules[type(chain).__module__]
        self.asked_above, self.photo_above = False, None
        self.asked_sheets, self.sheets_above = False, None
        chain.ratings = chain.ratings or Ratings(chain.image, switches.RATERS)

    def module(self, draft: Any) -> Any:
        chain, p = self.chain, self.p
        chain.budget.open(p.money.LINE)
        chain.words, chain.instructions = texts56, self.rules()
        chain.face_on(self.pool, draft)
        if chain.older and not switches.OLDER_SIDES:
            return self.close_up(self.lines(draft))
        chain.gate_notes = self.review(draft)
        module = draft
        for number in SOL_EDITS:
            if chain.renderer.over(p.CHAIN_ROOM):
                break
            if chain.older or switches.SOL_SIDES[number - 1] > 1:
                module = self.side_by_side(module, number)
            elif self.enough(module):
                module = self.by_sol(module, number)
            else:
                break
        if chain.older:
            return self.close_up(module)
        module = self.leaning(module)
        for number in (0, 1)[:1 + switches.LATE_SECOND]:
            if chain.renderer.over(p.CHAIN_ROOM):
                break
            module = self.by_late(module, number)
        self.settle(module)
        return module

    def rules(self) -> str:
        chain, own = self.chain, self.p.prompts
        text, pose, theirs = chain.instructions, own._JUDGING_CHAIN, texts56.JUDGING
        if chain.slant_routed:
            pose, theirs = (part.replace(own._SLANT_ANCHOR, slant + own._SLANT_ANCHOR, 1) for part, slant in ((pose, own._SLANT), (theirs, own._SLANT if stands_straight(chain) else texts56.SLANT)))
        if stands_straight(chain):
            theirs = theirs.replace(*(texts56.STANDS_RULE_SLANTED if chain.slant_routed else texts56.STANDS_RULE), 1)
        text = text.replace(pose, theirs, 1).replace(own._GUIDANCE_CHAIN, texts56.GUIDANCE, 1)
        for old, new in texts56.FINER if ("older" if chain.older else "newer") in switches.FINER_TEXTS and not chain.organic else ():
            text = text.replace(old, new, 1)
        return text if chain.organic else text.replace(texts56.NEVER_DROP + "\n", texts56.NEVER_DROP + texts56.LETTERS + "\n" + texts56.LETTERING_NOTES, 1)


    def answers(self, calls: list[Any], needed: bool = False) -> list[str]:
        chain, budget = self.chain, self.chain.budget
        held = []
        for call, pays in zip(calls, chain.under_limit(calls), strict=True):
            call.estimate = chain.worst(call, call.max_output_tokens)
            held.append(pays and budget.reserve_hard(call.estimate))
        futures = [self.pool.submit(chain._dispatch, call) if there else None for call, there in zip(calls, held, strict=True)]
        texts, lost = [], None
        for future in futures:
            try:
                reply = None if future is None else future.result()
                texts.append("" if reply is None else reply.output_text)
            except Exception as error:
                texts.append("")
                answer = error.__cause__
                status = answer.status_code if isinstance(answer, APIStatusError) else None
                if not isinstance(error, self.p.CallFailed) or answer is not None and (status in (None, passes.NO_LOGIN) or needed and status not in self.p.REFUSED):
                    lost = lost or error
        if lost:
            raise lost
        budget.credits = round(budget.credits, 3)
        return texts

    def review(self, draft: Any, line: int = REVIEW) -> str:
        ask = self.lost_or_found if switches.REVIEW_LOST else None
        found = self.chain.draft_notes_each(self.pool, {draft.name: draft}, [draft.name], line, self.chain.words.DRAFT_REVIEW_USER, ask).get(draft.name) or {}
        lines = [f"- {text.strip()[:300]}" for text in found.get("weaknesses", []) if text.strip()]
        return self.p.prompts.DRAFT_REVIEW.format(notes="\n".join(lines)) if lines else ""

    def lost_or_found(self, pool: ThreadPoolExecutor, calls: list[Any]) -> list[Any]:
        return [SimpleNamespace(output_text=text) if text else None for text in self.answers(calls)]

    def capped(self, call: Any, caps: Iterable[int], held: Sequence[float]) -> bool:
        for cap in caps:
            call.max_output_tokens = call.reserve_output = cap
            if self.chain.budget.allows_hard([self.chain.worst(call, cap), *held, *self.readings()]):
                return True
        return False

    def readings(self) -> list[float]:
        held = self.chain.readings_held()
        return [held / photo_lean.READINGS] * photo_lean.READINGS if held else []

    def edited(self, call: Any, name: str, module: Any) -> Any:
        child = self.chain.modules(self.pool, [call], [name], {0: module.raw})[0]
        if child is not None:
            child.parent = module
        return child


    def question(self, number: int, first: bytes, second: bytes, angle: str, model: str, effort: str, cap: int) -> Any:
        return replace(self.chain.ask_call(number, first, second, angle, cap), model=model, effort=effort, reserve_output=cap, hard=True)

    def questions(self, model: str, effort: str, cap: int) -> list[float]:
        return [self.chain.worst(self.question(0, b"", b"", angle, model, effort, cap), cap) for angle in self.p.GATE_ANGLES]

    def asked(self, before: Any, after: Any, number: int, model: str, effort: str, caps: Iterable[int]) -> tuple[list[float], list[tuple[str, bool, str]]]:
        angles = self.p.GATE_ANGLES
        pairs = (before.shots[0], after.shots[0], angles[0], True), (after.shots[1], before.shots[1], angles[1], False)
        calls = [self.question(number + k, first, second, angle, model, effort, 0) for k, (first, second, angle, _) in enumerate(pairs)]
        for cap in caps:
            for call in calls:
                call.max_output_tokens = call.reserve_output = cap
            if self.chain.budget.allows_hard([*(self.chain.worst(call, cap) for call in calls), *self.readings()]):
                break
        else:
            return [], []
        gaps, notes = [], []
        for (_, _, angle, old_first), text in zip(pairs, self.answers(calls), strict=True):
            try:
                answer = json.loads(text)
                one, two = float(answer["penalty_1"]), float(answer["penalty_2"])
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            gaps.append(one - two if old_first else two - one)
            notes.append((f"from {angle}", old_first, str(answer.get("issues", ""))))
        return gaps, notes

    def on_its_edge(self, child: Any) -> bool:
        chain = self.chain
        if not (chain.fo_pending and chain.stands(child.source)):
            return False
        chain.fo_pending, chain.gate_notes = False, ""
        return True


    def price(self, module: Any, model: str, words: str, output: int, near: bool = False) -> float:
        return self.chain.worst(edit(self.chain, 0, model, "high", module, words, near), output)

    def rated(self) -> bool:
        return self.chain.older and switches.OLDER_RATED

    def about_edit(self, cap: int) -> list[float]:
        return [self.chain.worst(self.chain.review_call(0, b"", b""))] if self.rated() else self.questions(TERRA, "medium", cap)

    def about_close(self) -> list[float]:
        return [] if switches.OLDER_RATED or switches.OLDER_LATE_RATED else self.questions(self.p.SOL, "high", self.p.LATE_ASK)

    def enough(self, module: Any) -> bool:
        chain, p = self.chain, self.p
        return chain.budget.allows_hard([self.price(module, p.SOL, chain.gate_notes, SOL_COUNTED), *self.questions(TERRA, "medium", p.LATE_ASK), self.price(module, p.LATE, chain.gate_notes + LATE_WORDS[0], FIRST_CAPS[1]),
                                         *self.second(module, SECOND_LEAST), *self.luna(module), *self.behind_first()])

    def second(self, module: Any, output: int) -> list[float]:
        return [self.price(module, self.p.LATE, self.chain.gate_notes + LATE_WORDS[1], output) + self.p.call_credits(self.p.LATE, SECOND_GROWN, 0)] if output and switches.LATE_SECOND else []

    def luna(self, module: Any) -> list[float]:
        return [self.price(module, model, words, PASS_CAP[model]) for model, _, words, _ in LUNAS[:LUNA_HELD if switches.LATE_SECOND else LUNA_ALONE]]

    def behind_first(self) -> list[float]:
        return [*self.about_first(), *([] if self.asked_above else [self.chain.worst(self.camera_call(), CAMERA_CAP)])]

    def about_first(self) -> list[float]:
        if switches.FIRST_LEAD is None:
            return self.questions(self.p.SOL, "high", self.p.LATE_ASK)
        return [self.chain.worst(self.chain.review_call(0, b"", b""))] if switches.LATE_SECOND else []

    def side_calls(self, module: Any, number: int) -> list[Any]:
        chain, p = self.chain, self.p
        calls = [edit(chain, p.REWRITE_BASE * number + SOL_ID + k, p.SOL, "high", module, self.about(number, 1)) for k in range((switches.OLDER_SIDES if chain.older else switches.SOL_SIDES)[number - 1])]
        review = chain.worst(chain.review_call(0, b"", b""))
        if chain.older:
            late = [review, self.price(module, p.LATE, chain.gate_notes + LATE_WORDS[0], FIRST_CAPS[1], True), *self.about_close(), *self.luna(module), *self.readings()]
        else:
            late = [review, self.price(module, p.LATE, chain.gate_notes + LATE_WORDS[0], FIRST_CAPS[1]), *self.second(module, SECOND_LEAST), *self.luna(module), *self.behind_first()]
        more = [review, self.price(module, p.SOL, chain.gate_notes, SOL_COUNTED)] if number < SOL_EDITS[-1] else []

        def pays(cap: int, held: Sequence[float]) -> bool:
            return chain.budget.allows_hard([*(chain.worst(call, cap) for call in calls), *held])
        while calls and not pays(SOL_COUNTED if len(calls) > 1 else SOL_LEAST, [*late, *more]):
            calls.pop()
        for cap in (*range(p.GENERATE_MAX_OUTPUT, SOL_LEAST, -1000), SOL_LEAST) if calls else ():
            if pays(cap, late):
                for call in calls:
                    call.max_output_tokens = call.reserve_output = cap
                return calls
        return []

    def side_by_side(self, module: Any, number: int) -> Any:
        chain, p = self.chain, self.p
        calls = self.side_calls(module, number)
        if not calls:
            return module
        given = chain.light, chain.fan, chain.fan_cap
        chain.light, chain.fan, chain.fan_cap = True, len(calls), 1
        try:
            children = chain.modules(self.pool, calls, [f"r{number}.1.{k}" for k in range(len(calls))], dict.fromkeys(range(len(calls)), module.raw))
            chain.oc_prev.clear()
            chain.budget.credits = round(chain.budget.credits, 3)
            fit = [child for child in self.level(module, children) if child is not None and (not p._flagged(child.raw) or p._flagged(module.raw))]
        finally:
            chain.light, chain.fan, chain.fan_cap = given
        upright = [child for child in fit if chain.fo_pending and chain.stands(child.source)]
        best = chain.ratings.best(upright or fit)
        if best is None:
            return module
        kept = bool(upright) or chain.ratings.lead(module, best) > switches.SOL_LEAD
        best = kept and chain.completed(best) or best
        best.parent, kept = module, kept and bool(best.sides)
        if kept:
            chain.fo_pending = chain.fo_pending and not upright
            chain.gate_notes = self.review(best, REVIEW + number)
        return self.gone_on(number, module, best, kept)

    def level(self, module: Any, children: list[Any]) -> list[Any]:
        if not (switches.OLDER_LEVEL if self.chain.older else switches.LEVEL_EDITS):
            return children
        try:
            return fan.as_shown(self.p, self.chain, module, children, True)
        except (APIConnectionError, self.p.CallFailed, WitnessError, ExchangePending, RenderUnavailable, *self.p._TD_TRANSPORT):
            raise
        except (MemoryError, OSError) as error:
            raise RenderUnavailable("no memory for the versions of an edit") from error
        except Exception as error:
            if "start new thread" in str(error):
                raise
            return children

    def by_sol(self, module: Any, number: int, line: int = 1, held: Sequence[float] = ()) -> Any:
        chain, p = self.chain, self.p
        call = edit(chain, p.REWRITE_BASE * number + SOL_ID - 10 * (1 - line), p.SOL, "high", module, self.about(number, line))
        asks = [*self.about_edit(p.GATE_LOW_MAX_OUTPUT), *held]
        if not self.capped(call, (*range(chain.oc_cap("patch", p.GENERATE_MAX_OUTPUT), SOL_LEAST, -1000), SOL_LEAST), asks):
            return module
        call.asks = tuple(asks)
        child = self.edited(call, f"r{number}.{line}.0", module)
        if switches.LEVEL_SINGLE:
            child = self.level(module, [child])[0]
        if child is None:
            return module
        if self.on_its_edge(child):
            kept = True
        elif self.rated():
            kept = chain.ratings.lead(module, child) > 0
            if kept:
                chain.gate_notes = self.review(child, REVIEW + number + 3 * (1 - line))
        else:
            gaps, notes = self.asked(module, child, SOL_QUESTION + 10 * number - 2 * (1 - line), TERRA, "medium", (p.GATE_LOW_MAX_OUTPUT,))
            if not gaps:
                kept = chain.ratings.lead(module, child) > 0
            elif call.request_id in chain.capped:
                kept = len(gaps) == len(p.GATE_ANGLES) and min(gaps) >= 0 and sum(gaps) > 0
            else:
                kept = sum(gaps) / len(gaps) >= SOL_KEEPS
            chain.gate_notes = p.gate_notes(notes, kept)
        return self.gone_on(number, module, child, kept)

    def about(self, number: int, line: int) -> str:
        chain, own = self.chain, self.p.prompts
        parts = texts56.PARTS_FIRST if number == 2 and self.no_outline() else ""
        if line:
            return chain.gate_notes + parts
        if number == 1:
            return own.REWRITE_FOCUS[chain.mtg_focus("materials")] + chain.gate_notes + texts56.MATERIALS
        return chain.gate_notes + parts + (own.PLAYBOOK if chain.slant_routed else "")

    def lines(self, draft: Any) -> Any:
        chain, pending = self.chain, self.chain.fo_pending
        held = [] if self.rated() else [self.chain.worst(self.question(0, b"", b"", angle, TERRA, "medium", self.p.GATE_LOW_MAX_OUTPUT), self.p.GATE_LOW_MAX_OUTPUT) for angle in LINE_VIEWS for _ in (0, 1)]
        ends = []
        for line in (0, 1):
            if line and not self.pays(draft, held):
                break
            chain.fo_pending, chain.gate_notes = pending, self.review(draft, line)
            module = draft
            for number in SOL_EDITS:
                if chain.renderer.over(self.p.CHAIN_ROOM) or not self.pays(module, held if line else ()):
                    break
                module = self.by_sol(module, number, line, held)
            ends.append((module, chain.gate_notes, chain.fo_pending))
        moved = [end for end in ends if end[0] is not draft] or ends[:1]
        module, chain.gate_notes, chain.fo_pending = moved[self.second_line(moved[0][0], moved[1][0])] if len(moved) > 1 else moved[0]
        chain.best_so_far = module.source
        return module

    def pays(self, module: Any, held: Sequence[float]) -> bool:
        chain, p = self.chain, self.p
        return chain.budget.allows_hard([self.price(module, p.SOL, chain.gate_notes, SOL_COUNTED), *self.about_edit(p.LATE_ASK), *held, *self.readings(),
                                         self.price(module, p.LATE, chain.gate_notes + LATE_WORDS[0], FIRST_CAPS[1]), *self.about_close()])

    def second_line(self, first: Any, second: Any) -> bool:
        chain, p = self.chain, self.p
        if self.rated():
            chain.picked = {"views": [], "second": chain.ratings.lead(first, second) > 0}
            return chain.picked["second"]
        for cap in (p.GATE_LOW_MAX_OUTPUT, p.LATE_ASK):
            calls = [self.question(LINE_QUESTION + 2 * k + turn, one.shots[k], two.shots[k], angle, TERRA, "medium", cap)
                     for k, angle in enumerate(LINE_VIEWS) for turn, (one, two) in enumerate(((first, second), (second, first)))]
            if chain.budget.allows_hard([*(chain.worst(call, cap) for call in calls), *self.readings()]):
                break
        else:
            calls = []
        leads = []
        for text in self.answers(calls):
            try:
                answer = json.loads(text)
                leads.append(float(answer["penalty_1"]) - float(answer["penalty_2"]))
            except (ValueError, TypeError, KeyError, AttributeError):
                leads.append(None)
        views = [(straight - turned) / 2 for straight, turned in zip(leads[::2], leads[1::2], strict=True) if straight is not None and turned is not None]
        chain.picked = {"views": views, "second": sum(views) > 0 if views else chain.ratings.lead(first, second) > 0}
        return chain.picked["second"]

    def close_up(self, module: Any) -> Any:
        chain, p = self.chain, self.p
        for turn, (number, model) in enumerate(((LATE_ID, p.LATE), (LATE_ID + 100, p.LATE), (LATE_ID + 600, p.SOL))):
            if chain.renderer.over(p.CHAIN_ROOM):
                break
            call = self.close_call(module, number, model)
            child = self.edited(call, f"r{number // p.REWRITE_BASE - 1}.0.0", module) if call is not None else None
            if child is None:
                continue
            child = self.level(module, [child])[0]
            if child is None:
                break
            if self.on_its_edge(child):
                kept = True
            elif self.rated() or switches.OLDER_LATE_RATED:
                kept = chain.ratings.lead(module, child) > 0
            else:
                gaps, notes = self.asked(module, child, LATE_QUESTION + 10 * turn, p.SOL, "high", (p.GATE_LOW_MAX_OUTPUT, p.LATE_ASK))
                kept = not gaps or (sum(gaps) / len(gaps) > LATE_DROPS if model == p.LATE else sum(gaps) / len(gaps) >= SOL_KEEPS)
            module = self.gone_on(number // p.REWRITE_BASE - 1, module, child, kept)
            return module if turn else self.large_parts(module)
        return module

    def large_parts(self, module: Any) -> Any:
        chain, p = self.chain, self.p
        if not switches.OLDER_SECOND or chain.renderer.over(p.CHAIN_ROOM):
            return module
        least = min(FIRST_CAPS[1], int(len(module.raw) / CHARS) + THINKS, SECOND_LEAST)
        notes = p.prompts.DRAFT_REVIEW.format(notes="\n".join(["- " + "x" * 160] * 6))
        if not chain.budget.allows_hard([chain.worst(chain.review_call(0, b"", b"")), self.price(module, p.LATE, notes + LATE_WORDS[1], least), *self.luna(module), *self.readings()]):
            return module
        chain.gate_notes = self.review(module, REVIEW + 3)
        known, self.asked_above = self.asked_above, True
        try:
            return self.by_late(module, 1)
        finally:
            self.asked_above = known

    def close_call(self, module: Any, number: int, model: str) -> Any:
        chain, p = self.chain, self.p
        least = min(FIRST_CAPS[1], int(len(module.raw) / CHARS) + THINKS)
        ways = (("high", True, ONLY_MOST, least), ("high", False, ONLY_MOST, least), ("medium", False, MEDIUM_CAPS[0], min(MEDIUM_CAPS[1], least))) if model == p.LATE else (("high", True, *SOL_CAPS),)
        asks, passes = self.about_close(), self.luna(module) if switches.OLDER_PASSES_HELD else []
        for effort, near, most, few in ways:
            call = edit(chain, number, model, effort, module, chain.gate_notes + LATE_WORDS[0], near)
            held = next((count for count in range(len(passes), -1, -1) if self.capped(call, range(most, few - 1, -STEP), [*asks, *passes[:count]])), None)
            if held is not None:
                chain.passes_held = passes[:held]
                told = min(TOLD, (call.max_output_tokens - (THOUGHT if effort == "high" else 1_000)) // 500 * 500)
                last = call.content[-1]
                call.content = call.content if model != p.LATE else [*call.content[:-1], {**last, "text": last["text"].replace(f"under {TOLD:,} tokens", f"under {told:,} tokens")}]
                call.asks = tuple(asks)
                return call
        return None

    def no_outline(self) -> bool:
        try:
            return measure_own.photo_mask(self.chain.image) is None
        except MemoryError:
            raise
        except Exception:
            return False

    def gone_on(self, index: int, module: Any, child: Any, kept: bool) -> Any:
        chain = self.chain
        chain.history.append((index, child.notes, kept))
        chain.changes.append((index, self.p.code_changes(module.raw, child.raw), kept))
        if kept:
            chain.best_so_far = child.source
        return child if kept else module

    def late_call(self, module: Any, number: int) -> Any:
        chain, p = self.chain, self.p
        least = min(FIRST_CAPS[1], int(len(module.raw) / CHARS) + THINKS)
        if number:
            least = min(least, SECOND_LEAST)
        held = [*(self.behind_first() if not number else [] if self.asked_above else [chain.worst(self.camera_call(), CAMERA_CAP)]), *self.luna(module)]
        for room in (0,) if number or not switches.LATE_SECOND else SECOND_CAPS:
            call = edit(chain, LATE_ID + 100 * number, p.LATE, "high", module, chain.gate_notes + LATE_WORDS[number])
            short = room or not number and not switches.LATE_SECOND
            if self.capped(call, range(FIRST_CAPS[0] if short else ONLY_MOST, least - 1, -STEP), [*held, *self.second(module, room)]):
                told = min(FIRST_TOLD if short else TOLD, (call.max_output_tokens - THOUGHT) // 500 * 500)
                last = call.content[-1]
                call.content = [*call.content[:-1], {**last, "text": last["text"].replace(f"under {TOLD:,} tokens", f"under {told:,} tokens")}]
                return call
        return None

    def by_late(self, module: Any, number: int) -> Any:
        chain, p = self.chain, self.p
        call = self.late_call(module, number)
        if call is None:
            return module
        call.asks = () if number else tuple(self.about_first())
        made = self.edited(call, f"r{4 + number}.0.0", module)
        child = self.level(module, [made])[0] or (None if switches.TURN_REFUSED else made)
        if child is None:
            return module
        if self.on_its_edge(child):
            kept = True
        elif number:
            kept, chain.gate_notes = chain.ratings.lead(module, child) > switches.SECOND_LEAD, ""
        elif switches.FIRST_LEAD is not None:
            kept = chain.ratings.lead(module, child) > switches.FIRST_LEAD
            if kept and switches.LATE_SECOND:
                chain.gate_notes = self.review(child, REVIEW + 3)
        else:
            gaps, notes = self.asked(module, child, LATE_QUESTION, p.SOL, "high", (p.GATE_LOW_MAX_OUTPUT, p.LATE_ASK))
            kept = (not gaps or sum(gaps) / len(gaps) > LATE_DROPS) and chain.ratings.lead(module, child) > FIRST_LEAST
            chain.gate_notes = p.gate_notes(notes, kept)
        return self.gone_on(4 + number, module, child, kept)


    def picture(self, source: str, **view: Any) -> bytes:
        renderer = self.chain.renderer
        given, renderer.needed = renderer.needed, True
        try:
            return renderer.render(source, replace(self.p.FRONT_JUDGE, **view))
        finally:
            renderer.needed = given

    def camera_call(self) -> Any:
        return self.p.Call(CAMERA_ID, self.p.SOL, texts56.CAMERA_SYSTEM, camera.content(self.chain.image, texts56.CAMERA_QUESTION), "high", CAMERA_CAP, text=camera.PHOTO_FORM, reserve_output=CAMERA_CAP, hard=True)

    def above(self) -> float | None:
        if not self.asked_above:
            answer = self.answers([self.camera_call()], needed=True)[0]
            self.asked_above, self.photo_above = True, camera.degrees(answer)
        return self.photo_above

    def compared(self, level: str, above: float, held: Sequence[float]) -> float | None:
        if self.asked_sheets:
            return self.sheets_above
        self.asked_sheets, chain = True, self.chain

        def ask(number: int, system: str, question: str, page: Image.Image, form: dict[str, Any]) -> Any:
            return self.p.Call(number, self.p.SOL, system, camera.content(chain.image, question, page), "high", SHEET_CAP, text=form, reserve_output=SHEET_CAP, hard=True)

        try:
            around = self.picture(level, thetas=tuple(float(angle % 360) for angle in camera.SIDES), phis=(0.0 - above,) * len(camera.SIDES), img_size=512, bg_color=camera.PAPER)
            call = ask(CAMERA_ID + 1, texts56.SIDE_SYSTEM, texts56.SIDE_QUESTION, camera.sheet(around, tuple(f"{angle:+d}" if angle else "0" for angle in camera.SIDES), TRIM), camera.SIDE_FORM)
            if not chain.budget.allows_hard([2 * chain.worst(call, SHEET_CAP), *held], keep_calls=1):
                return None
            side = camera.side(self.answers([call], needed=True)[0])
            if side is None:
                return None
            upward = self.picture(level, thetas=(side % 360,) * len(camera.HEIGHTS), phis=tuple(0.0 - angle for angle in camera.HEIGHTS), img_size=384, cam_radius=5.0, cam_fov_deg=17.0, bg_color=camera.PAPER)
            call = ask(CAMERA_ID + 2, texts56.HEIGHT_SYSTEM, texts56.HEIGHT_QUESTION, camera.sheet(upward, tuple(map(str, camera.HEIGHTS)), 0.0), camera.HEIGHT_FORM)
            self.sheets_above = camera.degrees(self.answers([call], needed=True)[0])
            return self.sheets_above
        except RenderRejected:
            return None

    def lean(self, level: str, held: Sequence[float] = ()) -> tuple[str, int]:
        shape = camera.shape(self.picture(level, thetas=(0, 90), phis=(0, 0), img_size=256, cam_radius=80.0, cam_fov_deg=0.93))
        above = self.above() if shape else None
        if above is None:
            return shape or "", 0
        if shape == "tall" and not switches.TALL_FULL:
            return shape, photo_lean.lean_for([above])
        return shape, camera.lean(shape, above, self.compared(level, above, held) if shape == "tall" else None)

    def leaning(self, module: Any) -> Any:
        chain, p = self.chain, self.p
        if chain.fo_pending or not module.raw or p._TILT not in module.source or chain.renderer.over(p.CHAIN_ROOM + LEAN_PICTURES):
            return module
        held = [self.price(module, p.LATE, chain.gate_notes + LATE_WORDS[0], SIDE_ROOM[0]), *self.about_first(), *self.second(module, SIDE_ROOM[1]), *self.luna(module)]
        try:
            shape, lean = self.lean(module.source.replace(p._TILT, "", 1), held)
        except RenderRejected:
            return module
        if not lean and shape != "low":
            return module
        wrapper = chain.leaned(lean)
        shown = chain.render_module(module.name, chain.wrap(module.raw, wrapper), module.raw)
        if not isinstance(shown, p.Candidate):
            return module
        chain.wrapper, chain.best_so_far, chain.tilt = wrapper, shown.source, lean
        return replace(module, source=shown.source, front=shown.front, sides=shown.sides, views=shown.views, shots=shown.shots, paints=shown.paints)

    def settle(self, module: Any) -> None:
        chain = self.chain
        if chain.tilt or not module.raw or chain.renderer.over(self.p.OPTIONAL_ROOM):
            return
        try:
            chain.tilt = self.lean(chain.wrap(module.raw, chain.leaned(0)))[1]
        except RenderRejected:
            pass


def heights(chain: Any) -> list[Any] | None:
    p, content = sys.modules[type(chain).__module__], photo_lean.content(chain.image)
    with ThreadPoolExecutor(max_workers=photo_lean.READINGS, thread_name_prefix="miner404") as pool:
        for count in range(photo_lean.READINGS, 0, -1):
            calls = [p.Call(p.PHOTO_LEAN_ID + k, p.SOL, photo_lean.SYSTEM, content, "high", 0, text=photo_lean.SCHEMA, hard=True) for k in range(count)]
            for cap in range(photo_lean.MAX_OUTPUT, photo_lean.MIN_OUTPUT - 1, -256):
                if chain.budget.allows_hard([*(chain.worst(call, cap) for call in calls), *(getattr(chain, "passes_held", ()) if cap > photo_lean.MIN_OUTPUT else ())]):
                    for call in calls:
                        call.max_output_tokens = call.reserve_output = cap
                    return [value for value in map(photo_lean.height, Steps(chain, pool).answers(calls)) if value is not None]
    return None


class Closing(passes.Fan):

    def __init__(self, pipeline: Any, source: str) -> None:
        super().__init__(pipeline, source)
        self.small = False
        self.since = 1
        self.passes = (LUNAS if switches.OLDER_LUNA else OLDER_PASSES) if pipeline.older else (*LUNAS[:switches.LUNA_PASSES], *(*TERRAS, *MORE_PASSES)[:switches.TERRA_PASSES])
        self.most = 1 + self.fit(WORK)

    def fit(self, work: int) -> int:
        left = (work - self.pipeline.ratings.work) // max(1, sum(len(keep) for _, keep in self.base.cells)) - len(switches.RATERS)
        return next((count for count in range(len(self.passes), 0, -1) if count + (len(switches.RATERS) - 1) * min(count, BEST) <= left), 0)

    def calls(self) -> list[Any]:
        chain = self.pipeline
        if self.worn or not self.painted():
            return []
        module = chain.render_module("finished", self.base.file, self.base.module)
        if self.worn or not isinstance(module, self.p.Candidate):
            return []
        calls = []
        for number, (model, effort, words, near) in zip(self.ids, self.passes[:self.most - len(self.versions)]):
            call = edit(chain, number, model, effort, module, words, near)
            call.max_output_tokens = call.reserve_output = PASS_CAP[model]
            calls.append(call)
        return calls

    def keeps_pose(self) -> bool:
        return switches.OLDER_LEAN if self.pipeline.older else switches.LEVEL_EDITS

    def new(self, module: str | None) -> str | None:
        if module and self.keeps_pose() and not pose.same(self.stretch, self.module, module):
            return None
        return super().new(module)

    def fill(self) -> None:
        self.pipeline.budget.open(self.p.money.LINE)
        if self.most > 1:
            with ThreadPoolExecutor(max_workers=8, thread_name_prefix="miner404") as pool:
                self.send(pool, self.calls())
                for group in range(1, switches.PASS_GROUPS):
                    if not self.better() and switches.NEXT_ON_GAIN:
                        break
                    self.passes, self.ids = LUNAS[:switches.NEXT_PASSES], iter(self.p.PASS_IDS[20 * group:])
                    self.most = len(self.versions) + self.fit(WORK + NEXT_WORK * group)
                    self.send(pool, self.calls())

    def better(self) -> bool:
        versions, self.since = [self.base, *self.versions[self.since:]], len(self.versions)
        if len(versions) < 2:
            return False
        ratings = self.pipeline.ratings
        glance = dict(zip(range(len(versions)), ratings.one([version.cells for version in versions]), strict=True))
        ahead = sorted((k for k in glance if glance[k] > glance[0]), key=lambda k: (-glance[k], k))[:BEST]
        means = dict(zip((0, *ahead), ratings.mean([versions[k].cells for k in (0, *ahead)]), strict=True))
        best = max(means, key=lambda k: (means[k], -k))
        self.pipeline.compared = {**(getattr(self.pipeline, "compared", None) or {}), **{versions[k].name: (glance[k], means.get(k)) for k in glance}}
        if means[best] <= means[0]:
            return False
        version, _ = self.joined(versions[best], [versions[k] for k in passes.further(glance, means, best)], WORK)
        base, mean = ratings.mean([versions[0].cells, version.cells])
        if mean <= base + LEAD:
            return False
        self.base = version
        return True

    def closest(self) -> str:
        self.better()
        return self.base.file


def best(chain: Any, source: str | None) -> str | None:
    return passes.best(chain, source, Closing)
