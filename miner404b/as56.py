from __future__ import annotations

import io
import json
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np
from chooser import passes, rater
from chooser.ratings import Ratings
from openai import APIStatusError
from PIL import Image
from witness_client import RenderRejected

from . import camera, measure_own, photo_lean, switches, texts56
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
LUNA_HELD = 6
WORK = 60_000
BEST, LEAD = 4, 0.1
PASSES = (
    *((LUNA, "xhigh", wording, False) for wording in (texts56.PLAIN, texts56.STRICT, texts56.MATERIALS, texts56.TEN) * 2),
    *((TERRA, "high", texts56.DETAILS + texts56.ORDER, True),) * 3, *((TERRA, "xhigh", texts56.DETAILS + texts56.ORDER, True),) * 3)
PASS_CAP = {LUNA: 22_000, TERRA: 6_000}
MARK = "@@WORDS@@"
LATE_WORDS = (texts56.DETAILS + texts56.ORDER, texts56.PARTS + texts56.ORDER)


def ready() -> None:
    for name in rater.NETS:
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
    call = replace(one, request_id=number, model=model, effort=effort, content=[*before[:at], *shown, *before[at:], {**last, "text": last["text"].replace(MARK, words)}], hard=True)
    call.oc_kind = "patch"
    return call


class Steps:

    def __init__(self, chain: Any, pool: ThreadPoolExecutor) -> None:
        self.chain, self.pool, self.p = chain, pool, sys.modules[type(chain).__module__]
        self.asked_above, self.photo_above = False, None
        self.asked_sheets, self.sheets_above = False, None
        chain.ratings = Ratings(chain.image)

    def module(self, draft: Any) -> Any:
        chain, p = self.chain, self.p
        chain.budget.open(p.money.LINE)
        chain.face_on(self.pool, draft)
        chain.gate_notes = self.review(draft)
        module = draft
        for number in SOL_EDITS:
            if chain.renderer.over(p.CHAIN_ROOM) or not self.enough(module):
                break
            module = self.by_sol(module, number)
        module = self.leaning(module)
        for number in (0, 1):
            if chain.renderer.over(p.CHAIN_ROOM):
                break
            module = self.by_late(module, number)
        self.settle(module)
        return module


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

    def review(self, draft: Any) -> str:
        found = self.chain.draft_notes_each(self.pool, {draft.name: draft}, [draft.name], REVIEW, self.p.prompts.DRAFT_REVIEW_USER).get(draft.name) or {}
        lines = [f"- {text.strip()[:300]}" for text in found.get("weaknesses", []) if text.strip()]
        return self.p.prompts.DRAFT_REVIEW.format(notes="\n".join(lines)) if lines else ""

    def capped(self, call: Any, caps: Iterable[int], held: Sequence[float]) -> bool:
        for cap in caps:
            call.max_output_tokens = call.reserve_output = cap
            if self.chain.budget.allows_hard([self.chain.worst(call, cap), *held]):
                return True
        return False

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
            if self.chain.budget.allows_hard([self.chain.worst(call, cap) for call in calls]):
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


    def price(self, module: Any, model: str, words: str, output: int) -> float:
        return self.chain.worst(edit(self.chain, 0, model, "high", module, words), output)

    def enough(self, module: Any) -> bool:
        chain, p = self.chain, self.p
        return chain.budget.allows_hard([self.price(module, p.SOL, chain.gate_notes, SOL_COUNTED), *self.questions(TERRA, "medium", p.LATE_ASK), self.price(module, p.LATE, chain.gate_notes + LATE_WORDS[0], FIRST_CAPS[1]),
                                         *self.second(module, SECOND_LEAST), *self.luna(module), *self.behind_first()])

    def second(self, module: Any, output: int) -> list[float]:
        return [self.price(module, self.p.LATE, self.chain.gate_notes + LATE_WORDS[1], output) + self.p.call_credits(self.p.LATE, SECOND_GROWN, 0)] if output else []

    def luna(self, module: Any) -> list[float]:
        return [self.price(module, model, words, PASS_CAP[model]) for model, _, words, _ in PASSES[:LUNA_HELD]]

    def behind_first(self) -> list[float]:
        return [*self.questions(self.p.SOL, "high", self.p.LATE_ASK), *([] if self.asked_above else [self.chain.worst(self.camera_call(), CAMERA_CAP)])]

    def by_sol(self, module: Any, number: int) -> Any:
        chain, p = self.chain, self.p
        call = edit(chain, p.REWRITE_BASE * number + SOL_ID, p.SOL, "high", module, chain.gate_notes + (texts56.PARTS_FIRST if number == 2 and self.no_outline() else ""))
        asks = self.questions(TERRA, "medium", p.GATE_LOW_MAX_OUTPUT)
        if not self.capped(call, (*range(chain.oc_cap("patch", p.GENERATE_MAX_OUTPUT), SOL_LEAST, -1000), SOL_LEAST), asks):
            return module
        call.asks = tuple(asks)
        child = self.edited(call, f"r{number}.1.0", module)
        if child is None:
            return module
        if self.on_its_edge(child):
            kept = True
        else:
            gaps, notes = self.asked(module, child, SOL_QUESTION + 10 * number, TERRA, "medium", (p.GATE_LOW_MAX_OUTPUT,))
            if not gaps:
                kept = chain.ratings.lead(module, child) > 0
            elif call.request_id in chain.capped:
                kept = len(gaps) == len(p.GATE_ANGLES) and min(gaps) >= 0 and sum(gaps) > 0
            else:
                kept = sum(gaps) / len(gaps) >= SOL_KEEPS
            chain.gate_notes = p.gate_notes(notes, kept)
        return self.gone_on(number, module, child, kept)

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
        for room in (0,) if number else SECOND_CAPS:
            call = edit(chain, LATE_ID + 100 * number, p.LATE, "high", module, chain.gate_notes + LATE_WORDS[number])
            if self.capped(call, range(FIRST_CAPS[0] if room else ONLY_MOST, least - 1, -STEP), [*held, *self.second(module, room)]):
                told = min(FIRST_TOLD if room else TOLD, (call.max_output_tokens - THOUGHT) // 500 * 500)
                last = call.content[-1]
                call.content = [*call.content[:-1], {**last, "text": last["text"].replace(f"under {TOLD:,} tokens", f"under {told:,} tokens")}]
                return call
        return None

    def by_late(self, module: Any, number: int) -> Any:
        chain, p = self.chain, self.p
        call = self.late_call(module, number)
        if call is None:
            return module
        call.asks = () if number else tuple(self.questions(p.SOL, "high", p.LATE_ASK))
        child = self.edited(call, f"r{4 + number}.0.0", module)
        if child is None:
            return module
        if self.on_its_edge(child):
            kept = True
        elif number:
            kept, chain.gate_notes = chain.ratings.lead(module, child) > 0, ""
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
        held = [self.price(module, p.LATE, chain.gate_notes + LATE_WORDS[0], SIDE_ROOM[0]), *self.questions(p.SOL, "high", p.LATE_ASK), *self.second(module, SIDE_ROOM[1]), *self.luna(module)]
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


class Closing(passes.Fan):

    def __init__(self, pipeline: Any, source: str) -> None:
        super().__init__(pipeline, source)
        self.small = False
        left = (WORK - pipeline.ratings.work) // max(1, sum(len(keep) for _, keep in self.base.cells)) - len(rater.NETS)
        self.most = 1 + next((count for count in range(len(PASSES), 0, -1) if count + (len(rater.NETS) - 1) * min(count, BEST) <= left), 0)

    def calls(self) -> list[Any]:
        chain = self.pipeline
        if self.worn or not self.painted():
            return []
        module = chain.render_module("finished", self.base.file, self.base.module)
        if self.worn or not isinstance(module, self.p.Candidate):
            return []
        calls = []
        for number, (model, effort, words, near) in zip(self.ids, PASSES[:self.most - 1]):
            call = edit(chain, number, model, effort, module, words, near)
            call.max_output_tokens = call.reserve_output = PASS_CAP[model]
            calls.append(call)
        return calls

    def fill(self) -> None:
        self.pipeline.budget.open(self.p.money.LINE)
        if self.most > 1:
            with ThreadPoolExecutor(max_workers=8, thread_name_prefix="miner404") as pool:
                self.send(pool, self.calls())

    def closest(self) -> str:
        first, *others = self.versions
        if not others:
            return first.file
        ratings = self.pipeline.ratings
        glance = dict(zip(range(len(self.versions)), ratings.one([version.cells for version in self.versions]), strict=True))
        ahead = sorted((k for k in glance if glance[k] > glance[0]), key=lambda k: (-glance[k], k))[:BEST]
        means = dict(zip((0, *ahead), ratings.mean([self.versions[k].cells for k in (0, *ahead)]), strict=True))
        best = max(means, key=lambda k: (means[k], -k))
        self.pipeline.compared = {self.versions[k].name: (glance[k], means.get(k)) for k in glance}
        if means[best] <= means[0]:
            return first.file
        version, _ = self.joined(self.versions[best], [self.versions[k] for k in passes.further(glance, means, best)], WORK)
        base, mean = ratings.mean([first.cells, version.cells])
        return version.file if mean > base + LEAD else first.file


def best(chain: Any, source: str | None) -> str | None:
    return passes.best(chain, source, Closing)
