from __future__ import annotations

import importlib
import io
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import takewhile
from typing import Any

import httpx
import numpy as np
from openai import APIConnectionError, APIStatusError
from PIL import Image
from witness_client import RenderRejected, RenderUnavailable, WitnessError

from . import merge, patch, pose, rater, tidy
from .ratings import unsure

LOST = (APIConnectionError, WitnessError, RenderUnavailable, httpx.TransportError, OSError, MemoryError)
NO_LOGIN = 401
LEAD = 0.1
EARLIER = 3
MERGES, MERGE_LEAD = 3, 0.02
JOINS, JOIN_LEAD = 7, 0.02
WORK = 43_000
ROOM_MORE = ((3900, 4), (2200, 6), (1600, 12), (1250, 18), (0, 28))
ROOM = ((3900, 6), (2600, 12), (0, 20))
POINTED, TRIES = 2, 6
START = "\n\nfunction __drawCalls404(root) {\n"

SURFACES = (" Before anything else, compare the surfaces of the current model with the reference photo in the close-ups and find what a viewer would see as different at first glance. Fix these, the ones that cover the"
            " most of the picture first: a colour or tone that is too light, too dark, too grey or of another hue than in the photo; a material that looks wrong, too glossy, too matt, too metallic or too plain; a"
            " pattern, grain, print, lettering or relief that the photo shows and the model lacks or draws in the wrong size, place or contrast; small details of the surface that the photo clearly shows, such as"
            " seams, edges, stitches, rivets, scratches or stains. Finish the two or three biggest of them completely, so that they are plain to see in the renders, instead of many tiny touches. Change a shape only"
            " where it is plainly wrong. Do not add anything the photo does not show. Keep the pose, the overall proportions and every part that already matches as they are.")
CLOSEUPS = (" In this reply take the four close-ups one after the other. For each of them name the one thing that gives the model away at first glance beside the photo: a shape, a part that is missing or wrong, a"
            " colour, a pattern, a lettering. Then correct exactly these things, four at most, each one completely, so that the difference is gone in that close-up. Do not add anything the photo does not show. Keep"
            " the pose, the overall proportions and everything else as it is.")
ONE = (" In this reply make one correction only, the one that brings the model closest to the photo: find the single most visible difference in the four close-ups, whatever its kind, and remove it completely, with"
       " all the lines this takes. Leave everything else exactly as it is.")
SHAPES = (" In this reply look at shapes and places only. Compare the outline of every large part in the close-ups with the photo: is it too wide, too narrow, too high, too low, too thick, too thin, too straight or"
          " too round, or does it sit in the wrong place? Correct the two or three parts that are furthest off, in their own sizes and positions. Keep all colours and materials, the pose and the overall"
          " proportions as they are.")
DETAILS = (" In this reply look at the smaller things that the photo shows clearly and the model lacks, only hints at, or has in the wrong number, size or place: handles, knobs, buttons, buckles, trims, rims,"
           " seams, rivets, openings, ornaments, letters and numbers. Add or correct the three that a viewer would miss first, with real geometry where the photo shows depth. Do not add anything the photo does not"
           " show. Keep the large shapes, the pose and the colours as they are.")
COLOURS = (" In this reply correct colours only. Compare the tone of every large surface in the close-ups with the same surface in the photo: too light, too dark, too grey, too strong, of another hue, too glossy or"
           " too matt? Change the base colour, the roughness and the metalness of the surfaces that are furthest off, by as much as it takes to match the photo. Keep all shapes and patterns and the pose as they are.")
DEPTH = (" In this reply look at the places where the photo shows depth and the model is flat or plain: edges that are rounded or bevelled, panels that stand out or lie in, grooves, folds, layers, gaps between"
         " parts, the inside of openings, the thickness of rims and boards. Give the two or three largest of these places their real form in geometry. Do not add anything the photo does not show. Keep the pose, the"
         " overall proportions and the colours as they are.")
PARTS = ""
POSE = " The renders show the object as it stands at the end: a lean or a small turn of the whole object in them is added afterwards and is right as it is, so leave it alone."
BRIEF = " List at most four differences, one short line each, and edit only the lines that these corrections need."
BRIEF_ONE = " List this one difference in one short line, and edit only the lines that its correction needs."
MARK = "@@WORDING@@"

GROUPS = (
    ("gpt-6-luna", 22_000, (PARTS, SURFACES, CLOSEUPS, ONE, SHAPES, DETAILS, COLOURS, DEPTH)),
    ("gpt-6.1-terra", 6_000, (PARTS, SURFACES, CLOSEUPS, DETAILS, SHAPES, ONE, COLOURS, DEPTH)))

SMALL = (
    ("gpt-6-luna", 22_000, (PARTS, ONE, COLOURS, DEPTH)),
    ("gpt-6.1-terra", 6_000, (PARTS, ONE, SURFACES, CLOSEUPS)),
    ("gpt-6.1-terra", 6_000, (DETAILS, DEPTH, SHAPES, COLOURS)),
    ("gpt-6.1-terra", 6_000, (PARTS, ONE, SURFACES, CLOSEUPS)),
    ("gpt-6-luna", 22_000, (SURFACES, SHAPES, DETAILS, PARTS)))


def ready() -> None:
    rater.net()


def best(pipeline: Any, source: str | None, kind: Any = None) -> str | None:
    if not source:
        return source
    try:
        for _ in range(2):
            pipeline.renderer.give_ups = 0
            fan = (kind or Fan)(pipeline, source)
            if not pipeline.renderer.give_ups:
                break
        else:
            return source
        fan.fill()
        return fan.closest()
    except (*LOST, sys.modules[type(pipeline).__module__].CallFailed):
        raise
    except Exception as error:
        if "start new thread" in str(error):
            raise
        return source


def apart(p: Any, file: str) -> tuple[str, str, str]:
    library = p.FACTORY_JS if file.startswith(p.FACTORY_JS) else ""
    body = file[len(library):]
    at = body.rfind(START)
    if at < 0 or not library and "function factory404(" in body:
        raise ValueError("no finished file of this build")
    module, closing = body[:at].replace("function __asset404(", "export default function generate(", 1), body[at + 1:]
    if library + p.normalize(module, closing) != file:
        raise ValueError("put together again it is another file")
    return library, module, closing


def further(glance: dict[int, float], means: dict[int, float], best: int) -> list[int]:
    seen = sorted((k for k in means if k != best and means[k] > means[0]), key=lambda k: (-means[k], k))
    return seen + sorted((k for k in glance if k not in means and glance[k] > glance[0]), key=lambda k: (-glance[k], k))


@dataclass
class Version:
    name: str
    file: str
    cells: list[rater.Cells]
    module: str = ""
    about: str = ""
    edits: str = ""
    out: bool = False


class Fan:

    def __init__(self, pipeline: Any, source: str) -> None:
        self.pipeline, self.p = pipeline, sys.modules[type(pipeline).__module__]
        self.library, self.module, self.closing = apart(self.p, source)
        self.waiting = 0
        self.switches, self.stretch = self.p.switches, importlib.import_module(self.p.__package__ + ".stretch")
        self.again = True
        self.seen: set[str] = set()
        self.sides: dict[int, bool] = {}
        self.numbers: dict[str, float] = {}
        self.exact: set[str] = set()
        self.ids, self.made = iter(self.p.PASS_IDS), ("", None)
        self.allowed = {name: not test(self.module) for name, test in self.tests().items()}
        self.base = self.drawn("finished", source, self.module)
        self.versions = [self.base]
        self.small = self.switches.SMALL_GROUPS
        filled = sum(len(keep) for _, keep in self.versions[0].cells)
        self.most = next(count for least, count in (ROOM_MORE if self.switches.MORE_LUNA or self.switches.RATED_GATE and pipeline.scratch else ROOM) if filled > least or not least)
        if self.small or self.switches.MERGE:
            self.most = max(4, min(28, WORK // max(1, filled) - 4))


    @property
    def worn(self) -> bool:
        return self.pipeline.renderer.give_ups > 1

    def file(self, module: str) -> str:
        return self.library + self.p.normalize(module, self.closing)

    def tests(self) -> dict[str, Any]:
        return {"stretched": self.p._flagged, "heavy": self.heavy}

    def heavy(self, module: str) -> bool:
        work = self.p.texcost.texture_work(module)
        if work is not None and work.ms >= self.p.texcost.LIMIT_MS:
            return True
        cost = self.p.geocost.geometry_work(module) if hasattr(self.p, "geocost") else None
        return cost is not None and cost.ms >= self.p.geocost.LIMIT_MS

    def new(self, module: str | None) -> str | None:
        if self.worn or not module or not self.p._EXPORT.search(module):
            return None
        file = self.file(module)
        if self.switches.SAME_POSE and not pose.same(self.stretch, self.module, module) and not self.turned_right(module, file):
            return None
        if any(version.file == file for version in self.versions) or any(self.allowed[name] and test(module) for name, test in self.tests().items()):
            return None
        return file

    def turned_right(self, module: str, file: str) -> bool:
        if self.switches.STRAIGHT:
            return False
        apart, side = pose.between(self.stretch, self.module, module), self.pipeline.side
        if apart is None or abs(apart[1]) >= pose.LEANS or side is None:
            return False
        turn = round(apart[0])
        if turn not in self.sides:
            known = self.asked(self.versions[0].file, turn)
            self.sides[turn] = (self.asked(file, 0) if known is None else known) is True
        return self.sides[turn]

    def asked(self, file: str, turn: int) -> bool | None:
        if file not in self.pipeline.side.answers and (self.worn or self.pipeline.renderer.over(self.waiting + 2)):
            return None
        return self.pipeline.side.agrees(file, turn)

    def drawn(self, name: str, file: str, module: str) -> Version:
        with Image.open(io.BytesIO(self.pipeline.renderer.render(file, self.p.FRONT_JUDGE))) as sheet:
            px = np.asarray(sheet.convert("RGB"))
        h, w = px.shape[0] // 2, px.shape[1] // 2
        return Version(name, file, [rater.view_cells(px[y:y + h, x:x + w]) for y in (0, h) for x in (0, w)], module)


    def child(self, name: str, reply: str) -> Version | None:
        p = self.p
        got = patch.apply_lines(self.base.module, reply, p.extract_source)
        if got.skipped or not got.applied and not got.full:
            other = tidy.tidied(self.base.module, reply)[0]
            better = patch.apply_lines(self.base.module, other, p.extract_source)
            if better.applied > got.applied:
                got, reply = better, other
        module, whole = got.code and p.fix_module(got.code), got.full
        file = self.new(module)
        if file is None:
            return None
        keep = None if whole else merge.places(self.base.module, reply)
        try:
            return self.edited_version(name, file, module, reply, keep)
        except RenderRejected as refused:
            keep = None if whole else self.rescued(reply, refused.detail_json)
        module = self.edited(reply, keep) if keep else None
        file = self.new(module)
        try:
            return self.edited_version(name, file, module, reply, keep) if file else None
        except RenderRejected:
            return None

    def edited_version(self, name: str, file: str, module: str, reply: str, keep: Iterable[int] | None) -> Version:
        version = self.drawn(name, file, module)
        if keep is not None:
            version.about, version.edits = self.base.name, merge.chosen(reply, keep)
        return version

    def edited(self, reply: str, keep: Iterable[int]) -> str:
        code = patch.apply_lines(self.base.module, reply, self.p.extract_source, set(keep)).code
        return self.p.fix_module(code) if code and self.p._EXPORT.search(code) else ""

    def refusal(self, module: str) -> str:
        if not module or self.pipeline.renderer.over(self.waiting + 1):
            return "none"
        try:
            self.pipeline.renderer.render(self.file(module), replace(self.p.FRONT_JUDGE, thetas=(0.0,), phis=(0.0,), img_size=256))
            return ""
        except RenderRejected as refused:
            return refused.detail_json

    def rescued(self, reply: str, error: str) -> list[int] | None:
        total, tries = patch.finished_lines(reply), 0
        if total < 2 or "RENDER_TIMEOUT:" in error or "RENDER_CAP" in error:
            return None
        keep = list(range(total))
        for _ in range(POINTED):
            bad = patch.suspects(self.base.module, reply, keep, self.file(self.edited(reply, keep)), error)
            if not bad or len(bad) >= len(keep):
                break
            keep, tries = [i for i in keep if i not in bad], tries + 1
            error = self.refusal(self.edited(reply, keep))
            if not error:
                break
        if error:
            keep = []

            def grow(chunk: list[int]) -> None:
                nonlocal keep, tries
                if tries >= TRIES:
                    return
                tries += 1
                if not self.refusal(self.edited(reply, keep + chunk)):
                    keep = keep + chunk
                elif len(chunk) > 1:
                    half = len(chunk) // 2
                    grow(chunk[:half])
                    grow(chunk[half:])

            grow(list(range(total // 2)))
            grow(list(range(total // 2, total)))
        wide = patch.same_part(self.base.module, reply, set(range(total)) - set(keep))
        whole = [i for i in range(total) if i not in wide]
        return (whole if len(whole) < len(keep) else keep) if keep and whole else None


    def earlier(self) -> None:
        for candidate in () if self.switches.NO_EARLIER and self.pipeline.scratch else reversed(self.pipeline.beside):
            if len(self.versions) > min(EARLIER, self.most // 4):
                break
            file = self.new(candidate.raw)
            if file:
                try:
                    self.versions.append(self.drawn(f"earlier {len(self.versions)}", file, candidate.raw))
                except RenderRejected:
                    pass

    def painted(self) -> bool:
        p, pipeline, renderer = self.p, self.pipeline, self.pipeline.renderer
        if not pipeline.background or renderer.over(p.CHAIN_ROOM + 6):
            return True
        lost = renderer.give_ups
        for _ in range(2):
            renderer.give_ups = lost
            try:
                sheet = renderer.render(self.base.file, options := replace(p.FRONT_JUDGE, bg_color=pipeline.background))
            except RenderRejected:
                return True
            if renderer.give_ups == lost:
                if hasattr(renderer, "keep"):
                    renderer.keep(self.base.file, options, sheet)
                return True
        return False

    def requests(self, group: tuple[str, int, tuple[str, ...]]) -> list[Any]:
        p, pipeline, (model, cap, wordings) = self.p, self.pipeline, group
        ids = [next(self.ids) for _ in wordings]
        if self.made[0] != self.base.name:
            self.made = self.base.name, self.request()
        call = self.made[1]
        if call is None:
            return []
        plan = importlib.import_module(p.__package__ + ".versions").ACTIVE_PLAN
        own = next(step.nudge for step in (plan.standby or plan).steps if step.rewrites and step.rewrites[0][0] == p.LATE)

        def worded(wording: str) -> list[dict[str, Any]]:
            text = call.content[-1]["text"].replace(MARK, (wording or own) + POSE + (BRIEF_ONE if wording is ONE else BRIEF))
            return [*call.content[:-1], {**call.content[-1], "text": text}]

        return [replace(call, request_id=number, model=model, effort="xhigh", content=worded(wording), max_output_tokens=cap, reserve_output=cap) for number, wording in zip(ids, wordings, strict=True)]

    def request(self) -> Any:
        p, pipeline = self.p, self.pipeline
        if self.worn or not self.painted():
            return None
        parent = pipeline.render_module("finished", self.base.file, self.base.module)
        if self.worn or not isinstance(parent, p.Candidate):
            return None
        pipeline.insets_for = None
        return pipeline.rewrite_call(p.PASS_IDS[0], p.LATE, "high", parent, "", MARK, True)

    def replies(self, pool: ThreadPoolExecutor, calls: list[Any]) -> list[str]:
        budget, texts, lost = self.pipeline.budget, [], None
        for call in calls:
            call.estimate = self.pipeline.worst(call)
        held = [budget.reserve(call.estimate) for call in calls]
        futures = [pool.submit(self.pipeline._dispatch, call) if there else None for call, there in zip(calls, held)]
        for future in futures:
            try:
                reply = None if future is None else future.result()
                texts.append("" if reply is None else reply.output_text)
            except Exception as error:
                texts.append("")
                answer = error.__cause__
                if not isinstance(error, self.p.CallFailed) or not (answer is None or isinstance(answer, APIStatusError) and answer.status_code != NO_LOGIN):
                    lost = lost or error
        if lost:
            raise lost
        budget.credits, budget._reserved_credits = round(budget.credits, 3), 0.0
        return texts

    def fill(self) -> None:
        self.earlier()
        self.pipeline.budget.open(self.p.money.LINE)
        groups, more = list(GROUPS), self.switches.MORE_LUNA and not self.small
        if self.small:
            groups = list(SMALL[self.most < 20:])
            self.settle()
        if self.switches.TERRA_ONLY and self.pipeline.scratch:
            groups = [group for group in groups if group[0] != GROUPS[0][0]]
        with ThreadPoolExecutor(max_workers=len(GROUPS[0][2]), thread_name_prefix="miner404") as pool:
            while groups:
                self.send(pool, self.requests(groups.pop(0)))
                if self.small:
                    self.settle()
                if more and self.leader() is not self.base:
                    self.base = self.leader()
                    if GROUPS[0] not in groups and self.again:
                        groups.insert(0, GROUPS[0])
                        self.again = False
        if self.switches.MERGE and not self.small:
            self.merge(2 * MERGES)

    def send(self, pool: ThreadPoolExecutor, left: list[Any]) -> None:
        while calls := left[:max(0, self.most - len(self.versions))]:
            while calls and self.pipeline.renderer.over(len(calls)):
                calls.pop()
            calls = [call for call, _ in takewhile(lambda pair: pair[1], zip(calls, self.pipeline.under_limit(calls)))]
            if not calls:
                break
            left, self.waiting = left[len(calls):], len(calls)
            for call, reply in zip(calls, self.replies(pool, calls), strict=True):
                self.waiting -= 1
                version = self.child(str(call.request_id), reply)
                if version:
                    self.versions.append(version)


    def settle(self) -> None:
        if self.switches.MERGE:
            self.merge(MERGES)
        if len(self.versions) > 1:
            self.rate()
            best = max((version for version in self.versions if not version.out), key=lambda version: self.numbers[version.name])
            if self.numbers[best.name] > self.numbers[self.base.name] + LEAD:
                self.base = best

    def merged(self, name: str, better: str, other: str, stands: str = "") -> Version | None:
        both = merge.together(self.base.module, better, other)
        code = both and patch.apply_lines(self.base.module, both, self.p.extract_source).code
        module = code and self.p.fix_module(code)
        if module and stands and not pose.same(self.stretch, stands, module):
            return None
        file = self.new(module)
        return self.edited_version(name, file, module, both, merge.places(self.base.module, both)) if file else None

    def joined(self, best: Version, others: Iterable[Version], work: int) -> tuple[Version, float]:
        ratings, tries = self.pipeline.ratings, JOINS
        mean, size = ratings.mean([best.cells])[0], len(rater.NETS) * sum(len(keep) for _, keep in best.cells)
        for other in others:
            if not tries or best.about != self.base.name or self.pipeline.renderer.over(0) or ratings.work + size > work:
                break
            if other.about != self.base.name:
                continue
            name = f"{best.name}+{other.name}"
            try:
                version = self.merged(name, best.edits, other.edits, best.module)
            except RenderRejected:
                tries -= 1
                continue
            except LOST:
                raise
            except Exception as error:
                if "start new thread" in str(error):
                    raise
                continue
            if version is None:
                continue
            tries -= 1
            self.versions.append(version)
            mean, number = ratings.mean([best.cells, version.cells])
            self.pipeline.compared[name] = *ratings.one([version.cells]), number
            if number >= mean + JOIN_LEAD:
                best, mean = version, number
        return best, mean

    def merge(self, tries: int) -> None:
        if len(self.versions) < 3:
            return
        self.rate()
        present = self.numbers[self.base.name]
        good = sorted((version for version in self.versions if version.about == self.base.name and version.edits and not version.out and self.numbers[version.name] > present), key=lambda version: -self.numbers[version.name])
        best = good[0] if good else None
        for other in good[1:]:
            if not tries or len(self.versions) >= self.most or self.pipeline.renderer.over(1 + len(GROUPS[0][2])):
                break
            name = f"{best.name}+{other.name}"
            if name in self.seen:
                continue
            self.seen.add(name)
            try:
                version = self.merged(name, best.edits, other.edits)
            except RenderRejected:
                tries -= 1
                continue
            except LOST:
                raise
            except Exception as error:
                if "start new thread" in str(error):
                    raise
                continue
            if version is None:
                continue
            tries -= 1
            self.versions.append(version)
            self.rate()
            if self.numbers[version.name] > self.numbers[best.name] + MERGE_LEAD:
                best = version
            else:
                version.out = True


    def rate(self) -> None:
        new = [version for version in self.versions if version.name not in self.numbers]
        if new:
            self.numbers.update(zip((version.name for version in new), rater.rated(self.pipeline.image, [version.cells for version in new]), strict=True))
        close = [version for version in (self.versions[k] for k in unsure([self.numbers[version.name] for version in self.versions])) if version.name not in self.exact]
        if close:
            self.numbers.update(zip((version.name for version in close), rater.rated(self.pipeline.image, [version.cells for version in close], exact=True), strict=True))
            self.exact |= {version.name for version in close}

    def leader(self) -> Version:
        first, *others = self.versions
        if self.small:
            return self.base
        if not others:
            return first
        self.rate()
        best = max((version for version in self.versions if not version.out), key=lambda version: self.numbers[version.name])
        return best if self.numbers[best.name] > self.numbers[first.name] + LEAD else first

    def closest(self) -> str:
        if len(self.versions) > 1:
            self.rate()
            self.pipeline.compared = {version.name: self.numbers[version.name] for version in self.versions}
        return self.leader().file
