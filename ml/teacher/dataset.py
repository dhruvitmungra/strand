"""Makes the buzz cut training set: about 5,000 checked before and after pairs.

Each man is invented, given a buzz cut, and checked. If long hair is left behind,
the edit is tried again with different words. Every attempt is kept in the list with its
measurements, so the limits can be changed later without painting anything again.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from .klein import MODEL, REVISION, Painter, Source, Studio, devices, is_blank, open_studio
from .measure import LIMITS, Reader, Reading, compare, fetch_models, long_hair, problem
from .people import PER_DESCRIPTION, person
from .pictures import fetch, log
from .review import Pair, build, preview
from .store import LIST, Store
from .subjects import BUZZ_CUT_OFF, BUZZ_EVERYWHERE, STYLES, Photo, photos
from .workers import share

#: Changes when old and new pairs should not be mixed.
RECIPE = 1
BUZZ = next(style for style in STYLES if style.id == "buzz")

#: One person per GPU, on a T4. Only used to decide how many prompts to read.
SECONDS_PER_PERSON = 17
#: Extra people to plan for, because some fail the checks.
SPARE = 1.2
#: Stop and ask for help if most of the first edits fail.
TRIAL = 40


@dataclass(frozen=True)
class Subject:
    id: str
    split: str
    tone: str
    length: str
    glasses: bool
    seed: int
    prompt: str | None = None
    photo: Photo | None = None


@dataclass(frozen=True)
class Attempt:
    name: str
    prompt: str


def subjects(done: set[str]) -> Iterator[Subject]:
    """Real photos first, for testing only, then an endless line of invented men."""
    for photo in photos():
        if photo.id not in done:
            yield Subject(photo.id, "test", "real", "real", photo.glasses, 7, photo=photo)
    number = 0
    while True:
        p = person(number)
        number += 1
        if p.id not in done:
            yield Subject(p.id, p.split, p.tone, p.length, p.glasses, p.seed, prompt=p.prompt)


def attempts(long: bool, glasses: bool) -> list[Attempt]:
    """What to try, in order, until an edit passes."""
    usual, everywhere, cut_off = (
        Attempt(name, replace(BUZZ, prompt=prompt).prompt_for(glasses))
        for name, prompt in (
            ("usual", BUZZ.prompt),
            ("everywhere", BUZZ_EVERYWHERE),
            ("cut off", BUZZ_CUT_OFF),
        )
    )
    if long:
        return [cut_off, replace(cut_off, name="cut off again"), everywhere]
    return [usual, everywhere]


def jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95, subsampling=0)
    return buffer.getvalue()


def png(mask: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(mask).save(buffer, "PNG")
    return buffer.getvalue()


def face_data(old: Reading, new: Reading) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        before_points=old.points,
        before_pose=old.pose,
        after_points=new.points,
        after_pose=new.pose,
    )
    return buffer.getvalue()


class Maker:
    def __init__(
        self,
        studio: Studio,
        store: Store,
        models: Path,
        size: int,
        fetch_photo: Callable[[Photo, Path, int], None],
        scratch: Path,
    ) -> None:
        self.studio, self.store, self.size = studio, store, size
        self.fetch_photo, self.scratch = fetch_photo, scratch
        self.readers = {painter: Reader(models) for painter in studio.painters}

    def original(self, painter: Painter, who: Subject) -> Image.Image:
        if who.photo:
            path = self.scratch / f"{who.id}.jpg"
            self.fetch_photo(who.photo, path, self.size)
            return Image.open(path).convert("RGB")
        return painter.paint(self.studio.embeds[who.prompt], who.seed, self.size)

    def make(self, painter: Painter, who: Subject) -> None:
        reader = self.readers[painter]
        row = {
            "id": who.id,
            "split": who.split,
            "tone": who.tone,
            "length": who.length,
            "glasses": who.glasses,
            "prompt": who.prompt,
            "attempt": None,
            "checks": None,
        }
        before = self.original(painter, who)
        old = reader.read(before)
        if old is None or old.faces != 1:
            self.store.add(row | {"problem": "no single clear face"}, {})
            return

        long = who.length == "long" or long_hair(old) > LIMITS["leftover"][0]
        best = None
        for tries, attempt in enumerate(attempts(long, who.glasses)):
            # A new seed, or the last try would repeat the first.
            picture = painter.paint(
                self.studio.embeds[attempt.prompt], who.seed + tries, self.size, before
            )
            if is_blank(picture):
                raise RuntimeError(f"{who.id} came out blank")
            new = reader.read(picture)
            if new is None:
                continue
            checks = compare(before, picture, old, new)
            why = problem(checks)
            best = (attempt.name, picture, new, checks, why)
            if why is None or why != LIMITS["leftover"][1]:
                break  # Trying again only helps with leftover hair.
        if best is None:
            self.store.add(row | {"problem": "face lost in the edit"}, {})
            return
        name, after, new, checks, why = best
        self.store.add(
            row | {"attempt": name, "checks": checks, "problem": why},
            {
                "before.jpg": jpeg(before),
                "after.jpg": jpeg(after),
                "before-hair.png": png(old.hair),
                "after-hair.png": png(new.hair),
                "face.npz": face_data(old, new),
            },
        )


def find_earlier(folder: Path) -> Path | None:
    """The fullest earlier run attached to the notebook, if any."""
    found = [path.parent for path in folder.rglob(LIST)] if folder.exists() else []
    for path in found:
        recipe = json.loads((path / "dataset.json").read_text(encoding="utf-8"))["recipe"]
        if recipe != RECIPE:
            raise RuntimeError(f"{path} was made with recipe {recipe}, not {RECIPE}")
    return max(found, key=lambda p: (p / LIST).stat().st_size, default=None)


def spot_check(store: Store, folder: Path, about: str) -> None:
    """A small page for checking by eye: some at random, and the closest calls."""
    saved = [r for r in store.rows if r["shard"] and r["split"] != "test"]
    good = [r for r in saved if r["problem"] is None]
    bad = [r for r in saved if r["problem"]]
    close = sorted(good, key=lambda r: -r["checks"]["leftover"])[:10]
    rest = [r for r in good if r not in close]
    rng = random.Random(0)
    groups = {
        "picked at random": rng.sample(rest, min(40, len(rest))),
        "closest to the limit": close,
        "thrown out by the checks": rng.sample(bad, min(10, len(bad))),
    }
    group_of = {r["id"]: name for name, rows in groups.items() for r in rows}
    pairs = []
    for row, files in store.load([r for rows in groups.values() for r in rows]):
        before, after = (Image.open(io.BytesIO(files[n])) for n in ("before.jpg", "after.jpg"))
        pairs.append(
            Pair(row["id"], row["id"], "buzz", group_of[row["id"]], before, after, row["checks"])
        )
    build(folder / "review.html", pairs, "Strand buzz cut spot check", about)
    shown = [p for p in pairs if p.group == "picked at random"][:8]
    preview([[p.before, p.after] for p in shown]).save(folder / "preview.jpg", quality=90)


def run(
    out: Path,
    source: Source,
    pairs: int,
    size: int,
    hours: float,
    models: Path,
    earlier: Path,
    fetch_photo: Callable[[Photo, Path, int], None] = fetch,
    trial: int = TRIAL,
) -> None:
    began = time.monotonic()
    deadline = began + hours * 3600
    previous = find_earlier(earlier)
    store = Store(out, previous)
    start = store.kept("train", "val")
    log(
        f"Continuing an earlier run: {start} pairs already made"
        if previous
        else "Starting a new set: no earlier run is attached"
    )

    fits = hours * 3600 * len(devices()) / SECONDS_PER_PERSON
    plan = max(PER_DESCRIPTION, math.ceil(min((pairs - start) * SPARE, fits)))
    line = subjects(store.done)
    queue = [who for who, _ in zip(line, range(plan + len(photos())), strict=False)]
    if start >= pairs:
        queue = []
    recipe = [
        a.prompt
        for long in (False, True)
        for glasses in (False, True)
        for a in attempts(long, glasses)
    ]
    studio = open_studio(source, recipe + [w.prompt for w in queue if w.prompt], size, log)
    maker = Maker(studio, store, fetch_models(models), size, fetch_photo, models)
    stopped, judged = threading.Event(), threading.Event()
    lock = threading.Lock()
    reported = 0

    def upcoming() -> Iterator[Subject]:
        for who in queue:
            if store.kept("train", "val") >= pairs or stopped.is_set():
                return
            yield who

    def make(painter: Painter, who: Subject) -> None:
        nonlocal reported
        maker.make(painter, who)
        with lock:
            kept, tried = store.kept("train", "val"), len(store.rows) - before_run
            if tried >= trial and not judged.is_set():
                judged.set()
                if sum(r["problem"] is None for r in store.rows[before_run:]) < tried / 2:
                    stopped.set()
            if tried in (5, 20) or tried - reported >= 50:
                reported = tried
                speed = max(kept - start, 1) / (time.monotonic() - paint_from)
                log(
                    f"{kept} of {pairs} pairs kept, {tried} people tried this run, "
                    f"about {(pairs - kept) / speed / 3600:.1f} hours of painting left"
                )

    before_run, paint_from = len(store.rows), time.monotonic()
    failure = None
    try:
        share(upcoming(), studio.painters, make, deadline, log)
    except RuntimeError as error:
        # Kaggle may throw away the output of a failed run, so save first and only
        # fail if there is nothing new to lose.
        failure = error
        log(f"PAINTING STOPPED: {error}: {error.__cause__}")
    store.close()
    kept = store.kept("train", "val")
    if failure and kept == start:
        raise failure
    summary = {
        "recipe": RECIPE,
        "style": BUZZ.id,
        "complete": kept >= pairs,
        "model": source.model,
        "revision": source.revision,
        "dtype": studio.dtype,
        "size": size,
        "prompts": {
            a.name: a.prompt for long in (False, True) for a in attempts(long, False)
        },
        "limits": {name: most for name, (most, _) in LIMITS.items()},
        "kept": store.count("split"),
        "kept_by_tone": store.count("tone"),
        "kept_by_hair_length": store.count("length"),
        "kept_by_attempt": store.count("attempt"),
        "problems": dict(Counter(r["problem"] for r in store.rows if r["problem"])),
        "credits": {p.id: [p.author, p.source, p.licence] for p in photos()},
    }
    (out / "dataset.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(json.dumps({k: v for k, v in summary.items() if k.startswith(("kept", "prob"))}))
    spot_check(store, out, f"{source.model} | {studio.dtype} | {size}px | {kept} pairs")

    if stopped.is_set():
        log(f"STOPPED EARLY: most of the first {trial} edits failed. Send this log to Claude.")
    elif kept >= pairs:
        log(f"FINISHED: {kept} pairs ready for training")
    else:
        log(f"NOT FINISHED: {kept} of {pairs}. Attach this output as input and run again.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=5000)
    parser.add_argument("--hours", type=float, default=9)
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--earlier", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--models", type=Path, default=Path("/tmp/measure"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--text-layers", type=int, nargs="+", default=[9, 18, 27])
    args = parser.parse_args()
    source = Source(
        args.model, REVISION if args.model == MODEL else None, tuple(args.text_layers)
    )
    run(args.out, source, args.pairs, args.size, args.hours, args.models, args.earlier)


if __name__ == "__main__":
    main()
