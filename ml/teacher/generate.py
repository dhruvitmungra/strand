"""Makes the phase 1 test set: portraits, then two edits of each."""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from .faces import FaceFinder, compare
from .klein import MODEL, REVISION, Painter, Source, Studio, is_blank, open_studio
from .pictures import fetch, log, save
from .subjects import STYLES, Photo, photos, portraits
from .workers import share


@dataclass(frozen=True)
class Job:
    id: str
    prompt: str
    seed: int
    out: Path
    before: Path | None = None


def work(jobs: list[Job], studio: Studio, size: int, deadline: float, what: str) -> list[float]:
    """Shares the jobs between GPUs. Returns the seconds each picture took."""
    waiting = [job for job in jobs if not job.out.exists()]
    lock = threading.Lock()
    seconds: list[float] = []
    began = time.monotonic()

    def make(painter: Painter, job: Job) -> None:
        start = time.monotonic()
        before = Image.open(job.before).convert("RGB") if job.before else None
        image = painter.paint(studio.embeds[job.prompt], job.seed, size, before)
        if is_blank(image):
            raise RuntimeError(f"{job.id} came out blank")
        save(image, job.out)
        with lock:
            seconds.append(time.monotonic() - start)
            done = len(seconds)
            if done in (1, 5) or done % 20 == 0 or done == len(waiting):
                left = (len(waiting) - done) * (time.monotonic() - began) / done / 60
                log(f"{what}: {done} of {len(waiting)} done, about {left:.0f} minutes left")

    if not share(waiting, studio.painters, make, deadline, log):
        log("Time limit reached. Continuing with the pictures made so far.")
    return seconds


def run(
    out: Path,
    source: Source,
    people: int,
    size: int,
    max_hours: float,
    fetch_photo: Callable[[Photo, Path, int], None] = fetch,
) -> None:
    deadline = time.monotonic() + max_hours * 3600
    real = photos()[:people]
    before = {photo.id: out / "before" / f"{photo.id}.jpg" for photo in real}
    credits = {photo.id: asdict(photo) for photo in real}
    for photo in real:
        if not before[photo.id].exists():
            fetch_photo(photo, before[photo.id], size)
    log(f"{len(real)} openly licensed photos ready")

    glasses = {photo.id: photo.glasses for photo in real}
    inventions = []
    for n, person in enumerate(portraits(people - len(real))):
        who = f"invented-{n:03}"
        before[who] = out / "before" / f"{who}.jpg"
        glasses[who] = person.glasses
        inventions.append(Job(who, person.prompt, 1000 + n, before[who]))
    edits = [
        Job(
            f"{who}--{style.id}",
            style.prompt_for(glasses[who]),
            7,
            out / "after" / f"{who}--{style.id}.jpg",
            path,
        )
        for who, path in before.items()
        for style in STYLES
    ]
    # A run that is cut short should still hold a fair mix.
    random.Random(0).shuffle(edits)

    studio = open_studio(source, [job.prompt for job in inventions + edits], size, log)
    work(inventions, studio, size, deadline, "Portraits")
    edits = [job for job in edits if job.before and job.before.exists()]
    seconds = work(edits, studio, size, deadline, "Edits")

    log("Checking the results")
    finder = FaceFinder()
    regions = {style.id: style.region for style in STYLES}
    samples = []
    for job in edits:
        if not job.out.exists() or not job.before:
            continue
        who, style = job.id.split("--")
        checks = compare(finder, Image.open(job.before), Image.open(job.out), regions[style])
        samples.append({"id": job.id, "who": who, "style": style, "checks": checks})
    results = {
        "model": source.model,
        "revision": source.revision,
        "gpus": studio.gpus,
        "dtype": studio.dtype,
        "size": size,
        "seconds_per_edit": round(sum(seconds) / len(seconds), 2) if seconds else None,
        "credits": credits,
        "samples": samples,
    }
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    log(f"{len(samples)} before/after pairs ready")
    if seconds:
        rate = len(studio.painters) * 3600 / results["seconds_per_edit"]
        log(f"Speed: about {rate:.0f} pairs an hour on this machine")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--people", type=int, default=100)
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--max-hours", type=float, default=3)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--text-layers", type=int, nargs="+", default=[9, 18, 27])
    args = parser.parse_args()
    source = Source(
        args.model, REVISION if args.model == MODEL else None, tuple(args.text_layers)
    )
    run(args.out, source, args.people, args.size, args.max_hours)


if __name__ == "__main__":
    main()
