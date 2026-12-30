"""Makes the phase 1 test set: portraits, then two edits of each."""

from __future__ import annotations

import argparse
import io
import json
import queue
import random
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps

from .faces import FaceFinder, compare
from .klein import (
    MODEL,
    REVISION,
    Painter,
    Source,
    choose_dtype,
    free_memory,
    is_blank,
    read_prompts,
)
from .subjects import STYLES, Photo, photos, portraits

MAX_FAILURES = 3


@dataclass(frozen=True)
class Job:
    id: str
    prompt: str
    seed: int
    out: Path
    before: Path | None = None


def log(message: str) -> None:
    print(message, flush=True)


def save(image: Image.Image, path: Path) -> None:
    """Writes the whole file or nothing, so a stopped run never leaves half a picture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    image.save(part, "JPEG", quality=95)
    part.replace(path)


def fetch(photo: Photo, path: Path, size: int) -> None:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(photo.url, timeout=30) as response:
                image = Image.open(io.BytesIO(response.read()))
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    image = ImageOps.exif_transpose(image).convert("RGB")
    box = (photo.left, photo.top, photo.left + photo.size, photo.top + photo.size)
    save(image.crop(box).resize((size, size), Image.Resampling.LANCZOS), path)


def work(
    jobs: list[Job],
    painters: list[Painter],
    embeds: dict[str, torch.Tensor],
    size: int,
    deadline: float,
    what: str,
) -> list[float]:
    """Shares the jobs between GPUs. Returns the seconds each picture took."""
    todo: queue.SimpleQueue[Job] = queue.SimpleQueue()
    waiting = [job for job in jobs if not job.out.exists()]
    for job in waiting:
        todo.put(job)
    lock = threading.Lock()
    seconds: list[float] = []
    failures: list[Exception] = []
    began = time.monotonic()

    def run(painter: Painter) -> None:
        while time.monotonic() < deadline and len(failures) < MAX_FAILURES:
            try:
                job = todo.get_nowait()
            except queue.Empty:
                return
            start = time.monotonic()
            try:
                before = Image.open(job.before).convert("RGB") if job.before else None
                image = painter.paint(embeds[job.prompt], job.seed, size, before)
                if is_blank(image):
                    raise RuntimeError("the picture came out blank")
                save(image, job.out)
            except Exception as error:  # One bad picture should not end a long run.
                with lock:
                    failures.append(error)
                    log(f"{job.id} failed: {error}")
                continue
            with lock:
                seconds.append(time.monotonic() - start)
                done = len(seconds)
                if done in (1, 5) or done % 20 == 0 or done == len(waiting):
                    left = (len(waiting) - done) * (time.monotonic() - began) / done / 60
                    log(f"{what}: {done} of {len(waiting)} done, about {left:.0f} minutes left")

    threads = [threading.Thread(target=run, args=(painter,)) for painter in painters]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if len(failures) >= MAX_FAILURES:
        raise RuntimeError(f"Stopped after {MAX_FAILURES} failed pictures") from failures[-1]
    if len(seconds) + len(failures) < len(waiting):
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
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    names = [torch.cuda.get_device_name(d) if d != "cpu" else "CPU" for d in devices]
    log(f"Running on {', '.join(names)}")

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

    log("Reading the prompts (downloads about 8 GB the first time)")
    embeds = read_prompts(source, [job.prompt for job in inventions + edits], devices[0])
    log("Loading the image model (another 8 GB)")
    first = Painter(source, devices[0], torch.bfloat16)
    dtype = choose_dtype(first, next(iter(embeds.values())), size, log)
    if dtype != first.dtype:
        # Converting back would keep the damage from the format that failed.
        del first
        free_memory()
        first = Painter(source, devices[0], dtype)
    painters = [first, *(Painter(source, device, dtype) for device in devices[1:])]

    work(inventions, painters, embeds, size, deadline, "Portraits")
    edits = [job for job in edits if job.before and job.before.exists()]
    seconds = work(edits, painters, embeds, size, deadline, "Edits")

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
        "gpus": names,
        "dtype": str(dtype).removeprefix("torch."),
        "size": size,
        "seconds_per_edit": round(sum(seconds) / len(seconds), 2) if seconds else None,
        "credits": credits,
        "samples": samples,
    }
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    log(f"{len(samples)} before/after pairs ready")
    if seconds:
        rate = len(painters) * 3600 / results["seconds_per_edit"]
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
