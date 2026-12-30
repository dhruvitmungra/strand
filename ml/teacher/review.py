"""Packs before and after pairs into one private page for judging them by eye."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .subjects import STYLES

TEMPLATE = Path(__file__).with_name("review.html")


@dataclass(frozen=True)
class Pair:
    id: str
    who: str
    style: str
    #: Shown only in the results, so it cannot sway the person judging.
    group: str
    before: Image.Image
    after: Image.Image
    checks: dict[str, float | None] = field(default_factory=dict)


def _embed(image: Image.Image, size: int) -> str:
    small = image.convert("RGB")
    small.thumbnail((size, size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def build(
    page: Path,
    pairs: Sequence[Pair],
    title: str,
    about: str,
    credits: dict[str, dict] | None = None,
    size: int = 768,
) -> Path:
    # Mixed order, so stopping early still gives a fair picture.
    mixed = random.Random(1).sample(pairs, len(pairs))
    people = {pair.who: pair.before for pair in mixed}
    data = {
        "title": title,
        "about": about,
        "styles": {s.id: s.name for s in STYLES if any(p.style == s.id for p in mixed)},
        "credits": {who: c for who, c in (credits or {}).items() if who in people},
        "checks": list(mixed[0].checks) if mixed else [],
        "before": {who: _embed(image, size) for who, image in people.items()},
        "samples": [
            {
                "id": p.id,
                "who": p.who,
                "style": p.style,
                "group": p.group,
                "after": _embed(p.after, size),
                "checks": list(p.checks.values()),
            }
            for p in mixed
        ],
    }
    # Ratings are saved in the browser under this name, so each run needs its own.
    data["run"] = hashlib.sha256(json.dumps(data).encode()).hexdigest()[:12]
    # "</" inside JSON could end the script element early.
    packed = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page.write_text(
        TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/", packed), encoding="utf-8"
    )
    return page


def preview(rows: Sequence[Sequence[Image.Image]], size: int = 256) -> Image.Image:
    """One column per person: before on top, edits below."""
    columns = max(1, len(rows))
    sheet = Image.new("RGB", (columns * size, max((len(r) for r in rows), default=1) * size))
    for x, column in enumerate(rows):
        for y, image in enumerate(column):
            sheet.paste(image.convert("RGB").resize((size, size)), (x * size, y * size))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))

    def before(who: str) -> Image.Image:
        return Image.open(folder / "before" / f"{who}.jpg")

    def after(who: str, style: str) -> Image.Image:
        return Image.open(folder / "after" / f"{who}--{style}.jpg")

    pairs = [
        Pair(
            s["id"],
            s["who"],
            s["style"],
            "real photos" if s["who"] in results["credits"] else "invented",
            before(s["who"]),
            after(s["who"], s["style"]),
            s["checks"],
        )
        for s in results["samples"]
    ]
    about = (
        f"{results['model']} | {', '.join(results['gpus'])} | {results['dtype']} | "
        f"{results['size']}px | {results['seconds_per_edit']}s per edit"
    )
    page = build(
        folder / "review.html", pairs, "Strand phase 1 ratings", about, results["credits"]
    )
    made = {s["id"] for s in results["samples"]}
    invented = sorted({s["who"] for s in results["samples"]} - set(results["credits"]))
    shown = [w for w in invented if all(f"{w}--{s.id}" in made for s in STYLES)][:6]
    preview([[before(w), *(after(w, s.id) for s in STYLES)] for w in shown]).save(
        folder / "preview.jpg", quality=90
    )
    print(f"Review page ready: {page} ({page.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
