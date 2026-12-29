"""Packs the samples into one private page for judging them by eye."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import random
from pathlib import Path

from PIL import Image

from .subjects import STYLES

TEMPLATE = Path(__file__).with_name("review.html")
CHECKS = ("drift", "face", "background", "style")


def _embed(path: Path, size: int) -> str:
    image = Image.open(path).convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def build(folder: Path, size: int = 768) -> Path:
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    samples = results["samples"]
    # Mixed order, so stopping early still gives a fair picture.
    random.Random(1).shuffle(samples)
    people = {sample["who"] for sample in samples}
    data = {
        "run": hashlib.sha256((folder / "results.json").read_bytes()).hexdigest()[:12],
        "about": (
            f"{results['model']} | {', '.join(results['gpus'])} | {results['dtype']} | "
            f"{results['size']}px | {results['seconds_per_edit']}s per edit"
        ),
        "styles": {style.id: style.name for style in STYLES},
        "credits": {who: c for who, c in results["credits"].items() if who in people},
        "before": {
            who: _embed(folder / "before" / f"{who}.jpg", size) for who in sorted(people)
        },
        "samples": [
            {
                "id": s["id"],
                "who": s["who"],
                "style": s["style"],
                "after": _embed(folder / "after" / f"{s['id']}.jpg", size),
                "checks": [s["checks"][name] for name in CHECKS],
            }
            for s in samples
        ],
    }
    # "</" inside JSON could end the script element early.
    packed = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = folder / "review.html"
    page.write_text(
        TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/", packed), encoding="utf-8"
    )
    return page


def preview(folder: Path, people: int = 6, size: int = 256) -> Image.Image:
    """Before and after rows for the notebook. Invented people only."""
    names = sorted(p.stem for p in (folder / "before").glob("invented-*.jpg"))
    kinds = ["before", *(style.id for style in STYLES)]
    shown = [n for n in names if all(_file(folder, n, k).exists() for k in kinds)][:people]
    sheet = Image.new("RGB", (max(1, len(shown)) * size, len(kinds) * size))
    for column, name in enumerate(shown):
        for row, kind in enumerate(kinds):
            tile = Image.open(_file(folder, name, kind)).resize((size, size))
            sheet.paste(tile, (column * size, row * size))
    return sheet


def _file(folder: Path, who: str, kind: str) -> Path:
    if kind == "before":
        return folder / "before" / f"{who}.jpg"
    return folder / "after" / f"{who}--{kind}.jpg"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    page = build(folder)
    preview(folder).save(folder / "preview.jpg", quality=90)
    print(f"Review page ready: {page} ({page.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
