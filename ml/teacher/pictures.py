"""Small shared helpers for fetching and saving pictures."""

from __future__ import annotations

import io
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

from .subjects import Photo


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
