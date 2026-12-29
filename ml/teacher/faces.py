"""Automatic checks that an edit changed the hair and nothing else."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# YuNet, MIT licence: https://github.com/opencv/opencv_zoo
DETECTOR = Path(__file__).with_name("face_detection_yunet_2023mar.onnx")


@dataclass(frozen=True)
class Face:
    #: Left, top, width and height in pixels.
    box: tuple[float, float, float, float]
    #: Right eye, left eye, nose tip and both mouth corners, as (5, 2) pixels.
    points: np.ndarray

    @property
    def eye_distance(self) -> float:
        return float(np.linalg.norm(self.points[0] - self.points[1]))


class FaceFinder:
    def __init__(self) -> None:
        self._net = cv2.FaceDetectorYN.create(str(DETECTOR), "", (320, 320), 0.6)

    def find(self, image: Image.Image) -> Face | None:
        """The largest face, or None."""
        pixels = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        self._net.setInputSize((image.width, image.height))
        _, found = self._net.detect(pixels)
        if found is None:
            return None
        row = max(found, key=lambda f: f[2] * f[3])
        return Face(tuple(float(v) for v in row[:4]), row[4:14].reshape(5, 2).astype(float))


def _mean_change(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> float | None:
    return round(float(np.abs(before - after)[mask].mean()), 2) if mask.any() else None


def compare(
    finder: FaceFinder, before: Image.Image, after: Image.Image, region: str
) -> dict[str, float | None]:
    """How far the face moved and how much each area changed (0 to 255).

    `drift` is the average movement of the eyes, nose and mouth, as a share of the
    distance between the eyes.
    """
    nothing = dict.fromkeys(("drift", "face", "background", "style"))
    old, new = finder.find(before), finder.find(after)
    if old is None or new is None:
        return nothing

    a = np.asarray(before.convert("RGB"), dtype=np.float32)
    b = np.asarray(after.convert("RGB").resize(before.size), dtype=np.float32)
    x, y, w, h = old.box
    rows, cols = np.mgrid[: before.height, : before.width]
    u, v = (cols - x) / w, (rows - y) / h  # 0..1 inside the face box

    inner = (np.abs(u - 0.5) < 0.3) & (v > 0.3) & (v < 0.65)
    background = np.hypot(u - 0.5, (v - 0.4) * h / w) > 1.6
    areas = {
        "top": (np.abs(u - 0.5) < 0.55) & (v > -0.35) & (v < 0.05),
        "jaw": (np.abs(u - 0.5) < 0.4) & (v > 0.75) & (v < 1.0),
    }
    moved = np.linalg.norm(old.points - new.points, axis=1).mean() / old.eye_distance
    return {
        "drift": round(float(moved), 4),
        "face": _mean_change(a, b, inner),
        "background": _mean_change(a, b, background),
        "style": _mean_change(a, b, areas[region]),
    }
