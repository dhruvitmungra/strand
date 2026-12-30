"""Reads faces and hair with the same two models the app uses."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# MediaPipe loads matplotlib, which refuses to start with the notebook-only setting that
# Kaggle passes down. Nothing here draws charts, so any plain setting will do.
os.environ["MPLBACKEND"] = "agg"

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image

HOST = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "face_landmarker.task": (
        f"{HOST}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "hair_segmenter.tflite": (
        f"{HOST}/image_segmenter/hair_segmenter/float32/1/hair_segmenter.tflite",
        "2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84",
    ),
}
MASK_SIZE = 256
HAIR_CLASS = 1

# Indices into MediaPipe's face mesh.
NOSE, FOREHEAD, CHIN, SIDE_A, SIDE_B = 1, 10, 152, 234, 454
#: Face heights below the forehead: about where the ears end.
LOWER_FACE = 0.65


def fetch_models(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, sha256) in MODELS.items():
        path = folder / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            path.unlink()
            raise RuntimeError(f"{name} failed its checksum")
    return folder


@dataclass(frozen=True)
class Reading:
    #: How many faces are in the picture. The rest describes the first.
    faces: int
    #: (478, 2) face points, 0..1 across the picture.
    points: np.ndarray
    #: 4x4 head pose, in centimetres.
    pose: np.ndarray
    #: Hair confidence, 0..255, MASK_SIZE square covering the picture.
    hair: np.ndarray


class Reader:
    """Not safe to share between threads."""

    def __init__(self, models: Path) -> None:
        self._face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(models / "face_landmarker.task")),
                num_faces=2,
                output_facial_transformation_matrixes=True,
            )
        )
        self._hair = vision.ImageSegmenter.create_from_options(
            vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(models / "hair_segmenter.tflite")),
                output_confidence_masks=True,
                output_category_mask=False,
            )
        )

    def read(self, image: Image.Image) -> Reading | None:
        """None when there is no face."""
        rgb = image.convert("RGB")
        found = self._face.detect(_frame(rgb))
        if not found.face_landmarks:
            return None
        # The app shrinks frames the same way before looking for hair.
        masks = self._hair.segment(_frame(rgb.resize((MASK_SIZE, MASK_SIZE)))).confidence_masks
        hair = np.squeeze(masks[HAIR_CLASS].numpy_view())
        return Reading(
            len(found.face_landmarks),
            np.array([(p.x, p.y) for p in found.face_landmarks[0]], dtype=np.float32),
            np.asarray(found.facial_transformation_matrixes[0], dtype=np.float32),
            (hair * 255).astype(np.uint8),
        )


def _frame(image: Image.Image) -> mp.Image:
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(image))


@dataclass(frozen=True)
class HeadFrame:
    """Where each mask pixel sits relative to the face, in face heights."""

    #: 0 at the top of the forehead, 1 at the chin.
    down: np.ndarray
    #: Left of, right of or behind the face. A beard is never here.
    beside: np.ndarray
    #: Face height in mask pixels.
    height: float


def head_frame(reading: Reading) -> HeadFrame:
    points = reading.points * MASK_SIZE
    top, chin = points[FOREHEAD], points[CHIN]
    height = float(np.linalg.norm(chin - top))
    down = (chin - top) / height
    right = np.array([down[1], -down[0]])

    across = (points - top) @ right / height
    low, high = sorted((float(across[SIDE_A]), float(across[SIDE_B])))
    turn = (float(across[NOSE]) - (low + high) / 2) / max(high - low, 0.1)
    # On a turned head the beard sticks out past the face on the side it points to.
    room = 0.6 * abs(turn) if abs(turn) > 0.12 else 0.0
    low = min(low, float(across.min())) - 0.03 - (room if turn < 0 else 0)
    high = max(high, float(across.max())) + 0.03 + (room if turn > 0 else 0)

    rows, cols = np.mgrid[:MASK_SIZE, :MASK_SIZE]
    offsets = np.stack([cols + 0.5, rows + 0.5], axis=-1) - top
    u = offsets @ right / height
    return HeadFrame(offsets @ down / height, (u < low) | (u > high), height)


def long_hair(reading: Reading) -> float:
    """Area of hair beside or behind the lower face, in squared face heights."""
    frame = head_frame(reading)
    found = (reading.hair > 127) & frame.beside & (frame.down > LOWER_FACE)
    return round(float(found.sum()) / frame.height**2, 4)


def _pixels(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB").resize((MASK_SIZE, MASK_SIZE)), dtype=np.float32)


def compare(
    before: Image.Image, after: Image.Image, old: Reading, new: Reading
) -> dict[str, float]:
    """Measures an edit that should have cut the head hair and changed nothing else.

    The hair model alone misses loose strands that are no longer joined to the head.
    So `leftover` also counts places that held long hair and look the same as before.
    """
    was, now = head_frame(old), head_frame(new)
    change = np.abs(_pixels(before) - _pixels(after)).mean(axis=-1)
    hair = old.hair > 127

    untouched = hair & was.beside & (was.down > LOWER_FACE) & (change < 20)
    hanging = (new.hair > 127) & now.beside & (now.down > 0.75)
    crown = hair & (was.down < 0)
    middle = ~was.beside & (was.down > 0.35) & (was.down < 0.7)
    moved = np.linalg.norm((old.points - new.points) * MASK_SIZE, axis=1).mean()
    return {
        "leftover": round(
            max(untouched.sum() / was.height**2, hanging.sum() / now.height**2).item(), 4
        ),
        "uncut": round(float((change[crown] < 12).mean()) if crown.any() else 0.0, 3),
        "moved": round(float(moved) / was.height, 4),
        "face": round(float(change[middle].mean()), 2),
    }


#: Set from 72 pairs checked by eye. Loose leftover hair scored 0.047 or more and clean
#: haircuts 0.02 or less. Buns, ponytails and braids are not caught, so nobody has them.
LIMITS = {
    "leftover": (0.03, "long hair left behind"),
    "uncut": (0.35, "hair not cut"),
    "moved": (0.03, "face moved"),
    "face": (30.0, "face changed"),
}


def problem(checks: dict[str, float]) -> str | None:
    """The first limit an edit breaks, in plain words."""
    return next((why for name, (most, why) in LIMITS.items() if checks[name] > most), None)
