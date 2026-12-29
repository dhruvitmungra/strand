"""Generate synthetic portraits for demo mode and automated tests.

Nobody in these images exists. The model is LCM_Dreamshaper_v7 (MIT licence),
pinned to an exact revision, and is small enough to run on a CPU-only runner.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from PIL import Image

MODEL = "SimianLuo/LCM_Dreamshaper_v7"
REVISION = "a85df6a8bd976cdd08b4fd8f3b73f229c9e54df5"
PROMPT = (
    "photo portrait of a 30 year old man looking straight at the camera, medium length "
    "wavy brown hair, clean shaven, neutral expression, head and shoulders, plain light "
    "grey wall, soft daylight, natural skin texture, 50mm photograph"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pipe = DiffusionPipeline.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32)
    images = []
    for seed in range(args.first_seed, args.first_seed + args.count):
        image = pipe(
            prompt=args.prompt,
            num_inference_steps=6,
            guidance_scale=8.0,
            height=768,
            width=768,
            generator=torch.Generator().manual_seed(seed),
        ).images[0]
        image.save(args.out / f"face-{seed}.jpg", quality=92)
        images.append(image.resize((384, 384)))

    cols = 3
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 384, rows * 384))
    for i, image in enumerate(images):
        sheet.paste(image, ((i % cols) * 384, (i // cols) * 384))
    sheet.save(args.out / "contact-sheet.jpg", quality=88)


if __name__ == "__main__":
    main()
