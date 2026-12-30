"""FLUX.2 klein 4B (Apache 2.0) on small free GPUs.

The text reader and the painter are each about 8 GB, so they take turns: every
prompt is read once up front, then the reader is dropped and a painter is loaded
on each GPU.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline
from PIL import Image

MODEL = "black-forest-labs/FLUX.2-klein-4B"
REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
STEPS = 4

Log = Callable[[str], None]


@dataclass(frozen=True)
class Source:
    model: str = MODEL
    revision: str | None = REVISION
    #: Layers of the text reader that the painter was trained on.
    text_layers: tuple[int, ...] = (9, 18, 27)

    def load(self, **parts: object) -> Flux2KleinPipeline:
        return Flux2KleinPipeline.from_pretrained(self.model, revision=self.revision, **parts)


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_prompts(
    source: Source, prompts: Sequence[str], devices: Sequence[str]
) -> dict[str, torch.Tensor]:
    """Turns each different prompt into numbers the painter understands (8 MB each)."""
    unique = list(dict.fromkeys(prompts))
    embeds = {}

    @torch.inference_mode()
    def read(pipe: Flux2KleinPipeline, device: str, part: list[str]) -> None:
        for prompt in part:
            value, _ = pipe.encode_prompt(
                prompt, device=device, text_encoder_out_layers=source.text_layers
            )
            embeds[prompt] = value.cpu()

    pipes = []
    for device in devices:  # One at a time: two copies in main memory might not fit.
        pipes.append(source.load(transformer=None, vae=None, dtype=torch.bfloat16))
        pipes[-1].text_encoder.to(device)
    with ThreadPoolExecutor(len(devices)) as pool:
        parts = [unique[i :: len(devices)] for i in range(len(devices))]
        list(pool.map(read, pipes, devices, parts))
    del pipes
    free_memory()
    return embeds


class Painter:
    def __init__(self, source: Source, device: str, dtype: torch.dtype) -> None:
        self.device = device
        # The image decoder is small and loses detail in 16 bits, so it stays at 32.
        vae = AutoencoderKLFlux2.from_pretrained(
            source.model, revision=source.revision, subfolder="vae", dtype=torch.float32
        )
        self._pipe = source.load(text_encoder=None, tokenizer=None, vae=vae, dtype=dtype)
        self._pipe.vae.to(torch.float32)
        self._pipe.to(device)
        self._pipe.set_progress_bar_config(disable=True)

    @property
    def dtype(self) -> torch.dtype:
        return self._pipe.transformer.dtype

    def use(self, dtype: torch.dtype) -> None:
        self._pipe.transformer.to(dtype)
        free_memory()

    @torch.inference_mode()
    def paint(
        self, embeds: torch.Tensor, seed: int, size: int, image: Image.Image | None = None
    ) -> Image.Image:
        """Edits `image`, or invents a picture when there is none."""
        latents = self._pipe(
            image=image,
            prompt_embeds=embeds.to(self.device, self.dtype),
            height=size,
            width=size,
            num_inference_steps=STEPS,
            guidance_scale=1.0,
            # Seeding on the CPU gives the same picture on any GPU.
            generator=torch.Generator("cpu").manual_seed(seed),
            output_type="latent",
        ).images
        vae = self._pipe.vae
        pixels = vae.decode(latents.to(vae.device, vae.dtype), return_dict=False)[0]
        return self._pipe.image_processor.postprocess(pixels, output_type="pil")[0]


def is_blank(image: Image.Image) -> bool:
    """True for the flat pictures that number overflow produces."""
    return float(np.asarray(image, dtype=np.float32).std()) < 4


def has_native_bfloat16(device: str) -> bool:
    return not device.startswith("cuda") or torch.cuda.get_device_capability(device) >= (8, 0)


def choose_dtype(painter: Painter, embeds: torch.Tensor, size: int, log: Log) -> torch.dtype:
    """Picks the fastest number format that still gives a correct picture.

    The model was made for bfloat16. Free T4 and P100 cards only emulate that, and
    are faster in float16, which can overflow. So paint the same picture both ways.
    """
    if has_native_bfloat16(painter.device):
        return torch.bfloat16

    results = {}
    for dtype in (torch.bfloat16, torch.float16):
        painter.use(dtype)
        painter.paint(embeds, 0, size)  # The first run includes one-off setup.
        start = time.perf_counter()
        image = painter.paint(embeds, 0, size)
        results[dtype] = (time.perf_counter() - start, image)
    (slow, right), (fast, test) = results[torch.bfloat16], results[torch.float16]
    gap = np.abs(np.asarray(right, dtype=np.float32) - np.asarray(test, dtype=np.float32)).mean()
    good = fast < slow and not is_blank(test) and gap < 20
    log(
        f"One picture takes {slow:.1f}s in bfloat16 and {fast:.1f}s in float16 "
        f"(difference {gap:.1f} of 255). Using {'float16' if good else 'bfloat16'}."
    )
    return torch.float16 if good else torch.bfloat16


@dataclass(frozen=True)
class Studio:
    """A painter on every GPU, and the prompts they can paint."""

    painters: list[Painter]
    embeds: dict[str, torch.Tensor]
    gpus: list[str]

    @property
    def dtype(self) -> str:
        return str(self.painters[0].dtype).removeprefix("torch.")


def devices() -> list[str]:
    return [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]


def open_studio(source: Source, prompts: Sequence[str], size: int, log: Log) -> Studio:
    found = devices()
    gpus = [torch.cuda.get_device_name(d) if d != "cpu" else "CPU" for d in found]
    log(f"Running on {', '.join(gpus)}")
    log(f"Reading {len(set(prompts))} prompts (downloads about 8 GB the first time)")
    embeds = read_prompts(source, prompts, found)
    log("Loading the image model (another 8 GB)")
    first = Painter(source, found[0], torch.bfloat16)
    dtype = choose_dtype(first, next(iter(embeds.values())), size, log)
    if dtype != first.dtype:
        # Converting back would keep the damage from the format that failed.
        del first
        free_memory()
        first = Painter(source, found[0], dtype)
    painters = [first, *(Painter(source, device, dtype) for device in found[1:])]
    return Studio(painters, embeds, gpus)
