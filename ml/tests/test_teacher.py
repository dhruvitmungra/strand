import json
import re
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("diffusers")
pytest.importorskip("cv2")

import tiny_klein
import torch
from PIL import Image, ImageChops
from teacher import generate, review
from teacher.faces import FaceFinder, compare
from teacher import klein
from teacher.klein import Painter, Source, Studio, is_blank
from teacher.pictures import save
from teacher.subjects import SKIN, STYLES, photos, portraits

FACE = Path(__file__).parents[2] / "apps/web/public/demo/face.jpg"
SIZE = 64


def test_photos_are_openly_licensed_and_credited():
    chosen = photos()
    assert len({p.id for p in chosen}) == len(chosen) > 20
    for photo in chosen:
        assert photo.licence == "https://creativecommons.org/licenses/by/2.0/"
        assert photo.author and photo.source.startswith("https://www.flickr.com/")
        assert re.fullmatch(r"[0-9a-f]{16}", photo.id)


def test_invented_people_are_balanced_adults():
    prompts = [person.prompt for person in portraits(72)]
    assert len(set(prompts)) == 72
    tones = Counter(next(s for s in SKIN if f"with {s} skin" in p) for p in prompts)
    assert set(tones.values()) == {12}
    assert min(int(re.search(r"a (\d+)-year-old", p)[1]) for p in prompts) >= 21


def test_glasses_are_only_named_when_worn():
    people = [*photos(), *portraits(72)]
    assert 0 < sum(person.glasses for person in people) < len(people) / 2
    for person in portraits(72):
        assert ("glasses" in person.prompt) == person.glasses
    for style in STYLES:
        assert "glasses" in style.prompt_for(True)
        assert "glasses" not in style.prompt_for(False)


def test_checks_see_what_changed():
    finder = FaceFinder()
    before = Image.open(FACE).convert("RGB")
    same = compare(finder, before, before, "top")
    assert same == {"drift": 0, "face": 0, "background": 0, "style": 0}

    moved = compare(finder, before, ImageChops.offset(before, 25, 0), "top")
    assert moved["drift"] > 0.05

    x, y, w, h = (int(v) for v in finder.find(before).box)
    capped = before.copy()
    capped.paste((20, 15, 10), (x, max(0, y - h // 3), x + w, y))
    edited = compare(finder, before, capped, "top")
    assert edited["style"] > 10
    assert edited["face"] < 1 and edited["background"] < 1

    blank = Image.new("RGB", before.size)
    assert set(compare(finder, before, blank, "top").values()) == {None}
    assert is_blank(blank) and not is_blank(before)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("tiny"))
    tiny_klein.save(folder)
    return Source(folder, None, (1,))


def fake_photo(photo, path, size):
    noise = np.random.default_rng(int(photo.id, 16)).integers(0, 255, (size, size, 3))
    save(Image.fromarray(noise.astype(np.uint8)), path)


def test_run_makes_every_pair_and_can_resume(tiny, tmp_path, monkeypatch):
    people = len(photos()) + 2
    generate.run(tmp_path, tiny, people, SIZE, 1, fake_photo)
    results = json.loads((tmp_path / "results.json").read_text())
    assert len(results["samples"]) == people * len(STYLES)
    assert len(list((tmp_path / "before").glob("invented-*.jpg"))) == 2

    one = next((tmp_path / "after").iterdir())
    one.unlink()
    kept = {p: p.stat().st_mtime_ns for p in (tmp_path / "after").iterdir()}
    generate.run(tmp_path, tiny, people, SIZE, 1, fake_photo)
    assert one.exists()
    assert all(p.stat().st_mtime_ns == t for p, t in kept.items())

    monkeypatch.setattr("sys.argv", ["review", str(tmp_path)])
    review.main()
    page = (tmp_path / "review.html").read_text()
    data = json.loads(re.search(r'type="application/json">(.*?)</script>', page, re.S)[1])
    assert len(data["samples"]) == people * len(STYLES)
    assert len(data["credits"]) == len(photos())
    assert Image.open(tmp_path / "preview.jpg").width == 2 * 256


@pytest.mark.parametrize("overflows", [False, True])
def test_older_gpus_use_float16_only_when_it_is_safe(tiny, monkeypatch, overflows):
    monkeypatch.setattr(klein, "has_native_bfloat16", lambda _: False)
    # Pretend float16 is the faster format, as it is on a T4.
    clock = iter([0, 9, 9, 10])
    monkeypatch.setattr(klein, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    painter = Painter(tiny, "cpu", torch.bfloat16)
    paint = painter.paint

    def spy(*args):
        image = paint(*args)
        broken = overflows and painter.dtype == torch.float16
        return Image.new("RGB", image.size) if broken else image

    monkeypatch.setattr(painter, "paint", spy)
    embeds = klein.read_prompts(tiny, ["a"], ["cpu"])["a"]
    chosen = klein.choose_dtype(painter, embeds, SIZE, print)
    assert chosen == (torch.bfloat16 if overflows else torch.float16)


def test_time_limit_keeps_what_is_done(tiny, tmp_path):
    generate.run(tmp_path, tiny, 2, SIZE, 0, fake_photo)
    assert json.loads((tmp_path / "results.json").read_text())["samples"] == []


def test_repeated_failures_stop_the_run(tmp_path):
    class Broken:
        def paint(self, *_):
            raise RuntimeError("out of memory")

    jobs = [generate.Job(str(n), "p", n, tmp_path / f"{n}.jpg") for n in range(9)]
    studio = Studio([Broken()], {"p": None}, ["CPU"])
    with pytest.raises(RuntimeError, match="Stopped after 3"):
        generate.work(jobs, studio, SIZE, time.monotonic() + 60, "Edits")
