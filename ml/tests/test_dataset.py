import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("diffusers")
pytest.importorskip("mediapipe")

from PIL import Image
from teacher import dataset
from teacher.klein import Source, Studio
from teacher.measure import Reader, compare, fetch_models, long_hair, problem
from teacher.people import PER_DESCRIPTION, TONES, person
from teacher.store import PER_SHARD, Store

DATA = Path(__file__).parent / "data/buzz"
CLEAN = sorted(p.stem for p in (DATA / "clean").glob("*.jpg"))
LEFT = sorted(p.stem for p in (DATA / "left").glob("*.jpg"))


def picture(folder: str, name: str) -> Image.Image:
    return Image.open(DATA / folder / f"{name}.jpg").convert("RGB")


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    return fetch_models(tmp_path_factory.mktemp("models"))


@pytest.fixture(scope="module")
def reader(models):
    return Reader(models)


def measure(reader, folder, name):
    before, after = picture("before", name), picture(folder, name)
    return compare(before, after, reader.read(before), reader.read(after))


# --- invented people


def test_people_are_varied_balanced_adults():
    people = [person(n) for n in range(6000)]
    assert person(17) == people[17]
    assert len({p.id for p in people}) == len({p.seed for p in people}) == 6000
    assert len({p.prompt for p in people}) == 6000 // PER_DESCRIPTION
    assert set(Counter(p.tone for p in people).values()) == {6000 // len(TONES)}
    assert min(int(re.search(r"a (\d+)-year-old", p.prompt)[1]) for p in people) >= 21
    lengths = Counter(p.length for p in people)
    assert 0.13 < lengths["long"] / 6000 < 0.23
    for p in people:
        assert ("wears glasses" in p.prompt) == p.glasses


def test_no_description_is_in_both_training_and_checking():
    splits = {}
    for n in range(6000):
        p = person(n)
        assert splits.setdefault(p.prompt, p.split) == p.split
    assert 0.03 < sum(person(n).split == "val" for n in range(6000)) / 6000 < 0.05


# --- checks


@pytest.mark.parametrize("name", CLEAN)
def test_clean_haircuts_pass(reader, name):
    checks = measure(reader, "clean", name)
    assert problem(checks) is None, checks


@pytest.mark.parametrize("name", LEFT)
def test_leftover_long_hair_is_caught(reader, name):
    checks = measure(reader, "left", name)
    assert problem(checks) == "long hair left behind", checks


def test_long_hair_is_recognised_before_cutting(reader):
    # The phase 1 pictures, named by number, are either clearly long or clearly short.
    long, short = ([n for n in names if n.isdigit()] for names in (LEFT, CLEAN))
    assert all(long_hair(reader.read(picture("before", n))) > 0.03 for n in long)
    assert all(long_hair(reader.read(picture("before", n))) < 0.03 for n in short)


def test_an_untouched_picture_fails(reader):
    before = picture("before", "001")
    old = reader.read(before)
    assert problem(compare(before, before, old, old)) == "hair not cut"


def test_no_face_gives_nothing(reader):
    assert reader.read(Image.new("RGB", (384, 384), "grey")) is None


# --- storage


def row(n, split="train", why=None):
    return {"id": f"p{n}", "split": split, "problem": why, "checks": {"leftover": 0.0}}


def test_store_saves_reloads_and_continues(tmp_path):
    store = Store(tmp_path / "one")
    for n in range(PER_SHARD + 5):
        store.add(row(n), {"before.jpg": b"b%d" % n, "face.npz": b"f"})
    store.add(row(900, why="no single clear face"), {})
    assert [p.name for p in (tmp_path / "one").glob("*.tar")] == ["pairs-000.tar"]
    store.close()

    again = Store(tmp_path / "two", tmp_path / "one")
    assert again.kept("train") == PER_SHARD + 5
    assert "p900" in again.done and "p3" in again.done
    again.add(row(901), {"before.jpg": b"new"})
    again.close()
    assert len(list((tmp_path / "two").glob("pairs-*.tar"))) == 3
    wanted = [r for r in again.rows if r["id"] in ("p3", "p901")]
    found = {r["id"]: files["before.jpg"] for r, files in again.load(wanted)}
    assert found == {"p3": b"b3", "p901": b"new"}
    lines = (tmp_path / "two/manifest.jsonl").read_text().splitlines()
    assert len(lines) == PER_SHARD + 7


# --- whole run, with prepared pictures instead of the image model


class Album:
    """Paints by looking up test pictures. Long hair only goes away on the second try."""

    dtype = "none"

    def __init__(self, clean=CLEAN, left=LEFT):
        self.names, self.left, self.calls = [*clean, *left], set(left), []

    def paint(self, prompt, seed, size, image=None):
        self.calls.append(prompt)
        if image is None:
            self.tries = 0
            self.name = self.names[seed % len(self.names)]
            return picture("before", self.name)
        if self.name in self.left:
            self.tries = self.tries + 1
            return self.finished(self.name) if self.tries > 1 else picture("left", self.name)
        return picture("clean", self.name)

    @staticmethod
    def finished(name):
        """The leftover hair painted over."""
        image = np.array(picture("left", name))
        image[:, :95] = image[:, 290:] = (90, 160, 90)
        return Image.fromarray(image)


def start(tmp_path, monkeypatch, models, pairs, album=None, out="out", **extra):
    album = album or Album()

    monkeypatch.setattr(
        dataset,
        "open_studio",
        lambda source, prompts, size, log: Studio([album], {p: p for p in prompts}, ["none"]),
    )
    monkeypatch.setattr(dataset, "photos", lambda: [])
    dataset.run(
        tmp_path / out, Source(), pairs, 384, 1, models, tmp_path / "input", **extra
    )
    return json.loads((tmp_path / out / "dataset.json").read_text()), album


def test_run_reaches_its_target_and_saves_what_training_needs(tmp_path, monkeypatch, models):
    album = Album(left=["012", "048"])
    summary, _ = start(tmp_path, monkeypatch, models, 12, album)
    assert summary["complete"]
    assert summary["kept"].get("train", 0) + summary["kept"].get("val", 0) == 12
    store = Store(tmp_path / "out")
    good = [r for r in store.rows if r["problem"] is None]
    saved, files = next(store.load(good))
    assert Image.open(io.BytesIO(files["after.jpg"])).size == (384, 384)
    assert Image.open(io.BytesIO(files["after-hair.png"])).size == (256, 256)
    face = np.load(io.BytesIO(files["face.npz"]))
    assert face["before_points"].shape == (478, 2) and face["after_pose"].shape == (4, 4)
    assert (tmp_path / "out/review.html").exists() and (tmp_path / "out/preview.jpg").exists()


def test_leftover_hair_is_tried_again(tmp_path, monkeypatch, models):
    album = Album(clean=[], left=["012", "048"])
    summary, album = start(tmp_path, monkeypatch, models, 2, album)
    assert summary["complete"], summary
    assert set(summary["kept_by_attempt"]) == {"cut off again"}


def test_run_continues_an_attached_one(tmp_path, monkeypatch, models):
    start(tmp_path, monkeypatch, models, 3, Album(left=[]), out="input/first")
    summary, _ = start(tmp_path, monkeypatch, models, 6, Album(left=[]))
    assert summary["complete"]
    ids = [r["id"] for r in Store(tmp_path / "out").rows]
    assert len(ids) == len(set(ids)) >= 6


def test_run_stops_early_when_most_edits_fail(tmp_path, monkeypatch, models, capsys):
    class Lazy(Album):
        def paint(self, prompt, seed, size, image=None):
            return image if image is not None else picture("before", "001")

    summary, _ = start(tmp_path, monkeypatch, models, 100, Lazy(), trial=6)
    assert not summary["complete"]
    assert summary["problems"] == {"hair not cut": 6}
    assert "STOPPED EARLY" in capsys.readouterr().out


def test_a_crash_keeps_the_pairs_made_so_far(tmp_path, monkeypatch, models, capsys):
    class Fragile(Album):
        def paint(self, *args):
            if len(self.calls) >= 8:
                raise RuntimeError("out of memory")
            return super().paint(*args)

    summary, _ = start(tmp_path, monkeypatch, models, 50, Fragile(left=[]))
    assert summary["kept"] and not summary["complete"]
    assert "out of memory" in capsys.readouterr().out

    with pytest.raises(RuntimeError):
        start(tmp_path, monkeypatch, models, 50, Fragile(clean=[], left=[]), out="none")
