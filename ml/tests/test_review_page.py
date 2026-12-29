import json

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
pytest.importorskip("diffusers")

from PIL import Image
from teacher import review


@pytest.fixture
def page(tmp_path):
    samples = []
    for who in ("photo1", "invented-000", "invented-001"):
        for folder, name in (("before", who), ("after", f"{who}--buzz")):
            (tmp_path / folder).mkdir(exist_ok=True)
            Image.new("RGB", (64, 64), "teal").save(tmp_path / folder / f"{name}.jpg")
        checks = {"drift": 0.01, "face": None, "background": 2, "style": 30}
        samples.append({"id": f"{who}--buzz", "who": who, "style": "buzz", "checks": checks})
    credit = {"author": "</script><b>A", "source": "https://s.test/", "licence": "https://l.test/"}
    results = {"model": "m", "gpus": ["T4"], "dtype": "float16", "size": 64}
    results |= {"seconds_per_edit": 9.5, "credits": {"photo1": credit}, "samples": samples}
    (tmp_path / "results.json").write_text(json.dumps(results))
    url = review.build(tmp_path).as_uri()
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch()
        tab = browser.new_page()
        errors = []
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.goto(url)
        yield tab
        browser.close()
        assert errors == []


def test_judging_from_start_to_results(page):
    count = page.locator("#count")
    sync_api.expect(count).to_have_text("0 of 3 judged")
    page.get_by_role("button", name="Yes, looks real").click()
    page.keyboard.press("2")
    sync_api.expect(count).to_have_text("2 of 3 judged")

    page.reload()
    sync_api.expect(count).to_have_text("2 of 3 judged")
    page.get_by_role("button", name="Back").click()
    sync_api.expect(page.get_by_role("button", name="Hair looks fake")).to_have_class("chosen")
    page.get_by_role("button", name="Yes, looks real").click()
    page.get_by_role("button", name="Leave out").click()

    sync_api.expect(page.get_by_role("heading", name="Your ratings")).to_be_focused()
    text = page.locator("#text").input_value()
    assert text.startswith("Strand phase 1 ratings\nm | T4 | float16 | 64px | 9.5s per edit\n")
    ratings = [line.split(" | ")[1] for line in text.splitlines() if "--buzz | " in line]
    assert ratings == ["real", "real", "skip"]
    assert "0.01 - 2 30" in text
    assert "</script><b>A" in page.locator("#credits").text_content()
    page.get_by_role("button", name="Copy results").click()
    sync_api.expect(page.locator("#copied")).to_contain_text("Copied")


def test_stopping_early_and_coming_back(page):
    page.keyboard.press("1")
    page.get_by_role("button", name="Finish early").click()
    page.get_by_role("button", name="Keep judging").click()
    sync_api.expect(page.locator("#count")).to_have_text("1 of 3 judged")
