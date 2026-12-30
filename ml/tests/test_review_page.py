import pytest

sync_api = pytest.importorskip("playwright.sync_api")
pytest.importorskip("diffusers")

from PIL import Image
from teacher import review


@pytest.fixture
def page(tmp_path):
    picture = Image.new("RGB", (64, 64), "teal")
    checks = {"drift": 0.01, "face": None, "background": 2, "style": 30}
    pairs = [
        review.Pair(f"{who}--buzz", who, "buzz", group, picture, picture, checks)
        for who, group in (("photo1", "real photos"), ("p1", "invented"), ("p2", "invented"))
    ]
    credit = {"author": "</script><b>A", "source": "https://s.test/", "licence": "https://l.test/"}
    file = review.build(
        tmp_path / "review.html", pairs, "Strand test ratings", "m | T4", {"photo1": credit}
    )
    url = file.as_uri()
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
    assert text.startswith("Strand test ratings\nm | T4\nBuzz cut, ")
    assert "id | rating | drift face background style" in text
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
