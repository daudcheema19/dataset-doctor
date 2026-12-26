"""Drives the real page in Chromium. Run: source scripts/browser_env.sh; pytest -m browser"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pytestmark = pytest.mark.browser
SHOTS = Path(os.environ.get("SHOTS", ROOT / "logs"))


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    if not (ROOT / "demo" / "runtime" / "manifest.json").exists():
        pytest.skip("run scripts/build_demo.py first")
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        yield b
        b.close()


@pytest.fixture
def page(browser, request):
    from bench_browser import serve
    server, url = serve()
    phone = "phone" in request.node.name
    ctx = browser.new_context(viewport=dict(width=375, height=740) if phone else dict(width=1200, height=900),
                              has_touch=phone, is_mobile=phone, accept_downloads=True)
    p = ctx.new_page()
    p.set_default_timeout(10_000)
    p.problems, p.requests = [], []
    p.on("pageerror", lambda e: p.problems.append(str(e)))
    p.on("console", lambda m: m.type == "error" and p.problems.append(m.text))
    ctx.on("request", lambda r: p.requests.append(r.url))
    p.goto(url)
    p.base = url
    yield p
    ctx.close()
    server.shutdown()


def until(p, js, seconds=150):
    """Poll with evaluate: wait_for_function needs eval, which the page's security policy forbids."""
    for _ in range(seconds * 4):
        if p.evaluate(js):
            return
        p.wait_for_timeout(250)
    raise AssertionError("timed out waiting for " + js)


def settled(p):
    until(p, "document.getElementById('status').hidden && (!document.getElementById('result').hidden || !document.getElementById('error').hidden)")
    assert p.locator("#error").is_hidden(), p.locator("#error").text_content()


def number(p, sel):
    return float(p.locator(sel).text_content().rstrip("%").replace(",", ""))


def test_opens_on_an_examined_sample_without_python(page):
    page.locator("#result").wait_for(state="visible")
    assert page.locator("#loaded").is_visible() and page.locator("#target").input_value() == "outcome"
    assert "inspector_code may give the target away" in page.locator("#pane").text_content()
    given, fixed = number(page, "#n-given"), number(page, "#n-fixed")
    assert given - fixed > 10 and not any("/runtime/" in u for u in page.requests)
    page.screenshot(path=SHOTS / "opening.png")
    page.get_by_role("checkbox", name="inspector_code").uncheck()
    page.wait_for_timeout(300)
    settled(page)
    assert number(page, "#n-fixed") > fixed + 5
    page.get_by_role("checkbox", name="inspector_code").check()
    page.wait_for_timeout(300)
    settled(page)
    # The saved numbers must be the ones the package works out now; if not, run scripts/make_preset.py.
    assert (number(page, "#n-given"), number(page, "#n-fixed")) == (given, fixed)
    assert not page.problems


def test_opening_sample_can_be_downloaded_or_replaced(page):
    page.locator("#result").wait_for(state="visible")
    with page.expect_download(timeout=90_000) as d:
        page.get_by_role("button", name="Cleaned CSV").click()
    assert len(Path(d.value.path()).read_text().splitlines()) == 1001
    page.get_by_role("button", name="Car ratings").click()
    assert page.locator("#loaded").is_hidden()
    settled(page)
    assert page.locator("#target").input_value() == "class" and not page.problems


def test_unreadable_file_clears_the_opening_sample(page):
    page.locator("#result").wait_for(state="visible")
    page.set_input_files("#file-train", dict(name="odd.csv", mimeType="text/csv", buffer=b"PK\x03\x04zzz"))
    page.locator("#error").wait_for(state="visible", timeout=60_000)
    assert page.locator("#setup").is_hidden() and page.locator("#result").is_hidden() and page.locator("#loaded").is_hidden()


def test_planted_sample(page, tmp_path):
    page.get_by_role("button", name="Planted faults").click()
    settled(page)
    given, fixed = number(page, "#n-given"), number(page, "#n-fixed")
    assert given - fixed > 10
    assert "inspector_code may give the target away" in page.locator("#pane").text_content()
    page.screenshot(path=SHOTS / "desktop.png", full_page=True)
    page.get_by_role("checkbox", name="inspector_code").uncheck()
    page.wait_for_timeout(500)
    settled(page)
    assert number(page, "#n-fixed") > fixed + 5
    page.get_by_role("tab", name="Duplicate rows").click()
    page.locator("#pane summary").first.click()
    page.locator("#pane td").first.wait_for(state="visible")
    with page.expect_download() as d:
        page.get_by_role("button", name="Cleaned CSV").click()
    text = Path(d.value.path()).read_text()
    assert len(text.splitlines()) == 1001 and "inspector_code" in text.splitlines()[0]
    with page.expect_download() as d:
        page.get_by_role("button", name="Report").click()
    assert "Dataset Doctor report" in Path(d.value.path()).read_text()
    assert not page.problems and all(u.startswith((page.base, "blob:")) for u in page.requests)


def test_phone_train_and_test_files(page):
    page.get_by_role("button", name="Bike rentals").click()
    settled(page)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("tab", name="Train/test drift").click()
    assert "does not look like the training file" in page.locator("#pane").text_content()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    small = page.evaluate("[...document.querySelectorAll('button, select')].filter(b => b.offsetParent && b.offsetHeight < 24).length")
    assert small == 0
    page.screenshot(path=SHOTS / "phone.png", full_page=True)
    assert not page.problems


def test_odd_files_get_plain_errors(page):
    for blob, msg in ((b"PK\x03\x04zzz", "Excel"), (b"", "empty"), (b"a,b\n1,2\n", "Too few")):
        page.locator("#error").evaluate("e => { e.hidden = true; }")
        page.set_input_files("#file-train", dict(name="odd.csv", mimeType="text/csv", buffer=blob))
        if msg == "Too few":
            page.locator("#go").wait_for(state="visible", timeout=60_000)
            until(page, "!document.getElementById('go').disabled")
            page.locator("#go").click()
        page.locator("#error").wait_for(state="visible", timeout=60_000)
        assert msg in page.locator("#error").text_content()


def test_file_text_is_not_run_as_html(page):
    evil = "<img src=x onerror=window.hacked=1>"
    rows = "\n".join(f"{evil}{i % 3},{i * 7 % 50},{'x' if i * 7 % 50 > 25 else evil}" for i in range(120))
    page.set_input_files("#file-train", dict(name="evil.csv", mimeType="text/csv", buffer=f"{evil},b,y\n{rows}".encode()))
    page.locator("#setup").wait_for(state="visible", timeout=60_000)
    page.locator("#go").click()
    settled(page)
    assert page.evaluate("window.hacked") is None and page.locator("main img").count() == 0


def test_nothing_can_be_sent_elsewhere(page):
    from bench_browser import serve
    _, other = serve()
    out = page.evaluate("""async (other) => {
      const tries = [];
      try { await fetch(other + 'index.html', { mode: 'no-cors' }); tries.push('page got out'); } catch { tries.push('blocked'); }
      const src = `try { await fetch(${JSON.stringify(other)} + 'index.html', { mode: 'no-cors' }); postMessage('worker got out'); } catch { postMessage('blocked'); }`;
      const w = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })), { type: 'module' });
      tries.push(await new Promise((r) => { w.onmessage = (e) => r(e.data); }));
      return tries;
    }""", other)
    assert out == ["blocked", "blocked"]


def test_strongest_column_can_be_ruled_out_by_hand(page):
    page.get_by_role("button", name="Bank calls").click()
    settled(page)
    before = number(page, "#n-fixed")
    page.get_by_role("tab", name="Target leakage").click()
    assert "No column gives the target away" in page.locator("#pane").text_content()
    page.get_by_role("checkbox", name="duration").check()
    page.wait_for_timeout(500)
    settled(page)
    assert number(page, "#n-fixed") < before - 0.05
    assert not page.problems
