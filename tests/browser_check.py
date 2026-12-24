"""Optional browser regression checks. Run both with local Streamlit already running.

Requires Python Playwright with Chromium. Set HEARTWISE_BROWSER for a custom
Chromium executable or use Playwright's default. No browser package is needed
to use the demo itself. Set HEARTWISE_HTML_ONLY=1 to skip the local server.
"""
import os
import re
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
PORTABLE = (ROOT / "HeartWise.html").as_uri()
LOCAL = "http://127.0.0.1:8501/"
SHOTS = os.environ.get("HEARTWISE_QA_SHOTS")


def check_entry(browser, url):
    local = url == LOCAL
    name = "streamlit" if local else "portable"
    context = browser.new_context(
        viewport={"width": 1366, "height": 768}, offline=not local,
        service_workers="block",
    )
    events = []
    page = context.new_page()
    page.set_default_timeout(12000)
    page.on("pageerror", lambda e: events.append(str(e)))
    page.on("websocket", lambda ws: events.append(ws.url)
            if urlsplit(ws.url).hostname != "127.0.0.1" else None)

    def restrict(route):
        req = route.request.url
        if req.startswith(("file:", "data:", "blob:")) or (local and req.startswith(LOCAL)):
            route.continue_()
        else:
            events.append(req[:160])
            route.abort()

    context.route("**/*", restrict)
    page.goto(url)
    if local:
        page.locator("iframe").first.wait_for(timeout=25000)
    frame = page.frames[-1]
    loc = frame.locator
    expect(loc("#points")).to_have_text("46.1", timeout=25000)
    assert frame.evaluate("document.fonts.ready.then(()=>document.fonts.check('15px HeartDM'))")

    def fits():
        data = frame.evaluate("""() => {
          const doc = document.documentElement, d = document.querySelector('dialog[open]');
          return [doc.clientWidth,doc.scrollWidth,d ? d.clientWidth : 0,d ? d.scrollWidth : 0];
        }""")
        assert data[1] <= data[0] + 1 and data[3] <= data[2] + 1, data

    def click(s):
        loc(s).click()

    def resize(w):
        page.set_viewport_size({"width": w, "height": 800})
        frame.wait_for_function("w=>innerWidth===w", arg=w)
        fits()

    def shot(tag):
        if SHOTS:
            page.screenshot(path=str(Path(SHOTS) / f"{name}-{tag}.png"), full_page=True)

    fits()
    shot("home")
    for key, scores in {"rf": ["36.7", "1.3", "95.3"], "svm": ["46.0", "13.4", "75.6"],
                        "lr": ["46.1", "1.9", "75.5"]}.items():
        loc("#model").select_option(key)
        for i, value in enumerate(scores):
            click(f'[data-case="{i}"]')
            expect(loc("#points")).to_have_text(value)
            expect(loc(".driver")).to_have_count(4)
    click("#details")
    expect(loc(".detail tbody tr")).to_have_count(13)
    expect(loc(".detail tbody tr").last).to_contain_text("+31.4")
    page.keyboard.press("Escape")
    expect(loc("dialog")).not_to_be_visible()
    click('[data-case="0"]')
    for wrong in ["", "28", "78", "62.5"]:
        loc("#in-age").fill(wrong)
        expect(loc("#points")).to_have_count(0)
        expect(loc(".actions .primary")).to_be_disabled()
        expect(loc("#in-age")).to_have_attribute("aria-invalid","true")
    loc("#in-age").fill("63")
    click('[name="in-sex"][value="0"]')
    loc("#in-cp").select_option("4")
    loc("#in-trestbps").fill("150")
    click(".actions .primary")
    loc("#in-chol").fill("281")
    click('[name="in-fbs"][value="1"]')
    loc("#in-restecg").select_option("2")
    click('[name="in-ca"][value="2"]')
    loc("#in-thal").select_option("7")
    for w in [320, 390, 768, 920, 1024, 1366]:
        resize(w)
        if w == 390:
            shot("mobile-tests")
    click(".actions .primary")
    loc("#in-thalach").fill("117")
    click('[name="in-exang"][value="1"]')
    loc("#in-oldpeak").fill("0.25")
    expect(loc("#review")).to_be_disabled()
    loc("#in-oldpeak").fill("2.1")
    loc("#in-slope").select_option("3")
    expect(loc("#points")).not_to_have_text("46.1")
    expect(loc("#score")).to_contain_text("Edited")
    click("#review")
    expected = ["63 years", "Female", "Asymptomatic", "150 mm Hg", "281 mg/dL", "Yes",
                "Probable or definite LV hypertrophy", "117 bpm", "Yes", "2.1",
                "Downsloping", "2", "Reversible defect"]
    assert [s.strip() for s in loc(".detail tbody tr td:first-of-type").all_text_contents()] == expected
    for w in [390,320,768,1366]:
        resize(w)
    click("#done")
    click(".actions .link")
    expect(loc("#in-chol")).to_have_value("281")
    click(".steps [data-step='0']")
    expect(loc("#in-age")).to_have_value("63")
    click("#reset")
    expect(loc("#points")).to_have_text("46.1")
    for w in [320,390,768,920,1024,1366]:
        resize(w)
        if w == 390:
            shot("mobile")
            click("#jump-score")
            expect(loc("#details")).to_be_in_viewport()
    click('[data-page="1"]')
    expect(loc(".roc polyline")).to_have_count(3)
    expect(loc(".scores tbody tr")).to_have_count(3)
    expect(loc(".scores")).to_contain_text("90.2%")
    for k, counts in {"lr":[27,6,2,26], "rf":[28,5,2,26], "svm":[29,4,2,26]}.items():
        loc("#matrix-model").select_option(k)
        assert [int(re.match(r"\d+",x).group()) for x in loc("#matrix tbody td").all_text_contents()] == counts
    click('[data-metric="cv"]')
    expect(loc(".scores")).to_contain_text("0.906")
    expect(loc(".scores td span")).to_have_count(15)
    click("summary")
    for w in [320,390,768,920,1024,1366]:
        resize(w)
    click('[data-metric="test"]')
    expect(loc(".scores")).to_contain_text("86.9%")
    click('[data-page="2"]')
    click("summary")
    expect(loc(".dictionary b")).to_have_count(13)
    for w in [320,390,768,920,1024,1366]:
        resize(w)
    click('[data-page="0"]')
    expect(loc("#points")).to_have_text("46.1")
    assert not events, events
    print(f"PASS {name} | offline restrictions | 9 example/model scores | 13 edits | validation | explanations | reset | navigation | CV | ROC | matrices | field guide | responsive widths | no external requests or page errors")
    context.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("HEARTWISE_BROWSER"), headless=True)
        print("Chromium",browser.version)
        check_entry(browser,PORTABLE)
        if not os.environ.get("HEARTWISE_HTML_ONLY"):
            check_entry(browser,LOCAL)
        browser.close()
