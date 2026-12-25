"""Disposable Chrome smoke test for background AI review, no external requests."""

import logging
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from iconlens.api import vision_review
from iconlens.api.studio_server import create_app
from iconlens.core.paths import ROOT
from iconlens.data.feature_data import CHROME


def smoke():
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    started = threading.Event()
    finish = threading.Event()

    def provider(groups, rows, **kw):
        started.set()
        finish.wait(20)
        kw["meter"].update(sent=True, input=1234, output=150, cached=198)
        result = {"action": "confirm", "reason": "所选变体一致", "confidence": 0.97}
        if groups[0]["name"] == "trash":
            index = next(i for i, r in enumerate(rows, 1) if r["id"] == "carbon:delete")
            result.update(
                action="move",
                target="delete-left",
                numbers=[index],
                reason="退格键应归入 delete-left",
            )
        return result

    with (
        TemporaryDirectory() as tmp,
        patch.object(vision_review, "request_review", side_effect=provider),
        sync_playwright() as pw,
    ):
        app = create_app(Path(tmp) / "reviewed")
        server = make_server("127.0.0.1", 0, app, threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            browser = pw.chromium.launch(executable_path=CHROME)
            p = browser.new_page(viewport={"width": 1440, "height": 950})
            p.set_default_timeout(45000)
            errors = []
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.goto(f"http://127.0.0.1:{server.server_port}/semantics")
            p.wait_for_selector(".tile")
            for name in ("trash", "delete-left"):
                p.fill("#query", name)
                p.wait_for_selector(f'#name:text-is("{name}")')
                p.locator(f'.entry[data-name="{name}"] input').check()
            p.click("#visionBatch")
            p.check("#visionCorrect")
            p.click("#visionStart")
            assert started.wait(5)
            p.click("#jobPause")
            p.wait_for_selector('#jobState:text-is("暂停中")')
            finish.set()
            p.wait_for_selector('#jobState:text-is("已暂停")')
            p.reload()
            p.click("#jobOpen")
            p.click("#jobResume")
            p.wait_for_selector('#jobState:text-is("已结束")')
            assert p.locator("#jobMetrics strong").all_text_contents() == [
                "2",
                "2",
                "0",
                "1",
                "0",
            ]
            p.click("#editPrice")
            fields = p.locator("#priceForm input")
            fields.nth(0).fill("1")
            fields.nth(2).fill("2")
            p.click("#priceForm button.primary")
            p.wait_for_selector('#jobBill:has-text("估算 CNY")')
            p.locator(".jobLine summary").first.click()
            p.screenshot(path=ROOT / "outputs/vision-jobs-smoke.png")
            p.click("#jobClose")
            p.click("#undo")
            p.click("#submit")
            p.wait_for_selector("#undo:disabled")
            assert not errors, errors
            browser.close()
        finally:
            finish.set()
            server.shutdown()


if __name__ == "__main__":
    smoke()
