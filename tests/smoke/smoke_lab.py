"""Browser integration test. Use two simulated desktop frames and an isolated GPU job."""

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

from PIL import Image
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from iconlens.api.studio_server import create_app
from iconlens.api.training_api import run_training
from iconlens.core.paths import ROOT
from iconlens.data.feature_data import CHROME


def smoke():
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    out = ROOT / "outputs/smoke/lab"
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        folder = Path(tmp)
        paths = iter(
            [
                ROOT / "datasets/screens/phone.png",
                ROOT / "datasets/screens/phone-dark.png",
            ]
        )

        def capture():
            return Image.open(next(paths))

        app = create_app(folder / "reviews", capture=capture)
        server = make_server("127.0.0.1", 0, app, threaded=True)
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            browser = pw.chromium.launch(executable_path=CHROME)
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("dialog", lambda dialog: dialog.accept())
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.screenshot(path=out / "home.png")
            page.locator("#capture").click()
            page.locator("#cancelCapture").click()
            page.wait_for_timeout(1150)
            for n in ["训练集", "测试集"]:
                page.locator("#capture").click()
                page.locator("#status").filter(has_text="请检查").wait_for(
                    timeout=60000
                )
                page.locator("#save").click()
                page.locator("#status").filter(has_text=n).wait_for(timeout=15000)
            page.locator("#labOpen").click()
            page.locator("#trainCount").filter(has_text="训练 1").wait_for()
            page.locator("#testCount").filter(has_text="测试 1").wait_for()
            page.locator("#trainMode").select_option("detector")
            with patch(
                "iconlens.api.training_api.run_training",
                side_effect=lambda *args: run_training(*args, demo=True),
            ):
                page.locator("#trainNow").click()
                page.locator("#runDetail").wait_for()
            page.reload()
            page.locator("#labOpen").click()
            failed = page.locator("#labMessage").filter(has_text="任务未完成")
            page.locator("#comparison").or_(failed).first.wait_for(timeout=180000)
            log = next((folder / "experiments").glob("*/train.log")).read_text(
                encoding="utf8", errors="replace"
            )
            if failed.is_visible():
                raise AssertionError(log[-3000:])
            for line in log.splitlines():
                if "AMP:" in line or "AMP checks" in line:
                    print(line)
            page.locator("#oldCanvas").wait_for()
            page.screenshot(path=out / "compare.png")
            page.locator("#compareZoom").click()
            assert page.locator("#oldView").evaluate(
                "el=>el.classList.contains('zoomed')"
            )
            page.locator("#labClose").click()
            page.locator("#sample").click()
            page.locator("#status").filter(has_text="已载入").wait_for()
            page.locator("#labOpen").click()
            page.locator("#previewRun").click()
            page.locator("#comparisonTitle").filter(has_text="当前截图").wait_for(
                timeout=30000
            )
            page.locator("#backToReport").click()
            page.locator("#metrics").wait_for()
            report = json.loads(
                next((folder / "experiments").glob("*/report.json")).read_text(
                    encoding="utf8"
                )
            )
            print("PASS", report["old"], report["new"])
            assert not errors, errors
            browser.close()
        finally:
            server.shutdown()


if __name__ == "__main__":
    smoke()
