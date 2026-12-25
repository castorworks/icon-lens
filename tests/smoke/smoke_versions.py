"""Browser smoke test using an isolated copy of an existing studio experiment."""

import json
import logging
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from iconlens.api.studio_server import create_app
from iconlens.core.paths import EXPERIMENTS, ROOT
from iconlens.data.feature_data import CHROME


@contextmanager
def studio(folder):
    app = create_app(folder / "reviews")
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def smoke():
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    experiment = next(EXPERIMENTS.glob("demo-*/report.json")).parent
    key = experiment.name
    output = ROOT / "outputs/smoke/versions"
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        folder = Path(tmp)
        dest = folder / "experiments" / key
        for directory in ("weights", "results", "snapshot/test"):
            shutil.copytree(experiment / directory, dest / directory)
        for filename in ("status.json", "report.json"):
            shutil.copy2(experiment / filename, dest / filename)
        browser = pw.chromium.launch(executable_path=CHROME)
        page = browser.new_page(viewport={"width": 1440, "height": 1280})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))

        def click(selector, endpoint):
            with page.expect_response(
                lambda r: r.url.endswith(endpoint), timeout=60000
            ) as pending:
                page.locator(selector).click()
            result = pending.value
            if not result.ok:
                raise AssertionError(result.text())
            return result.json()

        def change(selector, route, expected):
            data = click(selector, "/api/models/" + route)
            assert data["active"] == expected
            page.locator("#versionStatus").filter(has_text="重启后").wait_for()
            return data

        with studio(folder) as url:
            page.goto(url)
            base = click("#sample", "/api/detect")
            assert base["model_version"] == "stock"
            page.locator("#labOpen").click()
            page.locator("#oldCanvas").wait_for()
            assert page.locator("#rollback").is_disabled()
            change("#activate", "activate", key)
            assert page.locator("#activate").is_disabled()
            page.locator("#historyToggle").click()
            page.locator("#eventsPanel summary").click()
            page.screenshot(path=output / "active.png")
            preview = click("#previewRun", "/preview")
            assert (preview["left"], preview["right"]) == ("stock", key)
            page.locator("#labClose").click()
            result = click("#rerun", "/api/detect")
            assert result["model_version"] == key and result["icons"] == preview["new"]
            assert base["icons"] == preview["old"]
            print(
                "Prediction counts",
                len(base["icons"]),
                len(result["icons"]),
                flush=True,
            )
        with studio(folder) as url:
            page.goto(url)
            assert click("#sample", "/api/detect")["model_version"] == key
            page.locator("#labOpen").click()
            page.locator("#oldCanvas").wait_for()
            change("#rollback", "rollback", "stock")
            page.locator("#historyToggle").click()
            change(f'[data-version="{key}"]', "activate", key)
            change('[data-version="stock"]', "activate", "stock")
            change("#rollback", "rollback", key)
            change("#rollback", "rollback", "stock")
            assert page.locator("#rollback").is_disabled()
            assert not errors, errors
            print(
                "PASS",
                json.loads((dest.parent / "default.json").read_text())["revision"],
                "version changes",
            )
        browser.close()


if __name__ == "__main__":
    smoke()
