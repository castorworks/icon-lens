"""Exercise the leaderboard with real weights, without changing the user's default."""

import json
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from iconlens.core.paths import EXPERIMENTS, ROOT
from iconlens.data.feature_data import CHROME

from .smoke_versions import studio


def smoke():
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    experiment = next(EXPERIMENTS.glob("demo-*/report.json")).parent
    output = ROOT / "outputs/smoke/ranking"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        folder = Path(tmp)
        dest = folder / "experiments" / experiment.name
        for directory in ("weights", "results", "snapshot/test"):
            shutil.copytree(experiment / directory, dest / directory)
        for filename in ("status.json", "report.json", "snapshot/manifest.json"):
            shutil.copy2(experiment / filename, dest / filename)
        browser = pw.chromium.launch(executable_path=CHROME)
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        with studio(folder) as url:
            page.goto(url)
            page.locator("#labOpen").click()
            page.locator("#activate").click()
            page.locator("#versionStatus").filter(has_text="重启后").wait_for()
            with page.expect_response(
                lambda r: (
                    r.url.endswith("/api/leaderboard") and r.request.method == "POST"
                )
            ) as start:
                page.locator("#rankStart").click()
            assert start.value.status == 202
            page.reload()
            page.locator("#labOpen").click()
            page.locator("#rankRows tr").first.wait_for(timeout=90000)
            assert page.locator("#rankRows tr").count() == 2
            page.screenshot(path=output / "recommended.png")
            with page.expect_download() as dl:
                page.locator("#rankExport").click()
            result = json.loads(dl.value.path().read_text(encoding="utf8"))
            assert (
                result["active"] == experiment.name and result["recommended"] == "stock"
            ), result
            assert result["dataset"]["source"] == "demo"
            assert (
                result["by_image"]["stock"][0]["id"]
                == result["by_image"][experiment.name][0]["id"]
            )
            with page.expect_response(
                lambda r: r.url.endswith("/api/models/activate")
            ) as chosen:
                page.locator("#rankApply").click()
            assert chosen.value.json()["active"] == "stock"
            page.locator("#rankApply").filter(has_text="已是默认模型").wait_for()
            page.locator("#rollback").click()
            page.locator("#versionStatus").filter(has_text="已回滚").wait_for()
            assert (
                page.request.get(url + "api/training").json()["versions"]["active"]
                == experiment.name
            )
            assert not errors, errors
            print("PASS", result["rows"])
        browser.close()


if __name__ == "__main__":
    smoke()
