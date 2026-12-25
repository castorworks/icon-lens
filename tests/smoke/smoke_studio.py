"""Exercise the local app against real inference with a disposable annotation store."""

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from iconlens.api.studio_server import create_app
from iconlens.core.paths import ROOT
from iconlens.data.export_reviews import export
from iconlens.data.feature_data import CHROME
from iconlens.recognition.recognize import Gallery
from iconlens.training.train_features import reviewed


def smoke():
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    out = ROOT / "outputs/smoke/features"
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        store = Path(tmp) / "reviews"
        server = make_server("127.0.0.1", 0, create_app(store), threaded=True)
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            browser = pw.chromium.launch(executable_path=CHROME)
            page = browser.new_page(viewport={"width": 1320, "height": 880})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("dialog", lambda d: d.accept())
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.screenshot(path=out / "empty.png")
            page.evaluate("""async () => {
                const blob=await (await fetch('/api/example')).blob();
                const dataTransfer=new DataTransfer();
                dataTransfer.items.add(new File([blob],'phone.png',{type:'image/png'}));
                document.querySelector('#viewport').dispatchEvent(new DragEvent('drop',{bubbles:true,dataTransfer}));
            }""")
            page.locator("#fields").wait_for(state="visible", timeout=90000)
            page.wait_for_load_state("networkidle")
            page.screenshot(path=out / "studio.png")
            count = int(page.locator("#count").inner_text())
            assert count > 0
            assert not store.exists()
            page.locator("#add").click()
            box = page.locator("#canvas").bounding_box()
            x, y = box["x"] + 64, box["y"] + 75
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 28, y + 26, steps=4)
            page.mouse.up()
            assert int(page.locator("#count").inner_text()) == count + 1
            page.locator("#name").fill("home")
            page.locator("#name").press("Enter")
            assert page.locator("#label").inner_text() == "house"
            page.locator("#remove").click()
            assert int(page.locator("#count").inner_text()) == count
            page.locator("#undo").click()
            page.locator("#save").click()
            page.locator("#status").filter(has_text="已入库").wait_for(timeout=10000)
            page.locator("#history").click()
            page.locator("#records button").first.click()
            page.locator("#status").filter(has_text="已载入").wait_for(timeout=10000)
            assert int(page.locator("#count").inner_text()) == count + 1
            assert not errors, errors
            page.locator("#rerun").click()
            page.locator("#status").filter(has_text="已重新识别").wait_for(
                timeout=20000
            )
            assert int(page.locator("#count").inner_text()) == count
            page.locator("#undo").click()
            assert int(page.locator("#count").inner_text()) == count + 1
            path = next(store.glob("*/annotations.json"))
            row = json.loads(path.read_text(encoding="utf8"))
            assert row["icons"][-1]["name"] == "house"
            tiles = export(store, Path(tmp) / "mixed", ROOT / "datasets/ui", 1)
            crops = list(reviewed(store, Gallery().names))
            assert len(crops) > 0 and tiles > 0
            print("PASS", len(crops), "crops", tiles, "tiles")
            browser.close()
        finally:
            server.shutdown()


if __name__ == "__main__":
    smoke()
