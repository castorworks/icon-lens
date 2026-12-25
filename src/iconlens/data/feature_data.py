"""Prepare aligned multi-renderer views for supervised contrastive training."""

import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from iconlens.core.paths import CATALOG, ICON_ASSETS, ROOT
from iconlens.recognition.alignment import aligned
from iconlens.recognition.recognize import reference_mask

DATA = ROOT / "datasets/features"
CHROME = os.getenv("CHROME", "C:/Program Files/Google/Chrome/Application/chrome.exe")
TRAIN_SIZES = (12, 14, 16, 18, 20, 24, 28)
TEST_SIZES = (15, 19, 23)


def browser_views(
    page, rows, style, size, folder, colors=(255, 0), *, assets=ICON_ASSETS
):
    cols = 52
    side = max(40, size * 2 + 8)
    height = (len(rows) + cols - 1) // cols * side
    sheet = folder / "grid.html"
    font = assets / f"webfonts/fa-{style}-{'900' if style == 'solid' else '400'}.woff2"
    sheet.write_text(
        f"""<!doctype html><style>@font-face{{font-family:uiicons;src:url('{font.as_uri()}')}}
    body{{margin:0;display:grid;grid-template-columns:repeat({cols},{side}px);color:rgb({colors[0]} {colors[0]} {colors[0]});background:rgb({colors[1]} {colors[1]} {colors[1]})}}
    i{{font:normal {size}px/{side}px uiicons;text-align:center}}</style>"""
        + "".join(f"<i>&#x{r['unicode']};</i>" for r in rows),
        encoding="utf8",
    )
    page.set_viewport_size({"width": side * cols, "height": height})
    page.goto(sheet.as_uri())
    page.evaluate("document.fonts.ready")
    if not page.evaluate("document.fonts.check('16px uiicons')"):
        raise RuntimeError("Font load failed")
    a = np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("L"))
    if colors != (255, 0):
        a = np.clip(
            np.abs(a.astype(float) - colors[1]) * 255 / abs(colors[0] - colors[1]),
            0,
            255,
        ).astype(np.uint8)
    return [
        a[
            i // cols * side : (i // cols + 1) * side,
            i % cols * side : (i % cols + 1) * side,
        ]
        for i in range(len(rows))
    ]


def build():
    from playwright.sync_api import sync_playwright

    DATA.mkdir(exist_ok=True, parents=True)
    rows = sorted(
        json.loads(CATALOG.read_text(encoding="utf8"))["icons"], key=lambda r: r["name"]
    )
    rng = np.random.default_rng(316)
    views = []
    for i, row in enumerate(rows):
        a = np.asarray(reference_mask(row, 64))
        variants = [aligned(a)]
        for lo, hi in [(12, 18), (19, 26), (27, 42)]:
            n = int(rng.integers(lo, hi))
            variants.append(
                aligned(cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA))
            )
        views.append(variants)
        if (i + 1) % 5000 == 0:
            print("svg", i + 1, flush=True)
    np.savez(
        DATA / "svg.npz",
        x=np.array(views),
        names=[r["name"] for r in rows],
        styles=[r["style"] for r in rows],
    )
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page()
        for style in ("solid", "regular"):
            ids = [i for i, r in enumerate(rows) if r["style"] == style]
            subset = [rows[i] for i in ids]
            for size in TRAIN_SIZES + TEST_SIZES:
                masks = browser_views(page, subset, style, size, Path(tmp))
                if size in TRAIN_SIZES:
                    np.savez(
                        DATA / f"{style}{size}.npz",
                        ids=ids,
                        x=np.stack([aligned(a) for a in masks]),
                    )
                else:
                    np.savez_compressed(
                        DATA / f"test-{style}{size}.npz", ids=ids, x=np.stack(masks)
                    )
                print(style, size, len(masks), flush=True)
        browser.close()


if __name__ == "__main__":
    build()
