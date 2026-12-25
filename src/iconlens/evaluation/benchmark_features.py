"""Paired comparison on browser glyphs rendered at unseen sizes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from iconlens.core.paths import CATALOG, ROOT
from iconlens.core.paths import FEATURES as WEIGHTS
from iconlens.data.feature_data import CHROME, DATA, TEST_SIZES, browser_views
from iconlens.detection.detect_screen import crop_features
from iconlens.recognition.recognize import Gallery


def fresh_views():
    from playwright.sync_api import sync_playwright

    rows = sorted(
        json.loads(CATALOG.read_text(encoding="utf8"))["icons"], key=lambda r: r["name"]
    )
    with sync_playwright() as pw, TemporaryDirectory() as folder:
        browser = pw.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page()
        for style in ("solid", "regular"):
            ids = [i for i, row in enumerate(rows) if row["style"] == style]
            subset = [rows[i] for i in ids]
            for size, colors in [
                (13, (45, 234)),
                (17, (210, 58)),
                (21, (45, 234)),
                (25, (210, 58)),
            ]:
                masks = browser_views(page, subset, style, size, Path(folder), colors)
                np.savez_compressed(
                    DATA / f"test-{style}{size}.npz", ids=ids, x=np.stack(masks)
                )
        browser.close()


def run(weights, fresh=False, *, out=None):
    if fresh:
        fresh_views()
    weights = Path(weights)
    if weights.is_dir():
        from iconlens.detection.onnx_cpu import OnnxFeatures

        gallery = Gallery(weights / "index.npz")
        stock = Gallery()
        if not (
            np.array_equal(gallery.names, stock.names)
            and np.array_equal(gallery.styles, stock.styles)
            and np.array_equal(gallery.starts, stock.starts)
        ):
            raise ValueError(
                "Glyph fixtures require the stock catalog. Use compare_onnx for unified models."
            )
        model = OnnxFeatures(gallery, weights, "cpu")
    else:
        from iconlens.recognition.icon_features import FeatureIndex

        gallery = Gallery()
        model = FeatureIndex(gallery, weights)
    # Select difficult pairs using only the pre-existing gallery before viewing results.
    labels = np.repeat(np.arange(len(gallery.names)), gallery.ends - gallery.starts)
    report = {}
    errors = []
    for style in ("regular", "solid"):
        for size in (13, 17, 21, 25) if fresh else TEST_SIZES:
            with np.load(DATA / f"test-{style}{size}.npz") as f:
                ids = f["ids"]
                masks = f["x"]
            reference = gallery.vectors[ids]
            similarity = reference @ reference.T
            np.fill_diagonal(similarity, 0)
            hard = np.argsort(-similarity.max(axis=1), kind="stable")[:400]
            indices = np.unique(
                np.r_[
                    hard,
                    np.random.default_rng(506).choice(len(ids), 400, replace=False),
                ]
            )
            results = []
            for start in range(0, len(indices), 48):
                subset = indices[start : start + 48]
                shapes = []
                for mask in masks[subset]:
                    img = Image.fromarray(mask).convert("RGB")
                    vecs, _ = crop_features(img, (0, 0, img.width, img.height))
                    shapes.append(vecs)
                traditional = np.maximum.reduceat(
                    gallery.scores(np.concatenate(shapes)),
                    np.cumsum([0] + [len(s) for s in shapes[:-1]]),
                    axis=0,
                )
                neural = model.scores(masks[subset])
                combined = 0.25 * traditional + 0.75 * neural
                for i, k in enumerate(subset):
                    expected = labels[ids[k]]
                    guesses = [
                        int(mat[i].argmax()) for mat in (traditional, neural, combined)
                    ]
                    results.append(
                        [k in hard, *[guess == expected for guess in guesses]]
                    )
                    if guesses[0] != guesses[2]:
                        errors.append(
                            [
                                style,
                                size,
                                str(gallery.names[expected]),
                                *[str(gallery.names[g]) for g in guesses],
                            ]
                        )
            report[f"{style}-{size}"] = np.array(results, dtype=int)
            print(
                style,
                size,
                np.mean(report[f"{style}-{size}"][:, 1:], axis=0),
                flush=True,
            )
    all_rows = np.concatenate(list(report.values()))

    def summarize(rows):
        return {
            "total": len(rows),
            **dict(
                zip(
                    ["original", "encoder", "combined"],
                    rows[:, 1:].sum(axis=0).tolist(),
                )
            ),
        }

    metrics = {
        "all": summarize(all_rows),
        "hard": summarize(all_rows[all_rows[:, 0] == 1]),
        "groups": {k: summarize(v) for k, v in report.items()},
    }
    print(metrics)
    out = out or ROOT / ("outputs/independent" if fresh else "outputs/features")
    out.mkdir(parents=True, exist_ok=True)
    (out / "test.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    (out / "differences.json").write_text(json.dumps(errors, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=WEIGHTS)
    p.add_argument("--out", type=Path)
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args()
    run(args.weights, args.fresh, out=args.out)
