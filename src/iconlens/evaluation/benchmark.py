"""Cross-renderer and size-transfer tests. Does not use 32px index images as queries."""

import csv
import json

import numpy as np
from PIL import Image, ImageFont

from iconlens.core.paths import CATALOG, ICON_ASSETS, ROOT
from iconlens.recognition.recognize import (
    Gallery,
    describe_mask,
    foreground,
    reference_mask,
)

OUT = ROOT / "outputs"


def query(row, source, font=None):
    if font is not None:
        raw = font.getmask(chr(int(row["unicode"], 16)), mode="L")
        mask = Image.frombytes("L", raw.size, bytes(raw))
        im = Image.new("RGB", (mask.width + 8, mask.height + 8), "#182134")
        im.paste("#e6edf3", (4, 4, 4 + mask.width, 4 + mask.height), mask)
        return foreground(im)
    return reference_mask(row, source)


def evaluate(gallery, rows, source, errors, font=None):
    count1 = count5 = ties = 0
    for start in range(0, len(rows), 128):
        batch = rows[start : start + 128]
        vectors = np.stack(
            [describe_mask(query(row, source, font))[0] for row in batch]
        )
        logits = gallery.scores(vectors)
        rank = np.argsort(-logits, axis=1, kind="stable")[:, :5]
        for row, ids, scores in zip(batch, rank, logits):
            names = gallery.names[ids].tolist()
            count1 += row["name"] == names[0]
            count5 += row["name"] in names
            ties += int(scores[ids[0]] - scores[ids[1]] < 1e-6)
            if names[0] != row["name"]:
                errors.writerow([source, row["style"], row["name"], *names])
    return {
        "test": source,
        "total": len(rows),
        "top1": count1,
        "top5": count5,
        "ties": ties,
        "top1_pct": round(100 * count1 / len(rows), 2),
        "top5_pct": round(100 * count5 / len(rows), 2),
    }


def run():
    rows = json.loads(CATALOG.read_text(encoding="utf8"))["icons"]
    gallery = Gallery()
    OUT.mkdir(exist_ok=True)
    results = []
    with (OUT / "errors.csv").open("w", newline="", encoding="utf-8-sig") as f:
        errors = csv.writer(f)
        errors.writerow(
            [
                "source",
                "style",
                "expected",
                "first",
                "second",
                "third",
                "fourth",
                "fifth",
            ]
        )
        for style, weight in [("regular", 400), ("solid", 900)]:
            font = ImageFont.truetype(
                str(ICON_ASSETS / f"webfonts/fa-{style}-{weight}.ttf"),
                16,
                layout_engine=ImageFont.Layout.BASIC,
            )
            subset = [row for row in rows if row["style"] == style]
            results.append(evaluate(gallery, subset, f"ttf16-{style}", errors, font))
            print(results[-1], flush=True)
        for size in (16, 48):
            results.append(evaluate(gallery, rows, size, errors))
            print(results[-1], flush=True)
    (OUT / "benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()
