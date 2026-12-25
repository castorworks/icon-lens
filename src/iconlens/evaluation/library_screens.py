"""Stress-test detection and exact names on fresh layouts with known library glyphs."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from iconlens import IconLens
from iconlens.evaluation.evaluate_screens import compare, summarize
from iconlens.recognition.recognize import reference_mask


def fixtures(catalog, seed=7051):
    pools = defaultdict(list)
    for row in json.loads(catalog.read_bytes())["icons"]:
        pools[row["library"]].append(row)
    rng = random.Random(seed)
    font = ImageFont.truetype("arial.ttf", 14)
    for j, (library, rows) in enumerate(sorted(pools.items())):
        bg, fg = ("#222832", "#c3c6cf") if j % 2 else ("#fafafa", "#475667")
        img = Image.new("RGB", (640, 360), bg)
        draw = ImageDraw.Draw(img)
        labels = []
        for i, row in enumerate(rng.sample(rows, 20)):
            side = (17, 21, 27, 35, 43)[(i + j) % 5]
            mask = reference_mask(row, 96).resize(
                (side, side), Image.Resampling.LANCZOS
            )
            x, y = 34 + (i % 5) * 128 - side // 2, 45 + (i // 5) * 90 - side // 2
            img.paste(fg, (x, y, x + side, y + side), mask)
            draw.text(
                (x + side + 7, y + side // 2),
                rng.choice(["My", "Edit", "File", "View", "12:26"]),
                font=font,
                fill=fg,
                anchor="lm",
            )
            a, b, c, d = mask.point(lambda v: 255 if v > 18 else 0).getbbox()
            labels.append(
                {
                    "name": row["name"],
                    "bbox": [x + a, y + b, x + c, y + d],
                    "id": row["id"],
                }
            )
        yield library, img, labels


def run(catalog, paths, seed):
    cases = list(fixtures(catalog, seed))
    reports = {}
    for path in paths:
        model = IconLens(path, device="cpu")
        screens = {}
        for lib, img, truth in cases:
            result = model.predict(img)
            screens[lib] = compare(truth, result["icons"])
        metrics = summarize(list(screens.values()))
        print(path, metrics, flush=True)
        reports[str(path)] = {"seed": seed, "summary": metrics, "screens": screens}
        del model
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalog", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("bundles", nargs="+", type=Path)
    p.add_argument("--seed", type=int, default=7051)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(run(args.catalog, args.bundles, args.seed), indent=2),
        encoding="utf8",
    )
