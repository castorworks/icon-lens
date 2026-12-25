"""Compare local ONNX bundles on identical screen fixtures, using CPU inference."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image

from iconlens import IconLens
from iconlens.data.screen_fixtures import SCREENS
from iconlens.evaluation.evaluate_screens import compare, summarize


def evaluate(path, files):
    if not files:
        raise ValueError(f"No screenshots found under {SCREENS}")
    model = IconLens(path, device="cpu")
    reports = {}
    model.predict(files[0])
    for f in files:
        with Image.open(f) as source:
            img = source.convert("RGB")
        times = []
        for _ in range(3):
            start = perf_counter()
            icons = model.predict(img)["icons"]
            times.append(round((perf_counter() - start) * 1000, 2))
        truth = json.loads(f.with_suffix(".json").read_bytes())
        result = compare(truth, icons)
        result["ms"] = times
        result["boxes"] = [icon["bbox"] for icon in icons]
        reports[f.relative_to(SCREENS).as_posix()] = result
    groups = {}
    for tag in ["all", "heldout", "other"]:
        subset = [
            v
            for k, v in reports.items()
            if tag == "all" or k.startswith("heldout/") == (tag == "heldout")
        ]
        if not subset:
            continue
        stats = summarize(subset)
        stats["mean_ms"] = round(sum(median(r["ms"]) for r in subset) / len(subset), 2)
        groups[tag] = stats
    print(path, groups, flush=True)
    return {"summary": groups, "screens": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("bundles", type=Path, nargs="+")
    args = parser.parse_args()
    files = sorted(SCREENS.glob("*.png")) + sorted((SCREENS / "heldout").glob("*.png"))
    result = {str(p): evaluate(p, files) for p in args.bundles}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
    )
