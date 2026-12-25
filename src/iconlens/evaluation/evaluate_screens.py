"""Evaluate full screenshots by one-to-one IoU pairing after inference."""

import argparse
import json
from math import dist
from pathlib import Path

import numpy as np
from PIL import Image

from iconlens.data.screen_fixtures import SCREENS
from iconlens.detection.detect_screen import OUT, ScreenDetector, iou, save_result


def compare(truth, icons):
    matches = []
    remaining = set(range(len(truth)))
    extras = []
    for icon in sorted(icons, key=lambda item: -item["confidence"]):
        score, idx = max(
            ((iou(icon["bbox"], truth[i]["bbox"]), i) for i in remaining),
            default=(0, None),
        )
        if score < 0.5:
            extras.append(icon)
            continue
        remaining.remove(idx)
        target = truth[idx]
        x, y, u, v = target["bbox"]
        name = target["name"]
        matches.append(
            {
                "expected": name,
                "actual": icon["name"],
                "correct": name == icon["name"],
                "top5": name in icon["top5"],
                "iou": round(score, 4),
                "distance": round(dist(icon["center"], [(x + u) / 2, (y + v) / 2]), 3),
            }
        )
    return {
        "matches": matches,
        "missed": [truth[i] for i in sorted(remaining)],
        "extra": extras,
    }


def summarize(reports):
    pairs = [p for rep in reports for p in rep["matches"]]
    tp = len(pairs)
    total = tp + sum(len(rep["missed"]) for rep in reports)
    predictions = tp + sum(len(rep["extra"]) for rep in reports)
    correct = sum(p["correct"] for p in pairs)
    distances = [p["distance"] for p in pairs]
    return {
        "targets": total,
        "predictions": predictions,
        "matched": tp,
        "named_correct": correct,
        "precision": round(tp / max(1, predictions), 4),
        "recall": round(tp / max(1, total), 4),
        "name_accuracy": round(correct / max(1, tp), 4),
        "top5_accuracy": round(sum(p["top5"] for p in pairs) / max(1, tp), 4),
        "end_to_end_recall": round(correct / max(1, total), 4),
        "mean_center_error_px": round(float(np.mean(distances)), 3) if tp else None,
        "p95_center_error_px": round(float(np.percentile(distances, 95)), 3)
        if tp
        else None,
    }


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--source", type=Path, default=SCREENS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device")
    parser.add_argument("--features", type=Path)
    args = parser.parse_args()
    detector = ScreenDetector(args.weights, args.device, args.features)
    reports = {}
    for path in sorted(args.source.glob("*.png")):
        with Image.open(path) as source:
            image = source.convert("RGB")
        result = detector.predict(image)
        save_result(image, result, args.out, path.stem)
        truth = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        report = compare(truth, result["icons"])
        reports[path.stem] = report
        report["metrics"] = summarize([report])
        print(path.stem, report["metrics"], flush=True)
    if not reports:
        raise FileNotFoundError(args.source)
    summary = summarize(reports.values())
    print("overall", summary)
    (args.out / "evaluation.json").write_text(
        json.dumps({"summary": summary, "screens": reports}, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    run()
