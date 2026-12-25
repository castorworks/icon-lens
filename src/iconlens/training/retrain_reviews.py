"""Train an isolated IconLens candidate and compare both weight sets on one snapshot."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from PIL import Image

from iconlens.core.paths import CATALOG, EXPERIMENTS, ROOT
from iconlens.data.export_reviews import export
from iconlens.data.review_split import write_json
from iconlens.detection.detect_screen import ScreenDetector, iou
from iconlens.training.setup_training import KIT_FORMAT
from iconlens.versions.model_versions import default_paths

DETECTOR = "icon-detector.pt"
FEATURES = "icon-features.pt"


def match(truth, predicted):
    free = set(range(len(truth)))
    matched = []
    for icon in sorted(predicted, key=lambda d: -d["confidence"]):
        overlap, idx = max(
            ((iou(icon["bbox"], truth[i]["bbox"]), i) for i in free), default=(0, None)
        )
        if overlap < 0.5:
            matched.append({"state": "extra", "icon": icon})
            continue
        free.remove(idx)
        target = truth[idx]
        x, y, u, v = target["bbox"]
        cx, cy = icon["center"]
        state = (
            "unlabeled"
            if target["name"] == "unknown"
            else ("correct" if icon["name"] == target["name"] else "wrong")
        )
        matched.append(
            {
                "state": state,
                "icon": icon,
                "truth": target,
                "error": ((cx - (x + u) / 2) ** 2 + (cy - (y + v) / 2) ** 2) ** 0.5,
            }
        )
    matched.extend({"state": "miss", "truth": truth[i]} for i in sorted(free))
    return matched


def metrics(rows):
    errors = [r["error"] for r in rows if "error" in r]
    tp = len(errors)
    correct = sum(r["state"] == "correct" for r in rows)
    missed = sum(r["state"] == "miss" for r in rows)
    extra = sum(r["state"] == "extra" for r in rows)
    known = sum("truth" in r and r["truth"]["name"] != "unknown" for r in rows)
    named = sum(r["state"] in ("correct", "wrong") for r in rows)

    def ratio(a, b):
        return round(a / b, 6) if b else None

    return {
        "targets": tp + missed,
        "matched": tp,
        "correct": correct,
        "missed": missed,
        "extra": extra,
        "precision": ratio(tp, tp + extra),
        "recall": ratio(tp, tp + missed),
        "accuracy": ratio(correct, named),
        "overall": ratio(correct, known),
        "center": ratio(sum(errors), tp),
    }


def compare_models(folder, baseline, candidate, progress, loader=ScreenDetector):
    test = sorted((folder / "snapshot/test").glob("*/annotations.json"))
    if not test:
        return None
    report = {"screens": []}
    for label, weights in (("old", baseline), ("new", candidate)):
        detector = loader(weights[0], features=weights[1])
        total = []
        for idx, path in enumerate(test):
            record = json.loads(path.read_text(encoding="utf8"))
            key = path.parent.name
            with Image.open(path.parent / "screen.png") as img:
                prediction = detector.predict(img.convert("RGB"))
            items = match(record["icons"], prediction["icons"])
            total.extend(items)
            if label == "old":
                report["screens"].append(
                    {"id": key, "filename": record.get("filename", key)}
                )
            report["screens"][idx][label] = metrics(items)
            write_json(folder / "results" / key / f"{label}.json", items)
            progress(
                86 + (7 if label == "new" else 0) + int(6 * (idx + 1) / len(test)),
                f"评测{'新' if label == 'new' else '原'}模型 {idx + 1}/{len(test)}",
            )
        report[label] = metrics(total)
        del detector
    write_json(folder / "report.json", report)
    return report


def run_job(folder, config):
    state = json.loads((folder / "status.json").read_text(encoding="utf8"))

    def progress(percent, stage, status="running"):
        state.update(progress=percent, stage=stage, status=status, updated=time.time())
        write_json(folder / "status.json", state)
        print(stage, flush=True)

    def run(script, *args, callback=None):
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/run.py"),
            script,
            *map(str, args),
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            errors="replace",
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        with proc:
            for line in proc.stdout:
                print(line.rstrip(), flush=True)
                if callback:
                    callback(line)
        if proc.returncode:
            raise RuntimeError(f"{script} 执行失败，退出码 {proc.returncode}")

    try:
        epochs = config.get("epochs", 2)
        old = [Path(config[k]) for k in ("detector", "features")]
        out = folder / "weights"
        out.mkdir(exist_ok=True)
        mode = config["mode"]
        kit = json.loads(CATALOG.read_bytes()).get("format") == KIT_FORMAT
        has_names = any(
            icon["name"] != "unknown"
            for p in (folder / "snapshot/train").glob("*/annotations.json")
            for icon in json.loads(p.read_text(encoding="utf8"))["icons"]
        )
        if mode == "features" and not has_names:
            raise ValueError("训练集中没有已命名的图标")
        if mode != "detector" and has_names:
            progress(4, "微调图标特征模型")

            def on_feature(line):
                if m := re.match(r"epoch (\d+) loss", line):
                    progress(4 + int(m[1]) * 28 // epochs, f"特征训练 {m[1]}/{epochs}")

            run(
                "adapt_features" if kit else "train_features",
                "--epochs",
                epochs,
                "--init",
                old[1],
                "--reviewed",
                folder / "snapshot/train",
                "--output",
                out / (FEATURES if kit else "base.pt"),
                callback=on_feature,
            )
            if not kit:
                progress(33, "构建深浅色图标索引")
                run(
                    "expand_features",
                    "--source",
                    out / "base.pt",
                    "--output",
                    out / FEATURES,
                )
        else:
            shutil.copyfile(old[1], out / FEATURES)
        if mode != "features":
            progress(47, "生成训练图块和 YOLO 标注")
            mixed = folder / "mixed"
            export(
                folder / "snapshot/train",
                mixed,
                ROOT / "datasets/ui",
                5,
                config.get("replay"),
            )
            progress(49, "微调 YOLO 定位模型")

            def on_detector(line):
                m = re.search(r"(\d+)/(\d+)\s+[\d.]+G.*?([0-9]+)%", line)
                if m:
                    p = 49 + int(35 * (int(m[1]) - 1 + int(m[3]) / 100) / epochs)
                    if p > state["progress"]:
                        progress(p, f"YOLO 训练 {m[1]}/{epochs} 轮 · {m[3]}%")

            run(
                "train_detector",
                "--epochs",
                epochs,
                "--weights",
                old[0],
                "--data",
                mixed / "data.yaml",
                "--output",
                out / DETECTOR,
                callback=on_detector,
            )
        else:
            shutil.copyfile(old[0], out / DETECTOR)
        if kit:
            for name in ("index.npz", "ranking.json"):
                shutil.copyfile(CATALOG.parent / name, out / name)
        progress(86, "在同一批测试截图上比较新旧模型")
        report = compare_models(folder, old, [out / DETECTOR, out / FEATURES], progress)
        progress(
            100, "训练与评测完成" if report else "训练完成，暂无独立测试截图", "done"
        )
    except Exception as exc:
        traceback.print_exc()
        progress(state["progress"], str(exc)[:240], "failed")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only", choices=("features", "detector", "both"), default="both"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "models/candidate")
    parser.add_argument("--job", type=Path)
    args = parser.parse_args()
    if args.job:
        run_job(
            args.job, json.loads((args.job / "config.json").read_text(encoding="utf8"))
        )
    else:
        from iconlens.api.training_api import read, run_training

        dest = args.out.resolve()
        if (
            dest in {(ROOT / "models").resolve(), (ROOT / "models/stock").resolve()}
            or dest.is_relative_to((ROOT / "models/releases").resolve())
            or dest.is_relative_to(EXPERIMENTS.resolve())
        ):
            parser.error(
                "Choose an export directory outside the managed model versions"
            )
        state = run_training(
            EXPERIMENTS, ROOT / "datasets/reviewed", args.only, default_paths()
        )
        folder = EXPERIMENTS / state["id"]
        while state["status"] == "running":
            print(state["stage"], flush=True)
            time.sleep(3)
            state = read(folder / "status.json")
        if state["status"] != "done":
            raise SystemExit(f"{state['stage']} ({folder / 'train.log'})")
        dest.mkdir(parents=True, exist_ok=True)
        for name in (DETECTOR, FEATURES, "index.npz", "ranking.json"):
            source = folder / "weights" / name
            if source.is_file():
                shutil.copyfile(source, dest / name)
        print("Candidate models", dest, "report", folder)
