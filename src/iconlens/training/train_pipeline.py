"""Train a detector and encoder from matching PyTorch weights, then export ONNX."""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from iconlens.core.paths import ROOT, STOCK_DIR


def run(folder, base=STOCK_DIR):
    folder = folder.resolve()
    data = folder / "data"
    base = base.resolve()
    detector = base / "icon-detector.pt"
    features = base / "icon-features.pt"

    def stage(name, command, *args):
        line = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/run.py"),
            command,
            *map(str, args),
        ]
        print(datetime.now(), name, subprocess.list2cmdline(line), flush=True)
        with (folder / (name + ".log")).open("a", encoding="utf8") as log:
            subprocess.run(
                line, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        print(datetime.now(), name, "completed", flush=True)

    train_detector = not (data / "icon-detector.pt").is_file()
    train_features = not (data / "icon-features.pt").is_file()
    required = []
    if train_detector:
        required.extend([detector, folder / "ui/full.yaml"])
    if train_features:
        required.extend(
            [features, data / "views.npy", data / "catalog.json", data / "index.npz"]
        )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if train_detector:
        stage(
            "detector-full",
            "train_detector",
            "--data",
            folder / "ui/full.yaml",
            "--weights",
            detector,
            "--epochs",
            10,
            "--batch",
            16,
            "--output",
            data / "icon-detector.pt",
        )
    if train_features:
        stage("features-full", "train_unified", data, "--init", features)
    if not (folder / "onnx").exists():
        stage("export", "export_onnx", "--source", data, "--out", folder / "onnx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--base",
        type=Path,
        default=STOCK_DIR,
        help="Directory containing both initial .pt weights",
    )
    args = parser.parse_args()
    run(args.folder, args.base)
