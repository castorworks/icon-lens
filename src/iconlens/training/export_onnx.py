"""Export a trusted IconLens model directory for CPU inference."""

import argparse
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch

from iconlens.core.paths import MODELS, STOCK_DIR
from iconlens.recognition.icon_features import Encoder
from iconlens.recognition.recognize import Gallery


def export(source, out):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS / "config"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import YOLO

    if out.exists():
        raise FileExistsError(out)
    data = torch.load(
        source / "icon-features.pt", map_location="cpu", weights_only=True
    )
    if Gallery(source / "index.npz").names.tolist() != data["names"]:
        raise ValueError("Feature and shape indices disagree")
    encoder = Encoder()
    encoder.load_state_dict(data["model"])
    detector = YOLO(source / "icon-detector.pt").model.cpu().float().eval()
    detector.fuse(verbose=False)
    head = detector.model[-1]
    if head.nc != 1:
        raise ValueError("Expected a single-class icon detector")
    head.export, head.format = True, "onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp, torch.no_grad():
        root = Path(temp)
        for name, net, shape in (
            ("detector", detector, (2, 3, 320, 320)),
            ("encoder", encoder.eval(), (2, 1, 32, 32)),
        ):
            x = torch.zeros(shape)
            net(x)
            path = root / f"{name}.onnx"
            torch.onnx.export(
                net,
                x,
                path,
                opset_version=17,
                dynamo=False,
                input_names=["images"],
                output_names=["output"],
                dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
            )
            onnx.checker.check_model(str(path))
        labels = data["labels"].numpy()
        ids, counts = np.unique(labels, return_counts=True)
        if not np.array_equal(ids, np.arange(len(data["names"]))):
            raise ValueError("Missing reference labels")
        np.savez(
            root / "features.npz",
            names=data["names"],
            counts=counts,
            refs=data["features"].numpy()[np.argsort(labels, kind="stable")],
        )
        shutil.copyfile(source / "index.npz", root / "index.npz")
        if (source / "ranking.json").is_file():
            shutil.copyfile(source / "ranking.json", root / "ranking.json")
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=STOCK_DIR)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.out)
