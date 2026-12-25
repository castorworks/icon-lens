"""Add browser-rendered webfont references to an existing unified release without retraining."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from playwright.sync_api import sync_playwright

from iconlens.core.paths import ICON_ASSETS
from iconlens.data.feature_data import CHROME, TRAIN_SIZES, aligned, browser_views
from iconlens.recognition.icon_features import Encoder, normalize

COLORS = ((255, 0), (110, 255), (170, 32))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def enhance(source, output, assets):
    if output.exists():
        raise FileExistsError(output)
    data = source / "data"
    bundle = source / "onnx"
    checkpoint = torch.load(
        data / "icon-features.pt", map_location="cpu", weights_only=True
    )
    if checkpoint.get("themes"):
        raise ValueError("Already expanded")
    rows = json.loads((data / "catalog.json").read_bytes())["icons"]
    lookup = {n: i for i, n in enumerate(checkpoint["names"])}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Encoder().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    vectors = [checkpoint["features"]]
    labels = [checkpoint["labels"]]
    counts = {}
    with sync_playwright() as pw, TemporaryDirectory() as temp:
        browser = pw.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page()
        for style in ("solid", "regular"):
            subset = [
                r for r in rows if r["library"] == "fa" and r["style"] == "fa-" + style
            ]
            if not subset:
                raise ValueError(style)
            ids = torch.tensor([lookup[r["name"]] for r in subset])
            for colors in COLORS:
                for size in TRAIN_SIZES:
                    views = browser_views(
                        page,
                        subset,
                        style,
                        size,
                        Path(temp),
                        colors,
                        assets=assets.resolve(),
                    )
                    x = torch.from_numpy(np.stack([aligned(m) for m in views])).to(
                        device
                    )
                    features = torch.cat(
                        [
                            model(normalize(b[:, None])).half().cpu()
                            for b in x.split(512)
                        ]
                    )
                    if len(features) != len(ids) or not torch.isfinite(features).all():
                        raise ValueError((style, colors, size))
                    vectors.append(features)
                    labels.append(ids)
                counts[f"{style}-{colors[0]}-{colors[1]}"] = len(ids) * len(TRAIN_SIZES)
                print(style, colors, len(ids) * len(TRAIN_SIZES), flush=True)
        browser.close()
    checkpoint.update(
        features=torch.cat(vectors), labels=torch.cat(labels), themes=list(COLORS)
    )
    y = checkpoint["labels"].numpy()
    ids, totals = np.unique(y, return_counts=True)
    if not np.array_equal(ids, np.arange(len(lookup))):
        raise ValueError("missing reference labels")
    order = np.argsort(y, kind="stable")
    refs = checkpoint["features"].numpy()[order]
    with np.load(bundle / "features.npz") as old:
        if not np.array_equal(checkpoint["names"], old["names"]) or not np.array_equal(
            refs[order < len(vectors[0])], old["refs"]
        ):
            raise ValueError("Original ONNX and PyTorch features differ")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        hashes = {}
        for folder, files in (
            (
                "data",
                [
                    "index.npz",
                    "icon-detector.pt",
                    "catalog.json",
                    "dictionary.json",
                    "summary.json",
                ],
            ),
            ("onnx", ["index.npz", "detector.onnx", "encoder.onnx"]),
        ):
            (stage / folder).mkdir()
            for name in files:
                path = Path(folder) / name
                shutil.copyfile(source / path, stage / path)
                hashes[str(path)] = digest(source / path)
                if hashes[str(path)] != digest(stage / path):
                    raise ValueError(path)
        torch.save(checkpoint, stage / "data/icon-features.pt")
        np.savez(
            stage / "onnx/features.npz",
            names=checkpoint["names"],
            counts=totals,
            refs=refs,
        )
        summary = {
            "source": str(source),
            "original": len(vectors[0]),
            "added": counts,
            "total": len(y),
            "sizes": TRAIN_SIZES,
            "unchanged_sha256": hashes,
        }
        (stage / "enhancement.json").write_text(
            json.dumps(summary, indent=2), encoding="utf8"
        )
        stage.rename(output)
    print("ready", len(y))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path, default=ICON_ASSETS)
    args = parser.parse_args()
    enhance(args.source, args.output, args.assets)
