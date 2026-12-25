"""Add gray-on-light and gray-on-dark browser prototypes without changing training examples."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from playwright.sync_api import sync_playwright

from iconlens.core.paths import CATALOG
from iconlens.data.feature_data import CHROME, TRAIN_SIZES, aligned, browser_views
from iconlens.recognition.icon_features import WEIGHTS, Encoder, normalize


@torch.inference_mode()
def expand(src, dest):
    data = torch.load(src, map_location="cpu", weights_only=True)
    if data.get("themes"):
        raise ValueError("Already expanded")
    gpu = "cuda" if torch.cuda.is_available() else "cpu"
    model = Encoder().to(gpu).eval()
    model.load_state_dict(data["model"])
    rows = json.loads(CATALOG.read_text(encoding="utf8"))["icons"]
    lookup = {n: i for i, n in enumerate(data["names"])}
    features = [data["features"]]
    labels = [data["labels"]]
    data["themes"] = [(110, 255), (170, 32)]
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page()
        for style in ("solid", "regular"):
            subset = [r for r in rows if r["style"] == style]
            indices = torch.tensor([lookup[r["name"]] for r in subset])
            for theme in data["themes"]:
                for size in TRAIN_SIZES:
                    masks = browser_views(page, subset, style, size, Path(tmp), theme)
                    x = torch.from_numpy(np.stack([aligned(a) for a in masks])).to(gpu)
                    features.extend(
                        model(normalize(batch[:, None])).half().cpu()
                        for batch in x.split(512)
                    )
                    labels.append(indices)
                print(style, theme, flush=True)
        browser.close()
    data["features"] = torch.cat(features)
    data["labels"] = torch.cat(labels)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(dest)
    print(data["features"].shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=WEIGHTS.with_name("themes.pt"))
    args = parser.parse_args()
    expand(args.source, args.output)
