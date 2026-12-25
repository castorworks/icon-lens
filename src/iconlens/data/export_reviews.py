"""Create YOLO tiles and a mixed training manifest from confirmed screenshots."""

import argparse
import json

from PIL import Image

from iconlens.core.paths import ROOT
from iconlens.data.review_split import training_records
from iconlens.detection.detect_screen import TILE, offsets


def export(store, out, synthetic, repeats, replay=None):
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("images", "labels"):
        (out / kind).mkdir(exist_ok=True)
    tiles = []
    for path, row in training_records(store):
        with Image.open(path.parent / "screen.png") as image:
            for y in offsets(image.height):
                for x in offsets(image.width):
                    w, h = min(TILE, image.width - x), min(TILE, image.height - y)
                    lines = []
                    for item in row["icons"]:
                        a, b, r, d = item["bbox"]
                        a, b, r, d = (
                            max(0, a - x),
                            max(0, b - y),
                            min(w, r - x),
                            min(h, d - y),
                        )
                        if r > a and d > b:
                            lines.append(
                                f"0 {(a + r) / 2 / w:.8f} {(b + d) / 2 / h:.8f} {(r - a) / w:.8f} {(d - b) / h:.8f}"
                            )
                    stem = f"{path.parent.name}-{x}-{y}"
                    dest = out / "images" / f"{stem}.png"
                    image.crop((x, y, x + w, y + h)).save(dest)
                    (out / "labels" / f"{stem}.txt").write_text(
                        "\n".join(lines), encoding="ascii"
                    )
                    tiles.append(dest.resolve().as_posix())
    if not tiles:
        raise ValueError("No confirmed screenshots")
    train = sorted(
        p.resolve().as_posix() for p in (synthetic / "images/train").glob("*.png")
    )
    if replay is not None:
        train = train[:replay]
    if not train:
        raise FileNotFoundError("Run scripts/run.py generate_ui first")
    (out / "train.txt").write_text("\n".join(train + tiles * repeats), encoding="utf8")
    config = {
        "path": out.resolve().as_posix(),
        "train": "train.txt",
        "val": (synthetic / "images/val").resolve().as_posix(),
        "names": ["icon"],
    }
    (out / "data.yaml").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(
        len(tiles), "reviewed tiles,", len(train), "synthetic tiles", out / "data.yaml"
    )
    return len(tiles)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    export(
        ROOT / "datasets/reviewed",
        ROOT / "datasets/mixed",
        ROOT / "datasets/ui",
        args.repeats,
    )
