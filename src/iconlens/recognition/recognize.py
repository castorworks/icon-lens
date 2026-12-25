"""Build/query a single-icon shape index. All coordinates refer to the supplied crop."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from iconlens.core.paths import CATALOG, INDEX, PNG, ROOT


def foreground(image):
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    filename = getattr(image, "filename", "")
    if alpha.getextrema()[0] < 255 or (
        filename and Path(filename).resolve().is_relative_to(PNG)
    ):
        return alpha
    pixels = np.asarray(rgba, dtype=np.float32)[:, :, :3]
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    delta = np.linalg.norm(pixels - np.median(border, axis=0), axis=2)
    if delta.max() < 5:
        raise ValueError("No visible foreground")
    return Image.fromarray((delta * (255 / delta.max())).clip(0, 255).astype("uint8"))


def describe(image):
    return describe_mask(foreground(image))


def describe_mask(mask):
    cutoff = mask.getextrema()[1] * 0.09
    box = mask.point(lambda x: 255 if x > cutoff else 0).getbbox()
    if box is None:
        raise ValueError("Empty icon")
    icon = mask.crop(box)
    size = tuple(max(1, round(d * 20 / max(icon.size))) for d in icon.size)
    canvas = Image.new("L", (24, 24))
    canvas.paste(
        icon.resize(size, Image.Resampling.BILINEAR), tuple((24 - d) // 2 for d in size)
    )
    vec = np.asarray(
        canvas.filter(ImageFilter.GaussianBlur(0.65)), dtype=np.float32
    ).ravel()
    return vec / np.linalg.norm(vec), box


def reference_mask(row, size):
    # A solid square can occupy the entire canvas. Source alpha is authoritative.
    path = ROOT / row["png"].format(size=size)
    with Image.open(io.BytesIO(path.read_bytes())) as img:
        return img.getchannel("A")


def build(catalog=CATALOG, index=INDEX):
    rows = json.loads(catalog.read_text(encoding="utf8"))["icons"]
    rows.sort(key=lambda row: row["name"])
    vectors = []
    for row in rows:
        mask = reference_mask(row, 32)
        vectors.append(describe_mask(mask)[0])
    names = [r["name"] for r in rows]
    styles = [r["style"] for r in rows]
    np.savez(index, vectors=np.stack(vectors), names=names, styles=styles)
    print(f"{len(vectors)} references, {len(set(names))} names")


class Gallery:
    def __init__(self, index=INDEX):
        with np.load(index) as data:
            self.vectors = data["vectors"]
            self.styles = data["styles"]
            self.names, self.starts = np.unique(data["names"], return_index=True)
        self.ends = np.r_[self.starts[1:], len(self.vectors)]

    def scores(self, queries):
        similarities = queries @ self.vectors.T
        return np.maximum.reduceat(similarities, self.starts, axis=-1)

    def match(self, image, k=5):
        vector, box = describe(image)
        scores = self.scores(vector)
        results = []
        for idx in np.argsort(-scores, kind="stable")[:k]:
            section = slice(self.starts[idx], self.ends[idx])
            style = self.styles[section][np.argmax(self.vectors[section] @ vector)]
            results.append(
                {
                    "name": str(self.names[idx]),
                    "style": str(style),
                    "similarity": round(float(scores[idx]), 6),
                }
            )
        left, top, right, bottom = box
        return {
            "bbox": box,
            "center": [(left + right) / 2, (top + bottom) / 2],
            "tied_names": self.names[scores >= scores.max() - 1e-6].tolist(),
            "candidates": results,
        }


if __name__ == "__main__":
    from iconlens.data.build_icons import SIZES

    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--unified",
        action="store_true",
        help="Use all libraries and their semantic dictionary",
    )
    source.add_argument(
        "--iconify",
        action="store_true",
        help="Use the separate Iconify catalog and index",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("build")
    lookup = sub.add_parser("lookup", help="Find PNG files by canonical name or alias")
    lookup.add_argument("name")
    lookup.add_argument("--size", type=int, choices=SIZES, default=32)
    match = sub.add_parser("match")
    match.add_argument("image")
    match.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    folder = ROOT / ("datasets/unified" if args.unified else "datasets/iconify")
    catalog = folder / "catalog.json" if args.iconify or args.unified else CATALOG
    index = folder / "index.npz" if args.iconify or args.unified else INDEX
    if args.action == "build":
        build(catalog, index)
    elif args.action == "lookup":
        rows = json.loads(catalog.read_text(encoding="utf8"))["icons"]
        if args.unified:
            from iconlens.data.build_semantics import resolve

            names = resolve(
                json.loads((folder / "dictionary.json").read_bytes()), args.name
            )
        paths = [
            row["png"].format(size=args.size)
            for row in rows
            if (
                row["name"] in names
                if args.unified
                else args.name.lower() in [row["name"], *row["aliases"]]
            )
        ]
        if not paths:
            parser.error("Unknown icon name or alias")
        print(json.dumps(paths, indent=2))
    else:
        if args.top < 1:
            parser.error("--top must be positive")
        with Image.open(args.image) as image:
            print(json.dumps(Gallery(index).match(image, args.top), indent=2))
