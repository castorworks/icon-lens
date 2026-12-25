"""Find and name icons on full resolution screenshots."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from iconlens.core.paths import DETECTOR as DEFAULT_WEIGHTS
from iconlens.core.paths import FEATURES, INDEX, ROOT
from iconlens.core.settings import INFERENCE
from iconlens.recognition.recognize import Gallery, describe_mask, foreground

OUT = ROOT / "outputs/screens"
TILE = 320
CONF = INFERENCE["confidence"]
MIN_MATCH = INFERENCE["similarity"]


def offsets(length, tile=TILE, overlap=80):
    if length <= tile:
        return [0]
    count = (length - tile + tile - overlap - 1) // (tile - overlap)
    return [round(i * (length - tile) / count) for i in range(count + 1)]


def iou(a, b):
    left, top, right, bottom = a
    x, y, u, v = b
    area = max(0, min(right, u) - max(left, x)) * max(0, min(bottom, v) - max(top, y))
    return area / max(1, (right - left) * (bottom - top) + (u - x) * (v - y) - area)


def dedup(items):
    keep = []
    for item in sorted(items, key=lambda d: -d["confidence"]):
        if not any(iou(item["bbox"], prev["bbox"]) > 0.4 for prev in keep):
            keep.append(item)
    return keep


def crop_features(img, box, include_mask=False):
    x, y, u, v = box
    pad = max(3, round(0.14 * max(u - x, v - y)))
    a, b = max(0, x - pad), max(0, y - pad)
    patch = img.crop((a, b, min(u + pad, img.width), min(v + pad, img.height)))
    mask = foreground(patch)
    # Keep adjacent text and button edges outside a small refinement margin.
    l, t, r, d = (
        max(x - a - 2, 0),
        max(y - b - 2, 0),
        min(u - a + 2, patch.width),
        min(v - b + 2, patch.height),
    )
    local = mask.crop((l, t, r, d))
    vector, (x0, y0, x1, y1) = describe_mask(local)
    refined = [a + l + x0, b + t + y0, a + l + x1, b + t + y1]
    # Browser anti-aliasing adds faint edge pixels. Vary only the crop used
    # to query the index, keeping the visible bounds for coordinates.
    vectors = [vector]
    peak = local.getextrema()[1]
    seen = {(x0, y0, x1, y1)}
    for fraction in (0.28, 0.45, 0.60, 0.76):
        threshold = peak * fraction
        edge = local.point(lambda v, limit=threshold: 255 if v > limit else 0).getbbox()
        if edge and edge not in seen:
            seen.add(edge)
            vectors.append(describe_mask(local.crop(edge))[0])
    if include_mask:
        return vectors, refined, local
    return vectors, refined


class ScreenDetector:
    def __init__(self, weights=None, device=None, features=None, *, index=None):
        if weights is None and features is None:
            from iconlens.versions.model_versions import default_paths

            weights, selected_features = default_paths()
            if weights != DEFAULT_WEIGHTS:
                features = selected_features
        elif weights is None:
            weights = DEFAULT_WEIGHTS
        if index is None:
            os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models/config"))
            os.environ.setdefault("YOLO_OFFLINE", "true")
            os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO

        if not Path(weights).is_file():
            raise FileNotFoundError(
                f"Run scripts/run.py train_detector first. Missing {weights}"
            )
        self.model = YOLO(str(weights))
        self.device = device
        self.gallery = Gallery(INDEX if index is None else index)
        self.encoder = None
        path = FEATURES if features is None else features
        if path and Path(path).is_file():
            from iconlens.recognition.icon_features import FeatureIndex

            self.encoder = FeatureIndex(
                self.gallery,
                path,
                f"cuda:{device}" if str(device).isdigit() else device,
            )
        elif features:
            raise FileNotFoundError(features)

    def _predict_tiles(self, crops, conf):
        predictions = self.model.predict(
            crops, imgsz=TILE, conf=conf, iou=0.45, device=self.device, verbose=False
        )
        return [pred.boxes.data.cpu().tolist() for pred in predictions]

    def detect(self, img, conf):
        offsets_xy = [(x, y) for y in offsets(img.height) for x in offsets(img.width)]
        items = []
        for start in range(0, len(offsets_xy), 12):
            batch = offsets_xy[start : start + 12]
            crops = [
                img.crop((x, y, min(x + TILE, img.width), min(y + TILE, img.height)))
                for x, y in batch
            ]
            predictions = self._predict_tiles(crops, conf)
            for (x, y), crop, pred in zip(batch, crops, predictions):
                for (
                    left,
                    top,
                    right,
                    bottom,
                    score,
                    _,
                ) in pred:
                    if (
                        (x > 0 and left < 2)
                        or (y > 0 and top < 2)
                        or (x + crop.width < img.width and right > crop.width - 2)
                        or (y + crop.height < img.height and bottom > crop.height - 2)
                    ):
                        continue
                    box = [
                        round(x + left),
                        round(y + top),
                        round(x + right),
                        round(y + bottom),
                    ]
                    if box[2] > box[0] and box[3] > box[1]:
                        items.append({"bbox": box, "confidence": round(score, 5)})
        return dedup(items)

    def predict(self, img, conf=CONF, minimum=MIN_MATCH, keep_unknown=False):
        img = img.convert("RGB")
        detections = self.detect(img, conf)
        vectors = []
        masks = []
        candidates = []
        ranking = getattr(self, "ranking", None)
        for item in detections:
            try:
                vec, box, mask = crop_features(img, item["bbox"], True)
            except ValueError:
                continue
            item["detector_bbox"] = item["bbox"]
            item["bbox"] = box
            vectors.append(vec)
            masks.append(mask)
            candidates.append(item)
        for start in range(0, len(vectors), 32):
            batch = vectors[start : start + 32]
            offsets_ = np.cumsum([0] + [len(group) for group in batch[:-1]])
            raw = self.gallery.scores(np.concatenate(batch, axis=0))
            matrix = np.maximum.reduceat(raw, offsets_, axis=0)
            learned = None
            if getattr(self, "encoder", None):
                chunk = masks[start : start + 32]
                if ranking:
                    learned = self.encoder.scores(chunk, ranking.candidates(matrix))
                else:
                    learned = self.encoder.scores(chunk)
            for i, (item, original) in enumerate(
                zip(candidates[start : start + 32], matrix)
            ):
                scores = original
                if learned is not None:
                    scores = 0.25 * original + 0.75 * learned[i]
                    item["shape_name"] = str(self.gallery.names[original.argmax()])
                accepted = original.max() >= minimum
                if ranking:
                    accepted = ranking.accept(original.max(), scores.max(), minimum)
                    ranking.rerank(scores, original, item)
                ids = np.argsort(-scores, kind="stable")[:5]
                best = ids[0]
                item["similarity"] = round(float(original.max()), 5)
                item["rank_scores"] = [round(float(scores[j]), 5) for j in ids]
                names = self.gallery.names[ids].tolist()
                item["name"] = names[0] if accepted else "unknown"
                item["top5"] = names
                item["ties"] = self.gallery.names[
                    scores >= scores[best] - 1e-6
                ].tolist()
                x, y, u, v = item["bbox"]
                item["center"] = [(x + u) / 2, (y + v) / 2]
        valid = [c for c in candidates if keep_unknown or c["name"] != "unknown"]
        icons = sorted(dedup(valid), key=lambda d: (d["center"][1], d["center"][0]))
        return {"width": img.width, "height": img.height, "icons": icons}


def save_result(img, result, out, key):
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{key}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
    )
    canvas = img.convert("RGB")
    pixels = np.asarray(canvas.convert("L"))
    d = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("arialbd.ttf", 12)
    labels = []
    for item in result["icons"]:
        x, y, u, v = item["bbox"]
        color = "#047462" if item["name"] != "unknown" else "#ac530e"
        d.rectangle((x - 2, y - 2, u + 1, v + 1), outline=color, width=2)
        cx, cy = item["center"]
        d.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill="#ff3e68")
        name = item["name"]
        w = int(font.getlength(name)) + 9
        left = min(max(0, round(cx - w / 2)), max(0, img.width - w))
        options = [
            (left, t, left + w, t + 17)
            for t in (y - 20, v + 3, y - 27, v + 10)
            if 0 <= t <= img.height - 17
        ]
        if options:

            def cost(p, v=v, y=y):
                a, b, c, e = p
                # Prefer nearby low-contrast areas so labels don't cover UI text.
                return (
                    sum(iou(p, q) for q in labels) * 1000
                    + pixels[b:e, a:c].std()
                    + min(abs(b - v), abs(y - e)) * 0.4
                )

            pos = min(options, key=cost)
            labels.append(pos)
            d.rounded_rectangle(pos, 3, fill=color)
            d.text((pos[0] + 4, pos[1] + 8), name, fill="white", font=font, anchor="lm")
    canvas.save(out / f"{key}.annotated.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device")
    p.add_argument("--conf", type=float, default=CONF)
    p.add_argument("--similarity", type=float, default=MIN_MATCH)
    p.add_argument("--keep-unknown", action="store_true")
    p.add_argument("--features", type=Path)
    args = p.parse_args()
    detector = ScreenDetector(args.weights, args.device, args.features)
    for path in args.files:
        with Image.open(path) as source:
            img = ImageOps.exif_transpose(source).convert("RGB")
        result = detector.predict(img, args.conf, args.similarity, args.keep_unknown)
        save_result(img, result, args.out, path.stem)
        print(path, len(result["icons"]), args.out)
