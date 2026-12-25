"""ONNX Runtime inference for the exported single-class YOLO and glyph encoder."""

import json

import cv2
import numpy as np

from iconlens.recognition.alignment import aligned
from iconlens.recognition.recognize import Gallery

from .detect_screen import TILE, ScreenDetector
from .providers import CudaSearch, session


class OnnxFeatures:
    def __init__(self, gallery, root, device):
        self.net = session(root / "encoder.onnx", 2, device)
        with np.load(root / "features.npz") as data:
            if not np.array_equal(data["names"], gallery.names):
                raise ValueError("Feature and shape indices disagree")
            self.starts = np.r_[0, np.cumsum(data["counts"][:-1])]
            self.refs = data["refs"].astype(np.float32).T
        self.tables = [
            (255 * (np.arange(256) / 255) ** gamma).round().astype(np.uint8)
            for gamma in (1.0, 0.8, 1.25)
        ]

    def scores(self, masks, candidates=None):
        views = [aligned(t[np.asarray(m)]) for m in masks for t in self.tables]
        x = np.stack(views)[:, None].astype(np.float32)
        x /= x.max(axis=(2, 3), keepdims=True).clip(min=1)
        z = self.net.run(None, {"images": x})[0]
        if candidates is not None:
            return self.shortlist(
                z.reshape(len(masks), len(self.tables), -1), candidates
            )
        # Reduce consecutive references for each name in bounded chunks.
        rows = [
            np.maximum.reduceat(z[i : i + 24] @ self.refs, self.starts, axis=1)
            for i in range(0, len(z), 24)
        ]
        return np.concatenate(rows).reshape(len(masks), len(self.tables), -1).max(1)

    def shortlist(self, queries, candidates):
        # Each shortlisted name retains all libraries, sizes and browser themes.
        bounds = np.append(self.starts, self.refs.shape[1])
        result = np.full((len(queries), len(self.starts)), -np.inf, dtype=np.float32)
        for row, (z, ids) in enumerate(zip(queries, candidates, strict=True)):
            ids = np.sort(ids)
            lengths = bounds[ids + 1] - bounds[ids]
            offsets = np.cumsum(lengths) - lengths
            indices = np.arange(lengths.sum()) + np.repeat(
                bounds[ids] - offsets, lengths
            )
            if hasattr(self, "search"):
                sim = self.search.scores(z, indices).max(axis=0)
            else:
                refs = self.refs.T[indices]
                sim = np.einsum("ij,kj->ik", refs, z).max(axis=1)
            result[row, ids] = np.maximum.reduceat(sim, offsets)
        return result


def letterbox(crop):
    scale = TILE / max(crop.size)
    w, h = round(crop.width * scale), round(crop.height * scale)
    left, top = (TILE - w) // 2, (TILE - h) // 2
    image = np.asarray(crop)
    if crop.size != (w, h):
        image = cv2.resize(image, (w, h))
    if w != TILE or h != TILE:
        image = cv2.copyMakeBorder(
            image,
            top,
            TILE - h - top,
            left,
            TILE - w - left,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
    return image, (scale, left, top)


def decode(pred, conf, crop, transform):
    boxes = pred[:, pred[4] > conf].T.copy()
    boxes[:, :2] -= boxes[:, 2:4] / 2
    keep = cv2.dnn.NMSBoxes(boxes[:, :4].tolist(), boxes[:, 4].tolist(), conf, 0.45)
    if not len(keep):
        return []
    boxes = boxes[np.asarray(keep).ravel()[:300]]
    boxes[:, 2:4] += boxes[:, :2]
    scale, x, y = transform
    boxes[:, :4] -= (x, y, x, y)
    boxes[:, :4] /= scale
    np.clip(boxes[:, :4], 0, crop.size * 2, out=boxes[:, :4])
    return [row + [0] for row in boxes.tolist()]


class CudaGallery(Gallery):
    def __init__(self, index, device):
        super().__init__(index)
        self.search = CudaSearch(self.vectors, device)

    def scores(self, queries):
        return np.maximum.reduceat(self.search.scores(queries), self.starts, axis=-1)


class OnnxDetector(ScreenDetector):
    def __init__(self, root, device="cpu"):
        for name in ("encoder.onnx", "features.npz", "index.npz"):
            if not (root / name).is_file():
                raise FileNotFoundError(root / name)
        self.model = session(root / "detector.onnx", 4, device)
        self.gallery = (
            Gallery(root / "index.npz")
            if device == "cpu"
            else CudaGallery(root / "index.npz", device)
        )
        self.encoder = OnnxFeatures(self.gallery, root, device)
        policy = root / "ranking.json"
        if policy.is_file():
            from .ranking import Ranking

            if device != "cpu":
                self.encoder.search = CudaSearch(
                    self.encoder.refs.T, device, shortlist=True
                )
            self.ranking = Ranking(json.loads(policy.read_bytes()), self.gallery.names)

    def _predict_tiles(self, crops, conf):
        images, transforms = zip(*(letterbox(crop) for crop in crops))
        batch = np.ascontiguousarray(
            np.stack(images).transpose(0, 3, 1, 2), dtype=np.float32
        )
        batch /= 255
        output = self.model.run(None, {"images": batch})[0]
        return [
            decode(pred, conf, crop, transform)
            for pred, crop, transform in zip(output, crops, transforms, strict=True)
        ]
