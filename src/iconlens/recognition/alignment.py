"""Normalize a foreground mask for the icon encoder."""

import cv2
import numpy as np


def aligned(mask):
    a = np.asarray(mask, dtype=np.uint8)
    peak = int(a.max())
    x, y, w, h = cv2.boundingRect((a > peak * 0.09).astype(np.uint8))
    if not h:
        raise ValueError("empty mask")
    # 32px padded canvas with identical scale on both axes.
    scale = 26 / max(w, h)
    mat = np.array(
        [
            [scale, 0, 15.5 - scale * (x + (w - 1) * 0.5)],
            [0, scale, 15.5 - scale * (y + (h - 1) * 0.5)],
        ]
    )
    return cv2.warpAffine(a, mat, (32, 32))
