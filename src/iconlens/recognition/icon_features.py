"""MobileNetV3-small based descriptor for small monochrome glyphs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

from iconlens.core.paths import FEATURES
from iconlens.recognition.alignment import aligned

WEIGHTS = FEATURES


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = mobilenet_v3_small(weights=None).features[:7]
        blocks[0][0] = nn.Conv2d(1, 16, 3, 1, 1, bias=False)
        self.body = nn.Sequential(
            blocks,
            nn.Flatten(),
            nn.Linear(40 * 4 * 4, 128, bias=False),
            nn.BatchNorm1d(128),
        )

    def forward(self, x):
        return F.normalize(self.body(x).float(), dim=1)


def normalize(x):
    x = x.float()
    return x / x.amax(dim=(2, 3), keepdim=True).clamp_min(1)


class FeatureIndex:
    def __init__(self, gallery, path=WEIGHTS, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["names"] != gallery.names.tolist():
            raise ValueError("Rebuild the feature index for this catalog")
        self.net = Encoder()
        self.net.load_state_dict(data["model"])
        self.net.to(self.device).eval()
        self.refs = data["features"].float().to(self.device).T.contiguous()
        self.labels = data["labels"].long().to(self.device)
        self.count = len(data["names"])

    @torch.inference_mode()
    def scores(self, masks):
        # UI text smoothing varies across display themes. Compare a small
        # range of edge intensities before committing to a crop boundary.
        lut = [
            (255 * (np.arange(256) / 255) ** gamma).round().astype(np.uint8)
            for gamma in (1.0, 0.8, 1.25)
        ]
        views = [aligned(table[np.asarray(mask)]) for mask in masks for table in lut]
        x = torch.from_numpy(np.stack(views)).to(self.device)
        z = self.net(normalize(x[:, None]))
        scores = z @ self.refs
        by_name = scores.new_full((len(x), self.count), -1)
        by_name.scatter_reduce_(1, self.labels.expand(len(x), -1), scores, "amax")
        return by_name.reshape(len(masks), len(lut), -1).amax(dim=1).cpu().numpy()
