"""Resolve project assets independently of the caller's working directory."""

from pathlib import Path

from iconlens.core.settings import ROOT, defaults

MODELS = ROOT / "models"
EXPERIMENTS = MODELS / "experiments"
PNG = ROOT / "datasets/icons"


def resolve_icon_assets(root, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Set [paths].icon_assets to a directory in configs/local.toml")
    return (root / Path(value).expanduser()).resolve()


ICON_ASSETS = resolve_icon_assets(ROOT, defaults["paths"]["icon_assets"])

# Keep the catalog, weights and shape index in the same resource directory.
STOCK_DIR = MODELS if (MODELS / "catalog.json").exists() else MODELS / "stock"
CATALOG = STOCK_DIR / "catalog.json"
INDEX = STOCK_DIR / "index.npz"
DETECTOR = STOCK_DIR / "icon-detector.pt"
FEATURES = STOCK_DIR / "icon-features.pt"
PRETRAINED = MODELS / "pretrained/yolo11n.pt"
if not PRETRAINED.exists():
    PRETRAINED = MODELS / "yolo11n.pt"
