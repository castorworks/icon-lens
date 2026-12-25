"""Install the matching Studio training bundle in a fresh source checkout."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from iconlens.core.paths import ROOT

REPO = "riclava/icon-lens"
KIT_FORMAT = "iconlens-post-training-v1"
FILENAME = "post-training/v1.0.0/iconlens-post-training-v1.0.0.zip"
SHA256 = "942f71de05f01a40ce342ff30c047c3c0a7a48731f43a6245a1c0487e5969466"
TARGETS = ("models/pretrained/yolo11n.pt", "datasets/ui", "models/stock")


def install(root, archive=None):
    for name in (*TARGETS, "models/catalog.json", "models/experiments/default.json"):
        path = root / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(
                f"{path} already exists. Use a fresh checkout to avoid mixing resources."
            )
    if archive is None:
        from huggingface_hub import hf_hub_download

        archive = Path(hf_hub_download(repo_id=REPO, filename=FILENAME, token=False))
    # Keep staging under the ignored model directory, even if a run is interrupted.
    (root / "models").mkdir(exist_ok=True)
    with (
        archive.open("rb") as stream,
        TemporaryDirectory(dir=root / "models", prefix=".training-") as tmp,
    ):
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected training archive SHA-256")
        stream.seek(0)
        stage = Path(tmp)
        with ZipFile(stream) as bundle:
            bundle.extractall(stage)
        moved = []
        try:
            for name in TARGETS:
                dest = root / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                if dest.exists():
                    raise FileExistsError(dest)
                (stage / name).rename(dest)
                moved.append(name)
        except OSError:
            for name in reversed(moved):
                (root / name).rename(stage / name)
            raise
    print("Ready. Start Studio with: python scripts/run.py studio_server")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Use a local ZIP instead of Hugging Face"
    )
    install(ROOT, parser.parse_args().archive)
