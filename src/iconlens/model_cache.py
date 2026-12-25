"""Fetch the pinned public ONNX release only when local files are missing or damaged."""

import hashlib
import logging
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import requests
from filelock import FileLock

VERSION = "v1.0.0"
HF_REPO = "riclava/icon-lens"
HF_REVISION = "1687f0e462516a6673a6f2a5bd94a43b3fc92d9c"
HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}"
_LOG = logging.getLogger(__name__)
REPO = "castorworks/icon-lens"
ASSET = (
    f"https://github.com/{REPO}/releases/download/{VERSION}/iconlens-onnx-{VERSION}.zip"
)
ARCHIVE_SHA256 = "74ce2d2364eed27defe3f768a227098948c457366dc562d71db7a80a559cb870"
FILES = {
    "detector.onnx": "65262931804763a18b977799163e3e5c00da092a241064f161970a8683628d08",
    "encoder.onnx": "fe100151d8f7beb48d950296a7de4d417e3c587607dfccd6b9d1b2ec74f0251b",
    "features.npz": "c100e36e3e009106d0bfe6c4054a23aaf1fa1512297d32dac5c76084436e9c10",
    "index.npz": "2361b0a85b3d45fdc92b00db581a9218a7e29a256a7d35760b0f529f070b1942",
    "ranking.json": "9a71ecdbf0364172bd85ba842be2e574c102a0036daabc55fb0c73be3b09405c",
}


def _fetch(url, path, expected, source):
    digest = hashlib.sha256()
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            if response.status_code != 200:
                raise RuntimeError(f"{source} HTTP {response.status_code}")
            with path.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
                    digest.update(chunk)
    except (requests.RequestException, UnicodeError):
        # A redirected URL can contain a signed query string.
        raise RuntimeError(f"{source} network error") from None
    if digest.hexdigest() != expected:
        raise ValueError(f"{source} SHA-256 mismatch: {path.name}")


def _matches(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def _populate(stage, root):
    reason = "HF_HUB_OFFLINE is set"
    if os.getenv("HF_HUB_OFFLINE", "").upper() not in {"1", "ON", "YES", "TRUE"}:
        try:
            for name, expected in FILES.items():
                if not _matches(root / name, expected):
                    _fetch(f"{HF_BASE}/{name}", stage / name, expected, "Hugging Face")
            return
        except (RuntimeError, ValueError) as exc:
            reason = str(exc)
    _LOG.info("Using GitHub fallback (%s)", reason)
    archive = stage / "model.zip"
    try:
        _fetch(ASSET, archive, ARCHIVE_SHA256, "GitHub")
    except RuntimeError as exc:
        raise RuntimeError(
            f"Hugging Face unavailable ({reason}). GitHub fallback failed: {exc}. "
            "Check network access or pass IconLens(model_dir) for offline use."
        ) from None
    # Replace every staged file, including any partial Hugging Face download.
    with ZipFile(archive) as bundle:
        for name in FILES:
            with bundle.open(name) as source, (stage / name).open("wb") as dest:
                shutil.copyfileobj(source, dest)


def _valid(root):
    return all(_matches(root / name, expected) for name, expected in FILES.items())


def default_model():
    base = Path(os.getenv("ICONLENS_CACHE_DIR") or Path.home() / ".cache" / "iconlens")
    base = base.expanduser().resolve()
    root = base / VERSION
    if _valid(root):
        return root
    base.mkdir(parents=True, exist_ok=True)
    # A slow first download may take longer than ten minutes. The OS releases
    # the lock on process exit; other callers should reuse the finished cache.
    with FileLock(str(base / f"{VERSION}.lock")):
        if _valid(root):
            return root
        with TemporaryDirectory(dir=base) as temp:
            stage = Path(temp)
            _populate(stage, root)
            pending = [name for name in FILES if (stage / name).is_file()]
            for name, expected in FILES.items():
                path = (stage if name in pending else root) / name
                if not _matches(path, expected):
                    raise ValueError(f"IconLens model file SHA-256 mismatch: {name}")
            root.mkdir(exist_ok=True)
            for name in pending:
                (stage / name).replace(root / name)
    return root
