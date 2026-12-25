"""Inference using cached release assets or an explicit local model directory."""

import logging
import re
from os import PathLike
from pathlib import Path
from threading import Lock

from PIL import Image, ImageOps

_LOG = logging.getLogger(__name__)


class IconLens:
    """Prefer CUDA when available. An explicit device never silently switches."""

    def __init__(
        self, model_dir: str | PathLike | None = None, *, device: str = "auto"
    ):
        if not isinstance(device, str) or not re.fullmatch(
            r"auto|cpu|cuda(?::[0-9]+)?", device
        ):
            raise ValueError("device must be auto, cpu, cuda or cuda:N")
        if model_dir is None:
            from .model_cache import default_model

            self._root = default_model()
        else:
            self._root = Path(model_dir).expanduser().resolve()
        self._lock = Lock()
        self._auto = device == "auto"
        self._onnx = (self._root / "detector.onnx").is_file()
        self.fallback_reason = None
        self._device_errors = (RuntimeError, OSError)
        if not self._onnx:
            for name in ("icon-detector.pt", "icon-features.pt", "index.npz"):
                if not (self._root / name).is_file():
                    raise FileNotFoundError(
                        f"Missing IconLens model file: {self._root / name}"
                    )
            try:
                import torch
                import ultralytics  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "Install castorworks-iconlens[torch] for .pt models"
                ) from exc
        if device != "cpu":
            index = int(device.split(":")[1]) if ":" in device else 0
            if self._onnx:
                from .detection.providers import ORT_ERRORS, available_devices

                self._device_errors += ORT_ERRORS

                count = available_devices()
            else:
                count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            if index < count:
                try:
                    self._load(f"cuda:{index}")
                    return
                except self._device_errors as exc:
                    self._fallback(exc)
                    return
            if not self._auto:
                raise RuntimeError(
                    f"CUDA device {index} unavailable. Check the NVIDIA driver and GPU runtime."
                )
            self.fallback_reason = "No compatible CUDA device or runtime detected"
        self._load("cpu")

    @property
    def device(self) -> str:
        """Active inference device, including any automatic CPU fallback."""
        return self._device

    def _load(self, device):
        root = self._root
        if self._onnx:
            from .detection.onnx_cpu import OnnxDetector

            if device != "cpu":
                import onnxruntime as ort

                ort.preload_dlls()
            detector = OnnxDetector(root, device)
        else:
            import torch

            from .detection.detect_screen import ScreenDetector

            detector = ScreenDetector(
                root / "icon-detector.pt",
                torch.device(device),
                root / "icon-features.pt",
                index=root / "index.npz",
            )
        self._detector = detector
        self._device = device

    def _fallback(self, exc):
        if not self._auto or isinstance(exc, FileNotFoundError):
            raise exc
        self.fallback_reason = str(exc)
        _LOG.warning("CUDA unavailable, switching to CPU: %s", exc)
        self._load("cpu")

    def predict(
        self, image: str | PathLike | Image.Image, *, keep_unknown: bool = False
    ) -> dict:
        """Return width, height and icons in EXIF-oriented pixel coordinates."""
        if isinstance(image, Image.Image):
            frame = ImageOps.exif_transpose(image)
        else:
            with Image.open(image) as source:
                frame = ImageOps.exif_transpose(source)
        with self._lock:
            try:
                return self._detector.predict(frame, keep_unknown=keep_unknown)
            except self._device_errors as exc:
                if self.device == "cpu":
                    raise
                self._fallback(exc)
            return self._detector.predict(frame, keep_unknown=keep_unknown)
