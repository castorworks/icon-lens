import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image

from iconlens import IconLens


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / "detector.onnx").touch()
        self.count = self.enterContext(
            patch("iconlens.detection.providers.available_devices", return_value=1)
        )
        self.enterContext(patch("onnxruntime.preload_dlls"))
        self.factory = self.enterContext(
            patch("iconlens.detection.onnx_cpu.OnnxDetector")
        )

    def test_auto_and_explicit_device(self):
        self.assertEqual(IconLens(self.root).device, "cuda:0")
        self.count.return_value = 2
        self.assertEqual(IconLens(self.root, device="cuda:1").device, "cuda:1")
        self.count.reset_mock()
        self.assertEqual(IconLens(self.root, device="cpu").device, "cpu")
        self.count.assert_not_called()

    def test_cpu_only(self):
        self.count.return_value = 0
        self.assertEqual(IconLens(self.root).device, "cpu")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            IconLens(self.root, device="cuda")

    def test_init_failure(self):
        self.factory.side_effect = [RuntimeError("CUDA unavailable"), Mock()]
        with self.assertLogs("iconlens.runtime", level="WARNING"):
            m = IconLens(self.root)
        self.assertEqual(m.device, "cpu")
        self.assertIn("CUDA", m.fallback_reason)
        self.factory.side_effect = RuntimeError("provider failed")
        with self.assertRaisesRegex(RuntimeError, "provider failed"):
            IconLens(self.root, device="cuda")

    def test_gpu_retry_once(self):
        gpu, cpu = Mock(), Mock()
        self.factory.side_effect = [gpu, cpu]
        gpu.predict.side_effect = RuntimeError("out of memory")
        cpu.predict.return_value = {"icons": []}
        m = IconLens(self.root)
        img = Image.new("RGB", (64, 64))
        with self.assertLogs("iconlens.runtime", level="WARNING"):
            self.assertEqual(m.predict(img, keep_unknown=True), {"icons": []})
        self.assertTrue(cpu.predict.call_args.kwargs["keep_unknown"])
        self.assertEqual(m.device, "cpu")
        m.predict(img)
        gpu.predict.assert_called_once()
        self.assertEqual(cpu.predict.call_count, 2)
        cpu.predict.side_effect = RuntimeError("cannot run")
        with self.assertRaisesRegex(RuntimeError, "cannot run"):
            m.predict(img)

    def test_invalid_model_is_not_a_device_error(self):
        self.factory.side_effect = ValueError("bad index")
        with self.assertRaisesRegex(ValueError, "bad index"):
            IconLens(self.root)
        self.factory.assert_called_once()
