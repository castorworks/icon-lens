import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from iconlens import IconLens, model_cache
from iconlens.core.paths import MODELS, ROOT


@unittest.skipUnless(importlib.util.find_spec("onnxruntime"), "requires ONNX Runtime")
class OnnxTests(unittest.TestCase):
    def test_incomplete_bundle(self):
        with TemporaryDirectory() as temp:
            (Path(temp) / "detector.onnx").touch()
            with self.assertRaisesRegex(FileNotFoundError, "encoder.onnx"):
                IconLens(temp)
            with self.assertRaisesRegex(ValueError, "device"):
                IconLens(temp, device="bogus")

    def test_small_images(self):
        import numpy as np

        from iconlens.detection.onnx_cpu import decode, letterbox

        image = Image.new("RGB", (160, 80))
        tile, transform = letterbox(image)
        self.assertEqual(tile.shape, (320, 320, 3))
        boxes = np.array([[80, 120, 40, 40, 0.95], [80, 120, 40, 40, 0.8]], dtype="f").T
        rows = decode(boxes, 0.18, image, transform)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][:4], [30, 10, 50, 30])
        self.assertEqual(decode(boxes, 0.99, image, transform), [])

    def test_sdk(self):
        from iconlens.evaluation.evaluate_screens import compare, summarize

        version = model_cache.VERSION
        release = ROOT / "model-releases" / version
        archive = MODELS / "releases" / f"iconlens-onnx-{version}.zip"
        if not archive.is_file():
            archive = ROOT / "dist" / archive.name
        screens = ROOT / "datasets/screens"
        if not archive.is_file() or not (screens / "phone.png").is_file():
            self.skipTest("needs local ONNX release and screen fixtures")
        baseline = json.loads((release / "baseline.json").read_bytes())["screens"][
            "all"
        ]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with ZipFile(archive) as bundle:
                bundle.extractall(folder, members=model_cache.FILES)
            self.assertTrue(model_cache._valid(folder))
            model = IconLens(folder, device="cpu")
            reports = []
            for path in sorted(screens.rglob("*.png")):
                result = model.predict(path)
                if path.name == "phone.png":
                    with Image.open(path) as image:
                        self.assertEqual(result, model.predict(image))
                truth = json.loads(path.with_suffix(".json").read_bytes())
                reports.append(compare(truth, result["icons"]))
            metrics = summarize(reports)
            for key in ("targets", "predictions", "matched", "named_correct"):
                self.assertEqual(metrics[key], baseline[key], key)
            self.assertEqual(model.predict(Image.new("RGB", (160, 80)))["icons"], [])
