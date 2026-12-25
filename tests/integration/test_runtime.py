import json
import os
import unittest
from tempfile import TemporaryDirectory

from PIL import Image

from iconlens import IconLens
from iconlens.core.paths import ROOT, STOCK_DIR


class RuntimeTests(unittest.TestCase):
    def test_missing_assets_do_not_fall_back_to_stock(self):
        with TemporaryDirectory() as empty:
            with self.assertRaisesRegex(FileNotFoundError, "icon-detector.pt"):
                IconLens(empty)

    @unittest.skipUnless(
        (STOCK_DIR / "icon-features.pt").is_file(), "needs stock weights"
    )
    def test_cpu_api(self):
        visible = os.getenv("CUDA_VISIBLE_DEVICES")
        model = IconLens(STOCK_DIR, device="cpu")
        path = ROOT / "datasets/screens/phone.png"
        result = model.predict(path)
        with Image.open(path) as image:
            self.assertEqual(result, model.predict(image))
            self.assertEqual((result["width"], result["height"]), image.size)
        self.assertTrue(result["icons"])
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(visible, os.getenv("CUDA_VISIBLE_DEVICES"))
