import itertools
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from iconlens.core.paths import PNG
from iconlens.detection.detect_screen import (
    ScreenDetector,
    crop_features,
    dedup,
    offsets,
)
from iconlens.evaluation.evaluate_screens import compare, summarize
from iconlens.recognition.recognize import Gallery


class ScreenTests(unittest.TestCase):
    def test_screen_gallery(self):
        # Isolate the crop, coordinate mapping and gallery from GPU dependencies.
        detector = ScreenDetector.__new__(ScreenDetector)
        detector.gallery = Gallery()
        img = Image.new("RGB", (720, 460), "white")
        boxes = []
        for x, y, name in [(70, 90, "house"), (308, 310, "magnifying-glass")]:
            with Image.open(PNG / "solid" / "32" / f"{name}.png") as icon:
                img.paste(icon, (x, y), icon)
            boxes.append({"bbox": [x, y, x + 32, y + 32], "confidence": 0.9})
        with patch.object(detector, "detect", return_value=boxes):
            icons = detector.predict(img)["icons"]
        self.assertEqual([i["name"] for i in icons], ["house", "magnifying-glass"])
        self.assertEqual(icons[1]["center"], [324, 326])
        with patch.object(detector, "detect", return_value=[]):
            self.assertEqual(detector.predict(img)["icons"], [])

    def test_offsets(self):
        for width in (1, 319, 320, 321, 479, 640, 751, 1080, 1920, 3840):
            cuts = offsets(width)
            self.assertEqual(cuts[0], 0)
            self.assertEqual(cuts[-1], max(0, width - 320))
            for a, b in itertools.pairwise(cuts):
                self.assertTrue(0 < b - a <= 240)

    def test_merge(self):
        a = {"bbox": [10, 10, 32, 32], "confidence": 0.8}
        b = {"bbox": [11, 10, 33, 32], "confidence": 0.95}
        c = {"bbox": [36, 10, 58, 32], "confidence": 0.7}
        self.assertEqual(dedup([a, b, c]), [b, c])

    def test_refine(self):
        im = Image.new("RGB", (100, 200), "white")
        ImageDraw.Draw(im).rectangle((35, 45, 55, 65), fill="black")
        _, box = crop_features(im, [36, 46, 55, 65])
        self.assertEqual(box, [35, 45, 56, 66])

    def test_one_to_one(self):
        item = {
            "name": "house",
            "bbox": [0, 0, 16, 16],
            "center": [8, 8],
            "confidence": 1,
            "top5": ["house"],
        }
        stats = summarize([compare([item], [item, item])])
        self.assertEqual(stats["matched"], 1)
        self.assertEqual(stats["precision"], 0.5)
        self.assertEqual(stats["mean_center_error_px"], 0)
        self.assertIsNone(summarize([compare([item], [])])["mean_center_error_px"])
