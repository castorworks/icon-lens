"""Exercise the CPU benchmark without loading a release bundle."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from iconlens.evaluation import compare_onnx


class ComparisonTests(unittest.TestCase):
    def test_no_fixtures(self):
        with self.assertRaisesRegex(ValueError, "No screenshots"):
            compare_onnx.evaluate(Path("unused"), [])

    def test_cpu_only_and_optional_holdout(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(compare_onnx, "IconLens") as cls,
            patch.object(compare_onnx, "SCREENS", Path(tmp)),
        ):
            screen = Path(tmp) / "test.png"
            Image.new("RGB", (32, 32)).save(screen)
            screen.with_suffix(".json").write_text(json.dumps([]))
            cls.return_value.predict.return_value = {"icons": []}
            report = compare_onnx.evaluate(Path("bundle"), [screen])
            cls.assert_called_once_with(Path("bundle"), device="cpu")
            self.assertEqual(set(report["summary"]), {"all", "other"})
            self.assertEqual(len(report["screens"]["test.png"]["ms"]), 3)
