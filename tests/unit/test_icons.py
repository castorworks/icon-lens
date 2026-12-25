import json
import unittest

import numpy as np
from PIL import Image

from iconlens.core.paths import CATALOG, PNG
from iconlens.data.build_icons import SIZES
from iconlens.recognition.recognize import Gallery, describe


class IconTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gallery = Gallery()

    def test_coverage(self):
        catalog = json.loads(CATALOG.read_text(encoding="utf8"))
        rows = catalog["icons"]
        self.assertEqual(len(rows), 30013)
        self.assertEqual(len(self.gallery.names), 3762)
        self.assertEqual(len(self.gallery.vectors), len(rows))
        self.assertTrue(np.isfinite(self.gallery.vectors).all())
        self.assertEqual(catalog["sizes"], list(SIZES))
        for style in {row["style"] for row in rows}:
            expected = {r["name"] for r in rows if r["style"] == style}
            for size in SIZES:
                self.assertSetEqual(
                    expected, {p.stem for p in (PNG / style / str(size)).glob("*.png")}
                )

    def test_transparency(self):
        with Image.open(PNG / "duotone/64/house.png") as img:
            self.assertEqual(img.mode, "RGBA")
            self.assertGreater(img.getchannel("A").histogram()[102], 30)

    def test_ties(self):
        with Image.open(PNG / "solid/32/circle-c.png") as img:
            result = self.gallery.match(img)
        self.assertTrue({"circle-c", "copyright"}.issubset(result["tied_names"]))

    def test_crop(self):
        with Image.open(PNG / "solid/24/house.png") as img:
            result = self.gallery.match(img)
        self.assertEqual(result["candidates"][0]["name"], "house")
        np.testing.assert_allclose(result["center"], [12, 12], atol=1)

    def test_blank(self):
        for mode in ("RGB", "RGBA"):
            with self.assertRaises(ValueError):
                describe(Image.new(mode, (16, 16)))


if __name__ == "__main__":
    unittest.main()
