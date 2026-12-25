import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from iconlens.data import build_iconify as builder
from iconlens.data import iconify_render as renderer


class IconifyTests(unittest.TestCase):
    def test_additional_libraries(self):
        cases = [
            ("ph", "heart-duotone", ("heart", "duotone", None)),
            ("tabler", "brand-c-sharp", ("brand-c-sharp", "outline", None)),
            ("mdi", "account-outline", ("account", "outline", None)),
            ("bi", "heart-fill", ("heart", "fill", None)),
            ("heroicons", "home-16-solid", ("home", "solid", 16)),
            ("heroicons", "home-solid", ("home", "solid", 24)),
            ("carbon", "star-filled", ("star", "filled", None)),
            ("ion", "color-fill-sharp", ("color-fill", "sharp", None)),
            ("codicon", "search-compact", ("search", "compact", None)),
        ]
        for key, name, expected in cases:
            with self.subTest(key=key):
                self.assertEqual(builder.normalize(key, name), expected)

    def test_default_viewbox(self):
        self.assertEqual(renderer.vector({}, {"body": ""})[1:], (16, 16))
        self.assertEqual(renderer.vector({}, {"body": "", "width": 20})[1:], (20, 16))

    def test_names(self):
        self.assertEqual(
            builder.normalize("fluent", "arrow-rotate-20-regular"),
            ("arrow-rotate", "regular", 20),
        )
        self.assertEqual(
            builder.normalize("material-symbols", "360-outline-rounded"),
            ("360", "outline-rounded", None),
        )
        self.assertEqual(
            builder.normalize("lucide", "circle-2"), ("circle-2", "outline", None)
        )

    def test_aliases_and_hidden(self):
        data = {
            "width": 24,
            "height": 24,
            "icons": {"x": {"body": ""}, "old": {"hidden": True}},
            "aliases": {"cancel": {"parent": "x"}},
        }
        (row,) = builder.entries("lucide", data, {"x": "hash"})
        self.assertEqual(row["name"], "xmark")
        self.assertEqual(row["aliases"], ["cancel", "x"])
        (row,) = builder.entries("ant-design", data, {"x": "hash"})
        self.assertEqual(row["name"], "x-twitter")
        self.assertIn("x", row["aliases"])

    def test_split(self):
        rows = [
            {"id": i, "library": lib, "alpha_sha256": digest}
            for i, (lib, digest) in enumerate(
                [("lucide", "a"), ("ep", "a"), ("lucide", "b")]
            )
        ]
        builder.partition(rows)
        self.assertEqual([r["split"] for r in rows], ["duplicate", "train", "val"])
        self.assertEqual(rows[0]["duplicate_of"], 1)

    def test_render_and_check(self):
        svg, w, h = renderer.vector(
            {"width": 20, "height": 20},
            {"width": 10, "body": '<rect width="10" height="20" fill="currentColor"/>'},
        )
        self.assertEqual((w, h), (10, 20))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(renderer, "OUT", Path(tmp)),
            patch.object(renderer, "SIZES", (16,)),
        ):
            for folder in ("svg/test", "icons/test/16"):
                (Path(tmp) / folder).mkdir(parents=True)
            job = ("test", "rect", svg)
            self.assertEqual(
                renderer.render((*job, False)), renderer.render((*job, True))
            )
            target = Path(tmp) / "icons/test/16/rect.png"
            target.write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                renderer.render((*job, True))
            with self.assertRaises(ValueError):
                builder.fetch(target, "unused", "bad", True)
