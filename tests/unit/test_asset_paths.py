"""Check path overrides and the catalog renderer without modifying installed assets."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from iconlens.core.paths import resolve_icon_assets
from iconlens.core.settings import load_settings
from iconlens.data import build_icons


class AssetPathTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name) / "repo"
        configs = self.root / "configs"
        configs.mkdir(parents=True)
        (configs / "defaults.toml").write_text(
            '[paths]\nicon_assets = "vendor/icons"\n[inference]\nconfidence = 0.18\n',
            encoding="utf8",
        )
        self.local = configs / "local.toml"

    def configured(self):
        settings = load_settings(self.root)
        self.assertEqual(settings["inference"]["confidence"], 0.18)
        return resolve_icon_assets(self.root, settings["paths"]["icon_assets"])

    def test_default_and_relative_override(self):
        self.assertEqual(self.configured(), self.root / "vendor/icons")
        self.local.write_text('[paths]\nicon_assets = "local icons"', encoding="utf8")
        self.assertEqual(self.configured(), self.root / "local icons")

    def test_empty_value(self):
        self.local.write_text('[paths]\nicon_assets = ""', encoding="utf8")
        with self.assertRaisesRegex(ValueError, "icon_assets"):
            self.configured()

    def test_external_assets(self):
        assets = self.root.parent / "external assets"
        self.local.write_text(
            "[paths]\nicon_assets = " + json.dumps(str(assets)), encoding="utf8"
        )
        self.assertEqual(self.configured(), assets)
        (assets / "metadata").mkdir(parents=True)
        (assets / "metadata/icon-families.json").write_text(
            '{"box":{"unicode":"25a0"}}', encoding="utf8"
        )
        svg = assets / "svgs/solid/box.svg"
        svg.parent.mkdir(parents=True)
        svg.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8"><rect width="8" height="8"/></svg>',
            encoding="utf8",
        )
        with (
            patch.object(build_icons, "ICON_ASSETS", self.configured()),
            patch.object(build_icons, "ROOT", self.root),
            patch.object(build_icons, "SIZES", (16,)),
        ):
            (row,) = build_icons.entries()
            self.assertEqual(row["svg"], "svgs/solid/box.svg")
            target = self.root / row["png"].format(size=16)
            target.parent.mkdir(parents=True)
            build_icons.render(row)
            self.assertTrue(target.is_file())
            original = target.read_bytes()
            target.unlink()
            build_icons.render({**row, "svg": "old/location/" + row["svg"]})
            self.assertEqual(target.read_bytes(), original)
