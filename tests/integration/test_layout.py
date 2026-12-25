"""CLI, static assets and subprocess paths."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from iconlens.api.studio_server import create_app
from iconlens.core.paths import CATALOG, ICON_ASSETS, PRETRAINED, ROOT
from iconlens.recognition.icon_features import WEIGHTS
from iconlens.versions.model_versions import BASE


class LayoutTests(unittest.TestCase):
    def test_cli_outside_project(self):
        with TemporaryDirectory() as temp:
            for command, args in [
                ("studio_server", ["--help"]),
                ("retrain_reviews", ["--help"]),
                ("train_detector", ["--help"]),
                ("train_features", ["--help"]),
                ("expand_features", ["--help"]),
                ("recognize", ["lookup", "home", "--size", "24"]),
            ]:
                with self.subTest(command=command):
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "scripts/run.py"), command, *args],
                        cwd=temp,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=90,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(
                        "house" if command == "recognize" else "usage:",
                        result.stdout.lower(),
                    )

    def test_studio_assets(self):
        with TemporaryDirectory() as tmp:
            app = create_app(Path(tmp) / "reviews")
            with app.test_client() as client:
                for url in [
                    "/",
                    "/assets/app.js",
                    "/assets/lab.js",
                    "/assets/style.css",
                    "/assets/lab.css",
                ]:
                    with client.get(url) as response:
                        self.assertEqual(response.status_code, 200, url)

    def test_stock_paths(self):
        self.assertEqual(BASE[1], WEIGHTS)
        for path in [
            *BASE,
            CATALOG,
            PRETRAINED,
            ICON_ASSETS / "metadata/icon-families.json",
        ]:
            self.assertTrue(path.is_file(), path)
