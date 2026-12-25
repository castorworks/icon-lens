"""Version selection integration tests using an isolated, disposable registry."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from iconlens.api.studio_server import create_app
from iconlens.data.review_split import write_json
from iconlens.versions.model_versions import BASE, Conflict, Versions


class VersionTests(unittest.TestCase):
    def setUp(self):
        cleanup = TemporaryDirectory()
        self.addCleanup(cleanup.cleanup)
        self.root = Path(cleanup.name) / "experiments"
        for key in ("run-first", "run-next", "run-incomplete"):
            folder = self.root / key
            write_json(
                folder / "status.json", {"id": key, "started": 12, "status": "done"}
            )
            (folder / "weights").mkdir()
            for source in BASE:
                (folder / "weights" / source.name).write_bytes(b"test")
        self.loader = Mock(side_effect=lambda *args, **kwargs: Mock())
        self.manager = Versions(self.root, self.loader)

    def test_switch_and_restart(self):
        self.assertEqual(self.manager.describe()["active"], "stock")
        self.manager.change("run-first", 0)
        self.manager.change("run-next", 1)
        resumed = Versions(self.root, self.loader)
        self.assertEqual(resumed.get()[1], "run-next")
        self.assertEqual(resumed.change(None, 2, True)["active"], "run-first")
        self.assertEqual(resumed.change(None, 3, True)["active"], "stock")
        with self.assertRaises(ValueError):
            resumed.change(None, 4, True)
        self.assertEqual(len(resumed.describe()["events"]), 4)
        with self.assertRaises(Conflict):
            self.manager.change("run-next", 1)
        self.assertEqual(self.manager.get()[1], "stock")

    def test_atomic_failure(self):
        self.manager.change("run-first", 0)
        original = self.manager.get()[0]
        (self.root / "run-incomplete" / "weights" / BASE[1].name).unlink()
        for key in ("run-incomplete", "../run-first", "run-missing", None):
            with self.assertRaises(ValueError):
                self.manager.change(key, 1)
        with (
            patch("iconlens.versions.model_versions.write_json", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            self.manager.change("stock", 1)
        self.loader.side_effect = RuntimeError("broken weights")
        with self.assertRaises(ValueError):
            self.manager.change("run-next", 1)
        self.assertIs(self.manager.get()[0], original)
        self.assertEqual(self.manager.describe()["active"], "run-first")
        self.assertEqual(self.manager.describe()["revision"], 1)

    def test_startup_recovery(self):
        self.manager.change("run-next", 0)
        (self.root / "run-next" / "weights" / BASE[0].name).unlink()
        resumed = Versions(self.root, self.loader)
        self.assertEqual(resumed.get()[1], "stock")
        self.assertTrue(resumed.describe()["warning"])

    def test_api(self):
        with patch("iconlens.api.studio_server.ScreenDetector", self.loader):
            c = create_app(
                self.root.parent / "reviews", experiments=self.root
            ).test_client()
        headers = {"X-IconLens": "1", "Origin": "http://localhost"}
        payload = {"id": "run-first", "revision": 0}
        url = "/api/models/activate"
        self.assertEqual(c.post(url, json=payload).status_code, 403)
        self.assertEqual(
            c.post(url, headers=headers, json=payload).json["active"], "run-first"
        )
        self.assertEqual(c.post(url, headers=headers, json=payload).status_code, 409)
        self.assertEqual(c.get("/api/training").json["versions"]["previous"], "stock")
        with patch(
            "iconlens.api.training_api.run_training", return_value={"status": "running"}
        ) as launch:
            c.post("/api/training", headers=headers)
            self.assertEqual(
                launch.call_args.args[3],
                tuple(self.root / "run-first" / "weights" / f.name for f in BASE),
            )
        self.assertEqual(
            c.post("/api/models/rollback", headers=headers, json={"revision": 1}).json[
                "active"
            ],
            "stock",
        )
        data = json.loads((self.root / "default.json").read_text(encoding="utf8"))
        self.assertEqual(data["events"][-1]["action"], "rollback")
