"""Shared-cohort isolation, ranking policy, failure and stale activation checks."""

import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock

from PIL import Image

from iconlens.api.studio_server import create_app
from iconlens.data.review_split import write_json
from iconlens.evaluation.leaderboard import Leaderboard, plan, rank
from iconlens.versions.model_versions import BASE


def row(key, recall, overall, precision=1, center=0):
    return {
        "id": key,
        "recall": recall,
        "overall": overall,
        "precision": precision,
        "center": center,
        "extra": 0,
    }


class LeaderboardTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.store = self.base / "reviews"
        self.root = self.base / "experiments"
        self.icon = {
            "bbox": [2, 3, 10, 11],
            "name": "house",
            "confidence": 0.88,
            "center": [6, 7],
        }
        for i, key in enumerate(("train", "used", "test1", "test2")):
            path = self.store / key
            path.mkdir(parents=True)
            Image.new("RGB", (20, 20), (i, 0, 0)).save(path / "screen.png")
            write_json(
                path / "annotations.json",
                {
                    "confirmed": True,
                    "split": "train" if i == 0 else "test",
                    "icons": [self.icon],
                    "filename": "snapshot.png",
                    "revision": 1,
                },
            )
        for name in ("run-candidate", "run-broken", "run-unfinished"):
            run = self.root / name
            write_json(
                run / "status.json",
                {
                    "id": name,
                    "started": 1,
                    "status": "failed" if name.endswith("unfinished") else "done",
                },
            )
            write_json(
                run / "snapshot/manifest.json", [{"id": "used", "split": "train"}]
            )
            if name != "run-broken":
                (run / "weights").mkdir()
                for item in BASE:
                    (run / "weights" / item.name).write_bytes(b"mock")

    def test_policy(self):
        rows = [row("a", 1, 0.6), row("b", 0.95, 0.85, 0.8), row("c", 0.94, 0.86, 0.9)]
        self.assertEqual(rank(rows, "a"), "c")
        self.assertEqual([r["score"] for r in rows], [0.9, 0.9, 0.8])
        self.assertEqual(rank([row("a", 1, None), row("b", 1, None)], "b"), "b")
        self.assertIsNone(rank([row("a", None, None)], "a"))
        self.assertIsNone(rank([row("a", 0, 0)], "a"))
        self.assertIsNone(rank([], "a"))

    def test_unified_cohort(self):
        meta, _, records, keys = plan(self.root, self.store)
        self.assertEqual([r["id"] for r in records], ["test1", "test2"])
        self.assertEqual(meta["excluded"], 1)
        self.assertEqual(set(keys), {"stock", "run-candidate", "run-broken"})
        self.assertIsNone(keys["run-broken"])

    def test_freeze_and_reject_stale(self):
        inputs = []
        waiting = Event()

        def loader(weights, features):
            def predict(img):
                inputs.append(img.getpixel((0, 0))[0])
                waiting.wait(10)
                return {"icons": [self.icon] if weights != BASE[0] else []}

            model = Mock()
            model.predict.side_effect = predict
            return model

        board = Leaderboard(self.root, self.store, loader)
        with self.assertLogs("iconlens.evaluation.leaderboard", level="ERROR"):
            batch = board.start("stock")
            client = create_app(self.store, Mock(), experiments=self.root).test_client()
            headers = {"X-IconLens": "1", "Origin": "http://localhost"}
            self.assertEqual(
                client.post("/api/leaderboard", headers=headers).status_code, 409
            )
            path = self.store / "test1" / "annotations.json"
            record = json.loads(path.read_text())
            record.update(revision=2, icons=[])
            write_json(path, record)
            waiting.set()
            for _ in range(150):
                if board.status()["job"]["status"] != "running":
                    break
                time.sleep(0.04)
        result = board.status()
        self.assertTrue(result["stale"])
        self.assertEqual(result["job"]["report"]["recommended"], "run-candidate")
        self.assertEqual(inputs, [2, 3, 2, 3])
        self.assertEqual(result["job"]["report"]["rows"][0]["correct"], 2)
        self.assertEqual(result["job"]["report"]["failed"][0]["id"], "run-broken")
        self.assertEqual(
            client.post(
                "/api/models/activate",
                json={"revision": 0, "id": "run-candidate", "ranking": batch},
                headers=headers,
            ).status_code,
            409,
        )
        self.assertFalse((self.root / "default.json").exists())

    def test_empty(self):
        board = Leaderboard(self.root, self.base / "no-labels")
        with self.assertRaises(ValueError):
            board.start("stock")
        self.assertEqual(board.status()["job"]["status"], "idle")
