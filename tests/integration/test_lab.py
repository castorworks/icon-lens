import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from PIL import Image

from iconlens.api.studio_server import create_app
from iconlens.data.review_split import records, snapshot, training_records
from iconlens.training.retrain_reviews import match, metrics


class LabTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Path(temp.name) / "reviews"
        detector = Mock()
        detector.predict.return_value = {"icons": [], "width": 16, "height": 16}
        self.capture = Mock(side_effect=lambda: Image.new("RGB", (16, 16)))
        self.client = create_app(
            self.store, detector, capture=self.capture
        ).test_client()
        self.headers = {"X-IconLens": "1", "Origin": "http://localhost"}

    def post(self, endpoint, n, data=None):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (n, 0, 0)).save(buf, format="PNG")
        buf.seek(0)
        body = {"image": (buf, "pic.png")}
        if data:
            body["data"] = json.dumps(data)
        return self.client.post("/api/" + endpoint, headers=self.headers, data=body)

    def save(self, n):
        record = self.post("detect", n).get_json()
        record.update(confirmed=True, icons=[{"name": "house", "bbox": [1, 2, 6, 10]}])
        return self.post("save", n, record).get_json()

    def test_partition_and_revision(self):
        for n in range(10):
            self.save(n)
        self.assertEqual([r["split"] for r in records(self.store)].count("test"), 2)
        row = self.save(1)
        self.assertEqual(row["revision"], 2)
        self.assertEqual(row["split"], "test")
        self.assertEqual(row["icons"][0]["center"], [3.5, 6])
        dest = self.store.parent / "snapshot"
        snapshot(self.store, dest)
        self.save(1)
        self.assertEqual(
            json.loads((dest / "test" / row["id"] / "annotations.json").read_text())[
                "revision"
            ],
            2,
        )
        train = {r["id"] for _, r in training_records(self.store)}
        self.assertEqual(len(train), 8)
        self.assertNotIn(row["id"], train)
        self.assertSetEqual(train, {p.name for p in (dest / "train").iterdir()})
        self.assertEqual(self.client.get("/api/training").json["named"], 8)

    def test_local_capture_and_empty_training(self):
        self.assertEqual(self.client.post("/api/capture").status_code, 403)
        self.assertEqual(
            self.client.post(
                "/api/capture", headers={**self.headers, "Origin": "http://elsewhere"}
            ).status_code,
            403,
        )
        self.capture.assert_not_called()
        self.assertEqual(
            self.client.post("/api/capture", headers=self.headers).mimetype, "image/png"
        )
        self.capture.assert_called_once()
        self.assertFalse(self.store.exists())
        self.assertEqual(
            self.client.post("/api/training", headers=self.headers).status_code, 400
        )
        self.assertEqual(self.client.get("/api/training").json["runs"], [])

    def test_metrics(self):
        icon = {
            "bbox": [10, 20, 30, 40],
            "name": "house",
            "center": [20, 30],
            "confidence": 0.95,
        }
        data = metrics(match([icon], [icon, icon]))
        self.assertEqual(data["precision"], 0.5)
        self.assertEqual(data["recall"], 1)
        self.assertEqual(data["center"], 0)
        self.assertIsNone(
            metrics(match([{**icon, "name": "unknown"}], [icon]))["accuracy"]
        )
        self.assertEqual(metrics(match([icon], []))["missed"], 1)
        self.assertEqual(
            metrics(match([icon], [{**icon, "name": "star"}]))["accuracy"], 0
        )
