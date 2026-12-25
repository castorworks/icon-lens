"""Isolated semantic review and index regression tests."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from flask import Flask
from PIL import Image

from iconlens.api import vision_review as vision
from iconlens.api.semantic_api import register_semantics
from iconlens.data import build_semantics as compiler
from iconlens.data.semantic_review import Review, read_log
from iconlens.recognition.recognize import Gallery


class SemanticReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.log = self.folder / "review/decisions.json"
        self.rows = []
        for style, name in [("solid", "gear"), ("regular", "gear"), ("solid", "house")]:
            icon = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
            icon.paste((0, 0, 0, 255), (5, 6, 22, 25))
            file = self.folder / f"{style}-{name}.png"
            icon.save(file)
            self.rows.append(
                compiler.convert(
                    {
                        "name": name,
                        "style": style,
                        "aliases": [],
                        "png": file.as_posix(),
                    },
                    True,
                )
            )
        self.client = self.app().test_client()

    def app(self):
        app = Flask(__name__)
        app.register_error_handler(ValueError, lambda e: (str(e), 400))
        register_semantics(app, self.log, lambda: self.rows)
        return app

    def post(self, revision, action, names, **kwargs):
        return self.client.post(
            "/api/semantics",
            json={"revision": revision, "action": action, "names": names, **kwargs},
        )

    def call_vision(self, name="gear", **kwargs):
        return self.client.post(
            "/api/semantics/vision", json={"revision": 0, "name": name, **kwargs}
        )

    @patch.object(vision, "request_review")
    def test_vision_cache_and_auto_confirm(self, request):
        request.return_value = {
            "action": "confirm",
            "confidence": 0.97,
            "reason": "均为齿轮",
        }
        self.assertFalse(self.call_vision().json["reused"])
        self.assertFalse(self.log.exists())
        self.assertTrue(self.call_vision().json["reused"])
        request.assert_called_once()
        self.assertEqual(
            self.post(0, "vision-confirm", ["gear", "house"]).status_code, 409
        )
        self.assertFalse(self.log.exists())
        self.assertEqual(self.post(0, "vision-confirm", ["gear"]).status_code, 200)
        self.assertEqual(
            read_log(self.log)["events"][0]["vision"]["gear"]["model"], "deepseek-flash"
        )
        self.assertEqual(self.call_vision().status_code, 409)
        self.assertEqual(self.post(1, "undo", []).status_code, 200)
        self.assertEqual(self.client.get("/api/semantics").json["confirmed"], 0)

    @patch.object(vision, "request_review")
    def test_vision_rejects_unsafe_actions(self, request):
        request.return_value = {
            "action": "confirm",
            "confidence": 0.92,
            "reason": "图案一致",
        }
        self.assertEqual(self.call_vision().status_code, 200)
        self.assertEqual(self.post(0, "vision-confirm", ["gear"]).status_code, 409)
        request.return_value.update(
            action="split", numbers=[3], target="gear-other", zh="其他"
        )
        self.assertEqual(self.call_vision(compare=["house"]).status_code, 502)
        request.return_value.update(numbers=[1])
        reply = self.call_vision(compare=["house"]).json
        self.assertEqual(reply["proposal"]["ids"], ["fa:solid:gear"])
        request.return_value.update(action="merge", target="missing")
        self.assertEqual(self.call_vision(force=True).status_code, 502)
        request.return_value.update(target="house")
        self.assertEqual(
            self.call_vision(compare=["house"], force=True).json["proposal"]["names"],
            ["gear", "house"],
        )
        self.assertFalse(self.log.exists())
        self.post(0, "rename", ["house"], target="new-house")
        self.assertIsNone(
            self.client.get("/api/semantics/detail?name=gear").json["vision"]
        )

    @patch.object(vision, "api_key", return_value="test-credential")
    @patch.object(vision.requests, "post")
    def test_gateway_shape_and_errors(self, post, key):
        with patch.object(vision, "sheet", return_value="data:image/png;base64,AAA"):
            post.return_value.status_code = 200
            post.return_value.json.return_value = {
                "choices": [{"message": {"content": "invalid"}}]
            }
            self.assertEqual(self.call_vision().status_code, 502)
            options = post.call_args.kwargs
            self.assertFalse(options["allow_redirects"])
            self.assertEqual(
                options["json"]["messages"][1]["content"][1]["type"], "image_url"
            )
            post.return_value.status_code = 401
            reply = self.call_vision()
            self.assertEqual(reply.status_code, 502)
            self.assertNotIn(key.return_value, reply.text)

    def test_decisions_survive_restart_and_export(self):
        self.assertEqual(self.post(0, "confirm", ["gear", "house"]).status_code, 200)
        self.assertEqual(
            self.post(
                1,
                "split",
                ["gear"],
                target="new-gear",
                ids=["fa:regular:gear"],
                zh="新齿轮",
            ).status_code,
            200,
        )
        self.assertEqual(
            self.post(
                2, "rename", ["new-gear"], target="gear-two", zh="齿轮二"
            ).status_code,
            200,
        )
        other = self.app().test_client()
        self.assertEqual(other.get("/api/semantics?status=confirmed").json["total"], 1)
        self.assertEqual(
            other.get("/api/semantics?q=new-gear").json["items"][0]["zh"], "齿轮二"
        )
        self.assertEqual(
            self.post(3, "merge", ["gear-two", "house"], target="house").status_code,
            200,
        )
        self.assertEqual(self.post(4, "confirm", ["house", "gear"]).status_code, 200)
        out = self.folder / "export"
        with (
            patch.object(compiler, "OUT", out),
            patch.object(compiler, "read_log", return_value=read_log(self.log)),
            patch.object(compiler, "load_rows", return_value=self.rows),
        ):
            compiler.build()
        d = json.loads((out / "dictionary.json").read_bytes())
        self.assertTrue(d["concepts"]["house"]["confirmed"])
        self.assertEqual(compiler.resolve(d, "fa:gear"), ["gear", "house"])
        self.assertEqual(compiler.resolve(d, "fa:regular:gear"), ["house"])
        self.assertEqual(compiler.resolve(d, "齿轮二"), ["house"])
        self.assertEqual(compiler.resolve(d, "new-gear"), ["house"])
        self.assertEqual(len(Gallery(out / "index.npz").vectors), 3)
        self.assertEqual(self.post(5, "undo", []).status_code, 200)
        self.assertEqual(other.get("/api/semantics").json["confirmed"], 0)
        self.assertEqual(self.post(6, "undo", []).status_code, 200)
        self.assertEqual(other.get("/api/semantics").json["all"], 3)
        self.assertEqual(self.rows[1]["name"], "gear")

    def test_invalid_actions_are_atomic(self):
        self.assertEqual(
            self.post(0, "rename", ["gear"], target="house").status_code, 400
        )
        self.assertEqual(self.post(0, "confirm", ["gear", "missing"]).status_code, 400)
        self.assertEqual(
            self.post(0, "merge", ["gear", "house"], target="unknown").status_code, 400
        )
        for ids in ([], ["fa:solid:house"], ["fa:solid:gear", "fa:regular:gear"]):
            self.assertEqual(
                self.post(0, "split", ["gear"], target="new-gear", ids=ids).status_code,
                400,
            )
        self.assertFalse(self.log.exists())
        self.assertEqual(self.post(0, "confirm", ["gear"]).status_code, 200)
        self.assertEqual(self.post(0, "undo", []).status_code, 409)
        self.assertEqual(
            self.client.get("/api/semantics/icon?id=../bad").status_code, 404
        )
        with self.assertRaises(ValueError):
            Review(self.rows[1:], read_log(self.log)["events"])
