"""Server-side review tests with a disposable journal and simulated provider."""

import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask

from iconlens.api import vision_review as vision
from iconlens.api.semantic_api import register_semantics
from iconlens.data.semantic_review import read_log


def variant(name, suffix):
    return {
        "id": "lib:" + suffix,
        "library": "lib",
        "name": name,
        "style": "outline",
        "original_name": suffix,
        "base_name": suffix,
        "aliases": [suffix],
        "png": "not-requested",
    }


class JobTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "decisions.json"
        self.rows = [variant("one", "a"), variant("one", "b"), variant("two", "c")]
        self.client = self.make_client()
        provider = patch.object(vision, "request_review")
        self.request = provider.start()
        self.addCleanup(provider.stop)
        self.request.side_effect = self.confirm

    def make_client(self):
        app = Flask(__name__)
        app.register_error_handler(ValueError, lambda e: (str(e), 400))
        register_semantics(app, self.path, lambda: self.rows)
        return app.test_client()

    def confirm(self, groups, rows, **kw):
        kw["meter"].update(
            sent=True,
            input=100,
            output=50,
            cached=20,
            amount=0.012,
            currency="CNY",
            kind="estimated",
        )
        return {"action": "confirm", "confidence": 0.99, "reason": "一致"}

    def manage(self, action, **extra):
        response = self.client.post(
            "/api/semantics/jobs",
            json={
                "action": action,
                "id": getattr(self, "job_id", None),
                "revision": 0,
                **extra,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.job_id = response.json["id"]

    def wait(self, state="done"):
        for _ in range(500):
            j = self.client.get("/api/semantics/jobs?id=" + self.job_id).json["job"]
            if j["state"] == state:
                return j
            time.sleep(0.025)
        self.fail(str(j))

    def test_auto_move_and_undo(self):
        def move(groups, rows, **kw):
            result = self.confirm(groups, rows, **kw)
            if groups[0]["name"] == "one":
                number = 1 if kw["second"] else 2
                self.assertEqual(rows[number - 1]["id"], "lib:b")
                result.update(action="split", numbers=[number], target="two")
            return result

        self.request.side_effect = move
        self.manage("create", names=["one", "two"], correct=True)
        j = self.wait()
        self.assertEqual((j["applied"], j["reviewed"], j["failed"]), (1, 2, 0))
        self.assertEqual(j["usage"]["input"], 400)
        self.assertAlmostEqual(j["costs"][0]["amount"], 0.048)
        self.assertEqual(read_log(self.path)["events"][0]["action"], "move")
        self.assertEqual(
            self.client.get("/api/semantics/detail?name=two").json["count"], 2
        )
        self.assertEqual(
            self.client.post(
                "/api/semantics", json={"action": "undo", "revision": 1}
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.get("/api/semantics/detail?name=one").json["count"], 2
        )

    def test_disagreement(self):
        def disagree(groups, rows, **kw):
            result = self.confirm(groups, rows, **kw)
            if groups[0]["name"] == "one":
                result.update(action="move", numbers=[1], target="two")
            return result

        self.request.side_effect = disagree
        self.manage("create", names=["one", "two"], correct=True)
        j = self.wait()
        self.assertEqual(j["disagreements"], 1)
        self.assertEqual(j["items"][0]["result"]["action"], "manual")
        self.assertFalse(self.path.exists())

    def test_pause_and_recover(self):
        started = threading.Event()
        complete = threading.Event()

        def block(*args, **kwargs):
            started.set()
            complete.wait(4)
            return self.confirm(*args, **kwargs)

        self.request.side_effect = block
        self.manage("create", query={"status": "pending"}, expected=2, double=True)
        self.assertTrue(started.wait(3))
        self.manage("pause")
        complete.set()
        self.assertEqual(self.wait("paused")["initial"], 1)
        self.client = self.make_client()
        with sqlite3.connect(self.path.parent / "jobs.sqlite3") as db:
            db.execute("update jobs set state='running'")
        db.close()
        self.wait("paused")
        self.manage("resume")
        self.assertEqual(self.wait()["reviewed"], 2)
        self.assertEqual(self.request.call_count, 4)

    def test_retries_and_failed_only(self):
        def fail(groups, rows, **kw):
            result = self.confirm(groups, rows, **kw)
            if groups[0]["name"] == "two" and kw["second"]:
                raise vision.GatewayError("格式错误")
            return result

        self.request.side_effect = fail
        self.manage("create", names=["one", "two"], double=True)
        j = self.wait()
        self.assertEqual(
            (j["failed"], j["usage"]["calls"], j["usage"]["retries"]), (1, 6, 2)
        )
        self.request.side_effect = self.confirm
        self.manage("retry")
        j = self.wait()
        self.assertEqual((j["done"], j["usage"]["calls"]), (2, 7))

    def test_cache_and_auth(self):
        self.request.side_effect = vision.GatewayError("密钥无效", False)
        self.manage("create", names=["one"])
        self.assertEqual(self.wait("paused")["usage"]["calls"], 0)
        self.request.side_effect = self.confirm
        self.manage("resume")
        self.wait()
        self.manage("create", names=["one"], double=True)
        j = self.wait()
        self.assertEqual((j["reused"], j["usage"]["calls"]), (1, 1))

    def test_billing(self):
        rates = {"input": 10, "cached": 1, "output": 20, "currency": "CNY"}
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 40},
        }
        self.assertEqual(vision.billing({"usage": usage}, rates)["amount"], 0.00104)
        self.assertNotIn("kind", vision.billing({"usage": usage}, None))
        usage.update(cost=0.1, currency="USD")
        self.assertEqual(vision.billing({"usage": usage}, rates)["kind"], "reported")

    def test_reprice_after_finish(self):
        def metered(groups, rows, **kw):
            result = self.confirm(groups, rows, **kw)
            if kw["second"]:
                kw["meter"].update(kind="reported", currency="USD", amount=0.7)
            return result

        self.request.side_effect = metered
        self.manage("create", names=["one"], double=True)
        self.wait()
        self.manage(
            "price", rates={"input": 10, "cached": 1, "output": 20, "currency": "CNY"}
        )
        job = self.wait()
        self.assertEqual(self.request.call_count, 2)
        self.assertEqual(
            {r["currency"]: r["amount"] for r in job["costs"]},
            {"USD": 0.7, "CNY": 0.00182},
        )

    def test_cancel_no_mutation(self):
        started = threading.Event()
        release = threading.Event()

        def delayed(*args, **kwargs):
            started.set()
            release.wait(3)
            return self.confirm(*args, **kwargs)

        self.request.side_effect = delayed
        self.manage("create", names=["one", "two"], auto=True)
        self.assertTrue(started.wait(3))
        self.manage("cancel")
        release.set()
        for _ in range(100):
            if self.wait("cancelled")["initial"]:
                break
            time.sleep(0.02)
        self.assertEqual(self.request.call_count, 1)
        self.assertFalse(self.path.exists())
