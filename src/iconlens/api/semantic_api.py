"""Studio semantic review endpoints. User edits never write to upstream catalogs."""

import hashlib
import json
import subprocess
import sys
import threading
from collections import defaultdict
from copy import copy

from filelock import FileLock
from flask import abort, jsonify, request, send_file

from iconlens.api import vision_review as vision
from iconlens.api.vision_jobs import ReviewJobs, register_jobs
from iconlens.core.paths import ROOT
from iconlens.data.build_semantics import load_rows
from iconlens.data.review_split import write_json
from iconlens.data.semantic_review import JOURNAL, Review, read_log
from iconlens.data.semantics import OUT, token


class Workspace:
    def __init__(self, rows, log):
        self.rows = rows
        self.images = {r["id"]: r["png"] for r in rows}
        self.review = Review(rows, log["events"])
        self.log = log
        self.libraries = list(dict.fromkeys(r["library"] for r in rows))
        self.items = None

    def refresh(self):
        terms = defaultdict(set)
        self.items = {}
        for name, group in self.review.groups.items():
            label = self.review.labels.get(name, {})
            aliases = {a for r in group for a in r["aliases"]}
            words = {name, *aliases, *label.get("keywords", [])}
            if label.get("zh"):
                words.add(label["zh"])
            for word in words:
                terms[word].add(name)
            libs = {r["library"] for r in group}
            search = "\n".join([*words, *(r["id"] for r in group)]).casefold()
            self.items[name] = {
                "name": name,
                "zh": label.get("zh", ""),
                "count": len(group),
                "coverage": len(libs),
                "libs": libs,
                "search": search,
                "conflicts": [],
            }
        for word, matches in terms.items():
            if len(matches) > 1:
                for name in matches:
                    self.items[name]["conflicts"].append(word)
        self.order = sorted(
            self.items,
            key=lambda n: (-self.items[n]["coverage"], n != "magnifying-glass", n),
        )

    def summary(self, name):
        r = self.items[name]
        return {
            "name": name,
            "zh": r["zh"],
            "count": r["count"],
            "coverage": r["coverage"],
            "ambiguous": bool(r["conflicts"]),
            "confirmed": name in self.review.confirmed,
        }

    def matching(self, query):
        if self.items is None:
            self.refresh()
        term = token(query.get("q", ""))
        status = query.get("status", "all")
        lib = query.get("library", "")

        def matches(n):
            item = self.items[n]
            if (lib and lib not in item["libs"]) or (
                term and term not in item["search"]
            ):
                return False
            return (
                status == "all"
                or status == "pending"
                and n not in self.review.confirmed
                or status == "confirmed"
                and n in self.review.confirmed
                or status == "ambiguous"
                and item["conflicts"]
                or status == "cross"
                and item["coverage"] > 1
            )

        result = [name for name in self.order if matches(name)]
        if term:
            result.sort(
                key=lambda n: (
                    n != term and self.items[n]["zh"] != term,
                    term not in self.items[n]["search"].split("\n"),
                    not n.startswith(term),
                )
            )
        return result

    def page(self, query):
        result = self.matching(query)
        offset = max(0, int(query.get("offset", 0)))
        batch = result[offset : offset + 40]
        return {
            "items": [self.summary(n) for n in batch],
            "total": len(result),
            "libraries": self.libraries,
            "all": len(self.items),
            "confirmed": len(self.review.confirmed),
            "revision": self.log["revision"],
            "last": self.log["events"][-1] if self.log["events"] else None,
        }

    def detail(self, name):
        if self.items is None:
            self.refresh()
        if name not in self.items:
            abort(404, "语义不存在，请刷新")
        group = self.review.groups[name]
        return dict(
            **self.summary(name),
            revision=self.log["revision"],
            category=self.review.labels.get(name, {}).get("category", ""),
            conflicts=sorted(self.items[name]["conflicts"]),
            aliases=sorted(
                {a for row in group for a in row["aliases"]}, key=lambda a: (len(a), a)
            ),
            variants=[
                {
                    k: r[k]
                    for k in ("id", "library", "style", "original_name", "base_name")
                }
                for r in group
            ],
        )

    def change(self, payload, path, evidence=None):
        events = self.log["events"].copy()
        if payload.get("action") == "undo":
            if not events:
                raise ValueError("没有可撤销的操作")
            event = events.pop()
            candidate = Review(self.rows, events)
            focus = event["names"][0]
        else:
            event = self.review.prepare(payload)
            if evidence:
                event["vision"] = evidence
            candidate = copy(self.review)
            candidate.groups = self.review.groups.copy()
            candidate.labels = self.review.labels.copy()
            candidate.confirmed = self.review.confirmed.copy()
            candidate.apply(event)
            events.append(event)
            focus = event.get("target", event["names"][0])
        log = {"revision": self.log["revision"] + 1, "events": events}
        write_json(path, log)
        self.log = log
        self.review = candidate
        if event["action"] != "confirm":
            self.items = None
        return focus


def register_semantics(app, path=JOURNAL, loader=load_rows):
    lock = threading.RLock()
    workspace = None
    job = None
    llm_slot = threading.Lock()

    def cache_path(name):
        return (
            path.parent
            / "vision"
            / (hashlib.sha256(name.encode()).hexdigest() + ".json")
        )

    def cached(ws, name):
        file = cache_path(name)
        if not file.exists():
            return None
        result = json.loads(file.read_bytes())
        compare = result["compare"]
        if not all(n in ws.review.groups for n in compare):
            return None
        if vision.snapshot(ws.review, name, compare)[2] != result["signature"]:
            return None
        if "proposal" in result:
            try:
                ws.review.prepare(result["proposal"])
            except ValueError:
                return None
        return result

    def current():
        nonlocal workspace
        log = read_log(path)
        if workspace is None or workspace.log["revision"] != log["revision"]:
            try:
                workspace = Workspace(
                    loader() if workspace is None else workspace.rows, log
                )
            except FileNotFoundError:
                abort(503, "缺少图标目录，请先运行 build_iconify 并准备原库。")
        return workspace

    def publication():
        summary = OUT / "summary.json"
        revision = (
            json.loads(summary.read_bytes()).get("review_revision", 0)
            if summary.exists()
            else -1
        )
        state = "idle"
        if job is not None:
            code = job.poll()
            state = "running" if code is None else ("failed" if code else "idle")
        return {"published": revision, "state": state}

    queue = ReviewJobs(
        path,
        lock,
        current,
        cache_path,
        cached,
        llm_slot,
        lambda: job is not None and job.poll() is None,
    )
    register_jobs(app, queue)

    @app.get("/semantics")
    def semantic_page():
        return app.send_static_file("semantics.html")

    @app.get("/api/semantics")
    def semantic_list():
        with lock:
            return jsonify(**current().page(request.args), **publication())

    @app.get("/api/semantics/status")
    def semantic_status():
        with lock:
            return jsonify(publication())

    @app.get("/api/semantics/detail")
    def semantic_detail():
        with lock:
            ws = current()
            detail = ws.detail(request.args.get("name"))
            return jsonify(**detail, vision=cached(ws, detail["name"]))

    @app.post("/api/semantics/vision")
    def semantic_vision():
        payload = request.get_json()
        if not isinstance(payload, dict) or type(payload.get("revision")) is not int:
            abort(400, "缺少审核版本")
        name = payload.get("name")
        compare = payload.get("compare", [])
        if (
            not isinstance(name, str)
            or not isinstance(compare, list)
            or len(compare) > 3
            or not all(isinstance(n, str) for n in compare)
        ):
            abort(400, "请选择一个语义和最多三个对照组")
        if not llm_slot.acquire(blocking=False):
            abort(409, "模型正在审核，请稍后重试")
        try:
            with lock:
                ws = current()
                if ws.log["revision"] != payload["revision"]:
                    abort(409, "审核版本已改变，请刷新页面")
                groups, rows, signature = vision.snapshot(ws.review, name, compare)
                saved = cached(ws, name)
                if (
                    saved
                    and saved["signature"] == signature
                    and not payload.get("force")
                ):
                    saved["ambiguous"] = ws.detail(name)["ambiguous"]
                    return jsonify(
                        **saved, reused=True, confirmed=name in ws.review.confirmed
                    )
            # No workspace or file lock during remote I/O.
            answer = vision.request_review(groups, rows)
            with lock:
                ws = current()
                if ws.log["revision"] != payload["revision"]:
                    abort(409, "审核期间数据已改变，请重新审核")
                result = vision.suggestion(ws.review, groups, answer)
                result["signature"] = signature
                result["ambiguous"] = ws.detail(name)["ambiguous"]
                write_json(cache_path(name), result)
                return jsonify(
                    **result, reused=False, confirmed=name in ws.review.confirmed
                )
        except vision.GatewayError as exc:
            abort(502, str(exc))
        except OSError:
            abort(500, "读取图标或保存建议失败，请检查数据集和存储空间")
        finally:
            llm_slot.release()

    @app.get("/api/semantics/icon")
    def semantic_icon():
        with lock:
            template = (workspace or current()).images.get(request.args.get("id"))
        if not template:
            abort(404)
        image = (ROOT / template.format(size=64)).resolve()
        if not image.is_relative_to(ROOT / "datasets") or not image.is_file():
            abort(404)
        return send_file(image)

    @app.post("/api/semantics")
    def semantic_action():
        nonlocal job
        payload = request.get_json()
        if not isinstance(payload, dict) or type(payload.get("revision")) is not int:
            abort(400, "请刷新审核页")
        with lock, FileLock(str(path) + ".lock"):
            ws = current()
            if payload["revision"] != ws.log["revision"]:
                abort(409, "其他页面已修改审核结果，请刷新后重试")
            if job is not None and job.poll() is None:
                abort(409, "索引更新中，请稍后再提交")
            if payload.get("action") == "publish":
                if path != JOURNAL:
                    abort(403)
                job = subprocess.Popen(
                    [sys.executable, str(ROOT / "scripts/run.py"), "semantics"],
                    cwd=ROOT,
                )
                return jsonify(state="running")
            evidence = {}
            if payload.get("action") == "vision-confirm":
                names = payload.get("names")
                if not isinstance(names, list) or not 1 <= len(names) <= 40:
                    abort(400, "请选择 1 到 40 个语义")
                for name in names:
                    if not isinstance(name, str) or name not in ws.review.groups:
                        abort(400, "无效语义")
                    record = cached(ws, name)
                    if (
                        not record
                        or record["action"] != "confirm"
                        or record["confidence"] < 0.95
                        or ws.detail(name)["ambiguous"]
                        or name in ws.review.confirmed
                    ):
                        abort(409, "建议已变化或不符合自动确认条件，请重新检查")
                    evidence[name] = {
                        k: record[k]
                        for k in ("model", "confidence", "reason", "signature")
                    }
                payload = {"action": "confirm", "names": names}
            focus = ws.change(payload, path, evidence)
            return jsonify(revision=ws.log["revision"], focus=focus)
