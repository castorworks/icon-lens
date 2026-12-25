"""Persistent Studio batch review. A single server worker checkpoints each pass."""

import json
import math
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from uuid import uuid4

from filelock import FileLock, Timeout
from flask import abort, jsonify, request

from iconlens.api import vision_review as vision
from iconlens.data.review_split import write_json

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, created REAL, updated REAL, state TEXT, config TEXT, message TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS items(
 job TEXT, seq INTEGER, name TEXT, peers TEXT, signature TEXT,
 state TEXT DEFAULT 'pending', first TEXT, second TEXT, result TEXT,
 reused INTEGER DEFAULT 0, error TEXT DEFAULT '', PRIMARY KEY(job,seq));
CREATE INDEX IF NOT EXISTS pending ON items(job,state,seq);
CREATE TABLE IF NOT EXISTS calls(
 job TEXT, seq INTEGER, stage TEXT, attempt INTEGER, started REAL, elapsed REAL,
 input INTEGER, output INTEGER, cached INTEGER, kind TEXT, currency TEXT, amount REAL, error TEXT);
CREATE INDEX IF NOT EXISTS by_job ON calls(job,seq);
"""


def options(payload):
    opts = {
        k: payload.get(k, False) is True for k in ("double", "auto", "correct", "force")
    }
    if opts["correct"]:
        opts["double"] = True
    rates = payload.get("rates")
    if rates is not None:
        if not isinstance(rates, dict) or rates.get("currency") not in (
            "CNY",
            "USD",
            "EUR",
        ):
            raise ValueError("请检查计费币种")
        for key in ("input", "output", "cached"):
            v = rates.get(key)
            if type(v) not in (int, float) or not 0 <= v <= 1e8 or not math.isfinite(v):
                raise ValueError("请填写每百万 Token 的有效单价")
        opts["rates"] = {k: rates[k] for k in ("input", "cached", "output", "currency")}
    return opts


def second_view(groups, rows):
    # The second call has no access to the first response. Resolve its own numbers to stable IDs.
    ordered = []
    remapped = []
    by_id = {r["id"]: r for r in rows}
    for group in groups:
        variants = []
        for _, key in reversed(group["variants"]):
            ordered.append(by_id[key])
            variants.append([len(ordered), key])
        remapped.append({**group, "variants": variants})
    return remapped, ordered


def combine(first, second):
    result = first.copy()
    if second:
        same = first["action"] == second["action"] and first.get(
            "proposal"
        ) == second.get("proposal")
        result.update(
            first=first,
            second=second,
            agreement=same,
            confidence=min(first["confidence"], second["confidence"]),
        )
        if not same:
            result.pop("proposal", None)
            result.update(
                action="manual", reason="两轮结论或目标变体不同，请人工判断。"
            )
    return result


def plan(ws, names, references=None, pairs=None):
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and n in ws.review.groups for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("请选择有效且不重复的语义")
    if references is not None and (
        len(names) != 1
        or not isinstance(references, list)
        or len(references) > 3
        or not all(
            isinstance(n, str) and n in ws.review.groups and n not in names
            for n in references
        )
    ):
        raise ValueError("单项复审的对照组无效")
    if pairs is not None and (
        not isinstance(pairs, dict)
        or set(pairs) != set(names)
        or not all(
            isinstance(p, str) and p != n and pairs.get(p) == n
            for n, p in pairs.items()
        )
    ):
        raise ValueError("对照清单必须在本批中两两配对")
    if ws.items is None:
        ws.refresh()
    related = defaultdict(list)
    for name in names:
        for term in ws.items[name]["conflicts"]:
            related[term].append(name)
    for i, name in enumerate(names):
        if pairs is not None:
            peers = [pairs[name]]
        elif references is not None:
            peers = references
        elif len(names) <= 4:
            peers = [n for n in names if n != name]
        else:
            candidates = dict.fromkeys(
                n
                for t in sorted(ws.items[name]["conflicts"])
                for n in related[t]
                if n != name
            )
            peers = list(candidates)[:3]
        yield i, name, json.dumps(peers), ws.review.signature([name, *peers])


class ReviewJobs:
    def __init__(self, path, lock, current, cache_path, cached, slot, publishing):
        self.path = path
        self.db = path.parent / "jobs.sqlite3"
        self.lock = lock
        self.current = current
        self.cache_path = cache_path
        self.cached = cached
        self.slot = slot
        self.publishing = publishing
        self.thread = None
        self.control = threading.Lock()
        self.wait = threading.Event()
        self.guard = FileLock(str(self.db) + ".worker", thread_local=False)
        self.initialized = False

    @contextmanager
    def connect(self):
        self.db.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.db, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            if not self.initialized:
                db.executescript(SCHEMA)
                self.initialized = True
            with db:
                yield db
        finally:
            db.close()

    def recover(self, db):
        # The OS releases this lock on process death. Never start paid requests on page load.
        if self.thread and self.thread.is_alive():
            return
        try:
            with self.guard.acquire(timeout=0):
                db.execute("""UPDATE jobs SET state='paused',message='服务中断，继续后从上次已保存的步骤恢复'
                        WHERE state IN ('running','pausing')""")
        except Timeout:
            return

    def start(self, body):
        action = body.get("action")
        job = body.get("id")
        if action not in ("create", "pause", "resume", "retry", "cancel", "price"):
            raise ValueError("未知任务操作")
        with self.control:
            with self.connect() as db:
                self.recover(db)
                info = (
                    db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
                    if isinstance(job, str)
                    else None
                )
                if action != "create" and not info:
                    abort(404, "任务不存在")
                if action == "price":
                    if info["state"] in ("running", "pausing"):
                        abort(409, "请先暂停，再调整估算单价")
                    rates = options(body).get("rates")
                    if not rates:
                        raise ValueError("请填写单价")
                    config = json.loads(info["config"])
                    config["rates"] = rates
                    db.execute(
                        "UPDATE jobs SET config=? WHERE id=?", (json.dumps(config), job)
                    )
                    db.execute(
                        """UPDATE calls SET kind='estimated', currency=?,
                        amount=((input-cached)*?+cached*?+output*?)/1000000.0
                        WHERE job=? AND input IS NOT NULL AND COALESCE(kind,'')!='reported'""",
                        (
                            rates["currency"],
                            rates["input"],
                            rates["cached"],
                            rates["output"],
                            job,
                        ),
                    )
                    return job
                if action in ("pause", "cancel"):
                    if info["state"] not in ("running", "pausing", "paused"):
                        abort(409, "当前任务已结束")
                    state = (
                        "cancelled"
                        if action == "cancel"
                        else ("paused" if info["state"] == "paused" else "pausing")
                    )
                    db.execute(
                        "UPDATE jobs SET state=?,updated=? WHERE id=?",
                        (state, time.time(), job),
                    )
                    db.commit()
                    if info["state"] != "paused":
                        self.wait.set()
                    return job
            if self.thread and self.thread.is_alive():
                abort(409, "请先暂停正在运行的任务")
            try:
                self.guard.acquire(timeout=0)
            except Timeout:
                abort(409, "已有后台审核在运行")
            try:
                with self.lock, self.connect() as db:
                    if self.publishing():
                        abort(409, "正在更新统一索引")
                    if action == "create":
                        ws = self.current()
                        if body.get("revision") != ws.log["revision"]:
                            abort(409, "请刷新审核页后创建任务")
                        names = body.get("names")
                        if "query" in body:
                            query = body["query"]
                            if not isinstance(query, dict) or not all(
                                isinstance(query.get(k, ""), str)
                                for k in ("status", "q", "library")
                            ):
                                raise ValueError("筛选参数不正确")
                            names = ws.matching(query)
                            if body.get("expected") != len(names):
                                abort(409, "筛选数量已改变，请刷新")
                        job = uuid4().hex
                        now = time.time()
                        db.execute(
                            "INSERT INTO jobs(id,created,updated,state,config) VALUES(?,?,?,'running',?)",
                            (job, now, now, json.dumps(options(body))),
                        )
                        db.executemany(
                            "INSERT INTO items(job,seq,name,peers,signature) VALUES(?,?,?,?,?)",
                            (
                                (job, *item)
                                for item in plan(
                                    ws, names, body.get("references"), body.get("pairs")
                                )
                            ),
                        )
                    else:
                        if action == "retry":
                            if info["state"] != "done":
                                abort(409, "请在任务结束后重试失败项")
                            if not db.execute(
                                "UPDATE items SET state='pending',error='' WHERE job=? AND state='failed'",
                                (job,),
                            ).rowcount:
                                abort(409, "没有失败项")
                        elif info["state"] != "paused":
                            abort(409, "只能继续已暂停的任务")
                        db.execute(
                            "UPDATE jobs SET state='running',updated=?,message='' WHERE id=?",
                            (time.time(), job),
                        )
                self.wait.clear()
                self.thread = threading.Thread(
                    target=self.run, args=(job,), daemon=True, name="icon-review"
                )
                self.thread.start()
            except BaseException:
                self.guard.release()
                raise
        return job

    def run(self, job):
        try:
            with self.connect() as db:
                opts = json.loads(
                    db.execute("SELECT config FROM jobs WHERE id=?", (job,)).fetchone()[
                        0
                    ]
                )
            while True:
                with self.connect() as db:
                    state = db.execute(
                        "SELECT state FROM jobs WHERE id=?", (job,)
                    ).fetchone()[0]
                    if state != "running":
                        db.execute(
                            "UPDATE jobs SET state='paused',updated=? WHERE id=? AND state='pausing'",
                            (time.time(), job),
                        )
                        return
                    item = db.execute(
                        "SELECT * FROM items WHERE job=? AND state='pending' ORDER BY seq LIMIT 1",
                        (job,),
                    ).fetchone()
                    if not item:
                        db.execute(
                            "UPDATE jobs SET state='done',message='',updated=? WHERE id=?",
                            (time.time(), job),
                        )
                        return
                    db.execute(
                        "UPDATE jobs SET updated=?,message=? WHERE id=?",
                        (
                            time.time(),
                            item["name"]
                            + (
                                " · 初审"
                                if not item["first"]
                                else " · 独立复审"
                                if opts["double"] and not item["second"]
                                else " · 核对结果"
                            ),
                            job,
                        ),
                    )
                try:
                    self.step(item, opts)
                except (OSError, ValueError, vision.GatewayError) as exc:
                    message = (
                        str(exc)
                        if not isinstance(exc, OSError)
                        else "本地图标或缓存读写失败"
                    )
                    with self.connect() as db:
                        if isinstance(exc, vision.GatewayError) and not exc.retryable:
                            db.execute(
                                "UPDATE jobs SET state='paused',message=? WHERE id=? AND state!='cancelled'",
                                (message, job),
                            )
                            return
                        db.execute(
                            "UPDATE items SET state='failed',error=? WHERE job=? AND seq=?",
                            (message, job, item["seq"]),
                        )
        except Exception:
            with self.connect() as db:
                db.execute(
                    "UPDATE jobs SET state='paused',message='后台异常，请检查数据和服务日志' WHERE id=? AND state!='cancelled'",
                    (job,),
                )
            raise
        finally:
            self.guard.release()

    def request(self, item, review, groups, rows, second, opts):
        stage = "second" if second else "first"
        if second:
            groups, rows = second_view(groups, rows)
        for attempt in range(3):
            if self.wait.is_set():
                return None
            meter = {}
            started = time.time()
            error = ""
            with self.connect() as db:
                call = db.execute(
                    "INSERT INTO calls(job,seq,stage,attempt,started) VALUES(?,?,?,?,?)",
                    (item["job"], item["seq"], stage, attempt, started),
                ).lastrowid
            try:
                with self.slot:
                    answer = vision.request_review(
                        groups,
                        rows,
                        second=second,
                        attempt=attempt,
                        meter=meter,
                        rates=opts.get("rates"),
                    )
                return vision.suggestion(review, groups, answer)
            except vision.GatewayError as exc:
                error = str(exc)
                if not exc.retryable or attempt == 2:
                    raise
            finally:
                with self.connect() as db:
                    if meter.get("sent"):
                        db.execute(
                            """UPDATE calls SET elapsed=?,input=?,output=?,cached=?,kind=?,currency=?,amount=?,error=? WHERE rowid=?""",
                            (
                                time.time() - started,
                                *[
                                    meter.get(k)
                                    for k in (
                                        "input",
                                        "output",
                                        "cached",
                                        "kind",
                                        "currency",
                                        "amount",
                                    )
                                ],
                                error,
                                call,
                            ),
                        )
                    else:
                        db.execute("DELETE FROM calls WHERE rowid=?", (call,))
            if self.wait.wait(2 ** (attempt + 1)):
                return None

    def step(self, item, opts):
        job, seq, name = item["job"], item["seq"], item["name"]
        key = (job, seq)
        peers = json.loads(item["peers"])
        with self.lock:
            ws = self.current()
            review = ws.review
            if review.signature([name, *peers]) != item["signature"]:
                raise ValueError("语义成员已变化，请根据新目录重建任务")
            groups, rows, signature = vision.snapshot(review, name, peers)
            first = json.loads(item["first"]) if item["first"] else None
            second = json.loads(item["second"]) if item["second"] else None
            if first and first["signature"] != signature:
                raise ValueError("图标或名称已变化，请重新审核")
            reused = False
            if not first and not opts["force"]:
                saved = self.cached(ws, name)
                if (
                    saved
                    and saved["signature"] == signature
                    and (
                        saved["action"] != "manual"
                        or (opts["double"] and saved.get("first"))
                    )
                ):
                    first = saved.get("first", saved) if opts["double"] else saved
                    reused = True
        if not item["first"]:
            if not first:
                first = self.request(item, review, groups, rows, False, opts)
            if first:
                first["signature"] = signature
                with self.connect() as db:
                    db.execute(
                        "UPDATE items SET first=?,reused=? WHERE job=? AND seq=?",
                        (json.dumps(first), reused, *key),
                    )
            return
        if opts["double"] and not second:
            second = self.request(item, review, groups, rows, True, opts)
            if second:
                with self.connect() as db:
                    db.execute(
                        "UPDATE items SET second=? WHERE job=? AND seq=?",
                        (json.dumps(second), *key),
                    )
            return
        result = combine(first, second)
        with self.lock, FileLock(str(self.path) + ".lock"), self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if (
                db.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()[0]
                != "running"
            ):
                return
            ws = self.current()
            if (
                ws.review.signature([name, *peers]) != item["signature"]
                or vision.snapshot(ws.review, name, peers)[2] != signature
            ):
                raise ValueError("审核期间语义已变化，未应用建议")
            result["ambiguous"] = (
                ws.summary(name)["ambiguous"]
                if ws.items is not None
                else ws.detail(name)["ambiguous"]
            )
            write_json(self.cache_path(name), result)
            proposal = result.get("proposal")
            auto = (
                opts["auto"]
                and result["action"] == "confirm"
                and not result["ambiguous"]
            )
            correct = (
                opts["correct"]
                and result["action"] == "move"
                and result.get("agreement")
            )
            if (
                (auto or correct)
                and proposal
                and result["confidence"] >= 0.95
                and not ws.review.confirmed.intersection(proposal["names"])
            ):
                if self.publishing():
                    raise ValueError("正在发布索引，请稍后重试")
                evidence = {
                    name: {
                        "job": job,
                        "seq": seq,
                        "model": vision.MODEL,
                        "signature": signature,
                        "confidence": result["confidence"],
                        "reason": result["reason"],
                        "second": second,
                    }
                }
                ws.change(proposal, self.path, evidence)
                # Future comparisons in this same batch now need the corrected groups.
                if correct:
                    affected = set(proposal["names"])
                    for future in db.execute(
                        "SELECT seq,name,peers,signature FROM items WHERE job=? AND seq>? AND state='pending' AND first IS NULL",
                        (job, seq),
                    ):
                        members = [future["name"], *json.loads(future["peers"])]
                        if (
                            affected.intersection(members)
                            and review.signature(members) == future["signature"]
                        ):
                            db.execute(
                                "UPDATE items SET signature=? WHERE job=? AND seq=?",
                                (ws.review.signature(members), job, future["seq"]),
                            )
                result["applied"] = True
            db.execute(
                "UPDATE items SET state='done',result=?,error='' WHERE job=? AND seq=?",
                (json.dumps(result), *key),
            )

    def status(self, job, offset, failed=False):
        if not self.db.exists():
            return {"jobs": []}
        with self.control, self.connect() as db:
            self.recover(db)
            history = [
                dict(r)
                for r in db.execute(
                    "SELECT id,created,state FROM jobs ORDER BY created DESC"
                )
            ]
            if not history:
                return {"jobs": []}
            job = job or next(
                (r["id"] for r in history if r["state"] in ("running", "pausing")),
                history[0]["id"],
            )
            rec = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
            if not rec:
                abort(404, "任务不存在")
            data = dict(rec)
            data["config"] = json.loads(data["config"])
            totals = db.execute(
                """SELECT count(*) total, sum(state='done') done, sum(state='failed') failed,
                sum(reused) reused,sum(second IS NOT NULL) reviewed,sum(first IS NOT NULL) initial,
                sum(case when json_extract(result,'$.applied')=1 then 1 else 0 end) applied,
                sum(case when json_extract(result,'$.agreement')=0 then 1 else 0 end) disagreements
                FROM items WHERE job=?""",
                (job,),
            ).fetchone()
            data.update(dict(totals))
            data["usage"] = dict(
                db.execute(
                    """SELECT count(*) calls,coalesce(sum(input),0) input,coalesce(sum(output),0) output,
                coalesce(sum(cached),0) cached, count(*)-count(kind) unknown, count(*)-count(input) unmetered,
                coalesce(sum(attempt>0),0) retries FROM calls WHERE job=?""",
                    (job,),
                ).fetchone()
            )
            data["costs"] = [
                dict(r)
                for r in db.execute(
                    "SELECT kind,currency,sum(amount) amount FROM calls WHERE job=? AND kind IS NOT NULL GROUP BY kind,currency",
                    (job,),
                )
            ]
            data["cumulative"] = [
                dict(r)
                for r in db.execute(
                    "SELECT kind,currency,sum(amount) amount,count(*) calls FROM calls GROUP BY kind,currency"
                )
            ]
            data["items"] = []
            for r in db.execute(
                """SELECT seq,name,state,error,result,first IS NOT NULL initial,second IS NOT NULL reviewed,reused,
                (SELECT count(*) FROM calls WHERE calls.job=items.job AND calls.seq=items.seq) calls
                FROM items WHERE job=? AND (?=0 OR state='failed') ORDER BY seq LIMIT 40 OFFSET ?""",
                (job, failed, offset),
            ):
                row = dict(r)
                if row["result"]:
                    row["result"] = json.loads(row["result"])
                data["items"].append(row)
            return {"jobs": history, "job": data}


def register_jobs(app, queue):
    @app.get("/api/semantics/jobs")
    def get_jobs():
        return jsonify(
            queue.status(
                request.args.get("id"),
                max(0, int(request.args.get("offset", 0))),
                request.args.get("failed") == "1",
            )
        )

    @app.post("/api/semantics/jobs")
    def manage_jobs():
        body = request.get_json()
        if not isinstance(body, dict):
            abort(400)
        return jsonify(id=queue.start(body))
