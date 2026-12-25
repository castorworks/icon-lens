"""Re-evaluate every published weight pair on a single frozen test cohort."""

import gc
import hashlib
import json
import logging
import os
import shutil
import threading
import time
from uuid import uuid4

import psutil
from filelock import FileLock, Timeout
from flask import abort, jsonify
from PIL import Image

from iconlens.api.training_api import states
from iconlens.data.review_split import records, write_json
from iconlens.detection.detect_screen import ScreenDetector
from iconlens.training.retrain_reviews import match, metrics
from iconlens.versions.model_versions import STOCK, model_paths, read

RULE = {"recall": 0.5, "overall": 0.5, "iou": 0.5}


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def plan(root, store):
    """Never substitute samples from other historical tests for missing user labels."""
    runs = [r for r in states(root) if r["status"] == "done"]
    excluded = set()
    demo = None
    for run in runs:
        folder = root / run["id"] / "snapshot"
        manifest = folder / "manifest.json"
        if manifest.is_file():
            excluded.update(r["id"] for r in read(manifest) if r["split"] == "train")
        else:
            excluded.update(
                p.parent.name for p in (folder / "train").glob("*/annotations.json")
            )
        if run.get("demo") and demo is None and (folder / "test").exists():
            demo = folder / "test"
    rows = [r for r in records(store) if r["split"] == "test"]
    source = "reviewed"
    base = store
    if not rows and demo is not None:
        source = "demo"
        base = demo
        rows = [r for r in records(base) if r["split"] == "test"]
    clean = [r for r in rows if r["id"] not in excluded]
    clean.sort(key=lambda r: r["id"])
    keys = [STOCK] + sorted(r["id"] for r in runs)
    signatures = {}
    for key in keys:
        try:
            info = [path.stat() for path in model_paths(root, key)]
            signatures[key] = (
                [(s.st_size, s.st_mtime_ns) for s in info]
                if all(s.st_size for s in info)
                else None
            )
        except (ValueError, OSError):
            signatures[key] = None
    cohort = fingerprint([[r["id"], r.get("revision"), r["icons"]] for r in clean])
    meta = {
        "source": source,
        "screens": len(clean),
        "excluded": len(rows) - len(clean),
        "targets": sum(len(r["icons"]) for r in clean),
        "named": sum(i["name"] != "unknown" for r in clean for i in r["icons"]),
        "models": len(keys),
        "cohort": cohort,
        "signature": fingerprint([RULE, source, cohort, signatures]),
    }
    return meta, base, clean, signatures


def rank(rows, active):
    for row in rows:
        recall = row["recall"]
        overall = row["overall"]
        row["score"] = (
            None
            if recall is None
            else recall
            if overall is None
            else round(RULE["recall"] * recall + RULE["overall"] * overall, 7)
        )

    def order(row):
        return (
            -(row["score"] or 0),
            -(row["precision"] or 0),
            row["center"] if row["center"] is not None else float("inf"),
            row["extra"],
            row["id"] != active,
            row["id"],
        )

    rows.sort(key=order)
    for pos, row in enumerate(rows, 1):
        row["rank"] = pos
    return rows[0]["id"] if rows and rows[0]["score"] else None


def evaluate_one(pair, folder, manifest, loader, tick):
    detector = loader(pair[0], features=pair[1])
    combined = []
    per_image = []
    for i, row in enumerate(manifest, 1):
        with Image.open(folder / "test" / row["id"] / "screen.png") as image:
            icons = detector.predict(image.convert("RGB"))["icons"]
        pairs = match(row["icons"], icons)
        per_image.append({"id": row["id"], "metrics": metrics(pairs)})
        # Only fields needed for micro-averaged metrics survive the current screen.
        for item in pairs:
            item.pop("icon", None)
        combined.extend(pairs)
        tick(i)
    return metrics(combined), per_image


def evaluate(
    root, folder, meta, manifest, signatures, active, progress, loader=ScreenDetector
):
    rows = []
    failures = []
    screens = {}
    for index, key in enumerate(signatures):
        progress(index, key, 0)
        try:
            if not signatures[key]:
                raise ValueError("缺少完整的权重文件")
            pair = model_paths(root, key)
            summary, details = evaluate_one(
                pair,
                folder,
                manifest,
                loader,
                lambda i, index=index, key=key: progress(index, key, i),
            )
            rows.append({"id": key, **summary})
            screens[key] = details
        except Exception as exc:
            logging.getLogger(__name__).exception("Could not evaluate %s", key)
            failures.append({"id": key, "reason": str(exc)[:180]})
        finally:
            gc.collect()
    winner = rank(rows, active)
    result = {
        "batch": folder.name,
        "finished": time.time(),
        "active": active,
        "rule": RULE,
        "dataset": meta,
        "rows": rows,
        "failed": failures,
        "recommended": winner,
    }
    write_json(
        folder / "report.json",
        {
            **result,
            "manifest": [
                {k: r.get(k) for k in ("id", "filename", "revision")} for r in manifest
            ],
            "model_files": signatures,
            "by_image": screens,
        },
    )
    return result


class Leaderboard:
    def __init__(self, root, store, loader=ScreenDetector):
        self.root = root
        self.store = store
        self.loader = loader
        self.directory = root / "leaderboards"
        self.path = self.directory / "latest.json"

    def status(self):
        meta, *_ = plan(self.root, self.store)
        state = read(self.path) if self.path.is_file() else {"status": "idle"}
        if state["status"] == "running":
            try:
                alive = (
                    abs(psutil.Process(state["pid"]).create_time() - state["created"])
                    < 0.01
                )
            except psutil.NoSuchProcess:
                alive = False
            if not alive:
                state.update(status="failed", error="上次评测已中断，请重新评测。")
        stale = (
            state.get("status") == "done"
            and state["report"]["dataset"]["signature"] != meta["signature"]
        )
        return {"plan": meta, "job": state, "stale": stale}

    def start(self, active):
        self.directory.mkdir(parents=True, exist_ok=True)
        gate = FileLock(str(self.root / "training.lock"), thread_local=False)
        try:
            gate.acquire(timeout=0)
        except Timeout:
            abort(409, "训练或统一评测正在运行，请稍后再试。")
        try:
            if any(r["status"] == "running" for r in states(self.root)):
                abort(409, "训练正在运行，请稍后再试。")
            meta, base, rows, signatures = plan(self.root, self.store)
            if not rows:
                raise ValueError("没有可用的独立测试截图，请先确认不同的截图入库。")
            batch = time.strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
            folder = self.directory / batch
            for row in rows:
                source = base / row["id"] / "screen.png"
                dest = folder / "test" / row["id"]
                dest.mkdir(parents=True)
                # A missing or unreadable frame invalidates the cohort for everyone.
                if not source.is_file():
                    raise ValueError("缺少测试截图，请检查标注库。")
                shutil.copyfile(source, dest / "screen.png")
                write_json(dest / "annotations.json", row)
            state = {
                "status": "running",
                "started": time.time(),
                "batch": batch,
                "pid": os.getpid(),
                "created": psutil.Process().create_time(),
                "progress": 0,
                "dataset": meta,
            }
            write_json(self.path, state)

            def progress(index, key, i):
                state.update(
                    model=key,
                    number=index + 1,
                    screen=i,
                    progress=min(
                        99, int(100 * (index + i / len(rows)) / len(signatures))
                    ),
                )
                write_json(self.path, state)

            def worker():
                try:
                    result = evaluate(
                        self.root,
                        folder,
                        meta,
                        rows,
                        signatures,
                        active,
                        progress,
                        self.loader,
                    )
                    state.update(status="done", report=result, progress=100)
                except Exception as exc:
                    logging.getLogger(__name__).exception("Leaderboard failed")
                    state.update(status="failed", error=str(exc)[:200])
                finally:
                    try:
                        write_json(self.path, state)
                    finally:
                        gate.release()

            threading.Thread(target=worker, daemon=True).start()
            return batch
        except BaseException:
            gate.release()
            raise


def register_ranking(app, store, root, lock, versions):
    board = Leaderboard(root, store)

    @app.get("/api/leaderboard")
    def leaderboard_status():
        return jsonify(board.status())

    @app.post("/api/leaderboard")
    def leaderboard_start():
        with lock:
            return jsonify(batch=board.start(versions.describe()["active"])), 202

    @app.get("/api/leaderboard/<batch>")
    def leaderboard_report(batch):
        if not batch or not all(c.isalnum() or c == "-" for c in batch):
            abort(404)
        report = board.directory / batch / "report.json"
        if not report.is_file():
            abort(404)
        return jsonify(read(report))

    return board
