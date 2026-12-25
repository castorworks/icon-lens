"""Persistent studio runs. Training is executed in its own interpreter."""

import json
import os
import subprocess
import sys
import threading
import time
from uuid import uuid4

import psutil
from filelock import FileLock, Timeout
from flask import abort, jsonify, request, send_file

from iconlens.core.paths import ROOT
from iconlens.data.review_split import records, snapshot, write_json
from iconlens.versions.model_versions import identify, model_paths


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def states(root):
    rows = []
    for path in root.glob("*/status.json"):
        state = read(path)
        if state["status"] == "running":
            worker = path.with_name("worker.json")
            if worker.exists():
                job = read(worker)
                try:
                    alive = (
                        abs(psutil.Process(job["pid"]).create_time() - job["created"])
                        < 0.01
                    )
                except psutil.NoSuchProcess:
                    alive = False
                if not alive:
                    state = read(path)
                    if state["status"] == "running":
                        state.update(
                            status="failed", stage="训练进程已退出，请检查日志后重试"
                        )
                        write_json(path, state)
        rows.append(state)
    return sorted(rows, key=lambda s: s["started"], reverse=True)


def run_training(root, store, mode, baseline, *, demo=False):
    root.mkdir(exist_ok=True, parents=True)
    gate = FileLock(str(root / "training.lock"), thread_local=False)
    try:
        gate.acquire(timeout=0)
    except Timeout:
        abort(409, "训练或统一评测正在运行，请稍后再试。")
    try:
        if any(r["status"] == "running" for r in states(root)):
            abort(409, "已有训练任务正在运行")
        key = (
            ("demo-" if demo else "run-")
            + time.strftime("%Y%m%d-%H%M%S-")
            + uuid4().hex[:6]
        )
        folder = root / key
        manifest = snapshot(store, folder / "snapshot")
        count = sum(r["split"] == "train" for r in manifest)
        if not count:
            raise ValueError("暂无可训练的截图")
        state = {
            "id": key,
            "parent": identify(baseline, root),
            "started": time.time(),
            "demo": demo,
            "mode": mode,
            "train": count,
            "test": len(manifest) - count,
            "status": "running",
            "progress": 1,
            "stage": "准备训练环境",
        }
        config = {
            "mode": mode,
            "detector": str(baseline[0]),
            "features": str(baseline[1]),
        }
        if demo:
            config.update(epochs=1, replay=256)
        write_json(folder / "config.json", config)
        with (folder / "train.log").open("w", encoding="utf8") as log:
            write_json(folder / "status.json", state)
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(ROOT / "scripts/run.py"),
                    "retrain_reviews",
                    "--job",
                    str(folder.resolve()),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "PYTHONUTF8": "1",
                    "OMP_NUM_THREADS": "3",
                    "OPENBLAS_NUM_THREADS": "2",
                },
            )
            write_json(
                folder / "worker.json",
                {
                    "pid": process.pid,
                    "created": psutil.Process(process.pid).create_time(),
                },
            )
    except BaseException:
        if "state" in locals() and "process" not in locals():
            state.update(status="failed", stage="无法启动训练进程")
            write_json(folder / "status.json", state)
        gate.release()
        raise

    def monitor():
        try:
            process.wait()
            result = read(folder / "status.json")
            if result["status"] == "running":
                result.update(status="failed", stage="训练进程中断，请检查日志")
                write_json(folder / "status.json", result)
        finally:
            gate.release()

    threading.Thread(target=monitor, daemon=True).start()
    return state


def register(app, store, lock, versions, root):
    def folder(key):
        if not key.startswith(("demo-", "run-")) or not all(
            c.isalnum() or c == "-" for c in key
        ):
            abort(404)
        path = root / key
        if not (path / "status.json").is_file():
            abort(404)
        return path

    @app.get("/api/training")
    def training():
        rows = records(store)
        train = [r for r in rows if r["split"] == "train"]
        runs = states(root)
        for row in runs:
            row["available"] = False
            if row["status"] != "done":
                continue
            try:
                model_paths(root, row["id"])
                row["available"] = True
            except (ValueError, OSError):
                continue
            report = root / row["id"] / "report.json"
            if report.exists():
                row["metrics"] = read(report)["new"]
        return jsonify(
            train=len(train),
            test=len(rows) - len(train),
            named=sum(i["name"] != "unknown" for r in train for i in r["icons"]),
            runs=runs,
            versions=versions.describe(),
        )

    @app.post("/api/training")
    def start():
        mode = request.form.get("mode", "both")
        if mode not in ("both", "detector", "features"):
            abort(400)
        with lock:
            if mode == "features" and not any(
                i["name"] != "unknown"
                for r in records(store)
                if r["split"] == "train"
                for i in r["icons"]
            ):
                abort(400, "训练集需要已命名图标")
            return jsonify(run_training(root, store, mode, versions.current()[1])), 202

    @app.get("/api/runs/<key>")
    def run(key):
        path = folder(key)
        report = path / "report.json"
        tail = ""
        if (path / "train.log").exists():
            with (path / "train.log").open("rb") as f:
                f.seek(max(0, os.fstat(f.fileno()).st_size - 4096))
                tail = f.read().decode("utf8", errors="replace")
        return jsonify(
            state=read(path / "status.json"),
            report=read(report) if report.exists() else None,
            log=tail,
        )

    @app.get("/api/runs/<key>/screen/<image>/<part>")
    def screen(key, image, part):
        path = folder(key)
        if not image.isalnum() or not (path / "results" / image / "old.json").is_file():
            abort(404)
        if part == "image":
            return send_file(path / "snapshot/test" / image / "screen.png")
        if part in ("old", "new"):
            return jsonify(read(path / "results" / image / f"{part}.json"))
        abort(404)
