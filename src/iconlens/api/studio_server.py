"""Loopback-only annotation workstation. No images are persisted before confirmation."""

import argparse
import hashlib
import io
import json
import threading
import webbrowser
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file
from PIL import Image, ImageGrab, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from iconlens.api.semantic_api import register_semantics
from iconlens.api.training_api import register
from iconlens.core.paths import CATALOG, EXPERIMENTS, PNG, ROOT
from iconlens.data.review_split import next_split, records, write_json
from iconlens.detection.detect_screen import ScreenDetector
from iconlens.evaluation.leaderboard import register_ranking
from iconlens.training.setup_training import KIT_FORMAT
from iconlens.versions.model_versions import (
    BASE,
    STOCK,
    Conflict,
    Versions,
    model_paths,
)

STORE = ROOT / "datasets/reviewed"


def check_annotations(items, size, names):
    w, h = size
    if not isinstance(items, list) or len(items) > 5000:
        raise ValueError("无效的标注列表")
    clean = []
    for item in items:
        if not isinstance(item, dict):
            abort(400, "无效标注")
        box = item.get("bbox")
        name = item.get("name")
        if not isinstance(name, str) or name not in names and name != "unknown":
            raise ValueError("请选择图库中的名称，或标为 unknown")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(type(x) is int for x in box)
        ):
            raise ValueError("需要四个整数坐标")
        x, y, u, v = box
        if not (0 <= x < u <= w and 0 <= y < v <= h):
            raise ValueError("标注框超出图片范围")
        clean.append({"name": name, "bbox": box, "center": [(x + u) / 2, (y + v) / 2]})
    return clean


def create_app(
    store=STORE, detector=None, *, baseline=None, experiments=None, capture=None
):
    app = Flask(__name__, static_folder=str(ROOT / "studio"), static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
    data = json.loads(CATALOG.read_bytes())
    catalog = data["icons"]
    previews = {}
    if data.get("format") == KIT_FORMAT:
        import numpy as np

        with np.load(CATALOG.parent / "index.npz") as index:
            names, starts = np.unique(index["names"], return_index=True)
            vectors = index["vectors"][starts].reshape(-1, 24, 24)
        alpha = (
            (vectors * (255 / vectors.max(axis=(1, 2), keepdims=True).clip(min=1e-8)))
            .round()
            .astype("uint8")
        )
        previews = dict(zip(names, alpha, strict=True))
    styles = {}
    aliases = {}
    for row in catalog:
        name = row["name"]
        styles.setdefault(name, row["style"])
        if row["style"] == "solid":
            styles[name] = "solid"
        for alias in row["aliases"]:
            aliases[alias] = name
    lock = threading.Lock()
    if experiments is None:
        experiments = EXPERIMENTS if store == STORE else store.parent / "experiments"
    versions = Versions(experiments, ScreenDetector, detector, baseline)
    register(app, store, lock, versions, experiments)
    if store == STORE:
        register_semantics(app)
    else:
        register_semantics(app, store.parent / "semantic-review/decisions.json")
    board = register_ranking(app, store, experiments, lock, versions)

    @app.post("/api/models/<action>")
    def switch_model(action):
        if action not in ("activate", "rollback"):
            abort(404)
        payload = request.get_json()
        if not isinstance(payload, dict) or type(payload.get("revision")) is not int:
            abort(400, "请刷新版本列表")
        with lock:
            try:
                if "ranking" in payload:
                    ranking = board.status()
                    job = ranking["job"]
                    if (
                        action != "activate"
                        or ranking["stale"]
                        or job["status"] != "done"
                        or payload["ranking"] != job["batch"]
                        or not job["report"]["recommended"]
                        or payload.get("id") != job["report"]["recommended"]
                    ):
                        abort(409, "排行榜已更新或评测条件已改变，请刷新并重新评测。")
                return jsonify(
                    versions.change(
                        payload.get("id"), payload["revision"], action == "rollback"
                    )
                )
            except Conflict as exc:
                abort(409, str(exc))
            except OSError:
                abort(500, "读取权重或保存默认版本失败，现有模型未更改。")

    # Freeze assignments of annotations created before splits were introduced.
    for row in records(store):
        path = store / row["id"] / "annotations.json"
        if json.loads(path.read_text(encoding="utf8")).get("split") != row["split"]:
            write_json(path, row)

    @app.before_request
    def local():
        if request.host.split(":")[0] not in ("localhost", "127.0.0.1"):
            abort(403)
        if request.method == "POST" and (
            request.headers.get("X-IconLens") != "1"
            or request.headers.get("Origin", request.host_url.rstrip("/"))
            != request.host_url.rstrip("/")
        ):
            abort(403)

    @app.after_request
    def headers(response):
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; object-src 'none'"
        )
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(HTTPException)
    def error(exc):
        return jsonify(error=exc.description), exc.code

    @app.errorhandler(ValueError)
    def invalid(exc):
        return jsonify(error=str(exc)), 400

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/catalog")
    def names():
        return jsonify(names=sorted(styles), aliases=aliases)

    @app.get("/icon/<name>")
    def icon(name):
        if name not in styles:
            abort(404)
        if name in previews:
            image = Image.new("RGBA", (48, 48), "black")
            image.putalpha(Image.fromarray(previews[name]).resize((48, 48)))
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            buf.seek(0)
            return send_file(buf, mimetype="image/png")
        return send_file(PNG / styles[name] / "48" / f"{name}.png")

    @app.get("/api/example")
    def example():
        if previews:
            return send_file(ROOT / "datasets/ui/images/train/0.png")
        return send_file(ROOT / "datasets/screens/phone.png")

    @app.post("/api/capture")
    def capture_once():
        if request.headers.get("Origin") != request.host_url.rstrip("/"):
            abort(403)
        try:
            with (capture or ImageGrab.grab)() as screen:
                buf = io.BytesIO()
                screen.save(buf, "PNG", compress_level=2)
                buf.seek(0)
                return send_file(buf, mimetype="image/png")
        except OSError:
            abort(503, "无法截取当前桌面，请确认桌面已解锁，或使用 Ctrl+V 粘贴截图。")

    @app.get("/api/history")
    def history():
        rows = []
        for path in sorted(
            store.glob("*/annotations.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            record = json.loads(path.read_text(encoding="utf8"))
            rows.append(
                {
                    "id": path.parent.name,
                    "filename": record["filename"],
                    "count": len(record["icons"]),
                    "split": record["split"],
                }
            )
        return jsonify(rows)

    @app.get("/api/image/<key>")
    def image(key):
        if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
            abort(404)
        path = store / key / "screen.png"
        if not path.is_file():
            abort(404)
        return send_file(path)

    def upload():
        file = request.files["image"]
        try:
            with Image.open(file.stream, formats=("JPEG", "PNG", "WEBP")) as im:
                if im.width * im.height > 24000000 or max(im.size) > 16000:
                    abort(413)
                rgb = ImageOps.exif_transpose(im).convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            abort(400, "无法解码图片，请使用 PNG、JPG 或 WebP")
        key = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        return rgb, key

    @app.post("/api/detect")
    def detect():
        img, key = upload()
        path = store / key / "annotations.json"
        if path.exists() and not request.form.get("rerun"):
            return jsonify(json.loads(path.read_text(encoding="utf8")))
        with lock:
            model, version = versions.get()
            result = model.predict(img)
        return jsonify(
            **result,
            model_version=version,
            id=key,
            confirmed=False,
            revision=json.loads(path.read_text(encoding="utf8"))["revision"]
            if path.exists()
            else 0,
        )

    @app.post("/api/runs/<key>/preview")
    def preview(key):
        if not key.startswith(("demo-", "run-")) or not all(
            c.isalnum() or c == "-" for c in key
        ):
            abort(404)
        run = experiments / key
        state = run / "status.json"
        if (
            not state.is_file()
            or json.loads(state.read_text(encoding="utf8"))["status"] != "done"
        ):
            abort(404)
        img, _ = upload()
        with lock:
            live, version = versions.get()
            left = version
            right = key
            if version == key:
                left = json.loads(state.read_text(encoding="utf8")).get("parent", STOCK)
                if left == "custom":
                    left = STOCK

            def predict_with(model_id):
                if model_id == version:
                    return live.predict(img)["icons"]
                weights, features = model_paths(experiments, model_id)
                return ScreenDetector(weights, features=features).predict(img)["icons"]

            old = predict_with(left)
            new = predict_with(right)
        return jsonify(old=old, new=new, left=left, right=right)

    @app.post("/api/save")
    def save():
        img, key = upload()
        payload = json.loads(request.form["data"])
        if (
            not isinstance(payload, dict)
            or payload.get("id") != key
            or payload.get("confirmed") is not True
        ):
            abort(400)
        items = check_annotations(payload.get("icons"), img.size, styles)
        with lock:
            folder = store / key
            path = folder / "annotations.json"
            revision = (
                json.loads(path.read_text(encoding="utf8"))["revision"]
                if path.exists()
                else 0
            )
            if payload.get("revision") != revision:
                abort(409, "该截图已在其他窗口更新，请重新打开")
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / "screen.png").exists():
                img.save(folder / "new.png")
                (folder / "new.png").replace(folder / "screen.png")
            record = {
                "id": key,
                "split": json.loads(path.read_text(encoding="utf8"))["split"]
                if path.exists()
                else next_split(records(store)),
                "revision": revision + 1,
                "confirmed": True,
                "filename": Path(request.files["image"].filename or "screen.png").name[
                    :160
                ],
                "width": img.width,
                "height": img.height,
                "icons": items,
            }
            tmp = folder / "annotations.tmp"
            tmp.write_text(
                json.dumps(record, indent=2, ensure_ascii=False), encoding="utf8"
            )
            tmp.replace(path)
        return jsonify(record)

    return app


if __name__ == "__main__":
    from contextlib import suppress
    from urllib.request import urlopen

    from werkzeug.serving import make_server

    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--weights", type=Path)
    p.add_argument("--features", type=Path)
    p.add_argument("--no-open", action="store_true")
    args = p.parse_args()
    if not args.no_open:
        with suppress(OSError):
            url = f"http://127.0.0.1:{args.port}/"
            with urlopen(url, timeout=1) as existing:
                if b"<title>IconLens" in existing.read(1024):
                    webbrowser.open(url)
                    raise SystemExit(0)
    override = None
    if args.weights or args.features:
        override = (
            (args.weights or BASE[0]).resolve(),
            (args.features or BASE[1]).resolve(),
        )
    server = make_server(
        "127.0.0.1",
        args.port,
        create_app(baseline=override),
        threaded=True,
    )
    url = f"http://127.0.0.1:{server.server_port}/"
    print(url, flush=True)
    if not args.no_open:
        webbrowser.open(url)
    server.serve_forever()
