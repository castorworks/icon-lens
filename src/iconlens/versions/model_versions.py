"""Atomic selection of paired detector and feature weights."""

import json
import re
import time
from pathlib import Path

from filelock import FileLock
from PIL import Image, ImageDraw

from iconlens.core.paths import DETECTOR, EXPERIMENTS, FEATURES
from iconlens.data.review_split import write_json

STOCK = "stock"
BASE = (DETECTOR, FEATURES)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def model_paths(root, key):
    if key == STOCK:
        return BASE
    if not isinstance(key, str) or not re.fullmatch(r"(?:demo|run)-[A-Za-z0-9-]+", key):
        raise ValueError("无效模型版本")
    folder = root / key
    if not (folder / "status.json").is_file():
        raise ValueError("找不到该版本的训练记录")
    state = read(folder / "status.json")
    if state.get("id") != key or state.get("status") != "done":
        raise ValueError("只能启用已完成训练的版本")
    pair = tuple(folder / "weights" / p.name for p in BASE)
    if not all(
        p.is_file() and p.stat().st_size and p.resolve().is_relative_to(root.resolve())
        for p in pair
    ):
        raise ValueError("模型权重缺失或为空")
    return pair


def identify(pair, root=EXPERIMENTS):
    paths = tuple(Path(p).resolve() for p in pair)
    if paths == tuple(p.resolve() for p in BASE):
        return STOCK
    key = paths[0].parent.parent.name
    if paths == tuple((root / key / "weights" / p.name).resolve() for p in BASE):
        return key
    return "custom"


def state_for(root):
    path = root / "default.json"
    if not path.exists():
        return {"active": STOCK, "revision": 0, "stack": [], "events": []}
    return read(path)


def default_paths(root=EXPERIMENTS):
    return model_paths(root, state_for(root)["active"])


class Conflict(Exception):
    pass


class Versions:
    def __init__(self, root, loader, detector=None, override=None):
        self.root = root
        self.loader = loader
        self.override = override
        self.detector = detector
        self.loaded = (
            identify(override, root)
            if override
            else STOCK
            if detector is not None
            else None
        )
        self.warning = ""
        if override is None and state_for(root)["active"] != STOCK:
            self.restore()

    def validate(self, key):
        weights, features = model_paths(self.root, key)
        try:
            model = self.loader(weights, features=features)
            # Exercise both networks before swapping the live instance.
            mask = Image.new("L", (32, 32))
            ImageDraw.Draw(mask).ellipse((4, 4, 27, 27), fill=255)
            model.encoder.scores([mask])
            model.predict(mask.convert("RGB"))
            return model
        except Exception as exc:
            raise ValueError("模型加载或试运行失败，请检查权重、索引和显存。") from exc

    def restore(self):
        with FileLock(str(self.root / "default.lock")):
            state = state_for(self.root)
            key = state["active"]
            try:
                self.detector = self.validate(key)
                self.loaded = key
            except (OSError, ValueError):
                if key == STOCK:
                    raise
                standby = self.validate(STOCK)
                self.warning = f"无法恢复 {key}，已退回初始模型。"
                self.commit(state, STOCK, standby, "fallback", [])

    def current(self):
        if self.override is not None:
            return self.loaded, self.override
        key = state_for(self.root)["active"]
        if self.loaded is not None and self.loaded != key:
            self.detector = self.validate(key)
            self.loaded = key
        return key, model_paths(self.root, key)

    def get(self):
        key, pair = self.current()
        if self.detector is None:
            self.detector = self.loader(pair[0], features=pair[1])
            self.loaded = key
        return self.detector, key

    def describe(self):
        state = state_for(self.root)
        return {
            "active": state["active"],
            "serving": self.loaded if self.override else state["active"],
            "revision": state["revision"],
            "previous": state["stack"][-1] if state["stack"] else None,
            "events": state["events"][-20:][::-1],
            "warning": self.warning,
        }

    def commit(self, state, key, model, action, stack):
        event = {
            "from": state["active"],
            "to": key,
            "time": time.time(),
            "action": action,
        }
        data = {
            "active": key,
            "revision": state["revision"] + 1,
            "stack": stack,
            "events": [*state["events"], event],
        }
        write_json(self.root / "default.json", data)
        self.detector = model
        self.loaded = key
        self.override = None

    def change(self, target, revision, rollback=False):
        self.root.mkdir(exist_ok=True, parents=True)
        with FileLock(str(self.root / "default.lock")):
            state = state_for(self.root)
            if revision != state["revision"]:
                raise Conflict("其他窗口已更换默认版本，请核对后再试。")
            stack = state["stack"].copy()
            if rollback:
                if not stack:
                    raise ValueError("暂无可回滚版本")
                target = stack.pop()
            elif target == state["active"]:
                if self.override:
                    self.detector = self.validate(target)
                    self.loaded = target
                    self.override = None
                return self.describe()
            else:
                stack.append(state["active"])
            model = self.validate(target)
            self.commit(
                state, target, model, "rollback" if rollback else "activate", stack
            )
            self.warning = ""
            return self.describe()
