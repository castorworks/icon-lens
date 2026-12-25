"""Stable image-level splits. Never partition crops, tiles or annotation revisions."""

import json
import os
import shutil
from pathlib import Path
from uuid import uuid4


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temp, path)


def next_split(rows):
    n = len(rows) + 1
    target = 0 if n == 1 else max(1, round(n * 0.2))
    return "test" if sum(r["split"] == "test" for r in rows) < target else "train"


def records(store):
    rows = []
    pending = []
    for path in sorted(Path(store).glob("*/annotations.json")):
        row = json.loads(path.read_text(encoding="utf8"))
        if not row.get("confirmed"):
            continue
        row["id"] = path.parent.name
        if row.get("split") in ("train", "test"):
            rows.append(row)
        else:
            pending.append(row)
    for row in pending:
        row["split"] = next_split(rows)
        rows.append(row)
    return rows


def training_records(store):
    for row in records(store):
        if row["split"] == "train":
            yield store / row["id"] / "annotations.json", row


def snapshot(store, dest):
    rows = records(store)
    if not rows:
        raise ValueError("请先确认至少一张截图入库")
    manifest = []
    for row in rows:
        key = row["id"]
        source = store / key / "screen.png"
        folder = dest / row["split"] / key
        folder.mkdir(parents=True, exist_ok=False)
        # Source images are immutable and keyed by decoded pixels.
        try:
            os.link(source, folder / "screen.png")
        except OSError:
            shutil.copyfile(source, folder / "screen.png")
        write_json(folder / "annotations.json", row)
        manifest.append(
            {
                "id": key,
                "split": row["split"],
                "revision": row.get("revision", 1),
                "filename": row.get("filename", key),
                "count": len(row["icons"]),
            }
        )
    write_json(dest / "manifest.json", manifest)
    return manifest
