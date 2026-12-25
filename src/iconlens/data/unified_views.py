"""Freeze a unified catalog and cache all aligned PNG sizes in index order."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from iconlens.core.paths import ROOT
from iconlens.recognition.alignment import aligned
from iconlens.recognition.recognize import reference_mask


def catalog(folder):
    data = json.loads((folder / "catalog.json").read_bytes())
    rows = sorted(data["icons"], key=lambda r: r["name"])
    with np.load(folder / "index.npz") as index:
        for key in ("name", "style"):
            if not np.array_equal(index[key + "s"], [r[key] for r in rows]):
                raise ValueError(f"shape index {key} mismatch")
    return rows, data["sizes"]


def render(task):
    start, rows, sizes = task
    x = np.empty((len(rows), len(sizes), 32, 32), np.uint8)
    for i, row in enumerate(rows):
        for j, size in enumerate(sizes):
            try:
                x[i, j] = aligned(reference_mask(row, size))
            except Exception as exc:
                raise ValueError((row["id"], size)) from exc
    return start, x


def prepare(out, workers):
    source = ROOT / "datasets/unified"
    out.mkdir(parents=True, exist_ok=False)
    for name in ("catalog.json", "index.npz", "summary.json", "dictionary.json"):
        shutil.copyfile(source / name, out / name)
    rows, sizes = catalog(out)
    summary = json.loads((out / "summary.json").read_bytes())
    if len(rows) != summary["variants"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("invalid catalog")
    print(summary, sizes, flush=True)
    path = out / "building.npy"
    cache = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.uint8, shape=(len(rows), len(sizes), 32, 32)
    )
    tasks = ((i, rows[i : i + 128], sizes) for i in range(0, len(rows), 128))
    with ProcessPoolExecutor(workers) as pool:
        for i, x in pool.map(render, tasks):
            cache[i : i + len(x)] = x
            if i % 2048 == 0:
                print("cached", i + len(x), flush=True)
    cache.flush()
    del cache
    path.replace(out / "views.npy")
    print("ready", len(rows) * len(sizes), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    prepare(args.out, args.workers)


def holdout(rows, vectors):
    # Reserve only Lucide shapes absent from all other libraries, including FA.
    known = {
        v.tobytes()
        for r, v in zip(rows, vectors, strict=True)
        if r["library"] != "lucide"
    }
    return np.array(
        [
            r["library"] == "lucide" and v.tobytes() not in known
            for r, v in zip(rows, vectors, strict=True)
        ]
    )
