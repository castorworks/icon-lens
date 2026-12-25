"""Generate disjoint pilot partitions, then include both in full detector training."""

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from iconlens.data.generate_ui import generate
from iconlens.data.unified_views import catalog, holdout


def tiles(task):
    root, split, number, rows = task
    queue = list(rows)
    index = 100000 + number * 1000
    records = []
    while queue:
        before = len(queue)
        boxes = generate(index, target=root, split=split, queue=queue, fallback=rows)
        used = rows[len(queue) : before]
        records.append(
            f"{split}/{index} {boxes} " + " ".join(r["id"] for r in reversed(used))
        )
        index += 1
    return records


def build(folder):
    rows, _ = catalog(folder)
    with np.load(folder / "index.npz") as data:
        test = holdout(rows, data["vectors"])
    root = folder.parent / "ui"
    root.mkdir()
    rng = random.Random(70)
    tasks = []
    for split, mask in (("base", ~test), ("extra", test), ("val", test)):
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True)
        pool = [r for r, keep in zip(rows, mask) if keep]
        rng.shuffle(pool)
        if split == "val":
            pool = rng.choices(pool, k=4100)
        for i in range(0, len(pool), 512):
            tasks.append((root, split, len(tasks), pool[i : i + 512]))
    seen = set()
    with (
        ProcessPoolExecutor(4) as workers,
        (root / "coverage.txt").open("w", encoding="utf8") as log,
    ):
        for j, records in enumerate(workers.map(tiles, tasks)):
            for record in records:
                print(record, file=log)
                if not record.startswith("val/"):
                    seen.update(record.split()[2:])
            if j % 20 == 0:
                print("covered", len(seen), flush=True)
    if seen != {r["id"] for r in rows}:
        raise ValueError("incomplete training coverage")
    for stage, train in (
        ("pilot", "[images/base]"),
        ("full", "[images/base, images/extra]"),
    ):
        (root / f"{stage}.yaml").write_text(
            f"path: {root.resolve().as_posix()}\ntrain: {train}\nval: images/val\nnames: [icon]\n",
            encoding="utf8",
        )
    print("ready", len(seen), "pilot held out", test.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
