"""Generate deterministic labelled UI tiles. No original screenshots required."""

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from iconlens.core.paths import CATALOG, ROOT
from iconlens.recognition.recognize import reference_mask

DATA = ROOT / "datasets/ui"
SIDE = 320
WORDS = [
    "Project",
    "Settings",
    "Workspaces",
    "Inbox",
    "Search",
    "Export",
    "Activity",
    "Archive",
    "2026.12.23",
    "Documents",
    "Videos",
    "Contacts",
    "Today",
    "Wed",
    "11:30",
    "Assets",
    "Open",
    "Edit",
    "Dashboard",
    "Favorites",
    "Product",
    "Meeting",
    "Team",
    "Design",
    "Sales",
    "Update",
    "25.50",
    "Overview",
    "Report",
    "Alex",
    "99+",
    "Menu",
    "Navigation",
    "Online",
]
COMMON = {
    "house",
    "user",
    "gear",
    "magnifying-glass",
    "star",
    "bell",
    "calendar",
    "envelope",
    "bars",
    "plus",
    "trash",
    "pen",
    "folder",
    "file",
    "heart",
    "phone",
    "arrow-left",
    "arrow-right",
    "chevron-right",
    "image",
    "bookmark",
    "check",
    "camera",
    "share",
    "download",
    "circle-user",
    "chart-line",
    "lock",
    "clock",
    "comment",
    "ellipsis",
    "filter",
    "xmark",
    "cart-shopping",
}


def setup(iconify=False):
    global DATA, pools
    catalog = CATALOG
    if iconify:
        DATA = ROOT / "datasets/iconify/ui"
        catalog = DATA.parent / "catalog.json"
    rows = json.loads(catalog.read_text(encoding="utf8"))["icons"]
    pools = {}
    for split in ("train", "val"):
        subset = [r for r in rows if r["split"] == split] if iconify else rows
        common = [r for r in subset if r["name"] in COMMON]
        pools[split] = subset, common or subset


@lru_cache(128)
def font(size, bold):
    return ImageFont.truetype(
        "arialbd.ttf" if bold else "arial.ttf",
        size,
        layout_engine=ImageFont.Layout.BASIC,
    )


def generate(i, *, target=None, split=None, queue=None, fallback=None):
    r = random.Random(i + 12345)
    split = split or ("train" if i < 10000 else "val")
    rows, common = pools[split] if fallback is None else (fallback, fallback)
    target = DATA if target is None else target
    dark = r.random() < 0.44
    base = r.randint(14, 65) if dark else r.randint(224, 250)
    bg = (base, base + 2, base + 5)
    panel = (base + 10, base + 12, base + 16) if dark else (255, 255, 255)
    ink = (232, 237, 244) if dark else (37, 46, 61)
    accent = r.choice(
        ["#4489ff", "#179e81", "#dc6049", "#9175e9", "#758395", "#e45687"]
    )
    muted = (153, 164, 182) if dark else (104, 117, 136)
    img = Image.new("RGB", (SIDE, SIDE), bg)
    d = ImageDraw.Draw(img)
    labels = []
    negative = r.random() < 0.055
    y = r.randint(1, 14)
    while y < SIDE - 29:
        h = r.choice([30, 36, 42, 48, 56, 64, 74, 86])
        if y + h > SIDE:
            h = SIDE - y
        cy = y + h // 2
        mode = r.randrange(5)
        x = r.randint(5, 26)
        if r.random() < 0.7:
            d.rounded_rectangle(
                (x // 2, y, SIDE - x // 2, y + h - 2), r.randrange(0, 14), panel
            )
        if r.random() < 0.35:
            d.line((x, y, SIDE - 10, y), muted)
        while x < SIDE - 25:
            sz = r.choice(
                [
                    s
                    for s in (12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 48, 64)
                    if s <= h - 8
                ]
            )
            if x + sz + 6 >= SIDE:
                break
            if not negative and r.random() < (0.9 if mode == 0 else 0.41):
                row = (
                    queue.pop()
                    if queue
                    else r.choice(common if r.random() < 0.38 else rows)
                )
                mask = reference_mask(row, sz)
                ty = cy - sz // 2
                color = r.choice([ink, muted, ink, accent])
                if r.random() < 0.27 and h - sz >= 10:
                    pad = r.randint(3, min(8, (h - sz) // 2))
                    d.rounded_rectangle(
                        (x - pad, ty - pad, x + sz + pad - 1, ty + sz + pad - 1),
                        r.randint(3, sz),
                        accent,
                    )
                    color = "white"
                if fallback and color != "white" and r.random() < 0.12:
                    color = tuple(v + (55 if dark else -55) for v in bg)
                img.paste(color, (x, ty, x + sz, ty + sz), mask)
                a, b, c, e = (
                    mask.point(lambda v: 255 if v > 12 else 0).getbbox()
                    or mask.getbbox()
                )
                labels.append(
                    f"0 {(x + (a + c) / 2) / SIDE:.7f} {(ty + (b + e) / 2) / SIDE:.7f} {(c - a) / SIDE:.7f} {(e - b) / SIDE:.7f}"
                )
                x += sz + r.randint(13, 36)
            else:
                f = font(r.randint(11, min(22, h - 5)), r.random() < 0.28)
                word = r.choice(WORDS)
                d.text(
                    (x, cy), word, font=f, anchor="lm", fill=r.choice([ink, ink, muted])
                )
                x += int(f.getlength(word)) + r.randint(8, 35)
        y += h + r.randrange(0, 6)
    (target / "labels" / split / f"{i}.txt").write_text(
        "\n".join(labels), encoding="ascii"
    )
    img.save(target / "images" / split / f"{i}.png", compress_level=1)
    return len(labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iconify", action="store_true")
    args = parser.parse_args()
    if args.iconify:
        DATA = ROOT / "datasets/iconify/ui"
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (DATA / kind / split).mkdir(exist_ok=True, parents=True)
    (DATA / "data.yaml").write_text(
        f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\nnames: [icon]\n",
        encoding="utf8",
    )
    with ProcessPoolExecutor(8, initializer=setup, initargs=(args.iconify,)) as pool:
        counts = list(pool.map(generate, range(10300), chunksize=20))
    print(
        "train",
        sum(counts[:10000]),
        "val",
        sum(counts[10000:]),
        "negative",
        counts.count(0),
    )
