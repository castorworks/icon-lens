"""Local icon catalog and RGBA renderer."""

import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor

from PIL import Image
from resvg_py import svg_to_bytes

from iconlens.core.paths import CATALOG, ICON_ASSETS, PNG, ROOT

SIZES = (12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 48, 64, 96, 128)


def entries():
    metadata = json.loads(
        (ICON_ASSETS / "metadata/icon-families.json").read_text(encoding="utf8")
    )
    for path in sorted((ICON_ASSETS / "svgs").glob("*/*.svg")):
        item = metadata[path.stem]
        style = path.parent.name
        yield {
            "name": path.stem,
            "style": style,
            "unicode": item["unicode"],
            "aliases": item.get("aliases", {}).get("names", []),
            "svg": path.relative_to(ICON_ASSETS).as_posix(),
            "png": f"datasets/icons/{style}/{{size}}/{path.stem}.png",
        }


def render(row):
    # Older catalogs included the original asset directory in the SVG path.
    source = ICON_ASSETS / "svgs" / row["style"] / f"{row['name']}.svg"
    svg = source.read_text(encoding="utf8")
    row["sha256"] = hashlib.sha256(svg.encode()).hexdigest()
    for size in SIZES:
        target = ROOT / row["png"].format(size=size)
        data = svg_to_bytes(
            svg_string=svg.replace("<svg ", f'<svg width="{size}" height="{size}" ', 1),
            skip_system_fonts=True,
        )
        with Image.open(io.BytesIO(data)) as im:
            if im.mode != "RGBA" or im.size != (size, size) or not im.getbbox():
                raise ValueError(str(target))
        target.write_bytes(data)
    return row


def build():
    rows = list(entries())
    if not rows:
        raise FileNotFoundError(ICON_ASSETS / "svgs")
    CATALOG.parent.mkdir(exist_ok=True, parents=True)
    for style in {r["style"] for r in rows}:
        for size in SIZES:
            (PNG / style / str(size)).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, row in enumerate(pool.map(render, rows, chunksize=32)):
            rows[i] = row
            if (i + 1) % 1000 == 0:
                print(i + 1, row["style"], flush=True)
    data = {"sizes": SIZES, "icons": rows}
    CATALOG.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    print(len(rows), "icons,", len(rows) * len(SIZES), "PNGs")


if __name__ == "__main__":
    build()
