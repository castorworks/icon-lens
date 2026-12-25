"""Render the pinned Iconify SVG subset into independent RGBA views."""

import hashlib
import io
from concurrent.futures import ProcessPoolExecutor

from PIL import Image
from resvg_py import svg_to_bytes

from iconlens.core.paths import ROOT
from iconlens.data.build_icons import SIZES

OUT = ROOT / "datasets/iconify"


def vector(data, item):
    if set(item) - {"body", "width", "height", "hidden"}:
        raise ValueError("Unsupported SVG transform or field")
    # Iconify omits the default 16 x 16 viewBox (Bootstrap and Codicons).
    width = item.get("width", data.get("width", 16))
    height = item.get("height", data.get("height", 16))
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" color="black">{item["body"]}</svg>'
    return svg, width, height


def paths(key, name):
    return f"svg/{key}/{name}.svg", f"icons/{key}/{{size}}/{name}.png"


def render(job):
    key, name, svg, verify = job
    src, template = paths(key, name)
    if verify:
        if (OUT / src).read_bytes() != svg.encode():
            raise ValueError(src)
    else:
        (OUT / src).write_bytes(svg.encode())
    digest = hashlib.sha256()
    for size in SIZES:
        scaled = svg.replace("<svg ", f'<svg width="{size}" height="{size}" ', 1)
        data = svg_to_bytes(svg_string=scaled, skip_system_fonts=True)
        with Image.open(io.BytesIO(data)) as image:
            if (
                image.mode != "RGBA"
                or image.size != (size, size)
                or not image.getbbox()
            ):
                raise ValueError((key, name, size))
            digest.update(image.getchannel("A").tobytes())
        target = OUT / template.format(size=size)
        if verify:
            if target.read_bytes() != data:
                raise ValueError(f"PNG mismatch: {target}")
        else:
            target.write_bytes(data)
    return name, digest.hexdigest()


def render_library(key, data, workers, verify=False):
    (OUT / "svg" / key).mkdir(parents=True, exist_ok=True)
    for size in SIZES:
        (OUT / "icons" / key / str(size)).mkdir(parents=True, exist_ok=True)
    jobs = [
        (key, n, vector(data, item)[0], verify)
        for n, item in data["icons"].items()
        if not item.get("hidden")
    ]
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, digest in pool.map(render, jobs, chunksize=24):
            results[n] = digest
            if len(results) % 2000 == 0:
                print(key, len(results), flush=True)
    return results
