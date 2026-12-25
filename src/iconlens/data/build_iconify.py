"""Build a separate, pinned Iconify dataset without changing stock assets."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from urllib.request import urlopen

from iconlens.core.paths import ROOT
from iconlens.data.build_icons import SIZES
from iconlens.data.iconify_render import OUT, paths, render_library, vector
from iconlens.data.semantics import canonical
from iconlens.recognition.recognize import build as build_index

CONFIG = ROOT / "configs/iconify.json"
HOLDOUT = "lucide"
# Only suffixes used for presentation in the respective collection.
STYLES = {
    "ph": ("regular", {"thin", "light", "bold", "fill", "duotone"}),
    "tabler": ("outline", {"filled"}),
    "mdi": ("regular", {"outline"}),
    "bi": ("outline", {"fill"}),
    "carbon": ("regular", {"filled", "outline", "solid", "fill"}),
    "ion": ("regular", {"outline", "sharp"}),
    "codicon": ("regular", {"filled", "compact"}),
}


def fetch(path, url, sha, offline):
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
        return
    if offline:
        raise ValueError(f"Missing or corrupt cache: {path}")
    with urlopen(url, timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch: {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    temp.write_bytes(data)
    temp.replace(path)


def source(key, revision, entry, offline):
    path = OUT / f"raw/{key}.json"
    url = f"https://raw.githubusercontent.com/iconify/icon-sets/{revision}/json/{key}.json"
    fetch(path, url, entry["sha256"], offline)
    fetch(
        OUT / f"licenses/{key}.txt",
        entry["license_url"],
        entry["license_sha256"],
        offline,
    )
    data = json.loads(path.read_bytes())
    if data["prefix"] != key or any(
        not re.fullmatch("[a-z0-9-]+", n) for n in data["icons"]
    ):
        raise ValueError(key)
    return data


def normalize(key, n):
    if key == "heroicons":
        match = re.fullmatch(r"(.+?)(?:-(16|20))?-solid", n)
        if match:
            return match[1], "solid", int(match[2] or 24)
        return n, "outline", 24
    if key in STYLES:
        default, suffixes = STYLES[key]
        base, _, suffix = n.rpartition("-")
        if base and suffix in suffixes:
            return base, suffix, None
        return n, default, None
    if key == "fluent":
        match = re.fullmatch(r"(.+)-(\d+)-(regular|filled|light)", n)
        if match:
            return match[1], match[3], int(match[2])
    if key == "material-symbols":
        for suffix in (
            "outline-rounded",
            "outline-sharp",
            "rounded",
            "sharp",
            "outline",
        ):
            if n.endswith("-" + suffix):
                return n.removesuffix("-" + suffix), suffix, None
        return n, "regular", None
    if key in ("ant-design", "ep"):
        base, _, style = n.rpartition("-")
        if style in ("filled", "outlined", "twotone", "bold"):
            return base, style, None
    return n, "outline" if key == "lucide" else "default", None


def entries(key, data, hashes):
    aliases = defaultdict(list)
    for name, alias in data.get("aliases", {}).items():
        if set(alias) != {"parent"}:
            raise ValueError(f"Transformed alias requires a separate render: {name}")
        aliases[alias["parent"]].append(name)
    categories = defaultdict(list)
    for cat, names in data.get("categories", {}).items():
        for name in names:
            categories[name].append(cat)
    for n, item in data["icons"].items():
        if item.get("hidden"):
            continue
        svg, w, h = vector(data, item)
        src, png = paths(key, n)
        base, style, size = normalize(key, n)
        name = canonical(key, base, n)
        yield {
            "id": f"{key}:{n}",
            "library": key,
            "original_name": n,
            "name": name,
            "aliases": sorted({n, base, *aliases[n]} - {name}),
            "categories": categories[n],
            "style": f"{key}-{style}",
            "native_size": size,
            "viewbox": [w, h],
            "svg": (OUT / src).relative_to(ROOT).as_posix(),
            "png": (OUT / png).relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(svg.encode()).hexdigest(),
            "alpha_sha256": hashes[n],
        }


def partition(rows):
    # Keep all IDs searchable, but sample an identical alpha stack only once.
    seen = {}
    for row in sorted(rows, key=lambda r: r["library"] == HOLDOUT):
        digest = row["alpha_sha256"]
        if digest in seen:
            row["duplicate_of"] = seen[digest]
            row["split"] = "duplicate"
        else:
            seen[digest] = row["id"]
            row["split"] = "val" if row["library"] == HOLDOUT else "train"


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def build(workers, offline, verify):
    compile_catalog(
        offline, lambda key, data: render_library(key, data, workers, verify)
    )


def compile_catalog(offline, render):
    config = json.loads(CONFIG.read_bytes())
    rows = []
    libraries = {}
    for key, entry in config["libraries"].items():
        data = source(key, config["revision"], entry, offline)
        hashes = render(key, data)
        if len(hashes) != data["info"]["total"] or set(hashes) != {
            n for n, item in data["icons"].items() if not item.get("hidden")
        }:
            raise ValueError(f"Unexpected count for {key}")
        rows.extend(entries(key, data, hashes))
        libraries[key] = {
            **entry,
            **data["info"],
            "lastModified": data["lastModified"],
            "license_file": f"licenses/{key}.txt",
            "hidden": len(data["icons"]) - len(hashes),
        }
    partition(rows)
    summary = {
        "revision": config["revision"],
        "libraries": libraries,
        "sizes": SIZES,
        "holdout": HOLDOUT,
        "splits": dict(Counter(r["split"] for r in rows)),
        "icons_count": len(rows),
        "names": len({r["name"] for r in rows}),
        "unique_svg": len({r["sha256"] for r in rows}),
        "png_count": len(rows) * len(SIZES),
    }
    save(OUT / "catalog.json", {"sizes": SIZES, "icons": rows})
    notice = [
        "# Icon sources",
        f"Imported from https://github.com/iconify/icon-sets/tree/{config['revision']}/json .",
        (
            "IconLens wrapped the SVG bodies in viewBoxes, rendered RGBA PNGs at 14 sizes, "
            "normalized names and composited tinted masks into synthetic UI images."
        ),
    ]
    for key, info in libraries.items():
        author = info["author"]
        notice.append(
            f"- [{info['name']}]({author['url']}) by {author['name']} "
            f"([license](licenses/{key}.txt), [source]({info['license_url']}))"
        )
    (OUT / "ATTRIBUTION.md").write_text("\n\n".join(notice) + "\n", encoding="utf8")
    build_index(OUT / "catalog.json", OUT / "index.npz")
    save(OUT / "summary.json", summary)
    print(summary["splits"], summary["png_count"], "PNGs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Read existing renders and rebuild metadata and index",
    )
    args = parser.parse_args()
    build(args.workers, args.offline, args.verify)
