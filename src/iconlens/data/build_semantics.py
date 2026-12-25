"""Compile an independent, source-aware catalog and shape index."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from iconlens.core.paths import CATALOG, ROOT
from iconlens.data.build_iconify import normalize, save
from iconlens.data.build_icons import SIZES
from iconlens.data.semantic_review import Review, read_log
from iconlens.data.semantics import OUT, canonical, rules, token
from iconlens.recognition.recognize import build as build_index


def convert(row, stock):
    if stock:
        library = "fa"
        original = base = row["name"]
        identifier = f"fa:{row['style']}:{original}"
        style = f"fa-{row['style']}"
    else:
        library = row["library"]
        original = row["original_name"]
        base = normalize(library, original)[0]
        identifier = row["id"]
        style = row["style"]
    name = canonical(library, base, original)
    aliases = sorted({*row["aliases"], base, original} - {name})
    return {
        **row,
        "library": library,
        "id": identifier,
        "original_name": original,
        "base_name": base,
        "style": style,
        "name": name,
        "aliases": aliases,
    }


def compile_dictionary(rows, definitions=None):
    if definitions is None:
        definitions = rules()[0]
    concepts = {}
    terms = defaultdict(set)
    sources = defaultdict(dict)
    for row in rows:
        name, lib, base = row["name"], row["library"], row["base_name"]
        concept = concepts.setdefault(
            name, {"sources": defaultdict(set), "variants": 0, "aliases": set()}
        )
        concept["variants"] += 1
        concept["sources"][lib].add(base)
        concept["aliases"].update(row["aliases"])
        for value in {row["original_name"], base, *row["aliases"]}:
            terms[token(f"{lib}:{value}")].add(name)
        terms[token(row["id"])].add(name)
        original = row["original_name"]
        previous = sources[lib].setdefault(original, name)
        if previous != name:
            options = previous if isinstance(previous, list) else [previous]
            sources[lib][original] = sorted({*options, name})
    for name, concept in concepts.items():
        concept["sources"] = {
            lib: sorted(names) for lib, names in concept["sources"].items()
        }
        concept["aliases"] = sorted(concept["aliases"])
        if name in definitions:
            concept.update(definitions[name])
        for term in [
            name,
            *concept["aliases"],
            *concept.get("keywords", []),
            concept.get("zh"),
        ]:
            if term:
                terms[token(term)].add(name)
    return {
        "concepts": dict(sorted(concepts.items())),
        "terms": {key: sorted(names) for key, names in sorted(terms.items())},
        "by_source": sources,
    }


def resolve(dictionary, query):
    # An explicit ID or primary source name wins over a historical alias.
    key = token(query)
    library, sep, original = key.partition(":")
    if library == "canonical" and sep:
        return [original] if original in dictionary["concepts"] else []
    if sep:
        primary = dictionary["by_source"].get(library, {}).get(original)
        if primary:
            return primary if isinstance(primary, list) else [primary]
    return dictionary["terms"].get(key, [])


def validate(rows, dictionary):
    for row in rows:
        name = row["name"]
        if resolve(dictionary, row["id"]) != [name]:
            raise ValueError(f"Ambiguous source ID: {row['id']}")
        for value in {name, row["original_name"], row["base_name"], *row["aliases"]}:
            if name not in resolve(dictionary, value):
                raise ValueError(f"Missing term {value} for {row['id']}")


def write_glossary(path, concepts):
    libraries = sorted(
        {lib for c in concepts.values() for lib in c["sources"]},
        key=lambda lib: (lib != "fa", lib),
    )
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(
            ["主名", "中文", "类别", "来源数", "变体数", *libraries, "别名", "检索词"]
        )
        for name, item in sorted(
            concepts.items(), key=lambda pair: -len(pair[1]["sources"])
        ):
            sources = item["sources"]
            writer.writerow(
                [
                    name,
                    item.get("zh", ""),
                    item.get("category", ""),
                    len(sources),
                    item["variants"],
                    *[" ".join(sources.get(lib, [])) for lib in libraries],
                    " ".join(item["aliases"]),
                    " ".join(item.get("keywords", [])),
                ]
            )


def load_rows():
    rows = []
    for stock, path in [
        (True, CATALOG),
        (False, ROOT / "datasets/iconify/catalog.json"),
    ]:
        catalog = json.loads(path.read_bytes())
        if "sizes" not in catalog:
            raise ValueError("语义审核需要原始图标目录，后训练包仅支持截图校对与微调。")
        if catalog["sizes"] != list(SIZES):
            raise ValueError(f"Inconsistent render sizes: {path}")
        rows.extend(convert(row, stock) for row in catalog["icons"])
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source IDs")
    return rows


def build():
    log = read_log()
    review = Review(load_rows(), log["events"])
    rows = review.rows()
    dictionary = compile_dictionary(rows, review.labels)
    for name in review.confirmed:
        dictionary["concepts"][name]["confirmed"] = True
    validate(rows, dictionary)
    concepts = dictionary["concepts"]
    conflicts = {k: v for k, v in dictionary["terms"].items() if len(v) > 1}
    libraries = Counter(r["library"] for r in rows)
    summary = {
        "review_revision": log["revision"],
        "confirmed": len(review.confirmed),
        "variants": len(rows),
        "libraries": dict(libraries),
        "concepts": len(concepts),
        "cross_library": sum(len(c["sources"]) > 1 for c in concepts.values()),
        "labeled": sum("zh" in c for c in concepts.values()),
        "labeled_variants": sum(c["variants"] for c in concepts.values() if "zh" in c),
        "search_terms": sum(":" not in k for k in dictionary["terms"]),
        "all_libraries": sum(
            len(c["sources"]) == len(libraries) for c in concepts.values()
        ),
        "mapped_variants": sum(r["name"] != r["base_name"] for r in rows),
        "ambiguous_terms": sum(":" not in k for k in conflicts),
    }
    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        save(stage / "dictionary.json", dictionary)
        write_glossary(stage / "glossary.tsv", concepts)
        save(stage / "ambiguities.json", conflicts)
        save(stage / "catalog.json", {"sizes": SIZES, "icons": rows})
        build_index(stage / "catalog.json", stage / "index.npz")
        save(stage / "summary.json", summary)
        for path in stage.iterdir():
            path.replace(OUT / path.name)
    print(summary)


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "query", nargs="?", help="Build if omitted, otherwise explain a name or alias"
    )
    args = parser.parse_args()
    if args.query is None:
        build()
    else:
        dictionary = json.loads((OUT / "dictionary.json").read_bytes())
        names = resolve(dictionary, args.query)
        if not names:
            parser.error("Unknown icon name or alias")
        print(
            json.dumps(
                {n: dictionary["concepts"][n] for n in names},
                ensure_ascii=False,
                indent=2,
            )
        )
