"""Curated source-specific mappings. Search aliases never imply equivalence."""

import re
import unicodedata
from functools import lru_cache

from iconlens.core.paths import ROOT

RULES = ROOT / "configs/semantics.txt"
OUT = ROOT / "datasets/unified"
BRAND_AFFIXES = {
    "ph": ("", "-logo"),
    "tabler": ("brand-", ""),
    "carbon": ("logo-", ""),
    "ion": ("logo-", ""),
}


def token(value):
    text = unicodedata.normalize("NFKC", value).strip().casefold()
    return re.sub(r"[-_\s]+", "-", text)


@lru_cache
def rules(path=RULES):
    labels, mappings = {}, {}
    category = None
    for line in path.read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            category = line[1:-1]
            continue
        fields = line.split("|")
        if not category or not 2 <= len(fields) <= 4:
            raise ValueError(line)
        name, zh, sources, terms = fields + [""] * (4 - len(fields))
        if not name or not zh or name in labels:
            raise ValueError(line)
        labels[name] = {"zh": zh, "category": category, "keywords": terms.split()}
        for source in sources.split():
            if source in mappings:
                raise ValueError(f"Duplicate rule: {source}")
            mappings[source] = name
    return labels, mappings


def canonical(library, base, original):
    mapping = rules()[1]
    for source in (f"{library}:{original}", f"{library}:{base}"):
        if source in mapping:
            return mapping[source]
    if library == "fa":
        return base
    # Limit prefix removal to known brand IDs. Some names also denote objects.
    if library in BRAND_AFFIXES:
        prefix, suffix = BRAND_AFFIXES[library]
        brand = base.removeprefix(prefix).removesuffix(suffix)
        if brand != base and brand in known_brands():
            return brand
    return mapping.get(base, base)


@lru_cache
def known_brands():
    return frozenset(
        (ROOT / "configs/brand-names.txt").read_text(encoding="utf8").split()
    )
