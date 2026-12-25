import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from iconlens.data.build_semantics import compile_dictionary, convert, resolve, validate
from iconlens.data.semantics import rules


def variant(library, original, *aliases):
    if library == "fa":
        return convert(
            {"name": original, "aliases": list(aliases), "style": "solid"}, True
        )
    return convert(
        {
            "id": f"{library}:{original}",
            "library": library,
            "original_name": original,
            "style": "test",
            "aliases": list(aliases),
        },
        False,
    )


class SemanticsTests(unittest.TestCase):
    def test_additional_sources(self):
        rows = [
            variant("ph", "magnifying-glass-thin"),
            variant("tabler", "search"),
            variant("mdi", "magnify"),
            variant("bi", "search"),
            variant("heroicons", "magnifying-glass-20-solid"),
            variant("carbon", "search"),
            variant("ion", "search-outline"),
            variant("codicon", "search-compact"),
        ]
        self.assertEqual({r["name"] for r in rows}, {"magnifying-glass"})
        self.assertEqual(variant("tabler", "brand-github")["name"], "github")
        self.assertEqual(variant("tabler", "apple")["name"], "apple-whole")
        self.assertEqual(variant("tabler", "brand-apple")["name"], "apple")
        self.assertEqual(variant("ph", "x-logo-fill")["name"], "x-twitter")
        self.assertEqual(variant("ph", "x-fill")["name"], "xmark")
        self.assertEqual(variant("bi", "subtract")["name"], "shape-subtract")
        self.assertEqual(variant("codicon", "settings")["name"], "sliders")

    def test_all_sources_and_aliases(self):
        rows = [
            variant("fa", "magnifying-glass", "search"),
            variant("fluent", "search-24-filled"),
            variant("material-symbols", "search-outline-rounded"),
            variant("ep", "search"),
            variant("lucide", "search"),
            variant("ant-design", "search-outlined", "search-o"),
        ]
        d = compile_dictionary(rows)
        validate(rows, d)
        for key in [
            "搜索",
            "查找",
            "FIND",
            "search",
            "search_o",
            "Magnifying Glass",
            "fluent:search",
            "fa:solid:magnifying-glass",
        ]:
            self.assertEqual(resolve(d, key), ["magnifying-glass"])
        self.assertEqual(len(d["concepts"]["magnifying-glass"]["sources"]), 6)

    def test_source_disambiguation(self):
        rows = [
            variant("fa", "apple"),
            variant("ep", "apple"),
            variant("lucide", "apple"),
            variant("ant-design", "apple-filled"),
            variant("fa", "x"),
            variant("ant-design", "x-outlined"),
            variant("lucide", "x"),
            variant("lucide", "delete"),
            variant("fluent", "delete-16-regular"),
            variant("ep", "upload-filled"),
            variant("ep", "upload"),
        ]
        d = compile_dictionary(rows)
        validate(rows, d)
        self.assertEqual(resolve(d, "apple"), ["apple", "apple-whole"])
        self.assertEqual(resolve(d, "canonical:apple"), ["apple"])
        self.assertEqual(resolve(d, "ep:apple"), ["apple-whole"])
        self.assertEqual(resolve(d, "ant-design:x"), ["x-twitter"])
        self.assertEqual(resolve(d, "lucide:x"), ["xmark"])
        self.assertEqual(resolve(d, "fa:x"), ["x"])
        self.assertEqual(resolve(d, "delete"), ["delete-left", "trash"])
        self.assertEqual(resolve(d, "ep:upload"), ["upload"])
        self.assertEqual(resolve(d, "ep:upload-filled"), ["cloud-arrow-up"])
        self.assertEqual(resolve(d, "canonical:missing"), [])

    def test_shared_keywords_do_not_merge_classes(self):
        rows = [variant("fa", name) for name in ("bookmark", "star", "heart")]
        self.assertEqual(
            resolve(compile_dictionary(rows), "收藏"), ["bookmark", "heart", "star"]
        )

    def test_conflicting_rules_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.txt"
            path.write_text("[测试]\na|甲|same\nb|乙|same", encoding="utf8")
            with self.assertRaises(ValueError):
                rules(path)
