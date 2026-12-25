"""Dataset archive tests on a disposable miniature dataset."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from iconlens.data import dataset_verify, package_dataset


class DatasetPackageTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name) / "repo"
        files = {
            "datasets/unified/catalog.json": {"sizes": [12], "icons": []},
            "datasets/unified/dictionary.json": {"concepts": {}, "terms": {}},
            "datasets/unified/glossary.tsv": "主名\t中文\n",
            "datasets/unified/ambiguities.json": {},
            "datasets/unified/index.npz": b"not-a-real-index",
            "datasets/unified/summary.json": {
                "review_revision": 3,
                "variants": 2,
                "concepts": 1,
                "confirmed": 1,
                "libraries": {"fa": 1, "lucide": 1},
            },
            "datasets/semantic-review/decisions.json": {"revision": 3, "events": []},
            "datasets/iconify/catalog.json": {"sizes": [12], "icons": []},
            "datasets/iconify/summary.json": {"revision": "30edee7", "icons_count": 1},
            "datasets/iconify/ATTRIBUTION.md": "# Icon sources\n",
            "datasets/icons/solid/12/house.png": b"png-a",
            "datasets/iconify/icons/lucide/12/house.png": b"png-b",
            "datasets/iconify/svg/lucide/house.svg": b"<svg/>",
            "datasets/iconify/licenses/lucide.txt": b"ISC",
        }
        for name, value in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(value, bytes):
                path.write_bytes(value)
            elif isinstance(value, str):
                path.write_text(value, encoding="utf8")
            else:
                path.write_text(json.dumps(value), encoding="utf8")
        self.out = Path(holder.name) / "releases"
        for target, value in (
            ("ROOT", self.root),
            ("OUT", self.out),
            ("read_log", lambda: {"revision": 3}),
        ):
            patcher = patch.object(package_dataset, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def build(self):
        return package_dataset.build(log=lambda line: None)

    def extract(self, archive, name):
        folder = archive.parent / name
        with ZipFile(archive) as bundle:
            bundle.extractall(folder)
        return folder

    def test_build_and_verify(self):
        archive = self.build()
        self.assertEqual(archive.name, "icon-lens-dataset-r3.zip")
        manifest = dataset_verify.verify_archive(archive)
        self.assertEqual(manifest["review_revision"], 3)
        self.assertEqual(manifest["trees"]["datasets/icons"]["files"], 1)
        self.assertEqual(manifest["trees"]["datasets/iconify/icons"]["bytes"], 5)
        self.assertEqual(manifest["archive"]["files"], len(manifest["files"]) + 4)
        self.assertIn("README.md", manifest["files"])
        self.assertIn("verify.py", manifest["files"])
        self.assertNotIn("datasets/iconify/raw/x", manifest["files"])
        sidecar = archive.with_name(archive.name + ".sha256").read_text("utf8")
        self.assertEqual(sidecar.split()[0], package_dataset.digest(archive))
        readme = ZipFile(archive).read("README.md").decode("utf8")
        self.assertIn("review_revision = 3", readme)
        self.assertIn("内部交接", readme)
        dataset_verify.verify_folder(self.extract(archive, "restored"))

    def test_unpublished_index_is_refused(self):
        summary = self.root / "datasets/unified/summary.json"
        summary.write_text(
            json.dumps({"review_revision": 2, "variants": 2}), encoding="utf8"
        )
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.out.exists() and list(self.out.iterdir()))

    def test_changed_file_is_rejected(self):
        archive = self.build()
        folder = self.extract(archive, "changed")
        target = folder / "datasets/iconify/icons/lucide/12/house.png"
        target.write_bytes(b"tampered")
        with self.assertRaises(SystemExit):
            dataset_verify.verify_folder(folder)

    def test_failed_rebuild_preserves_previous_package(self):
        archive = self.build()
        checksum = archive.with_suffix(".zip.sha256")
        original = archive.read_bytes(), checksum.read_bytes()
        (self.root / "datasets/unified/index.npz").unlink()
        with self.assertRaisesRegex(ValueError, "index.npz"):
            self.build()
        self.assertEqual((archive.read_bytes(), checksum.read_bytes()), original)

    def test_revision_change_during_build(self):
        with (
            patch.object(package_dataset, "check_published", side_effect=[3, 4]),
            self.assertRaisesRegex(ValueError, "打包期间"),
        ):
            self.build()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_reject_noncanonical_archive_path(self):
        archive = self.build()
        with ZipFile(archive, "a") as bundle:
            bundle.writestr("datasets/icons/../extra", b"unexpected")
        with self.assertRaisesRegex(SystemExit, "Invalid archive path"):
            dataset_verify.verify_archive(archive)

    def test_extra_file_is_rejected(self):
        archive = self.build()
        folder = self.extract(archive, "extra")
        (folder / "datasets/icons/solid/12/extra.png").write_bytes(b"extra")
        with self.assertRaises(SystemExit):
            dataset_verify.verify_folder(folder)
        with ZipFile(archive, "a") as bundle:
            bundle.writestr("notes.txt", "unexpected")
        with self.assertRaises(SystemExit):
            dataset_verify.verify_archive(archive)


if __name__ == "__main__":
    unittest.main()
