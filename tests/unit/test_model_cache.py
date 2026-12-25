import hashlib
import io
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from iconlens import IconLens
from iconlens import model_cache as cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                ICONLENS_CACHE_DIR=str(self.base),
                ICONLENS_TOKEN="test-only",
                HF_TOKEN="unused-hf-token",
                HF_TOKEN_PATH=str(self.base / "hf-token"),
                HF_HUB_OFFLINE="0",
            )
        )
        stream = io.BytesIO()
        with ZipFile(stream, "w") as z:
            z.writestr("model", b"ok")
            z.writestr("../outside", b"ignored")
        data = stream.getvalue()
        self.enterContext(
            patch.object(cache, "ARCHIVE_SHA256", hashlib.sha256(data).hexdigest())
        )
        self.enterContext(
            patch.object(cache, "FILES", {"model": hashlib.sha256(b"ok").hexdigest()})
        )
        self.get = self.enterContext(patch.object(cache.requests, "get"))
        self.response = self.get.return_value.__enter__.return_value
        self.response.status_code = 200
        self.response.iter_content.return_value = [data]

    def test_anonymous_hf_and_offline_cache(self):
        (self.base / "hf-token").write_text("unused-token", encoding="utf8")
        self.response.iter_content.return_value = [b"o", b"k"]
        root = cache.default_model()
        self.assertEqual((root / "model").read_bytes(), b"ok")
        self.get.assert_called_once()
        self.assertEqual(self.get.call_args.args[0], f"{cache.HF_BASE}/model")
        self.assertNotIn("Authorization", self.get.call_args.kwargs.get("headers", {}))
        self.assertEqual(cache.default_model(), root)
        self.get.assert_called_once()

    def test_anonymous_github_fallback(self):
        bad = MagicMock()
        bad.__enter__.return_value.status_code = 403
        self.get.side_effect = [bad, self.get.return_value]
        self.assertTrue(cache._valid(cache.default_model()))
        self.assertEqual(
            [call.args[0] for call in self.get.call_args_list],
            [f"{cache.HF_BASE}/model", cache.ASSET],
        )
        for call in self.get.call_args_list:
            self.assertNotIn("Authorization", call.kwargs.get("headers", {}))

    def test_hf_partial_failure_and_checksum_mismatch(self):
        bad = MagicMock()
        response = bad.__enter__.return_value
        response.status_code = 200
        response.iter_content.return_value = [b"truncated"]
        self.get.side_effect = [bad, self.get.return_value]
        self.assertEqual((cache.default_model() / "model").read_bytes(), b"ok")
        self.assertEqual(self.get.call_args.args[0], cache.ASSET)

    def test_both_sources_fail_without_leaking_signed_urls(self):
        self.get.side_effect = cache.requests.Timeout("signed-url-secret")
        with self.assertRaises(RuntimeError) as error:
            cache.default_model()
        self.assertIn("Hugging Face", str(error.exception))
        self.assertIn("GitHub", str(error.exception))
        self.assertNotIn("signed-url-secret", str(error.exception))
        self.assertFalse((self.base / cache.VERSION).exists())

    def test_hf_offline_skips_hub(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        cache.default_model()
        self.get.assert_called_once()
        self.assertEqual(self.get.call_args.args[0], cache.ASSET)

    def test_repair_only_downloads_invalid_files(self):
        root = self.base / cache.VERSION
        root.mkdir()
        (root / "existing").write_bytes(b"good")
        (root / "model").write_bytes(b"bad")
        self.response.iter_content.return_value = [b"ok"]
        with patch.dict(cache.FILES, existing=hashlib.sha256(b"good").hexdigest()):
            self.assertTrue(cache._valid(cache.default_model()))
        self.get.assert_called_once()
        self.assertEqual(self.get.call_args.args[0], f"{cache.HF_BASE}/model")

    def test_late_failure_does_not_publish_partial_cache(self):
        first = MagicMock()
        first.__enter__.return_value.status_code = 200
        first.__enter__.return_value.iter_content.return_value = [b"ok"]
        self.get.side_effect = [
            first,
            cache.requests.Timeout(),
            cache.requests.Timeout(),
        ]
        with (
            patch.dict(cache.FILES, second=hashlib.sha256(b"second").hexdigest()),
            self.assertRaisesRegex(RuntimeError, "GitHub fallback failed"),
        ):
            cache.default_model()
        self.assertFalse((self.base / cache.VERSION).exists())
        self.assertEqual(self.get.call_args.args[0], cache.ASSET)

    def test_concurrent_first_use_offline_and_repair(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        with ThreadPoolExecutor(3) as pool:
            roots = list(pool.map(lambda _: cache.default_model(), range(3)))
        self.assertEqual(len(set(roots)), 1)
        self.get.assert_called_once()
        self.assertFalse((self.base / "outside").exists())
        with patch.object(cache.requests, "get", side_effect=AssertionError):
            self.assertEqual(cache.default_model(), roots[0])
        target = roots[0] / "model"
        target.write_bytes(b"no")
        self.assertEqual((cache.default_model() / "model").read_bytes(), b"ok")
        self.assertEqual(self.get.call_count, 2)

    def test_bad_archive_does_not_publish(self):
        self.response.iter_content.return_value = [b"truncated"]
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            cache.default_model()
        self.assertFalse((self.base / cache.VERSION).exists())

    def test_both_sources_unavailable(self):
        self.response.status_code = 404
        with self.assertRaisesRegex(RuntimeError, "GitHub fallback failed"):
            IconLens()

    def test_explicit_path_and_unsupported_device_skip_download(self):
        with self.assertRaises(FileNotFoundError):
            IconLens(self.base)
        with self.assertRaises(ValueError):
            IconLens(device="cuda:bad")
        self.get.assert_not_called()
