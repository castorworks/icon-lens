import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import torch
from torch.nn import functional as F

from iconlens.recognition.icon_features import Encoder
from iconlens.training import setup_training
from iconlens.training.adapt_features import fit, fold_projection, mine


class TrainingKitTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.archive = self.root / "kit.zip"
        with ZipFile(self.archive, "w") as z:
            z.writestr("models/stock/catalog.json", b"{}")
            z.writestr("models/pretrained/yolo11n.pt", b"detector")
            z.writestr("datasets/ui/images/train/0.png", b"image")
        self.enterContext(
            patch.object(
                setup_training,
                "SHA256",
                hashlib.sha256(self.archive.read_bytes()).hexdigest(),
            )
        )

    def test_install_and_reject_overwrite(self):
        setup_training.install(self.root, self.archive)
        for name in setup_training.TARGETS:
            self.assertTrue((self.root / name).exists())
        with self.assertRaises(FileExistsError):
            setup_training.install(self.root, self.archive)

    def test_download_training_archive_without_credentials(self):
        hub = Mock()
        hub.hf_hub_download.return_value = str(self.archive)
        with patch.dict(sys.modules, huggingface_hub=hub):
            setup_training.install(self.root)
        hub.hf_hub_download.assert_called_once_with(
            repo_id="riclava/icon-lens",
            filename="post-training/v1.0.0/iconlens-post-training-v1.0.0.zip",
            token=False,
        )
        self.assertTrue((self.root / "models/stock/catalog.json").is_file())

    def test_reject_other_catalog(self):
        (self.root / "models").mkdir()
        (self.root / "models/catalog.json").write_text("{}")
        with self.assertRaises(FileExistsError):
            setup_training.install(self.root, self.archive)
        self.assertFalse((self.root / "datasets/ui").exists())

    def test_untrusted_checkpoint_never_extracted(self):
        self.archive.write_bytes(b"no")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            setup_training.install(self.root, self.archive)
        self.assertFalse((self.root / "models/stock").exists())

    def test_rollback_partial_install(self):
        original = Path.rename

        def rename(src, dest):
            if dest == self.root / "models/stock":
                raise PermissionError("test")
            return original(src, dest)

        with patch.object(Path, "rename", rename), self.assertRaises(PermissionError):
            setup_training.install(self.root, self.archive)
        for name in setup_training.TARGETS:
            self.assertFalse((self.root / name).exists())


class AdaptationTests(unittest.TestCase):
    def test_projection_matches_reencoding(self):
        torch.manual_seed(71)
        net = Encoder().eval()
        inputs = torch.randn(7, 1, 32, 32)
        with torch.no_grad():
            net.body[-1].running_mean.normal_()
            net.body[-1].running_var.uniform_(0.2, 1.5)
            net.body[-1].bias.normal_()
            transform = torch.eye(128) + torch.randn(128, 128) * 0.005
            expected = F.normalize(F.linear(net(inputs), transform))
            fold_projection(net, transform)
            torch.testing.assert_close(net(inputs), expected)

    def test_mining_and_learning(self):
        refs = torch.eye(8)
        labels = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6])
        queries = F.normalize(refs[:2] + 1.1 * refs[3])
        targets = labels[:2]
        pairs = mine(queries, targets, refs, labels)
        self.assertTrue(torch.equal(labels[pairs[:, 0]], targets))
        self.assertTrue((labels[pairs[:, 1:]] != targets[:, None]).all())
        transform, losses = fit(queries, targets, refs, labels, 2)
        self.assertFalse(torch.equal(transform, torch.eye(8)))
        self.assertLess(losses[1], losses[0])
