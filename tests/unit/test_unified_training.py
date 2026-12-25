import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from iconlens.data.unified_views import holdout
from iconlens.training.train_pipeline import run
from iconlens.training.train_unified import neighbors, sampling


class UnifiedTrainingTests(unittest.TestCase):
    def test_duplicate_shapes_stay_together(self):
        rows = [{"library": lib} for lib in ("fa", "lucide", "lucide", "lucide")]
        mask = holdout(rows, np.array([[1], [1], [2], [2]]))
        self.assertEqual(mask.tolist(), [False, False, True, True])

    def test_cross_library_sampling_stays_in_partition(self):
        rows = [
            {"name": "x", "library": "fa"},
            {"name": "x", "library": "lucide"},
            {"name": "x", "library": "bi"},
            {"name": "y", "library": "bi"},
        ]
        weights, choices = sampling(rows, [0, 2, 3])
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertEqual(choices, [[[2]], [[0]], [[3]]])

    def test_hard_negatives_exclude_same_name(self):
        labels = torch.tensor([0, 0, 1, 2, 3, 4, 5])
        near = neighbors(torch.eye(7), labels)
        self.assertFalse((labels[near] == labels[:, None]).any())


class PipelineTests(unittest.TestCase):
    def test_base_weights_and_resume(self):
        with (
            TemporaryDirectory() as tmp,
            patch("iconlens.training.train_pipeline.subprocess.run") as invoke,
        ):
            root = Path(tmp).resolve()
            base = root / "weights"
            for file in (
                "ui/full.yaml",
                "data/views.npy",
                "data/catalog.json",
                "data/index.npz",
                "weights/icon-detector.pt",
                "weights/icon-features.pt",
            ):
                path = root / file
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            run(root, base)
            calls = [call.args[0] for call in invoke.call_args_list]
            self.assertEqual(
                [cmd[3] for cmd in calls],
                ["train_detector", "train_unified", "export_onnx"],
            )
            self.assertIn(str(base / "icon-detector.pt"), calls[0])
            self.assertIn(str(base / "icon-features.pt"), calls[1])
            invoke.reset_mock()
            for name in ("icon-features.pt", "icon-detector.pt"):
                (root / "data" / name).touch()
            run(root, base)
            invoke.assert_called_once()
            self.assertEqual(invoke.call_args.args[0][3], "export_onnx")
