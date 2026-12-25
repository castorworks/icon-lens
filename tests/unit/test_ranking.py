import unittest

import numpy as np

from iconlens.detection.onnx_cpu import OnnxFeatures
from iconlens.detection.ranking import Ranking


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.names = np.array(
            [
                "xmark",
                "close-small",
                "clock",
                "clock-hour-4",
                "issue-draft",
                "circle-dot-dashed",
            ]
        )
        self.policy = Ranking(
            {
                "candidates": 5,
                "min_match": 0.84,
                "strong_match": 0.96,
                "margin": 0.003,
                "variants": {"close-small": "xmark"},
            },
            self.names,
        )

    def test_weak_and_strong_matches(self):
        self.assertFalse(self.policy.accept(0.955, 0.81, 0.94))
        self.assertTrue(self.policy.accept(0.935, 0.97, 0.94))
        self.assertFalse(self.policy.accept(0.91, 0.99, 0.94))
        self.assertTrue(self.policy.accept(0.95, 0.90, 0.94))

    def test_variants_and_independent_concepts(self):
        for first, shape, delta, expected in [
            (1, 1, 0.001, 0),
            (1, 1, 0.01, 1),
            (3, 2, 0.002, 2),
            (3, 3, 0.002, 3),
            (4, 5, 0.001, 4),
        ]:
            scores = np.zeros(6)
            scores[first] = 0.98
            scores[{1: 0, 3: 2, 4: 5}[first]] = 0.98 - delta
            item = {}
            self.policy.rerank(scores, np.eye(6)[shape], item)
            self.assertEqual(scores.argmax(), expected)
            if first != expected:
                self.assertEqual(item["raw_name"], self.names[first])
                self.assertAlmostEqual(item["raw_margin"], delta)
            else:
                self.assertFalse(item)

    def test_shortlist_keeps_all_views_and_last_reference(self):
        rng = np.random.default_rng(77)
        encoder = OnnxFeatures.__new__(OnnxFeatures)
        encoder.starts = np.array([0, 1, 4, 6, 8, 9])
        encoder.refs = rng.normal(size=(7, 13)).astype("f")
        z = rng.normal(size=(2, 3, 7)).astype("f")
        ids = self.policy.candidates(np.array([[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]]))
        got = encoder.shortlist(z, ids)
        exact = np.maximum.reduceat(z @ encoder.refs, encoder.starts, axis=2).max(1)
        for i, keep in enumerate(ids):
            np.testing.assert_allclose(got[i, keep], exact[i, keep], atol=1e-6)
            self.assertEqual(np.isfinite(got[i]).sum(), 5)
