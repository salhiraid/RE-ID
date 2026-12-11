"""Exact AUC / EER (rank statistics on the raw scores) against a brute-force computation on small random data."""
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reid_eval.metrics import exact_auc, exact_eer  # noqa: E402


def brute_auc(p, n, wp=None, wn=None):
    """Mean over all (positive, negative) pairs of 1[p > n] + 1/2 1[p == n], weighted by w_p * w_n."""
    wp = np.ones(len(p)) if wp is None else wp
    wn = np.ones(len(n)) if wn is None else wn
    num = 0.0
    for i in range(len(p)):
        for j in range(len(n)):
            num += wp[i] * wn[j] * ((p[i] > n[j]) + 0.5 * (p[i] == n[j]))
    return num / (wp.sum() * wn.sum())


def brute_eer(p, n, wp=None, wn=None):
    """Candidate thresholds = every distinct score; accept when score >= t. Same definition as exact_eer, written as plain loops."""
    wp = np.ones(len(p)) if wp is None else wp
    wn = np.ones(len(n)) if wn is None else wn
    best = None
    for t in sorted(set(p.tolist()) | set(n.tolist())):
        far = sum(wn[j] for j in range(len(n)) if n[j] >= t) / wn.sum()
        frr = sum(wp[i] for i in range(len(p)) if p[i] < t) / wp.sum()
        d = abs(far - frr)
        if best is None or d < best[0]:
            best = (d, (far + frr) / 2)
    return best[1]


class ExactMetricsTest(unittest.TestCase):
    def test_auc_matches_brute_force(self):
        for seed in range(20):
            rng = np.random.RandomState(seed)
            # rounding creates ties on purpose; sizes vary
            p = np.round(rng.uniform(-1, 1, size=rng.randint(1, 40)) * 4) / 4
            n = np.round(rng.uniform(-1, 1, size=rng.randint(1, 60)) * 4) / 4
            self.assertAlmostEqual(exact_auc(p, n), brute_auc(p, n), delta=1e-9, msg=f"seed {seed}")

    def test_weighted_auc_matches_brute_force(self):
        for seed in range(20):
            rng = np.random.RandomState(100 + seed)
            p = np.round(rng.uniform(-1, 1, size=rng.randint(1, 30)) * 8) / 8
            n = np.round(rng.uniform(-1, 1, size=rng.randint(1, 50)) * 8) / 8
            wp, wn = rng.uniform(0.01, 2, size=len(p)), rng.uniform(0.01, 2, size=len(n))
            self.assertAlmostEqual(exact_auc(p, n, wp, wn), brute_auc(p, n, wp, wn), delta=1e-9, msg=f"seed {seed}")

    def test_eer_matches_brute_force(self):
        for seed in range(20):
            rng = np.random.RandomState(200 + seed)
            p = np.round(rng.normal(0.3, 0.3, size=rng.randint(1, 40)) * 20) / 20
            n = np.round(rng.normal(0.0, 0.3, size=rng.randint(1, 60)) * 20) / 20
            self.assertAlmostEqual(exact_eer(p, n), brute_eer(p, n), delta=1e-9, msg=f"seed {seed}")

    def test_weighted_eer_matches_brute_force(self):
        for seed in range(10):
            rng = np.random.RandomState(300 + seed)
            p, n = rng.normal(0.3, 0.3, 25), rng.normal(0.0, 0.3, 40)
            wp, wn = rng.uniform(0.1, 1, size=len(p)), rng.uniform(0.1, 1, size=len(n))
            self.assertAlmostEqual(exact_eer(p, n, wp, wn), brute_eer(p, n, wp, wn), delta=1e-9, msg=f"seed {seed}")

    def test_perfect_and_empty(self):
        self.assertEqual(exact_auc([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(exact_auc([0.1], [0.9]), 0.0)
        self.assertEqual(exact_auc([0.5], [0.5]), 0.5)
        self.assertEqual(exact_eer([0.9, 0.8], [0.1, 0.2]), 0.0)
        self.assertTrue(np.isnan(exact_auc([], [0.1])))
        self.assertTrue(np.isnan(exact_eer([0.2], [])))


if __name__ == "__main__":
    unittest.main()
