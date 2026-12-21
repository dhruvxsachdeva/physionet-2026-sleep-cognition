"""Runs on made-up data only (no PhysioNet data needed).

1. The harness metrics behave as expected (AUC, site weighting, stratified bootstrap).
2. The leakage audit on PURE NOISE: selecting features on all patients gives a clearly better-than-chance
   leave-one-site-out AUC, while selecting inside each fold stays near 0.5. This is the effect the project found.

Run:  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import leakage_audit as la  # noqa: E402
from loso_harness import SITES, auc, boot_ci, boot_idx, fold_filter, site_aucs, site_norm  # noqa: E402


def noise_table(n_per_site=(30, 40, 80), n_feat=1500, seed=0):
    """Three sites, balanced labels, features that are pure noise plus a per-site offset (a 'site effect')."""
    rng = np.random.default_rng(seed)
    parts = []
    for site, n in zip(SITES, n_per_site):
        X = rng.normal(size=(n, n_feat)) + rng.normal(scale=2, size=n_feat)   # site shift, no label signal
        d = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_feat)])
        d["site"], d["label"] = site, rng.permutation(np.r_[np.zeros(n // 2), np.ones(n - n // 2)]).astype(int)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


class TestMetrics(unittest.TestCase):
    def test_auc_extremes_and_ties(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)
        self.assertEqual(auc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)

    def test_weighted_auc_is_weighted_by_site_size(self):
        s = np.array(["I0002"] * 4 + ["I0006"] * 4 + ["S0001"] * 8)
        y = np.tile([0, 1], 8)
        p = np.where(s == "S0001", y, 1 - y).astype(float)   # perfect at S0001, inverted elsewhere
        a = site_aucs(y, p, s)
        self.assertAlmostEqual(a["weighted"], (0 * 4 + 0 * 4 + 1 * 8) / 16)

    def test_bootstrap_ci_contains_point_estimate(self):
        rng = np.random.default_rng(1)
        s = np.repeat(SITES, 40)
        y = np.tile([0, 1], 60)
        p = y + rng.normal(scale=1.0, size=len(y))
        ci = boot_ci(y, p, s, boot_idx(y, s, B=200, seed=0))
        w = site_aucs(y, p, s)["weighted"]
        self.assertLessEqual(ci["weighted"][0], w)
        self.assertGreaterEqual(ci["weighted"][1], w)

    def test_site_z_score_removes_site_offset(self):
        d = noise_table(n_feat=5)
        X, s = d[[f"f{i}" for i in range(5)]], d.site.values
        Z = site_norm(X, s, "z")
        for st in SITES:
            np.testing.assert_allclose(Z[s == st].mean().values, 0, atol=1e-9)

    def test_fold_filter_drops_duplicates_and_constants(self):
        X = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [2.0, 4, 6, 8], "c": [5.0, 5, 5, 5], "d": [1.0, -1, 2, 0]})
        self.assertEqual(fold_filter(X), ["a", "d"])


class TestLeakageOnNoise(unittest.TestCase):
    def test_leaky_selection_inflates_auc_on_pure_noise(self):
        d = noise_table()
        X = d[[c for c in d.columns if c.startswith("f")]]
        y, s = d.label.values, d.site.values
        la.models = _only_logreg   # one fast model is enough to show the effect
        try:
            leaky = la.run(X, y, s, True, "leaky", True, False, 25)[0]["weighted"]
            clean = la.run(X, y, s, False, "clean", True, False, 25)[0]["weighted"]
        finally:
            la.models = _ORIGINAL_MODELS
        print(f"\npure noise: leaky weighted AUC {leaky:.3f}, clean {clean:.3f}")
        self.assertGreater(leaky, 0.65)
        self.assertLess(abs(clean - 0.5), 0.12)


_ORIGINAL_MODELS = la.models


def _only_logreg():
    return {"LogReg_L2": _ORIGINAL_MODELS()["LogReg_L2"]}


if __name__ == "__main__":
    unittest.main()
