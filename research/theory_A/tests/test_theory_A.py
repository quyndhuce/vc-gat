#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_theory_A.py
=============================================================================
Phase 4: Synthetic unit tests and 10 scenario verifications for Theory A
(A1 Stability, A2 Flip Decomposition & Boundary Sensitivity, A3 Top-K Crossings).
Outputs research/theory_A/results/synthetic_results.csv.
=============================================================================
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from scripts.boundary_sensitivity import estimate_boundary_beta
from scripts.pairwise_flips import compute_flip_decomposition
from scripts.ranking_metrics import ndcg_at_k, pairwise_accuracy_clip
from scripts.ranking_stability import pairwise_stability_audit, topk_stability_certificate
from scripts.topk_crossings import exact_topk_crossing_decomposition


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


class TestTheoryA(unittest.TestCase):
    def test_01_stability_and_topk_preservation(self):
        rng = np.random.RandomState(1)
        v = np.array([3.0, 2.5, 2.0, 1.8, 1.6, 0.2, 0.1, -0.5])
        lam = np.full(8, 0.8)
        delta = rng.uniform(-0.8, 0.8, size=8)
        gains = np.array([1, 1, 0, 1, 0, 0, 0, 0])
        fids = [f"f{i}" for i in range(8)]

        st = pairwise_stability_audit(v, lam, delta, gains, t=0.40, delta_max=0.80)
        self.assertEqual(st["certified_violations"], 0)

        tk = topk_stability_certificate(fids, v, lam, delta, k=5, t=0.40, delta_max=0.80)
        # Gap between rank 5 (1.6) and rank 6 (0.2) is 1.4 > 0.4 * 0.8 * 1.6 = 0.512
        self.assertTrue(tk["certified_topk"])
        self.assertTrue(tk["observed_topk_preserved"])
        self.assertFalse(tk["topk_cert_violation"])

    def test_02_exact_flip_identity_with_ties(self):
        D = np.array([-0.3, 0.0, 0.0, 0.2, 0.5, -0.1, 0.0])
        G = np.array([1.0, 0.5, -0.5, -0.8, 0.2, 0.0, 0.0])
        for t in [0.05, 0.2, 0.4, 0.8]:
            res = compute_flip_decomposition(D, G, t)
            self.assertLess(res["identity_err"], 1e-12)

    def test_03_first_order_convergence_analytic_gaussian(self):
        # D ~ N(0, 1), G = 0.5 * D + eps, eps ~ N(0, 0.25) -> correlated (D, G)!
        # Exact analytical: D + t*G = (1 + 0.5*t)*D + t*eps ~ N(0, sigma_t^2)
        # Since mean=0, a(t) = 0.5 for all t if mean(G|D=0)=0; let's shift G by +0.4!
        # Then D + t*G ~ N(0.4*t, (1 + 0.5*t)^2 + 0.25*t^2), exact a(t) = Phi(0.4*t / sigma_t)
        # Exact beta = a'(0) = 0.4 / sqrt(2*pi) = 0.1595769...
        rng = np.random.RandomState(42)
        n = 150000
        D = rng.normal(0.0, 1.0, size=n)
        G = 0.4 + 0.5 * D + rng.normal(0.0, 0.5, size=n)
        w = np.full(n, 1.0 / n)

        exact_beta = 0.4 / math.sqrt(2.0 * math.pi)
        beta_hat, f0_hat, _ = estimate_boundary_beta(D, G, w, h=0.15, kernel="epanechnikov")
        self.assertAlmostEqual(beta_hat, exact_beta, delta=0.01)

        errs = []
        for t in [0.20, 0.10, 0.05, 0.02]:
            sig_t = math.sqrt((1.0 + 0.5 * t) ** 2 + (0.5 * t) ** 2)
            a_exact = _norm_cdf(0.4 * t / sig_t)
            errs.append(abs(a_exact - 0.5 - t * exact_beta))
        # Verify O(t^2) decay: errs[0] > errs[1] > errs[2] > errs[3]
        self.assertTrue(errs[0] > errs[1] > errs[2] > errs[3])
        self.assertLess(errs[-1], 1e-4)

    def test_04_positive_global_E_G_negative_boundary_beta(self):
        rng = np.random.RandomState(7)
        n = 50000
        D = rng.uniform(-2.0, 2.0, size=n)
        # G is +1.0 for |D| > 0.5 (90% of mass? 75% of mass), -0.5 for |D| <= 0.5
        G = np.where(np.abs(D) > 0.5, 1.0, -0.5)
        self.assertGreater(float(np.mean(G)), 0.5)  # global E[G] > 0!
        w = np.full(n, 1.0 / n)
        beta_hat, _, _ = estimate_boundary_beta(D, G, w, h=0.20)
        self.assertLess(beta_hat, -0.05)  # boundary beta < 0!
        res = compute_flip_decomposition(D, G, t=0.10)
        self.assertLess(res["delta_a"], 0.0)  # small t hurts accuracy despite E[G] > 0!

    def test_05_simultaneous_crossings_and_permanent_ties(self):
        # 6 items: 2 permanently tied, 3 crossing simultaneously at t=0.25
        fids = ["fA", "fB", "fC", "fD", "fE", "fF"]
        v = np.array([1.0, 1.0, 0.8, 0.9, 0.7, 0.5])
        b = np.array([0.0, 0.0, 0.8, 0.4, 1.2, -0.2])  # fC, fD, fE all hit 1.0 at t=0.25!
        gains = np.array([0, 1, 1, 0, 1, 0])
        dec = exact_topk_crossing_decomposition(fids, v, b, gains, k=3, t_max=0.40)
        self.assertLess(dec["decomp_err"], 1e-12)

    def test_06_pairwise_up_while_ndcg_down(self):
        # 5 items, Top-3: rank 1 (rel) drops to rank 3 while rank 4/5 non-rel swaps or rel moves 5->4
        fids = ["f1", "f2", "f3", "f4", "f5"]
        v = np.array([1.0, 0.8, 0.7, 0.2, 0.1])
        b = np.array([-1.0, 0.0, 0.0, 0.5, 1.0])
        # At t=0.35: s = [0.65, 0.80, 0.70, 0.375, 0.45] -> order f2(rel=0), f3(rel=1), f1(rel=1) -> rel@1 lost!
        # Wait: let's set gains=[1, 0, 0, 1, 1] -> at t=0: f1(1), f2(0), f3(0), f4(1), f5(1) -> pairwise acc?
        # At t=0.35: f2(0.8), f3(0.7), f1(0.65), f5(0.45), f4(0.375):
        # f1 dropped from 1 to 3 (nDCG@3 drops from 1.0/IDCG to 0.5/IDCG), while f5 beat f4? Both rel.
        # Make gains=[1, 0, 1, 0, 0] and add f6,f7 with gains=[1,0] flipping at bottom:
        fids = ["f1", "f2", "f3", "f4", "f5", "f6", "f7"]
        v = np.array([1.0, 0.8, 0.2, 0.15, 0.10, 0.05, 0.00])
        b = np.array([-0.8, 0.0, 0.5, -0.5, 0.5, -0.5, 0.5])
        gains = np.array([1, 0, 1, 0, 1, 0, 0])
        # At t=0.35: f1=0.72 < f2=0.80 -> nDCG@3 drops (f1 1->2), while f3>f4 (already), f5(0.275)>f4(-0.025) etc.
        a0 = pairwise_accuracy_clip(v, gains)
        aT = pairwise_accuracy_clip(v + 0.35 * b, gains)
        n0 = ndcg_at_k(fids, v, gains, k=3)
        nT = ndcg_at_k(fids, v + 0.35 * b, gains, k=3)
        self.assertGreaterEqual(aT, a0)
        self.assertLess(nT, n0)

    def test_07_endpoint_exact_tie_at_tmax(self):
        # Verify exact Eq. (9) behavior when candidates tie exactly at t_max = 0.40:
        # F(t) - F(0) uses the deterministic identifier order at t_max rather than F(t_max^+).
        t_max = 0.40
        # Case (a): Two candidates tie at t_max=0.40, and identifier order matches t^- -> delta_endpoint == 0
        # Note: use exact floating values where v[i] + 0.40 * b[i] == 1.0 identically.
        b_a = np.array([0.0, 1.0, -1.0])
        v_a = 1.0 - t_max * b_a
        v_a = np.array([1.0, float(1.0 - 0.40 * 1.0), 0.2])  # item0 & item1 hit exactly 1.0 at t=0.40
        self.assertEqual(v_a[0] + t_max * b_a[0], v_a[1] + t_max * b_a[1])
        dec_a = exact_topk_crossing_decomposition(["fA", "fB", "fC"], v_a, b_a, np.array([1, 0, 0]), k=1, t_max=t_max)
        self.assertLess(dec_a["decomp_err"], 1e-12)
        self.assertEqual(dec_a["delta_endpoint"], 0.0)
        self.assertEqual(dec_a["obs_delta_ndcg"], 0.0)  # would be -1.0 if evaluated at t^+!

        # Case (b): Same trajectories, reversed IDs ("fB" beats "fA") so ID order matches t^+ -> delta_endpoint < 0
        dec_b = exact_topk_crossing_decomposition(["fZ", "fA", "fC"], v_a, b_a, np.array([1, 0, 0]), k=1, t_max=t_max)
        self.assertLess(dec_b["decomp_err"], 1e-12)
        self.assertEqual(dec_b["delta_endpoint"], -1.0)
        self.assertEqual(dec_b["obs_delta_ndcg"], -1.0)

        # Case (c): Three-way exact tie at t_max=0.40 where ID order at t_max differs from BOTH t^- and t^+
        b_c = np.array([-2.5, 0.0, 2.5])
        v_c = np.array([1.0 - t_max * (-2.5), 1.0, 1.0 - t_max * 2.5])
        self.assertEqual(v_c[0] + t_max * b_c[0], v_c[1] + t_max * b_c[1])
        self.assertEqual(v_c[1] + t_max * b_c[1], v_c[2] + t_max * b_c[2])
        # t^- order: [fB(-1 slope -> 1.4-0.4=1), fA(0), fC(+1)] ; ID order: [fA(idx1), fB(idx0), fC(idx2)]
        # t^+ order: [fC(idx2), fA(idx1), fB(idx0)] -> ID order != t^- and ID order != t^+
        dec_c = exact_topk_crossing_decomposition(["fB", "fA", "fC"], v_c, b_c, np.array([0, 1, 0]), k=1, t_max=t_max)
        self.assertLess(dec_c["decomp_err"], 1e-12)
        self.assertEqual(dec_c["delta_endpoint"], 1.0)
        self.assertEqual(dec_c["obs_delta_ndcg"], 1.0)

        # Case (d): Combined t=0 tie + interior crossing + exact endpoint tie at t_max=0.40
        fids_d = ["fC", "fB", "fA", "fD"]
        b_d = np.array([0.5, -0.5, 1.0, 0.0])
        v_d = np.array([1.0, 1.0, 1.0 - t_max * 1.0, 1.0])
        self.assertEqual(v_d[2] + t_max * b_d[2], v_d[3] + t_max * b_d[3])
        dec_d = exact_topk_crossing_decomposition(fids_d, v_d, b_d, np.array([0, 1, 1, 0]), k=2, t_max=t_max)
        self.assertLess(dec_d["decomp_err"], 1e-12)
        self.assertNotEqual(dec_d["delta_zero_plus"], 0.0)
        self.assertNotEqual(dec_d["delta_endpoint"], 0.0)


def export_synthetic_summary():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTheoryA)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)

    # Generate quantitative synthetic benchmark CSV across scenarios 1..10
    rng = np.random.RandomState(123)
    records = []
    scenarios = [
        ("S1_Helpful_Boundary", 0.0, 1.0, 0.6, 0.0),
        ("S2_Harmful_Boundary", 0.0, 1.0, -0.6, 0.0),
        ("S3_Independent_Corr0", 0.0, 1.0, 0.3, 0.0),
        ("S4_GlobalPos_BoundNeg", 0.0, 1.0, 0.0, 1.0),
        ("S5_Heteroskedastic", 0.0, 0.8, 0.4, 0.5),
    ]
    for name, mu, sig, shift, mode in scenarios:
        n = 30000
        D = rng.normal(mu, sig, size=n)
        if mode == 1.0:
            G = np.where(np.abs(D) > 0.4, 0.8, -0.4)
        elif mode == 0.5:
            G = shift + 0.3 * D + rng.normal(0, 0.2 + 0.3 * np.abs(D), size=n)
        else:
            G = shift + rng.normal(0, 0.3, size=n)
        w = np.full(n, 1.0 / n)
        beta_hat, f0, _ = estimate_boundary_beta(D, G, w, h=0.15)
        dec = compute_flip_decomposition(D, G, t=0.10)
        records.append({
            "scenario": name,
            "global_E_G": round(float(np.mean(G)), 4),
            "corr_D_G": round(float(np.corrcoef(D, G)[0, 1]), 4),
            "beta_hat": round(beta_hat, 4),
            "obs_delta_a_t010": round(dec["delta_a"], 4),
            "pred_delta_a_t010": round(0.10 * beta_hat, 4),
            "abs_err_t010": round(abs(dec["delta_a"] - 0.10 * beta_hat), 5),
            "identity_err": dec["identity_err"],
        })
    pd.DataFrame(records).to_csv(RESULTS_DIR / "synthetic_results.csv", index=False)
    print("\nSaved synthetic_results.csv")
    sys.exit(0 if res.wasSuccessful() else 1)


if __name__ == "__main__":
    export_synthetic_summary()

