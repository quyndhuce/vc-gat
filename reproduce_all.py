#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reproduce_all.py
=============================================================================
Master Independent Reproducibility & Verification Script for IJAR Manuscript.

Executes complete Level 1 cryptographic integrity verification, automated
property unit tests, and Level 2 metric/bootstrap recomputation across ALL
experimental tables directly from raw per-clip predictions, raw derivation
stores, and frozen checkpoints — with ZERO hardcoded summary tables.

Usage (on server):
    python3 reproduce_all.py
=============================================================================
"""

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def run_step(step_label: str, script_rel: str, extra_args=None) -> None:
    print(f"\n>>> {step_label}...")
    cmd = [sys.executable, str(REPO_ROOT / script_rel)]
    if extra_args:
        cmd.extend(extra_args)
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def main() -> None:
    print("=" * 110)
    print("IJAR MASTER EXPERIMENTAL REPRODUCIBILITY & VERIFICATION SUITE (ZERO-HARDCODE)")
    print("=" * 110)

    # 1. Cryptographic Integrity Check (Checkpoints & Raw Predictions)
    run_step("[STEP 1/9] VERIFYING CHECKPOINT & RAW PREDICTION INTEGRITY (SHA-256)", "tests/test_checkpoint_hashes.py")

    # 2. Automated Theoretical Property & Structural Certificate Tests
    print("\n>>> [STEP 2/9] RUNNING THEORETICAL PROPERTY & CERTIFICATE UNIT TESTS...")
    loader = unittest.TestLoader()
    suite = loader.discover(str(REPO_ROOT / "tests"))
    test_result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not test_result.wasSuccessful():
        raise RuntimeError(
            f"Unit tests failed: {len(test_result.failures)} failures, {len(test_result.errors)} errors."
        )

    # 3. Decision-Certified Partial Horn Reasoning (Protocol X2, RAM + NVMe SSD)
    run_step("[STEP 3/9] REPRODUCING CERTIFIED HORN REASONING BENCHMARK (PROTOCOL X2)", "experiments/reproduce_table3_certified_horn.py")

    # 4. Anytime Conditioning & Dependency Screening (Protocols X3/X3b, WMC, Theory B)
    run_step("[STEP 4/9] REPRODUCING DEPENDENCY & ANYTIME CONDITIONING (THEORY B / X3)", "experiments/reproduce_table4_derivation_depth.py")

    # 5. VC-GAT Ranking, Paired Bootstrap, Theory A & Controlled A4 Downstream
    run_step("[STEP 5/9] REPRODUCING VC-GAT RANKING, THEORY A & CONTROLLED A4 DOWNSTREAM", "experiments/reproduce_table5_vcgat_ranking.py")

    # 6. Calibration, Bayes Thresholds, Conformal Control & Evidence Admission (X4/X5)
    run_step("[STEP 6/9] REPRODUCING CALIBRATION, CONFORMAL CONTROL & ADMISSION (X4/X5)", "experiments/reproduce_table6_landmark_calibration.py")

    # 7. Hanoi-500 End-to-End Captioning, Packet Adherence & Retrained Ablations
    run_step("[STEP 7/9] REPRODUCING HANOI-500 END-TO-END CAPTIONING FROM RAW CAPTIONS", "experiments/reproduce_table7_end2end_captioning.py")

    # 8. HCMC-300 Cross-Region Captioning Transfer (with Recogniser Adaptation)
    run_step("[STEP 8/9] REPRODUCING HCMC-300 CROSS-REGION CAPTIONING FROM RAW CAPTIONS", "experiments/reproduce_table11_cross_domain_hcmc.py")

    # 9. Theory C Recall/Precision Decomposition & 400-Gen Joint Commitment Intervention
    run_step("[STEP 9/9] REPRODUCING THEORY C DECOMPOSITION & 400-GEN INTERVENTION", "experiments/reproduce_theory_c_and_intervention.py")

    print("\n" + "=" * 110)
    print("ALL EXPERIMENTAL RESULTS RECOMPUTED DIRECTLY FROM RAW PREDICTIONS & DERIVATIONS (ZERO HARDCODED ROWS).")
    print("=" * 110)


if __name__ == "__main__":
    main()
