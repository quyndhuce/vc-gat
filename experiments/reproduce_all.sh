#!/usr/bin/env bash
# =============================================================================
# experiments/reproduce_all.sh
# Master Reproduction Script for IJAR Manuscript (Zero-Hardcode Verification)
# Recomputes all tables, confidence intervals, and tests directly from raw
# per-clip predictions, derivation stores, and frozen checkpoints on server.
# =============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "================================================================================"
echo "RUNNING FULL ZERO-HARDCODE REPRODUCTION AND VERIFICATION SUITE"
echo "================================================================================"

echo ""
echo ">>> STEP 1: Verifying SHA-256 Hashes of Checkpoints & Raw Predictions..."
python3 tests/test_checkpoint_hashes.py

echo ""
echo ">>> STEP 2: Running Automated Theoretical Property & Unit Test Suite..."
python3 -m unittest discover tests/

echo ""
echo ">>> STEP 3: Recomputing Certified Horn Reasoning & NVMe SSD Benchmark (Protocol X2)..."
python3 experiments/reproduce_table3_certified_horn.py

echo ""
echo ">>> STEP 4: Recomputing Anytime Conditioning, WMC & Theory B Transitions (X3/X3b)..."
python3 experiments/reproduce_table4_derivation_depth.py

echo ""
echo ">>> STEP 5: Recomputing VC-GAT Ranking, Theory A Dynamics & Controlled A4 Downstream..."
python3 experiments/reproduce_table5_vcgat_ranking.py

echo ""
echo ">>> STEP 6: Recomputing Calibration (X4a/X4b), Conformal Risk (X5) & Admission..."
python3 experiments/reproduce_table6_landmark_calibration.py

echo ""
echo ">>> STEP 7: Recomputing Hanoi-500 End-to-End Captioning & Ablations (from raw captions)..."
python3 experiments/reproduce_table7_end2end_captioning.py

echo ""
echo ">>> STEP 8: Recomputing HCMC-300 Cross-Region Captioning (from raw captions)..."
python3 experiments/reproduce_table11_cross_domain_hcmc.py

echo ""
echo ">>> STEP 9: Recomputing Theory C Decomposition & 400-Gen Commitment Intervention..."
python3 experiments/reproduce_theory_c_and_intervention.py

echo ""
echo ">>> STEP 10: Running Proposition 2b/2c Stress Tests & Figure Data Audits..."
python3 experiments/reproduce_proposition_2b_2c_stress.py
python3 experiments/reproduce_figure2_certification_dependency.py
python3 experiments/reproduce_figure3_conformal_risk.py

echo ""
echo "================================================================================"
echo "ALL EXPERIMENTAL RESULTS SUCCESSFULLY RECOMPUTED FROM RAW ARTIFACTS!"
echo "================================================================================"
