#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/reproduce_table5_vcgat_ranking.py
=============================================================================
Independently recomputes VC-GAT Ranking, Paired Cluster Bootstrap Significance
(Table 4 / Table 20), Theory A Same-Checkpoint Dynamics, and Controlled
Frozen-Generator A4 Downstream Evaluation (A0/A1/A2) directly from raw per-clip
metrics/scores/captions.

Zero hardcoded metric rows. Executes / reads:
  1. recompute_table22.py (from table22_per_clip_metrics.csv or live checkpoints)
  2. research/theory_A/scripts/run_theory_A.py (from candidate_scores.parquet)
  3. research/theory_A/evaluate_a4_dual_eval.py (from task3_a4_captions.json)
=============================================================================
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute VC-GAT Ranking, Theory A, and A4 downstream metrics.")
    parser.add_argument("--from-checkpoints", action="store_true", help="Run full PyTorch checkpoint inference in recompute_table22.py instead of reading cached per-clip CSV scores")
    args = parser.parse_args()

    # 1. Cross-model VC-GAT vs Cross-Attention (B=10,000 cluster bootstrap over 60 videos)
    t22_cmd = [sys.executable, str(REPO_ROOT / "recompute_table22.py")]
    if not args.from_checkpoints:
        t22_cmd.append("--from-cache")
    subprocess.run(t22_cmd, check=True)

    t22_json = REPO_ROOT / "table22_verified_results.json"
    res22 = json.loads(t22_json.read_text(encoding="utf-8"))
    print("\n" + "=" * 115)
    print("PAIRED BOOTSTRAP FACT-SELECTION GROUNDING (Recomputed from 500 per-clip records, 60 parent videos)")
    print("=" * 115)
    print(f"{'Evaluation Slice':<26} {'Clips':<8} {'Cross-Attn':<12} {'VC-GAT':<12} {'Paired Delta':<14} {'95% Cluster CI':<22} {'Cohen d':<10} {'Sig'}")
    print("-" * 115)
    for sname, sd in res22.items():
        print(
            f"{sname:<26} {sd['n_clips']:<8} {sd['baseline_mean']:<12.4f} {sd['vcgat_mean']:<12.4f} "
            f"{sd['point_delta']:+<14.4f} {sd['cluster_bootstrap_ci_str']:<22} "
            f"{sd['cohen_d']:<10.3f} {sd['significance_label']}"
        )
    print("=" * 115)

    # 2. Theory A same-checkpoint dynamics (AE0-AE8)
    print("\n>>> Running Theory A same-checkpoint analysis (run_theory_A.py)...")
    subprocess.run([sys.executable, str(REPO_ROOT / "research/theory_A/scripts/run_theory_A.py")], check=True)

    ae5_p = REPO_ROOT / "research/theory_A/results/ae5_cluster_bootstrap.json"
    if ae5_p.exists():
        ae5 = json.loads(ae5_p.read_text(encoding="utf-8"))
        print("Theory A Same-Checkpoint t=0 -> 0.40 Bootstrap Summary:")
        for k, v in ae5.items():
            if isinstance(v, dict) and "mean" in v:
                print(f"  {k}: {v['mean']:.5f} [{v.get('ci_low', float('nan')):.5f}, {v.get('ci_high', float('nan')):.5f}]")

    # 3. Controlled frozen-generator A4 downstream (A0 / A1 / A2) from raw captions
    print("\n>>> Running Controlled A4 Dual Evaluator from task3_a4_captions.json...")
    subprocess.run([sys.executable, str(REPO_ROOT / "research/theory_A/evaluate_a4_dual_eval.py")], check=True)

    a4_p = REPO_ROOT / "research/theory_A/results/task3_a4_dual_eval_summary.json"
    if a4_p.exists():
        a4 = json.loads(a4_p.read_text(encoding="utf-8"))["all_500"]
        print("\nControlled Frozen-Generator A4 Summary (all_500):")
        for sys_id in ("A0", "A1", "A2"):
            s = a4["systems"][sys_id]
            print(
                f"  {sys_id}: R_A={s['R_A']['boot_mean']:.4f} | U={s['U']['boot_mean']:.4f} | "
                f"R_X={s['R_X']['boot_mean']:.4f} | KR={s['KR']['boot_mean']:.4f} | "
                f"BKR5={s['BKR5']['boot_mean']:.4f} | CSR={s['CSR']['boot_mean']:.4f} | "
                f"FP={s['FP']['boot_mean']:.4f} | VFAR={s['VFAR']['boot_mean']:.4f}"
            )


if __name__ == "__main__":
    main()
