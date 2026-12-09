#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/reproduce_table6_landmark_calibration.py
=============================================================================
Independently recomputes Calibration (X4a), Bayes Utility Thresholds (X4b),
Conformal Over-Assertion Risk Control (X5), and Cluster-Level Risk-Controlled
Evidence Admission (30/30 parent-video split) directly from raw claim audits
and candidate prediction scores.

Zero hardcoded metric rows. Raw inputs:
  - experiments/run_x4_x5_evaluation.py (on generated_captions_* + fkg_global_merged.json)
  - audit_artifacts_reconciliation/raw_candidate_predictions_hanoi500.csv (78,800 rows)
=============================================================================
"""

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

RESULTS_DIR = REPO_ROOT / "results"
OUTPUTS_DIR = REPO_ROOT / "experiments" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
RAW_CAND_CSV = REPO_ROOT / "audit_artifacts_reconciliation" / "raw_candidate_predictions_hanoi500.csv"


def min_max_scale(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    return (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)


def run_cluster_evidence_admission(b_resamples: int = 10000, seed: int = 42) -> dict:
    if not RAW_CAND_CSV.exists():
        raise FileNotFoundError(f"Missing candidate predictions file: {RAW_CAND_CSV}")

    vids, ys, s_vis_raw, s_full_raw, deg_raw = [], [], [], [], []
    with open(RAW_CAND_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vids.append(row["video_id"])
            ys.append(int(row["y_grounded"]))
            s_vis_raw.append(float(row["s_vis"]))
            s_full_raw.append(float(row["s_full"]))
            deg_raw.append(float(row["degree"]))

    all_vids = np.array(vids)
    all_y = np.array(ys, dtype=np.int32)
    rng_rand = np.random.RandomState(seed)
    score_models = {
        "s_VCGAT": min_max_scale(np.array(s_full_raw, dtype=np.float64)),
        "s_vis": min_max_scale(np.array(s_vis_raw, dtype=np.float64)),
        "s_degree": min_max_scale(np.array(deg_raw, dtype=np.float64)),
        "s_random": rng_rand.uniform(0.0, 1.0, size=len(all_y)),
    }

    unique_videos = sorted(set(all_vids.tolist()))
    v2i = defaultdict(list)
    for idx, vid in enumerate(all_vids):
        v2i[vid].append(idx)

    video_data = {}
    for vid in unique_videos:
        idxs = np.asarray(v2i[vid], dtype=np.int64)
        video_data[vid] = {
            "y": all_y[idxs],
            "scores": {k: arr[idxs] for k, arr in score_models.items()},
        }

    rng_split = np.random.RandomState(seed)
    perm = rng_split.permutation(len(unique_videos))
    cal_vids = [unique_videos[i] for i in perm[:30]]
    test_vids = [unique_videos[i] for i in perm[30:]]

    def calibrate_crc(c_vids, score_key, alpha):
        n_cal = len(c_vids)
        all_cal_scores = np.concatenate([video_data[v]["scores"][score_key] for v in c_vids])
        cands = np.array(sorted(set(all_cal_scores.tolist()) | {0.0, 1.0}))
        tot_loss = np.zeros(len(cands), dtype=np.float64)
        for v in c_vids:
            sc = video_data[v]["scores"][score_key]
            y = video_data[v]["y"]
            neg_sc = sc[y == 0]
            if len(neg_sc) == 0:
                continue
            err_counts = np.sum(neg_sc[:, None] > cands[None, :], axis=0)
            tot_loss += err_counts / float(len(sc))
        bounds = (tot_loss + 1.0) / float(n_cal + 1)
        valid = np.where(bounds <= alpha)[0]
        if len(valid) > 0:
            return float(cands[valid[0]])
        return 1.0

    alphas = (0.05, 0.10, 0.20)
    canon_out = {}
    for alpha in alphas:
        canon_out[str(alpha)] = {}
        for sk in score_models:
            th = calibrate_crc(cal_vids, sk, alpha)
            losses, tps, fps, golds = [], 0, 0, 0
            for v in test_vids:
                sc = video_data[v]["scores"][sk]
                y = video_data[v]["y"]
                adm = sc > th
                tp = int(np.sum(adm & (y == 1)))
                fp = int(np.sum(adm & (y == 0)))
                tps += tp
                fps += fp
                golds += int(np.sum(y == 1))
                losses.append(fp / float(len(y)))
            canon_out[str(alpha)][sk] = {
                "theta_hat": th,
                "test_risk_pct": 100.0 * float(np.mean(losses)),
                "recall_pct": 100.0 * (tps / float(golds)) if golds > 0 else 0.0,
                "precision_pct": 100.0 * (tps / float(tps + fps)) if (tps + fps) > 0 else 100.0,
            }

    # Paired bootstrap on 30/30 cluster resamples (B=10,000, grid 201 thresholds)
    th_grid = np.linspace(0.0, 1.0, 201)
    n_grid = len(th_grid)
    k_vids = len(unique_videos)
    l_mat = {k: np.zeros((k_vids, n_grid)) for k in ("s_VCGAT", "s_vis")}
    tp_mat = {k: np.zeros((k_vids, n_grid)) for k in ("s_VCGAT", "s_vis")}
    gold_vec = np.zeros(k_vids)
    for v_i, vid in enumerate(unique_videos):
        y_v = video_data[vid]["y"]
        gold_vec[v_i] = np.sum(y_v == 1)
        for sk in ("s_VCGAT", "s_vis"):
            sc_v = video_data[vid]["scores"][sk]
            adm = sc_v[:, None] > th_grid[None, :]
            tp_c = np.sum(adm & (y_v[:, None] == 1), axis=0)
            fp_c = np.sum(adm & (y_v[:, None] == 0), axis=0)
            tp_mat[sk][v_i, :] = tp_c
            l_mat[sk][v_i, :] = fp_c / float(len(y_v))

    rng_b = np.random.RandomState(seed)
    samp = rng_b.choice(k_vids, size=(b_resamples, k_vids), replace=True)
    cal_idx_b, test_idx_b = samp[:, :30], samp[:, 30:]
    boot_deltas = {}
    for alpha in alphas:
        diffs = np.zeros(b_resamples)
        for b in range(b_resamples):
            ci, ti = cal_idx_b[b], test_idx_b[b]
            th_v = np.where((np.sum(l_mat["s_VCGAT"][ci, :], axis=0) + 1.0) / 31.0 <= alpha)[0]
            th_s = np.where((np.sum(l_mat["s_vis"][ci, :], axis=0) + 1.0) / 31.0 <= alpha)[0]
            iv = int(th_v[0]) if len(th_v) > 0 else n_grid - 1
            is_ = int(th_s[0]) if len(th_s) > 0 else n_grid - 1
            g_tot = float(np.sum(gold_vec[ti]))
            rv = float(np.sum(tp_mat["s_VCGAT"][ti, iv])) / g_tot if g_tot > 0 else 0.0
            rs = float(np.sum(tp_mat["s_vis"][ti, is_])) / g_tot if g_tot > 0 else 0.0
            diffs[b] = rv - rs
        boot_deltas[str(alpha)] = {
            "mean_delta_recall_pct": 100.0 * float(np.mean(diffs)),
            "ci95_pct": [100.0 * float(np.percentile(diffs, 2.5)), 100.0 * float(np.percentile(diffs, 97.5))],
            "p_val_one_sided": float(np.mean(diffs <= 0.0)),
        }

    return {"canonical_30_30": canon_out, "paired_bootstrap_delta_recall": boot_deltas}


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute X4a/X4b/X5 & Cluster Evidence Admission from raw files.")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args()

    print(">>> Running X4a, X4b, and X5 claim-level calibration & conformal control...")
    subprocess.run([sys.executable, str(REPO_ROOT / "experiments" / "run_x4_x5_evaluation.py")], check=True)

    for title, fname in [("X4a Score Quality", "X4a.csv"), ("X4b Bayes Thresholds", "X4b.csv"), ("X5 Conformal Control", "X5.csv")]:
        df = pd.read_csv(RESULTS_DIR / fname)
        print(f"\n=== {title} ({fname}) ===")
        print(df.to_string(index=False))

    print("\n>>> Computing Cluster-Level Risk-Controlled Evidence Admission (30/30 parent-video split)...")
    adm_res = run_cluster_evidence_admission(b_resamples=args.bootstrap_resamples)
    print("\n=== Canonical 30/30 Parent-Video Conformal Evidence Admission ===")
    for alpha_s, mdict in adm_res["canonical_30_30"].items():
        d_b = adm_res["paired_bootstrap_delta_recall"][alpha_s]
        print(f"Budget alpha={alpha_s}: Delta Recall(VCGAT - Vis) = {d_b['mean_delta_recall_pct']:+.2f}% CI {d_b['ci95_pct']} (p={d_b['p_val_one_sided']:.4f})")
        for sk in ("s_VCGAT", "s_vis", "s_degree", "s_random"):
            r = mdict[sk]
            print(f"  {sk:<12}: TestRisk={r['test_risk_pct']:5.2f}% | Recall={r['recall_pct']:5.2f}% | Prec={r['precision_pct']:5.2f}%")

    out_p = OUTPUTS_DIR / "reproduced_calibration_and_admission.json"
    out_p.write_text(json.dumps(adm_res, indent=2), encoding="utf-8")
    print(f"Saved freshly recomputed admission summary to {out_p}")


if __name__ == "__main__":
    main()
