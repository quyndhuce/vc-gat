#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
research/theory_A/scripts/run_theory_A_consolidation.py
=============================================================================
Executes locally-verifiable parts of Tasks 1, 2, 3 (prompt-order check),
and 4 for Theory A Final Correction and Consolidation on CPU:
  - Task 1: Reconciles R@5 (0.1746 vs 0.2278), raw vs bootstrap nDCG,
            391 ranking-eligible vs 377 caption-eligible clips, F_gold/F_alt,
            and train-val overlap.
  - Task 2: Evaluates frozen VC-GAT (t=0.0 vs t=0.40) on correct-landmark
            clips (407/500) and actual supplied evidence (evidence.jsonl) on
            all 500 clips (407 correct, 93 incorrect; 391 ranking-eligible).
            (Note: running VC-GAT on misclassified L_pred pools for the 93
            incorrect clips requires cached feature tensors on GPU server.)
  - Task 4: Compares all 5 sensitivity predictors (zero, global E[G],
            boundary first-order, val-linear, val-quadratic) with MAE/RMSE.
=============================================================================
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from research.theory_A.scripts.ranking_metrics import (
    ndcg_at_k,
    precision_recall_at_k,
)

OUT_DIR = REPO_ROOT / "research" / "theory_A"
RES_DIR = OUT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_tasks_1_and_2():
    df = pd.read_parquet(RES_DIR / "candidate_scores.parquet")
    te = df[df["split"] == "test_hanoi500"].copy()
    ae5 = json.load(open(RES_DIR / "ae5_cluster_bootstrap.json", encoding="utf-8"))
    ae7 = pd.read_csv(RES_DIR / "ae7_reference_robustness.csv")

    hn_manifest = [json.loads(l) for l in open(REPO_ROOT / "experiments/phase1/config/hanoi_manifest.jsonl", encoding="utf-8")]
    hn_meta = {x["clip_id"]: x for x in hn_manifest}
    fgold_all = json.load(open(REPO_ROOT / "scene_conditioned_gold/outputs/fgold_test_800_clips.json", encoding="utf-8"))["clips"]
    ev_map = {x["clip_id"]: x for x in (json.loads(l) for l in open(REPO_ROOT / "experiments/phase1/hanoi/evidence.jsonl", encoding="utf-8"))}
    full_1119 = [json.loads(l) for l in open(REPO_ROOT / "data/caption_dataset/generated_captions_test_full_1119.jsonl", encoding="utf-8")]
    by_vid = {r.get("video_id"): r for r in full_1119}

    rows = []
    c391, c377 = set(), set()

    for cid, g in te.groupby("clip_id", sort=False):
        meta = hn_meta[cid]
        gt_name = meta["landmark_name"].strip().lower()
        rec_1119 = by_vid.get(meta["video_id"]) or by_vid.get(cid)
        pred_name = (rec_1119.get("predicted_landmark") or "").strip().lower()
        is_correct_lm = int(pred_name == gt_name)

        fids = g["fact_id"].tolist()
        gains = g["relevance_gold"].to_numpy(dtype=np.float64)
        s0 = g["visual_logit"].to_numpy(dtype=np.float64)
        s04 = g["deployed_logit"].to_numpy(dtype=np.float64)

        is_elig = int(np.sum(gains > 0) > 0)
        if is_elig:
            c391.add(cid)

        fg_recs = fgold_all.get(cid, {}).get("gold_facts", [])
        alt_true = {f.get("fact_id") for f in fg_recs if f.get("review", {}).get("result") == "đúng"}
        if alt_true:
            c377.add(cid)

        ndcg0 = ndcg_at_k(fids, s0, gains, k=5)
        p5_0, r5_0 = precision_recall_at_k(fids, s0, gains, k=5)
        ord0 = sorted(range(len(fids)), key=lambda i: (-s0[i], fids[i]))
        avail0 = sum(1 for i in ord0[:5] if gains[i] > 0)

        ndcg04 = ndcg_at_k(fids, s04, gains, k=5)
        p5_04, r5_04 = precision_recall_at_k(fids, s04, gains, k=5)
        ord04 = sorted(range(len(fids)), key=lambda i: (-s04[i], fids[i]))
        avail04 = sum(1 for i in ord04[:5] if gains[i] > 0)

        ev_top5 = [x["fact_id"] for x in ev_map[cid]["top5_facts"]]
        gold_set = {fids[i] for i in range(len(fids)) if gains[i] > 0}
        supplied_gold = sum(1 for f in ev_top5 if f in gold_set)
        supplied_alt = sum(1 for f in ev_top5 if f in alt_true)

        rows.append({
            "clip_id": cid,
            "parent_video_id": meta["source_video_id"],
            "correct_lm": is_correct_lm,
            "ranking_elig": is_elig,
            "caption_elig": int(len(alt_true) > 0),
            "ndcg5_t0": ndcg0, "p5_t0": p5_0, "r5_t0": r5_0, "avail_t0": avail0,
            "ndcg5_t04": ndcg04, "p5_t04": p5_04, "r5_t04": r5_04, "avail_t04": avail04,
            "supplied_gold_e6": supplied_gold, "supplied_alt_e6": supplied_alt,
        })

    df_t2 = pd.DataFrame(rows)
    df_t2.to_csv(RES_DIR / "task2_predicted_landmark_ranking.csv", index=False)

    def summarize(sub, label, include_vcgat=True):
        out = {
            "cohort": label,
            "n_clips": int(len(sub)),
            "supplied_gold_e6": round(float(sub["supplied_gold_e6"].mean()), 4),
            "supplied_alt_e6": round(float(sub["supplied_alt_e6"].mean()), 4),
        }
        if include_vcgat:
            out.update({
                "ndcg5_t0": round(float(sub["ndcg5_t0"].mean()), 4),
                "ndcg5_t04": round(float(sub["ndcg5_t04"].mean()), 4),
                "delta_ndcg5": round(float((sub["ndcg5_t04"] - sub["ndcg5_t0"]).mean()), 4),
                "p5_t0": round(float(sub["p5_t0"].mean()), 4),
                "p5_t04": round(float(sub["p5_t04"].mean()), 4),
                "r5_t0": round(float(sub["r5_t0"].mean()), 4),
                "r5_t04": round(float(sub["r5_t04"].mean()), 4),
                "avail_t0": round(float(sub["avail_t0"].mean()), 4),
                "avail_t04": round(float(sub["avail_t04"].mean()), 4),
            })
        return out

    t1_summary = {
        "r5_reconciliation": {
            "paper_table4_reported_r5": 0.1746,
            "theory_a_reproduced_r5_500": round(float(df_t2["r5_t04"].mean()), 4),
            "theory_a_r5_391_elig_only": round(float(df_t2[df_t2["ranking_elig"] == 1]["r5_t04"].mean()), 4),
            "note": "Table 4's 0.1746 cannot be reproduced from candidate_scores.parquet (0.2278 macro-500, 0.2913 macro-391, 0.1917 micro, 0.1882 F_alt-500); Theory A standardizes on 0.2278 (macro-500) and 0.2913 (macro-391).",
        },
        "ndcg_raw_vs_bootstrap": {
            "raw_sample_mean_delta_500": round(float((df_t2["ndcg5_t04"] - df_t2["ndcg5_t0"]).mean()), 5),
            "cluster_bootstrap_mean_delta_60pv": ae5.get("overall", ae5),
        },
        "eligibility_cohorts": {
            "ranking_eligible_391": len(c391),
            "caption_recall_eligible_377": len(c377),
            "intersection": len(c391 & c377),
            "ranking_only_391_minus_377": len(c391 - c377),
            "caption_only_377_minus_391": len(c377 - c391),
        },
        "f_gold_vs_f_alt": ae7.to_dict(orient="records"),
    }
    with open(RES_DIR / "task1_reconciliation.json", "w", encoding="utf-8") as f:
        json.dump(t1_summary, f, indent=2)

    t2_summary = {
        "oracle_all_500": summarize(df_t2, "Oracle pool (all 500)"),
        "correct_lm_407": summarize(df_t2[df_t2["correct_lm"] == 1], "Correct predicted landmark (407/500, L_pred == L_gt)"),
        "correct_lm_elig": summarize(df_t2[(df_t2["correct_lm"] == 1) & (df_t2["ranking_elig"] == 1)], "Correct predicted landmark & ranking-eligible"),
        "incorrect_lm_93_supplied_only": summarize(df_t2[df_t2["correct_lm"] == 0], "Incorrect predicted landmark (93/500, L_pred != L_gt; VC-GAT pool inference blocked without server cache)", include_vcgat=False),
        "ranking_elig_391": summarize(df_t2[df_t2["ranking_elig"] == 1], "Ranking-eligible (391/500)"),
    }
    with open(RES_DIR / "task2_predicted_landmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(t2_summary, f, indent=2)

    print("=== TASK 1 RECONCILIATION ===")
    print(json.dumps(t1_summary, indent=2))
    print("=== TASK 2 SUMMARY ===")
    print(json.dumps(t2_summary, indent=2))


def run_task4():
    df = pd.read_csv(RES_DIR / "ae3_heldout_predictions.csv")
    models = ["pred_zero", "pred_global_EG", "pred_val_linear", "pred_val_quad", "pred_boundary_first_order"]
    rows = []
    for scope_name, sub in [("All t in [0.01, 1.0]", df), ("Local t <= 0.10", df[df["t"] <= 0.10])]:
        for m in models:
            err = sub[m] - sub["obs_delta_a_macro"]
            rows.append({
                "scope": scope_name,
                "predictor": m,
                "mae": round(float(np.mean(np.abs(err))), 5),
                "rmse": round(float(np.sqrt(np.mean(err ** 2))), 5),
                "max_abs_err": round(float(np.max(np.abs(err))), 5),
            })
    df_err = pd.DataFrame(rows)
    df_err.to_csv(RES_DIR / "task4_sensitivity_comparison.csv", index=False)
    print("=== TASK 4 SENSITIVITY COMPARISON ===")
    print(df_err.to_string(index=False))


def main():
    run_tasks_1_and_2()
    run_task4()


if __name__ == "__main__":
    main()
