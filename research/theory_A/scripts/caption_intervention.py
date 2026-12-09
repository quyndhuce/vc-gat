#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
caption_intervention.py
=============================================================================
A4 / A-E8: Controlled ranking intervention on Top-5 evidence availability
and downstream captioning across t in {0.0, 0.10, 0.40, 0.80}.
- Runs CPU evidence-availability & commitment-policy transition on all 500 clips.
- Runs GPU LLM captioning intervention (--run-llm) when GPU VRAM >= 8 GB is free.
=============================================================================
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
RESULTS_DIR = BASE_DIR / "results"
REPO_ROOT = BASE_DIR.parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(REPO_ROOT))

from scripts.ranking_metrics import deterministic_rank, ndcg_at_k, precision_recall_at_k


def run_evidence_availability(t_list=(0.0, 0.10, 0.40, 0.80)) -> pd.DataFrame:
    df = pd.read_parquet(RESULTS_DIR / "candidate_scores.parquet")
    df_test = df[df["split"] == "test_hanoi500"]

    rows = []
    for t in t_list:
        nd5, r5, p5 = [], [], []
        n_assert, n_hedge, n_omit = [], [], []
        top5_gold_hits = []
        for cid, grp in df_test.groupby("clip_id", sort=True):
            fids = grp["fact_id"].tolist()
            v = grp["visual_logit"].to_numpy(dtype=np.float64)
            b = (grp["modulation_gate"] * grp["graph_residual"]).to_numpy(dtype=np.float64)
            rel = grp["relevance_gold"].to_numpy(dtype=np.float64)
            cs = grp["commitment_score"].to_numpy(dtype=np.float64)

            sc = v + t * b
            order = deterministic_rank(fids, sc)
            top5 = order[:5]
            nd5.append(ndcg_at_k(fids, sc, rel, 5))
            pk, rk = precision_recall_at_k(fids, sc, rel, 5)
            p5.append(pk); r5.append(rk)
            top5_gold_hits.append(int(np.sum(rel[top5] > 0)))

            # Policy distribution among Top-5 admitted facts (thresholds: theta_M=0.40, theta_H=0.68 -> c=mu_L*mu_F)
            c_top = cs[top5]
            n_assert.append(int(np.sum(c_top >= 0.65)))
            n_hedge.append(int(np.sum((c_top >= 0.25) & (c_top < 0.65))))
            n_omit.append(int(np.sum(c_top < 0.25)))

        rows.append({
            "t": t,
            "ndcg@5": round(float(np.mean(nd5)), 5),
            "p@5": round(float(np.mean(p5)), 4),
            "r@5": round(float(np.mean(r5)), 4),
            "mean_gold_facts_in_top5": round(float(np.mean(top5_gold_hits)), 4),
            "mean_assert_in_top5": round(float(np.mean(n_assert)), 4),
            "mean_hedge_in_top5": round(float(np.mean(n_hedge)), 4),
            "mean_omit_in_top5": round(float(np.mean(n_omit)), 4),
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_DIR / "ae8_evidence_availability.csv", index=False)
    return out_df


if __name__ == "__main__":
    df_out = run_evidence_availability()
    print(df_out.to_string(index=False))

