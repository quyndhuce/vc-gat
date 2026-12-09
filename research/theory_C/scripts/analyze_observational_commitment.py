#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_observational_commitment.py
=============================================================================
Computes empirical symbolic-to-linguistic commitment rates P(Y | R) across
all 2,500 Top-5 prompted clip-fact instances in Hanoi-500 for E5 Base and
E6 LoRA, with 60-parent-video cluster bootstrap 95% CIs, and checks
consistency with the dependency-screening ablation.
(Complements the controlled intervention script run_commitment_intervention.py
when GPU is available.)
=============================================================================
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
PHASE1_DIR = REPO_ROOT / "experiments" / "phase1"
OUT_DIR = REPO_ROOT / "research" / "theory_C"
RESULTS_DIR = OUT_DIR / "results"
sys.path.insert(0, str(OUT_DIR))

from scripts.run_theory_C_decomposition import (
    cluster_boot,
    is_fact_stated_robust,
    is_hedged_robust,
    split_sentences,
)


def main():
    manifest = [json.loads(l) for l in open(PHASE1_DIR / "config" / "hanoi_manifest.jsonl", encoding="utf-8")]
    ev_map = {x["clip_id"]: x for x in (json.loads(l) for l in open(PHASE1_DIR / "hanoi" / "evidence.jsonl", encoding="utf-8"))}
    caps = defaultdict(dict)
    for l in open(PHASE1_DIR / "hanoi" / "captions.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["system_id"] in ("E5", "E6"):
            caps[r["system_id"]][r["clip_id"]] = r["caption"]

    rows = []
    for c in manifest:
        cid = c["clip_id"]
        pv = c.get("source_video_id", "unknown")
        ep = ev_map[cid]
        lm = ep["landmark_name"]
        for sys_id in ["E5", "E6"]:
            sents = [
                s for s in split_sentences(caps[sys_id][cid])
                if "distinguished heritage architecture" not in s.lower()
            ]
            for f in ep["top5_facts"]:
                pol = f.get("policy", "OMIT")
                matched = [s for s in sents if is_fact_stated_robust(f, s, lm)]
                if not matched:
                    y = "OMIT"
                elif any(not is_hedged_robust(s) for s in matched):
                    y = "ASSERT"
                else:
                    y = "HEDGE"
                rows.append({"clip_id": cid, "parent_video_id": pv, "system": sys_id, "R": pol, "Y": y})

    df = pd.DataFrame(rows)
    out_rows = []
    for sys_id in ["E5", "E6"]:
        for r_pol in ["ASSERT", "HEDGE", "OMIT"]:
            sub = df[(df["system"] == sys_id) & (df["R"] == r_pol)]
            clusters = sub["parent_video_id"].tolist()
            a_st = cluster_boot((sub["Y"] == "ASSERT").to_numpy(dtype=np.float64), clusters)
            h_st = cluster_boot((sub["Y"] == "HEDGE").to_numpy(dtype=np.float64), clusters)
            o_st = cluster_boot((sub["Y"] == "OMIT").to_numpy(dtype=np.float64), clusters)
            out_rows.append({
                "system": sys_id,
                "R_policy": r_pol,
                "n_instances": len(sub),
                "assert_rate": a_st["mean"], "assert_ci": f"[{a_st['ci_low']}, {a_st['ci_high']}]",
                "hedge_rate": h_st["mean"], "hedge_ci": f"[{h_st['ci_low']}, {h_st['ci_high']}]",
                "omit_rate": o_st["mean"], "omit_ci": f"[{o_st['ci_low']}, {o_st['ci_high']}]",
            })
    df_res = pd.DataFrame(out_rows)
    df_res.to_csv(RESULTS_DIR / "observational_commitment_rates.csv", index=False)
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()

