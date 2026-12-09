#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/reproduce_theory_c_and_intervention.py
=============================================================================
Independently recomputes all Theory C empirical results directly from raw
per-clip captions and evidence packets:
  1. Recall decomposition (R_C = R_A * U + R_X), 4-way disjoint claim partition,
     and 264-clip precision trade-off check via `run_theory_C_decomposition.py`.
  2. Controlled 400-generation joint directive-certainty intervention: loads
     raw generated captions from `commitment_intervention_per_clip.csv`,
     re-classifies every Assert/Hedge/Omit outcome directly from raw caption text
     against `experiments/phase1/hanoi/evidence.jsonl`, and computes B = 10,000
     parent-video cluster bootstrap 95% CIs and paired p-values.

Zero hardcoded metric rows.
=============================================================================
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

EV_PATH = REPO_ROOT / "experiments" / "phase1" / "hanoi" / "evidence.jsonl"
INTERV_CSV = REPO_ROOT / "research" / "theory_C" / "results" / "commitment_intervention_per_clip.csv"
DECOMP_SCRIPT = REPO_ROOT / "research" / "theory_C" / "scripts" / "run_theory_C_decomposition.py"
OUTPUTS_DIR = REPO_ROOT / "experiments" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

HEDGING_PATTERNS = [
    r"\blikely\b", r"\bappears to\b", r"\bpossibly\b", r"\bmight be\b", r"\bcould be\b",
    r"\bseems to\b", r"\bsuggests\b", r"\bmay have\b", r"\bif this is\b", r"\bbelieved to\b",
    r"\bprobably\b", r"\bpotentially\b", r"\bperhaps\b", r"\bmay include\b", r"\btypical of\b",
    r"\bdepending on\b", r"\bindicates\b", r"\bresembles\b", r"\bevokes\b", r"\breportedly\b",
    r"\bis said to\b", r"\bis traditionally associated with\b", r"\bthought to be\b",
    r"\baccording to\b", r"\btradition\b", r"\btraditions\b", r"\bfolklore\b", r"\blegend\b",
    r"\boral history\b", r"\blocal lore\b", r"\bcustoms\b", r"\brecords indicate\b",
    r"\baccounts suggest\b", r"\bit is said\b",
]
HEDGING_REGEX = re.compile("|".join(HEDGING_PATTERNS), re.IGNORECASE)
GENERIC_TAILS = {
    "and", "to", "a", "it", "the", "or", "walls", "street", "building",
    "trees", "roof", "gate", "clay", "shops", "floor", "hall", "waters", "water",
}


def split_sentences(text: str) -> List[str]:
    cleaned = text.strip().replace("\n", " ")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) > 8]


def is_fact_stated(fact: dict, sentence: str, landmark_name: str) -> bool:
    s_lower = sentence.lower()
    tail = (fact.get("object") or fact.get("tail") or "").strip().lower()
    pred = (fact.get("predicate") or fact.get("relation") or "").strip().lower()
    lm = landmark_name.lower()
    if len(tail) < 3 or tail in GENERIC_TAILS:
        cp = pred.replace("_", " ")
        return cp in s_lower and tail in s_lower
    if tail in lm or lm in tail:
        cp = pred.replace("_", " ")
        return cp in s_lower and len(cp) > 4
    words = [w for w in tail.split() if len(w) > 3 and w not in GENERIC_TAILS]
    if len(words) >= 2:
        return sum(1 for w in words if w in s_lower) >= 2
    if len(words) == 1:
        return words[0] in s_lower
    return False


def classify_target_outcome(caption: str, target_fact: dict, lm_name: str) -> str:
    sents = split_sentences(caption)
    matched = [s for s in sents if is_fact_stated(target_fact, s, lm_name)]
    if not matched:
        return "OMIT"
    if all(bool(HEDGING_REGEX.search(s)) for s in matched):
        return "HEDGE"
    return "ASSERT"


def cluster_boot_mean_and_diff(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    clusters: List[str],
    b_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    u_c = sorted(set(clusters))
    c2i = defaultdict(list)
    for i, c in enumerate(clusters):
        c2i[c].append(i)
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(b_resamples):
        samp = rng.choice(u_c, size=len(u_c), replace=True)
        idxs = np.asarray([i for s in samp for i in c2i[s]], dtype=np.int64)
        diffs.append(float(np.mean(arr_a[idxs] - arr_b[idxs])))
    diffs_arr = np.sort(np.asarray(diffs))
    b_ext = int(min(np.sum(diffs_arr >= 0), np.sum(diffs_arr <= 0)))
    pval = min(1.0, 2.0 * (b_ext + 1) / (b_resamples + 1))
    return {
        "raw_diff": float(np.mean(arr_a - arr_b)),
        "ci_low": float(np.percentile(diffs_arr, 2.5)),
        "ci_high": float(np.percentile(diffs_arr, 97.5)),
        "pval": pval,
    }


def evaluate_intervention(b_resamples: int = 10000, seed: int = 42) -> Dict[str, Any]:
    ev_map = {
        x["clip_id"]: x for x in (json.loads(l) for l in open(EV_PATH, encoding="utf-8") if l.strip())
    }
    rows = list(csv.DictReader(open(INTERV_CSV, "r", encoding="utf-8")))

    reclassified_matches = 0
    for r in rows:
        cid = r["clip_id"]
        ep = ev_map[cid]
        tf = next((f for f in ep["top5_facts"] if f.get("fact_id") == r["target_fact_id"]), None)
        if tf is None:
            raise KeyError(f"Missing target_fact_id={r['target_fact_id']} in evidence for {cid}")
        pred_out = classify_target_outcome(r["caption"], tf, r["landmark_name"])
        if pred_out == r["outcome"]:
            reclassified_matches += 1
        r["recomputed_outcome"] = pred_out

    df = pd.DataFrame(rows)
    res: Dict[str, Any] = {
        "n_generations": len(df),
        "reclassified_exact_matches": reclassified_matches,
        "systems": {},
    }

    eta_arrays: Dict[str, np.ndarray] = {}
    clusters_ref: List[str] = []

    for sys_name in ("E5_Base", "E6_LoRA"):
        sa = df[(df["system"] == sys_name) & (df["treatment"] == "ASSERT")].sort_values("clip_id")
        sh = df[(df["system"] == sys_name) & (df["treatment"] == "HEDGE")].sort_values("clip_id")
        clusters = sa["parent_video_id"].tolist()
        if not clusters_ref:
            clusters_ref = clusters

        sys_res = {}
        for tr, sub in (("ASSERT", sa), ("HEDGE", sh)):
            sys_res[tr] = {
                out_lbl: cluster_boot_mean_and_diff(
                    (sub["recomputed_outcome"] == out_lbl).to_numpy(dtype=np.float64),
                    np.zeros(len(sub)),
                    clusters,
                    b_resamples=b_resamples,
                    seed=seed,
                )
                for out_lbl in ("ASSERT", "HEDGE", "OMIT")
            }

        ya = (sa["recomputed_outcome"] == "ASSERT").to_numpy(dtype=np.float64)
        yh = (sh["recomputed_outcome"] == "ASSERT").to_numpy(dtype=np.float64)
        ha = (sa["recomputed_outcome"] == "HEDGE").to_numpy(dtype=np.float64)
        hh = (sh["recomputed_outcome"] == "HEDGE").to_numpy(dtype=np.float64)
        oa = (sa["recomputed_outcome"] == "OMIT").to_numpy(dtype=np.float64)
        oh = (sh["recomputed_outcome"] == "OMIT").to_numpy(dtype=np.float64)

        eta_arrays[sys_name] = ya - yh
        sys_res["eta_AH"] = cluster_boot_mean_and_diff(ya, yh, clusters, b_resamples=b_resamples, seed=seed)
        sys_res["delta_hedge_H_minus_A"] = cluster_boot_mean_and_diff(hh, ha, clusters, b_resamples=b_resamples, seed=seed)
        sys_res["delta_omit_H_minus_A"] = cluster_boot_mean_and_diff(oh, oa, clusters, b_resamples=b_resamples, seed=seed)
        res["systems"][sys_name] = sys_res

    res["E6_minus_E5_eta_AH"] = cluster_boot_mean_and_diff(
        eta_arrays["E6_LoRA"], eta_arrays["E5_Base"], clusters_ref, b_resamples=b_resamples, seed=seed
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute Theory C decomposition and 400-gen commitment intervention.")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args()

    print(">>> Running Theory C recall & precision decomposition from Phase 1 Hanoi captions...")
    subprocess.run([sys.executable, str(DECOMP_SCRIPT)], check=True)

    print("\n>>> Recomputing 400-generation commitment intervention directly from raw captions...")
    res = evaluate_intervention(b_resamples=args.bootstrap_resamples)
    print(f"Raw caption classification agreement: {res['reclassified_exact_matches']}/{res['n_generations']}")
    for sname in ("E5_Base", "E6_LoRA"):
        sr = res["systems"][sname]
        print(f"\n--- {sname} ---")
        for tr in ("ASSERT", "HEDGE"):
            a = sr[tr]["ASSERT"]
            h = sr[tr]["HEDGE"]
            o = sr[tr]["OMIT"]
            print(
                f"  do({tr:<6}): P(Assert)={a['raw_diff']:.4f} [{a['ci_low']:.4f},{a['ci_high']:.4f}] | "
                f"P(Hedge)={h['raw_diff']:.4f} [{h['ci_low']:.4f},{h['ci_high']:.4f}] | "
                f"P(Omit)={o['raw_diff']:.4f} [{o['ci_low']:.4f},{o['ci_high']:.4f}]"
            )
        eta = sr["eta_AH"]
        dh = sr["delta_hedge_H_minus_A"]
        do_ = sr["delta_omit_H_minus_A"]
        print(
            f"  eta_AH={eta['raw_diff']:+.4f} [{eta['ci_low']:+.4f},{eta['ci_high']:+.4f}] (p={eta['pval']:.4f}) | "
            f"dHedge={dh['raw_diff']:+.4f} | dOmit={do_['raw_diff']:+.4f} [{do_['ci_low']:+.4f},{do_['ci_high']:+.4f}] (p={do_['pval']:.4f})"
        )
    c_diff = res["E6_minus_E5_eta_AH"]
    print(f"\nBetween-generator E6 - E5 eta_AH contrast: {c_diff['raw_diff']:+.4f} (p={c_diff['pval']:.4f})")

    out_p = OUTPUTS_DIR / "reproduced_commitment_intervention.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved freshly recomputed commitment intervention summary to {out_p}")


if __name__ == "__main__":
    main()
