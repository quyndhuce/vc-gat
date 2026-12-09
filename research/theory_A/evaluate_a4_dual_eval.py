#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_a4_dual_eval.py
=============================================================================
Evaluates the controlled frozen-generator Theory A configurations:
  A0 (A4-1): Visual-only membership + Visual-only ordering
  A1 (A4-3): VC-GAT membership + Visual-only ordering
  A2 (A4-2): VC-GAT membership + VC-GAT ordering
using the EXACT canonical dual-metric evaluator from
`experiments/audit/run_dual_eval_audit_and_export.py` (identical to Tables
tab:end2end and tab:ablation) plus Theory C's R_C = R_A * U + R_X decomposition,
with B=10,000 parent-video cluster bootstrap 95% CIs and two-sided p-values.
=============================================================================
"""

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PHASE1_DIR = REPO_ROOT / "experiments" / "phase1"
OUT_DIR = REPO_ROOT / "research" / "theory_A" / "results"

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
    raw_sents = re.split(r"(?<=[.!?])\s+", cleaned)
    return [s.strip() for s in raw_sents if len(s.strip()) > 8]


def is_hedged_robust(s: str) -> bool:
    return bool(HEDGING_REGEX.search(s))


def is_fact_stated_robust(fact: dict, sentence: str, landmark_name: str) -> bool:
    s_lower = sentence.lower()
    tail = (fact.get("object") or fact.get("tail") or "").strip().lower()
    pred = (fact.get("predicate") or fact.get("relation") or "").strip().lower()
    lm = landmark_name.lower()
    if len(tail) < 3 or tail in GENERIC_TAILS:
        clean_pred = pred.replace("_", " ")
        return clean_pred in s_lower and tail in s_lower
    if tail in lm or lm in tail:
        clean_pred = pred.replace("_", " ")
        return clean_pred in s_lower and len(clean_pred) > 4
    words = [w for w in tail.split() if len(w) > 3 and w not in GENERIC_TAILS]
    if len(words) >= 2:
        return sum(1 for w in words if w in s_lower) >= 2
    elif len(words) == 1:
        return words[0] in s_lower
    return False


def boot_mean_ci(arr: np.ndarray, clusters: List[str], B: int = 10000, seed: int = 42) -> Dict[str, Any]:
    u_c = sorted(set(clusters))
    c2i = defaultdict(list)
    for i, c in enumerate(clusters):
        c2i[c].append(i)
    n_valid = int(np.sum(~np.isnan(arr)))
    raw_mean = float(np.nanmean(arr)) if n_valid > 0 else float("nan")
    rng = np.random.RandomState(seed)
    means = []
    for _ in range(B):
        samp = rng.choice(u_c, size=len(u_c), replace=True)
        idxs = np.asarray([i for s in samp for i in c2i[s]], dtype=np.int64)
        sub = arr[idxs]
        if np.any(~np.isnan(sub)):
            means.append(float(np.nanmean(sub)))
    m_arr = np.asarray(means)
    lo, hi = float(np.percentile(m_arr, 2.5)), float(np.percentile(m_arr, 97.5))
    return {
        "n_valid": n_valid,
        "raw_mean": round(raw_mean, 4),
        "boot_mean": round(float(np.mean(m_arr)), 4),
        "half_ci": round(0.5 * (hi - lo), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }


def paired_boot_ci(a: np.ndarray, b: np.ndarray, clusters: List[str], B: int = 10000, seed: int = 42) -> Dict[str, Any]:
    valid = (~np.isnan(a)) & (~np.isnan(b))
    da = np.where(valid, a - b, np.nan)
    n_valid = int(np.sum(valid))
    raw_diff = float(np.nanmean(da)) if n_valid > 0 else float("nan")
    u_c = sorted(set(clusters))
    c2i = defaultdict(list)
    for i, c in enumerate(clusters):
        c2i[c].append(i)
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(B):
        samp = rng.choice(u_c, size=len(u_c), replace=True)
        idxs = np.asarray([i for s in samp for i in c2i[s]], dtype=np.int64)
        sub = da[idxs]
        if np.any(~np.isnan(sub)):
            diffs.append(float(np.nanmean(sub)))
    d_arr = np.asarray(diffs)
    p_pos = (np.sum(d_arr <= 0.0) + 1.0) / (len(d_arr) + 1.0)
    p_neg = (np.sum(d_arr >= 0.0) + 1.0) / (len(d_arr) + 1.0)
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "n_valid": n_valid,
        "raw_diff": round(raw_diff, 4),
        "boot_diff": round(float(np.mean(d_arr)), 4),
        "ci_low": round(float(np.percentile(d_arr, 2.5)), 4),
        "ci_high": round(float(np.percentile(d_arr, 97.5)), 4),
        "p_two_sided": round(float(p_two), 4),
    }


def main():
    hn_manifest = [json.loads(l) for l in open(PHASE1_DIR / "config" / "hanoi_manifest.jsonl", encoding="utf-8")]
    fgold_all = json.load(open(REPO_ROOT / "scene_conditioned_gold" / "outputs" / "fgold_test_800_clips.json", encoding="utf-8"))["clips"]
    top5_records = json.load(open(OUT_DIR / "task2_top5_packets.json", encoding="utf-8"))
    df_t2 = pd.read_csv(OUT_DIR / "task2_predicted_landmark_full500.csv").set_index("clip_id")
    caps_json = json.load(open(OUT_DIR / "task3_a4_captions.json", encoding="utf-8"))

    # Load normalized facts for A_ids matching in R_A * U + R_X
    norm_facts = {}
    v2_raw = json.load(open(REPO_ROOT / "experiments" / "fkg_certainty_redesign" / "fused_facts_dst_v2.json", encoding="utf-8"))
    v2_map = v2_raw["facts"] if isinstance(v2_raw, dict) and "facts" in v2_raw else (
        {x["fact_id"]: x for x in v2_raw} if isinstance(v2_raw, list) else v2_raw
    )
    norm_facts.update(v2_map)

    cfgs = [
        ("A0", "A4-1", "rk0_top5"),
        ("A1", "A4-3", "rk04_reordered_by_vis"),
        ("A2", "A4-2", "rk04_top5"),
    ]

    rows = []
    for idx, c in enumerate(hn_manifest):
        cid = c["clip_id"]
        src = c.get("source_video_id", "src_unknown")
        lm = c["landmark_name"]
        gdata = fgold_all[cid]
        gold_true = [f for f in gdata["gold_facts"] if f.get("review", {}).get("result") == "đúng"]
        gold_false = [f for f in gdata["gold_facts"] if f.get("review", {}).get("result") == "sai"]
        G_ids = {f["fact_id"] for f in gold_true}
        n_gold = len(gold_true)

        rec: Dict[str, Any] = {
            "clip_id": cid,
            "source_video_id": src,
            "correct_lm": int(df_t2.loc[cid, "correct_lm"]),
            "set_changed": int(set(top5_records[cid]["rk0_top5"]) != set(top5_records[cid]["rk04_top5"])),
            "order_changed": int(top5_records[cid]["rk04_reordered_by_vis"] != top5_records[cid]["rk04_top5"]),
        }

        for short_k, legacy_k, pkt_k in cfgs:
            cap = (caps_json.get(short_k) or caps_json[legacy_k])[idx]
            sents = [s for s in split_sentences(cap) if "distinguished heritage architecture" not in s.lower()]

            matched_gold, asserted_gold = set(), set()
            for gf in gold_true:
                for s in sents:
                    if is_fact_stated_robust(gf, s, lm):
                        matched_gold.add(gf["fact_id"])
                        if not is_hedged_robust(s):
                            asserted_gold.add(gf["fact_id"])
                        break

            matched_neg, asserted_neg = set(), set()
            for nf in gold_false:
                for s in sents:
                    if is_fact_stated_robust(nf, s, lm):
                        matched_neg.add(nf["fact_id"])
                        if not is_hedged_robust(s):
                            asserted_neg.add(nf["fact_id"])
                        break

            n_s, n_c = len(matched_gold), len(matched_neg)
            a_s, a_c = len(asserted_gold), len(asserted_neg)
            n_u = sum(
                1 for s in sents
                if not (any(is_fact_stated_robust(gf, s, lm) for gf in gold_true) or any(is_fact_stated_robust(nf, s, lm) for nf in gold_false))
            )

            rec[f"{short_k}_FP"] = (n_s / (n_s + n_c)) if (n_s + n_c) > 0 else np.nan
            rec[f"{short_k}_CSR"] = (n_s / (n_s + n_c + n_u)) if (n_s + n_c + n_u) > 0 else np.nan
            rec[f"{short_k}_CSR_all"] = (n_s / (n_s + n_c + n_u)) if (n_s + n_c + n_u) > 0 else 0.0
            denom_bkr = min(5, n_gold)
            rec[f"{short_k}_BKR5"] = (min(5, n_s) / denom_bkr) if denom_bkr > 0 else np.nan
            rec[f"{short_k}_BKR5_all"] = (min(5, n_s) / denom_bkr) if denom_bkr > 0 else 0.0
            rec[f"{short_k}_KR"] = (n_s / n_gold) if n_gold > 0 else np.nan
            rec[f"{short_k}_KR_all"] = (n_s / n_gold) if n_gold > 0 else 0.0
            rec[f"{short_k}_VFAR"] = (a_c / (a_s + a_c)) if (a_s + a_c) > 0 else np.nan

            A_ids = set(top5_records[cid][pkt_k])
            if n_gold > 0:
                ag = A_ids & G_ids
                rec[f"{short_k}_R_A"] = len(ag) / n_gold
                rec[f"{short_k}_U"] = (len(matched_gold & ag) / len(ag)) if ag else 0.0
                rec[f"{short_k}_R_X"] = len(matched_gold - A_ids) / n_gold
            else:
                rec[f"{short_k}_R_A"] = np.nan
                rec[f"{short_k}_U"] = np.nan
                rec[f"{short_k}_R_X"] = np.nan

        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "task3_a4_dual_eval_per_clip.csv", index=False)

    metrics = ["KR", "KR_all", "BKR5", "BKR5_all", "CSR", "CSR_all", "FP", "VFAR", "R_A", "U", "R_X"]
    cohorts = [
        ("all_500", df),
        ("correct_lm_407", df[df["correct_lm"] == 1]),
        ("set_changed_322", df[df["set_changed"] == 1]),
    ]
    out_summary: Dict[str, Any] = {}
    for cname, sdf in cohorts:
        cls = sdf["source_video_id"].tolist()
        out_summary[cname] = {"n_clips": int(len(sdf)), "systems": {}, "contrasts": {}}
        for sk, _, _ in cfgs:
            out_summary[cname]["systems"][sk] = {
                m: boot_mean_ci(sdf[f"{sk}_{m}"].to_numpy(dtype=np.float64), cls) for m in metrics
            }
        for clabel, hi, lo in [("A1_minus_A0", "A1", "A0"), ("A2_minus_A1", "A2", "A1"), ("A2_minus_A0", "A2", "A0")]:
            out_summary[cname]["contrasts"][clabel] = {
                m: paired_boot_ci(sdf[f"{hi}_{m}"].to_numpy(dtype=np.float64), sdf[f"{lo}_{m}"].to_numpy(dtype=np.float64), cls)
                for m in metrics
            }
            # Exact 4-term recall-change decomposition: dR_C = U_lo*dR_A + R_A_lo*dU + dR_A*dU + dR_X
            ra_lo = sdf[f"{lo}_R_A"].to_numpy(dtype=np.float64)
            ra_hi = sdf[f"{hi}_R_A"].to_numpy(dtype=np.float64)
            u_lo = sdf[f"{lo}_U"].to_numpy(dtype=np.float64)
            u_hi = sdf[f"{hi}_U"].to_numpy(dtype=np.float64)
            rx_lo = sdf[f"{lo}_R_X"].to_numpy(dtype=np.float64)
            rx_hi = sdf[f"{hi}_R_X"].to_numpy(dtype=np.float64)
            dra, du, drx = ra_hi - ra_lo, u_hi - u_lo, rx_hi - rx_lo
            t_avail = u_lo * dra
            t_util = ra_lo * du
            t_inter = dra * du
            out_summary[cname]["contrasts"][clabel]["decomp_4term"] = {
                "U0_dRA": boot_mean_ci(t_avail, cls),
                "RA0_dU": boot_mean_ci(t_util, cls),
                "dRA_dU": boot_mean_ci(t_inter, cls),
                "dRX": boot_mean_ci(drx, cls),
                "max_identity_err": float(np.nanmax(np.abs((sdf[f"{hi}_KR"].to_numpy(dtype=np.float64) - sdf[f"{lo}_KR"].to_numpy(dtype=np.float64)) - (t_avail + t_util + t_inter + drx)))),
            }

    with open(OUT_DIR / "task3_a4_dual_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print(json.dumps(out_summary["all_500"], indent=2))


if __name__ == "__main__":
    main()

