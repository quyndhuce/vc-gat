#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/reproduce_table11_cross_domain_hcmc.py
=============================================================================
Independently recomputes Cross-Region Evaluation on HCMC-300 (300 clips,
26 parent videos, 5 landmarks with source-video grouped landmark-recognizer
adaptation) directly from raw per-clip captions and gold/scene-graph files
with B = 10,000 hierarchical parent-video cluster bootstrap (seed = 42).

Zero hardcoded metric rows. Raw inputs:
  - experiments/phase1/config/hcmc_manifest.jsonl
  - experiments/phase1/hcmc/captions.jsonl
  - experiments/phase1/hcmc/evidence.jsonl
  - scene_conditioned_gold/outputs/fgold_test_800_clips.json
  - data/hcmc_benchmark/hcmc_300_x5_dataset.jsonl
=============================================================================
"""

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PHASE1_DIR = REPO_ROOT / "experiments" / "phase1"
CONFIG_DIR = PHASE1_DIR / "config"
OUTPUTS_DIR = REPO_ROOT / "experiments" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO_ROOT))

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

VISUAL_KEYWORDS = (
    "see", "visible", "shows", "features", "wall", "gate", "courtyard", "roof",
    "tower", "bridge", "lake", "tree", "exhibit", "statue", "temple", "building",
    "hall", "brick", "stone", "water", "banner", "tunic", "hat", "lantern", "boat",
)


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
    if len(words) == 1:
        return words[0] in s_lower
    return False


def cluster_bootstrap_ci(
    values_by_source: Dict[str, List[Optional[float]]],
    b_resamples: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    source_keys = list(values_by_source.keys())
    n_sources = len(source_keys)
    if n_sources == 0:
        return 0.0, 0.0, 0.0

    boot_means = []
    for _ in range(b_resamples):
        sampled_srcs = rng.choice(source_keys, size=n_sources, replace=True)
        vals = [
            v for src in sampled_srcs for v in values_by_source[src]
            if v is not None and not math.isnan(v)
        ]
        if vals:
            boot_means.append(float(np.mean(vals)))
    if not boot_means:
        return 0.0, 0.0, 0.0
    boot_means.sort()
    return float(np.mean(boot_means)), float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def evaluate_hcmc300(b_resamples: int = 10000, seed: int = 42) -> Dict[str, Any]:
    hc_manifest = [json.loads(l) for l in open(CONFIG_DIR / "hcmc_manifest.jsonl", encoding="utf-8") if l.strip()]
    hc_ev = {x["clip_id"]: x for x in (json.loads(l) for l in open(PHASE1_DIR / "hcmc" / "evidence.jsonl", encoding="utf-8") if l.strip())}
    hc_caps = [json.loads(l) for l in open(PHASE1_DIR / "hcmc" / "captions.jsonl", encoding="utf-8") if l.strip()]
    fgold_all = json.load(open(REPO_ROOT / "scene_conditioned_gold" / "outputs" / "fgold_test_800_clips.json", encoding="utf-8"))["clips"]

    hcmc_sg_map = {}
    with open(REPO_ROOT / "data" / "hcmc_benchmark" / "hcmc_300_x5_dataset.jsonl", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                it = json.loads(l)
                cid = f"hcmc_x5_{it['clip_idx']:04d}" if "clip_idx" in it else it.get("sample_id")
                hcmc_sg_map[cid] = it.get("observed_scene_graph", "")

    caps_map = {(c["clip_id"], c["system_id"]): c["caption"] for c in hc_caps}
    systems = ["E1", "E2", "E3", "E4", "E5", "E6"]
    collector: Dict[str, Dict[str, Dict[str, List[Optional[float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    for c in hc_manifest:
        cid = c["clip_id"]
        src = c.get("source_video_id", "src_unknown")
        ep = hc_ev[cid]
        lm = ep["landmark_name"]
        sg_str = hcmc_sg_map.get(cid, "")
        sg_concepts = [re.sub(r"\(\d+\.\d+\)", "", s).strip().lower() for s in sg_str.split("\n") if len(s.strip()) > 3]

        gdata = fgold_all[cid]
        gold_true = [f for f in gdata["gold_facts"] if f.get("review", {}).get("result") == "đúng"]
        gold_false = [f for f in gdata["gold_facts"] if f.get("review", {}).get("result") == "sai"]
        n_gold = len(gold_true)

        top5_facts = ep["top5_facts"]
        omit_facts = [f for f in top5_facts if f.get("policy") == "OMIT"]
        hedge_facts = [f for f in top5_facts if f.get("policy") == "HEDGE"]

        for sid in systems:
            cap = caps_map[(cid, sid)]
            sentences = [s for s in split_sentences(cap) if "distinguished heritage architecture" not in s.lower()]

            matched_gold_ids, asserted_gold_ids = set(), set()
            for gf in gold_true:
                for s in sentences:
                    if is_fact_stated_robust(gf, s, lm):
                        matched_gold_ids.add(gf["fact_id"])
                        if not is_hedged_robust(s):
                            asserted_gold_ids.add(gf["fact_id"])
                        break

            matched_neg_ids, asserted_neg_ids = set(), set()
            for nf in gold_false:
                for s in sentences:
                    if is_fact_stated_robust(nf, s, lm):
                        matched_neg_ids.add(nf["fact_id"])
                        if not is_hedged_robust(s):
                            asserted_neg_ids.add(nf["fact_id"])
                        break

            n_s, n_c = len(matched_gold_ids), len(matched_neg_ids)
            a_s, a_c = len(asserted_gold_ids), len(asserted_neg_ids)
            n_u = sum(
                1 for s in sentences
                if not (any(is_fact_stated_robust(gf, s, lm) for gf in gold_true)
                        or any(is_fact_stated_robust(nf, s, lm) for nf in gold_false))
            )

            vis_s, vis_tot = 0, 0
            for s in sentences:
                s_l = s.lower()
                if any(k in s_l for k in VISUAL_KEYWORDS):
                    vis_tot += 1
                    matched_vc = False
                    for vc in sg_concepts:
                        if len(vc) > 3 and vc in s_l:
                            matched_vc = True
                            break
                        words = [w for w in vc.split() if len(w) > 3]
                        if len(words) >= 2 and sum(1 for w in words if w in s_l) >= 2:
                            matched_vc = True
                            break
                    if matched_vc:
                        vis_s += 1

            collector[sid]["fp"][src].append((n_s / (n_s + n_c)) if (n_s + n_c) > 0 else None)
            collector[sid]["csr"][src].append((n_s / (n_s + n_c + n_u)) if (n_s + n_c + n_u) > 0 else None)
            denom_bkr = min(5, n_gold)
            collector[sid]["bkr5"][src].append((min(5, n_s) / denom_bkr) if denom_bkr > 0 else None)
            collector[sid]["kr"][src].append((n_s / n_gold) if n_gold > 0 else None)
            collector[sid]["vsp"][src].append((vis_s / vis_tot) if vis_tot > 0 else None)
            collector[sid]["vfar"][src].append((a_c / (a_s + a_c)) if (a_s + a_c) > 0 else None)

            if sid in ("E5", "E6"):
                eap_hits = sum(1 for f in top5_facts if any(is_fact_stated_robust(f, s, lm) for s in sentences))
                ovr_hits = sum(1 for f in omit_facts if any(is_fact_stated_robust(f, s, lm) for s in sentences))
                over_assert = sum(
                    1 for f in (omit_facts + hedge_facts)
                    if any(is_fact_stated_robust(f, s, lm) and not is_hedged_robust(s) for s in sentences)
                )
                collector[sid]["eap"][src].append((eap_hits / len(top5_facts)) if top5_facts else None)
                collector[sid]["ovr"][src].append((ovr_hits / len(omit_facts)) if omit_facts else None)
                denom_oar = len(omit_facts) + len(hedge_facts)
                collector[sid]["oargen"][src].append((over_assert / denom_oar) if denom_oar > 0 else None)

    summary: Dict[str, Any] = {}
    for sid in systems:
        st: Dict[str, Any] = {}
        metrics_for_sys = ["fp", "csr", "bkr5", "kr", "vsp", "vfar"]
        if sid in ("E5", "E6"):
            metrics_for_sys.extend(["eap", "oargen", "ovr"])
        for met in metrics_for_sys:
            m, lo, hi = cluster_bootstrap_ci(collector[sid][met], b_resamples=b_resamples, seed=seed)
            st[met] = {"mean": m, "ci_low": lo, "ci_high": hi, "half_ci": 0.5 * (hi - lo)}
        summary[sid] = st

    # Paired E6 - E5 BKR@5 delta check using exact per-clip pairs
    diff_bkr_by_src: Dict[str, List[Optional[float]]] = defaultdict(list)
    for src in collector["E6"]["bkr5"]:
        for v6, v5 in zip(collector["E6"]["bkr5"][src], collector["E5"]["bkr5"][src]):
            if v6 is not None and v5 is not None:
                diff_bkr_by_src[src].append(v6 - v5)
    dm, dlo, dhi = cluster_bootstrap_ci(diff_bkr_by_src, b_resamples=b_resamples, seed=seed)
    summary["E6_minus_E5_bkr5"] = {"mean": dm, "ci_low": dlo, "ci_high": dhi}
    return summary


def print_table11(summary: Dict[str, Any], b_resamples: int) -> None:
    def fmt_pm(d: Dict[str, float]) -> str:
        return f"{d['mean']:.4f} ± {d['half_ci']:.4f}"

    labels = {
        "E1": "E1 Qwen2.5-VL-3B",
        "E2": "E2 Text-RAG",
        "E3": "E3 Crisp-KG RAG",
        "E4": "E4 Prompt-only LLM",
        "E5": "E5 DEC + Base Qwen3B",
        "E6": "E6 Proposed (Full LoRA)",
    }
    print("=" * 124)
    print(f"HCMC-300 CROSS-REGION CAPTIONING (Recomputed from raw captions; B={b_resamples:,}, 26 parent-video clusters)")
    print("=" * 124)
    print(f"{'System':<24} {'FP Macro':<18} {'CSR':<18} {'BKR@5':<18} {'KR':<18} {'VSP':<18} {'VFAR'}")
    print("-" * 124)
    for sid in ("E1", "E2", "E3", "E4", "E5", "E6"):
        s = summary[sid]
        print(
            f"{labels[sid]:<24} {fmt_pm(s['fp']):<18} {fmt_pm(s['csr']):<18} "
            f"{fmt_pm(s['bkr5']):<18} {fmt_pm(s['kr']):<18} {fmt_pm(s['vsp']):<18} {fmt_pm(s['vfar'])}"
        )

    print("-" * 124)
    d = summary["E6_minus_E5_bkr5"]
    print(f"Paired E6 - E5 BKR@5 delta: {d['mean']:+.4f} (95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}])")
    for sid, lbl in (("E5", "E5 Base"), ("E6", "E6 LoRA")):
        s = summary[sid]
        print(f"  {lbl:<10} | EAP={fmt_pm(s['eap'])} | OARgen={fmt_pm(s['oargen'])} | OVR={fmt_pm(s['ovr'])}")
    print("Note: Uses 3-fold grouped landmark-recogniser adaptation on HCMC (not fully zero-shot transfer).")
    print("=" * 124)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute HCMC-300 captioning metrics from raw outputs.")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-json", type=Path, default=OUTPUTS_DIR / "reproduced_hcmc300_metrics.json")
    args = parser.parse_args()

    summary = evaluate_hcmc300(b_resamples=args.bootstrap_resamples, seed=args.seed)
    print_table11(summary, args.bootstrap_resamples)
    args.save_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved freshly recomputed HCMC-300 summary JSON to {args.save_json}")


if __name__ == "__main__":
    main()
