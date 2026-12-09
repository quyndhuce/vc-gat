#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/reproduce_table7_end2end_captioning.py
=============================================================================
Independently recomputes End-to-End Captioning Evaluation on Hanoi-500
(Systems E1-E6, Generator Packet Adherence E5 vs E6, and Retrained Ablations)
directly from raw per-clip captions and gold/scene-graph references with
B = 10,000 hierarchical parent-video cluster bootstrap (seed=42, 60 clusters).

Zero hardcoded metric rows. Raw inputs:
  - experiments/phase1/config/hanoi_manifest.jsonl
  - experiments/phase1/hanoi/captions.jsonl
  - experiments/phase1/hanoi/evidence.jsonl
  - scene_conditioned_gold/outputs/fgold_test_800_clips.json
  - test_500_canonical_scene_graphs.json (results/ or legacy_archive/)
  - data/caption_dataset/test_500_balanced_all_models_captions_scientific_vcgat.json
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


def resolve_hanoi_sg_path() -> Path:
    primary = REPO_ROOT / "results" / "two_level_silver_reference_train_val" / "test_500_canonical_scene_graphs.json"
    legacy = (
        REPO_ROOT / "legacy_archive" / "data_label_generation_pipeline"
        / "two_level_silver_reference_train_val" / "test_500_canonical_scene_graphs.json"
    )
    if primary.exists():
        return primary
    if legacy.exists():
        return legacy
    raise FileNotFoundError(f"Missing Hanoi canonical scene graphs at {primary} or {legacy}")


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


def cluster_bootstrap_per_metric(
    values_by_source: Dict[str, List[Optional[float]]],
    b_resamples: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    source_keys = sorted(values_by_source.keys())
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


def evaluate_hanoi500(b_resamples: int = 10000, seed: int = 42) -> Dict[str, Any]:
    hn_manifest = [json.loads(l) for l in open(CONFIG_DIR / "hanoi_manifest.jsonl", encoding="utf-8") if l.strip()]
    hn_ev = {x["clip_id"]: x for x in (json.loads(l) for l in open(PHASE1_DIR / "hanoi" / "evidence.jsonl", encoding="utf-8") if l.strip())}
    p1_caps = [json.loads(l) for l in open(PHASE1_DIR / "hanoi" / "captions.jsonl", encoding="utf-8") if l.strip()]
    fgold_all = json.load(open(REPO_ROOT / "scene_conditioned_gold" / "outputs" / "fgold_test_800_clips.json", encoding="utf-8"))["clips"]
    hn_sg_map = json.load(open(resolve_hanoi_sg_path(), encoding="utf-8"))

    retrained_path = REPO_ROOT / "data" / "caption_dataset" / "test_500_balanced_all_models_captions_scientific_vcgat.json"
    retrained_caps = json.load(open(retrained_path, encoding="utf-8")) if retrained_path.exists() else {}

    # Index Phase 1 captions by (system_id, clip_id) for robustness, preserving manifest alignment
    p1_by_sys: Dict[str, List[str]] = {}
    for sid in ("E1", "E2", "E3", "E4", "E5", "E6"):
        cmap = {c["clip_id"]: c["caption"] for c in p1_caps if c["system_id"] == sid}
        p1_by_sys[sid] = [cmap[c["clip_id"]] for c in hn_manifest]

    all_models: Dict[str, List[str]] = {
        "E1_Qwen25VL": p1_by_sys["E1"],
        "E2_TextRAG": p1_by_sys["E2"],
        "E3_CrispKG": p1_by_sys["E3"],
        "E4_PromptOnly": p1_by_sys["E4"],
        "E5_BaseQwen3B": p1_by_sys["E5"],
        "E6_ProposedLoRA": p1_by_sys["E6"],
    }
    ablation_map = [
        ("Abl_Unanchored", "ours_unanchored"),
        ("Abl_NoHorn", "wo_fuzzy_reasoning"),
        ("Abl_FlatMuF", "wo_muf_weighting"),
        ("Abl_Unconditioned", "wo_uncertainty_fusion"),
        ("Abl_HardThreshold", "hard_threshold"),
        ("Abl_Binary", "binary_seed42"),
        ("Abl_Ternary", "ternary_seed42"),
    ]
    for model_key, json_key in ablation_map:
        if json_key in retrained_caps:
            all_models[model_key] = retrained_caps[json_key]

    clip_sources = [c.get("source_video_id", "src_unknown") for c in hn_manifest]
    unique_sources = sorted(set(clip_sources))
    n_sources = len(unique_sources)

    model_metrics: Dict[str, Dict[str, np.ndarray]] = {}
    vsp_by_src: Dict[str, Dict[str, List[Optional[float]]]] = {}
    adh_by_src: Dict[str, Dict[str, Dict[str, List[Optional[float]]]]] = {}

    for mname, clist in all_models.items():
        fp_cond, csr_cond, csr_all = [], [], []
        bkr_cond, bkr_all, kr_cond, kr_all = [], [], [], []
        vfar_cond, vfar_all = [], []
        vsp_dict: Dict[str, List[Optional[float]]] = defaultdict(list)
        adh_dict: Dict[str, Dict[str, List[Optional[float]]]] = {
            "eap": defaultdict(list),
            "oargen": defaultdict(list),
            "ovr": defaultdict(list),
        }

        for idx, c in enumerate(hn_manifest):
            cid = c["clip_id"]
            src = c.get("source_video_id", "src_unknown")
            ep = hn_ev[cid]
            lm = ep["landmark_name"]
            gdata = fgold_all[cid]
            gold_true = [f for f in gdata["gold_facts"] if f.get("review", {}).get("result") == "đúng"]
            gold_false = [f for f in gdata["gold_facts"] if f.get("review", {}).get("result") == "sai"]
            n_gold = len(gold_true)

            sg_str = hn_sg_map.get(cid, "")
            sg_concepts = [re.sub(r"\(\d+\.\d+\)", "", s).strip().lower() for s in sg_str.split("\n") if len(s.strip()) > 3]

            sentences = [s for s in split_sentences(clist[idx]) if "distinguished heritage architecture" not in s.lower()]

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

            fp_cond.append((n_s / (n_s + n_c)) if (n_s + n_c) > 0 else np.nan)
            c_csr = (n_s / (n_s + n_c + n_u)) if (n_s + n_c + n_u) > 0 else np.nan
            csr_cond.append(c_csr)
            csr_all.append(0.0 if math.isnan(c_csr) else c_csr)

            denom_bkr = min(5, n_gold)
            c_bkr = (min(5, n_s) / denom_bkr) if denom_bkr > 0 else np.nan
            c_kr = (n_s / n_gold) if n_gold > 0 else np.nan
            bkr_cond.append(c_bkr)
            bkr_all.append(0.0 if math.isnan(c_bkr) else c_bkr)
            kr_cond.append(c_kr)
            kr_all.append(0.0 if math.isnan(c_kr) else c_kr)

            c_vfar = (a_c / (a_s + a_c)) if (a_s + a_c) > 0 else np.nan
            vfar_cond.append(c_vfar)
            vfar_all.append(0.0 if math.isnan(c_vfar) else c_vfar)

            # VSP (visual scene precision)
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
            vsp_dict[src].append((vis_s / vis_tot) if vis_tot > 0 else None)

            if mname in ("E5_BaseQwen3B", "E6_ProposedLoRA"):
                top5_facts = ep["top5_facts"]
                omit_facts = [f for f in top5_facts if f.get("policy") == "OMIT"]
                hedge_facts = [f for f in top5_facts if f.get("policy") == "HEDGE"]
                eap_hits = sum(1 for f in top5_facts if any(is_fact_stated_robust(f, s, lm) for s in sentences))
                ovr_hits = sum(1 for f in omit_facts if any(is_fact_stated_robust(f, s, lm) for s in sentences))
                over_assert = sum(
                    1 for f in (omit_facts + hedge_facts)
                    if any(is_fact_stated_robust(f, s, lm) and not is_hedged_robust(s) for s in sentences)
                )
                adh_dict["eap"][src].append((eap_hits / len(top5_facts)) if top5_facts else None)
                adh_dict["ovr"][src].append((ovr_hits / len(omit_facts)) if omit_facts else None)
                denom_oar = len(omit_facts) + len(hedge_facts)
                adh_dict["oargen"][src].append((over_assert / denom_oar) if denom_oar > 0 else None)

        model_metrics[mname] = {
            "fp_cond": np.array(fp_cond, dtype=np.float64),
            "csr_cond": np.array(csr_cond, dtype=np.float64),
            "csr_all": np.array(csr_all, dtype=np.float64),
            "bkr_cond": np.array(bkr_cond, dtype=np.float64),
            "bkr_all": np.array(bkr_all, dtype=np.float64),
            "kr_cond": np.array(kr_cond, dtype=np.float64),
            "kr_all": np.array(kr_all, dtype=np.float64),
            "vfar_cond": np.array(vfar_cond, dtype=np.float64),
            "vfar_all": np.array(vfar_all, dtype=np.float64),
        }
        vsp_by_src[mname] = vsp_dict
        if mname in ("E5_BaseQwen3B", "E6_ProposedLoRA"):
            adh_by_src[mname] = adh_dict

    # Shared cluster bootstrap replicates matching run_dual_eval_audit_and_export.py
    rng = np.random.RandomState(seed)
    src_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, src in enumerate(clip_sources):
        src_to_indices[src].append(idx)
    boot_indices_list = [
        np.array([i for s in rng.choice(unique_sources, size=n_sources, replace=True) for i in src_to_indices[s]])
        for _ in range(b_resamples)
    ]

    metric_names = ["fp_cond", "csr_cond", "csr_all", "bkr_cond", "bkr_all", "kr_cond", "kr_all", "vfar_cond", "vfar_all"]
    ref_name = "E6_ProposedLoRA"
    summary: Dict[str, Any] = {}

    for mname, mdata in model_metrics.items():
        st: Dict[str, Any] = {"n_clips": len(hn_manifest)}
        for met in metric_names:
            arr = mdata[met]
            b_means = np.array([np.nanmean(arr[b_idx]) for b_idx in boot_indices_list])
            b_means = np.sort(b_means[~np.isnan(b_means)])
            mean_val = float(np.mean(b_means))
            lo, hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))
            st[met] = {"mean": mean_val, "ci_low": lo, "ci_high": hi, "half_ci": 0.5 * (hi - lo)}

            if mname != ref_name:
                diff_arr = arr - model_metrics[ref_name][met]
                b_diffs = np.array([np.nanmean(diff_arr[b_idx]) for b_idx in boot_indices_list])
                b_diffs = np.sort(b_diffs[~np.isnan(b_diffs)])
                b_ext = int(min(np.sum(b_diffs >= 0), np.sum(b_diffs <= 0)))
                pval = min(1.0, 2.0 * (b_ext + 1) / (len(b_diffs) + 1))
                st[f"diff_{met}"] = {
                    "mean": float(np.mean(b_diffs)),
                    "ci_low": float(np.percentile(b_diffs, 2.5)),
                    "ci_high": float(np.percentile(b_diffs, 97.5)),
                    "pval": pval,
                }

        vsp_m, vsp_lo, vsp_hi = cluster_bootstrap_per_metric(vsp_by_src[mname], b_resamples=b_resamples, seed=seed)
        st["vsp"] = {"mean": vsp_m, "ci_low": vsp_lo, "ci_high": vsp_hi, "half_ci": 0.5 * (vsp_hi - vsp_lo)}
        if mname in adh_by_src:
            for ak in ("eap", "oargen", "ovr"):
                am, alo, ahi = cluster_bootstrap_per_metric(adh_by_src[mname][ak], b_resamples=b_resamples, seed=seed)
                st[ak] = {"mean": am, "ci_low": alo, "ci_high": ahi, "half_ci": 0.5 * (ahi - alo)}
        summary[mname] = st

    # Holm-Bonferroni correction across 9 ablation variants vs E6
    abl_vars = [
        v for v in (
            "E5_BaseQwen3B", "E4_PromptOnly", "Abl_Unanchored", "Abl_NoHorn",
            "Abl_FlatMuF", "Abl_Unconditioned", "Abl_HardThreshold", "Abl_Binary", "Abl_Ternary",
        )
        if v in summary
    ]
    for met in ("csr_cond", "csr_all", "bkr_cond", "bkr_all", "kr_cond", "kr_all", "vfar_cond", "vfar_all"):
        sorted_p = sorted(((v, summary[v][f"diff_{met}"]["pval"]) for v in abl_vars), key=lambda x: x[1])
        m_tests = len(sorted_p)
        cum_max = 0.0
        for rank, (v, p) in enumerate(sorted_p):
            cum_max = max(cum_max, min(1.0, p * (m_tests - rank)))
            summary[v][f"diff_{met}"]["pval_holm"] = min(1.0, cum_max)

    return summary


def print_tables(summary: Dict[str, Any], b_resamples: int) -> None:
    def fmt_pm(d: Dict[str, float]) -> str:
        return f"{d['mean']:.4f} ± {d['half_ci']:.4f}"

    def fmt_ci(d: Dict[str, float]) -> str:
        return f"{d['mean']:.4f} [{d['ci_low']:.4f}, {d['ci_high']:.4f}]"

    print("=" * 124)
    print(f"HANOI-500 END-TO-END CAPTIONING (Recomputed from raw captions; B={b_resamples:,}, 60 parent-video clusters)")
    print("=" * 124)
    print(f"{'System':<24} {'FP Macro':<18} {'CSR (Cond)':<18} {'BKR@5':<18} {'KR':<18} {'VSP':<18} {'VFAR'}")
    print("-" * 124)

    sys_order = [
        ("E1_Qwen25VL", "E1 Qwen2.5-VL-3B"),
        ("E2_TextRAG", "E2 Text-RAG"),
        ("E3_CrispKG", "E3 Crisp-KG RAG"),
        ("E4_PromptOnly", "E4 Prompt-only LLM"),
        ("E5_BaseQwen3B", "E5 DEC + Base Qwen3B"),
        ("E6_ProposedLoRA", "E6 Proposed (Full LoRA)"),
    ]
    for key, label in sys_order:
        s = summary[key]
        print(
            f"{label:<24} {fmt_pm(s['fp_cond']):<18} {fmt_pm(s['csr_cond']):<18} "
            f"{fmt_pm(s['bkr_cond']):<18} {fmt_pm(s['kr_cond']):<18} "
            f"{fmt_pm(s['vsp']):<18} {fmt_pm(s['vfar_cond'])}"
        )

    print("\n--- All-Clip (N=500, zero-filled) Means & 95% CIs (E5 vs E6) ---")
    for key, label in [("E5_BaseQwen3B", "E5 Base"), ("E6_ProposedLoRA", "E6 LoRA")]:
        s = summary[key]
        print(
            f"  {label:<10} | CSR_all={fmt_ci(s['csr_all'])} | BKR5_all={fmt_ci(s['bkr_all'])} | "
            f"KR_all={fmt_ci(s['kr_all'])} | VFAR_all={fmt_ci(s['vfar_all'])}"
        )

    print("\n--- Generator Packet Adherence (Hanoi-500, E5 vs E6) ---")
    for key, label in [("E5_BaseQwen3B", "E5 Base"), ("E6_ProposedLoRA", "E6 LoRA")]:
        s = summary[key]
        print(f"  {label:<10} | EAP={fmt_pm(s['eap'])} | OARgen={fmt_pm(s['oargen'])} | OVR={fmt_pm(s['ovr'])}")

    abl_order = [
        ("Abl_Unanchored", "w/o Entity Anchoring"),
        ("Abl_NoHorn", "w/o Fuzzy Horn Deduction"),
        ("Abl_FlatMuF", "w/o mu_F Weighting"),
        ("Abl_Unconditioned", "w/o Uncertainty Fusion"),
        ("Abl_HardThreshold", "w/o Soft Regimes (Hard)"),
        ("Abl_Binary", "Binary Regime Only"),
        ("Abl_Ternary", "Ternary Policy Only"),
    ]
    present_abls = [(k, lbl) for k, lbl in abl_order if k in summary]
    if present_abls:
        print("\n--- Retrained Component Ablations (vs E6, Holm-Bonferroni corrected p) ---")
        print(f"{'Variant':<26} {'CSR (All)':<22} {'BKR@5':<22} {'KR':<22} {'FP Macro':<18} {'p_Holm (CSR)'}")
        print("-" * 124)
        for key, label in present_abls:
            s = summary[key]
            p_h = s["diff_csr_all"].get("pval_holm", s["diff_csr_all"]["pval"])
            print(
                f"{label:<26} {fmt_ci(s['csr_all']):<22} {fmt_ci(s['bkr_cond']):<22} "
                f"{fmt_ci(s['kr_cond']):<22} {fmt_pm(s['fp_cond']):<18} {p_h:.4f}"
            )
    print("=" * 124)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute Hanoi-500 captioning metrics from raw outputs.")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-json", type=Path, default=OUTPUTS_DIR / "reproduced_hanoi500_metrics.json")
    args = parser.parse_args()

    summary = evaluate_hanoi500(b_resamples=args.bootstrap_resamples, seed=args.seed)
    print_tables(summary, args.bootstrap_resamples)
    args.save_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved freshly recomputed Hanoi-500 summary JSON to {args.save_json}")


if __name__ == "__main__":
    main()
