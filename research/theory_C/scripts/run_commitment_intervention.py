#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_commitment_intervention.py
=============================================================================
Task 3 for Theory C: Paired 100-clip controlled commitment intervention
(E5 Base vs E6 LoRA, do(R=ASSERT) vs do(R=HEDGE) -> 400 generations).
Keeps video, evidence facts, fact ordering, generator checkpoint, decoding
config, and prompt fixed except for the target fact's commitment policy.
Computes Assertion rate, Hedge rate, Omission rate, eta_AH, and paired
parent-video cluster-bootstrap 95% CIs (B=10,000).
=============================================================================
"""

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from experiments.phase1.run_phase1_pipeline import (
    BASE_MODEL_PATH,
    CHECKPOINT_DIR,
    HANOI_MANIFEST,
    format_prompt_for_system,
    load_manifest,
)

OUT_DIR = REPO_ROOT / "research" / "theory_C"
RESULTS_DIR = OUT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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


def is_hedged(s: str) -> bool:
    return bool(HEDGING_REGEX.search(s))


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
    elif len(words) == 1:
        return words[0] in s_lower
    return False


def classify_target_outcome(caption: str, target_fact: dict, lm_name: str) -> str:
    sents = split_sentences(caption)
    matched_sents = [s for s in sents if is_fact_stated(target_fact, s, lm_name)]
    if not matched_sents:
        return "OMIT"
    if any(not is_hedged(s) for s in matched_sents):
        return "ASSERT"
    return "HEDGE"


def paired_boot(vals_a: np.ndarray, vals_b: np.ndarray, clusters: List[str], B: int = 10000, seed: int = 42):
    u_c = sorted(set(clusters))
    c2i = defaultdict(list)
    for i, c in enumerate(clusters):
        c2i[c].append(i)
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(B):
        samp = rng.choice(u_c, size=len(u_c), replace=True)
        idxs = [i for s in samp for i in c2i[s]]
        diffs.append(float(np.mean(vals_a[idxs]) - np.mean(vals_b[idxs])))
    d = np.asarray(diffs)
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    manifest = load_manifest(HANOI_MANIFEST)
    ev_map = {
        x["clip_id"]: x
        for x in (json.loads(l) for l in open(REPO_ROOT / "experiments/phase1/hanoi/evidence.jsonl", encoding="utf-8"))
    }

    # Select ~100 clips stratified across parent videos (up to 2 clips/parent video, with non-empty top5_facts)
    by_pv = defaultdict(list)
    for c in manifest:
        ep = ev_map.get(c["clip_id"], {})
        if ep.get("top5_facts"):
            by_pv[c.get("source_video_id", "unknown")].append(c)

    selected = []
    max_depth = max((len(v) for v in by_pv.values()), default=0)
    for r_idx in range(max_depth):
        for pv in sorted(by_pv.keys()):
            if r_idx < len(by_pv[pv]):
                selected.append(by_pv[pv][r_idx])
                if len(selected) >= 100:
                    break
        if len(selected) >= 100:
            break
    selected = selected[:100]
    print(f"Selected {len(selected)} clips across {len({c.get('source_video_id') for c in selected})} parent videos.")

    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL_PATH), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_PATH), torch_dtype=torch.bfloat16, device_map={"": device}, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, str(CHECKPOINT_DIR)).eval()

    records = []
    t0 = time.time()
    for idx, c in enumerate(selected):
        cid = c["clip_id"]
        pv = c.get("source_video_id", "unknown")
        ep_orig = ev_map[cid]
        lm = ep_orig["landmark_name"]
        # Pick 1st fact as target fact (fixed)
        target_idx = 0
        target_fact = ep_orig["top5_facts"][target_idx]

        for sys_name, use_lora in [("E5_Base", False), ("E6_LoRA", True)]:
            for treat in ["ASSERT", "HEDGE"]:
                ep_mod = json.loads(json.dumps(ep_orig))
                ep_mod["top5_facts"][target_idx]["policy"] = treat
                ep_mod["top5_facts"][target_idx]["c_certainty"] = 0.80 if treat == "ASSERT" else 0.45

                prompt = format_prompt_for_system("E6", ep_mod)
                msgs = [
                    {"role": "system", "content": "You are an expert cultural heritage narrator for Vietnamese landmarks."},
                    {"role": "user", "content": prompt},
                ]
                cp = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = tok(cp, return_tensors="pt").to(device)
                with torch.no_grad():
                    if use_lora:
                        out = model.generate(**inp, max_new_tokens=140, do_sample=False, repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
                    else:
                        with model.disable_adapter():
                            out = model.generate(**inp, max_new_tokens=140, do_sample=False, repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
                cap = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
                verdict = classify_target_outcome(cap, target_fact, lm)
                records.append({
                    "clip_id": cid,
                    "parent_video_id": pv,
                    "landmark_name": lm,
                    "system": sys_name,
                    "treatment": treat,
                    "target_fact": target_fact.get("fact_text", ""),
                    "outcome": verdict,
                    "caption": cap,
                })
        if (idx + 1) % 20 == 0:
            print(f"Processed {idx+1}/{len(selected)} clips ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(RESULTS_DIR / "commitment_intervention_per_clip.csv", index=False)

    # Summarize rates & eta_AH
    summary = []
    for sys_name in ["E5_Base", "E6_LoRA"]:
        sub_a = df[(df["system"] == sys_name) & (df["treatment"] == "ASSERT")].sort_values("clip_id")
        sub_h = df[(df["system"] == sys_name) & (df["treatment"] == "HEDGE")].sort_values("clip_id")
        clusters = sub_a["parent_video_id"].tolist()

        ya = (sub_a["outcome"] == "ASSERT").to_numpy(dtype=np.float64)
        yh = (sub_h["outcome"] == "ASSERT").to_numpy(dtype=np.float64)
        eta_m, eta_lo, eta_hi = paired_boot(ya, yh, clusters)

        for tr, sub in [("ASSERT", sub_a), ("HEDGE", sub_h)]:
            summary.append({
                "system": sys_name,
                "treatment": tr,
                "n_clips": len(sub),
                "assert_rate": round(float((sub["outcome"] == "ASSERT").mean()), 4),
                "hedge_rate": round(float((sub["outcome"] == "HEDGE").mean()), 4),
                "omit_rate": round(float((sub["outcome"] == "OMIT").mean()), 4),
                "eta_AH": round(eta_m, 4),
                "eta_AH_ci_low": round(eta_lo, 4),
                "eta_AH_ci_high": round(eta_hi, 4),
            })

    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(RESULTS_DIR / "commitment_intervention_results.csv", index=False)
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()

