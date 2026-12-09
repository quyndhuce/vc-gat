#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_dependency_screen_e2e_ablation.py
=============================================================================
Runs a genuine end-to-end ablation for "w/o Dependency Screen" on the 500
Hanoi test clips using the exact E6 Phase 1 generator (qwen25_3b_certainty_lora),
prompt formatter, thresholds (0.25, 0.65), mu_L = 0.85, and Top-5 quota,
disabling shared-premise dependency screening (using unscreened noisy-OR
mu_unscreened = 1 - (1 - w_base) * prod_{D}(1 - val(D)) instead of screened
w_base).

Evaluates using the exact dual-metric evaluator + B=10,000 cluster bootstrap
from run_dual_eval_audit_and_export.py.
=============================================================================
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from experiments.fkg_certainty_redesign.verify_certified_horn_early_stopping import (
    build_knowledge_graph_and_derivations,
)
from experiments.phase1.run_phase1_pipeline import (
    BASE_MODEL_PATH,
    CHECKPOINT_DIR,
    FGOLD_PATH,
    HANOI_MANIFEST,
    HN_SCENE_GRAPHS_PATH,
    format_prompt_for_system,
    load_manifest,
)
from experiments.audit.run_dual_eval_audit_and_export import (
    is_fact_stated_robust,
    is_hedged_robust,
    split_sentences,
)

OUTPUT_DIR = REPO_ROOT / "experiments" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CAPTIONS = OUTPUT_DIR / "ablation_wo_dependency_screen_captions_500.json"
OUT_REPORT = OUTPUT_DIR / "ablation_wo_dependency_screen_report.json"


def build_evidence_packet_unscreened(clip_info, cand_facts, v2_facts, derivations, scene_graph_str, mu_L=0.85):
    scored = []
    for f in cand_facts:
        fid = f.get("fact_id")
        item = v2_facts.get(fid, {})
        s = (item.get("subject") or f.get("subject") or f.get("head") or "").strip().lower()
        p = (item.get("predicate") or f.get("predicate") or f.get("relation") or "").strip().lower()
        o = (item.get("object") or f.get("object") or f.get("tail") or "").strip().lower()
        w_base = float(item.get("w_base", f.get("confidence_score", 0.5)))

        # Unscreened independence-assuming Noisy-OR over all derivations (no dependency screen)
        dl = derivations.get((s, p, o), [])
        prod = 1.0 - w_base
        for d in dl:
            prod *= (1.0 - float(d[1]))
        mu_unscreened = 1.0 - prod
        c = mu_unscreened * float(mu_L)

        if c >= 0.65:
            regime = "ASSERT"
        elif c >= 0.25:
            regime = "HEDGE"
        else:
            regime = "OMIT"

        tail = f.get("object") or f.get("tail") or ""
        subj = f.get("subject") or f.get("head") or ""
        pred = f.get("predicate") or f.get("relation") or ""
        fact_text = f.get("fact_text") or f"{subj} {pred.replace('_', ' ')} {tail}."
        scored.append({
            "fact_id": fid,
            "subject": subj,
            "predicate": pred,
            "object": tail,
            "fact_text": fact_text,
            "mu_F": float(mu_unscreened),
            "mu_L": float(mu_L),
            "c_certainty": float(c),
            "policy": regime,
            "gold_review": f.get("review", {}).get("result", "N/A"),
        })

    scored.sort(key=lambda x: x["mu_F"], reverse=True)
    top5_facts = scored[:5]
    import re
    sg_lines = [s.strip().lstrip("- ") for s in scene_graph_str.split("\n") if s.strip()]
    sg_concepts = [re.sub(r"\(\d+\.\d+\)", "", x).strip() for x in sg_lines if len(x.strip()) > 3][:6]
    return {
        "clip_id": clip_info["clip_id"],
        "landmark_name": clip_info["landmark_name"],
        "source_video_id": clip_info.get("source_video_id", "unknown"),
        "top5_facts": top5_facts,
        "scene_graph_concepts": sg_concepts,
        "raw_scene_graph": scene_graph_str,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hn_clips = load_manifest(HANOI_MANIFEST)
    fgold_all = json.load(open(FGOLD_PATH, "r", encoding="utf-8")).get("clips", {})
    v2_facts, _, derivations = build_knowledge_graph_and_derivations()
    hn_sg_map = json.load(open(HN_SCENE_GRAPHS_PATH, "r", encoding="utf-8"))

    # Build unscreened prompts for all 500 clips
    prompts = []
    for c in hn_clips:
        cid = c["clip_id"]
        cand_facts = fgold_all.get(cid, {}).get("gold_facts", [])
        ep = build_evidence_packet_unscreened(c, cand_facts, v2_facts, derivations, hn_sg_map.get(cid, ""), mu_L=0.85)
        user_prompt = format_prompt_for_system("E6", ep)
        messages = [
            {"role": "system", "content": "You are an expert cultural heritage narrator for Vietnamese landmarks."},
            {"role": "user", "content": user_prompt},
        ]
        prompts.append(messages)

    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL_PATH), trust_remote_code=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(str(BASE_MODEL_PATH), dtype=torch.bfloat16, device_map={"": device}, trust_remote_code=True)
    mod = PeftModel.from_pretrained(base, str(CHECKPOINT_DIR)).eval()

    chat_txts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts]
    captions = []
    bs = 16
    t0 = time.time()
    for i in range(0, len(chat_txts), bs):
        batch = chat_txts[i:i + bs]
        inp = tok(batch, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = mod.generate(
                **inp,
                max_new_tokens=140,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=tok.pad_token_id,
            )
        plen = inp["input_ids"].shape[1]
        for row in out:
            captions.append(tok.decode(row[plen:], skip_special_tokens=True).strip())
        if (i // bs) % 5 == 0:
            print(f"Generated {len(captions)}/500 in {time.time() - t0:.1f}s...")

    with open(OUT_CAPTIONS, "w", encoding="utf-8") as f:
        json.dump(captions, f, indent=2, ensure_ascii=False)

    # Evaluate using the exact dual-metric audit definitions + paired cluster bootstrap vs E6
    p1_caps = [json.loads(l) for l in open(REPO_ROOT / "experiments" / "phase1" / "hanoi" / "captions.jsonl")]
    e6_caps = [c["caption"] for c in p1_caps if c["system_id"] == "E6"]

    def compute_arrays(clist):
        fp_c, csr_c, csr_a, bkr_c, bkr_a, vfar_c, vfar_a = [], [], [], [], [], [], []
        fp_el, csr_el, ref_el, vfar_el = [], [], [], []
        for idx, c in enumerate(hn_clips):
            cid = c["clip_id"]
            lm = c["landmark_name"]
            gdata = fgold_all[cid]
            gold_true = [f for f in gdata["gold_facts"] if f.get("review", {}).get("result") == "đúng"]
            gold_false = [f for f in gdata["gold_facts"] if f.get("review", {}).get("result") == "sai"]
            n_gold = len(gold_true)
            sentences = [s for s in split_sentences(clist[idx]) if "distinguished heritage architecture" not in s.lower()]
            m_pos, a_pos, m_neg, a_neg = set(), set(), set(), set()
            for gf in gold_true:
                for s in sentences:
                    if is_fact_stated_robust(gf, s, lm):
                        m_pos.add(gf["fact_id"])
                        if not is_hedged_robust(s):
                            a_pos.add(gf["fact_id"])
                        break
            for nf in gold_false:
                for s in sentences:
                    if is_fact_stated_robust(nf, s, lm):
                        m_neg.add(nf["fact_id"])
                        if not is_hedged_robust(s):
                            a_neg.add(nf["fact_id"])
                        break
            n_s, n_c, a_s, a_c = len(m_pos), len(m_neg), len(a_pos), len(a_neg)
            n_u = sum(1 for s in sentences if not (any(is_fact_stated_robust(gf, s, lm) for gf in gold_true) or any(is_fact_stated_robust(nf, s, lm) for nf in gold_false)))

            if n_s + n_c > 0:
                fp_c.append(n_s / (n_s + n_c)); fp_el.append(1)
            else:
                fp_c.append(np.nan); fp_el.append(0)
            if n_s + n_c + n_u > 0:
                v = n_s / (n_s + n_c + n_u)
                csr_c.append(v); csr_a.append(v); csr_el.append(1)
            else:
                csr_c.append(np.nan); csr_a.append(0.0); csr_el.append(0)
            db = min(5, n_gold)
            if db > 0:
                v = min(5, n_s) / db
                bkr_c.append(v); bkr_a.append(v); ref_el.append(1)
            else:
                bkr_c.append(np.nan); bkr_a.append(0.0); ref_el.append(0)
            if a_s + a_c > 0:
                v = a_c / (a_s + a_c)
                vfar_c.append(v); vfar_a.append(v); vfar_el.append(1)
            else:
                vfar_c.append(np.nan); vfar_a.append(0.0); vfar_el.append(0)
        return {
            "fp_cond": np.array(fp_c), "csr_cond": np.array(csr_c), "csr_all": np.array(csr_a),
            "bkr_cond": np.array(bkr_c), "bkr_all": np.array(bkr_a), "vfar_cond": np.array(vfar_c),
            "fp_elig": int(sum(fp_el)), "csr_elig": int(sum(csr_el)), "ref_elig": int(sum(ref_el)), "vfar_elig": int(sum(vfar_el)),
        }

    m_dep = compute_arrays(captions)
    m_e6 = compute_arrays(e6_caps)

    clip_sources = [c.get("source_video_id", "src_unknown") for c in hn_clips]
    unique_sources = sorted(set(clip_sources))
    src_to_idx = defaultdict(list)
    for idx, src in enumerate(clip_sources):
        src_to_idx[src].append(idx)

    rng = np.random.RandomState(42)
    B = 10000
    boot_idx = []
    for _ in range(B):
        ss = rng.choice(unique_sources, size=len(unique_sources), replace=True)
        idxs = []
        for s in ss:
            idxs.extend(src_to_idx[s])
        boot_idx.append(np.array(idxs))

    summary = {
        "variant": "w/o Dependency Screen (Unscreened Noisy-OR)",
        "fp_elig": m_dep["fp_elig"],
        "csr_elig": m_dep["csr_elig"],
        "ref_elig": m_dep["ref_elig"],
        "vfar_elig": m_dep["vfar_elig"],
    }
    for met in ["fp_cond", "csr_cond", "csr_all", "bkr_cond", "bkr_all", "vfar_cond"]:
        arr = m_dep[met]
        bm = np.array([np.nanmean(arr[bi]) for bi in boot_idx])
        bm = bm[~np.isnan(bm)]
        mean_v = float(np.mean(bm))
        std_v = float(np.std(bm))
        ci_l, ci_h = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
        half_w = (ci_h - ci_l) / 2.0

        diff = arr - m_e6[met]
        bd = np.array([np.nanmean(diff[bi]) for bi in boot_idx])
        bd = bd[~np.isnan(bd)]
        d_mean = float(np.mean(bd))
        b_ext = min(int(np.sum(bd >= 0)), int(np.sum(bd <= 0)))
        pval = min(1.0, 2.0 * (b_ext + 1) / (B + 1))

        summary[met] = {
            "mean": round(mean_v, 4),
            "std": round(std_v, 4),
            "half_ci_95": round(half_w, 4),
            "ci_95": [round(ci_l, 4), round(ci_h, 4)],
            "delta_vs_e6": round(d_mean, 4),
            "p_raw": float(pval),
        }

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("DONE! Summary:\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
