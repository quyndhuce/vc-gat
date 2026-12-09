#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_scores.py
=============================================================================
Phase 0 & Phase 3: Exports exact VC-GAT candidate-level scores and metadata
for Train (194 clips), Val (92 clips), and Hanoi-500 Test (500 clips) into
research/theory_A/results/candidate_scores.parquet, plus baseline reproduction
and dataset/reference provenance audits.
Runs on CPU in ~15 seconds without altering the frozen checkpoint.
=============================================================================
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from experiments.fact_selection_benchmark.dataset_loader import (
    HISTORICAL_PREDICATES,
    INFERRED_PREDICATES,
    VISUAL_PREDICATES,
    compute_hard_negative_auc,
    compute_ranking_metrics,
    load_gold_data,
    load_normalized_facts,
)
from experiments.fact_selection_benchmark.feature_cache import BenchmarkFeatureCache
from experiments.fact_selection_benchmark.train_dec_vcgat_v2 import (
    CHECKPOINT_DIR,
    SEEN_LANDMARKS,
    DecoupledEvidenceCalibratedVCGATv2,
    build_clip_graph,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("ExportScores")

OUT_DIR = REPO_ROOT / "research" / "theory_A"
RESULTS_DIR = OUT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_fact_type(pred: str) -> str:
    p = (pred or "").strip().lower()
    if p in VISUAL_PREDICATES:
        return "VISUAL"
    if p in HISTORICAL_PREDICATES:
        return "HISTORICAL"
    if p in INFERRED_PREDICATES:
        return "INFERRED"
    return "OTHER"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--t-deployed", type=float, default=0.40)
    args = parser.parse_args()

    device = torch.device("cpu")
    facts = load_normalized_facts()
    tr_clips, _ = load_gold_data("train")
    va_clips, _ = load_gold_data("val")
    te_clips, _ = load_gold_data("test")

    hn_manifest = [json.loads(l) for l in open(REPO_ROOT / "experiments/phase1/config/hanoi_manifest.jsonl", encoding="utf-8")]
    hn_cids = [x["clip_id"] for x in hn_manifest]
    hn_meta = {x["clip_id"]: x for x in hn_manifest}

    # Parent video map for train/val
    all_man = json.load(open(REPO_ROOT / "scene_conditioned_gold/outputs/all_clips_manifest.json", encoding="utf-8"))
    all_list = all_man.get("clips", all_man) if isinstance(all_man, dict) else all_man
    cid2src = {c["clip_id"]: c.get("source_video_id", "unknown") for c in all_list}

    # Phase 1 evidence & fused_facts_dst_v2 for predicted_landmark_id, F_admit, mu_F, commitment_score
    ev_map = {
        x["clip_id"]: x
        for x in (json.loads(l) for l in open(REPO_ROOT / "experiments/phase1/hanoi/evidence.jsonl", encoding="utf-8"))
    }
    v2_facts = json.load(open(REPO_ROOT / "experiments/fkg_certainty_redesign/fused_facts_dst_v2.json", encoding="utf-8"))

    # F_gold from fgold_test_800_clips.json
    fgold_all = json.load(open(REPO_ROOT / "scene_conditioned_gold/outputs/fgold_test_800_clips.json", encoding="utf-8"))["clips"]

    fc = BenchmarkFeatureCache(device=device)
    fc.extract_fact_embeddings(facts)
    fc.extract_video_features([])
    rel_sg = torch.load(fc.cache_dir / "landmark_subgraphs_rel.pt", map_location=device, weights_only=False)

    model = DecoupledEvidenceCalibratedVCGATv2(d_model=768, num_heads=4, hidden_dim=256, delta_bound=0.8, degree_damping=0.4, dropout=0.1).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_DIR / "best_dec_vcgat_v2.pt", map_location=device, weights_only=True))
    model.eval()

    # Capture saliency gate (g_nodes) via forward hook
    captured: Dict[str, torch.Tensor] = {}

    def _hook_saliency(_mod, _inp, out):
        captured["g_nodes"] = out.detach().squeeze(-1)

    h_handle = model.saliency_gate.register_forward_hook(_hook_saliency)

    splits_to_export = [
        ("train", tr_clips, sorted(tr_clips.keys())),
        ("val", va_clips, sorted(va_clips.keys())),
        ("test_hanoi500", te_clips, sorted(hn_cids)),
    ]

    rows: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []
    max_recon_err = 0.0
    max_abs_delta = 0.0
    min_lam, max_lam = 1.0, 0.0

    # Baseline reproduction collectors on test_hanoi500
    repro = {"t0": {"ndcg": [], "p5": [], "r5": [], "auc": [], "seen": [], "unseen": []},
             "t04": {"ndcg": [], "p5": [], "r5": [], "auc": [], "seen": [], "unseen": []}}

    with torch.no_grad():
        for split_name, clip_dict, cids in splits_to_export:
            pvs_set = set()
            n_seen, n_unseen, n_zero_gold, n_ties = 0, 0, 0, 0
            for cid in cids:
                recs = clip_dict[cid]
                lid = recs[0].get("landmark_id", "unknown")
                is_seen = lid in SEEN_LANDMARKS
                if is_seen:
                    n_seen += 1
                else:
                    n_unseen += 1
                pv_id = hn_meta[cid].get("source_video_id") if cid in hn_meta else cid2src.get(cid, "unknown")
                pvs_set.add(pv_id)

                g = rel_sg.get(lid)
                vf = fc.video_frames.get(cid)
                vp = fc.video_pooled.get(cid)
                if g is None or vf is None or vp is None:
                    continue

                cand_fids = [r["fact_id"] for r in recs]
                gold_fids = {r["fact_id"] for r in recs if r.get("is_scene_gold")}
                hn_fids = {r["fact_id"] for r in recs if r.get("gold_label") == "HARD_NEGATIVE"}
                if not gold_fids:
                    n_zero_gold += 1

                # F_alt (expert binary review == 'đúng' in fgold_test_800_clips)
                fg_recs = fgold_all.get(cid, {}).get("gold_facts", [])
                alt_true_fids = {f.get("fact_id") for f in fg_recs if f.get("review", {}).get("result") == "đúng"}

                ep = ev_map.get(cid, {})
                pred_lid = ep.get("landmark_id", lid)
                mu_L = float(ep["top5_facts"][0]["mu_L"]) if ep.get("top5_facts") else 0.85

                h, adj, rel_adj, deg, _, fid2idx = build_clip_graph(g, cand_fids, fc.fact_embeddings, device)
                v_f = torch.from_numpy(vf).float()
                v_p = torch.from_numpy(vp).float()

                logits, s_vis, lam, ds = model(h, adj, rel_adj, deg, v_f, v_p)
                g_nodes = captured["g_nodes"]

                # Compute anchor density (mean saliency of neighbors excluding self)
                eye = torch.eye(adj.size(0))
                nbr = adj * (1.0 - eye)
                nbr_sum = nbr.sum(dim=-1).clamp_min(1e-6)
                anchor_dens = torch.matmul(nbr, g_nodes) / nbr_sum

                recon = s_vis + args.t_deployed * lam * ds
                err = float(torch.max(torch.abs(logits - recon)).item())
                max_recon_err = max(max_recon_err, err)
                max_abs_delta = max(max_abs_delta, float(torch.max(torch.abs(ds)).item()))
                min_lam = min(min_lam, float(torch.min(lam).item()))
                max_lam = max(max_lam, float(torch.max(lam).item()))

                # Check ties in visual_logit or deployed_logit
                cand_idx = [fid2idx[fid] for fid in cand_fids]
                sv_np = s_vis[cand_idx].numpy()
                sd_np = logits[cand_idx].numpy()
                if len(np.unique(sv_np)) < len(sv_np) or len(np.unique(sd_np)) < len(sd_np):
                    n_ties += 1

                if split_name == "test_hanoi500":
                    for key, sc_vec in [("t0", s_vis.numpy()), ("t04", logits.numpy())]:
                        fs = {f: float(sc_vec[fid2idx[f]]) for f in cand_fids}
                        rk = sorted(cand_fids, key=lambda f: fs[f], reverse=True)
                        m = compute_ranking_metrics(rk, gold_fids, cand_fids, top_k_list=[5])
                        repro[key]["ndcg"].append(m["nDCG@5"])
                        repro[key]["p5"].append(m["P@5"])
                        repro[key]["r5"].append(m["R@5"])
                        (repro[key]["seen"] if is_seen else repro[key]["unseen"]).append(m["nDCG@5"])
                        auc = compute_hard_negative_auc(fs, gold_fids, hn_fids)
                        if auc is not None:
                            repro[key]["auc"].append(auc)

                for r in recs:
                    fid = r["fact_id"]
                    idx = fid2idx[fid]
                    fmeta = facts.get(fid, {})
                    subj = (fmeta.get("subject") or r.get("subject") or "").strip()
                    pred = (fmeta.get("predicate") or r.get("predicate") or "").strip()
                    obj = (fmeta.get("object") or fmeta.get("tail") or r.get("object") or "").strip()
                    v2_item = v2_facts.get(fid, {})
                    mu_F = float(v2_item.get("w_base", v2_item.get("old_mu_F", 0.5)))

                    rows.append({
                        "clip_id": cid,
                        "parent_video_id": pv_id,
                        "landmark_id": lid,
                        "predicted_landmark_id": pred_lid,
                        "split": split_name,
                        "seen_unseen": "seen" if is_seen else "unseen",
                        "fact_id": fid,
                        "canonical_triple": f"{subj.lower()}|{pred.lower()}|{obj.lower()}",
                        "fact_type": get_fact_type(pred),
                        "relevance_gold": int(bool(r.get("is_scene_gold"))),
                        "relevance_alt": int(fid in alt_true_fids) if fg_recs else -1,
                        "gold_label": str(r.get("gold_label", "UNKNOWN")),
                        "candidate_pool_type": "oracle_landmark_subgraph",
                        "visual_logit": float(s_vis[idx].item()),
                        "graph_residual": float(ds[idx].item()),
                        "modulation_gate": float(lam[idx].item()),
                        "saliency_gate": float(g_nodes[idx].item()),
                        "node_degree": int(deg[idx].item()),
                        "anchor_density": float(anchor_dens[idx].item()),
                        "commitment_score": float(mu_L * mu_F),
                        "deployed_logit": float(logits[idx].item()),
                    })

            manifest_rows.append({
                "split": split_name,
                "n_clips": len(cids),
                "n_parent_videos": len(pvs_set),
                "n_seen": n_seen,
                "n_unseen": n_unseen,
                "n_zero_gold_clips": n_zero_gold,
                "n_clips_with_score_ties": n_ties,
                "n_candidate_rows": sum(1 for r in rows if r["split"] == split_name),
            })

    h_handle.remove()

    df = pd.DataFrame(rows)
    pq_path = RESULTS_DIR / "candidate_scores.parquet"
    df.to_parquet(pq_path, index=False)
    LOGGER.info(f"Saved {len(df):,} candidate rows to {pq_path}")

    df_man = pd.DataFrame(manifest_rows)
    df_man.to_csv(RESULTS_DIR / "dataset_manifest.csv", index=False)

    repro_rows = []
    for key, name in [("t0", "Visual-Only (same-ckpt t=0.0)"), ("t04", "Full VC-GAT (t=0.40)")]:
        d = repro[key]
        repro_rows.append({
            "model": name,
            "n_clips": len(d["ndcg"]),
            "ndcg@5": round(float(np.mean(d["ndcg"])), 5),
            "p@5": round(float(np.mean(d["p5"])), 4),
            "r@5": round(float(np.mean(d["r5"])), 4),
            "hard_neg_auc": round(float(np.mean(d["auc"])), 4),
            "seen_ndcg@5": round(float(np.mean(d["seen"])), 4),
            "unseen_ndcg@5": round(float(np.mean(d["unseen"])), 4),
        })
    pd.DataFrame(repro_rows).to_csv(RESULTS_DIR / "baseline_reproduction.csv", index=False)

    prov = {
        "max_logit_reconstruction_error": max_recon_err,
        "max_abs_delta_s": max_abs_delta,
        "min_lambda_i": min_lam,
        "max_lambda_i": max_lam,
        "delta_bound": 0.80,
        "t_deployed": args.t_deployed,
        "total_exported_rows": len(df),
    }
    json.dump(prov, open(RESULTS_DIR / "reference_provenance.json", "w"), indent=2)
    LOGGER.info(f"Verification checks: {json.dumps(prov)}")


if __name__ == "__main__":
    main()

