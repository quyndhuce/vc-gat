#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_pv_disjoint_split.py
=============================================================================
Apples-to-apples verification of removing the 89-parent-video overlap between
VC-GAT Train (194 clips) and Val (92 clips) across all 286 train+val clips
(197 unique parent videos, 0 overlap with the 60 Hanoi-500 test parent videos).

Evaluates under the identical training/selection harness without overwriting
any frozen production checkpoint:
  1. original_split_retrain: original Train (194) / Val (92) with 89 shared PVs.
  2. kfold_0..4: 5-fold strictly parent-video-disjoint stratified CV over all
     197 train+val parent videos (0 Train-Val PV overlap, 0 Test PV overlap).
  3. matched_ratio_68_32: matched-ratio (~68/32: 133 Train / 64 Val PVs)
     strictly parent-video-disjoint split.

Each split trains Cross-Attention and VC-GAT from scratch, selects checkpoints
strictly on its own Val split, evaluates on untouched Hanoi-500 (500 clips,
60 parent-video clusters) with deterministic tie-breaking, and checks Theory A's
held-out small-t local sensitivity prediction (t <= 0.10) fitted on Val.
=============================================================================
"""

import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import AdamW

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research" / "theory_A"))

from experiments.fact_selection_benchmark.dataset_loader import (
    compute_contrastive_accuracy,
    compute_hard_negative_auc,
    compute_ranking_metrics,
    load_contrastive_pairs,
    load_gold_data,
    load_normalized_facts,
)
from experiments.fact_selection_benchmark.feature_cache import BenchmarkFeatureCache
from experiments.fact_selection_benchmark.models.cross_attention_ranker import (
    CrossAttentionRankerModel,
)
from experiments.fact_selection_benchmark.train_dec_vcgat_v2 import (
    SEEN_LANDMARKS,
    DecoupledEvidenceCalibratedVCGATv2,
    build_clip_graph,
    listmle_topk_loss,
)
from scripts.boundary_sensitivity import estimate_boundary_beta, select_bandwidth_grouped_cv
from scripts.cluster_bootstrap import paired_cluster_bootstrap
from scripts.ranking_metrics import (
    hard_negative_auc as ta_hard_negative_auc,
    ndcg_at_k,
    precision_recall_at_k,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("VerifyPVDisjoint")

RESULTS_DIR = REPO_ROOT / "research" / "theory_A" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pair_clip_ids(p: Dict[str, Any]) -> Tuple[Any, Any]:
    ca = p.get("clip_a") or (p.get("clip_A", {}).get("clip_id") if isinstance(p.get("clip_A"), dict) else None)
    cb = p.get("clip_b") or (p.get("clip_B", {}).get("clip_id") if isinstance(p.get("clip_B"), dict) else None)
    return ca, cb


def precompute_clip_cache(
    clips_dict: Dict[str, List[Dict[str, Any]]],
    rel_subgraphs: Dict[str, Any],
    fc: BenchmarkFeatureCache,
) -> Dict[str, Dict[str, Any]]:
    """Build every clip's dynamic graph and embeddings ONCE on CPU."""
    cpu = torch.device("cpu")
    cache: Dict[str, Dict[str, Any]] = {}
    for cid, recs in clips_dict.items():
        lid = recs[0].get("landmark_id", "unknown")
        g = rel_subgraphs.get(lid)
        vf = fc.video_frames.get(cid)
        vp = fc.video_pooled.get(cid)
        if g is None or vf is None or vp is None:
            continue

        cand_fids = [r["fact_id"] for r in recs]
        pos_set = {r["fact_id"] for r in recs if r.get("is_scene_gold")}
        hn_set = {r["fact_id"] for r in recs if r.get("gold_label") == "HARD_NEGATIVE"}
        neg_fids = [fid for fid in cand_fids if fid not in pos_set]
        gains = np.array([1.0 if r.get("is_scene_gold") else 0.0 for r in recs], dtype=np.float64)
        labels = [r.get("gold_label", "") for r in recs]

        h_t, adj, rel_adj, deg, _, fid2idx = build_clip_graph(g, cand_fids, fc.fact_embeddings, cpu)
        cand_indices = [fid2idx[fid] for fid in cand_fids]
        pos_indices = [fid2idx[fid] for fid in cand_fids if fid in pos_set]
        hn_indices = [fid2idx[fid] for fid in cand_fids if fid in hn_set]
        neg_indices = [fid2idx[fid] for fid in neg_fids]

        t_cand = torch.from_numpy(
            np.array([fc.fact_embeddings.get(fid, np.zeros(768, dtype=np.float32)) for fid in cand_fids], dtype=np.float32)
        )
        pos_fids_list = [fid for fid in cand_fids if fid in pos_set]

        cache[cid] = {
            "landmark_id": lid,
            "is_seen": lid in SEEN_LANDMARKS,
            "cand_fids": cand_fids,
            "pos_fids": pos_fids_list,
            "pos_set": pos_set,
            "hn_set": hn_set,
            "neg_fids": neg_fids,
            "gains": gains,
            "labels": labels,
            "vf_t": torch.from_numpy(vf).float(),
            "vp_t": torch.from_numpy(vp).float(),
            "t_cand": t_cand,
            "h_t": h_t,
            "adj": adj,
            "rel_adj": rel_adj,
            "deg": deg,
            "cand_indices": cand_indices,
            "pos_indices": pos_indices,
            "hn_indices": hn_indices,
            "neg_indices": neg_indices,
        }
    return cache


def build_pv_groups(
    tv_clips: Dict[str, List[Dict[str, Any]]],
    cid2meta: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    pv_info: Dict[str, Dict[str, Any]] = {}
    for cid, recs in tv_clips.items():
        pv = cid2meta[cid]["source_video_id"]
        lid = recs[0].get("landmark_id", cid2meta[cid].get("landmark_id", "unknown"))
        if pv not in pv_info:
            pv_info[pv] = {"pv": pv, "landmark_id": lid, "cids": []}
        pv_info[pv]["cids"].append(cid)
    return pv_info


def make_stratified_pv_folds(
    pv_info: Dict[str, Dict[str, Any]],
    n_folds: int = 5,
    seed: int = 42,
) -> List[Tuple[Set[str], Set[str]]]:
    rng = random.Random(seed)
    by_lm: Dict[str, List[str]] = defaultdict(list)
    for pv, info in sorted(pv_info.items()):
        by_lm[info["landmark_id"]].append(pv)

    fold_val_pvs: List[Set[str]] = [set() for _ in range(n_folds)]
    offset = 0
    for lid in sorted(by_lm.keys()):
        pvs = sorted(by_lm[lid])
        rng.shuffle(pvs)
        for idx, pv in enumerate(pvs):
            fold_val_pvs[(idx + offset) % n_folds].add(pv)
        offset += len(pvs)

    all_pvs = set(pv_info.keys())
    return [(all_pvs - val_set, val_set) for val_set in fold_val_pvs]


def make_matched_ratio_pv_split(
    pv_info: Dict[str, Dict[str, Any]],
    val_ratio: float = 92.0 / 286.0,
    seed: int = 42,
) -> Tuple[Set[str], Set[str]]:
    rng = random.Random(seed)
    by_lm: Dict[str, List[str]] = defaultdict(list)
    for pv, info in sorted(pv_info.items()):
        by_lm[info["landmark_id"]].append(pv)

    val_pvs: Set[str] = set()
    for lid in sorted(by_lm.keys()):
        pvs = sorted(by_lm[lid])
        rng.shuffle(pvs)
        n_val = max(1, int(round(len(pvs) * val_ratio)))
        if len(pvs) - n_val < 1:
            n_val = len(pvs) - 1
        val_pvs.update(pvs[:n_val])

    all_pvs = set(pv_info.keys())
    return (all_pvs - val_pvs), val_pvs


def train_cross_attention_clean(
    train_cids: List[str],
    val_cids: List[str],
    clip_cache: Dict[str, Dict[str, Any]],
    val_contrastive: List[Dict[str, Any]],
    fc: BenchmarkFeatureCache,
    device: torch.device,
    epochs: int = 15,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 6,
) -> Tuple[Dict[str, torch.Tensor], float]:
    model = CrossAttentionRankerModel(d_model=768, num_heads=4, hidden_dim=256, dropout=0.1).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    pos_weight = torch.tensor([4.0], device=device)

    active_train = sorted(c for c in train_cids if c in clip_cache and len(clip_cache[c]["pos_fids"]) > 0)
    active_val = sorted(c for c in val_cids if c in clip_cache and len(clip_cache[c]["pos_fids"]) > 0)

    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for _epoch in range(1, epochs + 1):
        model.train()
        np.random.shuffle(active_train)
        for cid in active_train:
            item = clip_cache[cid]
            pos_fids = item["pos_fids"]
            neg_fids = item["neg_fids"]
            if not neg_fids:
                continue

            # Uniform random negative sample matching unordered set sampling in train_baselines.py
            n_neg = min(len(neg_fids), len(pos_fids) * 4)
            neg_sample_idx = np.random.permutation(len(neg_fids))[:n_neg]
            sampled_negs = [neg_fids[idx] for idx in neg_sample_idx]
            cand_fids = pos_fids + sampled_negs

            t_arr = np.array(
                [fc.fact_embeddings.get(fid, np.zeros(768, dtype=np.float32)) for fid in cand_fids],
                dtype=np.float32,
            )
            t_tensor = torch.from_numpy(t_arr).to(device)
            vf_t = item["vf_t"].to(device)

            optimizer.zero_grad()
            logits = model(vf_t, t_tensor)
            targets = torch.tensor(
                [1.0] * len(pos_fids) + [0.0] * len(sampled_negs),
                dtype=torch.float32,
                device=device,
            )
            loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
            loss.backward()
            optimizer.step()

        model.eval()
        val_ndcg, val_auc = [], []
        clip_fact_scores: Dict[Tuple[str, str], float] = {}
        with torch.no_grad():
            for cid in active_val:
                item = clip_cache[cid]
                logits = model(item["vf_t"].to(device), item["t_cand"].to(device)).cpu().numpy()
                cand_fids = item["cand_fids"]
                fid2score = {fid: float(logits[i]) for i, fid in enumerate(cand_fids)}
                for fid, sc in fid2score.items():
                    clip_fact_scores[(cid, fid)] = sc
                ranked = sorted(cand_fids, key=lambda fid: (-fid2score[fid], fid))
                m = compute_ranking_metrics(ranked, item["pos_set"], cand_fids, top_k_list=[5])
                val_ndcg.append(m["nDCG@5"])
                auc = compute_hard_negative_auc(fid2score, item["pos_set"], item["hn_set"])
                if auc is not None:
                    val_auc.append(auc)

        m_ndcg = float(np.mean(val_ndcg)) if val_ndcg else 0.0
        m_auc = float(np.mean(val_auc)) if val_auc else 0.5
        m_cont = compute_contrastive_accuracy(clip_fact_scores, val_contrastive)
        comp = m_ndcg + 0.3 * m_auc + 0.2 * (m_cont / 100.0)

        if comp > best_score:
            best_score = comp
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    return best_state, float(best_score)


def train_vcgat_clean(
    train_cids: List[str],
    val_cids: List[str],
    clip_cache: Dict[str, Dict[str, Any]],
    cross_state: Dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 15,
) -> Tuple[Dict[str, torch.Tensor], float]:
    model = DecoupledEvidenceCalibratedVCGATv2(
        d_model=768,
        num_heads=4,
        hidden_dim=256,
        delta_bound=0.8,
        degree_damping=0.4,
        dropout=0.1,
    ).to(device)

    model_dict = model.state_dict()
    pretrained_dict = {
        k: v.to(device)
        for k, v in cross_state.items()
        if k in model_dict and v.shape == model_dict[k].shape
    }
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    vis_params = (
        list(model.cross_attn.parameters())
        + list(model.norm1.parameters())
        + list(model.vis_scorer.parameters())
    )
    graph_params = (
        list(model.saliency_gate.parameters())
        + list(model.q_proj.parameters())
        + list(model.k_proj.parameters())
        + list(model.v_proj.parameters())
        + list(model.out_proj.parameters())
        + list(model.rel_embed.parameters())
        + list(model.rel_k_proj.parameters())
        + list(model.rel_v_proj.parameters())
        + list(model.rel_bias.parameters())
        + list(model.norm_gat.parameters())
        + list(model.graph_delta_mlp.parameters())
        + list(model.evidence_gate.parameters())
    )
    optimizer = AdamW([
        {"params": vis_params, "lr": 1e-5, "weight_decay": 1e-4},
        {"params": graph_params, "lr": 1.5e-4, "weight_decay": 1e-4},
    ])
    pos_weight = torch.tensor([3.0], device=device)

    tr_order = sorted(c for c in train_cids if c in clip_cache and len(clip_cache[c]["pos_indices"]) > 0)
    va_order = sorted(c for c in val_cids if c in clip_cache)
    best_val_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _epoch in range(1, epochs + 1):
        model.train()
        np.random.shuffle(tr_order)
        for cid in tr_order:
            item = clip_cache[cid]
            optimizer.zero_grad()
            logits, _, lambda_i, _ = model(
                item["h_t"].to(device),
                item["adj"].to(device),
                item["rel_adj"].to(device),
                item["deg"].to(device),
                item["vf_t"].to(device),
                item["vp_t"].to(device),
            )

            cand_idx = item["cand_indices"]
            pos_idx = item["pos_indices"]
            hn_idx = item["hn_indices"]
            neg_idx = item["neg_indices"]

            loss_listmle = listmle_topk_loss(logits, pos_idx, cand_idx, top_k=5, temp=0.5)
            loss_hn = torch.tensor(0.0, device=device)
            if hn_idx and pos_idx:
                p_s = logits[pos_idx].unsqueeze(1)
                hn_s = logits[hn_idx].unsqueeze(0)
                loss_hn = torch.relu(0.8 - (p_s - hn_s)).mean()

            y_true = [1.0] * len(pos_idx) + [0.0] * len(neg_idx)
            preds = torch.cat([logits[pos_idx], logits[neg_idx]])
            targets = torch.tensor(y_true, dtype=torch.float32, device=device)
            bce_loss = F.binary_cross_entropy_with_logits(preds, targets, pos_weight=pos_weight)
            gate_reg = 0.05 * torch.mean(lambda_i ** 2)
            total_loss = 0.5 * loss_listmle + 0.5 * bce_loss + 0.6 * loss_hn + gate_reg
            total_loss.backward()
            optimizer.step()

        model.eval()
        val_ndcg, val_p5, val_auc = [], [], []
        with torch.no_grad():
            for cid in va_order:
                item = clip_cache[cid]
                logits, _, _, _ = model(
                    item["h_t"].to(device),
                    item["adj"].to(device),
                    item["rel_adj"].to(device),
                    item["deg"].to(device),
                    item["vf_t"].to(device),
                    item["vp_t"].to(device),
                )
                scores_np = logits.cpu().numpy()
                f_scores = {fid: float(scores_np[idx]) for fid, idx in zip(item["cand_fids"], item["cand_indices"])}
                ranked = sorted(item["cand_fids"], key=lambda fid: (-f_scores[fid], fid))
                m = compute_ranking_metrics(ranked, item["pos_set"], item["cand_fids"], top_k_list=[5])
                val_ndcg.append(m["nDCG@5"])
                val_p5.append(m["P@5"])
                auc = compute_hard_negative_auc(f_scores, item["pos_set"], item["hn_set"])
                if auc is not None:
                    val_auc.append(auc)

        comp = (
            0.50 * (float(np.mean(val_ndcg)) if val_ndcg else 0.0)
            + 0.25 * (float(np.mean(val_p5)) if val_p5 else 0.0)
            + 0.25 * (float(np.mean(val_auc)) if val_auc else 0.5)
        )
        if comp > best_val_score:
            best_val_score = comp
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return best_state, float(best_val_score)


def extract_pairs_from_scored_clips(scored_clips: List[Dict[str, Any]]):
    D_list, G_list, w_macro_list, g_list = [], [], [], []
    elig = 0
    for c in scored_clips:
        rel = c["gains"]
        pos = np.where(rel > 0)[0]
        neg = np.where(rel <= 0)[0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        elig += 1
        D_mat = (c["v"][pos, None] - c["v"][None, neg]).ravel()
        G_mat = (c["b"][pos, None] - c["b"][None, neg]).ravel()
        n_p = len(D_mat)
        D_list.append(D_mat)
        G_list.append(G_mat)
        w_macro_list.append(np.full(n_p, 1.0 / n_p, dtype=np.float64))
        g_list.extend([c["pv_id"]] * n_p)
    D = np.concatenate(D_list)
    G = np.concatenate(G_list)
    w_macro = np.concatenate(w_macro_list) / float(elig)
    return D, G, w_macro, np.array(g_list), elig


def evaluate_models_on_hanoi(
    cross_state: Dict[str, torch.Tensor],
    vcgat_state: Dict[str, torch.Tensor],
    val_cids: List[str],
    val_cid2pv: Dict[str, str],
    tv_cache: Dict[str, Dict[str, Any]],
    test_cache: Dict[str, Dict[str, Any]],
    hn_cids: List[str],
    hn_meta: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    cross_model = CrossAttentionRankerModel(d_model=768, num_heads=4, hidden_dim=256, dropout=0.1).to(device)
    cross_model.load_state_dict({k: v.to(device) for k, v in cross_state.items()})
    cross_model.eval()

    vcgat_model = DecoupledEvidenceCalibratedVCGATv2(
        d_model=768, num_heads=4, hidden_dim=256, delta_bound=0.8, degree_damping=0.4, dropout=0.1
    ).to(device)
    vcgat_model.load_state_dict({k: v.to(device) for k, v in vcgat_state.items()})
    vcgat_model.eval()

    ca_nd5, ca_seen, ca_unseen, ca_p5, ca_r5, ca_auc = [], [], [], [], [], []
    t0_nd5, t0_seen, t0_unseen, t0_p5, t0_r5, t0_auc = [], [], [], [], [], []
    t04_nd5, t04_seen, t04_unseen, t04_p5, t04_r5, t04_auc = [], [], [], [], [], []
    pvs: List[str] = []
    seen_flags: List[str] = []
    test_scored: List[Dict[str, Any]] = []
    val_scored: List[Dict[str, Any]] = []

    with torch.no_grad():
        for cid in sorted(val_cids):
            item = tv_cache.get(cid)
            if item is None:
                continue
            _, s_vis, lam, delta = vcgat_model(
                item["h_t"].to(device),
                item["adj"].to(device),
                item["rel_adj"].to(device),
                item["deg"].to(device),
                item["vf_t"].to(device),
                item["vp_t"].to(device),
            )
            idx = item["cand_indices"]
            v_np = s_vis.cpu().numpy()[idx].astype(np.float64)
            b_np = (lam * delta).cpu().numpy()[idx].astype(np.float64)
            val_scored.append({"pv_id": val_cid2pv[cid], "gains": item["gains"], "v": v_np, "b": b_np})

        for cid in sorted(hn_cids):
            item = test_cache[cid]
            is_seen = item["is_seen"]
            pv_id = hn_meta[cid]["source_video_id"]
            ca_scores = cross_model(item["vf_t"].to(device), item["t_cand"].to(device)).cpu().numpy().astype(np.float64)
            _, s_vis, lam, delta = vcgat_model(
                item["h_t"].to(device),
                item["adj"].to(device),
                item["rel_adj"].to(device),
                item["deg"].to(device),
                item["vf_t"].to(device),
                item["vp_t"].to(device),
            )
            idx = item["cand_indices"]
            v_np = s_vis.cpu().numpy()[idx].astype(np.float64)
            b_np = (lam * delta).cpu().numpy()[idx].astype(np.float64)
            s_t04 = v_np + 0.40 * b_np

            test_scored.append({"pv_id": pv_id, "gains": item["gains"], "v": v_np, "b": b_np})
            pvs.append(pv_id)
            seen_flags.append("seen" if is_seen else "unseen")

            cand_fids = item["cand_fids"]
            gains = item["gains"]
            labels = item["labels"]
            for arr, n_l, s_l, u_l, p_l, r_l, a_l in [
                (ca_scores, ca_nd5, ca_seen, ca_unseen, ca_p5, ca_r5, ca_auc),
                (v_np, t0_nd5, t0_seen, t0_unseen, t0_p5, t0_r5, t0_auc),
                (s_t04, t04_nd5, t04_seen, t04_unseen, t04_p5, t04_r5, t04_auc),
            ]:
                n5 = ndcg_at_k(cand_fids, arr, gains, 5)
                pk, rk = precision_recall_at_k(cand_fids, arr, gains, 5)
                n_l.append(n5)
                p_l.append(pk)
                r_l.append(rk)
                (s_l if is_seen else u_l).append(n5)
                auc = ta_hard_negative_auc(arr, gains, labels)
                if auc is not None:
                    a_l.append(auc)

    boot_same = paired_cluster_bootstrap(t04_nd5, t0_nd5, pvs)
    boot_vs_ca = paired_cluster_bootstrap(t04_nd5, ca_nd5, pvs)
    seen_mask = np.array([s == "seen" for s in seen_flags])
    boot_seen = paired_cluster_bootstrap(np.array(t04_nd5)[seen_mask], np.array(t0_nd5)[seen_mask], np.array(pvs)[seen_mask])
    boot_unseen = paired_cluster_bootstrap(np.array(t04_nd5)[~seen_mask], np.array(t0_nd5)[~seen_mask], np.array(pvs)[~seen_mask])

    # Theory A small-t sensitivity (fitted strictly on split's Val)
    D_val, G_val, w_val, g_val, _ = extract_pairs_from_scored_clips(val_scored)
    D_te, G_te, w_te, _, _ = extract_pairs_from_scored_clips(test_scored)
    h_opt, _ = select_bandwidth_grouped_cv(D_val, G_val, w_val, g_val)
    beta_val, f0_val, _ = estimate_boundary_beta(D_val, G_val, w_val, h_opt)
    global_EG_val = float(np.sum(w_val * G_val))

    phi0_te = (D_te > 0).astype(np.float64) + 0.5 * (D_te == 0).astype(np.float64)
    errs_bound, errs_glob = [], []
    for t in (0.01, 0.025, 0.05, 0.10):
        phit = (D_te + t * G_te > 0).astype(np.float64) + 0.5 * (D_te + t * G_te == 0).astype(np.float64)
        obs = float(np.sum(w_te * (phit - phi0_te)))
        errs_bound.append(abs(obs - t * beta_val))
        errs_glob.append(abs(obs - t * global_EG_val * f0_val))

    elig_mask = [i for i, c in enumerate(test_scored) if np.sum(c["gains"] > 0) > 0]
    return {
        "cross_attn": {
            "ndcg5": float(np.mean(ca_nd5)),
            "p5": float(np.mean(ca_p5)),
            "r5_all": float(np.mean(ca_r5)),
            "r5_elig": float(np.mean([ca_r5[i] for i in elig_mask])),
            "hard_neg_auc": float(np.mean(ca_auc)),
            "seen_ndcg5": float(np.mean(ca_seen)),
            "unseen_ndcg5": float(np.mean(ca_unseen)),
        },
        "vcgat_t0": {
            "ndcg5": float(np.mean(t0_nd5)),
            "p5": float(np.mean(t0_p5)),
            "r5_all": float(np.mean(t0_r5)),
            "r5_elig": float(np.mean([t0_r5[i] for i in elig_mask])),
            "hard_neg_auc": float(np.mean(t0_auc)),
            "seen_ndcg5": float(np.mean(t0_seen)),
            "unseen_ndcg5": float(np.mean(t0_unseen)),
        },
        "vcgat_t040": {
            "ndcg5": float(np.mean(t04_nd5)),
            "p5": float(np.mean(t04_p5)),
            "r5_all": float(np.mean(t04_r5)),
            "r5_elig": float(np.mean([t04_r5[i] for i in elig_mask])),
            "hard_neg_auc": float(np.mean(t04_auc)),
            "seen_ndcg5": float(np.mean(t04_seen)),
            "unseen_ndcg5": float(np.mean(t04_unseen)),
        },
        "same_ckpt_delta_ndcg5": {
            "raw_diff": float(np.mean(t04_nd5) - np.mean(t0_nd5)),
            "boot_diff": boot_same["diff_mean"],
            "ci_low": boot_same["ci_low"],
            "ci_high": boot_same["ci_high"],
            "p_raw": boot_same["p_raw"],
            "seen_raw_diff": float(np.mean(t04_seen) - np.mean(t0_seen)),
            "seen_p_raw": boot_seen["p_raw"],
            "unseen_raw_diff": float(np.mean(t04_unseen) - np.mean(t0_unseen)),
            "unseen_p_raw": boot_unseen["p_raw"],
        },
        "vs_cross_attn_delta_ndcg5": {
            "raw_diff": float(np.mean(t04_nd5) - np.mean(ca_nd5)),
            "ci_low": boot_vs_ca["ci_low"],
            "ci_high": boot_vs_ca["ci_high"],
            "p_raw": boot_vs_ca["p_raw"],
        },
        "theory_a_sensitivity": {
            "h_opt_val": h_opt,
            "beta_val": beta_val,
            "local_mae_boundary": float(np.mean(errs_bound)),
            "local_mae_global_EG": float(np.mean(errs_glob)),
        },
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    LOGGER.info(f"Running PV-disjoint Train/Val verification on device={device}")

    facts = load_normalized_facts()
    tr_raw, _ = load_gold_data("train")
    va_raw, _ = load_gold_data("val")
    test_clips, _ = load_gold_data("test")

    all_tv_clips: Dict[str, List[Dict[str, Any]]] = {}
    all_tv_clips.update(tr_raw)
    all_tv_clips.update(va_raw)

    tv_manifest = json.load(open(REPO_ROOT / "scene_conditioned_gold/outputs/train_val_clips_manifest.json", encoding="utf-8"))
    cid2meta = {x["clip_id"]: x for x in tv_manifest}
    hn_manifest = [json.loads(l) for l in open(REPO_ROOT / "experiments/phase1/config/hanoi_manifest.jsonl", encoding="utf-8")]
    hn_cids = [x["clip_id"] for x in hn_manifest]
    hn_meta = {x["clip_id"]: x for x in hn_manifest}
    hanoi_test_pvs = {x["source_video_id"] for x in hn_manifest}

    pv_info = build_pv_groups(all_tv_clips, cid2meta)
    all_tv_pvs = set(pv_info.keys())

    assert len(all_tv_clips) == 286, f"Expected 286 TV clips, got {len(all_tv_clips)}"
    assert len(all_tv_pvs) == 197, f"Expected 197 TV PVs, got {len(all_tv_pvs)}"
    assert len(hn_cids) == 500, f"Expected 500 Hanoi test clips, got {len(hn_cids)}"
    assert len(hanoi_test_pvs) == 60, f"Expected 60 Hanoi test PVs, got {len(hanoi_test_pvs)}"
    assert len(all_tv_pvs & hanoi_test_pvs) == 0, "Train/Val vs Test PV overlap must be 0!"

    all_contrastive = load_contrastive_pairs("train_val")

    fc = BenchmarkFeatureCache(device=device)
    fc.extract_fact_embeddings(facts)
    fc.extract_video_features([])
    rel_subgraphs = torch.load(fc.cache_dir / "landmark_subgraphs_rel.pt", weights_only=False)

    LOGGER.info("Precomputing dynamic clip graphs once for 286 train/val + 500 Hanoi-500 test clips...")
    tv_cache = precompute_clip_cache(all_tv_clips, rel_subgraphs, fc)
    hanoi_test_subset = {cid: test_clips[cid] for cid in hn_cids}
    test_cache = precompute_clip_cache(hanoi_test_subset, rel_subgraphs, fc)

    splits_spec: List[Tuple[str, int, List[str], List[str], int]] = []
    # 0. Apples-to-apples retrain on the original 194/92 split (89 overlapping PVs)
    orig_tr_cids = sorted(tr_raw.keys())
    orig_va_cids = sorted(va_raw.keys())
    orig_overlap = len({cid2meta[c]["source_video_id"] for c in orig_tr_cids} & {cid2meta[c]["source_video_id"] for c in orig_va_cids})
    assert orig_overlap == 89, f"Expected 89 shared Tr-Val PVs, got {orig_overlap}"
    splits_spec.append(("original_split_retrain", 42, orig_tr_cids, orig_va_cids, orig_overlap))

    # 1..5. 5-fold strictly PV-disjoint CV (0 shared PVs)
    for f_idx, (tr_pvs, va_pvs) in enumerate(make_stratified_pv_folds(pv_info, n_folds=5, seed=42)):
        assert len(tr_pvs & va_pvs) == 0
        tr_c = sorted(cid for cid in all_tv_clips if cid2meta[cid]["source_video_id"] in tr_pvs)
        va_c = sorted(cid for cid in all_tv_clips if cid2meta[cid]["source_video_id"] in va_pvs)
        splits_spec.append((f"kfold_{f_idx}", 42 + f_idx, tr_c, va_c, 0))

    # 6. Matched-ratio (~68/32) strictly PV-disjoint split (0 shared PVs)
    mr_tr_pvs, mr_va_pvs = make_matched_ratio_pv_split(pv_info, val_ratio=92.0 / 286.0, seed=42)
    assert len(mr_tr_pvs & mr_va_pvs) == 0
    mr_tr_c = sorted(cid for cid in all_tv_clips if cid2meta[cid]["source_video_id"] in mr_tr_pvs)
    mr_va_c = sorted(cid for cid in all_tv_clips if cid2meta[cid]["source_video_id"] in mr_va_pvs)
    splits_spec.append(("matched_ratio_68_32", 142, mr_tr_c, mr_va_c, 0))

    results_list = []
    csv_rows = []
    for name, seed, tr_cids, va_cids, expected_overlap in splits_spec:
        tr_pvs = {cid2meta[c]["source_video_id"] for c in tr_cids}
        va_pvs = {cid2meta[c]["source_video_id"] for c in va_cids}
        assert len(tr_pvs & va_pvs) == expected_overlap
        assert len((tr_pvs | va_pvs) & hanoi_test_pvs) == 0

        tr_lms = {all_tv_clips[c][0].get("landmark_id") for c in tr_cids}
        va_lms = {all_tv_clips[c][0].get("landmark_id") for c in va_cids}
        assert len(tr_lms) == 7, f"{name}: All 7 landmarks must be in train, got {tr_lms}"

        va_cid_set = set(va_cids)
        va_cid2pv = {cid: cid2meta[cid]["source_video_id"] for cid in va_cids}
        va_cont = [
            p for p in all_contrastive
            if _pair_clip_ids(p)[0] in va_cid_set and _pair_clip_ids(p)[1] in va_cid_set
        ]

        set_seed(seed)
        ca_state, ca_val = train_cross_attention_clean(tr_cids, va_cids, tv_cache, va_cont, fc, device)
        vcgat_state, vcgat_val = train_vcgat_clean(tr_cids, va_cids, tv_cache, ca_state, device)

        eval_res = evaluate_models_on_hanoi(
            ca_state, vcgat_state, va_cids, va_cid2pv, tv_cache, test_cache, hn_cids, hn_meta, device
        )

        rec = {
            "split_name": name,
            "seed": seed,
            "train_clips": len(tr_cids),
            "val_clips": len(va_cids),
            "train_pvs": len(tr_pvs),
            "val_pvs": len(va_pvs),
            "train_val_pv_overlap": len(tr_pvs & va_pvs),
            "test_pv_overlap": 0,
            "train_landmarks": len(tr_lms),
            "val_landmarks": len(va_lms),
            "val_best_cross_attn_score": ca_val,
            "val_best_vcgat_score": vcgat_val,
            **eval_res,
        }
        results_list.append(rec)

        csv_rows.append({
            "split_name": name,
            "train_clips": len(tr_cids),
            "val_clips": len(va_cids),
            "train_pvs": len(tr_pvs),
            "val_pvs": len(va_pvs),
            "train_val_pv_overlap": len(tr_pvs & va_pvs),
            "ca_ndcg5": round(eval_res["cross_attn"]["ndcg5"], 5),
            "vcgat_t0_ndcg5": round(eval_res["vcgat_t0"]["ndcg5"], 5),
            "vcgat_t040_ndcg5": round(eval_res["vcgat_t040"]["ndcg5"], 5),
            "same_ckpt_delta_ndcg5": round(eval_res["same_ckpt_delta_ndcg5"]["raw_diff"], 5),
            "same_ckpt_p_raw": round(eval_res["same_ckpt_delta_ndcg5"]["p_raw"], 5),
            "vs_ca_delta_ndcg5": round(eval_res["vs_cross_attn_delta_ndcg5"]["raw_diff"], 5),
            "vs_ca_p_raw": round(eval_res["vs_cross_attn_delta_ndcg5"]["p_raw"], 5),
            "seen_t0_ndcg5": round(eval_res["vcgat_t0"]["seen_ndcg5"], 5),
            "seen_t040_ndcg5": round(eval_res["vcgat_t040"]["seen_ndcg5"], 5),
            "seen_delta": round(eval_res["same_ckpt_delta_ndcg5"]["seen_raw_diff"], 5),
            "unseen_t0_ndcg5": round(eval_res["vcgat_t0"]["unseen_ndcg5"], 5),
            "unseen_t040_ndcg5": round(eval_res["vcgat_t040"]["unseen_ndcg5"], 5),
            "unseen_delta": round(eval_res["same_ckpt_delta_ndcg5"]["unseen_raw_diff"], 5),
            "p5": round(eval_res["vcgat_t040"]["p5"], 5),
            "r5_all": round(eval_res["vcgat_t040"]["r5_all"], 5),
            "r5_elig": round(eval_res["vcgat_t040"]["r5_elig"], 5),
            "hard_neg_auc": round(eval_res["vcgat_t040"]["hard_neg_auc"], 5),
            "h_opt_val": eval_res["theory_a_sensitivity"]["h_opt_val"],
            "beta_val": round(eval_res["theory_a_sensitivity"]["beta_val"], 5),
            "local_mae_boundary": round(eval_res["theory_a_sensitivity"]["local_mae_boundary"], 5),
            "local_mae_global_EG": round(eval_res["theory_a_sensitivity"]["local_mae_global_EG"], 5),
        })
        LOGGER.info(
            f"[{name}] tr={len(tr_cids)} ({len(tr_pvs)} PV) / va={len(va_cids)} ({len(va_pvs)} PV) "
            f"[ov={len(tr_pvs & va_pvs)}] | CA={eval_res['cross_attn']['ndcg5']:.4f} | "
            f"VC-GAT t=0={eval_res['vcgat_t0']['ndcg5']:.4f} -> t=0.40={eval_res['vcgat_t040']['ndcg5']:.4f} "
            f"(d_same={eval_res['same_ckpt_delta_ndcg5']['raw_diff']:+.4f}, p={eval_res['same_ckpt_delta_ndcg5']['p_raw']:.4f}; "
            f"d_vs_CA={eval_res['vs_cross_attn_delta_ndcg5']['raw_diff']:+.4f})"
        )

    kfold_recs = [r for r in results_list if r["split_name"].startswith("kfold_")]
    kfold_agg = {
        "n_folds": len(kfold_recs),
        "ca_ndcg5_mean": float(np.mean([r["cross_attn"]["ndcg5"] for r in kfold_recs])),
        "ca_ndcg5_std": float(np.std([r["cross_attn"]["ndcg5"] for r in kfold_recs], ddof=1)),
        "vcgat_t0_ndcg5_mean": float(np.mean([r["vcgat_t0"]["ndcg5"] for r in kfold_recs])),
        "vcgat_t0_ndcg5_std": float(np.std([r["vcgat_t0"]["ndcg5"] for r in kfold_recs], ddof=1)),
        "vcgat_t040_ndcg5_mean": float(np.mean([r["vcgat_t040"]["ndcg5"] for r in kfold_recs])),
        "vcgat_t040_ndcg5_std": float(np.std([r["vcgat_t040"]["ndcg5"] for r in kfold_recs], ddof=1)),
        "same_ckpt_delta_mean": float(np.mean([r["same_ckpt_delta_ndcg5"]["raw_diff"] for r in kfold_recs])),
        "same_ckpt_delta_std": float(np.std([r["same_ckpt_delta_ndcg5"]["raw_diff"] for r in kfold_recs], ddof=1)),
        "same_ckpt_delta_min": float(np.min([r["same_ckpt_delta_ndcg5"]["raw_diff"] for r in kfold_recs])),
        "same_ckpt_delta_max": float(np.max([r["same_ckpt_delta_ndcg5"]["raw_diff"] for r in kfold_recs])),
        "vs_ca_delta_mean": float(np.mean([r["vs_cross_attn_delta_ndcg5"]["raw_diff"] for r in kfold_recs])),
        "vs_ca_delta_std": float(np.std([r["vs_cross_attn_delta_ndcg5"]["raw_diff"] for r in kfold_recs], ddof=1)),
        "seen_delta_mean": float(np.mean([r["same_ckpt_delta_ndcg5"]["seen_raw_diff"] for r in kfold_recs])),
        "unseen_delta_mean": float(np.mean([r["same_ckpt_delta_ndcg5"]["unseen_raw_diff"] for r in kfold_recs])),
        "local_mae_boundary_mean": float(np.mean([r["theory_a_sensitivity"]["local_mae_boundary"] for r in kfold_recs])),
        "local_mae_global_EG_mean": float(np.mean([r["theory_a_sensitivity"]["local_mae_global_EG"] for r in kfold_recs])),
    }

    payload = {
        "protocol": "Apples-to-apples original vs parent-video-disjoint Train/Val retraining verification (0 Tr/Val-Test PV overlap)",
        "total_tv_clips": len(all_tv_clips),
        "total_tv_parent_videos": len(all_tv_pvs),
        "hanoi_test_clips": len(hn_cids),
        "hanoi_test_parent_videos": len(hanoi_test_pvs),
        "kfold_summary": kfold_agg,
        "runs": results_list,
    }
    with open(RESULTS_DIR / "pv_disjoint_retrain_verification.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    pd.DataFrame(csv_rows).to_csv(RESULTS_DIR / "pv_disjoint_retrain_verification.csv", index=False)

    LOGGER.info("=" * 72)
    LOGGER.info(
        f"5-FOLD PV-DISJOINT MEAN+-SD: CA={kfold_agg['ca_ndcg5_mean']:.4f}+-{kfold_agg['ca_ndcg5_std']:.4f} | "
        f"VC-GAT t=0={kfold_agg['vcgat_t0_ndcg5_mean']:.4f}+-{kfold_agg['vcgat_t0_ndcg5_std']:.4f} | "
        f"VC-GAT t=0.40={kfold_agg['vcgat_t040_ndcg5_mean']:.4f}+-{kfold_agg['vcgat_t040_ndcg5_std']:.4f} | "
        f"d_same={kfold_agg['same_ckpt_delta_mean']:+.4f}+-{kfold_agg['same_ckpt_delta_std']:.4f} | "
        f"d_vs_CA={kfold_agg['vs_ca_delta_mean']:+.4f}+-{kfold_agg['vs_ca_delta_std']:.4f}"
    )
    LOGGER.info("=" * 72)


if __name__ == "__main__":
    main()
