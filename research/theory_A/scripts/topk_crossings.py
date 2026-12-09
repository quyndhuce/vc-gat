#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A3: Exact Top-K crossing decomposition on affine trajectories s_i(t) = v_i + t*b_i."""

from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from .ranking_metrics import dcg_at_k, deterministic_rank, ndcg_at_k


def _dcg_weights(n: int, k: int) -> np.ndarray:
    w = np.zeros(n, dtype=np.float64)
    for r in range(min(n, k)):
        w[r] = 1.0 / np.log2(r + 2.0)  # 1-indexed r+1 -> r+2
    return w


def exact_topk_crossing_decomposition(
    fact_ids: Sequence[str],
    v: np.ndarray,
    b: np.ndarray,
    gains: np.ndarray,
    k: int = 5,
    t_max: float = 0.40,
    tol: float = 1e-11,
) -> Dict[str, Any]:
    """
    Finds all crossing times in (0, t_max] where two or more candidates intersect.
    Handles simultaneous crossings and permanent ties via exact block-level DCG
    difference before vs after each distinct event time t_e, guaranteeing:
      sum(delta_ndcg_events) == ndcg_at_k(t_max) - ndcg_at_k(0)
    up to floating-point precision.
    """
    n = len(fact_ids)
    n_pos = int(np.sum(gains > 0))
    if n == 0 or n_pos == 0:
        return {
            "ndcg_0": 0.0,
            "ndcg_tmax": 0.0,
            "obs_delta_ndcg": 0.0,
            "sum_event_delta_ndcg": 0.0,
            "decomp_err": 0.0,
            "n_events_total": 0,
            "n_events_topk": 0,
            "beneficial_sum": 0.0,
            "harmful_sum": 0.0,
            "beneficial_topk_replacements": 0,
            "harmful_topk_replacements": 0,
            "internal_reordering_sum": 0.0,
            "boundary_replacement_sum": 0.0,
            "delta_recall_at_k": 0.0,
            "events": [],
        }

    ideal_gains = sorted([float(g) for g in gains if g > 0], reverse=True)
    idcg = dcg_at_k(ideal_gains, k)
    ndcg_0 = ndcg_at_k(fact_ids, v, gains, k)
    ndcg_tmax = ndcg_at_k(fact_ids, v + t_max * b, gains, k)

    # Collect all pairwise crossing times in (0, t_max]
    raw_times: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            db = float(b[i] - b[j])
            dv = float(v[i] - v[j])
            if abs(db) > 1e-14:
                t_ij = -dv / db
                if tol < t_ij <= t_max + tol:
                    raw_times.append(min(float(t_ij), float(t_max)))

    # Cluster nearly simultaneous event times
    raw_times.sort()
    event_times: List[float] = []
    for t_val in raw_times:
        if not event_times or abs(t_val - event_times[-1]) > 1e-9:
            event_times.append(t_val)

    # Evaluate ranking right before and right after each event time
    eval_points = [0.0]
    for idx_e, te in enumerate(event_times):
        t_prev = eval_points[-1]
        t_next = event_times[idx_e + 1] if idx_e + 1 < len(event_times) else t_max
        t_after = min(t_max, 0.5 * (te + t_next)) if te < t_max else t_max
        # Ensure strictly between te and t_next when possible
        if te < t_max and t_after <= te:
            t_after = t_max
        eval_points.append(t_after)

    # Deduplicate while preserving t_max as final endpoint
    orders: List[List[int]] = [deterministic_rank(fact_ids, v)]
    events_out: List[Dict[str, Any]] = []
    ben_sum, harm_sum = 0.0, 0.0
    internal_sum, boundary_sum = 0.0, 0.0
    ben_repl, harm_repl = 0, 0
    n_events_topk = 0

    for idx_e, te in enumerate(event_times):
        t_next = event_times[idx_e + 1] if idx_e + 1 < len(event_times) else t_max
        t_probe = t_max if abs(te - t_max) <= 1e-9 else 0.5 * (te + t_next)
        ord_prev = orders[-1]
        ord_curr = deterministic_rank(fact_ids, v + t_probe * b)

        if ord_prev != ord_curr:
            dcg_prev = dcg_at_k([float(gains[i]) for i in ord_prev], k) / idcg
            dcg_curr = dcg_at_k([float(gains[i]) for i in ord_curr], k) / idcg
            delta_e = float(dcg_curr - dcg_prev)

            top_prev = set(ord_prev[:k])
            top_curr = set(ord_curr[:k])
            touches_topk = (ord_prev[:k] != ord_curr[:k])
            if touches_topk:
                n_events_topk += 1
                if delta_e > 1e-12:
                    ben_sum += delta_e
                elif delta_e < -1e-12:
                    harm_sum += abs(delta_e)

                if top_prev == top_curr:
                    internal_sum += delta_e
                else:
                    boundary_sum += delta_e
                    added_pos = sum(1 for i in (top_curr - top_prev) if gains[i] > 0)
                    removed_pos = sum(1 for i in (top_prev - top_curr) if gains[i] > 0)
                    if added_pos > removed_pos:
                        ben_repl += 1
                    elif removed_pos > added_pos:
                        harm_repl += 1

            events_out.append({
                "t_event": float(te),
                "delta_ndcg": delta_e,
                "touches_topk": touches_topk,
                "is_boundary_replacement": top_prev != top_curr,
            })
        orders.append(ord_curr)

    # Also ensure final endpoint t_max matches (in case an exact tie occurs right at t_max)
    ord_final = deterministic_rank(fact_ids, v + t_max * b)
    if orders[-1] != ord_final:
        dcg_prev = dcg_at_k([float(gains[i]) for i in orders[-1]], k) / idcg
        dcg_curr = dcg_at_k([float(gains[i]) for i in ord_final], k) / idcg
        delta_e = float(dcg_curr - dcg_prev)
        top_prev, top_curr = set(orders[-1][:k]), set(ord_final[:k])
        touches_topk = orders[-1][:k] != ord_final[:k]
        if touches_topk:
            n_events_topk += 1
            if delta_e > 1e-12:
                ben_sum += delta_e
            elif delta_e < -1e-12:
                harm_sum += abs(delta_e)
            if top_prev == top_curr:
                internal_sum += delta_e
            else:
                boundary_sum += delta_e
        events_out.append({"t_event": float(t_max), "delta_ndcg": delta_e, "touches_topk": touches_topk, "is_boundary_replacement": top_prev != top_curr})

    sum_delta = float(sum(e["delta_ndcg"] for e in events_out))
    obs_delta = float(ndcg_tmax - ndcg_0)

    top0 = set(orders[0][:k])
    topT = set(ord_final[:k])
    rec_0 = sum(1 for i in top0 if gains[i] > 0) / float(n_pos)
    rec_T = sum(1 for i in topT if gains[i] > 0) / float(n_pos)

    return {
        "ndcg_0": float(ndcg_0),
        "ndcg_tmax": float(ndcg_tmax),
        "obs_delta_ndcg": obs_delta,
        "sum_event_delta_ndcg": sum_delta,
        "decomp_err": abs(obs_delta - sum_delta),
        "n_events_total": len(events_out),
        "n_events_topk": n_events_topk,
        "beneficial_sum": ben_sum,
        "harmful_sum": harm_sum,
        "beneficial_topk_replacements": ben_repl,
        "harmful_topk_replacements": harm_repl,
        "internal_reordering_sum": internal_sum,
        "boundary_replacement_sum": boundary_sum,
        "delta_recall_at_k": float(rec_T - rec_0),
        "events": events_out,
    }

