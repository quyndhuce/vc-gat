#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A3: Exact Top-K crossing decomposition on affine trajectories s_i(t) = v_i + t*b_i."""

from typing import Any, Dict, List, Sequence
import numpy as np
from .ranking_metrics import dcg_at_k, deterministic_rank, ndcg_at_k


def _dcg_weights(n: int, k: int) -> np.ndarray:
    w = np.zeros(n, dtype=np.float64)
    for r in range(min(n, k)):
        w[r] = 1.0 / np.log2(r + 2.0)  # 1-indexed r+1 -> r+2
    return w


def _record_transition(
    ord_prev: Sequence[int],
    ord_curr: Sequence[int],
    t_event: float,
    stage: str,
    gains: np.ndarray,
    k: int,
    idcg: float,
    stats: Dict[str, Any],
    events_out: List[Dict[str, Any]],
) -> None:
    """Record one permutation transition and update decomposition accumulators."""
    if list(ord_prev) == list(ord_curr):
        return
    dcg_prev = dcg_at_k([float(gains[i]) for i in ord_prev], k) / idcg
    dcg_curr = dcg_at_k([float(gains[i]) for i in ord_curr], k) / idcg
    delta_e = float(dcg_curr - dcg_prev)

    top_prev = set(ord_prev[:k])
    top_curr = set(ord_curr[:k])
    touches_topk = list(ord_prev[:k]) != list(ord_curr[:k])
    is_boundary = top_prev != top_curr

    if touches_topk:
        stats["n_events_topk"] += 1
        if delta_e > 1e-12:
            stats["beneficial_sum"] += delta_e
        elif delta_e < -1e-12:
            stats["harmful_sum"] += abs(delta_e)

        if not is_boundary:
            stats["internal_reordering_sum"] += delta_e
        else:
            stats["boundary_replacement_sum"] += delta_e
            added_pos = sum(1 for i in (top_curr - top_prev) if gains[i] > 0)
            removed_pos = sum(1 for i in (top_prev - top_curr) if gains[i] > 0)
            if added_pos > removed_pos:
                stats["beneficial_topk_replacements"] += 1
            elif removed_pos > added_pos:
                stats["harmful_topk_replacements"] += 1

    events_out.append({
        "t_event": float(t_event),
        "stage": stage,
        "delta_ndcg": delta_e,
        "touches_topk": touches_topk,
        "is_boundary_replacement": is_boundary,
    })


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
    Decomposes nDCG@K(t_max) - nDCG@K(0) along affine score paths s_i(t) = v_i + t*b_i
    with deterministic lexicographic fact_id tie-breaking via exact three-stage telescoping:
      1. 0 -> 0^+        (exact visual ties D_ij = 0 with G_ij != 0 overriding ID order)
      2. u_m^- -> u_m^+  (distinct strictly interior crossing times 0 < u_m < t_max)
      3. t_max^- -> t_max (exact endpoint ties resolved by lexicographic fact_id order at t_max)
    Guarantees sum(delta_ndcg_events) == ndcg_at_k(t_max) - ndcg_at_k(0) to float precision.
    """
    n = len(fact_ids)
    n_pos = int(np.sum(gains > 0))
    if n == 0 or n_pos == 0 or t_max <= 0.0:
        nd0 = ndcg_at_k(fact_ids, v, gains, k) if (n > 0 and n_pos > 0) else 0.0
        return {
            "ndcg_0": float(nd0),
            "ndcg_tmax": float(nd0),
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
            "delta_zero_plus": 0.0,
            "delta_interior": 0.0,
            "delta_endpoint": 0.0,
            "events": [],
        }

    ideal_gains = sorted([float(g) for g in gains if g > 0], reverse=True)
    idcg = dcg_at_k(ideal_gains, k)
    ndcg_0 = ndcg_at_k(fact_ids, v, gains, k)
    ndcg_tmax = ndcg_at_k(fact_ids, v + t_max * b, gains, k)

    # Collect strictly interior crossing times in (tol, t_max - tol)
    raw_interior: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            db = float(b[i] - b[j])
            dv = float(v[i] - v[j])
            if abs(db) > 1e-14:
                t_ij = -dv / db
                if tol < t_ij < t_max - tol:
                    raw_interior.append(float(t_ij))

    raw_interior.sort()
    interior_times: List[float] = []
    for t_val in raw_interior:
        if not interior_times or abs(t_val - interior_times[-1]) > 1e-9:
            interior_times.append(t_val)

    events_out: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "n_events_topk": 0,
        "beneficial_sum": 0.0,
        "harmful_sum": 0.0,
        "beneficial_topk_replacements": 0,
        "harmful_topk_replacements": 0,
        "internal_reordering_sum": 0.0,
        "boundary_replacement_sum": 0.0,
    }

    ord_0 = deterministic_rank(fact_ids, v)

    # Stage 1: Initial right-limit transition 0 -> 0^+
    t_0plus = 0.5 * interior_times[0] if interior_times else 0.5 * float(t_max)
    ord_0plus = deterministic_rank(fact_ids, v + t_0plus * b)
    _record_transition(ord_0, ord_0plus, 0.0, "zero_plus", gains, k, idcg, stats, events_out)

    # Stage 2: Strictly interior crossing times 0 < u_m < t_max
    ord_prev = ord_0plus
    for idx_e, ue in enumerate(interior_times):
        t_next = interior_times[idx_e + 1] if idx_e + 1 < len(interior_times) else float(t_max)
        t_probe = 0.5 * (ue + t_next)
        ord_curr = deterministic_rank(fact_ids, v + t_probe * b)
        _record_transition(ord_prev, ord_curr, ue, "interior", gains, k, idcg, stats, events_out)
        ord_prev = ord_curr

    # Stage 3: Endpoint transition t_max^- -> t_max (exact identifier tie-breaking at t_max)
    ord_final = deterministic_rank(fact_ids, v + t_max * b)
    _record_transition(ord_prev, ord_final, float(t_max), "endpoint", gains, k, idcg, stats, events_out)

    delta_zero_plus = float(sum(e["delta_ndcg"] for e in events_out if e["stage"] == "zero_plus"))
    delta_interior = float(sum(e["delta_ndcg"] for e in events_out if e["stage"] == "interior"))
    delta_endpoint = float(sum(e["delta_ndcg"] for e in events_out if e["stage"] == "endpoint"))
    sum_delta = float(sum(e["delta_ndcg"] for e in events_out))
    obs_delta = float(ndcg_tmax - ndcg_0)

    top0 = set(ord_0[:k])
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
        "n_events_topk": stats["n_events_topk"],
        "beneficial_sum": stats["beneficial_sum"],
        "harmful_sum": stats["harmful_sum"],
        "beneficial_topk_replacements": stats["beneficial_topk_replacements"],
        "harmful_topk_replacements": stats["harmful_topk_replacements"],
        "internal_reordering_sum": stats["internal_reordering_sum"],
        "boundary_replacement_sum": stats["boundary_replacement_sum"],
        "delta_recall_at_k": float(rec_T - rec_0),
        "delta_zero_plus": delta_zero_plus,
        "delta_interior": delta_interior,
        "delta_endpoint": delta_endpoint,
        "events": events_out,
    }
