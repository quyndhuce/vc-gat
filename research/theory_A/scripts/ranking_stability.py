#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1: Bounded relational ranking stability certificates & radii."""

from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from .ranking_metrics import deterministic_rank


def pairwise_stability_audit(
    v: np.ndarray,
    lam: np.ndarray,
    delta: np.ndarray,
    gains: np.ndarray,
    t: float = 0.40,
    delta_max: float = 0.80,
) -> Dict[str, float]:
    """Compute gate-conditioned certified stability & actual violation rate on pos-neg pairs."""
    pos_idx = np.where(gains > 0)[0]
    neg_idx = np.where(gains <= 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {"n_pairs": 0, "certified_frac": 0.0, "certified_violations": 0, "obs_stable_frac": 0.0}

    D = v[pos_idx, None] - v[None, neg_idx]
    b = lam * delta
    G = b[pos_idx, None] - b[None, neg_idx]
    M_t = D + t * G

    cert_radius = t * delta_max * (lam[pos_idx, None] + lam[None, neg_idx])
    is_certified = np.abs(D) > cert_radius

    # Violation: certified strict sign at t=0 flips or becomes tie/opposite at t
    sign_0 = np.sign(D)
    sign_t = np.sign(M_t)
    violations = int(np.sum(is_certified & (sign_t != sign_0)))
    obs_stable = np.mean((sign_t == sign_0).astype(np.float64))

    return {
        "n_pairs": int(D.size),
        "certified_frac": float(np.mean(is_certified)),
        "certified_violations": violations,
        "obs_stable_frac": float(obs_stable),
    }


def topk_stability_certificate(
    fact_ids: Sequence[str],
    v: np.ndarray,
    lam: np.ndarray,
    delta: np.ndarray,
    k: int = 5,
    t: float = 0.40,
    delta_max: float = 0.80,
) -> Dict[str, Any]:
    """Check worst-case gate-conditioned Top-K set preservation and observed Top-K preservation."""
    if len(fact_ids) <= k:
        return {"certified_topk": True, "observed_topk_preserved": True, "worst_case_radius": float("inf")}

    order_0 = deterministic_rank(fact_ids, v)
    top_idx = np.array(order_0[:k])
    rest_idx = np.array(order_0[k:])

    D_boundary = v[top_idx, None] - v[None, rest_idx]
    lam_sum = lam[top_idx, None] + lam[None, rest_idx]
    cert_topk = bool(np.all(D_boundary > t * delta_max * lam_sum))

    # Worst-case Top-K preservation radius
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(lam_sum > 0, D_boundary / (delta_max * lam_sum), np.inf)
    wc_radius = float(max(0.0, np.min(ratios)))

    b = lam * delta
    order_t = deterministic_rank(fact_ids, v + t * b)
    obs_preserved = set(order_0[:k]) == set(order_t[:k])

    return {
        "certified_topk": cert_topk,
        "observed_topk_preserved": obs_preserved,
        "worst_case_radius": wc_radius,
        "topk_cert_violation": bool(cert_topk and not obs_preserved),
    }
