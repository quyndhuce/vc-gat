#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A2: Exact beneficial/harmful pairwise flip decomposition and margin-bin analysis."""

from typing import Dict, List, Sequence, Tuple
import numpy as np


def compute_flip_decomposition(D: np.ndarray, G: np.ndarray, t: float) -> Dict[str, float]:
    """
    Exact flip decomposition with half-credit ties:
    phi(x) = 1_{x>0} + 0.5 * 1_{x==0}
    a(t) - a(0) = B(t) - H(t) holds identically even with ties.
    """
    M = D + t * G
    phi_0 = (D > 0).astype(np.float64) + 0.5 * (D == 0).astype(np.float64)
    phi_t = (M > 0).astype(np.float64) + 0.5 * (M == 0).astype(np.float64)
    diff = phi_t - phi_0

    B_t = float(np.mean(np.maximum(diff, 0.0)))
    H_t = float(np.mean(np.maximum(-diff, 0.0)))
    a_0 = float(np.mean(phi_0))
    a_t = float(np.mean(phi_t))
    return {
        "a_0": a_0,
        "a_t": a_t,
        "delta_a": a_t - a_0,
        "B_t": B_t,
        "H_t": H_t,
        "identity_err": abs((a_t - a_0) - (B_t - H_t)),
        "strict_beneficial_count": int(np.sum((D <= 0) & (M > 0))),
        "strict_harmful_count": int(np.sum((D > 0) & (M <= 0))),
    }


def flip_rates_by_margin_bin(D: np.ndarray, G: np.ndarray, t: float, bins: Sequence[float] = (-10.0, -1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 10.0)) -> List[Dict[str, float]]:
    M = D + t * G
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (D >= lo) & (D < hi)
        n = int(np.sum(mask))
        if n == 0:
            continue
        ben = float(np.mean((D[mask] <= 0) & (M[mask] > 0)))
        harm = float(np.mean((D[mask] > 0) & (M[mask] <= 0)))
        out.append({
            "bin_lo": float(lo),
            "bin_hi": float(hi),
            "n_pairs": n,
            "mean_G": float(np.mean(G[mask])),
            "beneficial_rate": ben,
            "harmful_rate": harm,
            "net_gain": ben - harm,
        })
    return out
