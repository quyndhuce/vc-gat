#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A2: Kernel boundary-conditioned sensitivity estimator & held-out predictors."""

from typing import Dict, List, Sequence, Tuple
import numpy as np


def _kernel(u: np.ndarray, kind: str = "epanechnikov") -> np.ndarray:
    if kind == "gaussian":
        return np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi)
    # Epanechnikov
    k = np.zeros_like(u, dtype=np.float64)
    m = np.abs(u) <= 1.0
    k[m] = 0.75 * (1.0 - u[m] * u[m])
    return k


def estimate_boundary_beta(
    D: np.ndarray,
    G: np.ndarray,
    weights: np.ndarray,
    h: float,
    kernel: str = "epanechnikov",
) -> Tuple[float, float, float]:
    """
    Returns (beta_hat, f_D_zero_hat, E_G_given_D0_hat).
    weights must sum to 1 (e.g. uniform over pairs for pair-micro, or 1/(N_clips * N_pairs_clip) for clip-macro).
    """
    u = D / h
    k_vals = _kernel(u, kernel) / h
    f0_hat = float(np.sum(weights * k_vals))
    beta_hat = float(np.sum(weights * G * k_vals))
    eg_d0 = beta_hat / f0_hat if f0_hat > 1e-12 else 0.0
    return beta_hat, f0_hat, eg_d0


def select_bandwidth_grouped_cv(
    D: np.ndarray,
    G: np.ndarray,
    weights: np.ndarray,
    group_ids: np.ndarray,
    t_grid: Sequence[float] = (0.025, 0.05, 0.10),
    h_grid: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50),
    kernel: str = "epanechnikov",
) -> Tuple[float, List[Dict[str, float]]]:
    """5-fold parent-video grouped CV selecting bandwidth h that best predicts small-t delta_a."""
    unique_groups = np.unique(group_ids)
    rng = np.random.RandomState(42)
    perm_g = rng.permutation(unique_groups)
    n_folds = min(5, len(perm_g))
    folds = np.array_split(perm_g, n_folds)

    records = []
    best_h, best_err = float(h_grid[0]), float("inf")
    for h in h_grid:
        errs = []
        for f_groups in folds:
            val_mask = np.isin(group_ids, f_groups)
            tr_mask = ~val_mask
            if np.sum(tr_mask) == 0 or np.sum(val_mask) == 0:
                continue
            w_tr = weights[tr_mask]
            w_tr = w_tr / np.sum(w_tr)
            beta_tr, _, _ = estimate_boundary_beta(D[tr_mask], G[tr_mask], w_tr, h, kernel)

            w_va = weights[val_mask]
            w_va = w_va / np.sum(w_va)
            phi_0 = (D[val_mask] > 0).astype(np.float64) + 0.5 * (D[val_mask] == 0).astype(np.float64)
            for t in t_grid:
                M = D[val_mask] + t * G[val_mask]
                phi_t = (M > 0).astype(np.float64) + 0.5 * (M == 0).astype(np.float64)
                obs_da = float(np.sum(w_va * (phi_t - phi_0)))
                pred_da = t * beta_tr
                errs.append(abs(obs_da - pred_da))
        mae = float(np.mean(errs)) if errs else float("inf")
        records.append({"h": float(h), "grouped_cv_mae": mae})
        if mae < best_err:
            best_err, best_h = mae, float(h)
    return best_h, records

