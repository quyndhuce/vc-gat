#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parent-video paired cluster bootstrap (B=10,000) and Holm-Bonferroni correction."""

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple
import numpy as np


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    out = [1.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        out[orig_idx] = val
        prev = val
    return out


def paired_cluster_bootstrap(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    cluster_ids: Sequence[str],
    b_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap over parent-video clusters (ignoring NaNs)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    cids = list(cluster_ids)
    unique_c = sorted(set(cids))
    c_to_idx = defaultdict(list)
    for i, c in enumerate(cids):
        c_to_idx[c].append(i)

    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(b_resamples):
        samp = rng.choice(unique_c, size=len(unique_c), replace=True)
        idxs = []
        for s in samp:
            idxs.extend(c_to_idx[s])
        idxs_arr = np.asarray(idxs, dtype=np.int64)
        ma = np.nanmean(a[idxs_arr])
        mb = np.nanmean(b[idxs_arr])
        if not (np.isnan(ma) or np.isnan(mb)):
            diffs.append(ma - mb)

    diffs_arr = np.asarray(diffs, dtype=np.float64)
    p_pos = (np.sum(diffs_arr <= 0) + 1.0) / (len(diffs_arr) + 1.0)
    p_neg = (np.sum(diffs_arr >= 0) + 1.0) / (len(diffs_arr) + 1.0)
    p_raw = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    std_d = float(np.std(a - b, ddof=1)) if len(a) > 1 else 0.0
    cohen_d = float(np.nanmean(a - b) / std_d) if std_d > 1e-12 else 0.0

    return {
        "n_obs": int(np.sum(~np.isnan(a - b))),
        "n_clusters": len(unique_c),
        "mean_a": float(np.nanmean(a)),
        "mean_b": float(np.nanmean(b)),
        "diff_mean": float(np.mean(diffs_arr)),
        "ci_low": float(np.percentile(diffs_arr, 2.5)),
        "ci_high": float(np.percentile(diffs_arr, 97.5)),
        "p_raw": p_raw,
        "cohen_d": cohen_d,
    }

