#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core ranking metrics with deterministic tie-breaking by fact_id."""

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np


def deterministic_rank(fact_ids: Sequence[str], scores: np.ndarray) -> List[int]:
    """Return indices sorted by (-score, fact_id) for deterministic tie-breaking."""
    order = sorted(range(len(fact_ids)), key=lambda i: (-float(scores[i]), str(fact_ids[i])))
    return order


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    val = 0.0
    for r, g in enumerate(gains[:k], start=1):
        if g != 0.0:
            val += float(g) / np.log2(r + 1.0)
    return val


def ndcg_at_k(fact_ids: Sequence[str], scores: np.ndarray, gains: np.ndarray, k: int = 5) -> float:
    n_pos = int(np.sum(gains > 0))
    if n_pos == 0:
        return 0.0
    order = deterministic_rank(fact_ids, scores)
    ranked_gains = [float(gains[i]) for i in order[:k]]
    ideal_gains = sorted([float(g) for g in gains if g > 0], reverse=True)
    idcg = dcg_at_k(ideal_gains, k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(ranked_gains, k) / idcg


def precision_recall_at_k(fact_ids: Sequence[str], scores: np.ndarray, gains: np.ndarray, k: int = 5) -> Tuple[float, float]:
    n_pos = int(np.sum(gains > 0))
    order = deterministic_rank(fact_ids, scores)
    hits = sum(1 for i in order[:k] if gains[i] > 0)
    p_k = hits / float(min(k, len(fact_ids))) if len(fact_ids) > 0 else 0.0
    r_k = hits / float(n_pos) if n_pos > 0 else 0.0
    return p_k, r_k


def hard_negative_auc(scores: np.ndarray, gains: np.ndarray, gold_labels: Sequence[str]) -> Optional[float]:
    pos_idx = [i for i, g in enumerate(gains) if g > 0]
    hn_idx = [i for i, lbl in enumerate(gold_labels) if lbl == "HARD_NEGATIVE"]
    if not pos_idx or not hn_idx:
        return None
    wins = 0.0
    total = len(pos_idx) * len(hn_idx)
    for pi in pos_idx:
        for ni in hn_idx:
            if scores[pi] > scores[ni]:
                wins += 1.0
            elif scores[pi] == scores[ni]:
                wins += 0.5
    return wins / float(total)


def pairwise_accuracy_clip(scores: np.ndarray, gains: np.ndarray) -> Optional[float]:
    """Clip-level pairwise accuracy (half-credit for ties) over positive-negative pairs."""
    pos_idx = [i for i, g in enumerate(gains) if g > 0]
    neg_idx = [i for i, g in enumerate(gains) if g <= 0]
    if not pos_idx or not neg_idx:
        return None
    p_s = scores[pos_idx][:, None]
    n_s = scores[neg_idx][None, :]
    diff = p_s - n_s
    acc = np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64))
    return float(acc)


def topk_overlap(fact_ids: Sequence[str], scores_a: np.ndarray, scores_b: np.ndarray, k: int = 5) -> float:
    oa = set(deterministic_rank(fact_ids, scores_a)[:k])
    ob = set(deterministic_rank(fact_ids, scores_b)[:k])
    return len(oa & ob) / float(min(k, len(fact_ids))) if len(fact_ids) > 0 else 0.0

