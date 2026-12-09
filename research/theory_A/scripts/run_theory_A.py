#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_theory_A.py
=============================================================================
Phase 5, 6, 7: Executes real-data experiments A-E0 through A-E7 on
research/theory_A/results/candidate_scores.parquet (CPU, ~20s), computes
10,000 parent-video cluster bootstrap CIs + Holm-Bonferroni p-values, and
exports all CSV tables and PDF/SVG figures.
=============================================================================
"""

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BASE_DIR))

from scripts.boundary_sensitivity import estimate_boundary_beta, select_bandwidth_grouped_cv
from scripts.cluster_bootstrap import holm_bonferroni, paired_cluster_bootstrap
from scripts.pairwise_flips import compute_flip_decomposition, flip_rates_by_margin_bin
from scripts.ranking_metrics import (
    hard_negative_auc,
    ndcg_at_k,
    pairwise_accuracy_clip,
    precision_recall_at_k,
    topk_overlap,
)
from scripts.ranking_stability import pairwise_stability_audit, topk_stability_certificate
from scripts.topk_crossings import exact_topk_crossing_decomposition

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("RunTheoryA")

T_GRID = [0.0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 0.80, 1.00]


def extract_pairs_for_df(df_split: pd.DataFrame, rel_col: str = "relevance_gold"):
    """Extract D, G, clip_macro_weights, pair_micro_weights, group_ids across eligible clips."""
    D_list, G_list, w_macro_list, g_list = [], [], [], []
    eligible_clips = 0
    for cid, grp in df_split.groupby("clip_id", sort=False):
        rel = grp[rel_col].to_numpy()
        pos = grp[rel > 0]
        neg = grp[rel == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        eligible_clips += 1
        vp = pos["visual_logit"].to_numpy()[:, None]
        vn = neg["visual_logit"].to_numpy()[None, :]
        bp = (pos["modulation_gate"] * pos["graph_residual"]).to_numpy()[:, None]
        bn = (neg["modulation_gate"] * neg["graph_residual"]).to_numpy()[None, :]
        D_mat = (vp - vn).ravel()
        G_mat = (bp - bn).ravel()
        n_p = len(D_mat)
        D_list.append(D_mat)
        G_list.append(G_mat)
        w_macro_list.append(np.full(n_p, 1.0 / n_p, dtype=np.float64))
        pv = str(grp["parent_video_id"].iloc[0])
        g_list.extend([pv] * n_p)

    D = np.concatenate(D_list)
    G = np.concatenate(G_list)
    w_macro = np.concatenate(w_macro_list) / float(eligible_clips)
    w_micro = np.full(len(D), 1.0 / len(D), dtype=np.float64)
    return D, G, w_macro, w_micro, np.array(g_list), eligible_clips


def main():
    pq_path = RESULTS_DIR / "candidate_scores.parquet"
    df = pd.read_parquet(pq_path)
    df_val = df[df["split"] == "val"].copy()
    df_test = df[df["split"] == "test_hanoi500"].copy()
    LOGGER.info(f"Loaded parquet: val={len(df_val):,} rows, test_hanoi500={len(df_test):,} rows")

    # Group test clips once
    test_clips = []
    for cid, grp in df_test.groupby("clip_id", sort=True):
        test_clips.append({
            "clip_id": cid,
            "pv_id": str(grp["parent_video_id"].iloc[0]),
            "seen": str(grp["seen_unseen"].iloc[0]),
            "fids": grp["fact_id"].tolist(),
            "v": grp["visual_logit"].to_numpy(dtype=np.float64),
            "delta": grp["graph_residual"].to_numpy(dtype=np.float64),
            "lam": grp["modulation_gate"].to_numpy(dtype=np.float64),
            "b": (grp["modulation_gate"] * grp["graph_residual"]).to_numpy(dtype=np.float64),
            "rel_gold": grp["relevance_gold"].to_numpy(dtype=np.float64),
            "rel_alt": grp["relevance_alt"].to_numpy(dtype=np.float64),
            "gold_label": grp["gold_label"].tolist(),
            "fact_type": grp["fact_type"].tolist(),
            "deg": grp["node_degree"].to_numpy(dtype=np.float64),
        })

    # =========================================================================
    # A-E1: Graph-Scale Sweep
    # =========================================================================
    LOGGER.info("Running A-E1: Graph-scale sweep...")
    sweep_rows = []
    per_clip_t0_ndcg, per_clip_t04_ndcg, per_clip_pvs, per_clip_seen = [], [], [], []
    per_clip_t0_pa, per_clip_t04_pa = [], []

    for t in T_GRID:
        nd5, nd1, nd3, nd8, nd10, p5, r5, aucs, pa_l, ov5 = [], [], [], [], [], [], [], [], [], []
        seen_nd5, unseen_nd5 = [], []
        ben_flips, harm_flips = 0, 0
        for c in test_clips:
            sc0 = c["v"]
            sct = c["v"] + t * c["b"]
            nd5_v = ndcg_at_k(c["fids"], sct, c["rel_gold"], 5)
            nd5.append(nd5_v)
            nd1.append(ndcg_at_k(c["fids"], sct, c["rel_gold"], 1))
            nd3.append(ndcg_at_k(c["fids"], sct, c["rel_gold"], 3))
            nd8.append(ndcg_at_k(c["fids"], sct, c["rel_gold"], 8))
            nd10.append(ndcg_at_k(c["fids"], sct, c["rel_gold"], 10))
            pk, rk = precision_recall_at_k(c["fids"], sct, c["rel_gold"], 5)
            p5.append(pk); r5.append(rk)
            ov5.append(topk_overlap(c["fids"], sc0, sct, 5))
            a = hard_negative_auc(sct, c["rel_gold"], c["gold_label"])
            if a is not None:
                aucs.append(a)
            pa = pairwise_accuracy_clip(sct, c["rel_gold"])
            if pa is not None:
                pa_l.append(pa)
            (seen_nd5 if c["seen"] == "seen" else unseen_nd5).append(nd5_v)

            if t == 0.0:
                per_clip_t0_ndcg.append(nd5_v)
                per_clip_pvs.append(c["pv_id"])
                per_clip_seen.append(c["seen"])
                per_clip_t0_pa.append(pa if pa is not None else np.nan)
            elif t == 0.40:
                per_clip_t04_ndcg.append(nd5_v)
                per_clip_t04_pa.append(pa if pa is not None else np.nan)

            # Flips
            pos_idx = np.where(c["rel_gold"] > 0)[0]
            neg_idx = np.where(c["rel_gold"] <= 0)[0]
            if len(pos_idx) > 0 and len(neg_idx) > 0:
                D_m = sc0[pos_idx, None] - sc0[None, neg_idx]
                M_m = sct[pos_idx, None] - sct[None, neg_idx]
                ben_flips += int(np.sum((D_m <= 0) & (M_m > 0)))
                harm_flips += int(np.sum((D_m > 0) & (M_m <= 0)))

        sweep_rows.append({
            "t": t,
            "pairwise_acc_clip_macro": round(float(np.mean(pa_l)), 5),
            "ndcg@1": round(float(np.mean(nd1)), 5),
            "ndcg@3": round(float(np.mean(nd3)), 5),
            "ndcg@5": round(float(np.mean(nd5)), 5),
            "ndcg@8": round(float(np.mean(nd8)), 5),
            "ndcg@10": round(float(np.mean(nd10)), 5),
            "p@5": round(float(np.mean(p5)), 4),
            "r@5": round(float(np.mean(r5)), 4),
            "hard_neg_auc": round(float(np.mean(aucs)), 4),
            "top5_overlap_with_t0": round(float(np.mean(ov5)), 4),
            "seen_ndcg@5": round(float(np.mean(seen_nd5)), 4),
            "unseen_ndcg@5": round(float(np.mean(unseen_nd5)), 4),
            "beneficial_flips": ben_flips,
            "harmful_flips": harm_flips,
        })
    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(RESULTS_DIR / "ae1_graph_scale_sweep.csv", index=False)

    # =========================================================================
    # A-E2 & A-E3: Boundary Mechanism + Held-Out Predictive Validation
    # =========================================================================
    LOGGER.info("Running A-E2 & A-E3: Boundary mechanism & held-out prediction...")
    D_val, G_val, w_val_macro, w_val_micro, g_val, n_val_elig = extract_pairs_for_df(df_val, "relevance_gold")
    D_te, G_te, w_te_macro, w_te_micro, g_te, n_te_elig = extract_pairs_for_df(df_test, "relevance_gold")

    # Select bandwidth strictly on Val via 5-fold parent-video grouped CV
    h_opt, cv_recs = select_bandwidth_grouped_cv(D_val, G_val, w_val_macro, g_val)
    pd.DataFrame(cv_recs).to_csv(RESULTS_DIR / "ae3_val_bandwidth_cv.csv", index=False)

    beta_val_macro, f0_val, eg_d0_val = estimate_boundary_beta(D_val, G_val, w_val_macro, h_opt)
    beta_val_micro, _, _ = estimate_boundary_beta(D_val, G_val, w_val_micro, h_opt)
    beta_te_macro, f0_te, eg_d0_te = estimate_boundary_beta(D_te, G_te, w_te_macro, h_opt)

    # Fit validation linear & quadratic response on small-t + deployed grid
    t_fit = np.array([0.0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.40])
    phi0_val = (D_val > 0).astype(np.float64) + 0.5 * (D_val == 0).astype(np.float64)
    val_da_fit = []
    for tf in t_fit:
        phit = (D_val + tf * G_val > 0).astype(np.float64) + 0.5 * (D_val + tf * G_val == 0).astype(np.float64)
        val_da_fit.append(float(np.sum(w_val_macro * (phit - phi0_val))))
    val_da_fit = np.array(val_da_fit)
    lin_slope = float(np.sum(t_fit * val_da_fit) / np.sum(t_fit ** 2))
    # Quadratic: a1*t + a2*t^2
    X_q = np.column_stack([t_fit, t_fit ** 2])
    q_coef, _, _, _ = np.linalg.lstsq(X_q, val_da_fit, rcond=None)

    global_EG_val = float(np.sum(w_val_macro * G_val))

    phi0_te = (D_te > 0).astype(np.float64) + 0.5 * (D_te == 0).astype(np.float64)
    pred_rows = []
    for t in [0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 0.80, 1.00]:
        phit = (D_te + t * G_te > 0).astype(np.float64) + 0.5 * (D_te + t * G_te == 0).astype(np.float64)
        obs_da = float(np.sum(w_te_macro * (phit - phi0_te)))
        obs_da_micro = float(np.sum(w_te_micro * (phit - phi0_te)))
        pred_rows.append({
            "t": t,
            "obs_delta_a_macro": round(obs_da, 5),
            "obs_delta_a_micro": round(obs_da_micro, 5),
            "pred_zero": 0.0,
            "pred_global_EG": round(t * global_EG_val * f0_val, 5),
            "pred_val_linear": round(t * lin_slope, 5),
            "pred_val_quad": round(float(q_coef[0] * t + q_coef[1] * (t ** 2)), 5),
            "pred_boundary_first_order": round(t * beta_val_macro, 5),
        })
    df_pred = pd.DataFrame(pred_rows)
    df_pred.to_csv(RESULTS_DIR / "ae3_heldout_predictions.csv", index=False)

    # Margin bins at t=0.40
    df_bins = pd.DataFrame(flip_rates_by_margin_bin(D_te, G_te, t=0.40))
    df_bins.to_csv(RESULTS_DIR / "ae2_margin_bins_t040.csv", index=False)

    ae2_summary = {
        "h_opt_grouped_cv": h_opt,
        "val_eligible_clips": n_val_elig,
        "test_eligible_clips": n_te_elig,
        "val_global_E_G": round(global_EG_val, 5),
        "test_global_E_G": round(float(np.sum(w_te_macro * G_te)), 5),
        "test_corr_D_G": round(float(np.corrcoef(D_te, G_te)[0, 1]), 5),
        "val_beta_macro": round(beta_val_macro, 5),
        "val_f0": round(f0_val, 5),
        "val_E_G_given_D0": round(eg_d0_val, 5),
        "test_beta_macro": round(beta_te_macro, 5),
        "test_f0": round(f0_te, 5),
        "test_E_G_given_D0": round(eg_d0_te, 5),
    }
    json.dump(ae2_summary, open(RESULTS_DIR / "ae2_boundary_summary.json", "w"), indent=2)

    # =========================================================================
    # A-E1b & A-E4: Stability Certificates & Exact Top-5 Crossing Decomposition
    # =========================================================================
    LOGGER.info("Running A1 stability & A-E4 Top-5 crossing decomposition...")
    stab_rows = []
    cross_rows = []
    for c in test_clips:
        st = pairwise_stability_audit(c["v"], c["lam"], c["delta"], c["rel_gold"], t=0.40, delta_max=0.80)
        tk = topk_stability_certificate(c["fids"], c["v"], c["lam"], c["delta"], k=5, t=0.40, delta_max=0.80)
        stab_rows.append({**st, **tk, "clip_id": c["clip_id"], "seen": c["seen"]})

        cr = exact_topk_crossing_decomposition(c["fids"], c["v"], c["b"], c["rel_gold"], k=5, t_max=0.40)
        cross_rows.append({
            "clip_id": c["clip_id"],
            "seen": c["seen"],
            "obs_delta_ndcg5": cr["obs_delta_ndcg"],
            "sum_event_delta_ndcg5": cr["sum_event_delta_ndcg"],
            "decomp_err": cr["decomp_err"],
            "n_events_total": cr["n_events_total"],
            "n_events_topk": cr["n_events_topk"],
            "beneficial_sum": cr["beneficial_sum"],
            "harmful_sum": cr["harmful_sum"],
            "internal_reordering_sum": cr["internal_reordering_sum"],
            "boundary_replacement_sum": cr["boundary_replacement_sum"],
            "beneficial_topk_replacements": cr["beneficial_topk_replacements"],
            "harmful_topk_replacements": cr["harmful_topk_replacements"],
            "delta_recall_at_5": cr["delta_recall_at_k"],
        })
    df_stab = pd.DataFrame(stab_rows)
    df_stab.to_csv(RESULTS_DIR / "ae1_stability_certificates.csv", index=False)
    df_cross = pd.DataFrame(cross_rows)
    df_cross.to_csv(RESULTS_DIR / "ae4_topk_crossings.csv", index=False)

    # =========================================================================
    # A-E5 & A-E6 & A-E7: Seen/Unseen Bootstrap, Negative Controls, Ref Robustness
    # =========================================================================
    LOGGER.info("Running A-E5/E6/E7: Bootstrap, negative controls, reference robustness...")
    # Cluster bootstrap for t=0.40 vs t=0.0
    boot_all = paired_cluster_bootstrap(per_clip_t04_ndcg, per_clip_t0_ndcg, per_clip_pvs)
    seen_mask = np.array([s == "seen" for s in per_clip_seen])
    boot_seen = paired_cluster_bootstrap(
        np.array(per_clip_t04_ndcg)[seen_mask], np.array(per_clip_t0_ndcg)[seen_mask], np.array(per_clip_pvs)[seen_mask]
    )
    boot_unseen = paired_cluster_bootstrap(
        np.array(per_clip_t04_ndcg)[~seen_mask], np.array(per_clip_t0_ndcg)[~seen_mask], np.array(per_clip_pvs)[~seen_mask]
    )
    boot_pa = paired_cluster_bootstrap(per_clip_t04_pa, per_clip_t0_pa, per_clip_pvs)
    p_holm_main = holm_bonferroni([boot_all["p_raw"], boot_seen["p_raw"], boot_unseen["p_raw"], boot_pa["p_raw"]])
    boot_summary = {
        "overall_ndcg5": {**boot_all, "p_holm": p_holm_main[0]},
        "seen_ndcg5": {**boot_seen, "p_holm": p_holm_main[1]},
        "unseen_ndcg5": {**boot_unseen, "p_holm": p_holm_main[2]},
        "pairwise_acc_clip": {**boot_pa, "p_holm": p_holm_main[3]},
    }
    json.dump(boot_summary, open(RESULTS_DIR / "ae5_cluster_bootstrap.json", "w"), indent=2)

    # Negative controls on frozen checkpoint (t=0.40)
    rng = np.random.RandomState(42)
    neg_ctrl_rows = []
    controls = ["deployed_t040", "zero_residual", "sign_reversed", "shuffled_within_clip", "gate_fixed_mean"]
    mean_lam = float(df_test["modulation_gate"].mean())
    for ctrl in controls:
        nd5_l, pa_l = [], []
        for c in test_clips:
            if ctrl == "deployed_t040":
                sc = c["v"] + 0.40 * c["b"]
            elif ctrl == "zero_residual":
                sc = c["v"]
            elif ctrl == "sign_reversed":
                sc = c["v"] - 0.40 * c["b"]
            elif ctrl == "shuffled_within_clip":
                perm_b = c["b"][rng.permutation(len(c["b"]))]
                sc = c["v"] + 0.40 * perm_b
            else:  # gate_fixed_mean
                sc = c["v"] + 0.40 * mean_lam * c["delta"]
            nd5_l.append(ndcg_at_k(c["fids"], sc, c["rel_gold"], 5))
            pa = pairwise_accuracy_clip(sc, c["rel_gold"])
            if pa is not None:
                pa_l.append(pa)
        neg_ctrl_rows.append({
            "control": ctrl,
            "ndcg@5": round(float(np.mean(nd5_l)), 5),
            "pairwise_acc": round(float(np.mean(pa_l)), 5),
        })
    pd.DataFrame(neg_ctrl_rows).to_csv(RESULTS_DIR / "ae6_negative_controls.csv", index=False)

    # Reference robustness: F_gold vs F_alt (clips where relevance_alt != -1)
    ref_rows = []
    for ref_name, key in [("F_gold (is_scene_gold)", "rel_gold"), ("F_alt (expert_binary)", "rel_alt")]:
        nd0, nd4, pa0, pa4 = [], [], [], []
        for c in test_clips:
            rel = c[key]
            if np.any(rel < 0):
                continue
            nd0.append(ndcg_at_k(c["fids"], c["v"], rel, 5))
            nd4.append(ndcg_at_k(c["fids"], c["v"] + 0.40 * c["b"], rel, 5))
            p0 = pairwise_accuracy_clip(c["v"], rel)
            p4 = pairwise_accuracy_clip(c["v"] + 0.40 * c["b"], rel)
            if p0 is not None:
                pa0.append(p0); pa4.append(p4)
        ref_rows.append({
            "reference": ref_name,
            "n_clips_eval": len(nd0),
            "ndcg5_t0": round(float(np.mean(nd0)), 5),
            "ndcg5_t04": round(float(np.mean(nd4)), 5),
            "delta_ndcg5": round(float(np.mean(nd4) - np.mean(nd0)), 5),
            "pa_t0": round(float(np.mean(pa0)), 5),
            "pa_t04": round(float(np.mean(pa4)), 5),
            "delta_pa": round(float(np.mean(pa4) - np.mean(pa0)), 5),
        })
    pd.DataFrame(ref_rows).to_csv(RESULTS_DIR / "ae7_reference_robustness.csv", index=False)

    # =========================================================================
    # Phase 7: Figures (PDF + SVG)
    # =========================================================================
    LOGGER.info("Generating figures in research/theory_A/figures/...")
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "dejavusans",
    })
    # Fig 1: Predicted vs Observed delta_a(t)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(df_pred["t"], df_pred["obs_delta_a_macro"], "o-", label="Observed (Hanoi-500)", lw=2, color="#1d4ed8")
    ax.plot(df_pred["t"], df_pred["pred_boundary_first_order"], "--", label="Boundary First-Order ($t\\hat{\\beta}_{\\mathrm{val}}$)", lw=2, color="#059669")
    ax.plot(df_pred["t"], df_pred["pred_global_EG"], ":", label="Global $\\mathbb{E}[G]$ Approx", lw=1.8, color="#dc2626")
    ax.set_xlabel("Graph Scale $t$")
    ax.set_ylabel("$\\Delta a(t) = a(t) - a(0)$")
    ax.set_title("Held-Out Pairwise Accuracy Gain vs. First-Order Prediction")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figA1_sensitivity_prediction.pdf")
    fig.savefig(FIGURES_DIR / "figA1_sensitivity_prediction.svg")
    plt.close(fig)

    # Fig 2: Beneficial vs Harmful Flips across t
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(df_sweep["t"], df_sweep["beneficial_flips"], "o-", label="Beneficial Flips", lw=2, color="#10b981")
    ax.plot(df_sweep["t"], df_sweep["harmful_flips"], "s-", label="Harmful Flips", lw=2, color="#ef4444")
    ax.axvline(0.40, color="#64748b", ls="--", label="Deployed $t=0.40$")
    ax.set_xlabel("Graph Scale $t$")
    ax.set_ylabel("Pairwise Flip Count")
    ax.set_title("Beneficial vs. Harmful Pairwise Flips Across Graph Scale $t$")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figA2_flips_vs_t.pdf")
    fig.savefig(FIGURES_DIR / "figA2_flips_vs_t.svg")
    plt.close(fig)

    # Fig 3: Seen vs Unseen nDCG@5 across t
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(df_sweep["t"], df_sweep["seen_ndcg@5"], "o-", label="Seen Landmarks (N=224)", lw=2, color="#2563eb")
    ax.plot(df_sweep["t"], df_sweep["unseen_ndcg@5"], "s-", label="Unseen Landmarks (N=276)", lw=2, color="#f59e0b")
    ax.axvline(0.40, color="#64748b", ls="--", label="Deployed $t=0.40$")
    ax.set_xlabel("Graph Scale $t$")
    ax.set_ylabel("nDCG@5")
    ax.set_title("Seen vs. Unseen nDCG@5 Across Graph Scale $t$")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figA3_seen_unseen_ndcg5.pdf")
    fig.savefig(FIGURES_DIR / "figA3_seen_unseen_ndcg5.svg")
    plt.close(fig)

    # Fig 4: Top-5 nDCG Decomposition
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    parts = [
        ("Net $\\Delta$nDCG@5", df_cross["obs_delta_ndcg5"].mean(), "#2563eb"),
        ("Beneficial Events", df_cross["beneficial_sum"].mean(), "#10b981"),
        ("Harmful Events (-)", -df_cross["harmful_sum"].mean(), "#ef4444"),
        ("Internal Reordering", df_cross["internal_reordering_sum"].mean(), "#8b5cf6"),
        ("Boundary Replacement", df_cross["boundary_replacement_sum"].mean(), "#f59e0b"),
    ]
    ax.bar([p[0] for p in parts], [p[1] for p in parts], color=[p[2] for p in parts])
    ax.axhline(0, color="#0f172a", lw=0.8)
    ax.set_ylabel("Mean Contribution per Clip")
    ax.set_title("Exact Top-5 nDCG Crossing Decomposition ($t=0 \\to 0.40$)")
    plt.xticks(rotation=20, ha="right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figA4_ndcg_decomposition.pdf")
    fig.savefig(FIGURES_DIR / "figA4_ndcg_decomposition.svg")
    plt.close(fig)

    LOGGER.info("ALL A-E0..A-E7 & FIGURES COMPLETE!")


if __name__ == "__main__":
    main()

