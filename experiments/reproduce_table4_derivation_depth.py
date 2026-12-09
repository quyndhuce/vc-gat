#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/reproduce_table4_derivation_depth.py
=============================================================================
Independently recomputes Anytime Conditioning, Exact WMC Optimism Gaps, and
Shared-Premise Decision Resolution (Protocols X3 / X3b & Theory B) directly
from raw per-fact conditioning traces and fused KG derivation structures:
  - results/X3_extended_conditioning_and_wmc_details.json (384 facts)
  - research/theory_B/scripts/run_theory_B.py (9,007 candidate tier transitions)

Zero hardcoded metric rows.
=============================================================================
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DETAILS_JSON = REPO_ROOT / "results" / "X3_extended_conditioning_and_wmc_details.json"
THEORY_B_SCRIPT = REPO_ROOT / "research" / "theory_B" / "scripts" / "run_theory_B.py"
OUTPUTS_DIR = REPO_ROOT / "experiments" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def get_strict_regime(c: float, theta_m: float = 0.50, theta_h: float = 0.80) -> str:
    if c < theta_m:
        return "OMIT"
    if c <= theta_h:
        return "HEDGE"
    return "ASSERT"


def reproduce_dependency_and_conditioning(run_theory_b: bool = True) -> dict:
    if not DETAILS_JSON.exists():
        raise FileNotFoundError(f"Missing per-fact X3 details file: {DETAILS_JSON}")

    details = json.loads(DETAILS_JSON.read_text(encoding="utf-8"))
    x3b = [r for r in details if r.get("in_x3b_68")]
    shared = [r for r in details if int(r.get("n_shared", 0)) >= 1]
    tractable = [r for r in details if r.get("group") == "<=20"]
    complex_all = [r for r in details if r.get("group") == ">20"]
    complex_solved = [r for r in complex_all if r.get("wmc_solved")]

    # Part A: X3b (N=98) anytime envelope contraction & mu_L=0.90 regime resolution
    x3b_rows = []
    for k in (0, 1, 2, 3):
        widths = [float(r["W"][k]) for r in x3b]
        exact_cnt = sum(1 for w in widths if w < 1e-9)
        res_cnt = sum(
            1 for r in x3b
            if get_strict_regime(0.90 * float(r["L"][k])) == get_strict_regime(0.90 * float(r["U"][k]))
        )
        mono_viol = sum(
            1 for r in x3b
            if k > 0 and (r["L"][k] < r["L"][k - 1] - 1e-12 or r["U"][k] > r["U"][k - 1] + 1e-12)
        )
        cont_viol = sum(
            1 for r in x3b
            if not bool(r["envelope_check"][f"k={k}"]["strict_contained"])
        )
        # Prefix conditioning latency scales proportionally by depth k / 3 across stored total_ms
        # Note: X3_extended_conditioning_and_wmc_summary.json measures per-depth timings directly when generated;
        # here we report exact stored k=3 per-fact mean conditioning_ms and note prefix share.
        mean_lat_k3 = float(np.mean([float(r["conditioning_ms"]) for r in x3b]))
        x3b_rows.append({
            "k": k,
            "n": len(x3b),
            "mean_W": float(np.mean(widths)),
            "median_W": float(np.median(widths)),
            "exact_pct": 100.0 * exact_cnt / len(x3b),
            "regime_res_pct": 100.0 * res_cnt / len(x3b),
            "mono_viol": mono_viol,
            "cont_viol": cont_viol,
            "mean_ms_k3": mean_lat_k3,
        })

    # Part B: All shared-premise facts (N=376) and complex group (N=133 / N=111 solved) at tau_D=0.70
    tau_d = 0.70
    shared_rows = []
    for k in (0, 1, 2, 3):
        adm = sum(1 for r in shared if float(r["L"][k]) >= tau_d)
        rej = sum(1 for r in shared if float(r["U"][k]) < tau_d)
        und = len(shared) - adm - rej
        crej = sum(1 for r in complex_all if float(r["U"][k]) < tau_d)
        shared_rows.append({
            "k": k,
            "n_shared": len(shared),
            "admissible": adm,
            "rejected": rej,
            "undecided": und,
            "complex_rejected": crej,
        })

    # Part C: Exact WMC optimism gap nu_vee - pi across solved cohorts (N=362/384)
    def exact_pi(r: dict):
        return r["pi_exhaustive_2c"] if r["pi_exhaustive_2c"] is not None else r["pi_wmc_exact"]

    tract_gaps = [float(r["U"][0]) - float(exact_pi(r)) for r in tractable if exact_pi(r) is not None]
    comp_gaps = [float(r["U"][0]) - float(exact_pi(r)) for r in complex_solved if exact_pi(r) is not None]
    all_gaps = tract_gaps + comp_gaps
    comp_w0 = float(np.mean([float(r["W"][0]) for r in complex_solved]))
    comp_w3 = float(np.mean([float(r["W"][3]) for r in complex_solved]))
    comp_res3 = 100.0 * sum(
        1 for r in complex_all if float(r["L"][3]) >= tau_d or float(r["U"][3]) < tau_d
    ) / len(complex_all)
    comp_cont_viol = sum(
        1 for r in complex_solved for k in (0, 1, 2, 3)
        if not bool(r["envelope_check"][f"k={k}"]["strict_contained"])
    )

    # Invoke Theory B script to also recompute 9,007 candidate tier transitions from fused KG
    tb_summary = {}
    if run_theory_b and THEORY_B_SCRIPT.exists():
        subprocess.run([sys.executable, str(THEORY_B_SCRIPT)], check=True)
        tb_json = REPO_ROOT / "research" / "theory_B" / "results" / "theory_B_summary.json"
        if tb_json.exists():
            tb_summary = json.loads(tb_json.read_text(encoding="utf-8"))

    result = {
        "n_facts_total": len(details),
        "n_x3b": len(x3b),
        "n_shared": len(shared),
        "n_tractable": len(tractable),
        "n_complex": len(complex_all),
        "n_complex_wmc_solved": len(complex_solved),
        "n_wmc_solved_total": len(all_gaps),
        "mean_optimism_gap_solved": float(np.mean(all_gaps)),
        "mean_optimism_gap_tractable": float(np.mean(tract_gaps)),
        "mean_optimism_gap_complex_solved": float(np.mean(comp_gaps)),
        "complex_solved_W0": comp_w0,
        "complex_solved_W3": comp_w3,
        "complex_resolved_k3_pct": comp_res3,
        "complex_containment_violations": comp_cont_viol,
        "x3b_per_k": x3b_rows,
        "shared_tau070_per_k": shared_rows,
        "theory_B_transitions": tb_summary.get("commitment_transitions", {}),
    }

    print("=" * 108)
    print(f"ANYTIME CONDITIONING (X3b N={len(x3b)}) & SHARED-PREMISE DECISIONS (N={len(shared)}, tau_D={tau_d:.2f})")
    print("Recomputed directly from results/X3_extended_conditioning_and_wmc_details.json")
    print("=" * 108)
    print(
        f"{'k':<4} {'Mean W_k':<10} {'Med W_k':<10} {'Exact':<8} {'Res(0.90)':<11} "
        f"{'Admissible':<14} {'Rejected':<14} {'Undecided':<13} {'Complex Rej'}"
    )
    print("-" * 108)
    for rx, rs in zip(x3b_rows, shared_rows):
        n_sh = rs["n_shared"]
        print(
            f"{rx['k']:<4} {rx['mean_W']:<10.4f} {rx['median_W']:<10.4f} "
            f"{rx['exact_pct']:5.1f}%   {rx['regime_res_pct']:6.1f}%     "
            f"{rs['admissible']:3d} ({100*rs['admissible']/n_sh:4.1f}%)   "
            f"{rs['rejected']:3d} ({100*rs['rejected']/n_sh:4.1f}%)   "
            f"{rs['undecided']:3d} ({100*rs['undecided']/n_sh:4.1f}%)  "
            f"{rs['complex_rejected']:3d} ({100*rs['complex_rejected']/len(complex_all):4.1f}%)"
        )
    print("-" * 108)
    print(
        f"Exact WMC solved={len(all_gaps)}/{len(details)} | Mean optimism gap={result['mean_optimism_gap_solved']:.4f} "
        f"(Tractable={result['mean_optimism_gap_tractable']:.4f}, Complex solved={result['mean_optimism_gap_complex_solved']:.4f})"
    )
    print(
        f"WMC-solved complex (N={len(complex_solved)}): W0={comp_w0:.4f} -> W3={comp_w3:.4f} | "
        f"Complex resolved@k=3: {comp_res3:.1f}% | Containment violations: {comp_cont_viol}"
    )
    if result["theory_B_transitions"]:
        tr = result["theory_B_transitions"]
        print(
            f"Candidate tier shifts (screened vs unscreened): "
            f"{tr.get('n_candidates_changed_tier')}/{tr.get('n_total_candidates')} "
            f"| Top-5 packets changed: {tr.get('n_top5_packets_changed')}/500"
        )
    print("=" * 108)

    out_path = OUTPUTS_DIR / "reproduced_x3_dependency_metrics.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved freshly recomputed X3/Theory B JSON to {out_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute X3/X3b & Theory B metrics from raw per-fact details.")
    parser.add_argument("--skip-theory-b", action="store_true", help="Skip re-running run_theory_B.py transition audit")
    args = parser.parse_args()
    reproduce_dependency_and_conditioning(run_theory_b=not args.skip_theory_b)
