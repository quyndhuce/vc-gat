#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/reproduce_table3_certified_horn.py
=============================================================================
Recomputes Decision-Certified Fuzzy Horn Reasoning Benchmark (Protocol X2)
on the Hanoi in-domain test KG (12,554 facts, 12,391 derivations, 500 clips)
directly from `benchmark_x2_server_costs.py` (RAM + physical SQLite/dbm SSD),
with zero hardcoded percentage savings or latency rows.
=============================================================================
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

OUTPUTS_DIR = REPO_ROOT / "experiments" / "outputs"
BENCHMARK_JSON = OUTPUTS_DIR / "x2_server_cost_benchmark_report.json"
BENCHMARK_SCRIPT = REPO_ROOT / "experiments" / "fkg_certainty_redesign" / "benchmark_x2_server_costs.py"


def print_table3(run_benchmark: bool = True) -> None:
    if run_benchmark or not BENCHMARK_JSON.exists():
        if not BENCHMARK_SCRIPT.exists():
            raise FileNotFoundError(f"Missing X2 server benchmark script: {BENCHMARK_SCRIPT}")
        subprocess.run([sys.executable, str(BENCHMARK_SCRIPT)], check=True)

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        rep = json.load(f)

    ram = rep["ram_preindexed_ms"]
    sql_w = rep["persistent_storage"]["sqlite_btree_without_rowid"]["warm_cache_10trials"]
    sql_c = rep["persistent_storage"]["sqlite_btree_without_rowid"]["cold_cache_5trials_fadv_dontneed"]
    dbm_w = rep["persistent_storage"]["dbm_kv_store"]["warm_cache_10trials"]
    dbm_c = rep["persistent_storage"]["dbm_kv_store"]["cold_cache_5trials_fadv_dontneed"]

    exh_derivs = float(ram["exhaustive"]["derivations"])

    print("=" * 126)
    print("CERTIFIED HORN REASONING BENCHMARK (Protocol X2, dynamically recomputed from fused_facts_dst_v2.json)")
    print("=" * 126)
    header = (
        f"{'Inference Method':<28} {'Derivs':<8} {'Saved':<8} {'Flips':<6} "
        f"{'Top-5 Set/Ord':<16} {'RAM (ms)':<14} {'SSD Warm (ms)':<21} {'SSD Cold (ms)'}"
    )
    print(header)
    print("-" * 126)

    specs = [
        ("Exhaustive (Oracle)", "exhaustive"),
        ("epsilon-BnB (eps = 0.01)", "eps_001"),
        ("Decision-Certified BnB", "pure"),
        ("Hybrid Mode (Proposed)", "hybrid"),
    ]
    for label, key in specs:
        r_m = ram[key]
        sw = sql_w[key]
        sc = sql_c[key]
        saved_pct = 100.0 * (1.0 - float(r_m["derivations"]) / exh_derivs) if exh_derivs > 0 else 0.0
        top5 = f"{r_m['top5_set']}/500 / {r_m['top5_order']}/500"
        ram_s = f"{r_m['mean_ms']:.2f} ± {r_m['std_ms']:.2f}"
        sw_s = f"{sw['mean_ms']:.2f} ± {sw['std_ms']:.2f} ({sw['speedup_vs_exhaustive']:.2f}x)"
        sc_s = f"{sc['mean_ms']:.2f} ± {sc['std_ms']:.2f} ({sc['speedup_vs_exhaustive']:.2f}x)"
        print(f"{label:<28} {r_m['derivations']:<8,} {saved_pct:5.2f}%  {r_m['flips']:<6} {top5:<16} {ram_s:<14} {sw_s:<21} {sc_s}")

    print("-" * 126)
    print(
        f"* Clustered SQLite NVMe SSD: Hybrid {sql_w['hybrid']['speedup_vs_exhaustive']:.2f}x warm "
        f"(p={sql_w['hybrid']['paired_t_p']:.2e}), {sql_c['hybrid']['speedup_vs_exhaustive']:.2f}x cold "
        f"(p={sql_c['hybrid']['paired_t_p']:.2e})."
    )
    print(
        f"  dbm KV NVMe SSD: Hybrid {dbm_w['hybrid']['speedup_vs_exhaustive']:.2f}x warm "
        f"({dbm_w['exhaustive']['mean_ms']:.2f} -> {dbm_w['hybrid']['mean_ms']:.2f} ms), "
        f"{dbm_c['hybrid']['speedup_vs_exhaustive']:.2f}x cold "
        f"({dbm_c['exhaustive']['mean_ms']:.2f} -> {dbm_c['hybrid']['mean_ms']:.2f} ms)."
    )
    print("=" * 126)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-report", action="store_true", help="Format existing x2_server_cost_benchmark_report.json without re-running benchmark_x2_server_costs.py")
    args = parser.parse_args()
    print_table3(run_benchmark=not args.from_report)
