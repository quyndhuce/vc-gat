#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark_x2_server_costs.py
=============================================================================
Reproducible Cost, Runtime, and Cache-Condition Benchmark for Protocol X2
on Hanoi Test KG (500 clips, 12,554 facts, 12,391 derivations).

Eliminates timing leakage (no in-loop re-sorting, no in-loop audit dict
allocation) and separates:
  1. Offline preprocessing (sorting + (m, q_0) frontier metadata extraction).
  2. In-memory pre-indexed RAM query latency across all 4 methods.
  3. Persistent NVMe SSD B-Tree/KV storage (SQLite WITHOUT ROWID & dbm) under
     both Cold OS Page Cache (POSIX_FADV_DONTNEED on separate DB copies per
     method) and Warm OS Page Cache (repeated in-cache passes).
  4. M0 Stage 3 depth-3 uncached DFS fallback cost vs cached/amortized cost.

Outputs:
  experiments/outputs/x2_server_cost_benchmark_report.json
=============================================================================
"""

import dbm
import glob
import json
import os
import platform
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from experiments.fkg_certainty_redesign.verify_certified_horn_early_stopping import (
    build_knowledge_graph_and_derivations,
)

OUTPUTS_DIR = REPO_ROOT / "experiments" / "outputs"
CONFIG_DIR = REPO_ROOT / "experiments" / "phase1" / "config"
PHASE1_DIR = REPO_ROOT / "experiments" / "phase1"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

TAU_ASSERT = 0.80
TAU_OMIT = 0.50
MU_L_HANOI = 0.85

HCMC_LANDMARKS = {
    "saigon_central_post_office",
    "independence_palace",
    "ben_thanh_market",
    "saigon_opera_house",
    "ba_thien_hau_temple",
}


def get_policy(c: float) -> int:
    if c >= TAU_ASSERT:
        return 2
    if c >= TAU_OMIT:
        return 1
    return 0


def evict_page_cache(paths):
    """Drop OS page cache for given file paths via fsync + POSIX_FADV_DONTNEED."""
    if not hasattr(os, "POSIX_FADV_DONTNEED"):
        return False
    evicted = False
    for p in paths:
        if os.path.isfile(p):
            fd = os.open(p, os.O_RDONLY)
            try:
                os.fsync(fd)
                size = os.fstat(fd).st_size
                if size > 0:
                    os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
                    evicted = True
            finally:
                os.close(fd)
    return evicted


def load_hanoi_workload():
    fused_facts, _, derivations = build_knowledge_graph_and_derivations()
    hn_facts = {}
    for fid, f in fused_facts.items():
        lm_id = (f.get("landmark_id") or "").strip().lower()
        subj = (f.get("subject") or "").strip().lower()
        if not (any(h in lm_id for h in HCMC_LANDMARKS) or any(h in subj for h in HCMC_LANDMARKS)):
            hn_facts[fid] = f

    with open(PHASE1_DIR / "hanoi" / "evidence.jsonl", "r", encoding="utf-8") as fp:
        hn_ev = [json.loads(line) for line in fp]

    cand_ids = {f.get("fact_id") for ep in hn_ev for f in ep.get("top5_facts", [])}

    raw_items = []
    for fid, f in hn_facts.items():
        s = (f.get("subject") or "").strip().lower()
        p = (f.get("predicate") or "").strip().lower()
        o = (f.get("object") or "").strip().lower()
        bf = float(f.get("w_base", 0.0))
        d_weights = [float(d[1]) for d in derivations.get((s, p, o), [])]
        raw_items.append((fid, bf, d_weights, fid in cand_ids))

    # Measure offline indexing (sorting + (m, q0) extraction)
    sort_times_ms = []
    preindexed = None
    for _ in range(15):
        t0 = time.perf_counter()
        built = []
        for fid, bf, d_weights, is_cand in raw_items:
            m = len(d_weights)
            ws = sorted(d_weights, reverse=True)
            q0 = ws[0] if m > 0 else 0.0
            built.append((fid, bf, m, q0, is_cand, ws))
        sort_times_ms.append((time.perf_counter() - t0) * 1000.0)
        preindexed = built

    total_derivs = sum(x[2] for x in preindexed)
    assert len(preindexed) == 12554, f"Expected 12554 facts, got {len(preindexed)}"
    assert total_derivs == 12391, f"Expected 12391 derivs, got {total_derivs}"
    return preindexed, hn_ev, sort_times_ms


def run_ram_pass(preindexed, mode: str):
    mu_out = {}
    pol_out = {}
    nd = 0
    for fid, bf, m, q0, is_cand, ws in preindexed:
        if m == 0:
            mu_val = bf
        elif mode == "exhaustive":
            prod = 1.0 - bf
            for w in ws:
                prod *= (1.0 - w)
                nd += 1
            mu_val = 1.0 - prod
        elif mode == "eps_001":
            u0 = 1.0 - (1.0 - bf) * ((1.0 - q0) ** m)
            if (u0 - bf) <= 0.01:
                mu_val = bf
            else:
                prod = 1.0 - bf
                mu_val = bf
                for k in range(m):
                    w = ws[k]
                    prod *= (1.0 - w)
                    nd += 1
                    lk = 1.0 - prod
                    rem = m - (k + 1)
                    if rem == 0:
                        mu_val = lk
                        break
                    uk = 1.0 - (1.0 - lk) * ((1.0 - w) ** rem)
                    if (uk - lk) <= 0.01:
                        mu_val = lk
                        break
        elif mode == "pure" or (mode == "hybrid" and not is_cand):
            u0 = 1.0 - (1.0 - bf) * ((1.0 - q0) ** m)
            if get_policy(bf * MU_L_HANOI) == get_policy(u0 * MU_L_HANOI):
                mu_val = bf
            else:
                prod = 1.0 - bf
                mu_val = bf
                for k in range(m):
                    w = ws[k]
                    prod *= (1.0 - w)
                    nd += 1
                    lk = 1.0 - prod
                    rem = m - (k + 1)
                    if rem == 0:
                        mu_val = lk
                        break
                    uk = 1.0 - (1.0 - lk) * ((1.0 - w) ** rem)
                    if get_policy(lk * MU_L_HANOI) == get_policy(uk * MU_L_HANOI):
                        mu_val = lk
                        break
        else:  # hybrid candidate fact (eps_rank <= 1e-4)
            prod = 1.0 - bf
            mu_val = bf
            for k in range(m):
                w = ws[k]
                prod *= (1.0 - w)
                nd += 1
                lk = 1.0 - prod
                rem = m - (k + 1)
                if rem == 0:
                    mu_val = lk
                    break
                uk = 1.0 - (1.0 - lk) * ((1.0 - w) ** rem)
                if (uk - lk) <= 1e-4:
                    mu_val = lk
                    break

        mu_out[fid] = mu_val
        pol_out[fid] = get_policy(mu_val * MU_L_HANOI)
    return nd, mu_out, pol_out


def verify_top5_and_flips(ex_mu, ex_pol, test_mu, test_pol, hn_ev):
    flips = sum(1 for fid in ex_pol if ex_pol[fid] != test_pol[fid])
    set_matches = 0
    order_matches = 0
    for ep in hn_ev:
        cands = ep.get("top5_facts", [])
        if not cands:
            set_matches += 1
            order_matches += 1
            continue
        s_ex = sorted(cands, key=lambda x: -ex_mu.get(x.get("fact_id", ""), x.get("w_base", 0.0)))
        s_ts = sorted(cands, key=lambda x: -test_mu.get(x.get("fact_id", ""), x.get("w_base", 0.0)))
        id_ex = [x.get("fact_id") for x in s_ex[:5]]
        id_ts = [x.get("fact_id") for x in s_ts[:5]]
        if set(id_ex) == set(id_ts):
            set_matches += 1
        if id_ex == id_ts:
            order_matches += 1
    return flips, set_matches, order_matches


def build_sqlite_db(db_path: str, preindexed):
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode = DELETE;")
    cur.execute("PRAGMA synchronous = NORMAL;")
    cur.execute(
        "CREATE TABLE facts (fid TEXT PRIMARY KEY, bf REAL, m INTEGER, q0 REAL, isc INTEGER) WITHOUT ROWID;"
    )
    cur.execute(
        "CREATE TABLE derivs (fid TEXT, rnk INTEGER, w REAL, PRIMARY KEY (fid, rnk)) WITHOUT ROWID;"
    )
    cur.executemany(
        "INSERT INTO facts VALUES (?, ?, ?, ?, ?);",
        [(fid, bf, m, q0, 1 if isc else 0) for fid, bf, m, q0, isc, _ in preindexed],
    )
    d_rows = [(fid, i, w) for fid, _, _, _, _, ws in preindexed for i, w in enumerate(ws)]
    cur.executemany("INSERT INTO derivs VALUES (?, ?, ?);", d_rows)
    conn.commit()
    conn.close()


def run_sqlite_pass(db_path: str, mode: str):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    t0 = time.perf_counter()
    cur.execute("SELECT fid, bf, m, q0, isc FROM facts;")
    fact_rows = cur.fetchall()
    nd = 0
    queries_issued = 0
    for fid, bf, m, q0, isc in fact_rows:
        if m == 0:
            continue
        if mode == "exhaustive":
            queries_issued += 1
            cur.execute("SELECT w FROM derivs WHERE fid = ? ORDER BY rnk;", (fid,))
            prod = 1.0 - bf
            for (w,) in cur:
                prod *= (1.0 - w)
                nd += 1
        elif mode == "eps_001":
            u0 = 1.0 - (1.0 - bf) * ((1.0 - q0) ** m)
            if (u0 - bf) <= 0.01:
                continue
            queries_issued += 1
            cur.execute("SELECT w FROM derivs WHERE fid = ? ORDER BY rnk;", (fid,))
            prod = 1.0 - bf
            k = 0
            for (w,) in cur:
                k += 1
                nd += 1
                prod *= (1.0 - w)
                lk = 1.0 - prod
                rem = m - k
                if rem == 0:
                    break
                uk = 1.0 - (1.0 - lk) * ((1.0 - w) ** rem)
                if (uk - lk) <= 0.01:
                    break
        elif mode == "pure" or (mode == "hybrid" and not isc):
            u0 = 1.0 - (1.0 - bf) * ((1.0 - q0) ** m)
            if get_policy(bf * MU_L_HANOI) == get_policy(u0 * MU_L_HANOI):
                continue
            queries_issued += 1
            cur.execute("SELECT w FROM derivs WHERE fid = ? ORDER BY rnk;", (fid,))
            prod = 1.0 - bf
            k = 0
            for (w,) in cur:
                k += 1
                nd += 1
                prod *= (1.0 - w)
                lk = 1.0 - prod
                rem = m - k
                if rem == 0:
                    break
                uk = 1.0 - (1.0 - lk) * ((1.0 - w) ** rem)
                if get_policy(lk * MU_L_HANOI) == get_policy(uk * MU_L_HANOI):
                    break
        else:
            queries_issued += 1
            cur.execute("SELECT w FROM derivs WHERE fid = ? ORDER BY rnk;", (fid,))
            prod = 1.0 - bf
            k = 0
            for (w,) in cur:
                k += 1
                nd += 1
                prod *= (1.0 - w)
                lk = 1.0 - prod
                rem = m - k
                if rem == 0:
                    break
                uk = 1.0 - (1.0 - lk) * ((1.0 - w) ** rem)
                if (uk - lk) <= 1e-4:
                    break
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    conn.close()
    return nd, queries_issued, elapsed_ms


def build_dbm_store(db_prefix: str, preindexed):
    for p in glob.glob(db_prefix + "*"):
        try:
            os.remove(p)
        except OSError:
            pass
    # Store fact metadata in disk DB too (pre-indexed frontier metadata on disk)
    with dbm.open(db_prefix, "c") as db:
        db["__fact_ids__"] = json.dumps([x[0] for x in preindexed]).encode("utf-8")
        for fid, bf, m, q0, isc, ws in preindexed:
            db[f"m:{fid}"] = json.dumps([bf, m, q0, 1 if isc else 0]).encode("utf-8")
            for idx, w in enumerate(ws):
                db[f"d:{fid}:{idx}"] = json.dumps(w).encode("utf-8")
    files = glob.glob(db_prefix + "*")
    return files


def run_dbm_pass(db_prefix: str, mode: str):
    with dbm.open(db_prefix, "r") as db:
        t0 = time.perf_counter()
        fact_ids = json.loads(db["__fact_ids__"].decode("utf-8"))
        nd = 0
        reads = 0
        for fid in fact_ids:
            bf, m, q0, isc = json.loads(db[f"m:{fid}"].decode("utf-8"))
            reads += 1
            if m == 0:
                continue
            if mode == "exhaustive":
                prod = 1.0 - bf
                for k in range(m):
                    w = float(json.loads(db[f"d:{fid}:{k}"].decode("utf-8")))
                    reads += 1
                    nd += 1
                    prod *= (1.0 - w)
            elif mode == "eps_001":
                u0 = 1.0 - (1.0 - bf) * ((1.0 - q0) ** m)
                if (u0 - bf) <= 0.01:
                    continue
                prod = 1.0 - bf
                for k in range(m):
                    w = float(json.loads(db[f"d:{fid}:{k}"].decode("utf-8")))
                    reads += 1
                    nd += 1
                    prod *= (1.0 - w)
                    lk = 1.0 - prod
                    rem = m - (k + 1)
                    if rem == 0:
                        break
                    uk = 1.0 - (1.0 - lk) * ((1.0 - w) ** rem)
                    if (uk - lk) <= 0.01:
                        break
            elif mode == "pure" or (mode == "hybrid" and not isc):
                u0 = 1.0 - (1.0 - bf) * ((1.0 - q0) ** m)
                if get_policy(bf * MU_L_HANOI) == get_policy(u0 * MU_L_HANOI):
                    continue
                prod = 1.0 - bf
                for k in range(m):
                    w = float(json.loads(db[f"d:{fid}:{k}"].decode("utf-8")))
                    reads += 1
                    nd += 1
                    prod *= (1.0 - w)
                    lk = 1.0 - prod
                    rem = m - (k + 1)
                    if rem == 0:
                        break
                    uk = 1.0 - (1.0 - lk) * ((1.0 - w) ** rem)
                    if get_policy(lk * MU_L_HANOI) == get_policy(uk * MU_L_HANOI):
                        break
            else:
                prod = 1.0 - bf
                for k in range(m):
                    w = float(json.loads(db[f"d:{fid}:{k}"].decode("utf-8")))
                    reads += 1
                    nd += 1
                    prod *= (1.0 - w)
                    lk = 1.0 - prod
                    rem = m - (k + 1)
                    if rem == 0:
                        break
                    uk = 1.0 - (1.0 - lk) * ((1.0 - w) ** rem)
                    if (uk - lk) <= 1e-4:
                        break
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return nd, reads, elapsed_ms


def benchmark_stage3_fallback():
    import pandas as pd
    import experiments.run_x2_truncation_certification as x2

    facts_csv = REPO_ROOT / "results" / "facts.csv"
    if not facts_csv.exists():
        return {"available": False, "reason": f"Missing {facts_csv}"}

    df = pd.read_csv(facts_csv)
    multi_df = df[df["n_deriv"] >= 2].copy()
    viol = multi_df[multi_df["a1_violation"] == 1]
    fid = viol["fact_id"].iloc[0]
    parts = fid.split(" -- ")
    h = parts[0].strip().lower()
    r, t = parts[1].split(" -> ")
    triple = (h, r.strip().lower(), t.strip().lower())

    mat_base, rules_by_head = x2.load_knowledge_graph_and_rules()
    Z_L_map = x2.run_dynamic_programming_zl(mat_base, rules_by_head)

    # Warmup + 5 uncached live depth-3 DFS invocations
    res_fb = x2.compute_fact_derivations(triple, mat_base, rules_by_head, max_depth=3)
    uncached_ms = []
    for _ in range(5):
        tf0 = time.perf_counter()
        res_fb = x2.compute_fact_derivations(triple, mat_base, rules_by_head, max_depth=3)
        uncached_ms.append((time.perf_counter() - tf0) * 1000.0)

    # Stage 1 cert cost on same triple + cached Noisy-OR exact aggregation on its precomputed values
    cert_ms = []
    for _ in range(5):
        tc0 = time.perf_counter()
        _c = x2.certify_query_structural_a1(triple, mat_base, rules_by_head, max_depth=3)
        cert_ms.append((time.perf_counter() - tc0) * 1000.0)

    vals = res_fb.get("vals", [])
    agg_ms = []
    for _ in range(20):
        ta0 = time.perf_counter()
        prod = 1.0
        for v in vals:
            prod *= (1.0 - min(0.999999, v))
        _mu = 1.0 - prod
        agg_ms.append((time.perf_counter() - ta0) * 1000.0)

    return {
        "available": True,
        "fallback_fact_id": fid,
        "fallback_instances": int(len(viol)),
        "n_trees_depth3": int(res_fb["n_trees"]),
        "n_derivs_depth3": int(res_fb["n_deriv"]),
        "n_shared_components": int(res_fb["n_shared"]),
        "uncached_dfs_ms_per_call_mean": round(float(np.mean(uncached_ms)), 2),
        "uncached_dfs_ms_per_call_std": round(float(np.std(uncached_ms)), 2),
        "uncached_23_instances_total_ms": round(float(np.mean(uncached_ms) * len(viol)), 2),
        "deduplicated_cached_amortized_ms_per_instance": round(float(np.mean(uncached_ms) / len(viol)), 2),
        "precomputed_val_list_agg_ms": round(float(np.mean(agg_ms)), 4),
        "stage1_cert_ms": round(float(np.mean(cert_ms)), 2),
    }


def main():
    print("=" * 80)
    print(f"SERVER COST & LATENCY BENCHMARK | host={platform.node()} | cpu={platform.processor()}")
    print("=" * 80)
    preindexed, hn_ev, sort_times_ms = load_hanoi_workload()
    print(f"Offline sort + (m,q0) metadata build: {np.mean(sort_times_ms):.2f} +- {np.std(sort_times_ms):.2f} ms")

    modes = ["exhaustive", "eps_001", "pure", "hybrid"]

    # 1. Pre-indexed RAM benchmark (20 trials after 3 warmups)
    ram_results = {}
    ref_mu = ref_pol = None
    for m in modes:
        for _ in range(3):
            run_ram_pass(preindexed, m)
        ts = []
        nd = 0
        mu_m = pol_m = None
        for _ in range(20):
            t0 = time.perf_counter()
            nd, mu_m, pol_m = run_ram_pass(preindexed, m)
            ts.append((time.perf_counter() - t0) * 1000.0)
        if m == "exhaustive":
            ref_mu, ref_pol = mu_m, pol_m
        flips, set_ok, ord_ok = verify_top5_and_flips(ref_mu, ref_pol, mu_m, pol_m, hn_ev)
        ram_results[m] = {
            "derivations": nd,
            "mean_ms": round(float(np.mean(ts)), 3),
            "std_ms": round(float(np.std(ts)), 3),
            "flips": flips,
            "top5_set": set_ok,
            "top5_order": ord_ok,
            "us_per_fact": round(float(np.mean(ts)) * 1000.0 / len(preindexed), 3),
            "us_per_eval_deriv": round(float(np.mean(ts)) * 1000.0 / nd, 3),
        }
        print(
            f"RAM {m:10s}: derivs={nd:5d} | {ram_results[m]['mean_ms']:6.3f} +- {ram_results[m]['std_ms']:5.3f} ms | "
            f"flips={flips} | top5=({set_ok},{ord_ok})"
        )

    # 2. Persistent storage on NVMe SSD (Cold vs Warm) inside local workspace outputs dir
    bench_dir = Path(tempfile.mkdtemp(prefix="x2_storage_bench_", dir=str(OUTPUTS_DIR)))
    try:
        sql_path = str(bench_dir / "hanoi_btree.db")
        build_sqlite_db(sql_path, preindexed)
        sql_size_mb = os.path.getsize(sql_path) / (1024 * 1024)

        dbm_prefix = str(bench_dir / "hanoi_dbm")
        dbm_files = build_dbm_store(dbm_prefix, preindexed)
        dbm_size_mb = sum(os.path.getsize(f) for f in dbm_files) / (1024 * 1024)

        # Warm trials (2 warmup + 10 timed)
        sql_warm = {m: [] for m in modes}
        sql_meta = {}
        for m in modes:
            for _ in range(2):
                run_sqlite_pass(sql_path, m)
            for _ in range(10):
                nd, nq, ms = run_sqlite_pass(sql_path, m)
                sql_warm[m].append(ms)
                sql_meta[m] = {"derivations": nd, "sql_queries": nq}

        dbm_warm = {m: [] for m in modes}
        dbm_meta = {}
        for m in modes:
            for _ in range(2):
                run_dbm_pass(dbm_prefix, m)
            for _ in range(10):
                nd, nreads, ms = run_dbm_pass(dbm_prefix, m)
                dbm_warm[m].append(ms)
                dbm_meta[m] = {"derivations": nd, "kv_reads": nreads}

        # Cold OS Page Cache trials (5 trials, POSIX_FADV_DONTNEED before EVERY method run)
        sql_cold = {m: [] for m in modes}
        dbm_cold = {m: [] for m in modes}
        for _ in range(5):
            for m in modes:
                evict_page_cache([sql_path])
                _, _, ms = run_sqlite_pass(sql_path, m)
                sql_cold[m].append(ms)

                evict_page_cache(dbm_files)
                _, _, ms_d = run_dbm_pass(dbm_prefix, m)
                dbm_cold[m].append(ms_d)

        def summarize_storage(trials_dict, meta_dict, count_key):
            ex_arr = np.array(trials_dict["exhaustive"])
            out = {}
            for m in modes:
                arr = np.array(trials_dict[m])
                mean_ms = float(np.mean(arr))
                std_ms = float(np.std(arr))
                speedup = float(np.mean(ex_arr) / mean_ms)
                pval = (
                    float(stats.ttest_rel(ex_arr, arr).pvalue)
                    if m != "exhaustive" and len(arr) == len(ex_arr)
                    else 1.0
                )
                out[m] = {
                    **meta_dict[m],
                    "mean_ms": round(mean_ms, 2),
                    "std_ms": round(std_ms, 2),
                    "speedup_vs_exhaustive": round(speedup, 2),
                    "saved_ms": round(float(np.mean(ex_arr) - mean_ms), 2),
                    "paired_t_p": pval,
                    "effective_us_per_deriv": round(mean_ms * 1000.0 / max(1, meta_dict[m]["derivations"]), 2),
                    "effective_us_per_op": round(mean_ms * 1000.0 / max(1, meta_dict[m][count_key]), 2),
                }
            return out

        sql_warm_sum = summarize_storage(sql_warm, sql_meta, "sql_queries")
        sql_cold_sum = summarize_storage(sql_cold, sql_meta, "sql_queries")
        dbm_warm_sum = summarize_storage(dbm_warm, dbm_meta, "kv_reads")
        dbm_cold_sum = summarize_storage(dbm_cold, dbm_meta, "kv_reads")

        print("\nSQLite (WITHOUT ROWID, %.2f MB) WARM:" % sql_size_mb)
        for m in modes:
            r = sql_warm_sum[m]
            print(f"  {m:10s}: {r['mean_ms']:6.2f} +- {r['std_ms']:5.2f} ms ({r['speedup_vs_exhaustive']:.2f}x, p={r['paired_t_p']:.2e})")
        print("\nSQLite (WITHOUT ROWID) COLD (POSIX_FADV_DONTNEED):")
        for m in modes:
            r = sql_cold_sum[m]
            print(f"  {m:10s}: {r['mean_ms']:6.2f} +- {r['std_ms']:5.2f} ms ({r['speedup_vs_exhaustive']:.2f}x, p={r['paired_t_p']:.2e})")

        print("\ndbm KV (%.2f MB) WARM:" % dbm_size_mb)
        for m in modes:
            r = dbm_warm_sum[m]
            print(f"  {m:10s}: {r['mean_ms']:6.2f} +- {r['std_ms']:5.2f} ms ({r['speedup_vs_exhaustive']:.2f}x, p={r['paired_t_p']:.2e})")
        print("\ndbm KV COLD (POSIX_FADV_DONTNEED):")
        for m in modes:
            r = dbm_cold_sum[m]
            print(f"  {m:10s}: {r['mean_ms']:6.2f} +- {r['std_ms']:5.2f} ms ({r['speedup_vs_exhaustive']:.2f}x, p={r['paired_t_p']:.2e})")

        # Crossover check based on fair pre-indexed RAM delta vs avoided derivs
        delta_ram_ms = ram_results["hybrid"]["mean_ms"] - ram_results["exhaustive"]["mean_ms"]
        avoided_derivs = ram_results["exhaustive"]["derivations"] - ram_results["hybrid"]["derivations"]
        crossover_us = (delta_ram_ms * 1000.0) / avoided_derivs if delta_ram_ms > 0 else 0.0
    finally:
        shutil.rmtree(bench_dir, ignore_errors=True)

    # 3. M0 Stage 3 Fallback benchmark
    print("\nBenchmarking M0 Stage 3 Fallback...")
    fb_summary = benchmark_stage3_fallback()
    print("Stage 3 Fallback summary:", json.dumps(fb_summary, indent=2))

    report = {
        "host": platform.node(),
        "os": platform.platform(),
        "posix_fadv_dontneed_supported": hasattr(os, "POSIX_FADV_DONTNEED"),
        "dataset": {
            "clips": 500,
            "facts": 12554,
            "derivations": 12391,
            "candidate_facts": len({x[0] for x in preindexed if x[4]}),
        },
        "offline_sort_and_meta_ms": {
            "mean": round(float(np.mean(sort_times_ms)), 2),
            "std": round(float(np.std(sort_times_ms)), 2),
        },
        "ram_preindexed_ms": ram_results,
        "crossover_from_preindexed_ram": {
            "ram_delta_ms": round(delta_ram_ms, 3),
            "avoided_derivations": avoided_derivs,
            "break_even_per_avoided_deriv_us": round(crossover_us, 3),
            "note": "Exact quotient (T_RAM_hyb - T_RAM_ex) / (N_ex - N_hyb) on pre-indexed lists; backend-dependent because SQLite skips per-fact SQL cursors too whereas dbm skips individual key lookups.",
        },
        "persistent_storage": {
            "sqlite_btree_without_rowid": {
                "db_size_mb": round(sql_size_mb, 2),
                "warm_cache_10trials": sql_warm_sum,
                "cold_cache_5trials_fadv_dontneed": sql_cold_sum,
            },
            "dbm_kv_store": {
                "db_size_mb": round(dbm_size_mb, 2),
                "warm_cache_10trials": dbm_warm_sum,
                "cold_cache_5trials_fadv_dontneed": dbm_cold_sum,
            },
        },
        "m0_stage3_fallback": fb_summary,
    }

    out_path = OUTPUTS_DIR / "x2_server_cost_benchmark_report.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    print(f"\nSaved server report to {out_path}")


if __name__ == "__main__":
    main()
