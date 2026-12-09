#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/reproduce_persistent_storage_benchmark.py
=============================================================================
Reproduces Measured Persistent Storage Benchmark on NVMe SSD (Section 6.2 & Appendix C.3).

Executes 10 independent trials comparing:
  - Exhaustive Reasoning (Oracle)
  - Pure Decision-Certified BnB
  - Hybrid Proposed Mode

Measures In-Memory pre-indexed RAM latency, Physical NVMe SSD latency across
both Warm and Cold (POSIX_FADV_DONTNEED) OS caches (SQLite WITHOUT ROWID and dbm),
and M0 Stage 3 fallback overhead.

Target: International Journal of Approximate Reasoning (IJAR)
=============================================================================
"""

import sys
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "experiments" / "fkg_certainty_redesign" / "benchmark_x2_server_costs.py"

def main():
    if not SCRIPT.exists():
        print(f"Error: Script not found: {SCRIPT}")
        sys.exit(1)
    subprocess.run([sys.executable, str(SCRIPT)], check=True)

if __name__ == "__main__":
    main()
