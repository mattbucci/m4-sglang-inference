#!/usr/bin/env python3
"""The per-cell summaries the README chart is drawn from
(benchmarks/quality/bakeoff-*.json) match the archived runs they name:
aggregate_bakeoff.py --check. A summary edited by hand, or a run whose scores
changed after the summary was written, fails here.

    python3 evals/swebench/test_bakeoff_summaries.py
"""
import subprocess
import sys
from pathlib import Path

r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "aggregate_bakeoff.py"), "--check"],
                   capture_output=True, text=True)
print(r.stdout.strip() or r.stderr.strip())
print("1/1 checks passed" if r.returncode == 0 else "FAILED: bakeoff summaries are stale (run aggregate_bakeoff.py)")
sys.exit(r.returncode)
