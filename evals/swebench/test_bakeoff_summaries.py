#!/usr/bin/env python3
"""The per-cell summaries the README chart is drawn from
(benchmarks/quality/bakeoff-*.json) match the archived runs they name, and no
resolved count in them rests on a session that read the answer.

  aggregate_bakeoff.py --check   a summary edited by hand, or a run whose
                                 scores changed after the summary was
                                 written, fails
  aggregate_bakeoff.py --audit   a resolved instance whose archived session
                                 got content back from a leak channel
                                 (audit_rollouts.py) fails unless the cell
                                 reran it under the seal or lists it as leaked

    python3 evals/swebench/test_bakeoff_summaries.py
"""
import subprocess
import sys
from pathlib import Path

tool = str(Path(__file__).resolve().parent / "aggregate_bakeoff.py")
passed = 0
for flag, failure in (("--check", "bakeoff summaries are stale (run aggregate_bakeoff.py)"),
                      ("--audit", "a resolved instance comes from a session that read a leak channel")):
    r = subprocess.run([sys.executable, tool, flag], capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip())
    if r.returncode:
        print(f"FAILED: {failure}")
    passed += r.returncode == 0
print(f"{passed}/2 checks passed")
sys.exit(passed != 2)
