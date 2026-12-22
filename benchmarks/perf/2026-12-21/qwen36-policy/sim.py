#!/usr/bin/env python3
"""qwen36's draft policy replayed on its own agent turns (#72).

The world is this run's fitted table (fit.py takes 2.5 ms a proposal out of each forward; --draft-ms
puts it back, so a k-draft forward costs what decode_ab measured). Policies: the shipped one (its own
2026-12-19 table and the mix's prior), the same policy on the refitted table, and the refitted table
with the prior the profiles measure (the head's kept rates by position on these turns).

  conda activate sglang-101
  python3 sim.py | tee sim.txt
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "scripts" / "bench"))
import draft_policy_sim as sim  # noqa: E402

dp = sim.dp


def measured_rates(path):
    """Conditional kept rate of drafts 1..3 over every profiled position."""
    tried, kept = [0, 0, 0], [0, 0, 0]
    for line in open(path):
        k = json.loads(line)["kept"]
        for j in range(3):
            if k >= j:
                tried[j] += 1
                kept[j] += k > j
    return tuple(round(kept[j] / tried[j], 3) for j in range(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft-ms", type=float, default=2.5)
    ap.add_argument("--break-scale", type=float, default=1.0)
    a = ap.parse_args()
    profile = HERE / "profile-turns.jsonl"
    fitted = sim.load_table(str(HERE / "fit-table.json"))
    rates = measured_rates(profile)
    print(f"conditional kept rate by draft position over the profiles: {rates}")
    policies = {
        "shipped (max 2, 2026-12-19 table, mix prior)": dp.qwen36_moe_policy(2),
        "refitted table, mix prior": dp.DraftPolicy(
            max_drafts=3, cost=dp.CostTable(fitted, a.draft_ms),
            prior=dp.conditional_rates(dp.QWEN36_MOE_RUN_RATES)),
        "refitted table, profile prior": dp.DraftPolicy(
            max_drafts=3, cost=dp.CostTable(fitted, a.draft_ms), prior=rates),
        "refitted table, profile prior, max 2": dp.DraftPolicy(
            max_drafts=2, cost=dp.CostTable(fitted, a.draft_ms), prior=rates[:2]),
        "shipped, max 1 (SGLANG_MLX_DSPARK_DRAFTS=1)": dp.qwen36_moe_policy(1),
        "refitted table, profile prior, max 1": dp.DraftPolicy(
            max_drafts=1, cost=dp.CostTable(fitted, a.draft_ms), prior=rates[:1]),
    }
    args = argparse.Namespace(
        world=str(HERE / "fit-table.json"), break_scale=a.break_scale, out=str(HERE / "sim.json"),
        trace=[f"{n}={profile}:{HERE / f'turns-{n}.json'}"
               for n in ("greedy-on", "defaults-on", "greedy-off", "defaults-off")])
    sim.trace_report(args, dp.CostTable(fitted, a.draft_ms), policies)


if __name__ == "__main__":
    main()
