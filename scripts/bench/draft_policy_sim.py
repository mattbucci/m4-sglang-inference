#!/usr/bin/env python3
"""Draft-policy simulator: what a DraftPolicy costs a request, without a model.

A request is a stream of decode steps at one depth. Each step the policy picks a draft count;
the world charges the measured forward for that many rows plus the proposals, draws which
drafts are accepted from the scenario's conditional rates, and tells the policy. The output is
ms a token per scenario, depth and policy, next to the best fixed draft count for that
scenario (what a policy that knew the rates would run).

World costs are a fitted served table (``fit.py``'s ``<prefix>-table.json``). A policy may
decide with a different table (the one it ships with), which is how a stale table shows.
A drafting step that follows undrafted steps costs more than the table's forward: the
pipelined chain stops for it and the head catches up on the rows it was not fed
(``break_ms``).

  python scripts/bench/draft_policy_sim.py --world benchmarks/perf/.../fitb-table.json
  python scripts/bench/draft_policy_sim.py --world ... --optimism 4,8,12 --backoff 0,5,10

SGLANG_PYTHON_TREE points at another sglang python tree (the patch replay) for a policy under work.
"""
import argparse
import itertools
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("SGLANG_PYTHON_TREE") or str(REPO / "components/sglang/python"))

from sglang.srt.hardware_backend.mlx import dspark_policy as dp  # noqa: E402

# Conditional acceptance by draft position. The greedy rows are decode_ab's prompts on the served
# preset (benchmarks/perf/2026-12-20/qwen4-deep-serving/fitb.txt: tokens a forward at one, two and
# three fixed drafts); the sampled rows are the share of probes kept in the same receipt's logs,
# with deeper positions assumed no better than the first.
SCENARIOS = {
    "greedy, easy (0.5K, 7.6K)": (0.99, 0.99, 0.99),
    "greedy, 30K to 61K": (0.95, 0.93, 0.90),
    "greedy, 3.8K": (0.81, 0.70, 0.68),
    "greedy, 122K": (0.85, 0.74, 0.62),
    "the shipped prior": (0.85, 0.62, 0.34),
    "sampled, code": (0.92, 0.85, 0.80),
    "one good draft, then none": (0.95, 0.20, 0.20),
    "two good drafts, then none": (0.95, 0.95, 0.20),
    "sampled, prose": (0.55, 0.40, 0.30),
    "sampled, deep": (0.30, 0.30, 0.30),
}
# A request that changes character halfway: prose, then text the head follows.
SWITCH = ("sampled prose, then easy", (0.55, 0.40, 0.30), (0.99, 0.99, 0.99))


# ms a drafting forward costs over the table when ``gap`` undrafted steps came before it:
# BREAK_MS[0] + BREAK_MS[1] * log2(gap + 1). Served Qwen4, one draft every 2nd, 4th and 16th
# step (benchmarks/perf/2026-12-21/qwen4-draft-policy/probe.sh): 2.0 to 2.8 ms after one
# undrafted step, 3.0 to 3.5 after three, 3.9 to 5.5 after fifteen, at every depth.
BREAK_MS = (1.9, 0.7)


def break_ms(gap, scale=1.0):
    return scale * (BREAK_MS[0] + BREAK_MS[1] * math.log2(gap + 1)) if gap else 0.0


def load_table(path):
    return {int(d): {int(r): float(ms) for r, ms in row.items()} for d, row in json.load(open(path)).items()}


def run_request(policy, world, depth, rates_at, tokens, rng, break_scale):
    """One request: ms spent and tokens made. ``rates_at(n)`` gives the conditional rates
    once ``n`` tokens exist. A drafting step after undrafted ones pays ``break_ms``."""
    rid = "r"
    policy.forget(rid)
    ms, made, gap = 0.0, 0, 0
    while made < tokens:
        k = policy.choose(rid, depth + made, 1, tokens - made - 1)
        ms += world.step_ms(k, depth + made)
        if k:
            ms += break_ms(gap, break_scale)
        gap = 0 if k else gap + 1
        accepted = 0
        rates = rates_at(made)
        for i in range(k):
            if rng.random() >= rates[i]:
                break
            accepted += 1
        if k:
            policy.observe(rid, k, accepted)
        made += 1 + accepted
    return ms, made


def fixed_best(world, depth, rates):
    """ms a token of the best fixed draft count, and that count."""
    best = None
    for k in range(len(rates) + 1):
        exp, run = 1.0, 1.0
        for a in rates[:k]:
            run *= a
            exp += run
        cost = world.step_ms(k, depth) / exp
        if best is None or cost < best[0]:
            best = (cost, k)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True, help="fitted served table (JSON)")
    ap.add_argument("--depths", default="479,7583,30391,121606")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--requests", type=int, default=400)
    ap.add_argument("--break-scale", type=float, default=1.0, help="multiplies the measured break cost (0: free)")
    ap.add_argument("--optimism", default="", help="comma list: pseudo-successes behind the next position")
    ap.add_argument("--backoff", default="", help="comma list: probe interval growth with the deficit")
    ap.add_argument("--burst", default="", help="comma list of 0 / 1: a kept probe is followed by another")
    ap.add_argument("--reach-wait-max", default="", help="comma list: cap of the wait after failed tries past the best")
    ap.add_argument("--out")
    a = ap.parse_args()
    world_table = load_table(a.world)
    world = dp.CostTable(world_table, dp.QWEN4_DRAFT_MS_PER_TOKEN)
    prior = dp.conditional_rates(dp.QWEN4_RUN_RATES)

    def make(table, **kw):
        return dp.DraftPolicy(max_drafts=3, cost=dp.CostTable(table, dp.QWEN4_DRAFT_MS_PER_TOKEN), prior=prior, **kw)

    policies = {"shipped table": make(dp.QWEN4_STEP_MS), "fitted table": make(world_table)}
    knobs = [f for f in ("optimism", "backoff", "burst", "reach_wait_max") if getattr(a, f)]
    if knobs:
        grids = [[float(v) for v in getattr(a, f).split(",")] for f in knobs]
        for combo in itertools.product(*grids):
            kw = dict(zip(knobs, combo))
            if "reach_wait_max" in kw:
                kw["reach_wait_max"] = int(kw["reach_wait_max"])
            policies["fitted, " + ", ".join(f"{k} {v:g}" for k, v in kw.items())] = make(world_table, **kw)

    depths = [int(d) for d in a.depths.split(",")]
    cases = [(name, (lambda r: (lambda n: r))(rates), rates) for name, rates in SCENARIOS.items()]
    name, first, second = SWITCH
    cases.append((name, lambda n: first if n < a.tokens // 2 else second, None))
    res = {"world": a.world, "tokens": a.tokens, "requests": a.requests, "rows": []}
    names = list(policies)
    print("ms a token (best fixed count in brackets), then each policy's loss against it")
    print(f"{'scenario':<28}{'depth':>8}{'best fixed':>14}" + "".join(f"{n[:22]:>24}" for n in names))
    totals = {n: [] for n in names}
    for case, rates_at, rates in cases:
        for depth in depths:
            if rates is None:
                # The switching request's reference: each half at its own best fixed count.
                ref = statistics.mean(fixed_best(world, depth, r)[0] for r in (first, second))
                ref_k = "-"
            else:
                ref, ref_k = fixed_best(world, depth, rates)
            row = {"scenario": case, "depth": depth, "best_fixed_ms": round(ref, 3), "best_fixed_k": ref_k, "policies": {}}
            cells = []
            for n in names:
                rng = random.Random(1234)
                ms = made = 0
                for _ in range(a.requests):
                    m, t = run_request(policies[n], world, depth, rates_at, a.tokens, rng, a.break_scale)
                    ms += m
                    made += t
                per = ms / made
                row["policies"][n] = round(per, 3)
                totals[n].append(per / ref - 1)
                cells.append(f"{per:>14.2f} {100 * (per / ref - 1):>+7.1f} %")
            res["rows"].append(row)
            print(f"{case:<28}{depth:>8}{ref:>10.2f} [{ref_k}]" + "".join(cells))
    print(f"{'mean loss':<50}" + "".join(f"{100 * statistics.mean(totals[n]):>22.1f} %" for n in names))
    res["mean_loss"] = {n: round(statistics.mean(totals[n]), 4) for n in names}
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
