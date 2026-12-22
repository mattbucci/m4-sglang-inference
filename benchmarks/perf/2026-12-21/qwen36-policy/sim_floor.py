#!/usr/bin/env python3
"""Replay of the adaptive policy with a floor of one draft (it picks one or two, never none), on the
profiles of this run, at the break cost measured on Qwen4 and at none.  python3 sim_floor.py | tee sim-floor.txt"""
import argparse
import sim as here

dp, sim, HERE = here.dp, here.sim, here.HERE


class Floor:
    """``policy`` with at least one draft wherever there is room for one."""
    def __init__(self, policy):
        self.policy = policy

    def choose(self, rid, at, rows, room):
        return min(room, max(1, self.policy.choose(rid, at, rows, room)))

    def observe(self, *a):
        self.policy.observe(*a)

    def forget(self, rid):
        self.policy.forget(rid)


profile = HERE / "profile-turns.jsonl"
fitted = sim.load_table(str(HERE / "fit-table.json"))
rates = here.measured_rates(profile)
cost = dp.CostTable(fitted, 2.5)
for scale in (1.0, 0.0):
    print(f"## break scale {scale:g}")
    policies = {
        "shipped": dp.qwen36_moe_policy(2),
        "shipped, floor 1": Floor(dp.qwen36_moe_policy(2)),
        "refitted, floor 1": Floor(dp.DraftPolicy(max_drafts=2, cost=cost, prior=rates[:2])),
    }
    sim.trace_report(argparse.Namespace(
        world="fit-table.json", break_scale=scale, out=None,
        trace=[f"{n}={profile}:{HERE / f'turns-{n}.json'}"
               for n in ("greedy-on", "defaults-on", "greedy-off", "defaults-off")]), cost, policies)
