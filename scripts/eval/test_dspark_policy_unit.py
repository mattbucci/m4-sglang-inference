#!/usr/bin/env python3
"""CPU unit tests for DSpark's adaptive draft count (issue #50).

  * the cost table reproduces the measured verify costs and interpolates
    between rows and log depths;
  * with the greedy prior at 1K the policy picks 3 drafts, which is what the
    served sweep found (3 > 4 > 5 > plain);
  * sampled acceptance moves the choice to fewer drafts; collapsed acceptance
    to none, with a one-draft probe every probe_every steps;
  * observations only count positions that were tried;
  * room caps the choice;
  * change 101: a request tries one draft past its best count while that position, read
    optimistically, would pay, and waits longer after each try that fails; a request
    drafting nothing probes less often the further one draft is from paying, and again
    at once after a probe that kept its draft.

SGLANG_PYTHON_TREE points at another sglang python tree (the patch replay).
"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ.get("SGLANG_PYTHON_TREE") or os.path.join(ROOT, "components", "sglang", "python"))

from sglang.srt.hardware_backend.mlx.dspark_policy import (  # noqa: E402
    GREEDY_RUN_RATES,
    INKLING2_FORWARD_MS,
    CostTable,
    DraftPolicy,
    conditional_rates,
    gemma4_moe_policy,
    inkling2_policy,
    qwen4_policy,
    qwen36_moe_policy,
)


def feed(policy, req, rates, steps, drafted):
    """Feed deterministic verifies whose acceptance follows conditional ``rates``
    in expectation: an accepted prefix of each length in proportion."""
    import random

    rng = random.Random(0)
    for _ in range(steps):
        accepted = 0
        for a in rates[:drafted]:
            if rng.random() < a:
                accepted += 1
            else:
                break
        policy.observe(req, drafted=drafted, accepted=accepted)


class Cost(unittest.TestCase):
    def setUp(self):
        self.cost = CostTable(INKLING2_FORWARD_MS, 1.2)

    def test_measured_points(self):
        for depth, row in INKLING2_FORWARD_MS.items():
            for rows, ms in row.items():
                self.assertAlmostEqual(self.cost.forward_ms(rows, depth), ms)

    def test_row_interpolation(self):
        self.assertAlmostEqual(self.cost.forward_ms(3, 1024), (42.1 + 58.6) / 2)

    def test_log_depth_interpolation(self):
        mid = int((1024 * 32768) ** 0.5)  # halfway in log depth
        self.assertAlmostEqual(self.cost.forward_ms(1, mid), (34.0 + 41.3) / 2, places=2)

    def test_clamped_outside(self):
        self.assertAlmostEqual(self.cost.forward_ms(1, 10), 34.0)
        self.assertAlmostEqual(self.cost.forward_ms(1, 10**6), 67.3)

    def test_draft_cost(self):
        self.assertAlmostEqual(self.cost.step_ms(3, 1024), 58.6 + 3.6)
        self.assertAlmostEqual(self.cost.step_ms(0, 1024), 34.0)


class Choice(unittest.TestCase):
    def test_conditional_rates(self):
        a = conditional_rates((0.8, 0.4, 0.2))
        self.assertAlmostEqual(a[0], 0.8)
        self.assertAlmostEqual(a[1], 0.5)
        self.assertAlmostEqual(a[2], 0.5)

    def test_prior_expected_tokens(self):
        p = inkling2_policy(7)
        self.assertAlmostEqual(p.expected_tokens("r", 3), 1 + 0.83 + 0.65 + 0.48)
        self.assertAlmostEqual(p.expected_tokens("r", 0), 1.0)

    def test_greedy_prior_at_1k_picks_three(self):
        """The served 1K sweep: 3 drafts 42.3 tok/s > 4: 40.1 > 5: 37.4 > plain 30.6."""
        p = inkling2_policy(7)
        scores = p.scores("r", depth=1024)
        self.assertEqual(p.choose("r", depth=1024), 3)
        self.assertGreater(scores[3], scores[4])
        self.assertGreater(scores[4], scores[5])
        self.assertGreater(scores[5], scores[0])

    def test_sampled_acceptance_drafts_fewer(self):
        p = inkling2_policy(7)
        # The omp cell keeps ~43 % of drafted tokens at k = 3.
        sampled = (0.62, 0.5, 0.45, 0.4, 0.4, 0.4, 0.4)
        feed(p, "r", sampled, steps=400, drafted=7)
        self.assertLess(p.choose("r", depth=1024), 3)

    def test_collapse_then_probe(self):
        p = inkling2_policy(7)
        p.probe_every = 5
        feed(p, "r", (0.0,) * 7, steps=300, drafted=1)
        picks = [p.choose("r", depth=1024) for _ in range(10)]
        self.assertEqual(picks, [0, 0, 0, 0, 1, 0, 0, 0, 0, 1])

    def test_recovers_after_collapse(self):
        p = inkling2_policy(7)
        feed(p, "r", (0.0,) * 7, steps=200, drafted=1)
        self.assertEqual(p.choose("r", depth=1024), 0)
        feed(p, "r", (0.95,) * 7, steps=300, drafted=1)
        self.assertGreater(p.choose("r", depth=1024), 0)

    def test_room_caps(self):
        p = inkling2_policy(7)
        self.assertEqual(p.choose("r", depth=1024, room=1), 1)
        self.assertEqual(p.choose("r", depth=1024, room=0), 0)

    def test_one_draft_nearly_free_at_depth(self):
        """At 128K the second row costs 1 ms (67.3 -> 68.3), so low acceptance
        that drafts nothing at 1K still drafts one token there. Rows past four
        get dearer at depth (the 4-row kernel reads K/V twice), so high
        acceptance does not draft more at 128K than at 1K."""
        p = inkling2_policy(7)
        feed(p, "low", (0.15,) * 7, steps=400, drafted=1)
        self.assertEqual(p.choose("low", depth=1024), 0)
        self.assertEqual(p.choose("low", depth=131072), 1)
        feed(p, "high", (0.9,) * 7, steps=400, drafted=7)
        self.assertLessEqual(p.choose("high", depth=131072), p.choose("high", depth=1024))

    def test_requests_are_separate(self):
        p = inkling2_policy(7)
        feed(p, "a", (0.0,) * 7, steps=300, drafted=3)
        self.assertEqual(p.choose("a", depth=1024), 0)
        self.assertEqual(p.choose("b", depth=1024), 3)
        p.forget("a")
        self.assertEqual(p.choose("a", depth=1024), 3)


class GemmaMoe(unittest.TestCase):
    """Gemma 4 MoE: a verify row costs two thirds of a plain step."""

    def test_starts_drafting(self):
        p = gemma4_moe_policy(2)
        self.assertGreaterEqual(p.choose("r", depth=1000), 1)

    def test_low_acceptance_stops_and_probes(self):
        p = gemma4_moe_policy(2)
        feed(p, "r", (0.4, 0.4), steps=60, drafted=1)
        picks = [p.choose("r", depth=8000) for _ in range(16)]
        self.assertEqual(picks.count(0), 14)
        self.assertEqual(picks.count(1), 2)

    def test_high_acceptance_takes_two(self):
        p = gemma4_moe_policy(2)
        feed(p, "r", (0.98, 0.95), steps=60, drafted=2)
        for depth in (1000, 8000, 28000):
            self.assertEqual(p.choose("r", depth=depth), 2)

    def test_prose_acceptance_takes_one(self):
        p = gemma4_moe_policy(2)
        feed(p, "r", (0.78, 0.5), steps=200, drafted=2)
        self.assertEqual(p.choose("r", depth=1000), 1)

    def test_one_draft_cap(self):
        p = gemma4_moe_policy(1)
        feed(p, "r", (0.98,), steps=60, drafted=1)
        self.assertEqual(p.choose("r", depth=1000), 1)


class Qwen36Moe(unittest.TestCase):
    """Qwen3.6-35B-A3B's MTP head (patch 095): two drafts to 8K, past it a drafting forward grows."""

    def test_prior_takes_two_short_and_one_deep(self):
        p = qwen36_moe_policy(2)
        for depth in (500, 4000, 8000):
            self.assertEqual(p.choose(f"r{depth}", depth=depth), 2)
        self.assertEqual(p.choose("deep", depth=30000), 1)

    def test_prose_acceptance_takes_one(self):
        p = qwen36_moe_policy(2)
        feed(p, "r", (0.75, 0.4), steps=200, drafted=2)
        self.assertEqual(p.choose("r", depth=4000), 1)

    def test_low_acceptance_stops(self):
        p = qwen36_moe_policy(2)
        feed(p, "r", (0.4, 0.3), steps=200, drafted=1)
        picks = [p.choose("r", depth=8000) for _ in range(16)]
        self.assertGreaterEqual(picks.count(0), 14)


class Observe(unittest.TestCase):
    def test_counts_tried_positions_only(self):
        p = DraftPolicy(max_drafts=4, cost=CostTable(INKLING2_FORWARD_MS, 1.2), decay=1.0)
        p.observe("r", drafted=3, accepted=1)
        s = p._state("r")
        self.assertEqual(s.trials, [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(s.accepts, [1.0, 0.0, 0.0, 0.0])
        p.observe("r", drafted=3, accepted=3)
        self.assertEqual(s.trials, [2.0, 2.0, 1.0, 0.0])
        self.assertEqual(s.accepts, [2.0, 1.0, 1.0, 0.0])

    def test_no_drafts_no_update(self):
        p = inkling2_policy(3)
        p.observe("r", drafted=0, accepted=0)
        self.assertEqual(p.rates("r"), p.prior[:3])

    def test_prior_padded(self):
        p = DraftPolicy(max_drafts=9, cost=CostTable(INKLING2_FORWARD_MS, 1.2))
        self.assertEqual(len(p.prior), 9)
        self.assertEqual(p.prior[8], conditional_rates(GREEDY_RUN_RATES)[-1])


class Chain(unittest.TestCase):
    """may_chain / advance (patch 092): a chained undrafted step counts toward the
    probe interval, and the step before a probe ends the chain."""

    def collapsed(self):
        p = qwen4_policy(3)
        feed(p, "r", (0.0,) * 3, steps=300, drafted=1)
        self.assertEqual(p.choose("r", depth=1024), 0)
        return p

    def test_may_chain_changes_nothing(self):
        p = self.collapsed()
        before = p._state("r").steps_since_draft
        self.assertTrue(p.may_chain("r", depth=1024))
        self.assertEqual(p._state("r").steps_since_draft, before)

    def test_chain_ends_before_the_probe(self):
        p = self.collapsed()
        chained = 0
        while p.may_chain("r", depth=1024):
            p.advance("r")
            chained += 1
        # One choose (above) and the chained steps fill the interval but its last step,
        # which the next choose takes as the probe.
        self.assertEqual(1 + chained, p.probe_every - 1)
        self.assertEqual(p.choose("r", depth=1024), 1)

    def test_drafting_request_does_not_chain(self):
        p = qwen4_policy(3)
        self.assertFalse(p.may_chain("r", depth=1024))

    def test_step_cost_override(self):
        os.environ["SGLANG_MLX_QWEN4_STEP_MS"] = '{"1024": {"1": 10.0, "2": 20.0}}'
        try:
            self.assertEqual(qwen4_policy(1).cost.forward_ms(1, 1024), 10.0)
        finally:
            del os.environ["SGLANG_MLX_QWEN4_STEP_MS"]
        self.assertNotEqual(qwen4_policy(1).cost.forward_ms(1, 1024), 10.0)


# Served Qwen4 costs with the bounded head (benchmarks/perf/2026-12-20/qwen4-deep-serving/fitb.txt).
FITTED = {
    479: {1: 11.6, 2: 16.6, 3: 20.1, 4: 24.1},
    121606: {1: 13.4, 2: 22.5, 3: 26.6, 4: 30.9},
}
QWEN4_PRIOR = conditional_rates((0.85, 0.53, 0.18))


def explorer(**kw):
    fields = dict(optimism=16.0, backoff=10.0, burst=True)
    fields.update(kw)
    return DraftPolicy(max_drafts=3, cost=CostTable(FITTED, 2.5), prior=QWEN4_PRIOR, **fields)


def drive(policy, rates, steps, depth=479, seed=0):
    """Run ``steps`` decode steps against conditional acceptance ``rates``; the counts chosen."""
    import random

    rng = random.Random(seed)
    chosen = []
    for _ in range(steps):
        k = policy.choose("r", depth=depth)
        chosen.append(k)
        accepted = 0
        for a in rates[:k]:
            if rng.random() >= a:
                break
            accepted += 1
        policy.observe("r", drafted=k, accepted=accepted)
    return chosen


class Explore(unittest.TestCase):
    """Change 101: the policy finds what a request's deeper drafts are worth."""

    def test_off_by_default(self):
        p = DraftPolicy(max_drafts=3, cost=CostTable(FITTED, 2.5), prior=QWEN4_PRIOR)
        self.assertEqual((p.optimism, p.backoff, p.burst), (0.0, 0.0, False))
        # With these costs the prior picks one draft, and nothing ever tries a second.
        self.assertEqual(set(drive(p, (1.0, 1.0, 1.0), steps=200)), {1})

    def test_reaches_the_drafts_a_request_accepts(self):
        chosen = drive(explorer(), (1.0, 1.0, 1.0), steps=60)
        self.assertEqual(chosen[0], 2)
        self.assertEqual(set(chosen[-20:]), {3})
        self.assertLess(chosen.index(3), 30)

    def test_a_failed_try_waits_longer_each_time(self):
        p = explorer()
        chosen = drive(p, (1.0, 0.0, 0.0), steps=260)
        tries = [i for i, k in enumerate(chosen) if k == 2]
        gaps = [b - a for a, b in zip(tries, tries[1:])]
        self.assertEqual(set(chosen) - {1, 2}, set())
        self.assertEqual(gaps[:5], [5, 9, 17, 33, 65])
        self.assertLessEqual(max(gaps), p.reach_wait_max + 1)
        self.assertLessEqual(len(tries), 8)

    def test_a_kept_try_takes_one_failure_back(self):
        p = explorer()
        s = p._state("r")
        p.choose("r", depth=479)
        s.reached, s.reach_fails = 2, 3
        p.observe("r", drafted=2, accepted=2)
        self.assertEqual((s.reach_fails, s.reach_wait, s.reached), (2, 0, 0))
        s.reached = 2
        p.observe("r", drafted=2, accepted=1)
        self.assertEqual((s.reach_fails, s.reach_wait), (3, 16))

    def test_an_untried_position_says_nothing(self):
        p = explorer()
        s = p._state("r")
        s.reached, s.reach_fails = 3, 1
        # The second draft was rejected, so the third (the try) was never compared.
        p.observe("r", drafted=3, accepted=1)
        self.assertEqual((s.reach_fails, s.reach_wait), (1, 0))

    def test_probe_interval_grows_with_the_deficit(self):
        p = explorer(burst=False)
        feed(p, "r", (0.0,) * 3, steps=300, drafted=1)
        scores = p.scores("r", depth=121606)
        deficit = 1 - scores[1] / scores[0]
        self.assertGreater(deficit, 0.4)
        self.assertEqual(p._probe_interval(scores), int(16 * (1 + 10 * deficit)))
        near = [1.0, 0.99]
        self.assertEqual(p._probe_interval(near), 17)
        self.assertEqual(explorer(backoff=0.0)._probe_interval(scores), 16)

    def test_chain_follows_the_longer_interval(self):
        p = explorer(burst=False)
        feed(p, "r", (0.0,) * 3, steps=300, drafted=1)
        interval = p._probe_interval(p.scores("r", depth=121606))
        self.assertEqual(p.choose("r", depth=121606), 0)
        chained = 0
        while p.may_chain("r", depth=121606):
            p.advance("r")
            chained += 1
        self.assertEqual(1 + chained, interval - 1)
        self.assertEqual(p.choose("r", depth=121606), 1)

    def test_a_kept_probe_is_followed_by_another(self):
        p = explorer()
        feed(p, "r", (0.0,) * 3, steps=300, drafted=1)
        self.assertEqual(p.choose("r", depth=121606), 0)
        p.observe("r", drafted=1, accepted=1)
        self.assertFalse(p.may_chain("r", depth=121606))
        self.assertEqual(p.choose("r", depth=121606), 1)
        p.observe("r", drafted=1, accepted=0)
        self.assertTrue(p.may_chain("r", depth=121606))
        self.assertEqual(p.choose("r", depth=121606), 0)

    def test_env_prior(self):
        os.environ["SGLANG_MLX_QWEN4_DRAFT_POLICY"] = '{"prior": [0.9, 0.8, 0.7]}'
        try:
            self.assertEqual(qwen4_policy(3).prior, (0.9, 0.8, 0.7))
        finally:
            del os.environ["SGLANG_MLX_QWEN4_DRAFT_POLICY"]
        self.assertEqual(len(qwen4_policy(3).prior), 3)
        self.assertNotEqual(qwen4_policy(3).prior, (0.9, 0.8, 0.7))

    def test_env_fields(self):
        os.environ["SGLANG_MLX_QWEN4_DRAFT_POLICY"] = '{"optimism": 12, "burst": true}'
        try:
            p = qwen4_policy(3)
            self.assertEqual((p.optimism, p.burst), (12, True))
        finally:
            del os.environ["SGLANG_MLX_QWEN4_DRAFT_POLICY"]

    def test_qwen36_floor(self):
        """probe_every 1 never drops below one draft, whatever is rejected; room still caps it."""
        from sglang.srt.hardware_backend.mlx.dspark_policy import qwen36_moe_policy

        def counts(p):
            out = []
            for _ in range(60):
                out.append(p.choose("r", 7583, 1, 2))
                if out[-1]:
                    p.observe("r", out[-1], 0)
            return out

        self.assertIn(0, counts(qwen36_moe_policy(2)))
        os.environ["SGLANG_MLX_QWEN36_DRAFT_POLICY"] = '{"probe_every": 1}'
        try:
            p = qwen36_moe_policy(2)
        finally:
            del os.environ["SGLANG_MLX_QWEN36_DRAFT_POLICY"]
        self.assertGreaterEqual(min(counts(p)), 1)
        self.assertFalse(p.may_chain("r", 7583, 1, 2))
        self.assertEqual(p.choose("r", 7583, 1, 0), 0)


class RunnerPropose(unittest.TestCase):
    """_dspark_propose asks the policy for the count, capped by the room left
    in the verify block; no policy keeps the fixed count."""

    def runner(self, policy):
        from types import SimpleNamespace

        from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner

        calls = []
        ctx = SimpleNamespace(fed=9, propose=lambda anchor, count: calls.append(count) or [7] * count)
        r = MlxModelRunner.__new__(MlxModelRunner)
        r._dspark_ctx = {"r": ctx}
        r._dspark_drafts = 3
        r._lookup_rows = 7
        r._dspark_policy = policy
        return r, calls

    def test_fixed(self):
        r, calls = self.runner(None)
        self.assertEqual(r._dspark_propose("r", list(range(10)), room=6), [7, 7, 7])
        self.assertEqual(calls, [3])

    def test_policy(self):
        p = inkling2_policy(6)
        r, calls = self.runner(p)
        self.assertEqual(len(r._dspark_propose("r", list(range(10)), room=6)), 3)
        self.assertEqual(len(r._dspark_propose("r", list(range(10)), room=2)), 2)
        feed(p, "r", (0.0,) * 7, steps=300, drafted=1)
        self.assertEqual(r._dspark_propose("r", list(range(10)), room=6), [])
        self.assertEqual(calls, [3, 2])

    def test_context_behind(self):
        r, calls = self.runner(inkling2_policy(6))
        self.assertEqual(r._dspark_propose("r", list(range(5)), room=6), [])
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
