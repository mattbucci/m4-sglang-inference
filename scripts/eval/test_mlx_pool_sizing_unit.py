#!/usr/bin/env python3
"""CPU unit tests for the MLX pool sizer's reservation of memory outside the pool.

The attention pool shares its budget with the running requests' sliding-window
and recurrent caches and with the radix cache's snapshots of them (issue #51:
gemma4-31b at eight slots with an auto-sized pool hit the OOM guard). Covers:

  * windowed bytes per request from each sliding layer's own head shape, equal
    to what a filled ``WindowedAttentionKVCache`` snapshot really holds;
  * recurrent state elements for Gated DeltaNet and Mamba2 mixers;
  * the plan: live caches per running request, snapshot slots (4 per running
    request with the radix cache on, the explicit count when given, none off);
  * auto-sizing subtracts the reservation; an explicit pool over the budget
    warns; a pool under 4096 tokens per running request warns;
  * the auxiliary pool checks its first snapshot against the reserved bytes.

No server, no GPU work beyond tiny CPU-sized arrays.
"""
from __future__ import annotations

import logging
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "components", "sglang", "python"))

import mlx.core as mx  # noqa: E402
from mlx_lm.models import gpt_oss  # noqa: E402

from sglang.srt.hardware_backend.mlx import model_runner as mr  # noqa: E402
from sglang.srt.hardware_backend.mlx.kv_cache import (  # noqa: E402
    WindowedAttentionKVCache,
    find_attention_layers,
    get_layer_window_sizes,
)
from sglang.srt.hardware_backend.mlx.kv_cache.auxiliary_state import (  # noqa: E402
    MlxAuxiliaryStatePool,
    check_snapshot_bytes,
    snapshot_bytes,
)
from sglang.srt.hardware_backend.mlx.kv_cache.layout import (  # noqa: E402
    MlxModelCacheLayout,
)

WINDOW = 8
KV_HEADS = 2
HEAD_DIM = 16
GIB = 1024**3


def tiny_model():
    args = gpt_oss.ModelArgs(
        num_hidden_layers=4,
        num_local_experts=8,
        num_experts_per_tok=2,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        head_dim=HEAD_DIM,
        num_attention_heads=4,
        num_key_value_heads=KV_HEADS,
        sliding_window=WINDOW,
        rope_theta=150000,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 32.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 4096,
            "truncate": False,
        },
    )
    return gpt_oss.Model(args)


def runner_for(model, *, radix=True, running=4, slots=None, frac=0.5):
    layers, attrs = find_attention_layers(model)
    runner = mr.MlxModelRunner.__new__(mr.MlxModelRunner)
    runner.model = model
    runner.disable_radix_cache = not radix
    runner._cache_layout = MlxModelCacheLayout.from_attention_discovery(
        layers, attrs, layer_window_sizes=get_layer_window_sizes(model)
    )
    runner._snapshot_swa = radix and runner._cache_layout.has_sliding_window_layers
    runner._has_snapshot_state = runner._snapshot_swa
    runner._planned_running = running
    runner._planned_aux_slots = slots
    runner._mem_fraction_static = frac
    runner._max_seq_len = 4096
    return runner


def kv_dtype_size(runner):
    layer = runner._cache_layout.swa_attention_layer_indices[0]
    return runner._attention_kv_config_for_layer(layer)[2].size


def fake_memory(limit, used, available):
    """Patch the three memory readings _compute_pool_size takes."""
    return (
        mock.patch.object(
            mr.mx, "device_info", return_value={"max_recommended_working_set_size": limit}
        ),
        mock.patch.object(mr.mx, "get_active_memory", return_value=used),
        mock.patch.object(
            mr.psutil, "virtual_memory", return_value=SimpleNamespace(available=available)
        ),
    )


class WindowedBytes(unittest.TestCase):
    def test_sum_over_sliding_layers(self):
        runner = runner_for(tiny_model())
        n_swa = len(runner._cache_layout.swa_attention_layer_indices)
        self.assertEqual(n_swa, 2)
        expected = n_swa * 2 * WINDOW * KV_HEADS * HEAD_DIM * kv_dtype_size(runner)
        self.assertEqual(runner._windowed_bytes_per_request(), expected)

    def test_matches_a_filled_snapshot(self):
        """The estimate is what a snapshot of a filled window really holds."""
        runner = runner_for(tiny_model())
        size = kv_dtype_size(runner)
        dtype = {2: mx.bfloat16, 4: mx.float32}[size]
        per_layer = []
        for _ in runner._cache_layout.swa_attention_layer_indices:
            cache = WindowedAttentionKVCache(WINDOW)
            k = mx.zeros((1, KV_HEADS, 3 * WINDOW, HEAD_DIM), dtype=dtype)
            cache.update_and_fetch(k, k)
            per_layer.append(sum(a.nbytes for a in cache.snapshot_state()))
        self.assertEqual(sum(per_layer), runner._windowed_bytes_per_request())

    def test_live_buffer_is_twice_the_window(self):
        """Between prefill chunks the live buffer holds 2 x window (the plan's
        live term); an oversized chunk shrinks back on the next write."""
        cache = WindowedAttentionKVCache(WINDOW)
        big = mx.zeros((1, KV_HEADS, 5 * WINDOW, HEAD_DIM))
        cache.update_and_fetch(big, big)
        one = mx.zeros((1, KV_HEADS, 1, HEAD_DIM))
        for _ in range(3 * WINDOW):
            cache.update_and_fetch(one, one)
        self.assertEqual(cache.keys.shape[2], 2 * WINDOW)


class RecurrentElements(unittest.TestCase):
    def test_gated_delta(self):
        m = SimpleNamespace(
            conv_kernel_size=4, conv_dim=10, num_v_heads=2, head_v_dim=3, head_k_dim=5
        )
        self.assertEqual(mr._recurrent_state_elements(m), (3 * 10, 2 * 3 * 5))

    def test_mamba2(self):
        m = SimpleNamespace(
            conv_kernel_size=4, conv_dim=12, num_heads=3, head_dim=4, ssm_state_size=8
        )
        self.assertEqual(mr._recurrent_state_elements(m), (3 * 12, 3 * 4 * 8))

    def test_unknown(self):
        self.assertIsNone(mr._recurrent_state_elements(SimpleNamespace(conv_dim=4)))
        self.assertIsNone(
            mr._recurrent_state_elements(SimpleNamespace(conv_kernel_size=4, conv_dim=4))
        )

    def test_qwen36_shape(self):
        """Qwen3.6-35B-A3B: 30 DeltaNet layers, 32 v heads x 128 x 128, conv
        8192 wide in bf16, the matrix in float32 -- about 64 MB per request
        (a stored snapshot measures 0.060 GiB)."""
        m = SimpleNamespace(
            conv_kernel_size=4,
            conv_dim=2 * 16 * 128 + 32 * 128,
            num_v_heads=32,
            head_v_dim=128,
            head_k_dim=128,
        )
        conv, matrix = mr._recurrent_state_elements(m)
        per_request = 30 * (conv * 2 + matrix * 4)
        self.assertAlmostEqual(per_request / 1024**3, 0.060, delta=0.001)

    def test_no_auxiliary_layers(self):
        self.assertEqual(runner_for(tiny_model())._recurrent_bytes_per_request(), 0)


class Plan(unittest.TestCase):
    def test_radix_on_default_slots(self):
        runner = runner_for(tiny_model(), running=4)
        w = runner._windowed_bytes_per_request()
        plan = runner._auxiliary_memory_plan()
        self.assertEqual(plan["slots"], 16)
        self.assertEqual(plan["live"], 4 * 2 * w)
        self.assertEqual(plan["per_slot"], w)
        self.assertEqual(plan["snapshots"], 16 * w)

    def test_explicit_slots(self):
        runner = runner_for(tiny_model(), running=2, slots=64)
        plan = runner._auxiliary_memory_plan()
        self.assertEqual(plan["slots"], 64)
        self.assertEqual(plan["snapshots"], 64 * runner._windowed_bytes_per_request())

    def test_radix_off_has_no_snapshots(self):
        runner = runner_for(tiny_model(), radix=False, running=3)
        plan = runner._auxiliary_memory_plan()
        self.assertEqual(plan["snapshots"], 0)
        self.assertEqual(plan["live"], 3 * 2 * runner._windowed_bytes_per_request())

    def test_unset_running_counts_one(self):
        plan = runner_for(tiny_model(), running=None)._auxiliary_memory_plan()
        self.assertEqual(plan["running"], 1)
        self.assertEqual(plan["slots"], 4)

    def test_unknown_recurrent_warns_and_reserves_windows(self):
        runner = runner_for(tiny_model())
        with mock.patch.object(
            mr.MlxModelRunner, "_recurrent_bytes_per_request", return_value=None
        ), self.assertLogs(mr.logger, logging.WARNING):
            plan = runner._auxiliary_memory_plan()
        self.assertEqual(plan["recurrent"], 0)
        self.assertGreater(plan["live"], 0)

    def test_gemma4_31b_arithmetic(self):
        """The issue's figures: 50 sliding layers x 1024 x 16 heads x 256 x
        K,V x bf16 = 0.84 GB per snapshot; four slots, radix on: 6.7 GB live,
        13.4 GB of snapshots."""
        w = 50 * 2 * 1024 * 16 * 256 * 2
        self.assertAlmostEqual(w / 1e9, 0.839, places=3)
        self.assertAlmostEqual(4 * 2 * w / 1e9, 6.71, places=2)
        self.assertAlmostEqual(16 * w / 1e9, 13.42, places=2)


class PoolSize(unittest.TestCase):
    def bytes_per_slot(self, runner):
        n, d, dtype = runner._get_attn_config()
        return 2 * runner._cache_layout.num_full_attention_layers * n * d * dtype.size

    def test_auto_subtracts_reservation(self):
        runner = runner_for(tiny_model(), running=4, frac=0.5)
        limit, used = 8 * GIB, 1 * GIB
        patches = fake_memory(limit, used, 64 * GIB)
        with patches[0], patches[1], patches[2]:
            pool = runner._compute_pool_size(None)
        plan = runner._memory_plan
        budget = int(limit * 0.5) - used
        reserved = plan["live"] + plan["snapshots"]
        self.assertEqual(pool, (budget - reserved) // self.bytes_per_slot(runner))
        with patches[0], patches[1], patches[2]:
            runner._planned_running = 1
            bigger = runner._compute_pool_size(None)
        self.assertGreater(bigger, pool)

    def test_auto_floor_warns(self):
        runner = runner_for(tiny_model(), running=4)
        w = runner._windowed_bytes_per_request()
        # Budget barely above the reservation: the pool falls under 4096
        # tokens per running request.
        reserved = 4 * 2 * w + 16 * w
        limit = 2 * (reserved + 10 * self.bytes_per_slot(runner))
        patches = fake_memory(limit, 0, 64 * GIB)
        with patches[0], patches[1], patches[2], self.assertLogs(
            mr.logger, logging.WARNING
        ) as logs:
            pool = runner._compute_pool_size(None)
        self.assertEqual(pool, 256)
        self.assertTrue(any("per running request" in line for line in logs.output))

    def test_explicit_over_budget_warns_and_keeps_size(self):
        runner = runner_for(tiny_model(), running=4)
        patches = fake_memory(GIB, int(0.49 * GIB), 64 * GIB)
        with patches[0], patches[1], patches[2], self.assertLogs(
            mr.logger, logging.WARNING
        ) as logs:
            self.assertEqual(runner._compute_pool_size(100_000), 100_000)
        self.assertTrue(any("over the" in line for line in logs.output))

    def test_explicit_within_budget_is_quiet(self):
        runner = runner_for(tiny_model(), running=1)
        patches = fake_memory(64 * GIB, GIB, 64 * GIB)
        with patches[0], patches[1], patches[2], self.assertNoLogs(
            mr.logger, logging.WARNING
        ):
            self.assertEqual(runner._compute_pool_size(1024), 1024)

    def test_native_cache_mode_unchanged(self):
        runner = runner_for(tiny_model())
        runner._native_cache_only = True
        self.assertEqual(runner._compute_pool_size(None), 262144)
        self.assertEqual(runner._compute_pool_size(5000), 5000)


class SnapshotCheck(unittest.TestCase):
    def snapshot(self, tokens):
        pool = MlxAuxiliaryStatePool(size=4, device="cpu")
        cache = WindowedAttentionKVCache(WINDOW)
        k = mx.zeros((1, KV_HEADS, tokens, HEAD_DIM))
        cache.update_and_fetch(k, k)
        pool.store_cache(1, [cache], [0])
        return pool, pool._snapshots[1]

    def test_bytes(self):
        _, snap = self.snapshot(3 * WINDOW)
        self.assertEqual(snapshot_bytes(snap), 2 * WINDOW * KV_HEADS * HEAD_DIM * 4)

    def test_excess_warns(self):
        _, snap = self.snapshot(3 * WINDOW)
        with self.assertLogs("sglang.srt.hardware_backend.mlx.kv_cache.auxiliary_state", logging.WARNING):
            check_snapshot_bytes(snap, 100)

    def test_partial_window_is_quiet(self):
        _, snap = self.snapshot(2)
        expected = 2 * WINDOW * KV_HEADS * HEAD_DIM * 4
        with self.assertNoLogs(
            "sglang.srt.hardware_backend.mlx.kv_cache.auxiliary_state", logging.WARNING
        ):
            check_snapshot_bytes(snap, expected)

    def test_pool_checks_first_store_once(self):
        pool = MlxAuxiliaryStatePool(size=4, device="cpu")
        pool.expected_slot_bytes = 1
        cache = WindowedAttentionKVCache(WINDOW)
        k = mx.zeros((1, KV_HEADS, WINDOW, HEAD_DIM))
        cache.update_and_fetch(k, k)
        name = "sglang.srt.hardware_backend.mlx.kv_cache.auxiliary_state"
        with self.assertLogs(name, logging.WARNING):
            pool.store_cache(1, [cache], [0])
        with self.assertNoLogs(name, logging.INFO):
            pool.store_cache(2, [cache], [0])


if __name__ == "__main__":
    unittest.main(verbosity=1)
