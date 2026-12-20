#!/usr/bin/env python3
"""Unit test for patch 096 (Qwen3.6's MoE block on a decode row in patch 090's two kernels,
after patches 030 and 032's routing; qwen4_moe_kernels.patch_qwen36_moe). Random weights at
Qwen3.6-35B-A3B's widths (hidden 2048, expert and shared expert 512, top 8; 64 experts instead
of 256 to keep it small), 4-bit experts and an 8-bit router and shared-expert gate as in
mlx-community/Qwen3.6-35B-A3B-4bit, no download, no server.

  1. Decode rows: the kernels give the qwen36 preset's block (030's routing and combine
     behind 032's folded gates) bit for bit, over sixteen inputs at three scales; and stay
     near mlx-vlm's stock block (whose routing and combine round differently).
  2. Scope: several rows, a verify forward (``target_verify``), a batch of two, unquantized
     experts and a training module take the block's own forward.
  3. Swap: patch_qwen36_moe swaps the block (also on top of patch 030), is idempotent, and
     leaves the swapped-from call reachable; patch_qwen4_moe leaves it alone.

  python scripts/eval/test_qwen36_moe_kernels_unit.py   (sglang-100 env)
"""
import copy
import importlib.util
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

if importlib.util.find_spec("mlx_vlm.models.qwen3_5_moe") is None:
    print("SKIP: this env's mlx-vlm has no qwen3_5_moe (run in sglang-100)")
    raise SystemExit(0)

from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen4_moe_kernels as mk  # noqa: E402
from sglang.srt.hardware_backend.mlx.fused_linears import patch_fused_decode_linears  # noqa: E402
from sglang.srt.hardware_backend.mlx.moe.fused_router import patch_moe_blocks_with_fused_router  # noqa: E402

fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    detail = "" if cond else str(detail)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")


ARGS = SimpleNamespace(num_experts_per_tok=8, hidden_size=2048, num_experts=64, moe_intermediate_size=512,
                       shared_expert_intermediate_size=512)
GATES = ("gate", "shared_expert_gate")


def build(seed, quantize=True):
    mx.random.seed(seed)
    m = Qwen3_5MoeSparseMoeBlock(ARGS)
    params = [(k, (mx.random.normal(v.shape) * 0.03).astype(mx.bfloat16)) for k, v in tree_flatten(m.parameters())]
    m.load_weights(params)
    if quantize:
        nn.quantize(m, group_size=64, bits=8, class_predicate=lambda p, mod: p in GATES)
        nn.quantize(m, group_size=64, bits=4,
                    class_predicate=lambda p, mod: p not in GATES and hasattr(mod, "to_quantized"))
    m.eval()
    mx.eval(m.parameters())
    return m


def max_diff(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


def rel_to(y, base):
    return max_diff(y, base) / max(float(mx.max(mx.abs(base.astype(mx.float32)))), 1e-6)


def holder_of(block):
    h = nn.Module()
    h.layers = [block]
    return h


def preset(holder):
    """The qwen36 preset's MoE path before this patch: 030's routing and combine, 032's fold."""
    patch_moe_blocks_with_fused_router(holder)
    patch_fused_decode_linears(holder)
    return holder


def row(scale=1.0, rows=1, batch=1):
    return (mx.random.normal((batch, rows, 2048)) * scale).astype(mx.bfloat16)


print("1. decode rows")
base = build(0)
stock = copy.deepcopy(base)
ref = preset(holder_of(copy.deepcopy(base))).layers[0]
kern = preset(holder_of(copy.deepcopy(base)))
check("patch swaps the block", mk.patch_qwen36_moe(kern) == 1)
kern = kern.layers[0]
exact, worst, stock_worst = True, 0.0, 0.0
for i in range(16):
    x = row((0.5, 2.0, 8.0)[i % 3])
    want, got, base_out = ref(x, False), kern(x, False), stock(x)
    mx.eval(want, got, base_out)
    exact = exact and bool(mx.array_equal(got, want))
    worst = max(worst, max_diff(got, want))
    stock_worst = max(stock_worst, rel_to(got, base_out))
check("sixteen rows bit-identical to the 030 + 032 path", exact, f"max diff {worst}")
check("within 2 % of mlx-vlm's stock block (relative to its largest output)", stock_worst < 0.02, stock_worst)
launch = kern.__dict__["_sglang_moe_launches"].get((mx.bfloat16, 2048, 1))
check("the kernel path ran, without the shared-gate row", launch not in (None, False) and not launch.has_eg)
x = row()
check("called without target_verify, the same rows", bool(mx.array_equal(kern(x), ref(x))))

print("2. scope")
xs = row(rows=3)
check("several rows take the block's forward", mk.moe_decode(kern, xs) is None)
check("several rows through the swapped class match the 030 path", bool(mx.array_equal(kern(xs, False), ref(xs, False))))
x = row()
check("a verify forward takes the block's forward",
      bool(mx.array_equal(kern(x, True), ref(x, True))) and bool(mx.array_equal(kern(x, True), stock(x, True))))
check("a batch of two takes the block's forward", mk.moe_decode(kern, row(batch=2)) is None)
plain = build(1, quantize=False)
check("unquantized experts take the block's forward", mk.moe_decode(plain, row()) is None)
check("one launch per dtype and width", len(kern.__dict__["_sglang_moe_launches"]) == 1, kern.__dict__["_sglang_moe_launches"])
kern.train()
check("a training module takes the block's forward", bool(mx.array_equal(kern(x), stock(x))))
kern.eval()

print("3. swap")
alone = holder_of(copy.deepcopy(base))
check("patch_qwen4_moe leaves the block alone", mk.patch_qwen4_moe(alone) == 0)
check("patch swaps a stock block", mk.patch_qwen36_moe(alone) == 1)
check("patch is idempotent", mk.patch_qwen36_moe(alone) == 1)
x = row()
check("a stock block through the kernels stays near mlx-vlm", rel_to(alone.layers[0](x), stock(x)) < 0.02)
check("the swapped-from call is reachable", bool(mx.array_equal(alone.layers[0]._sglang_moe_base_call(x), stock(x))))

print("4. verify rows (patch 097)")
mk.VERIFY_ROWS = True
try:
    for rows in (2, 3, 4):
        same, n, worst = 0, 0, 0.0
        for i in range(4):
            xs = row((0.5, 2.0, 8.0, 1.0)[i], rows=rows)
            got, stock = kern(xs, False), ref(xs, False)
            for r in range(rows):
                one = ref(xs[:, r:r + 1], False)
                mx.eval(got, stock, one)
                n += 1
                same += bool(mx.array_equal(got[:, r:r + 1], one))
            worst = max(worst, rel_to(got, stock))
        check(f"{rows} rows: each row bit-identical to the one-row block", same == n, f"{same}/{n}")
        check(f"{rows} rows: within 1 % of the 030 several-row block", worst < 0.01, worst)
    check("the several-row launch ran", kern.__dict__["_sglang_moe_launches"].get((mx.bfloat16, 2048, 3)) not in (None, False))
    check("five rows take the block's forward", mk.moe_decode(kern, row(rows=5)) is None)
finally:
    mk.VERIFY_ROWS = False
check("without the flag several rows take the block's forward", mk.moe_decode(kern, row(rows=3)) is None)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    raise SystemExit(1)
