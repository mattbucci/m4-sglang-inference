#!/usr/bin/env python3
"""Unit test for patch 090 (Qwen4's MoE block on a decode row in two kernels after the
router, qwen4_moe_kernels.py). Random weights at Qwen4's widths (hidden 2048, expert
and shared expert 512, top 8; 64 experts instead of 256 to keep it small), 4-bit experts,
a bf16 router, no download, no server.

  1. Decode rows: the kernels give patch 030's MoE block with patch 086's shared-expert
     fold bit for bit, over sixteen inputs at three scales; and stay near mlx-lm's stock
     block (whose routing and combine round differently).
  2. Scope: several rows, a batch of two, unquantized experts and a training module take
     the stock forward; one launch is built per dtype and width.
  3. Swap: patch_qwen4_moe swaps the block (also on top of patch 030), is idempotent,
     and leaves the swapped-from call reachable.

  python scripts/eval/test_qwen4_moe_kernels_unit.py   (sglang-100-qwen4 env)
"""
import copy
import importlib.util
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

if importlib.util.find_spec("mlx_lm.models.qwen4_exp") is None:
    print("SKIP: this env's mlx-lm has no qwen4_exp (run in sglang-100-qwen4)")
    raise SystemExit(0)

from mlx_lm.models.qwen4_exp.layers import SparseMoeBlock  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen4_moe_kernels as mk  # noqa: E402
from sglang.srt.hardware_backend.mlx.moe.fused_router import patch_moe_blocks_with_fused_router  # noqa: E402
from sglang.srt.hardware_backend.mlx.qwen4_step import patch_qwen4_linear_groups  # noqa: E402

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


def build(seed, quantize=True):
    mx.random.seed(seed)
    m = SparseMoeBlock(ARGS)
    params = [(k, (mx.random.normal(v.shape) * 0.03).astype(mx.bfloat16)) for k, v in tree_flatten(m.parameters())]
    m.load_weights(params)
    if quantize:
        # The router stays bf16, as in mlx-community/Qwen4-35B-A3B-4bit.
        nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, mod: p != "gate" and hasattr(mod, "to_quantized"))
    m.eval()
    mx.eval(m.parameters())
    return m


def max_diff(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


def preset(holder):
    """The qwen4 preset's MoE path before this patch: 030's routing and combine, 086's fold."""
    patch_moe_blocks_with_fused_router(holder)
    patch_qwen4_linear_groups(holder)
    return holder


def holder_of(block):
    h = nn.Module()
    h.layers = [block]
    return h


print("1. decode rows")
base = build(0)
stock = copy.deepcopy(base)
ref = preset(holder_of(copy.deepcopy(base))).layers[0]
kern = preset(holder_of(copy.deepcopy(base)))
check("patch swaps the block", mk.patch_qwen4_moe(kern) == 1)
kern = kern.layers[0]
exact = True
worst = 0.0
stock_worst = 0.0
for i in range(16):
    scale = (0.5, 2.0, 8.0)[i % 3]
    x = (mx.random.normal((1, 1, 2048)) * scale).astype(mx.bfloat16)
    want = ref(x)
    got = kern(x)
    base_out = stock(x)
    mx.eval(want, got, base_out)
    exact = exact and bool(mx.array_equal(got, want))
    worst = max(worst, max_diff(got, want))
    rel = max_diff(got, base_out) / max(float(mx.max(mx.abs(base_out.astype(mx.float32)))), 1e-6)
    stock_worst = max(stock_worst, rel)
check("sixteen rows bit-identical to the 030 + 086 path", exact, f"max diff {worst}")
check("within 2 % of mlx-lm's stock block (relative to its largest output)", stock_worst < 0.02, stock_worst)
check("the kernel path ran", kern.__dict__["_sglang_moe_launches"].get((mx.bfloat16, 2048, 1)) not in (None, False))

print("2. scope")
xs = mx.random.normal((1, 3, 2048)).astype(mx.bfloat16)
check("several rows take the stock forward", mk.moe_decode(kern, xs) is None)
check("several rows through the swapped class match the 030 path",
      bool(mx.array_equal(kern(xs), ref(xs))))
check("a batch of two takes the stock forward", mk.moe_decode(kern, mx.random.normal((2, 1, 2048)).astype(mx.bfloat16)) is None)
plain = build(1, quantize=False)
check("unquantized experts take the stock forward", mk.moe_decode(plain, mx.random.normal((1, 1, 2048)).astype(mx.bfloat16)) is None)
check("one launch per dtype and width", len(kern.__dict__["_sglang_moe_launches"]) == 1, kern.__dict__["_sglang_moe_launches"])
kern.train()
x = mx.random.normal((1, 1, 2048)).astype(mx.bfloat16)
check("a training module takes the stock forward", bool(mx.array_equal(kern(x), stock(x))))
kern.eval()

print("3. swap")
alone = holder_of(copy.deepcopy(base))
check("patch swaps a stock block", mk.patch_qwen4_moe(alone) == 1)
check("patch is idempotent", mk.patch_qwen4_moe(alone) == 1)
x = mx.random.normal((1, 1, 2048)).astype(mx.bfloat16)
y = alone.layers[0](x)
check("a stock block through the kernels stays near mlx-lm",
      max_diff(y, stock(x)) / max(float(mx.max(mx.abs(stock(x).astype(mx.float32)))), 1e-6) < 0.02)
check("the swapped-from call is reachable", bool(mx.array_equal(alone.layers[0]._sglang_moe_base_call(x), stock(x))))

print("4. router and verify rows (patch 097)")
# The router kernel at the checkpoint's 256 x 2048: chosen over a float32 copy, and every row of
# a several-row call equals the one-row float32 matmul (this test's 64-expert router tiles
# differently in MLX, fails the check and keeps the copy).
gate = nn.Module()
gate.gate = nn.Linear(2048, 256, bias=False)
gate.gate.weight = (mx.random.normal((256, 2048)) * 0.03).astype(mx.bfloat16)
check("a 256 x 2048 bf16 router takes the kernel", mk._router(gate) == "kernel")
check("a 64-expert router keeps a float32 copy", not isinstance(mk._router(base), str))
rows_equal = True
for rows in (1, 2, 3, 4):
    xs = (mx.random.normal((1, rows, 2048)) * 3).astype(mx.bfloat16)
    got = mk._router_logits(gate.gate.weight, xs)
    for r in range(rows):
        want = xs[:, r:r + 1].astype(mx.float32) @ gate.gate.weight.astype(mx.float32).T
        rows_equal = rows_equal and bool(mx.array_equal(got[:, r:r + 1], want))
check("router kernel rows equal the one-row float32 matmul, 1 to 4 rows", rows_equal)
mk.VERIFY_ROWS = True
try:
    for rows in (2, 3, 4):
        worst = 0.0
        for i in range(4):
            xs = (mx.random.normal((1, rows, 2048)) * (0.5, 2.0, 8.0, 1.0)[i]).astype(mx.bfloat16)
            want, got = ref(xs), kern(xs)
            mx.eval(want, got)
            worst = max(worst, max_diff(got, want) / max(float(mx.max(mx.abs(want.astype(mx.float32)))), 1e-6))
        check(f"{rows} rows within 1 % of the 030 + 086 several-row path", worst < 0.01, worst)
    check("the several-row launch ran", kern.__dict__["_sglang_moe_launches"].get((mx.bfloat16, 2048, 3)) not in (None, False))
    check("five rows take the block's forward", mk.moe_decode(kern, mx.random.normal((1, 5, 2048)).astype(mx.bfloat16)) is None)
finally:
    mk.VERIFY_ROWS = False
check("without the flag several rows take the block's forward",
      mk.moe_decode(kern, mx.random.normal((1, 3, 2048)).astype(mx.bfloat16)) is None)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    raise SystemExit(1)
