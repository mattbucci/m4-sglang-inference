#!/usr/bin/env python3
"""Unit test for change 098 (Flint's routed and shared experts on a decode row in two kernels,
moe/flint_expert_kernels.py). Random weights at Flint's widths (hidden 2048, experts 512 wide, shared
expert 1024, top 6; 32 experts instead of 256 to keep it small), no download, no server.

  1. Decode rows, 4-bit and 8-bit experts (flint-int4, flint-oQ8e, whose shared expert is
     quantized in groups of 128): the kernels give the block's
     own call (patch 036's fused block where installed, else mlx-lm's) bit for bit over sixteen
     inputs at three scales.
  2. Scope: several rows, a batch of two and a training module take the block's own call; a
     model with unquantized experts is left alone.
  3. Swap: every MoE block is swapped after the install check, on top of patch 036 or alone;
     idempotent; the swapped-from call stays reachable.

  python scripts/eval/test_flint_expert_kernels_unit.py   (sglang-101 env)
"""
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

try:
    from mlx_lm.models import flint as fl
    fl.Attention
except (ImportError, AttributeError):
    print("SKIP: this env's mlx-lm has no single-module flint (run in sglang-101)")
    raise SystemExit(0)

from sglang.srt.hardware_backend.mlx.moe import flint_expert_kernels as fk  # noqa: E402
from sglang.srt.hardware_backend.mlx.moe.fused_flint_block import patch_flint_moe_blocks  # noqa: E402

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def build(*, bits, seed, quantize=True, shared_group=64):
    mx.random.seed(seed)
    args = fl.ModelArgs(
        model_type="flint", hidden_size=2048, num_hidden_layers=2, intermediate_size=2048,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, num_experts=32, num_experts_per_tok=6,
        moe_intermediate_size=512, shared_expert_intermediate_size=1024, mlp_only_layers=[],
        layer_types=["sliding_attention", "full_attention"], sliding_window=64, rms_norm_eps=1e-6, vocab_size=512,
    )
    model = fl.Model(args)
    for _, m in model.named_modules():
        if isinstance(m, nn.Linear):
            m.weight = m.weight * 3
    if quantize:
        ok = lambda path, m: (hasattr(m, "to_quantized") and not path.endswith("mlp.gate")
                              and model.quant_predicate(path, m))
        # oQ8e quantizes the shared expert in groups of 128, the routed experts in 64.
        nn.quantize(model, bits=bits, group_size=shared_group,
                    class_predicate=lambda path, m: ok(path, m) and "shared_expert" in path)
        nn.quantize(model, bits=bits, group_size=64,
                    class_predicate=lambda path, m: ok(path, m) and "shared_expert" not in path)
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    return model


def blocks_of(model):
    return [m for _, m in model.named_modules() if isinstance(m, fl.SparseMoeBlock)]


def row(scale=1.0, rows=1, batch=1):
    return (mx.random.normal((batch, rows, 2048)) * scale).astype(mx.bfloat16)


for bits, shared_group in ((4, 64), (8, 64), (8, 128)):
    print(f"1. decode rows, {bits}-bit experts, shared expert in groups of {shared_group}")
    for with_036 in (True, False):
        tag = "on patch 036" if with_036 else "on mlx-lm's block"
        ref_model = build(bits=bits, seed=bits, shared_group=shared_group)
        kern_model = build(bits=bits, seed=bits, shared_group=shared_group)
        if with_036:
            check(f"036 installs ({tag})", patch_flint_moe_blocks(ref_model) == 2 and patch_flint_moe_blocks(kern_model) == 2)
        n = fk.patch_flint_expert_kernels(kern_model)
        check(f"both blocks pass the install check and swap ({tag})", n == 2, n)
        exact, worst = True, 0.0
        for ref, kern in zip(blocks_of(ref_model), blocks_of(kern_model)):
            check(f"the launch is built for {bits} bits ({tag})", kern.__dict__["_sglang_expert_launch"].bits == bits)
            for i in range(16):
                x = row((0.5, 2.0, 8.0)[i % 3])
                want, got = ref(x), kern(x)
                mx.eval(want, got)
                exact = exact and bool(mx.array_equal(got, want))
                worst = max(worst, float(mx.max(mx.abs(got.astype(mx.float32) - want.astype(mx.float32)))))
        check(f"sixteen rows a block bit-identical ({tag})", exact, f"max diff {worst}")

print("2. scope")
ref_model, kern_model = build(bits=4, seed=9), build(bits=4, seed=9)
patch_flint_moe_blocks(ref_model), patch_flint_moe_blocks(kern_model)
fk.patch_flint_expert_kernels(kern_model)
ref, kern = blocks_of(ref_model)[0], blocks_of(kern_model)[0]
xs = row(rows=3)
check("several rows take the block's own call", bool(mx.array_equal(kern(xs), ref(xs))))
xb = row(batch=2)
check("a batch of two takes the block's own call", bool(mx.array_equal(kern(xb), ref(xb))))
x = row()
kern.train(), ref.train()
check("a training module takes the block's own call", bool(mx.array_equal(kern(x), ref(x))))
kern.eval(), ref.eval()
check("unquantized experts are left alone", fk.patch_flint_expert_kernels(build(bits=4, seed=3, quantize=False)) == 0)
holder = nn.Module()
holder.layers = [nn.Linear(8, 8)]
check("another model is left alone", fk.patch_flint_expert_kernels(holder) == 0)

print("3. swap")
check("patch is idempotent", fk.patch_flint_expert_kernels(kern_model) == 2)
check("the swapped-from call is reachable", bool(mx.array_equal(kern._sglang_expert_base_call(x), ref(x))))

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    raise SystemExit(1)
