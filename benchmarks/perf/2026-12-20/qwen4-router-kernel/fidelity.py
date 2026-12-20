#!/usr/bin/env python3
"""Does patch 097's router kernel change Qwen4's decode logits? Raw MLX, teacher-forced.

The kernels run on decode rows only. One real text (this repository's README and docs/agentic.md):
prefill the first --prompt tokens, then feed the next --steps tokens one at a time and keep each step's
logits. Arms, on one loaded model, both with the preset's folds and kernels (patches 030, 086, 088 to 091):

  copy      the MoE decode kernels with patch 090's float32 router copy
  kernel    the same with patch 097's router kernel over the bf16 weight

Reports the steps whose logits are bit-identical, and KL and greedy agreement against copy.

  python fidelity.py --out fidelity.json     (sglang-100-qwen4 env, repo root as the working directory)
"""
import argparse, json, sys
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import numpy as np
import mlx_decode_census as c

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", type=int, default=1024)
ap.add_argument("--steps", type=int, default=512)
ap.add_argument("--out", default="")
a = ap.parse_args()
mx.set_cache_limit(4 * 2**30)
d = c.resolve_model_dir("mlx-community/Qwen4-35B-A3B-4bit")
eng = c.Engine(d)
from tokenizers import Tokenizer
tok = Tokenizer.from_file(d + "/tokenizer.json")
text = open("README.md").read() + open("docs/agentic.md").read()
ids = tok.encode(text, add_special_tokens=False).ids[: a.prompt + a.steps]
assert len(ids) == a.prompt + a.steps, len(ids)


def reference():
    eng.new_cache()
    parts = []
    for i in range(0, len(ids), 2048):
        out = eng.logits(mx.array([ids[i : i + 2048]], dtype=mx.int32)).astype(mx.float32)
        mx.eval(out)
        parts.append(np.array(out[0]))
        mx.clear_cache()
    # The logits that predict ids[prompt:] come from positions prompt - 1 .. end - 2.
    return np.concatenate(parts)[a.prompt - 1 : -1]


def steps():
    eng.prefill(ids[: a.prompt - 1], 2048)
    rows = []
    for t in ids[a.prompt - 1 : -1]:
        out = eng.logits(mx.array([[t]], dtype=mx.int32))[0, -1].astype(mx.float32)
        mx.eval(out)
        rows.append(np.array(out))
    mx.clear_cache()
    return np.stack(rows)


def compare(ref, got):
    def logp(x):
        x = x - x.max(axis=-1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))

    lp, lq = logp(ref.astype(np.float64)), logp(got.astype(np.float64))
    kl = (np.exp(lp) * (lp - lq)).sum(axis=-1)
    return {"positions": int(len(kl)), "kl_mean": float(kl.mean()), "kl_p99": float(np.percentile(kl, 99)),
            "kl_max": float(kl.max()), "same_greedy_token": float((ref.argmax(-1) == got.argmax(-1)).mean()),
            "max_logit_diff": float(np.abs(ref - got).max())}


arms = {}
fused = c.install_fusions(eng.model, ["moe_router", "decode_linears", "qwen4_hc", "qwen4_gdn", "qwen4_moe", "qwen4_qsa"])
from sglang.srt.hardware_backend.mlx import qwen4_moe_kernels as mk
blocks = [m for _, m in eng.model.named_modules() if mk._is_qwen4_moe(type(m))]
mk.ROUTER_KERNEL = True


def set_arm(arm):
    for b in blocks:
        b.__dict__.pop("_sglang_moe_launches", None)
        b.__dict__.pop("_sglang_moe_router", None)
        if arm == "copy":
            object.__setattr__(b, "_sglang_moe_router", b.gate.weight.astype(mx.float32))


set_arm("copy")
arms["copy"] = steps()
set_arm("kernel")
arms["kernel"] = steps()
chosen = sum(b.__dict__.get("_sglang_moe_router") == "kernel" for b in blocks)
same = int(sum(np.array_equal(a, b) for a, b in zip(arms["copy"], arms["kernel"])))
row = compare(arms["copy"], arms["kernel"])
row["bit_identical_steps"] = same
row["blocks_on_the_kernel"] = int(chosen)
print(f"kernel against copy: {same} of {len(arms['copy'])} steps bit-identical; KL mean {row['kl_mean']:.6f}  "
      f"same greedy token {100 * row['same_greedy_token']:.2f} %  max logit diff {row['max_logit_diff']:.3f}; "
      f"{chosen} of {len(blocks)} blocks on the kernel")
if a.out:
    json.dump({"prompt": a.prompt, "steps": a.steps, "fused": fused, "kernel against copy": row}, open(a.out, "w"), indent=1)
