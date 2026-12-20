#!/usr/bin/env python3
"""Do the MoE decode kernels (patch 096) change Qwen3.6-35B-A3B's decode logits? Raw MLX, teacher-forced.

The kernels run on decode rows only. One real text (this repository's README and docs/agentic.md):
prefill the first --prompt tokens, then feed the next --steps tokens one at a time and keep each step's
logits. Arms, on one loaded model, both with the qwen36 preset's folds (patches 030, 031, 032):

  preset    the decode steps as the preset runs them
  +096      the same with the MoE decode kernels (SGLANG_MLX_QWEN36_MOE_KERNELS)

Reports the steps whose logits are bit-identical, and KL and greedy agreement against preset.

  python fidelity.py --out fidelity.json     (sglang-100 env, repo root as the working directory)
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
d = c.resolve_model_dir("mlx-community/Qwen3.6-35B-A3B-4bit")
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
fused = c.install_fusions(eng.model, ["moe_router", "gdn_front", "decode_linears"])
arms["preset"] = steps()
fused.update(c.install_fusions(eng.model, ["qwen36_moe"]))
arms["+096"] = steps()
same = int(sum(np.array_equal(a, b) for a, b in zip(arms["preset"], arms["+096"])))
row = compare(arms["preset"], arms["+096"])
row["bit_identical_steps"] = same
print(f"+096 against preset: {same} of {len(arms["preset"])} steps bit-identical; KL mean {row['kl_mean']:.6f}  "
      f"same greedy token {100 * row['same_greedy_token']:.2f} %  max logit diff {row['max_logit_diff']:.3f}")
if a.out:
    json.dump({"prompt": a.prompt, "steps": a.steps, "fused": fused, "+096 against preset": row}, open(a.out, "w"), indent=1)
