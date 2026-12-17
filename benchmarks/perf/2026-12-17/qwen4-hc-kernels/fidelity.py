#!/usr/bin/env python3
"""How far do the two-launch hyper-connection reads move Qwen4's decode distribution? Raw MLX, teacher-forced.

The kernels run on decode rows only, so a prefill comparison never reaches them. One real text (this
repository's README and docs/agentic.md): prefill the first --prompt tokens, then feed the next --steps
tokens one at a time and keep each step's logits. Arms, on one loaded model:

  reference    one cold prefill over prompt + steps, stock calls (the prefill path)
  stock        the decode steps, stock calls
  folds        the decode steps with patch 086's folds (fused MoE router, hyper-connection arithmetic,
               linear groups): the preset before this change
  hc           the same with the hyper-connection reads in two launches (SGLANG_MLX_QWEN4_HC_KERNELS)

For each against the reference, and hc against folds: mean and 99th-percentile KL, the share of
positions with the same greedy token, the largest logit difference.

  python fidelity.py --out fidelity.json     (sglang-100-qwen4 env, repo root as the working directory)
"""
import argparse, json, sys
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import numpy as np
import mlx_decode_census as c

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", type=int, default=1024)
ap.add_argument("--steps", type=int, default=1024)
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


ref = reference()
arms = {"stock": steps()}
fused = c.install_fusions(eng.model, ["moe_router", "decode_linears", "qwen4_step"])
arms["folds"] = steps()
fused.update(c.install_fusions(eng.model, ["qwen4_hc"]))
arms["hc"] = steps()
rows = {f"{name} against the reference": compare(ref, got) for name, got in arms.items()}
rows["hc against folds"] = compare(arms["folds"], arms["hc"])
rows["folds against stock"] = compare(arms["stock"], arms["folds"])
for name, r in rows.items():
    print(f"{name:28s} KL mean {r['kl_mean']:.5f}  p99 {r['kl_p99']:.4f}  max {r['kl_max']:.3f}  "
          f"same greedy token {100 * r['same_greedy_token']:.2f} %  max logit diff {r['max_logit_diff']:.2f}")
if a.out:
    json.dump({"prompt": a.prompt, "steps": a.steps, "fused": fused, "rows": rows}, open(a.out, "w"), indent=1)
