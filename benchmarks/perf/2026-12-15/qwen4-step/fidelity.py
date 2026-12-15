#!/usr/bin/env python3
"""How far do the step folds of patch 086 move Qwen4's distribution? Raw MLX, teacher-forced.

One model, one real text (this repository's README), the logits at every position of a cold forward:

  stock, 2,048-token chunks      the reference
  stock, 512-token chunks        the noise floor: the same arithmetic on another chunk grid
  folds, 2,048-token chunks      fused MoE router + hyper-connection kernels (the two that are not
                                 bit-identical; the linear groups are)

For each against the reference: mean and 99th-percentile KL, the share of positions with the same
greedy token, and the largest logit difference.

  python fidelity.py --out fidelity.json     (sglang-100-qwen4 env, repo root as the working directory)
"""
import argparse, json, sys
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import numpy as np
import mlx_decode_census as c

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=4096)
ap.add_argument("--out", default="")
a = ap.parse_args()
mx.set_cache_limit(4 * 2**30)
d = c.resolve_model_dir("mlx-community/Qwen4-35B-A3B-4bit")
eng = c.Engine(d)
from tokenizers import Tokenizer
tok = Tokenizer.from_file(d + "/tokenizer.json")
text = open("README.md").read() + open("docs/agentic.md").read()
ids = tok.encode(text, add_special_tokens=False).ids[: a.tokens]


def logits(chunk):
    eng.new_cache()
    parts = []
    for i in range(0, len(ids), chunk):
        out = eng.model(mx.array([ids[i : i + chunk]], dtype=mx.int32), cache=eng.cache)
        out = out.astype(mx.float32)
        mx.eval(out)
        parts.append(np.array(out[0]))
        mx.clear_cache()
    return np.concatenate(parts)


def compare(ref, got):
    def logp(x):
        x = x - x.max(axis=-1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))

    lp, lq = logp(ref.astype(np.float64)), logp(got.astype(np.float64))
    kl = (np.exp(lp) * (lp - lq)).sum(axis=-1)
    return {"positions": int(len(kl)), "kl_mean": float(kl.mean()), "kl_p99": float(np.percentile(kl, 99)),
            "kl_max": float(kl.max()), "same_greedy_token": float((ref.argmax(-1) == got.argmax(-1)).mean()),
            "max_logit_diff": float(np.abs(ref - got).max())}


ref = logits(2048)
rows = {"stock on 512-token chunks": compare(ref, logits(512))}
fused = c.install_fusions(eng.model, ["moe_router", "qwen4_step"])
rows["folds"] = compare(ref, logits(2048))
rows["folds on 512-token chunks"] = compare(ref, logits(512))
for name, r in rows.items():
    print(f"{name:28s} KL mean {r['kl_mean']:.5f}  p99 {r['kl_p99']:.4f}  max {r['kl_max']:.3f}  "
          f"same greedy token {100 * r['same_greedy_token']:.2f} %  max logit diff {r['max_logit_diff']:.2f}")
if a.out:
    json.dump({"tokens": len(ids), "fused": fused, "against stock on 2,048-token chunks": rows}, open(a.out, "w"), indent=1)
