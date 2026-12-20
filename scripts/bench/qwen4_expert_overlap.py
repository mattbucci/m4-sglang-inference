#!/usr/bin/env python3
"""How many experts do a verify forward's rows share? (issue #70). Raw MLX, no server.

A verify forward of R consecutive tokens reads the routed experts of every row; a row
whose experts the others already read costs nothing more if a kernel reads each expert
once. This runs real text through Qwen4 (repository docs and code), records every MoE
block's top-k per token, and reports for windows of R consecutive tokens the distinct
experts per layer against R * top_k.

    python scripts/bench/qwen4_expert_overlap.py --out <json>   (sglang-101-qwen4 env)
"""
import argparse
import glob
import json
import os
import statistics
import sys

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx_decode_census as census  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer

    model_dir = census.resolve_model_dir(a.model)
    eng = census.Engine(model_dir)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    texts = {
        "prose": open(os.path.join(ROOT, "docs", "long-context.md")).read(),
        "code": open(os.path.join(ROOT, "scripts", "bench", "mlx_decode_census.py")).read(),
    }
    picks: list = []
    blocks = [layer.mlp for layer in eng.layers]
    for block in blocks:
        base = type(block)

        def call(self, x, _base=base):
            # mlx-lm's routing: top-k of the float32 router logits.
            logits = self.gate(x.astype(mx.float32))
            picks.append(mx.argpartition(-logits, kth=self.top_k - 1, axis=-1)[..., : self.top_k])
            return _base.__call__(self, x)

        block.__class__ = type(base.__name__, (base,), {"__call__": call})
    res = {"model": a.model, "tokens": a.tokens, "texts": {}}
    for name, text in texts.items():
        ids = tok.encode(text, add_special_tokens=False).ids[: a.tokens]
        eng.new_cache()
        picks.clear()
        for i in range(0, len(ids), 512):
            eng.lm(mx.array([ids[i : i + 512]]), cache=eng.cache)
            mx.eval(picks)
        # picks: per chunk, per layer, [1, n, k]; regroup by layer.
        per_layer = [mx.concatenate(picks[l :: len(blocks)], axis=1)[0].tolist() for l in range(len(blocks))]
        k = len(per_layer[0][0])
        row = {"top_k": k}
        for r in (2, 3, 4):
            ratios = []
            for sets in per_layer:
                for t in range(0, len(sets) - r + 1):
                    union = set().union(*(set(s) for s in sets[t : t + r]))
                    ratios.append(len(union) / (r * k))
            row[f"rows_{r}_distinct_share"] = round(statistics.mean(ratios), 4)
        shared = [len(set(sets[t]) & set(sets[t + 1])) for sets in per_layer for t in range(len(sets) - 1)]
        row["adjacent_shared_mean"] = round(statistics.mean(shared), 3)
        res["texts"][name] = row
        print(name, json.dumps(row), flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
