#!/usr/bin/env python3
"""What 8-bit rows in Flint's full-attention cache do to its output (#26), raw MLX, real text.

A prompt of repo source is prefilled; then the next --rows tokens are fed in one teacher-forced forward over
that cache, once an arm, with the full-attention layers' cached prompt rows replaced by their rounded copies
(float32, so the copy adds no rounding of its own). The rows fed in the scored forward are not rounded.
KL (nats, mean over rows) and top-1 agreement are against the unrounded float32 cache; NLL is on the text.

  bf16      the cache as served (control: another dtype through the attention kernel)
  grid      the same prompt prefilled in chunks of 768, not 1024 (control: the noise two cold runs have)
  k8chan    int8 keys, one scale a head and channel, from every cached key (the scales the kernel probe used)
  k8first   the same with the scales fixed after the first 1,024 tokens, 1.25 x their largest key, clipped
  k8row     int8 keys, one scale a row
  kv8g64    affine 8-bit keys and values in groups of 64 (kv_key_bits / kv_value_bits / kv_group_size in
            RecursiveSI/flint-int4's config.json; mlx-lm reads none of them)
  k4g64     affine 4-bit keys in groups of 64 (positive control: this should hurt)
  python fidelity.py --depths 16384,65536 --out fidelity.json   (sglang-101 env, OOM guard running)"""
import argparse, glob, json, os, random, sys, time
import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../scripts/bench"))
import mlx_decode_census as c

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="RecursiveSI/flint-int4")
ap.add_argument("--depths", default="16384,65536")
ap.add_argument("--texts", type=int, default=2)
ap.add_argument("--rows", type=int, default=512)
ap.add_argument("--out", required=True)
a = ap.parse_args()
mx.set_cache_limit(2 << 30)
d = c.resolve_model_dir(a.model)
eng = c.Engine(d)
from tokenizers import Tokenizer
tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
FULL = [i for i, l in enumerate(eng.layers) if not l.use_sliding]
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../..")


def text_ids(n, seed):
    files = sorted(glob.glob(f"{REPO}/components/sglang/python/sglang/srt/**/*.py", recursive=True))
    random.Random(seed).shuffle(files)
    ids = []
    for f in files:
        body = open(f, errors="ignore").read()
        if len(body) > 2000:
            ids += tok.encode(f"\n# file: {os.path.relpath(f, REPO)}\n{body[:40000]}", add_special_tokens=False).ids
        if len(ids) >= n:
            return ids[:n]
    raise SystemExit("not enough text")


def prefill(ids, chunk):
    eng.new_cache()
    for i in range(0, len(ids), chunk):
        eng.trunk_module(mx.array([ids[i:i + chunk]]), cache=eng.cache)
        mx.eval(eng.cache_arrays())
        mx.clear_cache()


def snapshot():
    return [{k: (mx.array(v) if isinstance(v, mx.array) else v) for k, v in x.__dict__.items()} for x in eng.cache]


def restore(snap, change=None):
    for i, (x, s) in enumerate(zip(eng.cache, snap)):
        x.__dict__.update({k: (mx.array(v) if isinstance(v, mx.array) else v) for k, v in s.items()})
        if i in FULL and change is not None:
            n = x.offset
            x.keys, x.values = change(x.keys[..., :n, :].astype(mx.float32), x.values[..., :n, :].astype(mx.float32))
            mx.eval(x.keys, x.values)


def r8(x, s):
    s = s.astype(mx.float16).astype(mx.float32)
    return mx.clip(mx.round(x / s), -127, 127) * s


def affine(x, bits, group=64):
    y = x.reshape(*x.shape[:-1], -1, group)
    lo, hi = y.min(axis=-1, keepdims=True), y.max(axis=-1, keepdims=True)
    s = mx.maximum((hi - lo) / (2 ** bits - 1), 1e-8)
    return (mx.round((y - lo) / s) * s + lo).reshape(x.shape)


big = lambda x, axis: mx.maximum(mx.abs(x).max(axis=axis, keepdims=True), 1e-6)
ARMS = {
    "k8chan": lambda k, v: (r8(k, big(k, 2) / 127), v),
    "k8first": lambda k, v: (r8(k, 1.25 * big(k[..., :1024, :], 2) / 127), v),
    "k8row": lambda k, v: (r8(k, big(k, 3) / 127), v),
    "kv8g64": lambda k, v: (affine(k, 8), affine(v, 8)),
    "k4g64": lambda k, v: (affine(k, 4), v),
}


def score(rows, targets):
    lp = eng.logits(mx.array([rows]))[0].astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    mx.eval(lp)
    return lp


res = []
for depth in [int(x) for x in a.depths.split(",")]:
    for seed in range(a.texts):
        ids = text_ids(depth + a.rows + 1, seed)
        prompt, rows, tgt = ids[:depth], ids[depth:-1], mx.array(ids[depth + 1:])
        t0 = time.time()
        prefill(prompt, 1024)
        snap = snapshot()
        restore(snap, lambda k, v: (k, v))
        ref = score(rows, tgt)

        def report(name, lp):
            kl = (mx.exp(ref) * (ref - lp)).sum(axis=-1)
            nll = -mx.take_along_axis(lp, tgt[:, None], axis=-1).mean()
            r = {"depth": depth, "text": seed, "arm": name, "kl": round(kl.mean().item(), 5), "kl_max": round(kl.max().item(), 3),
                 "top1": round((lp.argmax(-1) == ref.argmax(-1)).astype(mx.float32).mean().item(), 4), "nll": round(nll.item(), 4)}
            res.append(r)
            print(json.dumps(r), flush=True)

        report("float32", ref)
        restore(snap)
        report("bf16", score(rows, tgt))
        for name, fn in ARMS.items():
            restore(snap, fn)
            report(name, score(rows, tgt))
        k = [snap[i]["keys"][..., :depth, :].astype(mx.float32) for i in FULL]
        clip = [float((mx.abs(x) > 1.25 * big(x[..., :1024, :], 2)).astype(mx.float32).mean()) for x in k]
        print(f"  keys outside k8first's range: {100 * max(clip):.4f} % in the worst layer; prefill {time.time() - t0:.0f} s", flush=True)
        del k, snap
        prefill(prompt, 768)
        snap = snapshot()
        restore(snap, lambda k, v: (k, v))
        report("grid", score(rows, tgt))
        del snap, ref
        json.dump(res, open(a.out, "w"), indent=1)
print("FIDELITY-DONE")
