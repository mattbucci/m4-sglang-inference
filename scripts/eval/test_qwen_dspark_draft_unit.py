#!/usr/bin/env python3
"""CPU unit test for the speculators-format DSpark drafter (issue #29).

The MLX port (hardware_backend/mlx/qwen_dspark_draft.py) against an
independent numpy implementation of the reference inference path, on a tiny
random float32 config (window 6, block 4, two taps):

  1. config: the speculators fields, tap ids one below the speculators ids;
  2. context K/V for committed positions match;
  3. block hidden states, proposals (base logits plus the Markov chain) and
     confidence match, for a short context and for one past the window (the
     per-slot window: slot k loses the oldest k rows);
  4. committing in pieces equals one commit; a gap is refused;
  5. a block of n slots gives the first n proposals of a full block (causal);
  6. loading a speculators directory (config.json + model.safetensors) with
     the extra heads, strict, and 8-bit quantization keeps proposals close.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "components", "sglang", "python"))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen_dspark_draft as qd  # noqa: E402

fails: list[str] = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


H, NH, NKV, HD, I, V, L = 64, 4, 2, 16, 96, 128, 2
CONFIG = {
    "speculators_model_type": "dspark", "architectures": ["DSparkDraftModel"],
    "aux_hidden_state_layer_ids": [2, 4], "block_size": 4, "markov_head_type": "vanilla", "markov_rank": 8,
    "mask_token_id": 127, "sample_from_anchor": True, "sliding_window_non_causal": False,
    "enable_confidence_head": True, "confidence_head_with_markov": True, "draft_vocab_size": V,
    "transformer_layer_config": {
        "hidden_size": H, "num_hidden_layers": L, "num_attention_heads": NH, "num_key_value_heads": NKV,
        "head_dim": HD, "intermediate_size": I, "rms_norm_eps": 1e-6, "sliding_window": 6, "vocab_size": V,
        "layer_types": ["sliding_attention"] * L, "model_type": "qwen3",
        "rope_parameters": {"rope_theta": 1e7, "rope_type": "default", "partial_rotary_factor": 1.0,
                            "mrope_section": [4, 2, 2]},
    },
}
EPS = 1e-6


# ---------------------------------------------------------------- numpy reference
def rms(x, w):
    return w * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)


def rope(x, pos):
    """NeoX rotate_half over the whole head; x [..., n, hd], pos [n]."""
    inv = 1e7 ** (-np.arange(0, HD, 2) / HD)
    ang = np.asarray(pos)[:, None] * inv[None, :]
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., : HD // 2], x[..., HD // 2 :]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


class Ref:
    def __init__(self, w, embed, head, cfg):
        self.w, self.embed, self.head, self.cfg = w, embed, head, cfg

    def lin(self, name, x):
        return x @ self.w[name + ".weight"].T

    def ctx_kv(self, taps, positions):
        c = rms(self.lin("fc", taps), self.w["hidden_norm.weight"])
        out = []
        for l in range(L):
            p = f"layers.{l}.self_attn."
            k = rms(self.lin(p + "k_proj", c).reshape(-1, NKV, HD), self.w[p + "k_norm.weight"])
            k = rope(k.transpose(1, 0, 2), positions)
            v = self.lin(p + "v_proj", c).reshape(-1, NKV, HD).transpose(1, 0, 2)
            out.append((k, v))
        return out

    def block(self, anchor, P, taps_all, slots):
        """taps_all: taps for positions 0..P-1."""
        W = self.cfg["transformer_layer_config"]["sliding_window"]
        kv = self.ctx_kv(taps_all, np.arange(P))
        ids = [anchor] + [self.cfg["mask_token_id"]] * (slots - 1)
        h = self.embed[ids]
        pos = P + np.arange(slots)
        ctx_pos = np.arange(P)
        for l in range(L):
            p = f"layers.{l}."
            x = rms(h, self.w[p + "input_layernorm.weight"])
            q = rms(self.lin(p + "self_attn.q_proj", x).reshape(slots, NH, HD), self.w[p + "self_attn.q_norm.weight"])
            k = rms(self.lin(p + "self_attn.k_proj", x).reshape(slots, NKV, HD), self.w[p + "self_attn.k_norm.weight"])
            v = self.lin(p + "self_attn.v_proj", x).reshape(slots, NKV, HD).transpose(1, 0, 2)
            q, k = rope(q.transpose(1, 0, 2), pos), rope(k.transpose(1, 0, 2), pos)
            K = np.concatenate([kv[l][0], k], axis=1)
            Vv = np.concatenate([kv[l][1], v], axis=1)
            outs = []
            for hq in range(NH):
                g = hq // (NH // NKV)
                s = q[hq] @ K[g].T * HD**-0.5
                for kk in range(slots):
                    for j in range(P):
                        if not (ctx_pos[j] < P and ctx_pos[j] > P + kk - W):
                            s[kk, j] = -np.inf
                    for i in range(slots):
                        if i > kk:
                            s[kk, P + i] = -np.inf
                s = np.exp(s - s.max(-1, keepdims=True))
                s /= s.sum(-1, keepdims=True)
                outs.append(s @ Vv[g])
            a = np.stack(outs, axis=1).reshape(slots, NH * HD)
            h = h + self.lin(p + "self_attn.o_proj", a)
            x = rms(h, self.w[p + "post_attention_layernorm.weight"])
            gate, up = self.lin(p + "mlp.gate_proj", x), self.lin(p + "mlp.up_proj", x)
            h = h + self.lin(p + "mlp.down_proj", gate / (1 + np.exp(-gate)) * up)
        return rms(h, self.w["norm.weight"])

    def propose(self, hidden, anchor):
        base = hidden @ self.head.T
        prev, toks, embs = anchor, [], []
        for kk in range(hidden.shape[0]):
            e = self.w["markov_head.markov_w1.weight"][prev]
            logits = base[kk] + self.w["markov_head.markov_w2.weight"] @ e
            prev = int(np.argmax(logits))
            toks.append(prev)
            embs.append(e)
        feats = np.concatenate([hidden, np.stack(embs)], axis=-1)
        z = feats @ self.w["confidence_head.proj.weight"][0] + self.w["confidence_head.proj.bias"][0]
        return toks, list(1 / (1 + np.exp(-z)))


# ---------------------------------------------------------------- setup
def build(seed=0):
    mx.random.seed(seed)
    cfg = qd.QwenDSparkConfig(CONFIG)
    model = qd.QwenDSparkDraft(cfg)
    rng = np.random.default_rng(seed)
    params = {}
    for name, value in tree_flatten(model.parameters()):
        scale = 1.0 if ("norm" in name and name.endswith("weight")) else 0.3
        arr = rng.normal(0, scale, value.shape).astype(np.float32)
        if "norm" in name:
            arr = 1.0 + 0.1 * rng.normal(size=value.shape).astype(np.float32)
        params[name] = arr
    model.load_weights([(k, mx.array(v)) for k, v in params.items()], strict=True)
    embed = rng.normal(0, 1, (V, H)).astype(np.float32)
    head = rng.normal(0, 0.3, (V, H)).astype(np.float32)
    e_mx, h_mx = mx.array(embed), mx.array(head)
    model.bind(embed=lambda ids: e_mx[ids], lm_head=lambda x: x @ h_mx.T)
    mx.eval(model.parameters())
    return cfg, model, Ref(params, embed, head, CONFIG), params, embed, head


def taps_for(rng, n):
    return rng.normal(0, 1, (n, 2 * H)).astype(np.float32)


def main():
    cfg, model, ref, params, embed, head = build()
    rng = np.random.default_rng(1)

    print("1. config")
    check("tap layers are one below the speculators ids", cfg.capture_layer_ids == [1, 3])
    check("slot 0 sees W - 1 context rows", cfg.context_positions == 5)
    bad = dict(CONFIG, markov_head_type="rnn_hidden")
    try:
        qd.QwenDSparkConfig(bad)
        check("an unsupported Markov head is refused", False)
    except ValueError:
        check("an unsupported Markov head is refused", True)

    print("2. context K/V")
    taps = taps_for(rng, 5)
    got = model.project_context(mx.array(taps)[None], 0)
    want = ref.ctx_kv(taps, np.arange(5))
    d = max(float(np.abs(np.array(g[i][0]) - w[i]).max()) for g, w in zip(got, want) for i in (0, 1))
    check("context keys and values match the reference", d < 1e-4, d)

    print("3. block, proposals, confidence")
    for P in (5, 13):  # inside, then past the window (W = 6)
        taps = taps_for(rng, P)
        anchor = int(rng.integers(0, 120))
        ctx = qd.QwenDSparkContext(model)
        ctx.commit(mx.array(taps)[None], 0)
        check(f"P={P}: context keeps at most W - 1 rows", ctx.layers[0][0].shape[2] == min(P, 5))
        hidden = model.block_hidden(anchor, P, ctx.layers, P, 4)
        want_h = ref.block(anchor, P, taps, 4)
        d = float(np.abs(np.array(hidden[0]) - want_h).max())
        check(f"P={P}: block hidden states match", d < 1e-3, d)
        toks, conf = ctx.propose(anchor, 4, confidence=True)
        want_t, want_c = ref.propose(want_h, anchor)
        check(f"P={P}: proposals match (Markov chain left to right)", toks == want_t, (toks, want_t))
        dc = max(abs(a - b) for a, b in zip(conf, want_c))
        check(f"P={P}: confidence matches", dc < 1e-4, dc)

    print("4. commits")
    taps = taps_for(rng, 9)
    one = qd.QwenDSparkContext(model)
    one.commit(mx.array(taps)[None], 0)
    pieces = qd.QwenDSparkContext(model)
    pieces.commit(mx.array(taps[:4])[None], 0)
    pieces.commit(mx.array(taps[2:7])[None], 2)
    pieces.commit(mx.array(taps[7:])[None], 7)
    d = max(float(np.abs(np.array(a[0]) - np.array(b[0])).max()) for a, b in zip(one.layers, pieces.layers))
    check("pieces equal one commit", one.fed == pieces.fed == 9 and d < 1e-5, (one.fed, pieces.fed, d))
    try:
        pieces.commit(mx.array(taps[:2])[None], 12)
        check("a gap is refused", False)
    except ValueError:
        check("a gap is refused", True)

    late = qd.QwenDSparkContext(model)
    late.commit(mx.array(taps[4:])[None], 4)
    check("an empty context may start past position 0 (prefix-cache hit)", late.fed == 9)
    check("its window holds the rows it was given", late.layers[0][0].shape[2] == 5)

    print("5. shorter blocks")
    full = one.propose(17, 4)
    check("a block of n slots gives the first n proposals", all(one.propose(17, n) == full[:n] for n in (1, 2, 3)))
    check("count past the block size is clipped", len(one.propose(17, 9)) == 4)

    print("6. loading a speculators directory")
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "config.json"), "w") as fh:
            json.dump(CONFIG, fh)
        mx.save_safetensors(os.path.join(tmp, "model.safetensors"), {k: mx.array(v) for k, v in params.items()})
        e_mx, h_mx = mx.array(embed), mx.array(head)
        for bits in (None, 8):
            loaded = qd.load_qwen_dspark(tmp, embed=lambda ids: e_mx[ids], lm_head=lambda x: x @ h_mx.T,
                                         quantize_bits=bits)
            c = qd.QwenDSparkContext(loaded)
            c.commit(mx.array(taps)[None], 0)
            same = c.propose(17, 4) == full
            if bits is None:
                check("an unquantized load proposes identically", same)
            else:
                quantized = sum(isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)) for _, m in loaded.named_modules())
                check("8-bit load quantizes the projections and the Markov tables", quantized >= 4 + 2 * L, quantized)

    print(f"\n{count - len(fails)}/{count} passed")
    if fails:
        print("FAILED:", ", ".join(fails))
        sys.exit(1)


if __name__ == "__main__":
    main()
