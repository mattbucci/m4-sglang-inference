#!/usr/bin/env python3
"""How far do Qwen4's drafting forwards move the target's distribution? Raw MLX.

Plain greedy decode gives the reference logits at every position. The same token
stream is then decoded the way patch 081 drafts: each forward takes the newest token
and two drafts, keeps the rows up to the first wrong draft and cuts the caches back
(Qwen4StateCapture). Two draft sources isolate the parts:

  oracle  the drafts are the reference's next tokens: nothing is cut, so any
          difference is multi-row against one-row arithmetic;
  wrong   the drafts are never right: every forward is cut back to one row, so the
          difference adds the rollback's.

For each, the KL from the reference and the largest logit difference over the
positions both decode.   python scripts/bench/qwen4_verify_vs_plain.py --out <json>
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import mlx.core as mx

from sglang.srt.hardware_backend.mlx.qwen4_draft_rollback import Qwen4StateCapture

PROMPT = "Write a short essay on why cities grew up along rivers."


def kl(p_logits, q_logits):
    p = mx.softmax(p_logits.astype(mx.float32), axis=-1)
    return float((p * (mx.log(p + 1e-30) - mx.log(mx.softmax(q_logits.astype(mx.float32), axis=-1) + 1e-30))).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--fuse", default="", help="the census's fusions to install, e.g. the preset's "
                    "moe_router,decode_linears,qwen4_hc,qwen4_gdn,qwen4_moe,qwen4_qsa")
    ap.add_argument("--verify-kernels", default="",
                    help="SGLANG_MLX_QWEN4_VERIFY_KERNELS: verify rows through these kernels (gdn, hc)")
    ap.add_argument("--hc-rows", type=int, default=0, help="qwen4_hc_kernels.MAX_ROWS (0 keeps it)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sglang.srt.hardware_backend.mlx import qwen4_gdn_kernels, qwen4_hc_kernels
    from sglang.srt.hardware_backend.mlx.gqa_shared_attention import verify_rows

    if a.verify_kernels:
        qwen4_gdn_kernels.VERIFY_ROWS = "gdn" in a.verify_kernels.split(",")
        qwen4_hc_kernels.VERIFY_ROWS = "hc" in a.verify_kernels.split(",")
    if a.hc_rows:
        qwen4_hc_kernels.MAX_ROWS = a.hc_rows
    from mlx_lm.utils import load_model
    from transformers import AutoTokenizer

    snap = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{a.model.replace('/', '--')}/snapshots/*/"))[0]
    model, _ = load_model(Path(snap))
    if a.fuse:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import mlx_decode_census as census

        census.install_fusions(model, a.fuse.split(","))
    tok = AutoTokenizer.from_pretrained(snap)
    rendered = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(rendered, add_special_tokens=False)
    capture = Qwen4StateCapture(model)

    # Reference: one-row greedy decode.
    cache = model.make_cache()
    logits = model(mx.array([ids]), cache=cache)[0, -1]
    ref_logits, stream = [logits], [int(mx.argmax(logits).item())]
    for _ in range(a.steps):
        logits = model(mx.array([[stream[-1]]]), cache=cache)[0, -1]
        ref_logits.append(logits)
        stream.append(int(mx.argmax(logits).item()))
    mx.eval(ref_logits)

    res = {"prompt_tokens": len(ids), "steps": a.steps, "fuse": a.fuse, "verify_kernels": a.verify_kernels,
           "hc_rows": a.hc_rows}
    for mode in ("oracle", "wrong"):
        cache = model.make_cache()
        mx.eval(model(mx.array([ids]), cache=cache))
        pos = 0  # stream[pos] is the newest token, at prompt position len(ids) + pos
        kls, worst = [], 0.0
        while pos < a.steps - 2:
            if mode == "oracle":
                drafts = stream[pos + 1 : pos + 3]
            else:
                drafts = [(stream[pos + 1] + 7) % 1000 + 5, (stream[pos + 2] + 11) % 1000 + 5]
            rows = [stream[pos]] + drafts
            capture.arm()
            with verify_rows():
                out = model(mx.array([rows]), cache=cache)[0]
            rec = capture.take()
            kept = 1
            for j, d in enumerate(drafts):
                if d == stream[pos + 1 + j]:
                    kept += 1
                else:
                    break
            for j in range(kept):
                kls.append(kl(ref_logits[pos + 1 + j], out[j]))
                worst = max(worst, float(mx.abs(ref_logits[pos + 1 + j].astype(mx.float32) - out[j].astype(mx.float32)).max()))
            if kept < len(rows):
                capture.accept(cache=cache, records=rec, kept=kept, rows=len(rows))
                capture.set_offset(cache, len(ids) + pos + kept)
            pos += kept
        res[mode] = {"positions": len(kls), "kl_mean": sum(kls) / len(kls), "kl_max": max(kls), "max_logit_diff": worst}
        print(mode, json.dumps(res[mode]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
