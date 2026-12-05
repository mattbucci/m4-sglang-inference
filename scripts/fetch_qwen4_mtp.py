#!/usr/bin/env python3
"""Fetch Qwen4-35B-A3B's multi-token-prediction head (patch 081) without its shards.

MLX conversions drop the ``mtp.*`` tensors. The original release keeps them (31
tensors, 1.7 GB bf16) at the end of three of its 33 shards; this reads each shard's
safetensors header and requests only the head's byte ranges, then writes
``mtp.safetensors`` (the release's own names and dtypes) and a ``config.json`` (the
release's config with ``model_type: qwen4_mtp``) to the draft directory.

  python scripts/fetch_qwen4_mtp.py            # -> ~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp
"""
import argparse
import json
import os
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import get_safetensors_metadata, hf_hub_download, hf_hub_url
from huggingface_hub.utils import get_session

DTYPES = {"BF16": (np.uint16, mx.bfloat16), "F32": (np.float32, mx.float32), "F16": (np.float16, mx.float16)}


def fetch_range(url: str, lo: int, hi: int) -> bytes:
    """Bytes [lo, hi) of url."""
    r = get_session().get(url, headers={"Range": f"bytes={lo}-{hi - 1}"}, timeout=600)
    r.raise_for_status()
    if len(r.content) != hi - lo:
        raise IOError(f"{url}: asked {hi - lo} bytes, got {len(r.content)}")
    return r.content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out", default=os.path.expanduser("~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = get_safetensors_metadata(a.repo)
    tensors = {}
    for fname, fm in sorted(meta.files_metadata.items()):
        keys = [k for k in fm.tensors if k.startswith("mtp.")]
        if not keys:
            continue
        url = hf_hub_url(a.repo, fname)
        (n,) = struct.unpack("<Q", fetch_range(url, 0, 8))
        base = 8 + n
        for k in sorted(keys):
            t = fm.tensors[k]
            lo, hi = t.data_offsets
            np_dtype, mx_dtype = DTYPES[t.dtype]
            raw = np.frombuffer(fetch_range(url, base + lo, base + hi), dtype=np_dtype)
            arr = mx.array(raw)
            if mx_dtype == mx.bfloat16:
                arr = arr.view(mx.bfloat16)
            tensors[k] = arr.reshape(t.shape)
            print(f"{fname}: {k} {t.shape} {t.dtype}", flush=True)
    if not tensors:
        raise SystemExit(f"{a.repo} has no mtp.* tensors")
    mx.save_safetensors(str(out / "mtp.safetensors"), tensors)
    cfg = json.load(open(hf_hub_download(a.repo, "config.json")))
    cfg["model_type"] = "qwen4_mtp"
    cfg["target_model_type"] = "qwen4_moe"
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    total = sum(v.nbytes for v in tensors.values())
    print(f"wrote {len(tensors)} tensors, {total / 1e9:.2f} GB, to {out}")


if __name__ == "__main__":
    main()
