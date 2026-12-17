#!/usr/bin/env python3
"""Fetch Qwen4-35B-A3B's multi-token-prediction head (patch 081) without its shards.

MLX conversions drop the ``mtp.*`` tensors. The original release keeps them (31
tensors, 1.7 GB bf16) at the end of three of its 33 shards; this reads each shard's
safetensors header and requests only the head's byte ranges, then writes
``mtp.safetensors`` (the release's own names and dtypes) and a ``config.json`` (the
release's config with ``model_type: qwen4_mtp`` and the revision it came from) to the
draft directory.

The release replaced its head once (commit e45bb952, "Update MTP weights (1207)"), and the
replacement drafts better on omp turns: 2.80 against 2.03 tokens a forward thinking off, 2.58
against 2.14 thinking on (benchmarks/perf/2026-12-17/qwen4-mtp-heads/). ``--revision`` defaults
to that commit.

``--from-mlx REPO --base DIR`` instead takes a head that ships inside an MLX-quantized
model (an oMLX ``oQ4e`` build that carries ``mtp.*``, such as a session-tuned head):
it fetches those tensors the same way, dequantizes them to bf16 and writes them under
the release's names. Routed experts come from the bf16 head in ``--base`` when the
quantized ones are that head's experts (a tune that froze them); the script checks
that, and that the router matches ``--base`` exactly, before it writes anything.

  python scripts/fetch_qwen4_mtp.py                                # -> ~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp
  python scripts/fetch_qwen4_mtp.py --revision 849378c8db --out ~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp-1205
  python scripts/fetch_qwen4_mtp.py --from-mlx wolfiesch/Qwen4-35B-A3B-oQ4e-mtp-tuned \\
      --base ~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp-1205 --out ~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp-omp-tuned
"""
import argparse
import json
import os
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import HfApi, get_safetensors_metadata, hf_hub_download, hf_hub_url
from huggingface_hub.utils import get_session

DTYPES = {"BF16": (np.uint16, mx.bfloat16), "F32": (np.float32, mx.float32), "F16": (np.float16, mx.float16),
          "U32": (np.uint32, mx.uint32)}
RELEASE = "Qwen/Qwen4-35B-A3B"
RELEASE_HEAD = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"  # "Update MTP weights (1207)"


def fetch_range(url: str, lo: int, hi: int) -> bytes:
    """Bytes [lo, hi) of url."""
    r = get_session().get(url, headers={"Range": f"bytes={lo}-{hi - 1}"}, timeout=600)
    r.raise_for_status()
    if len(r.content) != hi - lo:
        raise IOError(f"{url}: asked {hi - lo} bytes, got {len(r.content)}")
    return r.content


def fetch_mtp(repo: str, revision: str) -> dict:
    """Every ``mtp.*`` tensor of repo@revision, as stored."""
    meta = get_safetensors_metadata(repo, revision=revision)
    tensors = {}
    for fname, fm in sorted(meta.files_metadata.items()):
        keys = [k for k in fm.tensors if k.startswith("mtp.")]
        if not keys:
            continue
        url = hf_hub_url(repo, fname, revision=revision)
        (n,) = struct.unpack("<Q", fetch_range(url, 0, 8))
        base = 8 + n
        for k in sorted(keys):
            t = fm.tensors[k]
            lo, hi = t.data_offsets
            np_dtype, mx_dtype = DTYPES[t.dtype]
            arr = mx.array(np.frombuffer(fetch_range(url, base + lo, base + hi), dtype=np_dtype))
            if mx_dtype == mx.bfloat16:
                arr = arr.view(mx.bfloat16)
            tensors[k] = arr.reshape(t.shape)
            print(f"{fname}: {k} {t.shape} {t.dtype}", flush=True)
    if not tensors:
        raise SystemExit(f"{repo}@{revision} has no mtp.* tensors")
    return tensors


def dequantized(raw: dict, quant: dict) -> dict:
    """bf16 tensors from an MLX-quantized set: `<name>.weight` + `.scales` + `.biases`,
    with per-module bits and group size from the config's quantization section."""
    out = {}
    for k, v in raw.items():
        if k.endswith((".scales", ".biases")):
            continue
        mod = k[: -len(".weight")] if k.endswith(".weight") else k
        if f"{mod}.scales" not in raw:
            out[k] = v.astype(mx.bfloat16)
            continue
        q = quant.get(mod) if isinstance(quant.get(mod), dict) else quant
        out[k] = mx.dequantize(v, raw[f"{mod}.scales"], raw[f"{mod}.biases"], group_size=q["group_size"],
                               bits=q["bits"], mode=q.get("mode", "affine")).astype(mx.bfloat16)
    return out


def from_mlx(raw: dict, quant: dict, base: dict) -> dict:
    """The release's names and layout, the routed experts taken from `base`."""
    deq = dequantized(raw, quant)
    sw = "mtp.layers.0.mlp.switch_mlp"
    gate_up = mx.concatenate([deq.pop(f"{sw}.gate_proj.weight"), deq.pop(f"{sw}.up_proj.weight")], axis=1)
    down = deq.pop(f"{sw}.down_proj.weight")
    ex = "mtp.layers.0.mlp.experts"
    for name, q, b in ((f"{ex}.gate_up_proj", gate_up, base[f"{ex}.gate_up_proj"]),
                       (f"{ex}.down_proj", down, base[f"{ex}.down_proj"])):
        if q.shape != b.shape:
            raise SystemExit(f"{name}: {q.shape} against the base head's {b.shape}")
        # A 4-bit round trip of the same weights stays near 0.12 of their spread; the
        # release's two heads differ by 0.34 in their experts.
        rel = (mx.sqrt(mx.mean((q.astype(mx.float32) - b.astype(mx.float32)) ** 2))
               / mx.sqrt(mx.mean(b.astype(mx.float32) ** 2))).item()
        print(f"{name}: quantized against base, relative RMS difference {rel:.3f}")
        if rel > 0.2:
            raise SystemExit(f"{name}: not the base head's experts (relative RMS {rel:.3f}); pick another --base")
        deq[name] = b
    router = "mtp.layers.0.mlp.gate.weight"
    if not mx.array_equal(deq[router], base[router]).item():
        raise SystemExit(f"{router} differs from the base head's: it was not the starting point")
    missing = sorted(set(base) - set(deq))
    extra = sorted(set(deq) - set(base))
    if missing or extra:
        raise SystemExit(f"names differ from the release head: missing {missing}, extra {extra}")
    for k, v in deq.items():
        if v.shape != base[k].shape:
            raise SystemExit(f"{k}: {v.shape} against the release's {base[k].shape}")
    return deq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=RELEASE)
    ap.add_argument("--revision", default=None,
                    help=f"commit of --repo (default: {RELEASE_HEAD[:10]} for the release, else its main branch)")
    ap.add_argument("--from-mlx", default=None, help="an MLX-quantized repo whose mtp.* tensors to dequantize")
    ap.add_argument("--base", default=None, help="the bf16 head directory --from-mlx takes its routed experts from")
    ap.add_argument("--out", default=os.path.expanduser("~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp"))
    a = ap.parse_args()
    out = Path(os.path.expanduser(a.out))
    src = a.from_mlx or a.repo
    rev = a.revision or (RELEASE_HEAD if src == RELEASE else None)
    sha = HfApi().model_info(src, revision=rev).sha
    raw = fetch_mtp(src, sha)
    if a.from_mlx:
        if not a.base:
            raise SystemExit("--from-mlx needs --base, the bf16 head it was tuned from")
        base_dir = Path(os.path.expanduser(a.base))
        base = mx.load(str(base_dir / "mtp.safetensors"))
        cfg_src = json.load(open(hf_hub_download(src, "config.json", revision=sha)))
        tensors = from_mlx(raw, cfg_src.get("quantization") or cfg_src.get("quantization_config") or {}, base)
        cfg = json.loads((base_dir / "config.json").read_text())
        cfg["mtp_source"] = f"{src}@{sha} (dequantized; routed experts from {cfg.get('mtp_source', base_dir.name)})"
    else:
        tensors = raw
        cfg = json.load(open(hf_hub_download(src, "config.json", revision=sha)))
        cfg["model_type"] = "qwen4_mtp"
        cfg["target_model_type"] = "qwen4_moe"
        cfg["mtp_source"] = f"{src}@{sha}"
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "mtp.safetensors"), tensors)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    total = sum(v.nbytes for v in tensors.values())
    print(f"wrote {len(tensors)} tensors, {total / 1e9:.2f} GB, from {src}@{sha[:10]} to {out}")


if __name__ == "__main__":
    main()
