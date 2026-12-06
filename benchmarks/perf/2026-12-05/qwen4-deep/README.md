# qwen4 at depth: 6/6 recall at 187K tokens, the 245K rung stopped by the OOM guard at 205K

The production `qwen4` preset (MTP head drafting, vision on) on the 256K recipe: `CTX=262208 MEM_FRAC=0.5
CHUNKED=1024`, one request. `deep.sh` (cold decode, then the 215,040-label recall rung), `recall.sh`
(`LABEL=` rung with the native prefix cache at 0.5 GB and the MLX buffer cache at 2 GB).

## Cold requests (`cold.json`, 256-token replies, `published_shape_sweep.py`)

| Prompt tokens | TTFT | Prefill | Decode | qwen36 at 64,919 / 129,887 |
|---:|---:|---:|---:|---|
| 60,255 | 121.8 s | 494.7 tok/s | 46.6 tok/s | 487.7 / 60.6 |
| 120,479 | 254.6 s | 473.2 tok/s | 39.0 tok/s | 326.9 / 44.2 |

Prefill holds with depth (the sparse-attention layers read a 2,048-key budget); qwen36's falls by a third.
Decode is below qwen36's on this filler (the MTP head keeps fewer drafts on it than on code: the SWE-bench
cell's turns at 64K and over decoded at 66 tok/s). Wired peak 40.9 GB.

## Recall (`probe_depth_recall.py`, six needles in one prompt, seed 42)

| Label | Prompt tokens | Result | Wired peak |
|---:|---:|---|---:|
| 163,840 | 187,276 (verified) | **6/6**, 448 s | 34.9 GB |
| 215,040 | 244,643 | server stopped at 204,800 tokens | 39.5 GB / 35.6 GB |

The 215,040 rung died twice at the same chunk (204,800 tokens filled), once with the defaults and once with
the prefix cache at 0.5 GB and the buffer cache at 2 GB: free memory sat near 10 GB for the last minute of
the prefill and a chunk's transient took it under the OOM guard's 8 GB (`scripts/common/oom_guard.sh`), which
killed the server. The KV cache itself is small (10 attention layers × 2 KV heads × 256 × 2 × bf16 =
20 KB a token, 4 GB at 200K); the weights, the n-gram table and other processes fill the rest. So the
preset's deep ceiling under the guard is about 200K tokens; 187K recalls every needle.

No traceback in any serve log. `summary.txt`, `logs/` (serve logs and wired-memory samples).
