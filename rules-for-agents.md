# Rules for AI Agents

## Inference Engine
**All inference MUST use SGLang with the native MLX backend** (`SGLANG_USE_MLX=1`).
No vLLM, no llama.cpp, no direct mlx_lm serving — SGLang is the serving layer.

## Hardware
- Apple M4 Pro (Mac mini, Mac16,11)
- 64 GB unified memory (shared CPU/GPU)
- 20-core GPU, ~273 GB/s memory bandwidth
- macOS (Darwin)

## Apple Silicon / MLX Constraints

### MLX Backend
- Activated via `SGLANG_USE_MLX=1` environment variable
- Models loaded via `mlx_lm.load()` — requires MLX-format weights
- **Sampling is per request** (`--mlx-enable-sampling`, set by every preset) — temperature,
  top-p, top-k, min-p; a greedy request stays `mx.argmax`
- **A request with no sampling fields takes the checkpoint's `generation_config.json`.**
  A converted checkpoint can ship without one, and the request then decodes at
  temperature 1.0 over the whole vocabulary. Give such a preset `SAMPLING_FALLBACK` in
  `launch.sh` (patch 041, the base model's generation config) and check it with
  `scripts/eval/probe_defaults.py`; `scripts/eval/check_mlx_logit_tail.py` measures how
  much probability the checkpoint leaves in its tail at that default
- No tensor parallelism — single unified memory device
- No CUDA graphs — not applicable on Metal
- No custom all-reduce — single device
- KV cache managed by MLX internally, not by SGLang's memory pool
- Variable-length prefill falls back to serial processing

### Model Format
- **MLX-format models required** — standard HuggingFace (BF16/FP16) or MLX quantized
- AWQ/GPTQ/Marlin models from CUDA/ROCm repos are NOT compatible
- Pre-quantized models available at `mlx-community/` on HuggingFace; conversion commands under Quantization

### Memory Budget
64 GB unified memory, shared between OS, CPU, and GPU. Practical GPU budget ~55 GB.

| Model | Weights (resident) | Fits? |
|-------|:------------------:|:-----:|
| Devstral-24B 4-bit | ~14 GB | Yes |
| Coder-30B MoE 4-bit | ~16 GB | Yes |
| Gemma 4 26B MoE 4-bit | ~15 GB | Yes |
| Qwen3.5-27B 4-bit | ~15 GB | Yes |
| Flint 40B-A2.5B oQ4e / oQ6e / oQ8e | 23.5 / 32.9 / 42.3 GB | Yes — all three load and serve; oQ8e (the preset default, radix cache on, `CHUNKED=1024`) prefills 27K tokens with the kernel reporting 12.8 GB available (17 GB with `--disable-radix-cache`), so run it with the OOM guard and the desktop lightly loaded. The full-layer pool takes `--max-total-tokens` × 28 KB (3.7 GB at the default 131,072 slots) on top of 28 KB/token per request, and both sit next to 42.3 GB of weights under the 51.8 GB Metal working set: a 77K-token request with the default pool hit Metal OOM, so keep single requests ≤ 64K with the cache on (`CTX=65536 MAX_TOTAL_TOKENS=65536`; the harness hands `CTX` to omp as its context window) or run `--disable-radix-cache` for deeper single-shot work |
| Coder-Next-80B MoE 4-bit | ~42 GB | Untested on the current stack (its load OOMed on the earlier, heavier import surface; a 42 GB Flint load now succeeds) |

### `--mem-fraction-static` on unified memory

**The flag is a fraction of TOTAL system RAM, not "GPU memory."** Discrete-GPU
intuition does not transfer. On a discrete card, `mem-fraction-static=0.85`
leaves the rest of dedicated VRAM for activation scratch on the same chip.
On Apple Silicon there is no separate VRAM — `MEM_FRAC=0.85` means MLX takes
85% of the whole 64 GB pool, leaving the OS itself ~10 GB for kernel + Metal
compile buffers + page cache + transient activation + everything else.

**Tested and crashed:** bumping the default 0.7 → 0.85 to "use the 64 GB
more efficiently" drove macOS compressor + swap to ~150 GB effective usage;
jetsam reaped the server mid-decode, the box hard-locked, reboot required.
**Default 0.7 is load-bearing — do not raise.**

The lever moves *down*, not up. Long-context (128K+) presets override
to 0.4-0.5 because chunked-prefill activation scratch dominates the budget
when context grows. That direction is validated; the up direction is not.

Levers that actually optimize memory on M4 (not `MEM_FRAC`):
- `--max-total-tokens N` — caps KV pool bytes directly
- `--chunked-prefill-size` — caps per-chunk activation scratch
- `--max-running-requests` / `MAX_RUNNING` — bounds concurrent decode state
- Request-side `max_tokens` — caps per-request decode activation
- `chat_template_kwargs={"enable_thinking": false}` — skips the `<think>` channel for non-reasoning workloads, frees the budget for the actual response
- `--max-mamba-cache-size` / `AUX_SLOTS` (hybrid presets, default 64) — the auxiliary-state pool: one slot per live request plus one per radix checkpoint (every prefill chunk end, the prompt-side tracked state, the end state). Unset, SGLang sizes it at 4 × `MAX_RUNNING`, so a single-user server keeps four DeltaNet/Mamba checkpoints in the whole tree and a long prompt evicts its own before the next turn. A slot is ~79 MB on Qwen3.8-27B and ~33 MB on Qwen3.6-35B-A3B, filled lazily; raise it for long agentic sessions, set `AUX_SLOTS=` for the upstream sizing.
- `--mamba-max-states-per-path` / `AUX_PATH_STATES` (3 on the Gemma presets) — the most checkpoints one conversation keeps in the tree, shallowest dropped first. A 1024-token prefill chunk leaves one each, so uncapped, gemma4-31b's sixteen 0.78 GB slots hold three 3K conversations or one 9K one, and a round of more conversations than fit re-prefills every follow-up. Three keeps hits with requests overlapping; two loses them. A new session sharing only an early part of a long conversation (system prompt, tools) starts cold once that conversation's shallow checkpoints are dropped.
- `--kv-cache-dtype` — accepted for CLI compatibility only; the MLX pool stores KV in the attention compute dtype (bf16/fp16), so `turboquant`/`fp8` change nothing on this backend

### Memory Bandwidth
The M4 Pro has ~273 GB/s memory bandwidth. For autoregressive decode, throughput is
memory-bandwidth-bound: each token requires reading all model weights once.

Expected single-user decode speed for 4-bit models:
- 24B model: ~40-60 tok/s (reading ~14 GB per token)
- 30B model: ~30-50 tok/s (reading ~16 GB per token)
- 80B model: ~10-15 tok/s (reading ~42 GB per token)

These are rough estimates — actual speed depends on MLX kernel efficiency and KV cache overhead.

### Tensor Bridge
The SGLang MLX backend converts tensors between PyTorch and MLX:
- Zero-copy on unified memory via `memoryview` (when possible)
- Special handling for bfloat16 (numpy doesn't support it)
- MPS tensors >1 GB kept on CPU to avoid `MPSTemporaryNDArray` allocation crashes

## Server Launch

```bash
source scripts/common.sh
setup_mlx_env
./scripts/launch.sh <model>
```

Always source `common.sh` and call `setup_mlx_env` before launching.

### Launch flags
- `SGLANG_USE_MLX=1` — required, activates MLX backend
- `SGLANG_INCREMENTAL_TOKENIZE` (default 1, set by `common.sh`) — patch 027: a chat request re-encodes only the tail after the last special token shared with a recent prompt; `0` disables, `SGLANG_INCREMENTAL_TOKENIZE_VERIFY=1` cross-checks every call against a full encode
- `--context-length` — max context; limited by available memory
- `--max-running-requests` — concurrent request limit; keep low for large models
- No `--tensor-parallel-size` (always 1)
- No `--quantization` flag needed (MLX handles quantization internally)
- No `--attention-backend` flag (MLX handles attention)
- `--max-mamba-cache-size` — set by `AUX_SLOTS` on the hybrid presets (see Memory above)

## Quantization

### MLX native quantization (preferred)
MLX uses its own quantization format. Convert BF16 HuggingFace models:

```bash
# 4-bit quantization (best speed/quality tradeoff)
python -m mlx_lm.convert --hf-path <hf-model-id> --mlx-path <output-dir> -q --q-bits 4

# 8-bit quantization (better quality, ~2x memory)
python -m mlx_lm.convert --hf-path <hf-model-id> --mlx-path <output-dir> -q --q-bits 8
```

### MoE model quantization — CRITICAL
The same MoE quantization challenges apply to MLX:
- Standard quantization under-calibrates rare experts (inter-expert imbalance)
- Verify model quality after quantization with `scripts/eval/eval_comprehensive.py`
- If quality is poor, try 8-bit quantization or use a model with proper calibration

### DeltaNet/Mamba/SSM layers — caution
Models with recurrent state (DeltaNet, Mamba, SSM) accumulate quantization error:
`S(t) = gating * S(t-1) + delta`
- INT4 quantization may destroy output quality on these layers
- Qwen3.5-27B and Coder-Next-80B have DeltaNet layers
- Consider 8-bit or BF16 for these models if quality is poor at 4-bit

## Benchmarking

### Methodology
- Use `sglang.bench_serving` for accurate TPOT measurement when possible
- `bench_all_unified.py` runs the context and concurrency sweeps through `sglang.bench_serving`
- Concurrency sweep: 1, 2, 4, 8, 16 (level c sends 4c prompts, uncapped; stream charts draw `concurrent_decode_probe.py` receipts)
- Context sweep: powers of 2 from 128 to model max
- Save to `benchmarks/{model}/results.json`
- Regenerate charts: `python scripts/bench/generate_charts.py` (`--group-by quant|none` regroups the fleet panels)
- Run regression test before committing: `./scripts/bench/bench_regression.sh <model>`
- Regression threshold: >10% deviation triggers alert

### Quiet GPU for timed arms
The MLX server shares the GPU with the desktop: the compositor of a lit display, any app
that draws, and the terminal an agent session animates while it blocks on a foreground
command. On `flint` int4 a lit display costs 3.5 to 4.6 % of decode and 2 to 3 % of cold
prefill, and a session blocked in a foreground wait a further 6 to 10 % of an 8K to 32K
prefill (`benchmarks/perf/2026-11-10/flint/VERDICT.md`).

- Sleep the display for timed arms: `pmset displaysleepnow`; `caffeinate -u -t 5` wakes it.
- Run each timed stage as one background driver and keep the session idle until it ends.
- Record who was on the GPU: `python scripts/bench/gpu_time.py sample <file>` during the
  stage, then `report <file> <label>=HH:MM:SS-HH:MM:SS`. A share names the company an arm
  had, not its cost; an A/B prices it.
- Compare settings inside one window, arms mirrored, the reference arm repeated last.
- Do not quit or suspend the user's apps to quieten the machine.

### Important notes
- MLX kernels compile on first use — first requests will be slow (warmup required)
- Unified memory means no OOM in the traditional sense — system will swap, degrading performance
- Watch `memory_pressure` to detect when models are too large for available memory
- Single-device means no TP overhead, but also no parallelism benefit

## Model support

See [README.md](README.md) for current model status and benchmarks; known issues and open work are GitHub issues.
