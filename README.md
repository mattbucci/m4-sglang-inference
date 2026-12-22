# Apple Silicon Inference: SGLang + MLX on M4 Pro

Long-context LLM inference on an Apple M4 Pro Mac mini (64 GB unified memory) with SGLang's
native MLX backend: **SGLang v1.0.1** (`48602b7`) + 9 patches ([patches/README.md](patches/README.md)).
The target workload is single-user agentic coding at long context (tool-call-heavy multi-turn
sessions over 10K–100K-token codebase prefixes), where decode speed at depth matters more
than peak batch throughput. Known issues and open work are
[GitHub issues](https://github.com/mattbucci/m4-sglang-inference/issues), labelled by type (`known-issue`, `bug`, `enhancement`), `area:` and
priority (`P1`–`P3`); experiment specs are in [experiments/](experiments/README.md).

## Results

- **`qwen4`** (Qwen4-35B-A3B) is the production model: images, one request at a time, 95 tok/s
  on a prompt mix with its MTP head (84 plain). **`qwen36`** (Qwen3.6-35B-A3B+VL) is the agentic and vision
  model: 125 tok/s on the mix with its MTP head (103 plain); codegen, vision, video STRONG.
- **256K single-user context validated**: 6/6 multi-needle recall at every rung to 245K realized
  tokens, 45 tok/s decode at 130K ([docs/long-context.md](docs/long-context.md)).
- **SWE-bench Lite**, 26 sealed instances: qwen36 patches 25 of 26 and resolves 12 in 96 min; the
  local scorer resolves all 26 gold patches ([docs/agentic.md](docs/agentic.md)).
- **Drafts on the dense models**: the Qwen3.8-27B, Qwen3.6-27B and `gemma4-31b` launches verify
  drafted tokens and decode at 24–26 tok/s at 1K against 12–15 plain (‖ below).

### Single-user decode across the fleet

![Decode tok/s per model: fastest point and deepest measured input](benchmarks/all_models_decode.png)

![Decode tok/s against context, one panel per model class](benchmarks/all_models_context.png)

Single user, 64 output tokens, server-verified depth (`actual_input_tokens` == label), served
with `CTX=36000 MEM_FRAC=0.45 SGLANG_MLX_CACHE_LIMIT_GB=2 --disable-radix-cache`. These rows
are the regression baselines (`benchmarks/baselines.json`; `scripts/bench/bench_regression.sh <preset>`
compares a live server against them). [`generate_charts.py`](scripts/bench/generate_charts.py)
draws them plus the cold receipts for deeper input; a hatched bar stops short of 128K.

| Preset | Checkpoint (mlx-community) | Type | Wts | tok/s @1K / 8K / 32K | TTFT @32K | Context |
|--------|---------------------------|------|:---:|:--------------------:|:---------:|:--------|
| `qwen36` | `Qwen3.6-35B-A3B-4bit` + MTP head | MoE+DeltaNet+VL | 17 GB | 104.2 / 84.0 / 65.5 | 59 s | **256K validated** |
| `coder-30b` | `Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ` | MoE (3B active) | 16 GB | 88.6 / 57.7 / 33.0 | 98 s | 32K measured, 256K label |
| `qwen3-moe` | `Qwen3-30B-A3B-4bit-DWQ` | MoE (3B active) | 16 GB | 89.1 / 58.6 / 33.1 | 96 s | 32K measured, 256K label |
| `nemotron-30b` | `NVIDIA-Nemotron-3-Nano-30B-A3B-4bit` | NemotronH (Mamba2+Attn+MoE) | 17 GB | 91.8 / 90.2 / 78.8‡ | 48 s | 32K measured |
| `flint` | `flint-oQ8e` (`MODEL=RecursiveSI/flint-int4` for the fast 4-bit) | MoE 40B-A2.5B, SWA + sinks | 42 GB | 71.5 / 66.8 / 55.0 (int4: 109.6 / 98.9 / 74.9) | 54 s | 32K preset, 128K measured |
| `inkling2` | `Inkling-2-Mini-4bit` + DSpark draft | looped MoE 26B-A3.4B, SWA | 17 GB | 51.3 / 56.0 / 42.6¶ | 84 s | 32K measured, 131K served |
| `qwen4` | `Qwen4-35B-A3B-4bit` + MTP head | MoE+DeltaNet+sparse attn+VL | 32 GB | 96.1 / 81.4 / 76.5 | 51 s | 63 tok/s at 120K, 187K recall |
| `gemma4` | `gemma-4-26b-a4b-it-4bit` + draft | MoE 26B-A4B, SWA + VL | 14 GB | 74.7 / 62.2 / 49.0 | 63 s | 32K preset |
| `qwen35-9b-8bit` | `Qwen3.5-9B-MLX-8bit` | DeltaNet hybrid+VL | 10 GB | 27.4 / 26.1 / 23.4 | 96 s | 32K measured |
| `devstral` | `Devstral-Small-2-24B-Instruct-2512-4bit` | Dense+VL (Mistral3) | 14 GB | 16.5 / 15.3 / 12.1 | 277 s | 32K measured |
| `qwen36-27b` | `Qwen3.6-27B-4bit` + draft | DeltaNet hybrid+VL | 14 GB | 28.4 / 27.4 / 20.9 | 305 s | 32K measured, 256K label |
| `qwen36-27b` + `MODEL=…/Qwen3.8-27B-4bit` | `Qwen3.8-27B-4bit` + draft | DeltaNet hybrid+VL | 15 GB | 15.2 / 14.7 / 13.5‡‖ | 279 s | 32K measured, 131K served |
| `qwen36-27b` + `MODEL=mattbucci/Qwopus3.8-27B-Coder-Flash-MLX-4bit` | in-house, published, + draft | DeltaNet hybrid+VL | 15 GB | 14.6 / 14.2 / 13.2‖ | 302 s | 32K measured, 131K served |
| `qwen35` | `Qwen3.5-27B-4bit` | DeltaNet hybrid+VL | 15 GB | 15.0 / 14.5 / 13.1 | 305 s | 32K measured, 256K label |
| `qwen3-32b` | `Qwen3-32B-4bit-DWQ` | Dense | 18 GB | 12.2 / 10.7 / 7.5† | 494 s | 32K at `MEM_FRAC=0.5` |
| `gemma4-31b` | `gemma-4-31b-it-mxfp4` + draft | Dense 31B, SWA + VL | 16 GB | 23.0 / 19.2 / 18.8 | 374 s | 32K preset |

† The 0.45 pool caps `qwen3-32b` requests at 25,241 tokens, so its 32K point is served at
`MEM_FRAC=0.5`. ‡ Cold-sweep receipt on the preset defaults (`benchmarks/perf/2026-11-13/rerun/`).
¶ DSpark on (patches 046-047, the preset default); without the draft
29.9 / 28.2 / 25.5. The instrument's random-token prompts draft unusually well; on repo text, 256 greedy
tokens read 30.6 → 42.3 tok/s at 1K and 16.9 → 20.8 at 131K (`benchmarks/dspark/`).
‖ Without the draft; these launches draft by default (patches 065-067): Qwen3.8-27B 26.2 at 1K, 22.4
deep (`benchmarks/perf/`). The other draft rows are measured with their draft on.
**DeltaNet and Mamba2 hold decode flat at depth** (85–88 % of short-context speed at 32K)
while Qwen3's full attention halves or worse. Flint checkpoints and the published M4 Pro engine
targets: [docs/flint.md](docs/flint.md).

### Hardware ceiling, prefill and several streams

![Measured tok/s as a share of the hardware ceiling](benchmarks/all_models_ceiling.png)

Decode is bound by the memory bus (243 GB/s measured), prefill by GPU arithmetic (7,534 GFLOPS).
Without drafts dense presets decode at 82–95 % of that ceiling; MoE presets carry 3–5 ms of fixed
work per step that no byte accounts for ([docs/performance-ceiling.md](docs/performance-ceiling.md)).

![Aggregate decode tok/s against concurrent streams](benchmarks/all_models_concurrency.png)

Aggregate tok/s at 1 / 2 / 4 / 8 streams on the preset defaults (`MAX_RUNNING=8`): coder-30b
and qwen3-moe 95 / 120 / 149 / 181, flint 68 / 91 / 127 / 151, nemotron-30b 92 / 129 / 153 / 161,
qwen36 100 / 104 / 107 / 103 (205 at 8 with batched decode, see Presets).

### SWE-bench Lite (26 sealed instances)

![SWE-bench Lite, 26 sealed instances per cell](benchmarks/bakeoff_swebench_lite.png)

| Cell | Scaffold | Non-empty | Resolved | Wall |
|------|----------|:---------:|:--------:|-----:|
| **`qwen36`** | omp | 25/26 | **12/26** | 96 min |
| `qwen4` (MTP head), thinking on | omp | 18/26 | 13/26 | 258 min |
| `inkling2` (Inkling-2-Mini, DSpark) | omp | 22/26 | 13/26 | 357 min |
| `flint` (oQ8e, thinking on) | omp | 21/26 | 12/26 | 372 min |
| Qwen3.8-27B (`qwen36-27b`) | omp | 24/26 | 11/26 | 476 min |
| Qwopus3.8-27B-Coder-Flash | omp | 23/26 | 9/26 | 384 min |
| `qwen4`, thinking off | omp | 19/26 | 10/26 | 242 min |
| `qwen4`, no test environments | omp | 21/26 | 9/26, Docker 7/26 | 226 min |
| `coder-30b` | omp | 25/26 | 5/26 | 147 min |
| `nemotron-30b` | omp | 18/26 | 3/26 | 119 min |
| `qwen3-moe` | omp | 11/26 | 1/26 | 58 min |
| `qwen36` | opencode | 26/26 | 9/26 | 87 min |

Resolved is the local scorer's count. It resolves all 26 gold patches and matches Docker
(3090 rig) on 50 of 52 verdicts. An
instance whose session read the answer is not counted. A gap of two or three instances between cells is sampling noise. One scaffold
lane, omp 18.12.2 (the 3090's pin). Sealed harness, Docker counts,
per-cell notes and the ranking: [docs/agentic.md](docs/agentic.md).

### Quality

![Quality evals per model](benchmarks/quality/quality_comparison.png)

| Preset | MMLU | HumanEval | LAB-Bench | Needle | codegen | vision | video | thinking |
|--------|:----:|:---------:|:---------:|:------:|:-------:|:------:|:-----:|:--------:|
| `qwen4` | 75 | 85 | 38.9 | 100 | **STRONG** | **STRONG** | n/a | **VERIFIED** |
| `qwen36` | 85 | 85 | 32.6 | 100 | **STRONG** | **STRONG** | **STRONG** | **VERIFIED** |
| `qwen36-27b` (Qwen3.6-27B) | 89 | 100 | 35.4 | 100 | **STRONG** | **STRONG** | **STRONG** | **VERIFIED** |
| `qwen36-27b` + Qwen3.8-27B | 86 | 90 | 43.4 | 100 | **STRONG** | **STRONG** | **STRONG** | **VERIFIED** |
| `qwen36-27b` + Qwopus3.8-27B-Coder-Flash | 84 | 90 | 40.0 | 100 | **STRONG** | **STRONG** | **STRONG** | **VERIFIED** |
| `coder-30b` | 84 | 100 | 32.0 | 100 | **STRONG** | n/a | n/a | validate gate |
| `qwen3-moe` | 85 | 75 | 29.7 | 100 | **STRONG** | n/a | n/a | validate gate |
| `flint` (oQ8e) | 81 | 75 | 13.7 | 100 | **STRONG** | n/a | n/a | **VERIFIED** |
| `nemotron-30b` | 86 | 95 | 20.0 | 100 | **STRONG** | n/a | n/a | **VERIFIED** |
| `qwen35` | 90 | 100 | 42.9 | 100 | **STRONG** | **STRONG** | PARTIAL | **VERIFIED** |
| `qwen35-9b-8bit` | 81 | 80 | 42.9 | 100 | **STRONG** | **STRONG** | **STRONG** | validate gate |
| `qwen3-32b` | 90 | 95 | 33.1 | 100 | **STRONG** | n/a | n/a | validate gate |
| `devstral` | 71 | 55 | 34.3 | 100 | **STRONG** | **STRONG** | PARTIAL | n/a |

MMLU 100, HumanEval 20 (nemotron: chat), LAB-Bench 175, needle to 16K (`benchmarks/quality/`).
Checkpoint audits and in-house builds: [docs/quality.md](docs/quality.md).

## Presets

`[OK]` presets pass their gates (`validate_capabilities.py`, probe trio, chat-template check);
`[WIP]` presets have not run them on this stack.

| Preset | Model | Notes |
|--------|-------|-------|
| `qwen36` [OK] | Qwen3.6-35B-A3B MoE+DeltaNet+VL | agentic + vision; MTP draft (095), off past 64K or with `DSPARK_DRAFT=`; `MODEL=<dir>` serves an in-house build |
| `coder-30b` [OK] | Qwen3-Coder-30B-A3B-DWQ MoE | fastest decode, direct chat-completion codegen |
| `qwen3-moe` [OK] | Qwen3-30B-A3B-DWQ MoE | |
| `qwen3-32b` [OK] | Qwen3-32B-DWQ dense | 32K ceiling (dense attention) |
| `qwen35` [OK] | Qwen3.5-27B DeltaNet hybrid+VL | |
| `qwen35-9b-8bit` [OK] | Qwen3.5-9B 8-bit | 10 GB resident |
| `qwen36-27b` [OK] | Qwen3.6-27B dense DeltaNet+VL | `MODEL=mlx-community/Qwen3.8-27B-4bit` serves Qwen3.8-27B (validator 4/4); `MODEL=mattbucci/Qwopus3.8-27B-Coder-Flash-MLX-4bit` the Qwopus coding fine-tune (validator 3/3) |
| `devstral` [OK] | Devstral 24B + image VLM | custom chat template (`scripts/devstral_chat_template.jinja`) |
| `nemotron-30b` [OK] | NemotronH Mamba2+Attn+MoE | `nemotron_3` reasoning parser; eight slots, decode steps of several requests run as one forward (patch 060) |
| `flint` [OK] | Recursive Flint 40B-A2.5B coding-agent MoE | oQ8e default; `MODEL=RecursiveSI/flint-int4` decodes 53 % faster in 20 GB less, also oQ6e / oQ4e; [docs/flint.md](docs/flint.md) |
| `gemma4-31b` [OK] | Gemma 4 31B dense+VL (`gemma-4-31b-it-mxfp4`) | 32K context, radix cache on; cold read about 85 tok/s, a follow-up turn on a cached 17K prefix in 5 s; validator 3/3, thinking VERIFIED, vision and codegen STRONG |
| `gemma4` [OK] | Gemma 4 26B-A4B MoE+VL (`gemma-4-26b-a4b-it-4bit`) | 32K context, radix cache on; a 32K cold read in 69 s, its radix hit in 2 s; validator 3/3, thinking VERIFIED, vision and codegen STRONG, depth recall 6/6 at 32K |
| `inkling2` [OK] | Inkling-2-Mini 26B-A3.4B looped MoE | own env (`setup_inkling_env.sh`, mlx-lm PR 2086); native cache mode (045): four slots, one decode forward (056-058), follow-up prefix cache (048, 063), images (085); validator 3/3, thinking VERIFIED, codegen and defaults 8/8; DSpark draft on (046-047) |
| `qwen4` [OK] | Qwen4-35B-A3B MoE+DeltaNet+sparse attention | own env (`setup_qwen4_env.sh`, mlx-lm PR 2141); production; native cache mode + prefix cache (077), one slot, images, MTP draft (081); every gate passes |
| `coder-next` | Qwen3-Coder-Next-80B | infeasible on 64 GB |
| `smol-docling` | 256M VLM | smoke test only |

Every preset sets `--mlx-enable-sampling` (per-request temperature / top-p / top-k / min-p;
greedy stays bit-stable argmax; a request with no sampling fields takes the checkpoint's
generation config, or the preset's `SAMPLING_FALLBACK` where the checkpoint ships none:
`qwen3-32b`, `qwen3-moe`, `qwen35-9b-8bit`). Hybrid presets and `flint` run the radix cache
and keep the pipelined decode loop under it (patch 028, +5–25 % decode tok/s; `SGLANG_MLX_HYBRID_OVERLAP=0` restores the normal
loop). `launch.sh` knobs: `CTX`, `MEM_FRAC`,
`CHUNKED`, `MAX_RUNNING`, `MAX_TOTAL_TOKENS`, `MODEL`, `EXTRA_ARGS`, `--kv-cache` (accepted,
inert on this backend: KV stays bf16).

Several streams on the Qwen3.5/3.6 presets: `SGLANG_MLX_BATCH_MROPE_DECODE=1` (patch 035, the
`qwen35`, `qwen35-9b-8bit`, `qwen36` and `qwen36-27b` default; `MAX_RUNNING=8` on `qwen36` and
`qwen35-9b-8bit`, 4 on `qwen36-27b`) decodes a step of several requests as one forward. Aggregate tok/s at 1 / 2 / 4 / 8 streams: qwen36 94.6 / 124.5 /
163.9 / 187.7 (93.3 / 92.1 / 97.7 / 95.6 with one forward per request), qwen36-27b 15.1 / 27.7 / 39.8 /
37.9 (14.9 / 15.6 / 16.0 / 15.0; Qwen3.8-27B and Qwopus within 1.5 tok/s of it); a single stream does not move. With the flag a greedy request's text depends on which of its
steps had company (one row and several rows round differently in MLX); `=0` keeps solo text under load.
Receipts: `benchmarks/perf/2026-11-10/concurrent/VERDICT.md`, `benchmarks/perf/2026-11-12/streams/`,
`benchmarks/perf/2026-11-29/streams/`.

## Quick start

```bash
./scripts/setup.sh                          # conda env, SGLang v1.0.1, MLX deps, 9 patches + gates
source scripts/common.sh                    # SGLANG_USE_MLX=1 and the MLX env; always before launching

./scripts/launch.sh qwen4                   # PRODUCTION (any preset from the table above)

# Long-context (OOM guard mandatory for ≥32K: macOS has no OOM killer)
bash scripts/common/oom_guard.sh &
CTX=140000 MEM_FRAC=0.5 CHUNKED=1024 EXTRA_ARGS="--disable-radix-cache" bash scripts/launch.sh qwen36

# Agentic coding (qwen36 on the omp scaffold, thinking off via the proxy)
bash evals/swebench/vendor_omp.sh           # sha-pinned omp 18.12.2 into evals/swebench/bin/
PRESET=qwen36 INSTANCES=3 bash evals/swebench/smoke.sh   # server + proxy + sealed rollout
python evals/swebench/no_thinking_proxy.py &   # manual: scaffold → :23335 → SGLang :23334

# Capability gates (server up on PORT 23334)
python scripts/eval/validate_capabilities.py --port 23334   # basic + thinking gate
python scripts/eval/probe_thinking.py        --port 23334   # content-aware reasoning probe
python scripts/eval/probe_vision.py          --port 23334   # content-aware image probe
python scripts/eval/probe_codegen.py         --port 23334   # 2-task / 8-test codegen probe
bash   scripts/eval/probe_all.sh                            # probe trio across presets

# Pre-launch checkpoint audits (no server)
python scripts/eval/check_mlx_quant_scales.py   <repo-or-path>
python scripts/eval/audit_mlx_quant_metadata.py
python scripts/eval/validate_chat_template.py --model <path>

# Benchmarks and evals
scripts/bench/bench_regression.sh qwen36                    # decode tripwire vs benchmarks/baselines.json
bash   scripts/bench/bench_256k_all.sh                      # long-context sweep (guard first)
python scripts/eval/eval_and_chart.py --run --port 23334 --tag "qwen36"   # MMLU / HE / LAB-Bench / needle
python3 .github/actions/docs-check/docs_check.py --root .   # docs rules (README skeleton, sizes, dates)
```

Memory rules: never raise `MEM_FRAC` above the 0.7 default (it is a fraction of total system
RAM; 0.85 has hard-locked the box), go down to 0.4–0.5 for 32K+ work, and run the OOM guard
(it pkills the server when `kern.memorystatus_level` reports under 8 GB available).

Prerequisites: Apple Silicon Mac with ≥ 64 GB unified memory, macOS 26+ (Tahoe), Xcode CLT,
Python 3.12, ~200 GB disk for models. Reference rig: Mac mini (Mac16,11), M4 Pro 14-core CPU /
20-core GPU, 64 GB LPDDR5 (~273 GB/s), macOS 26.2.

## Stack

| Component | Version |
|-----------|---------|
| SGLang | **v1.0.1** (`48602b7`) + 9 patches |
| MLX | 0.32.4 |
| mlx-lm | git `736ab0d` (0.32.3.dev, carries the Flint model) |
| mlx-vlm | 0.6.5 |
| PyTorch | 2.13.0 (MPS) |
| transformers | 5.19.0 |
| Python | 3.12 |

Manual install, equivalent to `scripts/setup.sh`:

```bash
conda create -y -n sglang-101 python=3.12 && conda activate sglang-101
conda install -y -c conda-forge "rust>=1.88"   # SGLang builds a Rust extension at install time
git clone --depth 1 --branch v1.0.1 https://github.com/sgl-project/sglang.git components/sglang
cd components/sglang
for p in ../../patches/0[0-9][0-9]-*.patch; do git apply "$p"; done
cd python && cp pyproject_other.toml pyproject.toml
pip install -e ".[srt_mps]"
pip install "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@736ab0d8c1d0edc79c3d798044fe6904e2fa23be"   # Flint model
pip install "mlx-vlm==0.6.5" --no-deps    # --no-deps keeps SGLang's transformers / mlx-lm pins
```

**Patches** (rationale, gates and per-patch tests in [patches/README.md](patches/README.md)):
002 MPS defaults · 003 MLX quantization-config shape ·
005 attention-wrapper varargs · 007 MPS tensor shim + multimodal shm · 008 VLM/hybrid
integration (mlx_vlm loader, radix-for-hybrids, NemotronH, MLX buffer-cache cap) ·
014 HF processor fixes · 015 attention-cache pre-sizing · 018 auxiliary-slot admission
eviction · 019 Flint support · 020 last-token prefill logits · 021 sliding-window prefix
snapshots · 022 pool-backed cache append · 023 release finished requests · 024 wired-limit
env (`SGLANG_MLX_WIRED_LIMIT_GB`, default 0: the IOGPUFamily panic mitigation) ·
025 DiffusionGemma structured reads (CUDA/ROCm hosts) · 026 continuation-chunk DeltaNet
tracking · 027 incremental chat-prompt tokenizer + lazy multimodal decode-back
(`SGLANG_INCREMENTAL_TOKENIZE`, from the 3090's patch 072) · 028 pipelined decode loop
under the radix cache · 029 SDPA block ladder (opt-in) · 030–032 fused decode launches
(on in `qwen36`) · 033–035 mRoPE prefix-hit positions, per-request delta, batched decode ·
036 windowed lookahead view · 037 fused Flint MoE block (on in `flint`) · 038 decode
submission in parts (5 in `flint` and `qwen36`) · 039 scheduled snapshot evaluation ·
040 prompt-lookup drafts for a lone request on a dense checkpoint (opt-in) · 041 sampling
defaults for a checkpoint with no generation config.

**Gate protocol (publish precondition):** every setup run, and any stack change before its
numbers are published, must pass `scripts/test_patch_gates.sh` (pristine replay +
byte-identity + double-apply rejection; `setup.sh` runs it and aborts on failure),
`scripts/eval/import_smoke.py` (eager import of every patch-touched module + load-bearing
symbols), and the behavioral probe gate (`PRESETS="devstral qwen36" scripts/eval/probe_all.sh`;
verdicts must match `benchmarks/quality/probe-trio/`, and a STRONG→FAIL flip is a
stop-and-investigate finding). Receipts: `benchmarks/patch-gates/`. Patches never go
upstream; they live in `patches/` and the local component tree only.

Sister rigs on the same SGLang stack share eval scripts, calibration findings and
chat-template fixes: the 3090 pair (NVIDIA, AWQ_Marlin) and the R9700 pair (AMD RDNA4, ROCm).

## Repo map

```
patches/                    # numbered patches; see patches/README.md
docs/                       # agentic, flint, long-context, performance-ceiling, quality
experiments/                # Experiment specs (method, probes, dispositions)
benchmarks/                 # Per-model JSON, regression baselines, dated receipts
  quality/                  #   MMLU / HumanEval / needle / probe-trio verdicts / fidelity
  <slug>/                   #   throughput + long-context sweeps
evals/swebench/             # Sealed agentic-coding harness + dated run receipts
scripts/
  launch.sh                 # Unified launcher: launch.sh <preset>
  common.sh                 # Shared MLX env setup
  setup.sh                  # Full setup (env, SGLang clone, patches, gates)
  common/oom_guard.sh       # MANDATORY for ≥32K work
  bench/                    # bench_long_context.py, bench_256k_all.sh, bench_regression.sh
  eval/                     # validate_capabilities, probes, eval_and_chart, audits, patch unit tests
  quantize/                 # in-house 4-bit converter
components/sglang/          # SGLang checkout + applied patches (cloned by setup.sh)
.github/actions/docs-check/ # shared docs rules for the three rig repos
```
