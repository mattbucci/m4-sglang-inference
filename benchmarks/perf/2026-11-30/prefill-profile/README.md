# Where a qwen36 prefill chunk's time goes (issue #27)

Raw MLX (`scripts/bench/mlx_prefill_family_profile.py`), Qwen3.6-35B-A3B-4bit,
the second 4,096-token chunk of an 8,192-token prompt. Each module's input and
output are evaluated around the call.

| | Layers | ms per layer | Share | Matmul work (GFLOP) | Rate (GFLOPS) |
|---|---:|---:|---:|---:|---:|
| Gated DeltaNet | 30 | 60.9 | 36 % | 275 (projections only) | n/a |
| Routed experts + shared expert | 40 | 46.7 | 36 % | 232 | 4,970 |
| Attention (4,096 queries, 8,192 keys) | 10 | 137.2 | 27 % | 704 | 5,130 |

- Unwrapped chunk: 4.80 s (853 tok/s). With every module synchronised: 5.12 s.
  Outside the three families: 0.05 s.
- Matmul work is computed from the config (hidden 2,048; attention 16 heads of
  256, 2 KV heads; DeltaNet 16 key and 32 value heads of 128; 8 of 256 experts
  of 512 plus a shared 512). The reference rates are 7,534 GFLOPS for a bf16
  matmul and 5,899 for a 4-bit quantized matmul at 4,096 rows
  (`docs/performance-ceiling.md`).

One DeltaNet layer by part (`qwen36-deltanet-parts.json`, ms at 4,096 rows):
`in_proj_qkv` 20.9, `in_proj_z` 10.5, `out_proj` 10.5, delta-rule kernel 13.4,
conv 1.4, norm 1.0, gate projections 0.3; whole module 59.5. The three large
projections do 275 GFLOP in 41.9 ms, 6,560 GFLOPS.

Delta rule (`delta-kernel-vs-chunked.json`, random inputs of the same shapes):
the Metal kernel takes 12.9 ms; mlx-vlm's chunked scan takes 27.6 / 34.5 /
79.1 / 256.7 ms at chunk 32 / 64 / 128 / 256.

Reading: the per-module synchronisation costs 7 %, so the chunk is not held
back by many small launches. The DeltaNet projections run above the isolated
quantized-matmul rate, the experts at 84 % of it, attention at 68 % of the
bf16 rate.

One MoE block by part (`expert_parts.py`, `qwen36-expert-parts.json`, ms at
4,096 rows, random inputs so all 256 experts are in use): the three routed
matmuls 11.6 / 11.6 / 12.1 (up, gate, down; 32,768 rows each), shared expert
4.0, weighted sum 2.0, unsort 1.3, sort and gather 1.0, routing 1.0, router
gate 0.8 to 1.2, SwiGLU 0.5; whole module 44.4. A routed matmul does 68.7 GFLOP
in 11.6 ms, 5,920 GFLOPS: the isolated quantized-matmul rate. A plain quantized
linear of one expert's shape on the same 32,768 rows takes 13.3 ms, and its
time is proportional to output width (13.7 / 25.1 / 48.0 ms at 512 / 1,024 /
2,048), so joining the up and gate matmuls into one would save nothing. With
`sorted_indices=False` the same matmul takes 40.5 ms; mlx-vlm sorts.

Conclusion: all three families run at the rate of the MLX kernel they call.
The gap to the arithmetic ceiling is the gap between those kernels and the
ceiling, not scheduling, launches or layout in the serving path.

Not measured: real routing (skewed expert loads), the served path (it measured 857 tok/s at 1K in
`docs/performance-ceiling.md`, the same as raw here), the parts inside the
expert and attention modules, and other chunk sizes.
