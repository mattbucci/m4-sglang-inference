# 13 · M4-Q · Inkling-2-Mini DSpark speculative decoding on the MLX native-cache path

Kind: experiment. Box: m4 (exclusive serving window). Effort: several days (port + gates).

## Why

`inkling2` decodes at 29.9 / 28.2 / 25.5 tok/s at 1K / 8K / 32K on this rig (patch 045,
native cache mode). Plain mlx-lm on the same checkpoint reads 32.2 tok/s at 1K, and the
published runs of ml-explore/mlx-lm#2086 read 32 on an M3 Ultra, 39 on an M4 Max and 29 on an
M5 Pro, against a memory-bus ceiling near 140 tok/s for 3.4B active parameters at ~4.5 bits.
The looped forward (48 layer visits per token) is launch-bound on every Apple chip, so a forward
over a block of eight tokens costs little more than a forward over one: the case where a draft
pays most.

Two drafts of one architecture, both cached on this box:

| Draft | File | vLLM, 1x H200, 7 drafts, greedy | Accept length |
|---|---|---|---|
| Bundled (vendor) | `thinkingmachines/Inkling-2-Mini` `mtp.safetensors` (sha256 `7c3b6513…`; the same file ships in `mlx-community/Inkling-2-Mini-oQ4e-mtp`) | 2.67x | 3.81 |
| Retrained | `intuit/Inkling-2-Mini-dspark` `mtp.safetensors` (sha256 `fe7eefe5…`) | 2.98x | 4.36 |

## The draft

`mtp_config`: 3 layers (hidden 2304, 24 heads / 8 KV heads, head 128, MLP 9216, RoPE theta 1e6,
layers 0 and 2 sliding with window 1024; every layer reads only the newest 1023 context
positions), block 8 (the anchor plus 7 mask positions, which alone propose), an RNN Markov head
(rank 256) that biases each mask position's logits through the target LM head, and context taps
at target layer visits 5, 23, 41 and 48. A tap is the partial attention-residual block sum
entering that visit (the last one is the final-norm output); each draft layer mixes the taps
with its own softmax weights (`fuse_weight`) and projects them to context K/V. The draft
shares the target's normalised embedding and LM head.

## Reference implementation (Apache-2.0)

oMLX (`jundot/omlx`, "Lightning MTP", v0.8.1+) runs this draft on MLX:

- `omlx/patches/inkling2/dspark.py`: the draft model, tap mixing, the Markov head (the LM head
  folded into a `[V, 256]` matrix at bind time), 8-bit draft projections.
- `omlx/speculative/dflash/drafter.py`: the block drafter (context K/V, the bidirectional block
  pass, adaptive depth), `selection.py` for acceptance.
- `omlx/patches/inkling2/cache.py`: a sliding visit's keys, values and four conv windows kept as
  bounded state in one `ArraysCache` with `trim` / `realign`, so a rejected suffix rolls back
  without copying the window. mlx-lm's `RotatingKVCache` cannot trim once it wraps, which is
  the first blocker on our side.
- `omlx/patches/inkling2/model.py` (tap capture), `verify_attention.py` and
  `verify_experts.py` (eight-row verify kernels).

## Method

1. Tap capture: record the four taps from the mlx-lm Inkling forward in native cache mode
   (prefill chunks and decode steps), per request, without changing its outputs (greedy text
   still token-identical to mlx-lm on the same chunks).
2. Rollback: give the native cache list a trimmable sliding state (port of oMLX `cache.py`) and a
   conv-window snapshot; unit test: trim after a verify equals a cache that never saw the rejected
   tokens, for wrapped and unwrapped windows.
3. Draft: load `mtp.safetensors` into a port of the DSpark model, bind it to the target, keep its
   context K/V per request; unit test against oMLX's draft logits on a fixed context.
4. Verify loop in the runner (one request, greedy first, then sampled acceptance as in patch 040):
   draft 7, verify 8 in one target forward, keep the agreeing prefix plus the bonus token, trim.
   Greedy text must stay token-identical to the plain native path on the same chunking.
5. Measure on the regression instrument (1K / 8K / 32K) and on archived omp agent turns, both
   drafts, display asleep; report accept length, decode tok/s and TTFT against the plain arm.

## Gates

validator 3/3, thinking VERIFIED, codegen 8/8 (2,048-token cap), defaults 8/8, greedy parity
with the plain arm, and the sampled agentic turns' text distribution unchanged (patch 040's
acceptance rule).

## Results (v1, patch 046)

- Acceptance outside the server: intuit draft accept length 4.06 (vLLM H200 4.36), bundled 3.26 (3.81); a draft
  block costs 10.2 ms.
- Target forward cost on this MoE grows with verify rows: 34.0 / 51.9 / 68.6 / 100.2 ms for 1 / 2 / 4 / 8 rows at
  1K, because each extra row reads more distinct experts. Short drafts win.
- Rollback: the oMLX bounded sliding state is not needed. After a multi-row update mlx-lm's rotating window holds
  its newest window - 1 old rows plus the new rows, so its tail cuts exactly; the conv state is cut from the window
  the layer computed (recorded by the tap capture); full-attention KV lowers its offset. Replaying the kept rows
  instead cost more than it saved (26.7 tok/s at 3 drafts).
- Server, greedy 256-token decode: 36.3 tok/s with 3 drafts against 32.0 plain (+13 %); 33.6 / 31.5 / 29.0 with
  4 / 5 / 7. Sampled as omp sends it (temperature 1.0): 32.4 against 31.1. Gates pass with the draft on.
- Receipt: `benchmarks/dspark/inkling2-dspark-2026-11-28.json`.

## Disposition

v1 landed opt-in (patch 046). Open levers: a verify-shape expert kernel so a several-row verify reads each expert
once (oMLX `verify_experts.py`, which also speeds one-row decode), and a cheaper draft (compile the block, quantise
the Markov matrix). [Issue #39](https://github.com/mattbucci/m4-sglang-inference/issues/39); the rest of the
native-cache gaps (radix cache, image input, batched decode):
[issue #40](https://github.com/mattbucci/m4-sglang-inference/issues/40).
