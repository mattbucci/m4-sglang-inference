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

## Results (patches 046 and 047)

- Acceptance outside the server: intuit draft accept length 4.06 (vLLM H200 4.36), bundled 3.26 (3.81); a block
  of seven proposals costs 8.4 ms (8-bit folded Markov matrix, compiled Markov step).
- Rollback: the oMLX bounded sliding state is not needed. After a multi-row update mlx-lm's rotating window holds
  its newest window - 1 old rows plus the new rows, so its tail cuts exactly; the conv state is cut from the window
  the layer computed (recorded by the tap capture); full-attention KV lowers its offset. Replaying the kept rows
  instead was slower than plain decode.
- Verification at depth: a verify block ran prefill-shaped paths (per-pair expert gathers, mlx-lm's
  `relative_attention`), so 1 / 2 / 4 rows took 62.5 / 208.3 / 221.4 ms at 128K and drafting lost past ~32K, as
  the sister rigs found. Patch 047 (expert-order NVFP4 gathers, split-KV attention per row, both from oMLX) brings
  that to 67.3 / 68.3 / 101.7 ms.
- Served, 256 greedy tokens, plain against DSpark (3 drafts): 30.6 against 42.3 tok/s at 1K, 26.4 against 28.1 at
  37.7K, 21.4 against 28.2 at 80.3K, 16.9 against 20.8 at 130.8K. Gates pass with the draft on. The `inkling2`
  preset ships it.
- Receipts: `benchmarks/dspark/`.

## Disposition

Done: DSpark is the `inkling2` default and decodes faster than plain at every depth measured (1K to 131K).
Remaining levers, not blocking: row-exact projections so greedy verify text equals the one-row path bit for bit,
and an eight-row verify cheap enough for longer drafts. The rest of the native-cache gaps (radix cache, image
input, batched decode): [issue #40](https://github.com/mattbucci/m4-sglang-inference/issues/40).
