# What Qwen4's attention layers spend on a decode row beyond their weights

The decode census (`../qwen4-mlx033/census-qwen4-mlx0324.json`) puts Qwen4's ten attention layers at 1.25 ms
of an 11.7 ms step at 24 tokens. Their weights are about 0.72 ms of bytes: the folded q / k / v / indexer
projection (patch 086), `o_proj` and the hyper-connection read. Rapid-MLX fuses the attention's
preparation into one kernel: norms, partial RoPE, the gate, the indexer's ring and its block keys. Patch
091 ported only the selection and attention past the indexer's budget.

`scripts/bench/qwen4_attention_parts.py` knocks out one part of the decode path at a time and times the
pipelined full-model step. It runs with the preset's folds and kernels (030, 086, 088 to 091) and
five-part submission. Arms run in order, then reversed, and are pooled (`parts.json`):

| Knocked out | 24 tokens | 8,192 tokens |
|---|--:|--:|
| (base) | 11.62 ms | 12.39 ms |
| `idx_pool`: the indexer's block key (window mean, norm, RoPE, values write) | −0.02 | −0.12 |
| `idx_cache`: the indexer cache entirely | +0.07 | −0.06 |
| `rope_norm`: q/k norms and RoPE in the attention and indexer | −0.06 | −0.08 |
| `kv_write`: both caches' writes of the new row | −0.15 | −0.10 |
| `sdpa`: the attention | −0.34 | 0.00 |

- **The `sdpa` arm overstates the attention.** With nothing reading the caches, their writes leave the
  step too. Past the budget patch 091's kernels attend, so that arm changes nothing at 8K.
- **The cache writes** are slice updates into MLX's cache buffers, in place. A custom kernel cannot write
  into them, so fusing does not remove them.
- **What a fused preparation kernel could take** is the norms, RoPE and block key: about 0.1 to 0.2 ms
  a step, 1 to 1.5 %. Matching MLX's `rms_norm` and `rope` bit for bit would need their reduction
  orders copied. Not pursued for now.

Lines with no knock-out vary by about 0.07 ms between arms, which bounds the small entries.

## Files

`parts.json`. The probe is `scripts/bench/qwen4_attention_parts.py`.
