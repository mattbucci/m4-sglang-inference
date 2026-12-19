# A drafter's undrafted steps on the ordinary path, chained (patch 092, issue #69)

With a drafter attached, every decode step of a request ran the lookup-decode path, including steps where the
adaptive policy drafts nothing. A lookup step is `no_chain`: the scheduler finishes it on the host before it
builds the next. Plain decode builds step N+1 while the GPU runs step N. On Qwen4's GPU-paced step, an
undrafted step with the MTP head loaded therefore cost about 14.4 ms against 12.8 without the head (#69).

With `SGLANG_MLX_LOOKUP_CHAIN=1` (patch 092), an undrafted one-row step of a request whose draft context is
current takes the ordinary decode path. Its forward's draft taps are held and committed to the head's
context when the step is finalized; the head feeds held positions in one batch at its next proposal. The step may
chain the next one while the policy would draft nothing there and not probe (`DraftPolicy.may_chain`). A chained
step counts toward the policy's probe interval (`DraftPolicy.advance`), and the step before a probe ends the
chain. Every token is still the target's own pick.

## Two bugs on the way (`attempt-1-commit-at-build/`, `attempt-2-chain-never-broke/`)

Both first versions sped up the six-prompt mix and slowed `decode_ab` at 7.6K and 30K by 1.4 to 1.6 ms a token.
The deep requests drafted 3 times in 255 tokens and kept 0 of 4 drafts, against 76 drafting forwards and 134 of
139 kept without the patch. Two bugs were behind it:
- **Taps committed when the step was built.** The scheduler can build one step past a request's last token and
  drop it, and that step's taps put the draft context a position ahead. Taps are now committed at finalize.
- **The chain never broke.** `_launch_chained` copied the previous job, `chain_safe` included, so a chained
  step's `no_chain` never reached the scheduler. Once a request went undrafted it stayed chained to its end and
  never probed again. These deep requests start on counting text the head first gets wrong. Without the patch the
  policy recovers through its probe every 16 steps; with the chain it could not. `_launch_chained` now ends
  the chain when the step asks.

With both fixed, replaying the same request sequence gives the deep requests 76 drafting forwards and 134 of
139 drafts kept, as without the patch; their 45 undrafted steps run chained.

## Served (`run.sh`; qwen4 preset with patches 088 to 091 and the MTP head, display asleep; base, chain, chain, base)

The six-prompt mix, decode tok/s:

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| base1 | 75.8 | 91.6 | 74.1 | 89.2 | 82.7 |
| chain1 | 76.4 | 89.8 | 76.6 | 91.9 | 83.7 |
| chain2 | 76.2 | 89.5 | 76.4 | 92.9 | 83.8 |
| base2 | 74.3 | 90.5 | 73.9 | 87.8 | 81.6 |

`decode_ab.py` (repository text, greedy, 256 tokens), ms a token:

| Prompt tokens | base1 | chain1 | chain2 | base2 |
|--:|--:|--:|--:|--:|
| 479 | 9.12 | 9.35 | 9.39 | 9.41 |
| 3,799 | 10.04 | 10.34 | 10.30 | 10.31 |
| 7,583 | 11.36 | 11.30 | 11.25 | 11.51 |
| 30,391 | 11.56 | 11.39 | 11.48 | 11.58 |

Every arm writes the same greedy text. Results:
- **The mix:** chaining alone gives +1.6 % on the mean and about +2.5 % on prose.
- **`decode_ab`:** within noise. The head drafts almost every step of this text, so there are few
  undrafted steps to chain.

The undrafted step now costs about what a plain step does: 12.0 ms in the adaptive arm of
`../qwen4-draft-refit/`, against 14.4 before. The policy's table still prices it at 13.7 ms, though, so prose
keeps drafting where drafting does not pay. A table with the new cost trades that prose for code
(`../qwen4-draft-refit/`) and is not taken.

## The preset with 092 (`gates.sh`, `gates.txt`)

`SGLANG_MLX_LOOKUP_CHAIN=1` is on in the `qwen4` preset, and the server logs "MLX lookup chain enabled". Every
served gate passes on the preset as shipped, and the log has no tracebacks:

| Gate | Result |
|---|---|
| Capabilities | 3/3 |
| Thinking | VERIFIED |
| Codegen, defaults, sessions, vision, tool edit | STRONG |
| Penalties | PASS |
| Interleaved sessions | keep their code words |

## Files

`run.sh`, `base*.json`, `chain*.json`, `*.out`, `mix-*.json`, `compare.md`, `gates.sh`, `gates.txt`,
`attempt-1-commit-at-build/`, `attempt-2-chain-never-broke/`. Logs stay on the rig.
