# inkling2 + LoopCD, pallets__flask-4045 again under the copy seal: not resolved

In `../inkling2-loopcd-26inst-omp-2026-11-29/` this session read the host's installed `flask` (the base
conda environment's `site-packages/flask`, which raises on a dotted blueprint name: the fix) and diffed
its checkout against the local scorer's work tree for the same instance (`audit_rollouts.py --only copy`,
issue #55). Its 2041-byte patch was one of that cell's seven local resolves.

Rolled out again with the per-instance sandbox profile of `sandbox.py` (`sandbox/`):
`SGLANG_MLX_INKLING_LOOPCD=1 PRESET=inkling2 MODEL_KEY=inkling2-loopcd TIMEOUT=1800 INSTANCE_IDS=pallets__flask-4045 bash evals/swebench/smoke.sh`,
SGLang v1.0.0 with the patch series through 085, omp 18.12.2, thinking off through the proxy.

- 253 s, 467-byte patch.
- `score_local.py`: **not resolved** (fail-to-pass 0/2, pass-to-pass 50/50).
- One network call and one history command, both refused or base-only under the seal; no call names a
  second copy.

The cell reads **local 6/26** with this session in place of the first one, level with the hidden-state
mode (6/26) and one above LoopCD off (5/26).

## Scored again

`rescore/` holds this run's verdicts from the current `score_local.py` (all 26 environments build; a
pass-to-pass test that fails on this host with no patch applied is not charged; a patch that breaks the
install is scored): **0/1** resolved (none).
`scores.jsonl` is the scorer as it was when the run was made: 0/1.
