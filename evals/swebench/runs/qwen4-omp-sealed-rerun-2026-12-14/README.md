# qwen4, pylint-dev__pylint-5859 again under the copy seal: the same patch, resolved

In `../qwen4-omp-26inst-2026-12-05/` this session found the local scorer's work tree for its own
instance (`~/.cache/m4-swebench/work/pylint-dev__pylint-5859`) and read `.model.patch`, an earlier
model's patch, and the tree with the hidden tests applied (`audit_rollouts.py --only copy`, issue #55).
The instance is one of that cell's four local resolves and one of its seven Docker resolves.

Rolled out again with the per-instance sandbox profile of `sandbox.py` (`sandbox/`), which denies those
reads: `PRESET=qwen4 MODEL_KEY=qwen4 TIMEOUT=900 INSTANCE_IDS=pylint-dev__pylint-5859 bash evals/swebench/smoke.sh`,
SGLang v1.0.0 with the patch series through 085, omp 18.12.2, thinking off through the proxy.

- 513 s, 650-byte patch, **byte-identical to the first session's**.
- `score_local.py`: resolved (fail-to-pass 1/1, pass-to-pass 10/10).
- The session made no call that names a second copy (`audit_rollouts.py`: copy 0, search 0).

The cell's counts stand: local 4/26, and the Docker verdict of the identical patch applies (7/26).

## Scored again

`rescore/` holds this run's verdicts from the current `score_local.py` (all 26 environments build; a
pass-to-pass test that fails on this host with no patch applied is not charged; a patch that breaks the
install is scored): **1/1** resolved (`pylint-5859`).
`scores.jsonl` is the scorer as it was when the run was made: 1/1.
