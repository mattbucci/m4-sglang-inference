# qwen4, 26-instance sealed SWE-bench Lite cell on omp — 21/26 non-empty, local scorer 4/26, 11 instances at the 900 s cap

The scorecard's 26 instances on the production preset `qwen4` (`mlx-community/Qwen4-35B-A3B-4bit`, MTP head
drafting, patch 081): `PRESET=qwen4 TIMEOUT=900 MODEL_KEY=qwen4 bash evals/swebench/smoke.sh`, omp 18.12.2,
thinking off, sealed. The server is SGLang v1.0.0 with the patch series through 082. omp sends no sampling
fields, so every turn decodes at the checkpoint's generation config (temperature 1.0, top-p 0.95, top-k 20, no
presence penalty). The run went in two parts on the same command and server build: instances 1 to 4, then the
other 22 (`INSTANCE_IDS=`; part 2's driver logs are `part2-*.log`, local only). No traceback in either serve log.

## Result

21/26 non-empty patches. **11 instances reached the 900 s cap** (qwen36's cell: none). Per-instance wall median
402 s against qwen36's 110 s, 13,563 s in total against 4,847 s.

`score_local.py` resolves **4/26**, the same total as qwen36's cell, on a different set: `django-10914`,
`django-11039`, `pylint-5859` and `sphinx-10325` (qwen36: `django-11001` in place of `sphinx-10325`;
`django-11001` is empty here, at the cap). Several applied patches score closer than qwen36's (`flask-4045` F2P
1/2 against 0/2, `sphinx-10451` 2/2 against 0/2, `django-11019` 6/16 against 5/16). The official number needs the
Docker harness on the 3090.

### Repeated calls

Seven instances repeat one tool call 17 to 198 times: `astropy-14995` (the same `sed -n '523p'` read 200 times,
alternating with a near copy), `sympy-11400` (63), `requests-1963` (`git diff` 62 times), `matplotlib-18869` (51
for its top `sed` window), `xarray-3364` (one pytest command 166 times), `django-10924` (22) and `astropy-12907`
(17). All but `django-10924` hit the cap; two are empty. The calls alternate with others instead of
running back to back (the longest run of one call is 5). The other five cap hits (`django-11001`, `django-11019`,
`pylint-6506`, `sympy-11870`, `sphinx-10325`) explore without a repeat loop: 97 to 231 turns each.

The cell runs 3,200 assistant turns against qwen36's 1,124, 121 output tokens a turn against 208. Tool calls:
`bash` 2,471 (1,619 of them `sed -n` windows of a file, 413 `python`), `read` 342, `grep` 192, `edit` 112, `glob` 69,
`eval` 24, `todo` 15, `write` 13. qwen36 reads with the `read` tool (381) and calls `bash` 334 times.

The loops are not the draft path. `astropy-14995` rerun on its own (`../qwen4-ab-14995-plain/`, MTP head off,
and `../qwen4-ab-14995-mtp/`, on) finishes in both arms, at 435 s and 264 s with 1,307 B and 649 B patches and at
most 2 repeats of a call. The lane samples, so the same instance loops on one rollout and not on the next.

Qwen4's model card recommends a separate sampling profile with thinking off: temperature 0.7, top-p 0.8, top-k 20,
presence penalty 1.5 ("between 0 and 2 to reduce endless repetition"). The generation config the lane applies is
the card's thinking profile. At the non-thinking profile the loops get worse, not better (`../qwen4-nothink-omp-26inst-2026-12-05/`: one call 295 times in a row on `astropy-12907`): the presence penalty counts one reply's tokens, and these loops run across turns.

### Served decode rate

Decode rate per assistant turn from omp's timings, median per bin, turns of 128 or more output tokens:

| Prompt depth | qwen36 cell | This cell |
|---|---:|---:|
| under 8K | 90.8 tok/s (9 turns) | 69.4 tok/s (4 turns) |
| 8K to 16K | 86.1 tok/s (58) | 66.3 tok/s (15) |
| 16K to 32K | 80.2 tok/s (155) | 68.1 tok/s (123) |
| 32K to 64K | 67.6 tok/s (186) | 68.5 tok/s (199) |
| 64K and over | 58.1 tok/s (45) | 66.0 tok/s (128) |

Flat with depth: the sparse attention layers read a fixed key budget, and the MTP head keeps 79.5 % of its drafts
(2.51 tokens a forward over part 2's 2,357 requests; 2,354 of them reuse a cached prefix). Pooled: 388,591 output
tokens in 5,535 s of decode wall (70.2 tok/s). Time to first token: median 0.92 s, p90 2.87 s, 7,124 s in total
over 3,200 turns. Largest prompt 113K tokens.

### Per instance

| Instance | Wall | Patch | Turns | Most repeated call | Local score | qwen36 cell (wall, turns, score) |
|---|---:|---:|---:|---:|---|---|
| `astropy__astropy-12907` | 921 s (cap) | empty | 305 | 17× | empty | 64 s, 17, install fail (M4) |
| `astropy__astropy-14182` | 162 s | 1730 B | 51 | 2× | install fail (M4) | 43 s, 13, install fail (M4) |
| `astropy__astropy-14365` | 147 s | 616 B | 48 | 1× | install fail (M4) | 35 s, 9, install fail (M4) |
| `astropy__astropy-14995` | 906 s (cap) | empty | 444 | 198× | empty | 45 s, 21, install fail (M4) |
| `astropy__astropy-6938` | 107 s | 522 B | 56 | 2× | install fail (M4) | 37 s, 14, install fail (M4) |
| `astropy__astropy-7746` | 413 s | 1293 B | 72 | 3× | install fail (M4) | 49 s, 20, install fail (M4) |
| `django__django-10914` | 130 s | 624 B | 31 | 3× | **resolved** | 174 s, 44, **resolved** |
| `django__django-10924` | 743 s | 1442 B | 120 | 22× | applied; F2P 0/1, P2P 1/1 | 142 s, 47, applied; F2P 0/1, P2P 1/1 |
| `django__django-11001` | 908 s (cap) | empty | 180 | 5× | empty | 53 s, 14, **resolved** |
| `django__django-11019` | 908 s (cap) | 7659 B | 97 | 3× | applied; F2P 6/16, P2P 58/58 | 472 s, 60, applied; F2P 5/16, P2P 58/58 |
| `django__django-11039` | 86 s | 838 B | 30 | 2× | **resolved** | 50 s, 18, **resolved** |
| `matplotlib__matplotlib-18869` | 919 s (cap) | 2783 B | 150 | 31× | install fail (M4) | 113 s, 40, install fail (M4) |
| `mwaskom__seaborn-2848` | 274 s | 1072 B | 72 | 1× | applied; F2P 0/1, P2P 50/50 | 183 s, 56, applied; F2P 0/1, P2P 50/50 |
| `pallets__flask-4045` | 111 s | 501 B | 35 | 1× | applied; F2P 1/2, P2P 50/50 | 53 s, 14, applied; F2P 0/2, P2P 50/50 |
| `psf__requests-1963` | 903 s (cap) | 1201 B | 215 | 62× | applied; F2P 6/7, P2P 112/112 | 64 s, 19, applied; F2P 6/7, P2P 112/112 |
| `psf__requests-2148` | 142 s | 1203 B | 41 | 1× | applied; F2P 9/10, P2P 118/118 | 107 s, 35, applied; F2P 9/10, P2P 118/118 |
| `pydata__xarray-3364` | 907 s (cap) | empty | 273 | 27× | empty | 510 s, 123, applied; F2P 0/2, P2P 110/110 |
| `pylint-dev__pylint-5859` | 392 s | 647 B | 46 | 1× | **resolved** | 606 s, 107, **resolved** |
| `pylint-dev__pylint-6506` | 904 s (cap) | 832 B | 231 | 3× | applied; F2P 0/2, P2P 0/6 | 264 s, 81, applied; F2P 0/2, P2P 0/6 |
| `pytest-dev__pytest-11143` | 96 s | 556 B | 25 | 1× | applied; F2P 1/1, P2P 110/114 | 64 s, 24, applied; F2P 1/1, P2P 110/114 |
| `pytest-dev__pytest-11148` | 323 s | 790 B | 79 | 2× | applied; F2P 2/2, P2P 128/129 | 510 s, 67, applied; F2P 2/2, P2P 128/129 |
| `scikit-learn__scikit-learn-10297` | 151 s | 929 B | 38 | 2× | install fail (M4) | 83 s, 36, install fail (M4) |
| `sphinx-doc__sphinx-10325` | 909 s (cap) | 4943 B | 107 | 2× | **resolved** | 126 s, 31, applied; F2P 0/1, P2P 5/5 |
| `sphinx-doc__sphinx-10451` | 284 s | 1239 B | 68 | 3× | applied; F2P 2/2, P2P 77/80 | 144 s, 32, applied; F2P 0/2, P2P 80/80 |
| `sympy__sympy-11400` | 913 s (cap) | 970 B | 282 | 63× | applied; F2P 0/2, P2P 29/29 | 137 s, 41, applied; F2P 0/2, P2P 29/29 |
| `sympy__sympy-11870` | 905 s (cap) | empty | 104 | 3× | empty | 717 s, 141, applied; F2P 0/1, P2P 57/58 |

"Most repeated call" counts identical (tool, arguments) pairs over the whole session.

## Files

- `predictions.jsonl`, `predictions/` (one diff per instance), `scores.jsonl` (`score_local.py`), `sessions/`
- `logs/`, `launch.log`, `proxy.log`, `rollout.log`, `part2-*.log`, `score_local.log`, `omp-agent/` (local only)

## Second-copy read (audit of 2026-12-14)

The `pylint-dev__pylint-5859` session read the local scorer's work tree for its own instance, including
an earlier model's `.model.patch` (`audit_rollouts.py --only copy`, issue #55); no other session of this
cell read a second copy. Rolled out again under the copy seal it wrote the same patch byte for byte and
resolves (`../qwen4-omp-sealed-rerun-2026-12-14/`), so the counts above stand.

## Scored again

`rescore/` holds this run's verdicts from the current `score_local.py` (all 26 environments build; a
pass-to-pass test that fails on this host with no patch applied is not charged; a patch that breaks the
install is scored): **7/26** resolved (`django-10914`, `django-11039`, `pylint-5859`, `pytest-11143`, `pytest-11148`, `scikit-learn-10297`, `sphinx-10325`).
`scores.jsonl` is the scorer as it was when the run was made: 4/26.
