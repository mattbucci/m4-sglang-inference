# Agentic coding (SWE-bench Lite)

The 26-instance sealed cells behind the README chart. Cell summaries:
`benchmarks/quality/bakeoff-*.json` (`evals/swebench/aggregate_bakeoff.py`).

![SWE-bench Lite, 26 sealed instances per cell](../benchmarks/bakeoff_swebench_lite.png)

**`qwen36` is the only configuration that completes the agentic loop on M4 reproducibly
across all 12 ecosystems in the 26-instance test set.**

- **Patch engagement 26/26** (`evals/swebench/runs/qwen36-26inst-p023-2026-10-31/`): a
  non-empty patch targeting the canonical issue file on every instance.
- **Resolved 9/26 = 34.6%** on the official Docker harness, scored on the 3090 rig
  ([`exports/qwen36-docker-summary.json`](../evals/swebench/exports/qwen36-docker-summary.json));
  above the 14–30% band typical of ~30B models on SWE-bench Lite.
- **Harness:** one scaffold lane, omp (oh-my-pi) 18.12.2, the 3090's pin; the 3090's
  scaffold bake-off puts every opencode / pi-family pair within noise (McNemar ties on 300
  isolated instances), so harness variants are not a lever. The M4 validation cell agrees:
  qwen36 under omp engages 26/26 with 25 patches on the file the opencode cell patched, 0
  timeouts, 99 min against 87, and the local scorer resolves 6/26 against 5/26 for the
  opencode lane (`evals/swebench/runs/qwen36-26inst-omp-2026-11-08/`). The omp cell on
  the fused-decode defaults (`evals/swebench/runs/qwen36-omp-final-26inst-2026-11-12/`): 26/26,
  local scorer 4/26, 81 min, served decode 72 tok/s pooled over 1124 turns. opencode
  stays selectable (`SCAFFOLD=opencode`) to reproduce the archived cells, which ran on it.
- **Sealed harness:** web tools off, an ancestor-only checkout (no branch, tag or commit past the
  base commit), and the scaffold and its bash children under a sandbox profile that reaches only
  this host and cannot read a second copy of the code under test: the serving environment's own
  `site-packages`, another instance's checkout, the local scorer's work trees, the dataset cache,
  archived predictions (`evals/swebench/sandbox.py`). `evals/swebench/audit_rollouts.py` scans the
  archive for each channel. The copy rule is the newest: 21 of 525 archived sessions had read a
  second copy before it, three of them instances the local scorer resolves, and those three were
  rolled out again under it. Qwen4's `pylint-5859` session wrote the same patch byte for byte and
  resolves; the Inkling LoopCD `flask-4045` and Qwen3.8 `sympy-11400` sessions do not, which takes
  those cells from 7/26 to 6/26 and from 6/26 to 5/26. Under the seal Qwen3.8-27B writes the
  upstream change on all three smoke instances in 4–8 min each, the Qwopus3.8-27B-Coder-Flash
  build patches the same three (two the upstream change, one its regex half;
  `evals/swebench/runs/qwopus38-27b-coder-flash-sealed-131k-2026-11-02/`), and Flint bash-only
  at 64K engages 5/26 with every instance at the 1800 s cap
  ([evals/swebench/README.md](../evals/swebench/README.md)).
- **Environments:** a session gets the repository's pinned dependencies in an environment of
  its own, so the model can run tests between edits, and all 26 build on this host
  (`evals/swebench/build_envs.py`; astropy 1.3 and scikit-learn 0.20 on an x86_64 Python 3.6
  under Rosetta). Cells archived before that ran most sessions on the prompt that says tests
  are unavailable: their venvs sat in `/tmp`, where the system cleaner had stripped them, and
  eight specs never built at all (a GNU-only `sed -i` in their setup, clang's current default
  errors, Python 3.6 pins). Those cells are comparable with each other and understate a
  session with a test loop: `astropy-12907` without an environment gets a 2 KB patch that
  fails both target tests, and with one the upstream one-line change in 275 s.
- **Scoring:** `score_local.py` runs the gold tests in the same environment. On the two
  exports the 3090 rig scored in Docker it gives the same verdict on all 52 instances (7/26
  and 9/26), so a local count here reads as a Docker count would; Docker stays the official
  harness. A pass-to-pass test that fails on this host with no patch applied is not charged
  to a patch.
- **Dense 27B comparators on the same 26 instances, sealed, 1800 s cap:** the
  Qwopus3.8-27B-Coder-Flash build engages 23/26 (22 on the canonical file) and stock
  Qwen3.8-27B 22/26 (21), against qwen36's 26/26 at a 900 s cap; the two dense builds trade
  instances (stock patches django-10924 and pytest-11148 where Qwopus times out empty; Qwopus
  patches xarray-3364, pylint-6506 and sphinx-10451 where stock does), and each cell takes
  9–10 h where qwen36's took 87 min at 13 vs 57 tok/s decode
  (`evals/swebench/runs/{qwopus38-27b-coder-flash,qwen38-27b-community}-26inst-sealed-2026-11-02/`;
  both exports await Docker scoring). Under omp the same pair reads 23/26 non-empty and local
  4/26 for Qwopus against 24/26 and 5/26 for stock (not separable from sampling noise;
  `evals/swebench/runs/qwopus38-coder-flash-26inst-omp-2026-11-30/`).
- **Compaction:** omp compacts a session with a handoff sent under `tool_choice: "none"`
  (all 64 compactions in the archived runs, about 56K tokens each on Flint at 64K). Patch 043
  keeps the tools in that prompt, and the `qwen36` / `qwen36-27b` presets pass
  `preserve_thinking`, without which the handoff's user message re-renders every agent turn:
  a 55K-token handoff on qwen36 reaches its first token in 1.3 s instead of 120 s, 6/6
  handoffs structured
  ([receipt](../benchmarks/session-endurance/tool-choice-none-handoff-2026-11-28.json)). A
  typed follow-up in an interactive omp session goes through the same template path. The
  Qwen3, Qwen3.5 and Gemma 4 presets serve their checkpoint's template with the same
  `preserve_thinking` condition (`scripts/{qwen3,qwen35,gemma4}_chat_template.jinja`,
  byte-identical without it) and `nemotron-30b` passes its template's own
  `truncate_history_thinking: false`, so their handoffs keep the agent prompt up to its
  generation tail (`scripts/eval/test_preserve_thinking_templates_unit.py`).
- **Calibration:** the engagement-to-resolve gap is the model characterization. qwen36
  patches look right (correct file, valid syntax, usually no regressions) but miss the
  semantic intent in most cases. Trust it for first-pass exploration; verify with tests.

| Rank | Preset | Why | Agentic verdict |
|:----:|--------|-----|-----------------|
| **1** | **`qwen36`** (Qwen3.6-35B-A3B-4bit) | Only model to complete the agentic loop on M4 in a 9-model bake-off; MoE 3B-active decode speed appears load-bearing. Use with [`no_thinking_proxy`](../evals/swebench/no_thinking_proxy.py). | engagement 26/26; **Docker 9/26 = 34.6%** |
| 2 | `qwen36-27b` + Qwopus3.8-27B-Coder-Flash or stock Qwen3.8-27B | Dense DeltaNet 27B at 13 tok/s: finds the right file nearly as often as qwen36 but half the instances hit a 30-minute cap; the coding fine-tune and its base trade instances rather than one dominating. Stock Qwen3.8-27B under omp writes 24/26 patches and resolves 5/26 on the local scorer, in 476 min against 81. | omp: engagement 24/26, local 5/26 (stock); opencode: 23/26 (Qwopus), 22/26 (stock); Docker scoring pending |
| 3 | `inkling2` (Inkling-2-Mini, DSpark) | Looped MoE on native caches: under omp it writes 19/26 patches and resolves as many as the dense 27B builds on the local scorer, in 441 min at an 1800 s cap (9 instances at the cap). DSpark keeps 2.26 tokens per forward under sampled decoding, and the native prefix cache serves 1,149 of 1,177 turns. Thinking runs at its default effort (`enable_thinking` does not switch it). The R9700 scores it 179/300 on the full Lite set, level with Qwen3.8-27B. | engagement 19/26, local 5/26; Docker scoring pending |
| 4 | `qwen4` (Qwen4-35B-A3B-4bit, MTP head) | The production model resolves as many as qwen36 on the local scorer (a different four) at 66 tok/s flat to 113K, but repeats one tool call 17 to 198 times on 7 of 26 instances and hits the 900 s cap on 11; 3,200 turns against qwen36's 1,124. The card's non-thinking profile makes the loops worse (presence penalties count one reply, the loops run across turns). | engagement 21/26; local 4/26; Docker 7/26 = 26.9 % |
| 5 | `qwen35` (Qwen3.5-27B-4bit) | Capability-equivalent to qwen36 at ~15× the wall time: same patches where qwen36 succeeds, same misses where it fails. | SWE-bench Lite 1/3 |
| 6 | `flint` (Recursive Flint 40B-A2.5B oQ8e) | Trained for coding agents, but under omp it never ends its turn: 26-instance sealed cell, bash-only at 64K, 5/26 non-empty with every instance at the 1800 s cap (13 h), 0/26 on the local scorer; on 14 of the 21 empties it never attempts an edit. | engagement 5/26; local 0/26 |
| 7 | `coder-30b` (Qwen3-Coder-30B-A3B-DWQ) | Best static HumanEval (95) and decode speed; use for direct chat-completion codegen. Under omp it writes 25/26 patches (24 on the file qwen36 patches) but one resolves; under opencode the loop gives up after one `glob`. | omp: engagement 25/26, local 1/26 |
| 8 | `qwen3-moe`, `nemotron-30b` | Fast decode, poor fit to omp's tools. `qwen3-moe` fails omp's hashline edit format on 113 of 247 edit calls and then ends the session: 11/26 non-empty patches. `nemotron-30b` calls tools omp does not have (`str_replace_editor`, `submit`, `execute`) and edits through bash: 16/26 non-empty with the intent field moved last (the cell default), 10/26 without. | local 1/26 each |
| 9 | `gemma4-31b`, `gemma4` | Top MMLU (92). Both pass their gates on patch 042 (32K, radix cache on); no omp cell on this rig yet. | no cell |

Session endurance, the append-turn cost and the radix prefix cache on hybrids:
[docs/long-context.md](long-context.md).
