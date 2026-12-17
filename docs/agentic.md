# Agentic coding (SWE-bench Lite)

The 26-instance sealed cells behind the README chart. Cell summaries:
`benchmarks/quality/bakeoff-*.json` (`evals/swebench/aggregate_bakeoff.py`).

![SWE-bench Lite, 26 sealed instances per cell](../benchmarks/bakeoff_swebench_lite.png)

**`qwen36` resolves 12 of 26 sealed instances in 96 minutes**, the most per hour on this rig
(10 in 113 minutes on the same command a day earlier: two samples of one model).
The production `qwen4` with thinking on resolves 13 in 258 minutes (10 in 242 with thinking off),
Inkling-2-Mini 13 in 357, Flint 12 in 372, stock Qwen3.8-27B 11 in 476. Two cells of 26 sampled sessions differ by chance: a gap of two or three instances is
not a ranking (`evals/swebench/compare_cells.py` gives the McNemar p-value for a pair).

- **What a resolved count is:** `evals/swebench/score_local.py` runs the gold tests in the
  session's own environment. Its own check is the dataset's patches, and it resolves all 26
  (`score_local.py --gold`, `evals/swebench/runs/gold-26inst-2026-12-15/`). On the two exports
  the 3090 rig scored in Docker it gives Docker's verdict on 50 of 52 instances
  (`aggregate_bakeoff.py --docker`); the two are `requests-1963` and `requests-2148` of the
  `qwen4` export, local 9/26 against Docker's 7/26. The requests tests call httpbin.org, which
  answers a test run from this host with HTTP 429, so the dataset's own patch failed them too;
  the scorer serves an httpbin of its own and both Qwen4 patches pass every fail-to-pass test
  against it. Docker stays the official harness. A pass-to-pass test that fails on this host
  with no patch applied is not charged to a patch, and a patch that breaks the install is
  scored on the environment built without it.
- **The Docker 9/26 = 34.6 %** ([`exports/qwen36-docker-summary.json`](../evals/swebench/exports/qwen36-docker-summary.json))
  belongs to qwen36 sessions from before the harness was sealed: six of its nine resolving
  patches come from runs whose session logs were not kept, and the other three were written
  again byte for byte by audited sessions. The sealed cells give the same level: 12/26 and
  10/26 under omp with every test environment, 12/26 with five, 9/26 under opencode.
- **Patch engagement** for qwen36: a non-empty patch on 25 or 26 of the 26 instances in every
  sealed cell on both scaffolds (the one session without, `pytest-11148`, ends on the output
  budget mid-answer).
- **Harness:** one scaffold lane, omp (oh-my-pi) 18.12.2, the 3090's pin; the 3090's
  scaffold bake-off puts every opencode / pi-family pair within noise (McNemar ties on 300
  isolated instances), so harness variants are not a lever. The qwen36 cells agree: 12/26 in
  81 min under omp (`evals/swebench/runs/qwen36-omp-final-26inst-2026-11-12/`, served decode
  72 tok/s pooled over 1124 turns) against 9/26 in 87 min under opencode. opencode stays
  selectable (`SCAFFOLD=opencode`) to reproduce the archived cells, which ran on it.
- **Sealed harness:** web tools off, an ancestor-only checkout (no branch, tag or commit past the
  base commit; the tags on its own history stay, so a package versioned from `git describe`
  installs under its real version), and the scaffold and its bash children under a sandbox profile that reaches only
  this host and cannot read a second copy of the code under test: the serving environment's own
  `site-packages`, another instance's checkout, the local scorer's work trees, the dataset cache,
  archived predictions, and whatever was in `/tmp` or the user temp directory before the session
  started (an earlier session's scripts and patched tree; each session has its own temp
  directory) (`evals/swebench/sandbox.py`). `evals/swebench/audit_rollouts.py` scans the
  archive for each channel, and a resolved instance from a session that got an answer back does
  not count: three were rolled out again under the copy seal (Qwen4's `pylint-5859` session wrote
  the same patch byte for byte and resolves; the Inkling LoopCD `flask-4045` and Qwen3.8
  `sympy-11400` sessions do not), and seven are left out of their cells. Three Flint oQ8e sessions that read what earlier
  sessions had left in `/tmp` were rolled out again too; none resolves either way. One of the seven read the
  upstream fix from git history (`pytest-11148`, opencode qwen36, before the checkout was
  ancestor-only); the others read it from a second copy before the copy seal: `sphinx-10325` from
  a sibling checkout (opencode Qwen3.8), and in the Inkling cells `matplotlib-18869` from the
  host's installed matplotlib, `requests-2148` from the serving environment's installed requests
  and two `astropy` instances from other trees. CI runs the cross
  check (`aggregate_bakeoff.py --audit`).
- **Environments:** a session gets the repository's pinned dependencies in an environment of
  its own, so the model can run tests between edits, and all 26 build on this host
  (`evals/swebench/build_envs.py`; astropy 1.3 and scikit-learn 0.20 on an x86_64 Python 3.6
  under Rosetta). The cells in the chart without "test environments" in their label ran most
  sessions on the prompt that says tests are unavailable: their venvs sat in `/tmp`, where the system cleaner had stripped them, and
  eight specs did not build (a GNU-only `sed -i` in their setup, clang's current default
  errors, Python 3.6 pins). Those cells are comparable with each other. The
  environments change what a session does, not the count. Qwen4 with none, 18 and all 26 built
  resolves 9, 11 and 10 of 26 on the same command, and sessions running a test runner go from 8
  to 21 (`evals/swebench/runs/qwen4-omp-allenvs-26inst-2026-12-15/`). qwen36 with 5 built
  resolves 12, and with all 26 it resolves 10 and 12 in two cells a day apart: 25 or 26 sessions
  run tests where 9 did (158 and 190 runs against 56)
  (`evals/swebench/runs/qwen36-omp-allenvs-26inst-2026-12-{15,16}/`; the second has the tags,
  the httpbin and the path-entry install, which move one instance, `requests-1963`). nemotron-30b resolves 3 and 3. One instance shows what a test
  loop is worth, `astropy-12907`: without an environment a 2 KB patch that fails both target
  tests, with one the upstream one-line change in 275 s. The scorer builds all 26 either way.
- **Dense 27B comparators on the same 26 instances, sealed, 1800 s cap:** stock Qwen3.8-27B
  resolves 11/26 under omp (24 non-empty) and 11/26 under opencode (22); the
  Qwopus3.8-27B-Coder-Flash build 9/26 and 10/26 (23 non-empty). The two builds trade instances
  and neither leads; each cell takes 6 to 10 h where qwen36's takes under 2 h, at 13 against
  57 tok/s decode
  (`evals/swebench/runs/{qwen38-27b-26inst-omp-2026-11-13,qwopus38-coder-flash-26inst-omp-2026-11-30}/`,
  `{qwopus38-27b-coder-flash,qwen38-27b-community}-26inst-sealed-2026-11-02/`).
- **Qwen4 with thinking on:** no session cycles
  (`evals/swebench/runs/qwen4-thinking-omp-26inst-2026-12-16/`). No cycle of ten turns, omp's loop
  guard never fires, the most a session repeats one call is four times (240 with thinking off), and
  13 of 26 resolve against 10 (McNemar 5 against 2, p = 0.45) in a quarter of the turns, each about
  six times the output. Ten sessions still reach the 900 s cap: two with a patch that resolves, and
  eight that never call `edit`, reasoning through 38,000 to 51,000 output tokens each. The MTP head
  keeps 72.7 % of its drafts on reasoning against 88.5 % with thinking off. Thinking on is the
  chat template's default, so it is what an omp session on the gateway gets unless it sends
  `enable_thinking: false` (omp does at `--thinking off`), and the `smoke.sh` default for the preset.
- **Qwen4 loops with thinking off:** what limits `qwen4` with thinking off is sessions that do not
  end. With every test environment
  built, 10 of 26 sessions reach the 900 s cap and 7 of those are in a call cycle (952 turns);
  qwen36 has no cycle, and its one session at the cap is still editing and testing
  (`evals/swebench/session_stats.py`). omp
  interrupts five identical tool calls in a row, and Qwen4 either alternates two calls, which
  never makes five (441 of 522 turns of one session are `git diff` and one `sed -n` line, after
  its patch was written), or repeats the call anyway: 46 times in one session with omp's
  "NEVER call ... again" in the conversation 47 times. Seven sessions end without a patch. The
  card's non-thinking sampling profile makes the loops worse (its presence penalty counts one
  reply, the loops run across turns). `CYCLE_INTERRUPT=1` on the eval proxy interrupts a
  two-to-four-call cycle with unchanged results (`CYCLE_MIN_PERIOD=1`: one repeated call as
  well); replayed over the archive it fires in 3 to 5 sessions of each Qwen4 cell and in none
  of qwen36, the dense 27B builds, nemotron-30b or Inkling (`evals/swebench/replay_cycles.py`).
  Sampled on the six cycle sessions of the all-environments cell
  (`evals/swebench/probe_cycle_break.py`,
  [receipt](../benchmarks/quality/qwen4-cycle-probe-2026-12-15/README.md)), Qwen4 goes on with
  the cycle in 44 of 48 samples as sent, and with the interrupt leaves a several-call cycle in
  28 of 32, a quarter of them by ending the turn. One repeated call is harder: 3 of 16 samples
  make it again, 6 a near-copy and 7 a different step, and omp's own interrupt is followed by
  the same call in 31 of 32. Without the MTP draft and the fused kernels the same requests
  repeat as often (46 of 48), so the cycles are not this rig's decode path. In a cell
  (`evals/swebench/runs/qwen4-omp-cycleint-26inst-2026-12-16/`) the interrupt goes out on 25
  requests in five sessions and 22 are answered with another call, but Qwen4 is back at the
  call a turn or two later: one session has a cycle of ten turns or more where seven do without
  it (12 turns against 952), and 8 sessions still reach the cap against 10, with 11 resolved
  against 10 (McNemar 3 against 2). The sessions at the cap are not cycles: three read for
  the whole session without an edit, one opens 13 turns with "I've been stuck in a loop" over
  the same three reads in changing order, two run near-copies of one script. The interrupt
  stays opt-in; what does not end is the model with thinking off, not a pattern a proxy can
  name.
  The cycles
  come with thinking off: the R9700 rig's FP8 build has none in 736 thinking sessions and 19
  in 300 thinking-off ones. On these 26 instances its thinking-off lane has one session in a
  cycle and resolves 11, against seven sessions and 10 here (paired on the instance 7 against
  1, McNemar p = 0.07). It is not the weights: sampled on the same six cut conversations, FP8
  repeats the cycle's call in 44 of 48 samples three laps in, as the 4-bit build does, starts
  the second lap from the first in 31 of 48 against 29, and leaves after the interrupt in 41
  of 48 as this build does (the R9700 rig's issue 72). What differs between the rigs is how
  often a session gets into a first lap, or the spread of 26 sampled sessions.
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
  writes a patch on every instance and 10 of the 26 pass the gold tests: the rest look right
  (correct file, valid syntax, usually no regressions) and miss the semantic intent. Its own
  test runs do not close the gap: `astropy-6938` runs the existing tests seven times, all
  passing, on a one-line patch that changes nothing. Trust it for first-pass exploration;
  verify with tests that exercise the change.
- **omp's `edit` format:** omp's default format, hashline, rejects about half of every model's
  `edit` calls, most for a body sent without its `[PATH#HASH]` header line or without a hunk
  header: qwen36 123 of 208, Qwen4 46 of 82, Flint 62 of 111 (`session_stats.py --rejected
  edit`), and the model reads the file again and retries. omp's replace format
  (`PI_EDIT_VARIANT=replace`, `old_string` / `new_string`) takes qwen36 to 6 rejected of 91,
  911 turns against 1,237 and 85 min against 96, and resolves the same 12, three instances
  apart either way (McNemar p = 1.00;
  `evals/swebench/runs/qwen36-omp-replace-26inst-2026-12-17/`). The lane keeps hashline, the
  format the other two rigs' cells ran.

| Rank | Preset | Why | Agentic verdict |
|:----:|--------|-----|-----------------|
| **1** | **`qwen36`** (Qwen3.6-35B-A3B-4bit) | The most resolved per hour: 25 of 26 sessions write a patch, 24 end on their own, median 146 s. MoE 3B-active decode speed is what makes the loop cheap. Use with [`no_thinking_proxy`](../evals/swebench/no_thinking_proxy.py). | 25/26 non-empty; **12/26 in 96 min** (10/26 in 113 min a day earlier, before three harness fixes; 12/26 in 81 min with five test environments) |
| 2 | `qwen4` (Qwen4-35B-A3B-4bit, MTP head), thinking on | The production model, with thinking left on (the chat template's default): no session cycles, 13 of 26 resolve in 258 min, the most per hour after qwen36. Ten sessions reach the 900 s cap, eight of them reasoning for the whole session without an edit. With thinking off it cycles between tool calls where qwen36 ends its turn: 7 of 26 sessions in a cycle, 3,262 turns against 803. Decodes at 66 tok/s flat to 113K. Test environments do not move the thinking-off count: 9, 11 and 10 of 26 with none, 18 and all 26 built. | 18/26 non-empty; **13/26 in 258 min**; thinking off 10/26 in 242 min (without environments 9/26, **Docker 7/26**: the two requests instances) |
| 3 | `inkling2` (Inkling-2-Mini, DSpark) | As many resolved as `qwen4` with thinking on, at nearly four times qwen36's wall: looped MoE on native caches, 357 min at an 1800 s cap (6 sessions at the cap). 25 of 26 sessions run the test suite; the four without a patch read and reason for the whole session and never write a file. DSpark keeps 2.28 tokens per forward under sampled decoding, and the native prefix cache serves 1,066 of 1,093 turns. Thinking runs at its default effort (`enable_thinking` does not switch it). Its sessions go looking for the answer (12 of 26 try the network, 13 the git history, three search the whole disk): five resolving instances across its three cells without the copy seal came from a second copy and are not counted. The cell without test environments resolves 14/26 in 441 min, one result with this one (McNemar 2 against 1). The R9700 scores it 179/300 on the full Lite set, level with Qwen3.8-27B. | 22/26 non-empty; 13/26 in 357 min (without test environments: 14/26, LoopCD 12/26, LoopCD-Hidden 13/26) |
| 4 | `flint` (Recursive Flint 40B-A2.5B oQ8e), thinking on | Resolves nine of the twelve qwen36 resolves and three others, in four times the wall: every turn reasons first (575 output tokens a turn, 86 % of them reasoning), 15 of 26 sessions end on their own and 10 reach the 1200 s cap at 64K. Runs with `THINKING=on` (the `smoke.sh` default for the preset): with thinking forced off the same checkpoint never ends a turn (5/26 non-empty, 0/26, every session at the cap). 62 of 111 `edit` calls miss omp's hashline format and are retried. The vendor's 4-bit checkpoint (`MODEL=RecursiveSI/flint-int4`) resolves the same count on the same command: 12/26 in 350 min, ten instances in common and two apart either way (McNemar p = 1.0), 36.1 output tokens per second of model time against 30.8. | 21/26 non-empty; 12/26 in 372 min (int4: 19/26; 12/26 in 350 min) |
| 5 | `qwen36-27b` + stock Qwen3.8-27B or Qwopus3.8-27B-Coder-Flash | Dense DeltaNet 27B at 13 tok/s: resolves as many as qwen36 within noise, in four to five times the wall, with 11 of 26 sessions at the 30-minute cap. The coding fine-tune and its base trade instances rather than one dominating. | stock: 11/26 in 476 min (omp), 11/26 (opencode); Qwopus: 9/26 (omp), 10/26 (opencode) |
| 6 | `coder-30b` (Qwen3-Coder-30B-A3B-DWQ) | Best static HumanEval (95) and decode speed; use for direct chat-completion codegen. Under omp it writes 25/26 patches (24 on the file qwen36 patches) and five resolve; under opencode the loop gives up after one `glob`. | 25/26 non-empty; 5/26 in 147 min |
| 7 | `nemotron-30b`, `qwen3-moe` | Fast decode, poor fit to omp's tools. `nemotron-30b` names a tool omp does not have in 1,097 of 2,505 calls (`str_replace_editor`, none carried out; `submit`, 734 times in one session), edits through bash, and ends seven sessions in a first reply with no tool call: 18/26 non-empty with the intent field moved last (the cell default), 10/26 without. `qwen3-moe` fails omp's hashline edit format on 113 of 247 edit calls and then ends the session: 11/26 non-empty patches. | 3/26 and 1/26 |
| 8 | `qwen35` (Qwen3.5-27B-4bit) | Capability-equivalent to qwen36 at ~15× the wall time on a 3-instance smoke: same patches where qwen36 succeeds, same misses where it fails. | 1/3, no cell |
| 9 | `gemma4-31b`, `gemma4` | Top MMLU (92). Both pass their gates on patch 042 (32K, radix cache on); no omp cell on this rig. | no cell |

Session endurance, the append-turn cost and the radix prefix cache on hybrids:
[docs/long-context.md](long-context.md).
