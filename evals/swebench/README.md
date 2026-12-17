# SWE-bench Lite agentic coding on M4

Tool-call-driven coding evaluation: feed the model a GitHub issue + repo,
let it use `read`/`glob`/`grep`/`edit`/`write`/`bash` tools to produce a
patch, score the patch against the official SWE-bench test harness.

**Scaffold: omp (oh-my-pi) 18.12.2, one lane.** The 3090 rig's scaffold
bake-off ran opencode, opencode+DCP, little-coder, little-coder+RTK, prime
and omp on the same 300 isolated instances and every opencode / pi-family
pair is a McNemar tie (Flint: omp 186 vs opencode 182, p = 0.57), so harness
variants are not a lever and the two rigs run the same pinned omp.
`bash evals/swebench/vendor_omp.sh` installs the sha-pinned binary into
`evals/swebench/bin/` (gitignored); `SCAFFOLD=opencode` reproduces the
archived opencode cells.

This is the **load-bearing benchmark for the M4 stack's "long-context
agentic coding" goal.** Static MMLU / HumanEval / Needle numbers in the
README's quality table don't predict agentic capability on this hardware
— SWE-bench Lite does.

## Stack

```
SWE-bench Lite (princeton-nlp/SWE-bench_Lite)
  └── run_rollouts.py (HF dataset loader + ancestor-only checkout + scaffold driver)
      └── sandbox-exec <run>/sandbox/<instance>.sb (sandbox.py: no network past this host,
          no second copy of the code under test readable)
          └── omp 18.12.2 --yolo --no-title -p --thinking off (high with THINKING=on)
              (tools read bash edit eval glob grep wait todo write; task/web_search off;
               provider from <run>/omp-agent/models.yml, session jsonl in <run>/sessions/)
          └── HTTP → no_thinking_proxy.py :23335
              └── HTTP → SGLang :23334
                  └── MLX backend, native Apple Silicon
```

omp reads its provider and settings from the per-run agent dir
`run_rollouts.py` writes (`PI_CODING_AGENT_DIR`): `contextWindow` = the
server's `CTX` (it drives compaction), `maxTokens` and the compaction
reserve = `OUTPUT_BUDGET` (8192, the output cap the archived opencode cells
ran with). `--no-title` is load-bearing: omp's title generator forks a side
turn that replays the whole prefix on the served model whenever the todo
tool initialises a plan, a second full prefill per step. Each session is
archived twice: the `--mode json` event stream in `logs/<inst>.log` and the
pi-row session store in `sessions/<inst>/*.jsonl`.

**`no_thinking_proxy.py`** sits between the scaffold and the server. By
default it forces `chat_template_kwargs={"enable_thinking": false}` on every
chat-completion POST (omp's `--thinking off` puts the same on the wire, so
under omp it is a guard that every cell is served the same way).
`THINKING=on` in `smoke.sh` leaves thinking to the served chat template: the
proxy keeps its other rewrites, omp runs with `--thinking high` and the
output budget defaults to 32,000 tokens. `PRESET=flint` turns it on.

Which to use is per model:

- **Qwen3.6: off.** With thinking on, the Qwen3.6 agent loop made 9 tool
  calls for a 0-byte diff where it patches the canonical location with
  thinking off.
- **Qwen4: on** (the default for `PRESET=qwen4`, and the served chat
  template's). With thinking off 7 of 26 sessions sit in tool-call cycles
  (`runs/qwen4-omp-allenvs-26inst-2026-12-15/`); with it on none does and 13
  resolve against 10 (`runs/qwen4-thinking-omp-26inst-2026-12-16/`, McNemar
  p = 0.45). On the R9700 rig's 300 instances the count is a tie, 162 with
  thinking and 166 without (p = 0.66): what thinking buys is sessions that
  do not cycle, not more resolves. It costs wall. Ten sessions here reach
  the 900 s cap, eight of them reasoning without an edit; about 49,000
  output tokens fit in 900 s at this lane's 55 tok/s, and an R9700 thinking
  session writes 57K to 72K.
- **Flint: on.** Its 26-instance cell resolves 12 with thinking on
  (`runs/flint-oQ8e-thinking-omp-26inst-2026-12-15/`: `THINKING=on
  OUTPUT_BUDGET=16384 TIMEOUT=1200` at `CTX=65536`, the defaults `smoke.sh`
  takes for `PRESET=flint`); with thinking forced
  off every session of its cell ran to the cap and none resolved. The
  three-instance smoke that changes thinking alone goes from three sessions
  at the cap to two that end on their own
  (`runs/flint-oQ8e-omp-thinking-64k-2026-12-14/`).

The proxy also carries the argument repairs Flint needs. `INTENT_LAST=1`
moves omp's `i` (intent) key and the other metadata keys last in every tool
schema omp sends, so a model's natural first argument meets the tool's own
key first and nothing is rewritten after the fact for the model to copy into
later calls; the 3090 rig made the same move inside its strict tool grammar.
On the astropy trio the reorder alone made all 366 Flint calls well-formed
with 0 omp rejections (omp runs a call that omits `i`), so `smoke.sh` sets it
for `PRESET=flint` and `nemotron-30b` (which put the shell command in `i` on
666 of 1,821 bash calls without it). Two response-side repairs stay off by
default: `BACKFILL_INTENT=1` derives `i` when a call omits it (the opencode
form is `BACKFILL_BASH_DESCRIPTION=1` for the bash `description`), and
`REMAP_INTENT=1` moves a payload sent as `i` (Flint's hashline edit on 115 of
118 `edit` calls in its full-tool smoke) to the tool's own argument and
clamps `i` to omp's 200-character limit.

omp's `edit` tool takes the format `PI_EDIT_VARIANT` names; `run_rollouts.py` records it as `edit=`
in the rollout header. The lane runs omp's default, hashline, as the 3090 and R9700 cells do.
Hashline rejects about half of every model's edits here (qwen36 123 of 208, Qwen4 46 of 82,
Flint int4 36 of 86); `PI_EDIT_VARIANT=replace` takes qwen36 to 6 of 91 and its cell from 96 to
85 min with the same 12/26 resolved (`runs/qwen36-omp-replace-26inst-2026-12-17/`).

## Sealed harness: the answer cannot be downloaded or found on the host

Four channels would let a session obtain the upstream fix instead of
writing one, and the archive shows three of them being used:

- **Web tools.** opencode's `webfetch` pulled the post-fix
  `astropy/modeling/separable.py` from three later release tags during a
  Qwen3.8 session on `astropy-12907`. The web tools are off on both
  scaffolds: omp runs with `--tools` naming the file/search/shell set only
  (`web_search` and `task` out), opencode gets `webfetch`, `websearch` and
  `task` switched off in its injected tools block.
- **Package index / git over the network.** A Flint session on
  `astropy-14182` ran `pip download astropy==6.0`, unpacked the wheel and
  read the fixed `rst.py` and its tests. `run_rollouts.py` runs the scaffold under
  a seatbelt profile (`sandbox.py` writes one per instance: `deny network-outbound`
  except `localhost`), inherited by every process its bash tool spawns, so curl,
  pip, git and DNS fail; the model's server and the proxy are on 127.0.0.1.
  `SWEBENCH_SANDBOX=0` lifts it (Linux hosts: no seal, use a network
  namespace).
- **Second copies on the host.** A rollout here is a process on the host, not
  a container, and a stuck agent searches the filesystem (`find / -name
  ccode.py`). It finds the serving environment's own `site-packages/sympy`,
  `matplotlib`, `flask` or `_pytest` (years newer, with the fix), the work
  tree of another instance of the same repository (a later base commit), and
  the local scorer's work trees, which hold `.model.patch` and `.test.patch`.
  23 of 525 archived sessions in 11 runs read one (the 3090 rig found the
  same class inside the official images: its issue 49); three of those are
  locally resolved instances, and a session like that is rolled out again
  under the seal before its cell is read (`docs/agentic.md`). The same profile now denies reads of every
  `site-packages/<package under test>`, conda `pkgs/<package>-*`, pip's
  vendored `requests` on `psf/requests` instances, the work and environment
  roots except the session's own, the mirrors, the scorer's trees, the
  dataset cache, the uv and pip caches, the system Python's bytecode cache
  (`~/Library/Caches/com.apple.python`, a `.pyc` of every tree it has
  imported from) and the archived runs and exports of this rig and its
  sisters.
- **What earlier sessions left in the temp directories.** Sessions write
  their reproducers, fix scripts and notes to `/tmp`, and a rollout root that
  lived there left patched work trees and mirrors behind. A Flint session on
  `astropy-14365` found the tree of an earlier session on the same instance,
  called the edit staged in it "the reference fix" and replaced its own with
  it; another read `/tmp/insert_sinc.py` and `/tmp/fix_summary.md` (issue
  #65). The profile closes, for reading and writing, every entry `/tmp` and
  `/var/tmp` hold when the session starts, and the per-user temp directory
  whole except the toolchain shims' `xcrun_db`. What the session creates in
  `/tmp` afterwards is its own, and `TMPDIR` points at a directory made for
  it. After the session `run_rollouts.py` removes that directory and the
  `/tmp` entries the session's own calls name, so the next one does not meet
  a closed `/tmp/test.py`.

`test_sandbox_profile.py` runs the profile (80 checks, no model); a sealed row
carries `"sandbox": "localhost-only, no second copies, own temp directory"`.
- **Future history in the checkout.** A plain clone of the mirror carried
  every branch and tag: 50,492 commits reachable on astropy where the base
  commit reaches 32,966, the fix merge among them (`git log --all`,
  `git branch -a`, `git show <later sha>` all worked; sessions ran the first
  two). `ensure_repo` now fetches exactly `base_commit` from the mirror into
  a fresh repository (`uploadpack.allowAnySHA1InWant`), so the object store
  holds the base commit and its ancestors only; the harness asserts
  `rev-list --all == rev-list HEAD` before the rollout (3.5 s per instance,
  106 MB for astropy). The mirror's tags on that history are copied in as
  plain refs (`copy_ancestor_tags`): a checkout without them installs a
  package versioned from `git describe` as `0.1.dev<N>`, and pytest then
  refuses its own test suite (`minversion = "2.0"`). The Qwen4, Flint oQ8e
  and nemotron-30b cells with test environments in the table below ran
  without the tags; the qwen36, Inkling and Flint int4 cells have them.

`audit_rollouts.py` scans every archived session (opencode event logs and
omp session rows; omp's `web_search`/`github` calls, a `read` of a URL and
`eval` code that fetches count as web/network) for the channels and
prints the patch size the session produced. Its `copy` class is a tool call
that names a second copy; `left` is one that names what an earlier session or
an older harness left in a temp directory (a tree of the same repository
under a rollout or scorer root in `/tmp` that is not the session's own, or a
`/tmp` entry the session met in a tool result before it named it); `search`
is a file search rooted outside the checkout, reported but not counted as a
leak. A call omp moved to the background is judged by the output it delivered
later (an `async-result` row or a `wait` result), not by the notice:

```
python3 evals/swebench/audit_rollouts.py              # all runs/*
python3 evals/swebench/audit_rollouts.py --verbose    # with the matching commands
python3 evals/swebench/audit_rollouts.py --only copy  # one class
python3 evals/swebench/test_sandbox_profile.py        # the seal itself
```

Archive audit: a call returned content in 38 sessions, each from before its
channel was sealed. One reached the web (the Qwen3.8 `webfetch` session) and
one the package index (the Flint `pip download` session), both 0-byte patches.
Eight ran a history-reading git command (`git log --all --grep`,
`git branch -a`, `git show <sha>`): seven saw the base commit, an earlier one,
or later subject lines that are not the fix, and one, `pytest-11148` in the
opencode qwen36 cell, got the fix commit from
`git -C <checkout> log --all --grep` and wrote its diff byte for byte. 21 read
a second copy: the host's installed package, another instance's checkout, or
the scorer's work trees. 15 read what was left in `/tmp`, eight of them
sessions no other class had found and four of those under the copy seal
(three in the Flint oQ8e thinking-on cell, one in an Inkling cell); none of
the eight resolved its instance.

A resolved instance from such a session does not count in its cell. Three were
rolled out again under the copy seal and the rerun replaces the session
(`sealed_reruns`); so were the three Flint oQ8e sessions that read `/tmp`
leftovers, under the temp seal, though none had resolved. Six more are listed as `leaked` in `aggregate_bakeoff.py`:
that `pytest-11148`; `sphinx-10325` in the opencode Qwen3.8-27B cell, read out
of the `sphinx-10451` checkout beside it, whose base commit is past the fix;
and four in the Inkling cells (`matplotlib-18869` in two of them, from the
installed matplotlib, and two `astropy` instances from other checkouts and
the scorer's work trees). Those four and the `sphinx` one were first resolved
by the current scorer, which is how they were found:
`aggregate_bakeoff.py --audit` crosses the audit with the scores and fails on
a resolved instance from a session that got content back. CI runs it; the
sessions and each run's seal (`seal.txt`, `audit_rollouts.py --write-seals`)
are in git for that.

The two smokes whose sessions had reached the internet were repeated under
the seal: Qwen3.8-27B community 3/3, each patch the upstream change
(`runs/qwen38-27b-community-sealed-131k-2026-11-01/`; the 12907 session
that had fetched the post-fix file now writes that fix from source), and
Flint oQ8e bash-only 64K 1/3 with zero runaway turns in 265 responses
(`runs/flint-oQ8e-bashonly-64k-sealed-2026-11-01/`).

## Cells

One cell is the same 26 SWE-bench Lite instances (12 repositories), one attempt
each, on one preset. `aggregate_bakeoff.py` reads every cell's own files and
writes `benchmarks/quality/bakeoff-*.json`, the data behind the README chart
and this table (`--update-readme` rewrites it, `--check` fails when a summary
or this table no longer matches the runs):

<!-- cells:begin -->
| Cell | Test envs | Non-empty | Local scorer | Docker (3090 rig) | Wall | Run |
|---|:-:|:-:|:-:|:-:|--:|---|
| qwen36, omp, test environments | 26/26 | 25/26 | 12/26 | · | 96 min | `runs/qwen36-omp-allenvs-26inst-2026-12-16` |
| qwen36, omp, replace edits, test environments | 26/26 | 25/26 | 12/26 | · | 85 min | `runs/qwen36-omp-replace-26inst-2026-12-17` |
| qwen36, omp | · | 26/26 | 12/26 | · | 81 min | `runs/qwen36-omp-final-26inst-2026-11-12` |
| coder-30b, omp | · | 25/26 | 5/26 | · | 147 min | `runs/coder-30b-26inst-omp-2026-11-13` |
| Qwen3.8-27B, omp | · | 24/26 | 11/26 (1 rerun sealed) | · | 476 min | `runs/qwen38-27b-26inst-omp-2026-11-13` |
| qwen3-moe, omp | · | 11/26 | 1/26 | · | 58 min | `runs/qwen3-moe-26inst-omp-2026-11-13` |
| nemotron-30b, omp, test environments | 26/26 | 18/26 | 3/26 | · | 119 min | `runs/nemotron-30b-omp-allenvs-26inst-2026-12-15` |
| qwen36, opencode | · | 26/26 | 9/26 (1 read the fix, not counted) | · | 87 min | `runs/qwen36-26inst-p023-2026-10-31` |
| qwen36, opencode, before the seal (Docker-scored export) | · | 21/26 | 9/26 | 9/26 | · | `exports/qwen36-predictions.jsonl` |
| Qwopus3.8-27B-Coder-Flash, opencode | · | 23/26 | 10/26 | · | · | `runs/qwopus38-27b-coder-flash-26inst-sealed-2026-11-02` |
| Qwopus3.8-27B-Coder-Flash, omp | · | 23/26 | 9/26 | · | 384 min | `runs/qwopus38-coder-flash-26inst-omp-2026-11-30` |
| Qwen3.8-27B, opencode | · | 22/26 | 11/26 (1 read the fix, not counted) | · | · | `runs/qwen38-27b-community-26inst-sealed-2026-11-02` |
| Flint oQ8e, omp bash-only | · | 5/26 | 0/26 | · | 780 min | `runs/flint-oQ8e-26inst-omp-bashonly-remap-sealed-2026-11-08` |
| Inkling-2-Mini, omp, test environments | 26/26 | 22/26 | 13/26 | · | 357 min | `runs/inkling2-omp-allenvs-26inst-2026-12-16` |
| Inkling-2-Mini, omp | · | 19/26 | 14/26 (1 read the fix, not counted) | · | 441 min | `runs/inkling2-26inst-omp-2026-11-29` |
| Inkling-2-Mini + LoopCD, omp | · | 20/26 | 12/26 (1 rerun sealed) (1 read the fix, not counted) | · | 475 min | `runs/inkling2-loopcd-26inst-omp-2026-11-29` |
| Inkling-2-Mini + LoopCD-Hidden, omp | · | 20/26 | 13/26 (3 read the fix, not counted) | · | 479 min | `runs/inkling2-loopcd-hidden-26inst-omp-2026-12-01` |
| Qwen4-35B-A3B, omp | · | 21/26 | 9/26 (1 rerun sealed) | 7/26 | 226 min | `runs/qwen4-omp-26inst-2026-12-05` |
| Qwen4-35B-A3B, omp, test environments | 26/26 | 19/26 | 10/26 | · | 242 min | `runs/qwen4-omp-allenvs-26inst-2026-12-15` |
| Qwen4-35B-A3B, omp, thinking on, test environments | 26/26 | 18/26 | 13/26 | · | 258 min | `runs/qwen4-thinking-omp-26inst-2026-12-16` |
| Flint oQ8e, omp, thinking on, test environments | 26/26 | 21/26 | 12/26 (3 rerun sealed) | · | 372 min | `runs/flint-oQ8e-thinking-omp-26inst-2026-12-15` |
| Flint int4, omp, thinking on, test environments | 26/26 | 19/26 | 12/26 | · | 350 min | `runs/flint-int4-thinking-omp-26inst-2026-12-16` |
<!-- cells:end -->

How to read it:

- **Non-empty** is engagement: the session ended with a diff. It is not a
  pass rate.
- **Test envs** is how many sessions had the instance's test environment
  (see Environments below). Without one a session runs on a prompt that says
  the tests cannot be run. A `·` is a cell from before the count was
  reliable: its environments sat in `/tmp`, where most had been stripped.
- **Local scorer** (`score_local.py`: native pytest in the same environment
  the rollout builds) strips test-file hunks from a model patch before
  applying it, as the official harness does, and rewrites
  `tox --current-env` to tox 4's `--runner current-env` with `-rA` (sphinx).
  Every cell is scored by the current scorer (`rescore/` in a run that
  predates it). `score_local.py --gold` scores the dataset's own patches,
  the scorer's own check: all 26 resolve (`runs/gold-26inst-2026-12-15/`).
  On the two exports that have a Docker score it gives Docker's verdict on
  50 of 52 instances (`aggregate_bakeoff.py --docker`); the two are the
  requests instances of the `qwen4` export, whose tests call httpbin.org
  (see Environments). Docker stays the official harness: the
  interpreter and platform differ from its images, so a pass-to-pass test
  that fails here with no patch applied is not charged to a patch, and a
  patch that breaks the install is scored on the environment built without it.
- **Docker** is the official harness, run by the 3090 rig on the exports
  under `exports/` (this host has no Docker); summaries come back as
  `exports/*-docker-summary.json`.
- Two cells decoded by sampling differ by chance: `compare_cells.py` pairs
  two runs per instance and gives the McNemar p-value over the flips.
- A session that read the answer (see the archive audit above) does not
  count: its instance was rolled out again under the copy seal and the rerun
  replaces it (`sealed_reruns` in the summary), or it is listed as `leaked`
  and left out of the resolved count.
- The Docker-scored qwen36 export is sessions from before the harness was
  sealed. Six of its nine resolving patches come from runs whose session
  logs were not kept, so they cannot be audited; the other three were
  written again byte for byte by audited sessions. The sealed qwen36 cells
  are the rows above it.

Per-cell notes and the model ranking: [docs/agentic.md](../../docs/agentic.md).
Each run directory's README records its command, server settings and result.

## Quickstart

```bash
# 1. Run a single instance (first instance of the dataset, proxy on)
PRESET=qwen36 bash evals/swebench/smoke.sh

# 2. Run a specific instance
INSTANCE_IDS="django__django-10914" bash evals/swebench/smoke.sh

# 3. Run multiple instances on a fresh server per instance (jetsam-immune)
bash evals/swebench/perinst.sh \
    pallets__flask-4045 \
    psf__requests-1963 \
    pydata__xarray-3364

# 4. A 26-instance cell: check that every environment builds, then roll out
python evals/swebench/build_envs.py          # no model; one row per instance, exit 1 on a failure
PRESET=qwen4 TIMEOUT=900 INSTANCE_IDS=scorecard \
    OUT=evals/swebench/runs/<cell> bash evals/swebench/smoke.sh
#    THINKING=on leaves thinking to the served chat template (default: forced off; on for PRESET=flint and qwen4)

# 5. Score predictions locally (no Docker)
python evals/swebench/score_local.py \
    --predictions evals/swebench/runs/<cell>/predictions.jsonl \
    --out evals/swebench/runs/<cell>/scores.jsonl
# mirrors and venvs live under ~/.cache/m4-swebench (macOS empties old files in /tmp);
# an environment that fails to build exits 2 instead of reporting a score
python evals/swebench/score_local.py --gold --out <dir>/scores.jsonl   # the dataset's own patches: 26/26, or the host is in the way

# 6. Read the cell: what the sessions did, the leak audit, a paired comparison
python evals/swebench/session_stats.py evals/swebench/runs/<cell> --instances   # --rejected edit: why omp rejected calls
python evals/swebench/audit_rollouts.py --runs evals/swebench/runs/<cell>
python evals/swebench/compare_cells.py evals/swebench/runs/<baseline> evals/swebench/runs/<cell>

# 7. Add the cell to CELLS in aggregate_bakeoff.py, then refresh the summaries and the table above
python evals/swebench/audit_rollouts.py --write-seals      # the run's seal, into git with the run
python evals/swebench/aggregate_bakeoff.py --update-readme
python evals/swebench/aggregate_bakeoff.py --audit         # no resolved count from a session that read the answer
```

## Workflow

1. `smoke.sh` orchestrates: stops prior server, launches SGLang via
   `scripts/launch.sh`, waits for `/health`, starts `no_thinking_proxy`
   and hands its URL to the scaffold (omp: the per-run `models.yml`;
   opencode: `~/.config/opencode/opencode.jsonc` re-pointed at 23335).
2. `run_rollouts.py` loads SWE-bench Lite from HF, clones each repo at
   the issue's base commit, runs the scaffold in the worktree (omp:
   `omp --model sglang/<served> --yolo --no-title -p`, task on stdin;
   opencode: `opencode run --model sglang/<key>`) with the problem
   statement + tool-call directive prompt.
3. `eval_env.py` builds the instance's environment from swebench's spec
   (see Environments) so the model can `pytest`/`import` during the
   rollout, and commits what the setup changed in the checkout. When the
   build fails the session gets a "no-venv" prompt and reasons from source
   alone.
4. Everything the session changed since that starting commit (`git add -A`,
   diffed against it, so work the session committed itself is included) is
   captured as the prediction.
5. `smoke.sh` tears down the proxy (restoring the opencode config when
   that scaffold ran) and kills the server.

Two harness behaviours that matter on the MLX backend:

- A rollout killed at its timeout has its in-flight turn aborted on the
  server (`/abort_request`, all requests) before the next instance starts.
  The per-instance `/health` probe generates a token through the
  scheduler, so a scheduler still prefilling an orphaned turn (one
  2048-token chunk of the dense 27B takes ~20 s) looks exactly like a
  reaped one; the probe retries for `SWEBENCH_HEALTH_WAIT` seconds
  (default 120) and only a refused connection or an exhausted budget
  counts as a dead server.
- The scaffold's context window must match the `CTX` the server is
  launched with (omp: `contextWindow` in the per-run `models.yml`, written
  from `CTX`; opencode: `opencode.json` `limit.context` per model key).
  Both scaffolds compact the session (a summary turn, then
  re-exploration) as the input nears the limit; a 32K limit against a
  131K server cost the Qwen3.8 sessions one to four compactions each, at
  1-2K summary tokens a time on a 13 tok/s model.
- Checkouts, mirrors and venvs of rollouts live under
  `~/.cache/m4-swebench/rollout/` (`--workdir`, `--venvdir`), apart from the
  scorer's under `~/.cache/m4-swebench/{work,venvs}`. Not `/tmp`: its
  periodic cleaner removes old files one by one, which left mirrors without
  `HEAD` and venvs without `pyvenv.cfg`; installs through such a venv went to
  the user's site-packages, and cells differed in how many sessions had a
  working environment (21 of 26 without one in two cells, 5 in another).

## Environments

The specs in swebench's `MAP_REPO_VERSION_TO_SPECS` are written for the
Docker harness: Linux, GNU userland, conda. `eval_env.py` runs them on this
host, for the rollout and the local scorer alike, and all 26 scorecard
instances build (`build_envs.py`):

- **Interpreter.** `uv venv --managed-python --python X`. Without
  `--managed-python` uv takes Xcode's Python 3.9 when it finds it: a
  universal build that compiles every C extension twice and whose user site
  is the host user's. A venv on a host interpreter, or without
  `pyvenv.cfg` (it runs as the base interpreter), is rebuilt.
- **Python 3.6.** uv has none and there is no arm64 build. A 3.6 spec with
  pinned packages (astropy 1.3, scikit-learn 0.20 to 0.22: numpy 1.16,
  cython 0.27, scipy 1.5 have no wheel for anything newer) gets an x86_64
  conda environment that runs under Rosetta, installed into with its own
  pip, with `cython<3` where the spec leaves Cython unpinned (the Docker
  image's conda supplies 0.29 there). Unpinned 3.6 specs (django 3.0 to
  3.2) run on an arm64 Python 3.8.
- **`pre_install`.** `sed -i 's/../../' file` runs as `sed -i '' ...` (BSD
  sed takes the backup suffix as its own argument). These commands pin a
  build requirement (astropy: `setuptools==68.0.0`) or a dependency (every
  sphinx spec); when they fail the install fails or builds against other
  versions. `apt-get` and `locale-gen` are skipped.
- **Compiler.** `CFLAGS` turns three diagnostics back into warnings
  (a current Apple clang makes them errors; the sources date from 2017 to
  2023) and defines `fdopen` to itself, which keeps a zlib bundled before
  1.2.12 from redefining it against the SDK. matplotlib links Homebrew's
  FreeType (`MPLSETUPCFG`, `system_freetype`) in place of the 2.6.1 it
  bundles. A session inherits both, so an extension it rebuilds compiles.
- **Editable install.** A checkout with no `pyproject.toml` is installed
  with `PIP_CONFIG_SETTINGS=editable_mode=compat`, a path entry for the
  checkout, which is what the `setup.py develop` of the Docker images' pip
  made. A current pip builds an editable wheel instead and setuptools gives
  a flat layout an import hook with no path entry; pylint maps its checker
  files to modules through `sys.path`, registers none under the hook, and
  every test of `pylint-6506` fails for any patch.
- **httpbin.** The requests test suite gets `HTTPBIN_URL` for an httpbin
  served on a loopback port (`eval_env.LocalHttpbin`, started on the first
  requests instance), in the session and in the scorer. httpbin.org answers
  a test run from this host with HTTP 429, and a sealed session cannot reach
  it at all.
- **Starting point.** After the install, tracked files the setup edited
  (`pyproject.toml`, `setup.py`, `tox.ini`) are committed and untracked
  files the build left go to `.git/info/exclude`, as the Docker image
  commits its setup. A patch carrying the setup's edit does not apply to the
  Docker test bed, where the edit is already made.

A prediction row records `"test_env": true` when its session had the
environment.

## Layout

```
evals/swebench/
├── README.md                # this file
├── smoke.sh                 # one preset: serve, proxy, rollout, teardown
├── run_rollouts.py          # scaffold driver (omp default, opencode) + SWE-bench loader
├── sandbox.py               # the per-instance seatbelt profile (network, second copies, temp directories)
├── eval_env.py              # per-instance environment builder (rollout and scorer), the loopback httpbin
├── build_envs.py            # builds each instance's environment, no model (preflight)
├── scorecard_instances.txt  # the 26 instances of a cell
├── no_thinking_proxy.py     # proxy on 23335: thinking off (or left alone), tool-schema reorder,
│                            # opt-in interrupt for tool-call cycles (CYCLE_INTERRUPT=1, CYCLE_MIN_PERIOD)
├── vendor_omp.sh            # installs the sha-pinned omp binary into bin/ (gitignored)
├── opencode.json            # opencode provider config, the archived lane only
├── score_local.py           # local-venv scoring; --gold scores the dataset's own patches
├── audit_rollouts.py        # leak-channel audit of archived sessions
├── aggregate_bakeoff.py     # cell summaries for the README chart and the table above; --audit, --docker
├── compare_cells.py         # paired comparison of two cells
├── session_stats.py         # what a cell's sessions did: turns, tool calls and what came back, test runs, loops
├── replay_cycles.py         # where the proxy's cycle interrupt would have fired in archived sessions;
│                            # --carried: the requests it went out on in a cell run with it, and how many
│                            # the model answered by leaving the cycle; --repeats K: requests ending in
│                            # K turns that each repeat an earlier call and result, in any order
├── probe_cycle_break.py     # samples a served model's next turn inside an archived call cycle: as sent,
│                            # with an interrupt appended, with the repeated laps taken out; --summarize
├── capture_request.py       # stub endpoint that records what a scaffold sends (omp-request-18.12.2.json)
├── aggregate.py             # per-model totals over every archived run (engagement only)
├── perinst.sh, bakeoff.sh   # fresh server per instance; one instance across presets
├── test_*.py                # sandbox profile, proxy rewrites, environments, summaries, stats, audit, probe (no model)
├── exports/                 # predictions handed to the 3090 rig, Docker summaries back
└── runs/                    # archived rollout artifacts
    └── <model>-<tag>-<date>/
        ├── README.md        # command, settings, result
        ├── predictions.jsonl    # one row per instance: patch, scaffold pin, sandbox seal, test_env
        ├── predictions/<inst>.diff
        ├── scores.jsonl     # score_local.py as it was when the cell ran
        ├── rescore/         # the current scorer's verdicts, for a cell that predates it
        ├── seal.txt         # what the sessions were sealed against (the audit reads it)
        ├── sandbox/<inst>.sb    # the profile the session ran under
        ├── logs/<inst>.log  # scaffold event stream (gitignored; tracked for the opencode cells,
        │                    # whose sessions are only there)
        └── sessions/<inst>/*.jsonl  # omp session store (pi row format)
```

## Related

- [docs/agentic.md](../../docs/agentic.md): the agentic recommendation, per-cell notes, the sealed harness.
- The 3090 rig's harness (`evals/swebench/` in its repository): the Docker
  scorer, the scaffold bake-off and the copy mask for the official images.
