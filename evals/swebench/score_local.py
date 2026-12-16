#!/usr/bin/env python3
"""Local SWE-bench scorer — no Docker. Uses the official `swebench` Python
package for test_spec parsing (per-repo test_cmd, install commands, test
directives) and runs everything in the per-instance environment `eval_env.py`
builds on the host (the one a rollout session gets).

For each prediction:
  1. Clone repo at <base_commit> (shared bare mirror)
  2. Run the spec's `pre_install` (the Docker test bed has its edits when a
     patch is applied)
  3. Apply the dataset's `test_patch` (the GOLD test diff that adds the new
     FAIL_TO_PASS tests)
  4. Apply the prediction's `model_patch`
  5. Install the pinned packages and the patched checkout
     (`MAP_REPO_VERSION_TO_SPECS[repo][version]`). A patch that breaks the
     install (a syntax error `setup.py` imports, `setup.py` deleted) is not an
     environment failure: the environment is built without the patch and the
     tests run with it, as in the Docker harness (`patch_breaks_install`).
  6. Run the per-repo `test_cmd` on `get_test_directives(instance)`. Parse
     PASSED/FAILED markers from the output.
     The requests test suite gets `HTTPBIN_URL` for an httpbin served on this
     host (`eval_env.LocalHttpbin`): httpbin.org answers a run from here with
     HTTP 429, which failed two fail-to-pass tests under any patch.
  7. Score: FAIL_TO_PASS all PASS  AND  PASS_TO_PASS all PASS. When only
     pass-to-pass failures keep a patch from resolving, the same tests run
     once more without the model patch: a test that fails there too fails on
     this host whatever the patch (network, macOS against the Linux image)
     and is not counted (`p2p_host_failing` on the row; --no-baseline).

Usage:
    python evals/swebench/score_local.py \\
        --predictions evals/swebench/runs/<cell>/predictions.jsonl \\
        --out evals/swebench/runs/<cell>/scores.jsonl
    python evals/swebench/score_local.py --gold --out <dir>/scores.jsonl
        # the scorer's own check: the dataset's patch for each of the 26 instances

Mirrors and venvs default to ~/.cache/m4-swebench: macOS's periodic cleaner
empties old files under /tmp, which leaves bare mirrors without HEAD (every
instance CLONE FAIL) and venvs without pyvenv.cfg (INSTALL FAIL). A damaged
mirror or venv is rebuilt, and a run where an environment fails to build
exits non-zero: its count is not a score.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_env  # noqa: E402

CACHE_ROOT = Path.home() / ".cache" / "m4-swebench"
# A model patch that touches one of these needs the install run again before its tests.
COMPILED_SUFFIXES = (".pyx", ".pxd", ".pxi", ".c", ".h", ".cpp", ".hpp", ".tp")
# Environments the host is known not to build: none of the 26 scorecard instances
# (`build_envs.py` checks). Raise --max-env-failures for an instance set that has some.
KNOWN_ENV_FAILURES = 0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", default=None)
    p.add_argument("--gold", action="store_true",
                   help="Score the dataset's own patch for --instance-ids (default: the scorecard's 26) "
                        "in place of --predictions: an instance that does not resolve here cannot be "
                        "resolved by a session's patch either")
    p.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite")
    p.add_argument("--split", default="test")
    p.add_argument("--workdir", default=str(CACHE_ROOT / "work"))
    p.add_argument("--venvdir", default=str(CACHE_ROOT / "venvs"))
    p.add_argument("--max-env-failures", type=int, default=KNOWN_ENV_FAILURES,
                   help="clone + install failures above this make the run exit non-zero")
    p.add_argument("--out", required=True)
    p.add_argument("--instance-ids", nargs="*", default=None)
    p.add_argument("--timeout", type=int, default=900,
                   help="Per-instance test timeout (seconds)")
    p.add_argument("--no-baseline", action="store_true",
                   help="Charge every failing pass-to-pass test to the patch (no run without it)")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip instances already in scores.jsonl")
    args = p.parse_args()
    if bool(args.predictions) == args.gold:
        p.error("give --predictions or --gold, one of the two")
    return args


def sh(cmd, cwd=None, env=None, timeout=None, check=False, capture=True):
    return subprocess.run(
        cmd, cwd=cwd, env=env, timeout=timeout, check=check,
        capture_output=capture, text=True,
    )


def ensure_repo(repo: str, base_commit: str, work_root: Path, instance_id: str) -> Path:
    mirror = work_root / ".mirrors" / repo.replace("/", "__")
    inst_dir = work_root / instance_id

    if mirror.exists() and not (mirror / "HEAD").is_file():
        # A periodic tmp cleaner strips HEAD/config from an old bare mirror.
        shutil.rmtree(mirror, ignore_errors=True)
    if not mirror.exists():
        mirror.parent.mkdir(parents=True, exist_ok=True)
        sh(["git", "clone", "--bare", f"https://github.com/{repo}.git", str(mirror)], check=True)

    if inst_dir.exists():
        trash = inst_dir.with_name(inst_dir.name + f".trash.{int(time.time())}")
        try:
            inst_dir.rename(trash)
        except OSError:
            pass
        try:
            shutil.rmtree(trash, ignore_errors=True)
        except Exception:
            pass

    sh(["git", "clone", str(mirror), str(inst_dir)], check=True)
    sh(["git", "checkout", base_commit], cwd=inst_dir, check=True)
    sh(["git", "config", "user.email", "eval@local"], cwd=inst_dir, check=True)
    sh(["git", "config", "user.name", "eval"], cwd=inst_dir, check=True)
    return inst_dir


def strip_test_files(patch: str) -> str:
    """Drop per-file diff blocks targeting test files.

    SWE-bench's official Docker harness applies the gold `test_patch`
    (which is supposed to contain the NEW failing tests) and forbids
    the model from editing test files — so if a model patch happens to
    pre-empt the gold test edit, the apply fails on overlapping
    hunks. Strip those blocks before applying the model patch.

    Heuristic: a block starts with `diff --git a/... b/...`; treat as
    a test block if the b-path matches the SWE-bench test-file regex
    used by the official harness (`tests/`, `test_*.py`, `*_test*.py`,
    `conftest.py`).
    """
    import re
    test_re = re.compile(r'(^|/)(tests?/|test_.*\.py$|.*_tests?\.py$|conftest\.py$)')
    out_blocks = []
    cur = []
    cur_is_test = False
    for line in patch.splitlines(keepends=True):
        if line.startswith("diff --git "):
            if cur and not cur_is_test:
                out_blocks.append("".join(cur))
            cur = [line]
            # parse b-path from `diff --git a/X b/Y`
            m = re.match(r"diff --git a/\S+ b/(\S+)", line)
            cur_is_test = bool(m and test_re.search(m.group(1)))
        else:
            cur.append(line)
    if cur and not cur_is_test:
        out_blocks.append("".join(cur))
    return "".join(out_blocks)


def apply_patch(repo_dir: Path, patch: str, name: str,
                strip_tests: bool = False) -> tuple[bool, str]:
    if not patch.strip():
        return False, "(empty patch)"
    if strip_tests:
        patch = strip_test_files(patch)
        if not patch.strip():
            # Model only edited test files — count as no real patch
            return False, "(model patch only touched test files; stripped)"
    pfile = repo_dir / f".{name}.patch"
    pfile.write_text(patch)
    r = sh(["git", "apply", "--allow-empty", "-v", str(pfile)], cwd=repo_dir)
    return r.returncode == 0, f"rc={r.returncode}\n{r.stdout}\n{r.stderr}"


def install_patched(venv: Path, repo_dir: Path, spec: dict, ilog: Path) -> tuple[bool, bool]:
    """Install the checkout with the model patch in it: (environment built, install ran clean).

    A patch can break the install itself: a syntax error in a module `setup.py` imports, or
    `setup.py` deleted. The Docker harness builds the environment before the patch and runs the
    tests whatever the install after it says. The same here: when the install fails, take the
    patch out, install, put it back and install once more without reading the result. Only an
    install that fails without the patch is an environment failure."""
    if eval_env.install_deps(venv, repo_dir, spec, ilog, pre=False):
        return True, True
    patch = repo_dir / ".model.patch"
    if sh(["git", "apply", "-R", str(patch)], cwd=repo_dir).returncode != 0:
        return False, False
    with ilog.open("a") as f:
        f.write("\n# the install failed with the model patch; the same install without it:\n")
    built = eval_env.install_deps(venv, repo_dir, spec, ilog, pre=False)
    reapplied = sh(["git", "apply", str(patch)], cwd=repo_dir).returncode == 0
    if not (built and reapplied):
        return False, False
    with ilog.open("a") as f:
        f.write("\n# and once more with the patch back in (result not read):\n")
    eval_env.install_deps(venv, repo_dir, spec, ilog, pre=False)
    return True, False


def _parse_django_smart(out: str) -> dict[str, str]:
    """Django runtests --verbosity 2 output. Handles multi-line cases:
        test_x (mod.cls)
        Docstring here ... ok
    by remembering the last 'test_x (mod.cls)' bare line and pairing it with
    the next ' ... ok|FAIL|ERROR' line.
    """
    name_re = re.compile(r"^(test_\S+)\s+\((\S+)\)\s*$")
    bare_status_suffixes = [
        (" ... ok", "PASSED"), (" ... OK", "PASSED"), (" ...  OK", "PASSED"),
        (" ... FAIL", "FAILED"), (" ... ERROR", "ERROR"),
        (" ... skipped", "PASSED"),  # treat skipped as pass per swebench
    ]
    fail_block_re = re.compile(r"^(FAIL|ERROR):\s+(test_\S+)\s+\((\S+)\)")

    statuses: dict[str, str] = {}
    last_test_id = None
    for line in out.split("\n"):
        line = line.rstrip()
        m = name_re.match(line.strip())
        if m:
            last_test_id = f"{m.group(1)} ({m.group(2)})"
            continue
        for suffix, kind in bare_status_suffixes:
            if line.endswith(suffix):
                test_part = line[:-len(suffix)].strip()
                if name_re.match(test_part):
                    # One-line case: "test_x (cls) ... ok"
                    statuses[test_part] = kind
                else:
                    # Two-line case: previous line was test_name, this is "docstring ... ok".
                    # SWE-bench's PASS_TO_PASS list sometimes has BOTH the test_name and the
                    # docstring as separate aliases — register both so either matches.
                    if last_test_id is not None:
                        statuses[last_test_id] = kind
                    if test_part:
                        statuses[test_part] = kind
                last_test_id = None
                break
        # FAIL: / ERROR: blocks override
        bm = fail_block_re.match(line)
        if bm:
            kind = "FAILED" if bm.group(1) == "FAIL" else "ERROR"
            statuses[f"{bm.group(2)} ({bm.group(3)})"] = kind
    return statuses


def parse_test_output(out: str, instance: dict, test_ids: list[str]) -> dict[str, str]:
    """Use swebench's official per-repo log parsers, with overrides where their
    parser has known blindspots (Django multi-line docstring tests).
    """
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER
    from swebench.harness.test_spec.test_spec import make_test_spec
    repo = instance["repo"]

    if repo == "django/django":
        test_to_status = _parse_django_smart(out)
    else:
        parser = MAP_REPO_TO_PARSER.get(repo)
        if parser is None:
            test_to_status = {}
            for m in re.finditer(r"^(PASSED|FAILED|ERROR)\s+(\S+)", out, re.M):
                kind, node = m.group(1), m.group(2)
                test_to_status[node] = kind
        else:
            spec = make_test_spec(instance)
            test_to_status = parser(out, spec)

    statuses = {}
    for t in test_ids:
        s = test_to_status.get(t, "NOT_RUN")
        norm = str(s).upper()
        if norm in ("PASSED", "FAILED", "ERROR"):
            statuses[t] = norm
        elif norm == "SKIPPED":
            statuses[t] = "PASSED"
        else:
            statuses[t] = "NOT_RUN"
    return statuses


def run_tests(venv: Path, repo_dir: Path, test_cmd: str, directives: list[str],
              test_ids: list[str], instance: dict, log: Path, timeout: int,
              services: dict | None = None) -> dict[str, str]:
    if not test_ids:
        return {}
    extra = eval_env.session_env(venv)
    env = {**os.environ, **extra, "PATH": extra["PATH"] + ":" + os.environ.get("PATH", ""), **(services or {})}
    full_cmd = f"{test_cmd} " + " ".join(directives)
    log.write_text(f"# {full_cmd}\n")
    try:
        r = sh(["bash", "-c", full_cmd], cwd=repo_dir, env=env, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        log.write_text(log.read_text() + f"\n# TIMEOUT after {timeout}s\n")
        return {t: "TIMEOUT" for t in test_ids}
    out = (r.stdout or "") + (r.stderr or "")
    log.write_text(log.read_text() + out)
    return parse_test_output(out, instance, test_ids)


def main():
    args = parse_args()

    from datasets import load_dataset
    from swebench.harness.test_spec.python import get_test_directives
    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS

    ds = load_dataset(args.dataset, split=args.split)
    ds_by_id = {row["instance_id"]: row for row in ds}

    if args.gold:
        ids = args.instance_ids or (Path(__file__).resolve().parent / "scorecard_instances.txt").read_text().split()
        preds = [{"instance_id": i, "model_name_or_path": "gold", "model_patch": ds_by_id[i]["patch"]}
                 for i in ids if i in ds_by_id]
    else:
        preds = [json.loads(line) for line in Path(args.predictions).read_text().splitlines() if line.strip()]
        if args.instance_ids:
            preds = [p for p in preds if p["instance_id"] in args.instance_ids]

    workdir = Path(args.workdir); workdir.mkdir(parents=True, exist_ok=True)
    venvdir = Path(args.venvdir); venvdir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_path.parent / "score_logs"; log_dir.mkdir(exist_ok=True)

    existing = set()
    if args.skip_existing and out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                existing.add(json.loads(line)["instance_id"])
            except Exception:
                pass

    import atexit
    httpbin = eval_env.LocalHttpbin()
    atexit.register(httpbin.stop)

    mode = "a" if args.skip_existing else "w"
    with out_path.open(mode) as fp:
        for i, pred in enumerate(preds):
            iid = pred["instance_id"]
            if iid in existing:
                print(f"[{i+1}/{len(preds)}] {iid}  SKIP (scored)", flush=True)
                continue
            inst = ds_by_id.get(iid)
            if inst is None:
                print(f"[{i+1}/{len(preds)}] {iid}  MISSING from dataset", flush=True)
                continue

            print(f"[{i+1}/{len(preds)}] {iid}", flush=True)
            t0 = time.time()
            row = {"instance_id": iid, "rollout_seconds": pred.get("rollout_seconds")}

            try:
                # 1. Clone fresh
                try:
                    repo_dir = ensure_repo(inst["repo"], inst["base_commit"], workdir, iid)
                except subprocess.CalledProcessError as e:
                    print(f"  CLONE FAIL", flush=True)
                    row.update({"resolved": False, "error": "clone_fail"})
                    fp.write(json.dumps(row) + "\n"); fp.flush()
                    continue

                # 2. The spec's pre_install edits, before the patches: the Docker test bed
                # has them when a patch is applied, and a patch written on a checkout
                # that has them (run_rollouts.py commits them) is a diff against that state.
                spec = MAP_REPO_VERSION_TO_SPECS[inst["repo"]][inst["version"]]
                venv = eval_env.make_venv(venvdir, iid, eval_env.python_request(inst["repo"], spec))
                ilog = log_dir / f"{iid}.install.log"
                ilog.unlink(missing_ok=True)
                eval_env.pre_install(venv, repo_dir, spec, ilog)

                # 3. Apply test_patch (gold tests)
                tlog = log_dir / f"{iid}.test_patch.log"
                ok_t, msg_t = apply_patch(repo_dir, inst["test_patch"], "test")
                tlog.write_text(msg_t)
                if not ok_t:
                    print(f"  TEST PATCH FAIL", flush=True)
                    row.update({"resolved": False, "error": "test_patch_fail"})
                    fp.write(json.dumps(row) + "\n"); fp.flush()
                    continue

                # 4. Apply model_patch (strip test-file edits — SWE-bench
                # convention forbids the model from editing tests)
                mlog = log_dir / f"{iid}.model_patch.log"
                ok_m, msg_m = apply_patch(repo_dir, pred["model_patch"], "model",
                                          strip_tests=True)
                mlog.write_text(msg_m)
                if not ok_m:
                    print(f"  MODEL PATCH FAIL", flush=True)
                    row.update({"resolved": False, "patch_applied": False})
                    fp.write(json.dumps(row) + "\n"); fp.flush()
                    continue

                # 5. Install the pinned dependencies and the patched checkout (eval_env.py)
                env_ok, install_clean = install_patched(venv, repo_dir, spec, ilog)
                if not env_ok:
                    print(f"  INSTALL FAIL", flush=True)
                    row.update({"resolved": False, "error": "install_fail"})
                    fp.write(json.dumps(row) + "\n"); fp.flush()
                    continue
                if not install_clean:
                    print("  the install fails with the patch and builds without it: tests run on that build", flush=True)
                    row["patch_breaks_install"] = True

                # 6. Run tests using per-repo test_cmd
                test_cmd = spec["test_cmd"]
                # SWE-bench's specs use the legacy tox 3.x `--current-env`
                # flag (from the `tox-current-env` plugin). In tox 4.x that
                # plugin no longer redirects: tox falls back to creating
                # `.tox/py39/` which lacks pytest, so all tests fail with
                # "No module named pytest." Rewrite to tox 4.x's built-in
                # equivalent (`--runner current-env`) which honors the
                # ambient venv. Discovered 2026-05-18 on sphinx-10325
                # (P2P 0/5 → 5/5 after this fix).
                # Also inject `-rA` after the tox `--` separator so pytest
                # prints `PASSED test_name` per-test lines (the swebench
                # log parser expects this; default pytest dot-style is
                # unparseable).
                if "tox " in test_cmd and "--current-env" in test_cmd:
                    test_cmd = test_cmd.replace("--current-env", "--runner current-env")
                if "tox " in test_cmd and " -rA " not in test_cmd:
                    # Inject -rA after the tox-args / pytest-args separator
                    # (`--`). swebench specs typically end the test_cmd with
                    # the bare `--` (no trailing space) before directives
                    # get appended; both forms need handling.
                    if test_cmd.rstrip().endswith("--"):
                        test_cmd = test_cmd.rstrip() + " -rA"
                    elif " -- " in test_cmd:
                        test_cmd = test_cmd.replace(" -- ", " -- -rA ", 1)
                directives = get_test_directives(inst)
                f2p = json.loads(inst["FAIL_TO_PASS"]) if isinstance(inst["FAIL_TO_PASS"], str) else inst["FAIL_TO_PASS"]
                p2p = json.loads(inst["PASS_TO_PASS"]) if isinstance(inst["PASS_TO_PASS"], str) else inst["PASS_TO_PASS"]
                tlog = log_dir / f"{iid}.test.log"
                # A test suite that calls httpbin gets a local one (eval_env.LocalHttpbin).
                services = httpbin.env(inst["repo"])
                if services:
                    row["httpbin"] = "local"
                # Run all directives once; parse for both f2p and p2p
                statuses = run_tests(venv, repo_dir, test_cmd, directives, f2p + p2p, inst, tlog, args.timeout,
                                     services=services)
                f2p_status = {t: statuses.get(t, "NOT_RUN") for t in f2p}
                p2p_status = {t: statuses.get(t, "NOT_RUN") for t in p2p}

                f2p_pass = sum(1 for s in f2p_status.values() if s == "PASSED")
                p2p_pass = sum(1 for s in p2p_status.values() if s == "PASSED")
                f2p_ok = f2p_pass == len(f2p) and len(f2p) > 0
                p2p_ok = p2p_pass == len(p2p) if p2p else True

                # A pass-to-pass test can fail on this host with no patch at all (it needs
                # the network, or macOS differs from the Linux image the list was made on).
                # When such failures are all that stands between a patch and a resolve, take
                # the model patch back out and run the same tests: a test that does not pass
                # there either is not charged to the patch.
                host_failing = []
                if f2p_ok and not p2p_ok and not args.no_baseline:
                    failing = [t for t, st in p2p_status.items() if st != "PASSED"]
                    r = sh(["git", "apply", "-R", str(repo_dir / ".model.patch")], cwd=repo_dir)
                    if r.returncode == 0:
                        touched = re.findall(r"^diff --git a/\S+ b/(\S+)", (repo_dir / ".model.patch").read_text(), re.M)
                        if any(t.endswith(COMPILED_SUFFIXES) for t in touched):
                            eval_env.install_deps(venv, repo_dir, spec, ilog, pre=False)
                        base = run_tests(venv, repo_dir, test_cmd, directives, failing, inst,
                                         log_dir / f"{iid}.baseline.log", args.timeout, services=services)
                        host_failing = [t for t in failing if base.get(t) != "PASSED"]
                        p2p_ok = len(host_failing) == len(failing)
                resolved = bool(f2p_ok and p2p_ok)

                row.update({
                    "resolved": resolved,
                    "patch_applied": True,
                    "f2p_passed": f2p_pass, "f2p_total": len(f2p),
                    "p2p_passed": p2p_pass, "p2p_total": len(p2p),
                    "score_seconds": round(time.time() - t0, 1),
                })
                if host_failing:
                    row["p2p_host_failing"] = host_failing
                fp.write(json.dumps(row) + "\n"); fp.flush()
                tag = "✓" if resolved else "✗"
                note = f" ({len(host_failing)} fail without the patch too)" if host_failing else ""
                print(f"  {tag} resolved={resolved}  f2p={f2p_pass}/{len(f2p)}  p2p={p2p_pass}/{len(p2p)}{note}  ({row['score_seconds']}s)", flush=True)

            except Exception as e:
                import traceback
                print(f"  CRASH: {type(e).__name__}: {e}", flush=True)
                traceback.print_exc()
                row.update({"resolved": False, "error": f"{type(e).__name__}: {e}"})
                fp.write(json.dumps(row) + "\n"); fp.flush()
                continue

    # Summary
    results = [json.loads(line) for line in out_path.read_text().splitlines() if line.strip()]
    resolved = sum(1 for r in results if r.get("resolved"))
    print(f"\n=== {args.dataset} resolved={resolved}/{len(results)} ({100*resolved/max(1,len(results)):.1f}%) ===", flush=True)
    env_failures = sum(1 for r in results if r.get("error") in ("clone_fail", "install_fail"))
    if env_failures > args.max_env_failures:
        print(f"!!! {env_failures} environments failed to build (clone or install), more than the "
              f"{args.max_env_failures} allowed: the count above is not a score. Check the mirrors under "
              f"{args.workdir}/.mirrors, the venvs under {args.venvdir} and the install logs.", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
