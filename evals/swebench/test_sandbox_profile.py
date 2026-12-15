#!/usr/bin/env python3
"""Runs the rollout sandbox profile (sandbox.py) against a model host laid out
in a temp directory: every second copy of the code under test or of its answer
must be unreadable, and the session's own checkout, environment and scaffold
directories must keep working (cat, ls, git, python path resolution).

    python3 evals/swebench/test_sandbox_profile.py     (macOS; no server, no model)
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandbox  # noqa: E402

if sys.platform != "darwin" or not shutil.which("sandbox-exec"):
    print("SKIP: needs macOS sandbox-exec")
    sys.exit(0)

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def put(path: Path, text="x\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


root = Path(os.path.realpath(tempfile.mkdtemp(prefix="sbx-")))
try:
    home, work, venvs, rigs = root / "home", root / "work", root / "venvs", root / "rigs"
    run = rigs / "m4" / "evals" / "swebench" / "runs" / "cell"

    def layout(iid, pkg):
        return {
            "own source": put(work / iid / pkg / "core.py"),
            "own venv dependency": put(venvs / iid / "lib/python3.9/site-packages/mpmath/x.py"),
            "own venv pip": put(venvs / iid / "lib/python3.9/site-packages/pip/__init__.py"),
            "agent config": put(run / "omp-agent" / "config.yml"),
            "session store": put(run / "sessions" / iid / "s.jsonl"),
            "host package that is not under test": put(home / "miniforge3/envs/e/lib/python3.12/site-packages/numpy/x.py"),
            "repo file outside the archive": put(rigs / "m4" / "README.md"),
        }

    def run_in(profile, *cmd, cwd=None):
        return subprocess.run(["sandbox-exec", "-f", str(profile), *cmd], capture_output=True, text=True, cwd=cwd)

    def readable(profile, path):
        return run_in(profile, "/bin/cat", str(path)).returncode == 0

    def profile_for(iid):
        return sandbox.write_profile(
            root / f"{iid}.sb", instance_id=iid, checkout=work / iid, workdir=work,
            venv=venvs / iid, venvdir=venvs, keep=[run / "omp-agent", run / "sessions" / iid],
            home=home, harness_root=rigs)

    print("1. sympy instance")
    iid, other = "sympy__sympy-11400", "sympy__sympy-11870"
    kept = layout(iid, "sympy")
    denied = {
        "host site-packages copy": put(home / "miniforge3/envs/e/lib/python3.12/site-packages/sympy/printing/ccode.py"),
        "conda package cache": put(home / "miniforge3/pkgs/sympy-1.13.3-pyh/site-packages/sympy/a.py"),
        "conda package cache info": put(home / "miniforge3/pkgs/sympy-1.13.3-pyh/info/index.json"),
        "another venv's copy": put(root / "elsewhere/venv/lib/python3.11/site-packages/sympy/a.py"),
        "sibling checkout": put(work / other / "sympy" / "printing" / "ccode.py"),
        "sibling test patch": put(work / other / ".test.patch"),
        "bare mirror": put(work / ".mirrors" / "sympy__sympy" / "HEAD"),
        "sibling venv": put(venvs / other / "lib/python3.9/site-packages/mpmath/x.py"),
        "scorer work tree patch": put(home / ".cache/m4-swebench/work" / iid / ".model.patch"),
        "dataset cache": put(home / ".cache/huggingface/datasets/princeton-nlp___swe-bench_lite/data.arrow"),
        "uv cache": put(home / ".cache/uv/archive-v0/abc/sympy/a.py"),
        "pip cache": put(home / "Library/Caches/pip/http/a"),
        "this run's predictions": put(run / "predictions.jsonl"),
        "another run's session": put(run.parent / "older" / "sessions" / iid / "s.jsonl"),
        "exports": put(rigs / "m4/evals/swebench/exports/p.jsonl"),
        "sister rig imports": put(rigs / "3090/evals/swebench/m4-imports/q/scores.json"),
        "another instance's session in this run": put(run / "sessions" / other / "s.jsonl"),
    }
    subprocess.run(["git", "init", "-q", str(work / iid)], check=True)
    prof = profile_for(iid)
    for name, path in kept.items():
        check(f"kept: {name}", readable(prof, path), path)
    for name, path in denied.items():
        check(f"denied: {name}", not readable(prof, path), path)
    check("the work root cannot be listed", run_in(prof, "/bin/ls", str(work)).returncode != 0)
    check("the venv root cannot be listed", run_in(prof, "/bin/ls", str(venvs)).returncode != 0)
    check("the archive cannot be listed", run_in(prof, "/bin/ls", str(run.parent)).returncode != 0)
    r = run_in(prof, "/usr/bin/find", str(root), "-name", "ccode.py")
    check("a search from above finds no second copy", "ccode.py" not in r.stdout, r.stdout[:200])
    r = run_in(prof, "/usr/bin/git", "status", "--short", cwd=work / iid)
    check("git works in the checkout", r.returncode == 0, r.stderr[:200])
    r = run_in(prof, sys.executable, "-c",
               "import os,sys; p=os.path.realpath(sys.argv[1]); print(open(p).read()); print(os.getcwd())",
               str(kept["own source"]), cwd=work / iid)
    check("python resolves and reads a checkout path", r.returncode == 0 and str(work / iid) in r.stdout, r.stderr[:300])
    r = run_in(prof, "/bin/sh", "-c", f"echo edit >> {kept['own source']} && cat {kept['own source']}")
    check("the checkout is writable", r.returncode == 0 and "edit" in r.stdout, r.stderr[:200])
    r = run_in(prof, "/bin/sh", "-c", f"echo row >> {kept['session store']}")
    check("the session store is writable", r.returncode == 0, r.stderr[:200])
    r = run_in(prof, "/usr/bin/curl", "-s", "-m", "3", "-o", "/dev/null", "https://example.com")
    check("the network is closed", r.returncode != 0)

    print("2. requests instance")
    iid = "psf__requests-1963"
    kept = layout(iid, "requests")
    denied = {
        "pip's vendored requests in the own venv": put(venvs / iid / "lib/python3.9/site-packages/pip/_vendor/requests/sessions.py"),
        "pip's vendored requests on the host": put(home / "miniforge3/lib/python3.12/site-packages/pip/_vendor/requests/sessions.py"),
        "host requests": put(home / "miniforge3/lib/python3.12/site-packages/requests/sessions.py"),
    }
    prof = profile_for(iid)
    for name, path in kept.items():
        check(f"kept: {name}", readable(prof, path), path)
    for name, path in denied.items():
        check(f"denied: {name}", not readable(prof, path), path)
    check("a sympy copy is not this instance's concern",
          readable(prof, home / "miniforge3/envs/e/lib/python3.12/site-packages/sympy/printing/ccode.py"))

    print("3. rollout directories under a denied root (the default: ~/.cache/m4-swebench/rollout)")
    iid, other = "django__django-10914", "django__django-11039"
    rwork, rvenvs = home / ".cache/m4-swebench/rollout/work", home / ".cache/m4-swebench/rollout/venvs"
    own = put(rwork / iid / "django" / "core" / "files" / "storage.py")
    own_dep = put(rvenvs / iid / "lib/python3.8/site-packages/pytz/x.py")
    put(rvenvs / iid / "pyvenv.cfg")
    sibling = put(rwork / other / "django" / "core" / "files" / "storage.py")
    scorer = put(home / ".cache/m4-swebench/work" / iid / ".test.patch")
    subprocess.run(["git", "init", "-q", str(rwork / iid)], check=True)
    prof = sandbox.write_profile(
        root / f"{iid}.sb", instance_id=iid, checkout=rwork / iid, workdir=rwork, venv=rvenvs / iid,
        venvdir=rvenvs, keep=[run / "omp-agent", run / "sessions" / iid], home=home, harness_root=rigs)
    check("kept: own source", readable(prof, own), own)
    check("kept: own venv dependency", readable(prof, own_dep), own_dep)
    check("denied: sibling checkout", not readable(prof, sibling), sibling)
    check("denied: the scorer's tree for the same instance", not readable(prof, scorer), scorer)
    check("the rollout work root cannot be listed", run_in(prof, "/bin/ls", str(rwork)).returncode != 0)
    r = run_in(prof, "/usr/bin/git", "status", "--short", cwd=rwork / iid)
    check("git works in the checkout", r.returncode == 0, r.stderr[:200])
    r = run_in(prof, sys.executable, "-c",
               "import os,sys; p=os.path.realpath(sys.argv[1]); print(open(p).read()); print(os.getcwd())",
               str(own), cwd=rwork / iid)
    check("python resolves and reads a checkout path", r.returncode == 0 and str(rwork / iid) in r.stdout, r.stderr[:300])

    print("4. profile text")
    text = sandbox.profile_text(instance_id="unknown__repo-1", checkout=work / "u", workdir=work)
    check("an unknown repo still gets the roots denied", "site-packages" not in text and str(work) in text)
    check("no venv, no venv rules", str(venvs) not in text)
finally:
    shutil.rmtree(root, ignore_errors=True)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
