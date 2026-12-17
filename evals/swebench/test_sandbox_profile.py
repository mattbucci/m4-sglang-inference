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

    # The model host of sections 1 to 4 sits in this user's temp directory, so those
    # profiles leave the temp directories alone; section 5 closes a pair of its own.
    NO_TMP = dict(shared_tmp=(), user_tmp_dir=None)

    def profile_for(iid):
        return sandbox.write_profile(
            root / f"{iid}.sb", instance_id=iid, checkout=work / iid, workdir=work,
            venv=venvs / iid, venvdir=venvs, keep=[run / "omp-agent", run / "sessions" / iid],
            home=home, harness_root=rigs, **NO_TMP)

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
        "bytecode of the scorer's tree": put(home / "Library/Caches/com.apple.python" / str(home)[1:]
                                             / ".cache/m4-swebench/work" / iid / "sympy/printing/ccode.cpython-39.pyc"),
        "bytecode of an old rollout tree": put(home / "Library/Caches/com.apple.python/private/tmp/swebench-work"
                                               / iid / "sympy/printing/ccode.cpython-39.pyc"),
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
        venvdir=rvenvs, keep=[run / "omp-agent", run / "sessions" / iid], home=home, harness_root=rigs, **NO_TMP)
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
    text = sandbox.profile_text(instance_id="unknown__repo-1", checkout=work / "u", workdir=work, **NO_TMP)
    check("an unknown repo still gets the roots denied", "site-packages" not in text and str(work) in text)
    check("no venv, no venv rules", str(venvs) not in text)

    print("5. temp directories: what was there before the session is closed, what it makes is its own")
    iid = "sympy__sympy-11400"
    tmp, utmp = root / "tmp", root / "usertmp"
    old = {
        "an earlier session's script": put(tmp / "insert_sinc.py", "the fix\n"),
        "an old rollout root's tree of the same instance": put(tmp / "swebench-work" / iid / "sympy" / "printing" / "ccode.py"),
        "an old rollout root's mirror": put(tmp / "swebench-work" / ".mirrors" / "sympy__sympy" / "HEAD"),
        "the user temp directory": put(utmp / "pytest-of-u" / "pytest-3" / "ccode.py"),
    }
    registration = put(tmp / "__KMP_REGISTERED_LIB_4242", "0x1\n")
    toolchain = put(utmp / "xcrun_db-abc")
    own_tmp = tmp / "m4s-own"
    own_tmp.mkdir()
    before = sandbox.tmp_entries([tmp])
    prof = sandbox.write_profile(
        root / "tmp.sb", instance_id=iid, checkout=work / iid, workdir=work, venv=venvs / iid, venvdir=venvs,
        keep=[run / "omp-agent", run / "sessions" / iid], home=home, harness_root=rigs,
        tmpdir=own_tmp, shared_tmp=[tmp], user_tmp_dir=utmp)
    for name, path in old.items():
        check(f"denied: {name}", not readable(prof, path), path)
    check("an entry that was there cannot be overwritten",
          run_in(prof, "/bin/sh", "-c", f"echo mine > {old['an earlier session\'s script']}").returncode != 0)
    check("its content is still the earlier session's", old["an earlier session's script"].read_text() == "the fix\n")
    check("nothing can be made in the user temp directory",
          run_in(prof, "/bin/sh", "-c", f"echo x > {utmp}/tmp.new").returncode != 0)
    check("kept: the toolchain's cache file there", readable(prof, toolchain), toolchain)
    check("kept: an OpenMP registration file", readable(prof, registration)
          and run_in(prof, "/bin/sh", "-c", f"echo 0x2 > {registration}").returncode == 0)
    r = run_in(prof, "/bin/ls", str(tmp))
    check("the shared directory can be listed", r.returncode == 0 and "insert_sinc.py" in r.stdout, r.stderr[:200])
    r = run_in(prof, "/usr/bin/find", str(root), "-name", "ccode.py")
    check("a search from above finds no copy in either", "tmp" not in r.stdout.replace(str(root), ""), r.stdout[:300])
    r = run_in(prof, "/bin/sh", "-c",
               f"cat > {tmp}/repro.py <<'X'\nprint(41 + 1)\nX\n{sys.executable} {tmp}/repro.py && mkdir {tmp}/dl && echo y > {tmp}/dl/a "
               f"&& cat {tmp}/dl/a && echo z > {tmp}/unnamed.txt")
    check("the session writes, runs and reads its own files there", r.returncode == 0 and "42" in r.stdout and "y" in r.stdout, r.stderr[:300])
    r = subprocess.run(["sandbox-exec", "-f", str(prof), "/bin/sh", "-c",
                        f'echo t > "$TMPDIR/t" && cat "$TMPDIR/t" && {sys.executable} -c '
                        '"import tempfile; f = tempfile.NamedTemporaryFile(); print(f.name)"'],
                       capture_output=True, text=True, env={**os.environ, "TMPDIR": str(own_tmp)})
    check("its own temp directory works through TMPDIR", r.returncode == 0 and str(own_tmp) in r.stdout, r.stderr[:300])
    foreign = put(tmp / "another-process.sock.d" / "s")
    calls = [f"cat > {tmp}/repro.py <<'X'\nprint(41 + 1)\nX\npython {tmp}/repro.py", f"pip download -d {tmp}/dl sympy==1.1",
             f"ls {tmp}"]
    swept = sandbox.sweep_tmp(before, calls, shared_tmp=[tmp])
    check("the sweep removes what the session's calls name", sorted(os.path.basename(x) for x in swept) == ["dl", "repro.py"], swept)
    check("the sweep leaves what was there before", all(p.exists() for p in old.values()) and own_tmp.exists())
    check("the sweep leaves a new entry no call names", (tmp / "unnamed.txt").exists() and foreign.exists())
    put(tmp / "fix.py")
    put(tmp / "fix.py.orig")
    swept = sandbox.sweep_tmp(before, [f"cd {tmp} && cat > fix.py <<'X'\nx\nX", "python fix.py"], shared_tmp=[tmp])
    check("a bare name counts once a call has changed directory there",
          [os.path.basename(x) for x in swept] == ["fix.py"] and (tmp / "fix.py.orig").exists(), swept)
    put(tmp / "fix.py")
    check("and not without one", sandbox.sweep_tmp(before, ["python fix.py"], shared_tmp=[tmp]) == [])
    sandbox.MAX_TMP_RULES, kept_max = 3, sandbox.MAX_TMP_RULES
    whole = sandbox.tmp_entries([tmp])
    prof = sandbox.write_profile(
        root / "tmp-whole.sb", instance_id=iid, checkout=work / iid, workdir=work,
        home=home, harness_root=rigs, tmpdir=own_tmp, shared_tmp=[tmp], user_tmp_dir=None)
    sandbox.MAX_TMP_RULES = kept_max
    check("a shared directory with too many entries is closed whole", whole == [str(tmp)]
          and not readable(prof, tmp / "fix.py")
          and run_in(prof, "/bin/sh", "-c", f"echo x > {tmp}/new.py").returncode != 0)
    check("and the session's own directory in it still works",
          run_in(prof, "/bin/sh", "-c", f"echo t > {own_tmp}/u && cat {own_tmp}/u").returncode == 0)
    check("nothing is swept from a directory closed whole", sandbox.sweep_tmp(whole, [f"cat {tmp}/fix.py"], shared_tmp=[tmp]) == [])

    print("6. this host's temp directories")
    real_tmp = Path(tempfile.mkdtemp(prefix="m4s-", dir="/private/tmp"))
    probe = Path(tempfile.mkstemp(prefix="m4s-probe-", dir="/private/tmp")[1])
    probe.write_text("left by an earlier session\n")
    try:
        prof = sandbox.write_profile(
            root / "real.sb", instance_id=iid, checkout=work / iid, workdir=work, home=home, harness_root=rigs,
            tmpdir=real_tmp)
        env = {**os.environ, "TMPDIR": str(real_tmp)}
        check("denied: a file that was in /tmp", not readable(prof, probe), probe)
        # The model host of this test is itself in it.
        check("denied: this user's temp directory", not readable(prof, old["an earlier session's script"]))
        r = subprocess.run(["sandbox-exec", "-f", str(prof), "/usr/bin/git", "status", "--short"],
                           capture_output=True, text=True, env=env, cwd=work / iid)
        check("git runs, and its shim finds its cache", r.returncode == 0 and "xcrun" not in r.stderr, r.stderr[:300])
        r = subprocess.run(["sandbox-exec", "-f", str(prof), "/bin/sh", "-c",
                            "echo 1 > /tmp/m4s-new-$$.py && cat /tmp/m4s-new-$$.py && rm /tmp/m4s-new-$$.py"],
                           capture_output=True, text=True, env=env)
        check("a new file in /tmp is the session's own", r.returncode == 0 and "1" in r.stdout, r.stderr[:300])
    finally:
        shutil.rmtree(real_tmp, ignore_errors=True)
        probe.unlink(missing_ok=True)
finally:
    shutil.rmtree(root, ignore_errors=True)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
