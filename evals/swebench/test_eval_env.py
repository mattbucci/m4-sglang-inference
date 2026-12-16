#!/usr/bin/env python3
"""Per-instance environments (eval_env.py), no server and no network.

  - a venv the periodic /tmp cleaner has damaged (pyvenv.cfg gone, bin/python
    left) is not used, and nothing is installed through it: such a venv runs as
    the base interpreter, and installs through it landed in the user's
    site-packages
  - a venv built on a host interpreter (Xcode's Python) is rebuilt on a managed one
  - spec commands written for GNU sed run on BSD sed
  - a Python 3.6 spec with pinned packages asks for a real 3.6
  - what the setup changed in the checkout is committed or ignored, so the
    captured patch holds the session's changes only, including a session that
    commits its own work, and without the binary files it generated
  - the sealed checkout carries the tags on the base commit's own history and
    none after it, so a package versioned from `git describe` installs under
    its real version
  - a checkout with no pyproject.toml is installed as a path entry, and the
    requests test suite is pointed at an httpbin on this host

    python3 evals/swebench/test_eval_env.py
"""
import os
import subprocess
import shutil
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_env  # noqa: E402

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


root = Path(tempfile.mkdtemp(prefix="evalenv-"))
try:
    venv = root / "venvs" / "inst"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    check("no pyvenv.cfg: not a venv", not eval_env.venv_ok(venv))
    log = root / "env.log"
    repo = root / "repo"
    repo.mkdir()
    marker = repo / "ran"
    spec = {"install": f"touch {marker}", "pre_install": [f"touch {marker}"], "pip_packages": []}
    check("no pyvenv.cfg: install_deps refuses", eval_env.install_deps(venv, repo, spec, log) is False)
    check("no pyvenv.cfg: no install command ran", not marker.exists())
    check("the log says why", "not a virtual environment" in log.read_text(), log.read_text()[:120])
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    check("with pyvenv.cfg and bin/python: a venv", eval_env.venv_ok(venv))
    (venv / "bin" / "python").unlink()
    check("no bin/python: not a venv", not eval_env.venv_ok(venv))

    calls = []
    real_sh = eval_env.sh
    managed = root / "uv-python"
    (managed / "cpython-3.9" / "bin").mkdir(parents=True)

    def fake_sh(cmd, **kw):
        calls.append(cmd)
        if cmd[:2] == ["uv", "venv"]:
            target = Path(cmd[-1])
            (target / "bin").mkdir(parents=True, exist_ok=True)
            (target / "bin" / "python").symlink_to(sys.executable)
            (target / "pyvenv.cfg").write_text(f"home = {managed}/cpython-3.9/bin\n")
        return types.SimpleNamespace(stdout=str(managed) + "\n", stderr="", returncode=0)

    eval_env.sh = fake_sh
    try:
        damaged = root / "venvs" / "damaged"
        (damaged / "bin").mkdir(parents=True)
        (damaged / "bin" / "python").symlink_to(sys.executable)
        (damaged / "lib").mkdir()
        out = eval_env.make_venv(root / "venvs", "damaged", "3.9")
        made = [c for c in calls if c[:2] == ["uv", "venv"]]
        check("a damaged venv is rebuilt", made and eval_env.venv_ok(out) and not (out / "lib").exists(), calls)
        check("on a managed interpreter", made and "--managed-python" in made[0], made)
        calls.clear()
        eval_env.make_venv(root / "venvs", "damaged", "3.9")
        check("a sound venv is reused", not [c for c in calls if c[:2] == ["uv", "venv"]], calls)
        (out / "pyvenv.cfg").write_text("home = /Applications/Xcode.app/Contents/Developer/usr/bin\n")
        calls.clear()
        eval_env.make_venv(root / "venvs", "damaged", "3.9")
        check("a venv on a host interpreter is rebuilt", [c for c in calls if c[:2] == ["uv", "venv"]], calls)

        conda_env = root / "venvs" / "py36"
        (conda_env / "bin").mkdir(parents=True)
        (conda_env / "conda-meta").mkdir()
        (conda_env / "bin" / "python").symlink_to(sys.executable)
        check("a conda environment counts as one", eval_env.venv_ok(conda_env) and eval_env.venv_managed(conda_env))
        calls.clear()
        eval_env.make_venv(root / "venvs", "py36", eval_env.PY36_X86)
        check("and is reused for a 3.6 request", not calls, calls)
        check("pip is not told to require a virtualenv there",
              "PIP_REQUIRE_VIRTUALENV" not in eval_env._env(conda_env) and "PIP_REQUIRE_VIRTUALENV" in eval_env._env(out))
    finally:
        eval_env.sh = real_sh

    print("spec commands and requests")
    hc = eval_env.host_command
    if sys.platform == "darwin":
        check("sed -i gets an empty suffix", hc("sed -i 's/a/b/' f") == "sed -i '' 's/a/b/' f", hc("sed -i 's/a/b/' f"))
        check("once", hc("sed -i '' 's/a/b/' f") == "sed -i '' 's/a/b/' f")
        check("an attached suffix is left alone", hc("sed -i.bak s/a/b/ f") == "sed -i.bak s/a/b/ f")
        check("inside a longer command", hc('grep -q x f || sed -i "s/a/b/" f') == 'grep -q x f || sed -i \'\' "s/a/b/" f')
    pinned = {"python": "3.6", "pip_packages": ["numpy==1.16.0"]}
    want = eval_env.PY36_X86 if sys.platform == "darwin" and eval_env._conda() else "3.8"
    check("a pinned 3.6 spec asks for a real 3.6", eval_env.python_request("astropy/astropy", pinned) == want)
    check("an unpinned 3.6 spec runs on 3.8", eval_env.python_request("django/django", {"python": "3.6"}) == "3.8")
    check("any other version as written", eval_env.python_request("x/y", {"python": "3.9"}) == "3.9")
    cfg_env = root / "venvs" / "mpl"
    cfg_env.mkdir(parents=True)
    check("no MPLSETUPCFG without the file", "MPLSETUPCFG" not in eval_env.session_env(cfg_env))
    (cfg_env / eval_env.MPL_SETUP_CFG).write_text("[libs]\nsystem_freetype = true\n")
    check("MPLSETUPCFG names the file", eval_env.session_env(cfg_env).get("MPLSETUPCFG") == str(cfg_env / eval_env.MPL_SETUP_CFG))

    print("setup commit and patch capture")
    import run_rollouts  # noqa: E402

    def git(*args, cwd):
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout

    work = root / "checkout"
    work.mkdir()
    git("init", "-q", cwd=work)
    git("config", "user.email", "eval@local", cwd=work)
    git("config", "user.name", "eval", cwd=work)
    (work / "pyproject.toml").write_text('requires = ["setuptools",\n')
    (work / "pkg.py").write_text("x = 1\n")
    (work / ".gitignore").write_text("*.so\n")
    git("add", "-A", cwd=work)
    git("commit", "-q", "-m", "base", cwd=work)
    # the setup: pre_install edits a tracked file, the build leaves files behind
    (work / "pyproject.toml").write_text('requires = ["setuptools==68.0.0",\n')
    (work / "build").mkdir()
    (work / "build" / "lib.o").write_text("o")
    (work / "gen [1].c").write_text("c")
    (work / "ext.so").write_text("so")
    done = eval_env.commit_setup(work)
    check("the tracked edit is committed", done["committed"] == ["pyproject.toml"], done)
    check("what the build left is ignored", sorted(done["ignored"]) == ["build/", "gen [1].c"], done)
    check("the tree is clean at session start", git("status", "--porcelain", cwd=work) == "", git("status", "--porcelain", cwd=work))
    check("under the setup commit", eval_env.SETUP_COMMIT in git("log", "-1", "--format=%s", cwd=work))
    start = run_rollouts.head_commit(work)
    # the session: an edit it commits, an edit it leaves, a new file, a rebuilt artifact
    (work / "pkg.py").write_text("x = 2\n")
    git("commit", "-q", "-am", "wip", cwd=work)
    (work / "pkg.py").write_text("x = 3\n")
    (work / "new.py").write_text("y = 1\n")
    (work / "build" / "lib.o").write_text("o2")
    (work / ".doctrees").mkdir()
    (work / ".doctrees" / "environment.pickle").write_bytes(bytes(range(256)) * 4)
    (work / "odd [name].bin").write_bytes(b"\x00\x01\x02" * 50)
    patch, binary = run_rollouts.capture_diff(work, start)
    check("the patch holds committed and uncommitted work", "+x = 3" in patch and "-x = 1" in patch, patch)
    check("and the new file", "new.py" in patch)
    check("not the setup's edit", "setuptools" not in patch, patch)
    check("not the build's files", "lib.o" not in patch and "gen [1].c" not in patch, patch)
    check("binary files are left out and named", sorted(binary) == [".doctrees/environment.pickle", "odd [name].bin"]
          and "Binary files" not in patch and "pickle" not in patch, (binary, patch[-300:]))
    applied = root / "applied"
    git("clone", "-q", str(work), str(applied), cwd=root)
    git("checkout", "-q", start, cwd=applied)
    (applied / "p.diff").write_text(patch)
    r = subprocess.run(["git", "apply", "--check", "p.diff"], cwd=applied, capture_output=True, text=True)
    check("the patch applies to the starting commit", r.returncode == 0, r.stderr[:200])
    clean = root / "clean"
    clean.mkdir()
    git("init", "-q", cwd=clean)
    git("config", "user.email", "eval@local", cwd=clean)
    git("config", "user.name", "eval", cwd=clean)
    (clean / "a.py").write_text("a\n")
    git("add", "-A", cwd=clean)
    git("commit", "-q", "-m", "base", cwd=clean)
    done = eval_env.commit_setup(clean)
    check("a setup that changed nothing adds no commit",
          done == {"committed": [], "ignored": []} and git("rev-list", "--count", "HEAD", cwd=clean).strip() == "1", done)

    print("6. a patch that breaks the install (score_local.py)")
    import score_local  # noqa: E402
    broke = root / "broke"
    broke.mkdir()
    git("init", "-q", cwd=broke)
    git("config", "user.email", "eval@local", cwd=broke)
    git("config", "user.name", "eval", cwd=broke)
    (broke / "setup.py").write_text("from setuptools import setup\nsetup()\n")
    (broke / "mod.py").write_text("x = 1\n")
    git("add", "-A", cwd=broke)
    git("commit", "-q", "-m", "base", cwd=broke)
    (broke / "setup.py").unlink()
    (broke / "mod.py").write_text("x = 2\n")
    (broke / ".model.patch").write_text(git("diff", cwd=broke))
    real_install, seen = eval_env.install_deps, []

    def install_needs_setup_py(venv, repo_dir, spec, log_path, pre=True):
        seen.append((repo_dir / "setup.py").exists())
        return seen[-1]

    try:
        ilog = root / "broke.install.log"
        ilog.write_text("")
        eval_env.install_deps = install_needs_setup_py
        got = score_local.install_patched(root / "venvs" / "x", broke, {}, ilog)
        check("the environment counts as built, the install as not clean", got == (True, False), got)
        check("it was built without the patch and tried again with it", seen == [False, True, False], seen)
        check("the patch is back in for the tests",
              not (broke / "setup.py").exists() and (broke / "mod.py").read_text() == "x = 2\n")
        check("the log says which install is which", "without it" in ilog.read_text(), ilog.read_text())
        seen.clear()
        eval_env.install_deps = lambda *a, **k: seen.append(1) or True
        got = score_local.install_patched(root / "venvs" / "x", broke, {}, ilog)
        check("a clean install is one install", got == (True, True) and len(seen) == 1, (got, seen))
        eval_env.install_deps = lambda *a, **k: False
        got = score_local.install_patched(root / "venvs" / "x", broke, {}, ilog)
        check("an install that fails without the patch too is an environment failure", got == (False, False), got)
        check("and the patch is still in", not (broke / "setup.py").exists())
    finally:
        eval_env.install_deps = real_install

    print("7. the sealed checkout keeps the tags on its own history (run_rollouts.py)")
    import run_rollouts  # noqa: E402
    src = root / "upstream"
    src.mkdir()
    git("init", "-q", cwd=src)
    git("config", "user.email", "eval@local", cwd=src)
    git("config", "user.name", "eval", cwd=src)

    def commit(text):
        (src / "mod.py").write_text(text)
        git("add", "-A", cwd=src)
        git("commit", "-q", "-m", text.strip(), cwd=src)
        return git("rev-parse", "HEAD", cwd=src).strip()

    commit("x = 1\n")
    git("tag", "-a", "1.0", "-m", "release 1.0", cwd=src)
    commit("x = 2\n")
    git("tag", "1.1.dev", cwd=src)
    base = commit("x = 3\n")
    fix = commit("x = 4  # the fix\n")
    git("tag", "-a", "2.0", "-m", "release 2.0, with the fix", cwd=src)
    work = root / "rollout"
    mirror = work / ".mirrors" / "up__stream"
    mirror.parent.mkdir(parents=True)
    git("clone", "-q", "--bare", str(src), str(mirror), cwd=root)
    sealed = run_rollouts.ensure_repo("up/stream", base, work, "up__stream-1")
    tags = git("tag", cwd=sealed).split()
    check("tags on the base commit's history are there", tags == ["1.0", "1.1.dev"], tags)
    check("the tag past the base commit is not", "2.0" not in tags)
    described = git("describe", "--tags", "--long", cwd=sealed).strip()
    check("git describe gives the distance from the last tag", described == f"1.1.dev-1-g{base[:7]}", described)
    check("the commit of the fix is not in the object store",
          subprocess.run(["git", "cat-file", "-e", fix], cwd=sealed, capture_output=True).returncode != 0)
    check("no tag object came along (a tag message could be written after the base commit)",
          git("for-each-ref", "--format=%(objecttype)", "refs/tags", cwd=sealed).split() == ["commit", "commit"])
    check("every ref still leads to the base commit or before it",
          git("rev-list", "--count", "--all", cwd=sealed) == git("rev-list", "--count", "HEAD", cwd=sealed))

    print("8. the install command's environment, and the local httpbin (eval_env.py)")
    plain = root / "venvs" / "plain"
    (plain / "bin").mkdir(parents=True)
    (plain / "pyvenv.cfg").write_text("home = /usr/bin\n")
    legacy = root / "legacy"
    legacy.mkdir()
    (legacy / "setup.py").write_text("from setuptools import setup\nsetup()\n")
    check("no pyproject.toml: the checkout is installed as a path entry, as `setup.py develop` did",
          eval_env.install_env(plain, legacy).get("PIP_CONFIG_SETTINGS") == "editable_mode=compat")
    (legacy / "pyproject.toml").write_text("[build-system]\nrequires = ['setuptools']\n")
    check("with a pyproject.toml the install is left as the project builds it",
          "PIP_CONFIG_SETTINGS" not in eval_env.install_env(plain, legacy))
    (legacy / "pyproject.toml").unlink()
    conda_env = root / "venvs" / "conda36"
    (conda_env / "conda-meta").mkdir(parents=True)
    check("a conda environment's own pip still runs `setup.py develop`: nothing to set",
          "PIP_CONFIG_SETTINGS" not in eval_env.install_env(conda_env, legacy))

    started = []

    class Bin(eval_env.LocalHttpbin):
        def start(self):
            started.append(1)
            self.url = "http://127.0.0.1:1/"
            return True

    hb = Bin(root / "httpbin")
    check("a repository that does not call httpbin gets nothing, and none is started",
          hb.env("django/django") == {} and not started)
    check("requests gets HTTPBIN_URL", hb.env("psf/requests") == {"HTTPBIN_URL": "http://127.0.0.1:1/"})
    hb.env("psf/requests")
    check("one server for the run", len(started) == 1, started)

    class NoBin(eval_env.LocalHttpbin):
        def start(self):
            started.append(2)
            return False

    nb = NoBin(root / "httpbin")
    check("a host that cannot start one goes on without", nb.env("psf/requests") == {} and nb.env("psf/requests") == {})
    check("and does not try again for every instance", started.count(2) == 1, started)
finally:
    shutil.rmtree(root, ignore_errors=True)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
