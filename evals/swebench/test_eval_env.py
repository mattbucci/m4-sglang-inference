#!/usr/bin/env python3
"""Per-instance environments (eval_env.py), no server and no network: a venv the
periodic /tmp cleaner has damaged (pyvenv.cfg gone, bin/python left) is not used,
and nothing is installed through it. Such a venv runs as the base interpreter,
and installs through it landed in the user's site-packages.

    python3 evals/swebench/test_eval_env.py
"""
import shutil
import sys
import tempfile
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

    def fake_sh(cmd, **kw):
        calls.append(cmd)
        if cmd[:2] == ["uv", "venv"]:
            target = Path(cmd[-1])
            (target / "bin").mkdir(parents=True, exist_ok=True)
            (target / "bin" / "python").symlink_to(sys.executable)
            (target / "pyvenv.cfg").write_text("home = /usr/bin\n")
        return None

    eval_env.sh = fake_sh
    try:
        damaged = root / "venvs" / "damaged"
        (damaged / "bin").mkdir(parents=True)
        (damaged / "bin" / "python").symlink_to(sys.executable)
        (damaged / "lib").mkdir()
        out = eval_env.make_venv(root / "venvs", "damaged", "3.9")
        check("a damaged venv is rebuilt", calls and calls[0][:2] == ["uv", "venv"] and eval_env.venv_ok(out)
              and not (out / "lib").exists(), calls)
        calls.clear()
        eval_env.make_venv(root / "venvs", "damaged", "3.9")
        check("a sound venv is reused", not calls, calls)
    finally:
        eval_env.sh = real_sh
finally:
    shutil.rmtree(root, ignore_errors=True)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
