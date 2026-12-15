"""Per-instance environments for the SWE-bench rollout and the local scorer.

`run_rollouts.py` builds one before a session, so the model can run the tests
while it works; `score_local.py` builds one to run the gold tests. Both take
the instance's entry in swebench's MAP_REPO_VERSION_TO_SPECS: a Python
version, `pre_install` shell commands, pinned `pip_packages` and an `install`
command.

The specs are written for the Docker harness (Linux, GNU userland). On this
host:
  - `uv venv --managed-python --python X` supplies the interpreter and
    `uv pip` the pinned packages; system commands (`apt-get`, `locale-gen`)
    are skipped.
  - a Python 3.6 spec with pinned packages (astropy 1.3, scikit-learn 0.20 to
    0.22) gets a real Python 3.6: an x86_64 conda environment that runs under
    Rosetta. uv has no 3.6, there is no arm64 build of it, and the pins
    (numpy 1.16, cython 0.27, scipy 1.5) have no wheel for anything newer.
    Unpinned 3.6 specs (django 3.0 to 3.2) run on an arm64 Python 3.8.
  - a `sed -i 's/../../' file` runs as `sed -i '' ...`: BSD sed takes the
    backup suffix as a separate argument, and without this every such command
    fails. They pin a build requirement (astropy: setuptools) or a dependency
    (sphinx), so the install after them fails or builds against other versions.
  - `commit_setup` makes the result the session's starting point, as the
    Docker image does: what `pre_install` changed is committed and what the
    build left behind is ignored, so neither reaches the captured patch.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SETUP_COMMIT = "SWE-bench environment setup"


def sh(cmd, cwd=None, env=None, timeout=None, check=False, capture=True):
    return subprocess.run(
        cmd, cwd=cwd, env=env, timeout=timeout, check=check,
        capture_output=capture, text=True,
    )


# The make_venv request for a real Python 3.6 (see python_request).
PY36_X86 = "3.6-x86_64"


def is_conda_env(venv: Path) -> bool:
    return (venv / "conda-meta").is_dir()


def venv_ok(venv: Path) -> bool:
    """An environment that is still one. A periodic cleaner that removes old
    files (macOS empties /tmp that way) takes a venv's `pyvenv.cfg` and leaves
    the `bin/python` symlink, which then runs as the base interpreter: every
    install after that lands in the base interpreter's or the user's
    site-packages. A conda environment carries its own interpreter."""
    return (venv / "bin" / "python").exists() and ((venv / "pyvenv.cfg").is_file() or is_conda_env(venv))


def venv_managed(venv: Path) -> bool:
    """Built on an interpreter uv manages (or a conda environment of its own),
    not on one the host happens to have. `uv venv --python 3.9` takes Xcode's
    Python 3.9 when it finds it: a universal build that compiles every C
    extension twice with Apple's own flags, and whose user site is the host
    user's."""
    if is_conda_env(venv):
        return True
    try:
        home = re.search(r"^home\s*=\s*(.+)$", (venv / "pyvenv.cfg").read_text(), re.M).group(1).strip()
    except (OSError, AttributeError):
        return False
    managed = sh(["uv", "python", "dir"]).stdout.strip()
    return bool(managed) and os.path.realpath(home).startswith(os.path.realpath(managed) + os.sep)


def _conda() -> str | None:
    return os.environ.get("CONDA_EXE") or shutil.which("conda")


def python_request(repo: str, spec: dict) -> str:
    """The make_venv request for a spec: its Python version, except for 3.6,
    which uv does not have. A 3.6 spec with pinned packages gets a real 3.6
    (PY36_X86) where conda and Rosetta can supply one; any other gets 3.8."""
    ver = spec.get("python", "3.11")
    if ver != "3.6":
        return ver
    pinned = any("==" in p for p in spec.get("pip_packages") or [])
    return PY36_X86 if pinned and sys.platform == "darwin" and _conda() else "3.8"


def make_venv(venv_root: Path, instance_id: str, python_ver: str) -> Path:
    """Create the instance's environment on the requested Python (see
    python_request): a uv venv, or for PY36_X86 an x86_64 conda environment.
    One that is damaged (venv_ok) or built on a host interpreter (venv_managed)
    or of the other kind is rebuilt."""
    if python_ver == "3.6":
        python_ver = "3.8"
    venv = venv_root / instance_id
    if venv_ok(venv) and venv_managed(venv) and is_conda_env(venv) == (python_ver == PY36_X86):
        return venv
    venv.parent.mkdir(parents=True, exist_ok=True)
    if venv.exists():
        shutil.rmtree(venv, ignore_errors=True)
    if python_ver == PY36_X86:
        sh([_conda(), "create", "-y", "-q", "-p", str(venv), "python=3.6", "pip"],
           env={**os.environ, "CONDA_SUBDIR": "osx-64"}, check=True, timeout=900)
    else:
        sh(["uv", "venv", "--managed-python", "--python", python_ver, str(venv)], check=True, timeout=600)
    return venv


def host_command(cmd: str) -> str:
    """A spec command as this host runs it (see the module docstring)."""
    if sys.platform == "darwin":
        cmd = re.sub(r"\bsed -i(?= (?!''))", "sed -i ''", cmd)
    return cmd


# C sources of 2017 to 2023 under a current Apple clang and SDK: diagnostics that
# were warnings when the code was written are errors by default now, and a zlib
# bundled before 1.2.12 (astropy's cfitsio) defines `fdopen` to NULL on a Mac
# unless it is already a macro, which breaks the SDK's own declaration.
HOST_CFLAGS = ("-Wno-error=incompatible-function-pointer-types -Wno-error=implicit-function-declaration "
               "-Wno-error=int-conversion -Dfdopen=fdopen")


# matplotlib builds the FreeType it bundles (2.6.1), whose zlib does not compile
# against a current macOS SDK. This file, named by MPLSETUPCFG, has it link the
# host's FreeType (Homebrew, found through pkg-config) instead.
MPL_SETUP_CFG = "mplsetup.cfg"


def session_env(venv: Path) -> dict:
    """What a session (or a test run) adds to its environment to use the venv:
    `PATH` is the entry to put first, not a whole PATH. The build flags ride
    along so a C extension rebuilt during the session compiles as it did here."""
    env = {"VIRTUAL_ENV": str(venv), "PATH": f"{venv}/bin"}
    if sys.platform == "darwin":
        env["CFLAGS"] = (os.environ.get("CFLAGS", "") + " " + HOST_CFLAGS).strip()
    if (venv / MPL_SETUP_CFG).is_file():
        env["MPLSETUPCFG"] = str(venv / MPL_SETUP_CFG)
    return env


def _env(venv: Path) -> dict:
    extra = session_env(venv)
    env = {**os.environ, **extra,
           "PATH": extra["PATH"] + ":" + os.environ.get("PATH", ""),
           # An install command never falls through to the user site,
           "PYTHONNOUSERSITE": "1"}
    if not is_conda_env(venv):
        # nor to the base interpreter (pip does not count a conda environment as a virtualenv).
        env["PIP_REQUIRE_VIRTUALENV"] = "1"
    return env


def _log(log_path: Path, msg: str) -> None:
    with log_path.open("a") as fh:
        fh.write(msg + "\n")


def pre_install(venv: Path, repo_dir: Path, spec: dict, log_path: Path) -> bool:
    """The spec's pre_install commands, in the checkout. False when one fails."""
    ok = True
    for cmd in spec.get("pre_install", []) or []:
        if cmd.startswith(("apt-get", "sudo", "locale-gen")):
            _log(log_path, f"# SKIP system: {cmd}")
            continue
        r = sh(["bash", "-c", host_command(cmd)], cwd=repo_dir, env=_env(venv), timeout=120)
        _log(log_path, f"# pre_install: {host_command(cmd)}\nrc={r.returncode}\n{r.stdout}\n{r.stderr}")
        ok = ok and r.returncode == 0
    return ok


def install_deps(venv: Path, repo_dir: Path, spec: dict, log_path: Path, pre: bool = True) -> bool:
    """Run the spec's pre_install (unless `pre` is False: the caller ran it),
    pinned pip_packages and install command in the venv. True on success.

    spec = MAP_REPO_VERSION_TO_SPECS[repo][version].
    """
    if not venv_ok(venv):
        log_path.write_text(f"# {venv} is not a virtual environment (no pyvenv.cfg): nothing installed\n")
        return False
    if pre:
        pre_install(venv, repo_dir, spec, log_path)
    if sys.platform == "darwin" and (repo_dir / "setupext.py").is_file() and shutil.which("pkg-config"):
        (venv / MPL_SETUP_CFG).write_text("[libs]\nsystem_freetype = true\n")

    py = str(venv / "bin" / "python")
    if is_conda_env(venv):
        # uv does not install into Python 3.6: the environment's own pip does, with the
        # setuptools the spec pins for the environment (`packages`), never a newer one.
        def pip(*args, timeout=600):
            return sh([py, "-m", "pip", "install", "-q", *args], env=_env(venv), timeout=timeout)
        conda_pins = [p for p in str(spec.get("packages") or "").split() if "==" in p]
        if conda_pins:
            r = pip(*conda_pins)
            _log(log_path, f"# packages {' '.join(conda_pins)} rc={r.returncode}\n{r.stdout}\n{r.stderr}")
    else:
        def pip(*args, timeout=300):
            return sh(["uv", "pip", "install", "--python", py, "--quiet", *args], timeout=timeout)
        r = pip("-U", "pip", "wheel", "setuptools", timeout=120)
        _log(log_path, f"# bootstrap rc={r.returncode}\n{r.stdout}\n{r.stderr}")

    # Pinned dependencies (pip_packages — list of "name==ver")
    pkgs = spec.get("pip_packages", []) or []
    if is_conda_env(venv):
        # The Docker image's conda puts Cython 0.29 in a 3.6 environment (the spec's `packages`),
        # so its unpinned `cython` for pip changes nothing there. Here pip would install 3.0,
        # which does not compile scikit-learn 0.20 to 0.22.
        pkgs = ["cython<3" if p.lower() == "cython" else p for p in pkgs]
    if pkgs:
        r = pip(*pkgs)
        _log(log_path, f"# pip_packages rc={r.returncode}\n{r.stdout}\n{r.stderr}")
        if r.returncode != 0:
            return False

    # Main install command (e.g. "python -m pip install -e .[test] --verbose")
    install_cmd = spec.get("install", "pip install -e .")
    r = sh(["bash", "-c", install_cmd], cwd=repo_dir, env=_env(venv), timeout=1800)
    _log(log_path, f"# install: {install_cmd}\nrc={r.returncode}\n{r.stdout}\n{r.stderr}")
    if r.returncode != 0:
        return False

    # pytest is needed by some test_cmds (and by the model when iterating)
    pip("pytest", timeout=120)
    return True


def commit_setup(repo_dir: Path) -> dict:
    """Make the checkout as the environment setup left it the session's starting
    point. The Docker harness ends its image script with `git commit --allow-empty
    -am SWE-bench`, so a patch written there never carries what `pre_install`
    edited (a pinned `setuptools` in astropy's pyproject.toml, a pinned Jinja2 in
    sphinx's setup.py); the captured patch here is `git add -A` against HEAD and
    would, and such a patch does not apply to the Docker test bed, where the
    edit is already made.

    Tracked changes are committed (only when there are any); files the build
    left untracked go to `.git/info/exclude`. Returns what was done.
    """
    def git(*args):
        return sh(["git", *args], cwd=repo_dir, check=True).stdout

    left = [p for p in git("ls-files", "--others", "--exclude-standard", "--directory", "-z").split("\0") if p]
    if left:
        with (repo_dir / ".git" / "info" / "exclude").open("a") as fh:
            fh.write("# left by the environment setup\n")
            fh.writelines("/" + re.sub(r"([*?\[\]\\!# ])", r"\\\1", p) + "\n" for p in left)
    changed = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()]
    if changed:
        git("-c", "user.name=eval", "-c", "user.email=eval@local", "-c", "commit.gpgsign=false",
            "commit", "-q", "--no-verify", "-am", SETUP_COMMIT)
    return {"committed": changed, "ignored": left}
