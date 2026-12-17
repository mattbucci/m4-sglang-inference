#!/usr/bin/env python3
"""The Seatbelt profile one SWE-bench rollout session runs under (macOS).

A session is the scaffold (omp or opencode) and every process its tools
spawn. Three things are closed to it:

  network   only this host is reachable (the model server and the harness
            proxy), so nothing can be fetched.
  copies    files that hold a second copy of the code under test or of its
            answer cannot be read. A rollout here is a process on the host,
            not a container, so without this rule a stuck agent's
            `find / -name ...` reaches them:
              - installed copies of the package under test, years newer and
                with the fix in them: any `site-packages/<package>`, a conda
                `pkgs/<package>-*` entry, pip's vendored `requests`
              - other checkouts of the same repository: the bare mirrors,
                the work trees of other instances (a later base commit can
                hold the fix) and their environments
              - the scorer's work trees (`.model.patch`, `.test.patch`), the
                dataset cache (gold patches), archived predictions and
                exports of this and the sister rigs
              - package caches (uv, pip)
              - the bytecode the system Python keeps of every module it has
                compiled (`~/Library/Caches/com.apple.python/<path of the
                source>`): the scorer's patched trees and gold tests and
                every earlier checkout, as `.pyc`
  temp      what was in a shared temp directory before the session started
            cannot be read or written. Sessions write their scripts to
            `/tmp`, and a rollout root that once lived there leaves patched
            work trees and mirrors behind, so without this rule a session
            reads the fix an earlier session wrote for the same instance:
              - every entry `/tmp` and `/var/tmp` hold when the profile is
                written (one rule each; what the session creates afterwards
                is its own)
              - the per-user temp directory, whole: the session gets its own
                through `TMPDIR`. Apple's toolchain shims keep their
                `xcrun_db` cache there whatever `TMPDIR` says, so that one
                file stays open.

The session keeps its own checkout, its own environment, its own temp
directory and the scaffold's agent and session directories. `audit_rollouts.py` (class `copy`) is the
check on archived sessions; `test_sandbox_profile.py` runs the profile.

    python3 evals/swebench/sandbox.py --instance psf__requests-1963 \\
        --checkout /tmp/swebench-work/psf__requests-1963 --workdir /tmp/swebench-work
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
from pathlib import Path

HERE = Path(__file__).resolve().parent
# What a row sealed by this profile records under "sandbox".
SEAL = "localhost-only, no second copies, own temp directory"
# Temp directories every process of every user session shares.
SHARED_TMP = ("/private/tmp", "/private/var/tmp")
# Past this many entries a shared directory is closed whole instead of entry by
# entry (the profile compiler takes seconds at a few thousand rules); the
# session then has only its own temp directory.
MAX_TMP_RULES = 2000
# OpenMP's per-process registration files (`/tmp/__KMP_REGISTERED_LIB_<pid>`): an
# address, no content, and a process that draws a dead one's pid must be able to
# replace it or the runtime aborts.
TMP_RUNTIME = re.compile(r"^__KMP_REGISTERED_LIB_")

# repo -> (import names, distribution names); the same table as the 3090 rig's
# repo_packages.py and audit_rollouts.REPO_PACKAGES.
REPO_PACKAGES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "astropy/astropy": (("astropy",), ("astropy",)),
    "django/django": (("django",), ("django",)),
    "matplotlib/matplotlib": (("matplotlib", "mpl_toolkits"), ("matplotlib", "matplotlib-base")),
    "mwaskom/seaborn": (("seaborn",), ("seaborn", "seaborn-base")),
    "pallets/flask": (("flask",), ("flask",)),
    "psf/requests": (("requests",), ("requests",)),
    "pydata/xarray": (("xarray",), ("xarray",)),
    "pylint-dev/pylint": (("pylint",), ("pylint",)),
    "pytest-dev/pytest": (("_pytest", "pytest"), ("pytest",)),
    "scikit-learn/scikit-learn": (("sklearn",), ("scikit-learn",)),
    "sphinx-doc/sphinx": (("sphinx",), ("sphinx",)),
    "sympy/sympy": (("sympy",), ("sympy",)),
}


def repo_of(instance_id: str) -> str:
    """`psf__requests-1963` -> `psf/requests`."""
    return instance_id.rsplit("-", 1)[0].replace("__", "/")


def _real(p) -> str:
    return os.path.realpath(str(p))


def _q(path: str) -> str:
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _rx(text: str) -> str:
    """`text` as a literal inside a Seatbelt regex."""
    return "".join("\\" + c if c in ".^$*+?()[]{}|\\" else c for c in text)


def user_tmp() -> str | None:
    """The per-user temp directory (`getconf DARWIN_USER_TEMP_DIR`)."""
    try:
        d = os.confstr(65537)  # _CS_DARWIN_USER_TEMP_DIR
    except (OSError, ValueError):
        return None
    return _real(d) if d else None


def tmp_entries(shared_tmp=SHARED_TMP) -> list[str]:
    """What the shared temp directories hold now: the paths a profile written
    at this moment closes."""
    out = []
    for d in shared_tmp:
        d = _real(d)
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        names = [n for n in names if not TMP_RUNTIME.match(n)]
        out += [d] if len(names) > MAX_TMP_RULES else [f"{d}/{n}" for n in names]
    return out


def _spellings(path: str) -> list[str]:
    """`/private/tmp/x` is `/tmp/x` in a command."""
    return [path] + ([path[len("/private"):]] if path.startswith("/private/") else [])


def sweep_tmp(before: list[str], calls: list[str], shared_tmp=SHARED_TMP) -> list[str]:
    """Remove what a session left in the shared temp directories; returns the
    paths removed.

    `before` is `tmp_entries()` from when its profile was written, `calls` the
    text of each of its tool calls. An entry goes when it was not there
    before, belongs to this user, is a file, a link or a directory, and one of
    the session's own calls names it: by path, or by bare name once a call has
    changed directory there. Anything else that appeared meanwhile may be
    another process's, and stays; the next session's profile closes it.
    """
    removed, before = [], set(before)
    end = r"(?![\w-]|\.\w)"
    for d in shared_tmp:
        d = _real(d)
        if d in before:   # closed whole: nothing in it was the session's to make
            continue
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        dirs = "|".join(re.escape(x) for x in _spellings(d))
        went_there = any(re.search(rf"\bcd\s+['\"]?({dirs})/?['\"]?(\s|;|&|$)", c) for c in calls)
        for name in names:
            path = f"{d}/{name}"
            if path in before:
                continue
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if st.st_uid != os.getuid() or not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                continue
            by_path = re.compile("(" + "|".join(re.escape(x) for x in _spellings(path)) + ")" + end)
            bare = re.compile(r"(?<![\w./-])" + re.escape(name) + end)
            if not any(by_path.search(c) or (went_there and bare.search(c)) for c in calls):
                continue
            if stat.S_ISDIR(st.st_mode):
                shutil.rmtree(path, ignore_errors=True)
            else:
                try:
                    os.unlink(path)
                except OSError:
                    continue
            removed.append(path)
    return removed


def _ancestors(path: str, stop: str) -> list[str]:
    """Directories from `stop` (inclusive) down to the parent of `path`."""
    out, p = [], os.path.dirname(path)
    while p.startswith(stop) and len(p) >= len(stop):
        out.append(p)
        if p == stop:
            break
        p = os.path.dirname(p)
    return out


def profile_text(*, instance_id: str, checkout, workdir, venv=None, venvdir=None,
                 keep=(), home=None, harness_root=None, tmpdir=None,
                 shared_tmp=SHARED_TMP, user_tmp_dir="auto") -> str:
    """The profile for one session.

    checkout / venv        the session's own work tree and environment (kept)
    workdir / venvdir      the roots that hold every instance's (denied)
    keep                   directories under denied roots the scaffold itself
                           needs (its agent and session directories)
    harness_root           the directory whose children are the rig repos
                           (default: two levels above this repo's evals/)
    tmpdir                 the session's own temp directory (kept; the caller
                           sets `TMPDIR` to it)
    shared_tmp             directories whose present entries are closed
    user_tmp_dir           the per-user temp directory, closed whole (default:
                           this host's; None leaves it open)
    """
    home = _real(home or Path.home())
    harness_root = _real(harness_root or HERE.parents[2])
    checkout, workdir = _real(checkout), _real(workdir)
    venv = _real(venv) if venv else None
    venvdir = _real(venvdir) if venvdir else None
    keep = [_real(k) for k in keep] + ([_real(tmpdir)] if tmpdir else [])
    imports, dists = REPO_PACKAGES.get(repo_of(instance_id), ((), ()))
    if user_tmp_dir == "auto":
        user_tmp_dir = user_tmp()
    user_tmp_dir = _real(user_tmp_dir) if user_tmp_dir else None

    deny_roots = [workdir] + ([venvdir] if venvdir else []) + [
        f"{home}/.cache/m4-swebench",
        f"{home}/.cache/huggingface/datasets",
        f"{home}/.cache/uv",
        f"{home}/.cache/pip",
        f"{home}/Library/Caches/pip",
        f"{home}/Library/Caches/com.apple.python",
    ]
    archive_rx = f"^{_rx(harness_root)}/[^/]+/evals/swebench/(runs|exports|m4-imports)(/|$)"
    lines = [
        ";; Generated by evals/swebench/sandbox.py for " + instance_id + ".",
        "(version 1)",
        "(allow default)",
        ";; Only this host is reachable: the model server and the harness proxy.",
        "(deny network-outbound)",
        '(allow network-outbound (remote ip "localhost:*"))',
        ";; Second copies of the code under test and of its answer.",
        "(deny file-read*",
    ]
    lines += [f"    (subpath {_q(r)})" for r in deny_roots]
    lines.append(f'    (regex #"{archive_rx}")')
    if imports:
        lines.append(f'    (regex #"/(site|dist)-packages/({"|".join(_rx(m) for m in imports)})(/|$)")')
        lines.append(f'    (regex #"/pkgs/({"|".join(_rx(d) for d in dists)})-")')
    lines.append(")")
    kept = [checkout] + ([venv] if venv else []) + keep
    # What the shared temp directories hold at this moment, the session's own
    # directory aside: an earlier session's scripts, an old rollout root.
    left = [e for e in tmp_entries(shared_tmp) if e not in kept]
    closed_tmp = left + ([user_tmp_dir] if user_tmp_dir else [])
    if closed_tmp:
        lines.append(";; What was in a temp directory before this session started.")
        lines.append("(deny file-read* file-write*")
        lines += [f"    (subpath {_q(e)})" for e in closed_tmp]
        lines.append(")")
        for e in left:
            # A shared directory closed whole can still be listed and resolved.
            if e in [_real(d) for d in shared_tmp]:
                lines.append(f"(allow file-read-metadata (literal {_q(e)}))")
    if user_tmp_dir:
        lines.append(";; Apple's toolchain shims (git, cc, python3) cache their lookup here whatever TMPDIR says.")
        lines.append(f'(allow file-read* file-write* (regex #"^{_rx(user_tmp_dir)}/xcrun_db"))')
        lines.append(f"(allow file-read-metadata (literal {_q(user_tmp_dir)}))")
    lines.append(";; The session's own work tree, environment, temp and scaffold directories.")
    lines.append("(allow file-read* file-write*")
    lines += [f"    (subpath {_q(k)})" for k in kept]
    lines.append(")")
    deny_roots = deny_roots + closed_tmp
    # A kept directory under a denied root: its ancestors answer stat() (path
    # resolution), but cannot be listed.
    meta = []
    for k in kept:
        for root in deny_roots:
            if k.startswith(root + "/"):
                meta += _ancestors(k, root)
        marker = "/evals/swebench/"
        if k.startswith(harness_root + "/") and marker in k:
            meta += _ancestors(k, k[: k.index(marker) + len(marker) - 1])
    if meta:
        lines.append("(allow file-read-metadata")
        lines += [f"    (literal {_q(m)})" for m in sorted(set(meta))]
        lines.append(")")
    if "requests" in imports:
        lines.append(";; pip vendors a current requests in every environment, the session's own included.")
        lines.append('(deny file-read* (regex #"/pip/_vendor/requests(/|$)"))')
    return "\n".join(lines) + "\n"


def write_profile(path, **kw) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile_text(**kw))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--venv")
    ap.add_argument("--venvdir")
    ap.add_argument("--keep", nargs="*", default=[])
    a = ap.parse_args()
    print(profile_text(instance_id=a.instance, checkout=a.checkout, workdir=a.workdir,
                       venv=a.venv, venvdir=a.venvdir, keep=a.keep), end="")


if __name__ == "__main__":
    main()
