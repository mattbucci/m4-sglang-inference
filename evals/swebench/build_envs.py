#!/usr/bin/env python3
"""Build the test environment of each instance, with no model and no session.

A rollout whose environment does not build still runs, on a prompt that says
the tests cannot be run, and the local scorer cannot score it. This builds the
same environments the rollout would (same checkout, same `eval_env.py` steps)
in a root of its own and reports each one, so a change to the builder or a new
instance set is checked before a cell spends hours on it.

    python3 evals/swebench/build_envs.py                          # the 26 scorecard instances
    python3 evals/swebench/build_envs.py --instance-ids astropy__astropy-12907
    python3 evals/swebench/build_envs.py --keep                   # leave checkouts and venvs in place

Per instance: the spec's Python, whether the install succeeded, whether the
package under test imports from the checkout, what `commit_setup` committed
and ignored, and the seconds it took. Exit status 1 when an environment fails.
Needs the `sglang-100` env (swebench, datasets) and network access.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_env  # noqa: E402
import sandbox  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance-ids", nargs="*", default=None,
                    help="default: scorecard_instances.txt")
    ap.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite")
    ap.add_argument("--root", default=str(Path.home() / ".cache" / "m4-swebench" / "envcheck"),
                    help="work trees, venvs and logs go here, apart from any running cell")
    ap.add_argument("--keep", action="store_true", help="keep the work trees and venvs")
    a = ap.parse_args()

    from datasets import load_dataset
    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS
    from run_rollouts import ensure_repo

    ids = a.instance_ids or (HERE / "scorecard_instances.txt").read_text().split()
    rows = {r["instance_id"]: r for r in load_dataset(a.dataset, split="test") if r["instance_id"] in set(ids)}
    root = Path(a.root)
    work, venvs, logs = root / "work", root / "venvs", root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    failed = []
    print("| Instance | Python | install | import | setup commit | ignored | s |")
    print("|---|---|:-:|:-:|---|--:|--:|")
    for iid in ids:
        row, t0 = rows[iid], time.time()
        spec = MAP_REPO_VERSION_TO_SPECS[row["repo"]][row["version"]]
        log = logs / f"{iid}.env.log"
        log.unlink(missing_ok=True)
        checkout = ensure_repo(row["repo"], row["base_commit"], work, iid)
        shutil.rmtree(venvs / iid, ignore_errors=True)
        venv = eval_env.make_venv(venvs, iid, eval_env.python_request(row["repo"], spec))
        ok = eval_env.install_deps(venv, checkout, spec, log)
        setup = eval_env.commit_setup(checkout)
        imports = sandbox.REPO_PACKAGES.get(row["repo"], ((), ()))[0]
        imp = "·"
        if ok and imports:
            r = eval_env.sh([str(venv / "bin" / "python"), "-c", f"import {imports[0]}"], cwd=checkout, timeout=300)
            imp = "yes" if r.returncode == 0 else "NO"
            if r.returncode != 0:
                with log.open("a") as fh:
                    fh.write(f"# import {imports[0]}\nrc={r.returncode}\n{r.stderr}\n")
        if not ok or imp == "NO":
            failed.append(iid)
        arch = eval_env.sh([str(venv / "bin" / "python"), "-c",
                            "import platform,sys; print('%d.%d %s' % (*sys.version_info[:2], platform.machine()))"]).stdout.strip()
        print(f"| `{iid}` | {spec.get('python', '3.11')} as {arch} | {'yes' if ok else 'FAILED'} | {imp} | "
              f"{', '.join(setup['committed']) or '·'} | {len(setup['ignored'])} | {time.time() - t0:.0f} |", flush=True)
        if not a.keep:
            shutil.rmtree(venvs / iid, ignore_errors=True)
            shutil.rmtree(checkout, ignore_errors=True)
    print(f"\n{len(ids) - len(failed)}/{len(ids)} environments built; logs in {logs}")
    if failed:
        print("failed: " + " ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
