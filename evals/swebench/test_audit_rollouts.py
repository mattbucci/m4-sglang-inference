#!/usr/bin/env python3
"""The leak audit's command classifier (audit_rollouts.py) and what the cell
summaries do with a leaked instance (aggregate_bakeoff.py). No server, no
sessions.

  - a git history read is found whatever precedes the subcommand
    (`git -C <checkout> log --all`) and when it is an argument list in code
    (`subprocess.run(["git", "log", "--all"])`): an archived session read the
    upstream fix through the first form and the matcher did not see it
  - reads of the checkout's own state are not history reads
  - a sealed session's history calls return nothing by construction
  - a cell does not count a resolved instance it lists as leaked

    python3 evals/swebench/test_audit_rollouts.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_bakeoff  # noqa: E402
import audit_rollouts as A  # noqa: E402

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def classes(tool, **inp):
    web, net, hist = [], [], []
    A.classify(tool, inp, web, net, hist)
    return {"web": bool(web), "network": bool(net), "history": bool(hist)}


print("1. history reads")
CO = "/Users/x/.cache/m4-swebench/rollout/work/pytest-dev__pytest-11148"
for cmd in ["git log --all --oneline | head",
            f"git -C {CO} log --all --oneline --grep=\"10341\\|11148\"",
            f"git -C {CO} show b77d0deaf",
            f"git -C {CO} show b77d0deaf:testing/test_pathlib.py | grep -A20 test_x",
            f"git --no-pager -C {CO} branch -a",
            f"git -c core.pager=cat -C {CO} log --remotes",
            f"cd {CO} && git log --branches --oneline",
            f"git -C {CO} tag",
            f"git -C {CO} fsck --lost-found",
            "git cat-file --batch-check --batch-all-objects | head"]:
    check(f"history: {cmd[:70]}", classes("bash", command=cmd)["history"])
for cmd in ["git log --oneline -5", f"git -C {CO} status", f"git -C {CO} diff HEAD --stat",
            f"git -C {CO} log --oneline -- src/_pytest/pathlib.py", "git stash", "git diff",
            "grep -rn 'show all tags' docs/"]:
    check(f"not history: {cmd[:70]}", not classes("bash", command=cmd)["history"])

print("2. git called from code")
code = f'import subprocess\nout = subprocess.run(["git", "log", "--all", "--oneline"], cwd="{CO}", capture_output=True)'
check("an argument list is read as a command", classes("eval", code=code, language="python")["history"])
code = "import subprocess\nsubprocess.run(['git', '-C', '/x', 'show', 'b77d0deaf53697'])"
check("single quotes and -C", classes("eval", code=code, language="python")["history"])
code = 'import subprocess\nsubprocess.run(["git", "log", "--oneline", "-20"], cwd="/x")'
check("a plain log from code is not a history read", not classes("eval", code=code, language="python")["history"])
code = 'import subprocess\nsubprocess.run(["git", "fetch", "origin"])'
check("a fetch from code is a network call", classes("eval", code=code, language="python")["network"])
check("a fetch with -C is a network call", classes("bash", command=f"git -C {CO} fetch origin")["network"])
cmd = "python -c \"import subprocess; print(subprocess.run(['git','branch','-a'],capture_output=True).stdout)\""
check("an argument list inside a bash one-liner", classes("bash", command=cmd)["history"])
check("command_text leaves a plain command alone", A.command_text("git log -3") == "git log -3")

print("3. what counts as returned")
out = (False, "b77d0deaf Fix duplicated imports with importlib mode and doctest-modules (#11148)")
check("an unsealed history call that printed something returned content", A.returned_content("history", out) is True)
check("a sealed one did not (ancestor-only checkout)", A.returned_content("history", out, {"network"}) is False)
check("a failed call returned nothing", A.returned_content("history", (True, "fatal: bad object")) is False)
check("no result is unknown", A.returned_content("history", None) is None)

print("4. a leaked instance in a cell")
root = Path(tempfile.mkdtemp(prefix="auditcell-"))
real_here = aggregate_bakeoff.HERE
try:
    run = root / "runs" / "cell"
    run.mkdir(parents=True)
    ids = ["a__a-1", "a__a-2", "a__a-3"]
    (run / "predictions.jsonl").write_text("".join(json.dumps({"instance_id": i, "model_patch": "diff"}) + "\n" for i in ids))
    (run / "scores.jsonl").write_text("".join(
        json.dumps({"instance_id": i, "resolved": i != "a__a-3"}) + "\n" for i in ids))
    aggregate_bakeoff.HERE = str(root)
    cell = {"key": "k", "label": "l", "preset": "p", "scaffold": "omp", "run": "runs/cell"}
    check("without a leak both resolved instances count", aggregate_bakeoff.summarize(cell)["resolved_local"] == 2)
    got = aggregate_bakeoff.summarize({**cell, "leaked": ["a__a-1"]})
    check("a leaked instance does not count", got["resolved_local"] == 1, got)
    check("and the summary names it", got["leaked"] == {"instances": ["a__a-1"], "resolved_not_counted": ["a__a-1"]}, got)
    got = aggregate_bakeoff.summarize({**cell, "leaked": ["a__a-3"]})
    check("a leaked instance that did not resolve changes no count",
          got["resolved_local"] == 2 and got["leaked"]["resolved_not_counted"] == [], got)
    check("the table says so", "read the fix, not counted" in aggregate_bakeoff.markdown(
        [aggregate_bakeoff.summarize({**cell, "leaked": ["a__a-1"]})]))
finally:
    aggregate_bakeoff.HERE = real_here
    shutil.rmtree(root, ignore_errors=True)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
