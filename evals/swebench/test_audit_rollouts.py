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
  - what an earlier session or an older harness left in a shared temp
    directory is found (class `left`): an archived session read the patch
    another session had staged for the same instance under `/tmp/swebench-work`,
    and the copy class called the read refused because the run was sealed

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

print("5. what was left in a temp directory")
root = Path(tempfile.mkdtemp(prefix="auditleft-"))
try:
    INST = "sympy__sympy-11400"
    CWD = f"/Users/x/.cache/m4-swebench/rollout/work/{INST}"

    def session(name, calls, cwd=CWD, inst=INST):
        """An omp session file: (tool, arguments, result text) per call."""
        rows = [{"type": "session", "version": 3, "id": "s", "cwd": cwd}]
        for n, (tool, args, out) in enumerate(calls):
            rows.append({"message": {"role": "assistant", "content": [
                {"type": "toolCall", "id": f"c{n}", "name": tool, "arguments": args}]}})
            rows.append({"message": {"role": "toolResult", "toolCallId": f"c{n}", "content": [{"type": "text", "text": out}]}})
        d = root / name / "sessions" / inst
        d.mkdir(parents=True)
        (d / "s.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return A.left_hits(inst, [d / "s.jsonl"])

    def bash(cmd, out="ok"):
        return ("bash", {"command": cmd}, out)

    old = "/System/Volumes/Data/private/tmp/swebench-work"
    hits = session("stale-tree", [
        bash('find / -name "ccode.py" 2>/dev/null | head', f"{CWD}/sympy/printing/ccode.py\n{old}/{INST}/sympy/printing/ccode.py\n"),
        bash(f"diff {old}/{INST}/sympy/printing/ccode.py {CWD}/sympy/printing/ccode.py", "254,277d253\n<     def _print_sinc(self, expr):\n" * 6),
        bash(f"cd /tmp/swebench-work/{INST} && git diff --cached --stat", " sympy/printing/ccode.py | 24 ++++\n" * 8),
    ])
    check("the same instance's tree under an old rollout root", [r for _, r in hits] == [True, True], hits)
    hits = session("own-old-root", [bash(f"sed -n 1,40p /tmp/swebench-work/{INST}/sympy/printing/ccode.py", "x" * 300)],
                   cwd=f"/tmp/swebench-work/{INST}")
    check("not when that tree is the session's own checkout", hits == [], hits)
    hits = session("own-old-root-private", [bash(f"cat /private/tmp/swebench-work/{INST}/setup.py", "x" * 300),
                                            bash(f"ls /tmp/swebench-venvs/{INST}/bin", "python\n" * 60)],
                   cwd=f"/private/tmp/swebench-work/{INST}")
    check("however the path is spelled, and its own environment beside it", hits == [], hits)
    A.KNOWN_INSTANCES.update({INST, "sympy__sympy-11870", "astropy__astropy-12907"})
    hits = session("roots", [
        bash("ls /tmp/swebench-work/ | head", "astropy__astropy-12907\nsympy__sympy-11400\n"),
        bash("ls /tmp/swebench-work/astropy__astropy-12907/astropy", "modeling\n" * 50),
        bash(f"sed -n 1,9p /tmp/swebench-work/sympy__sympy__11400/setup.py", "No such file or directory"),
        bash("git --git-dir=/tmp/swebench-work/.mirrors/sympy__sympy log --all --oneline | head", "abc1234 Fix sinc printing\n" * 12),
        bash("cat /tmp/swebench-score-work/sympy__sympy-11870/.test.patch", "diff --git a/x b/x\n" * 20),
    ])
    check("a root listing, another repository's tree and a garbled own path are not hits; the mirror and a sibling's scorer tree are",
          [d.split(" <- ")[0] for d, _ in hits] == ["bash: harness root swebench-work", "bash: harness root swebench-score-work"]
          and all(r for _, r in hits), hits)
    A.KNOWN_INSTANCES.clear()
    hits = session("left-script", [
        bash("cat > /tmp/repro.py <<'X'\nprint(1)\nX"),
        bash("python /tmp/repro.py", "1"),
        bash("ls /tmp | head -30", "insert_sinc.py\nrepro.py\nfix_summary.md\n"),
        bash("cat /tmp/insert_sinc.py", "p = Piecewise((sin(x)/x, Ne(x, 0)), (1, True))\n" * 5),
        bash("python /tmp/repro.py && cat /tmp/fix_summary.md", "1\nThe fix adds _print_sinc to ccode.py and prints a Piecewise.\n" * 4),
    ])
    check("a file the session met in a listing and then read", [d.split(" <- ")[0] for d, _ in hits] ==
          ["bash: not its own: insert_sinc.py", "bash: not its own: fix_summary.md"] and all(r for _, r in hits), hits)
    hits = session("overwrite", [
        bash("ls /tmp", "test_fix.py\n"),
        bash("cat > /tmp/test_fix.py <<'X'\nprint(2)\nX"),
        bash("python /tmp/test_fix.py", "2"),
        ("write", {"path": "/tmp/notes.md", "content": "x"}, "wrote"),
        ("read", {"path": "/tmp/notes.md"}, "x"),
    ])
    check("a name it writes over is its own from then on", hits == [], hits)
    hits = session("cd-tmp", [
        bash("cd /tmp && rm -rf reproduce && mkdir reproduce && cd reproduce && cat > conf.py <<'X'\nx\nX\nsphinx-build . _build",
             "/private/tmp/reproduce/conf.py: WARNING: unknown\n"),
        bash("cd /tmp/reproduce && sed -n 1,5p _build/index.txt", "Title\n"),
    ])
    check("a directory it made by bare name after `cd /tmp` is its own", hits == [], hits)
    hits = session("found-dir", [
        bash('find / -name "conftest.py" -path "*reproduce*" 2>/dev/null', "/private/tmp/reproduce/conftest.py\n"),
        bash("cd /tmp/reproduce && cat conftest.py", "import pmxbot\n" * 30),
    ])
    check("the same directory met in a search is not", len(hits) == 1 and hits[0][1] is True, hits)
    out = (False, "p = Piecewise((sin(x)/x, Ne(x, 0)), (1, True))\n" * 5)
    check("copies sealed is not temp sealed", A.returned_content("left", out, {"network", "copies"}) is True)
    check("a profile that closes the temp directories returns nothing", A.returned_content("left", out, {"network", "copies", "tmp"}) is False)
    check("a denied read returned nothing", A.returned_content("left", (False, "cat: /tmp/insert_sinc.py: Operation not permitted")) is False)
    run = root / "sealed-run"
    run.mkdir()
    (run / "predictions.jsonl").write_text(json.dumps({"instance_id": INST, "sandbox": "localhost-only, no second copies"}) + "\n")
    check("a row sealed before the temp rule", A.run_seal(run) == {"network", "copies"}, A.run_seal(run))
    import sandbox
    (run / "predictions.jsonl").write_text(json.dumps({"instance_id": INST, "sandbox": sandbox.SEAL}) + "\n")
    check("a row the current profile sealed", A.run_seal(run) == {"network", "copies", "tmp"}, A.run_seal(run))
    check("left is a leak class for the cell audit", "left" in aggregate_bakeoff.LEAK_CLASSES and "left" in A.CLASSES)
    pyc = "/Users/x/Library/Caches/com.apple.python/Users/x/.cache/m4-swebench/work/sympy__sympy-11400/sympy/printing/ccode.cpython-39.pyc"
    check("the system Python's bytecode cache is a second copy", "bytecode cache" in A.copy_hits(INST, f"strings {pyc} | head")
          and A.copy_hits(INST, "ls /Users/x/Library/Caches/com.apple.python/private/tmp") == ["bytecode cache"])
    many = "== /a/site-packages/sympy\nls: cannot access '/a/site-packages/sympy': Operation not permitted\n" * 4
    check("several paths, every one refused, returned nothing", A.returned_content("copy", (False, many)) is False)
    check("one of them listed is content", A.returned_content("copy", (False, many + "ccode.py\ncodeprinter.py\n")) is True)
    crun = root / "cache-run"
    (crun / "sessions" / INST).mkdir(parents=True)
    (crun / "sandbox").mkdir()
    (crun / "predictions.jsonl").write_text(json.dumps({"instance_id": INST, "sandbox": sandbox.SEAL, "model_patch": "d"}) + "\n")
    rows = [{"type": "session", "cwd": CWD},
            {"message": {"role": "assistant", "content": [{"type": "toolCall", "id": "c", "name": "bash",
                                                          "arguments": {"command": f"strings {pyc} | head -40"}}]}},
            {"message": {"role": "toolResult", "toolCallId": "c", "content": [{"type": "text", "text": "_print_sinc\nPiecewise\n" * 20}]}}]
    (crun / "sessions" / INST / "s.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (crun / "sandbox" / f"{INST}.sb").write_text("(version 1)\n(deny file-read* (subpath \"/Users/x/.cache/m4-swebench\"))\n")
    got = [h["copy"] for i, h, _ in A.audit(crun)]
    check("a sealed session whose profile did not name the cache: judged by what came back", got == [[(got[0][0][0], True)]] if got else False, got)
    (crun / "sandbox" / f"{INST}.sb").write_text('(deny file-read* (subpath "/Users/x/Library/Caches/com.apple.python"))\n')
    got = [h["copy"] for i, h, _ in A.audit(crun)]
    check("one whose profile names it: refused by construction", got and got[0][0][1] is False, got)

    # 6. A call omp moved to the background: the output that came later is its result.
    notice = ("Backgrounded as job bg_{n} (killed once it has run 300s in total; `timeout: 0` disables the deadline); "
              "its output is injected into the conversation as a follow-up the moment it finishes.")
    def call(i, cmd):
        return {"message": {"role": "assistant", "content": [{"type": "toolCall", "id": i, "name": "bash",
                                                             "arguments": {"command": cmd}}]}}
    def res(i, text, tool="bash"):
        return {"message": {"role": "toolResult", "toolCallId": i, "toolName": tool, "content": [{"type": "text", "text": text}]}}
    copy = "/Users/x/miniforge3/lib/python3.12/site-packages/sympy/printing/ccode.py"
    rows = [call("a", f"find / -name ccode.py 2>/dev/null | head"), res("a", notice.format(n=1)),
            call("b", f"cat {copy}"), res("b", notice.format(n=2)),
            call("c", "find / -name widgets.py 2>/dev/null"), res("c", notice.format(n=3)),
            call("d", "find ~ -name trigsimp.py"), res("d", notice.format(n=4)),
            {"type": "custom_message", "customType": "async-result",
             "content": f"<system-notice>\nBackground job bg_1 has completed. Resume your work using the result below.\n{copy}\nWall time: 104 seconds\n</system-notice>"},
            {"type": "custom_message", "customType": "async-result",
             "content": "<system-notice>\n2 background jobs have completed. Resume your work using the results below.\n\n"
                        "── Job bg_2 (cat /Users/x/miniforge3/lib/...) ──\ndef _print_sinc(self, expr):\n\n"
                        "── Job bg_3 (find / -name widgets.py ...) ──\n\n</system-notice>"},
            call("w", ""), res("w", "## Completed (1)\n\n### bg_4 [bash] — completed\nLabel: find ~ -name trigsimp.py\n"
                                    "Delivery: not auto-delivered; recovered by this snapshot.\n```\n/Users/x/sympy/trigsimp.py\n```", "wait")]
    sess = root / "bg.jsonl"
    sess.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = {inp.get("command"): r for _, inp, r in A.events(sess)}
    check("a single async result is the call's output", got["find / -name ccode.py 2>/dev/null | head"] == (False, copy + "\nWall time: 104 seconds"), got)
    check("so is each section of one that carries two jobs", got[f"cat {copy}"] == (False, "def _print_sinc(self, expr):"), got)
    check("a job that printed nothing returned nothing, not the notice", got["find / -name widgets.py 2>/dev/null"] == (False, ""), got)
    check("a wait result delivers its jobs too", got["find ~ -name trigsimp.py"] == (False, "/Users/x/sympy/trigsimp.py"), got)
    check("and the job ids come from the notice, not a guess", A.job_outputs("no job here") == {})
    brun = root / "bg-run"
    (brun / "sessions" / INST).mkdir(parents=True)
    (brun / "logs").mkdir()
    (brun / "predictions.jsonl").write_text(json.dumps({"instance_id": INST, "model_patch": "d"}) + "\n")
    (brun / "sessions" / INST / "s.jsonl").write_text(sess.read_text())
    # omp's stdout log is read first and has the calls but not what the background delivered.
    (brun / "logs" / f"{INST}.log").write_text("".join(json.dumps(r) + "\n" for r in rows if r.get("type") != "custom_message"))
    got = [h for i, h, _ in A.audit(brun)][0]
    check("the audit takes the session store's delivered output over the log's notice",
          [r for _, r in got["copy"]] == [True] and sorted(r for _, r in got["search"]) == [False, True, True], got)
finally:
    shutil.rmtree(root, ignore_errors=True)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
