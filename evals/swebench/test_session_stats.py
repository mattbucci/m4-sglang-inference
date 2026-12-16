#!/usr/bin/env python3
"""session_stats.py on a cell laid out in a temp directory: turns, output
tokens, reasoning turns, test runs, repeated calls, how a session ended and
whether it had a test environment. No server, no model.

    python3 evals/swebench/test_session_stats.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_stats as st  # noqa: E402

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def assistant(blocks, out=10, ctx=100, stop="toolUse"):
    return {"type": "message", "message": {"role": "assistant", "content": blocks, "stopReason": stop,
                                           "usage": {"input": ctx, "output": out}}}


def call(name, **args):
    return {"type": "toolCall", "id": "c", "name": name, "arguments": args}


root = Path(tempfile.mkdtemp(prefix="stats-"))
try:
    run = root / "cell"
    a, b = run / "sessions" / "repo__a-1", run / "sessions" / "repo__b-2"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    rows = [{"type": "session"}, {"type": "message", "message": {"role": "user", "content": []}}]
    rows += [assistant([{"type": "thinking", "thinking": "look first"}, call("read", path="x.py", i="look")], out=20, ctx=900)]
    rows += [assistant([call("bash", command="sed -n '1,20p' x.py", i=f"window {n}")]) for n in range(3)]
    rows += [assistant([call("bash", command="cd /w && python -m pytest tests/test_x.py -q")], ctx=1500)]
    rows += [assistant([call("bash", command="pytest -x")]), assistant([call("bash", command="git diff")])]
    rows += [assistant([{"type": "text", "text": "done"}], out=40, stop="stop")]
    (a / "s.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (b / "s.jsonl").write_text(json.dumps(assistant([call("bash", command="ls")])) + "\n")
    (run / "rollout.log").write_text(
        "[1/2] repo__a-1  repo=r/a  base=abc\n  env: venv ready (3.9, 2 pkgs)\n  done rc=0 elapsed=120.5s diff=yes (10B)\n"
        "[2/2] repo__b-2  repo=r/b  base=def\n  env: install FAILED — falling back to no-venv prompt\n"
        "  done rc=124 elapsed=900.0s diff=no\n")

    cells = st.cell(run)
    sa, sb = cells["repo__a-1"], cells["repo__b-2"]
    check("turns", sa["turns"] == 8, sa["turns"])
    check("output tokens", sa["out"] == 20 + 10 * 6 + 40, sa["out"])
    check("largest prompt", sa["ctx"] == 1500, sa["ctx"])
    check("turns with reasoning", sa["thinking_turns"] == 1, sa["thinking_turns"])
    check("test runs", sa["tests"] == 2, sa["tests"])
    check("a repeat ignores the intent text", sa["repeat"] == 3, sa["repeat"])
    check("bash calls by first command", sa["bash"] == {"sed -n": 3, "other": 2, "git": 1}, sa["bash"])
    check("ended on its own, with an environment", sa["end"] == "own" and sa["env"] is True, sa)
    check("at the cap, without one", sb["end"] == "cap" and sb["env"] is False, sb)
    t = st.totals(cells)
    check("totals", (t["sessions"], t["env"], t["own_end"], t["cap"], t["ran_tests"], t["test_runs"]) == (2, 1, 1, 1, 1, 2), t)

    # predictions.jsonl rows that carry the fields win over the log
    (run / "predictions.jsonl").write_text(
        json.dumps({"instance_id": "repo__b-2", "test_env": True, "rollout_returncode": 0, "rollout_seconds": 50}) + "\n")
    sb = st.cell(run)["repo__b-2"]
    check("row fields override the log", sb["env"] is True and sb["rc"] == 0 and sb["seconds"] == 50.0, sb)

    # Loops. omp interrupts five identical calls in a row; a cycle of two calls never trips it.
    check("no cycle in a session that moves on", sa["cycle"] <= 3 and sa["redirects"] == 0, sa)
    c = run / "sessions" / "repo__c-3"
    c.mkdir(parents=True)
    rows = [assistant([call("read", path="x.py")])]
    for n in range(20):
        rows.append(assistant([call("bash", command="git diff", i="Final diff")]))
        rows.append(assistant([call("bash", command="sed -n '35,35p' x.py", i=f"line {n}")]))
    rows.append({"type": "custom_message", "customType": "tool-call-loop-redirect", "content": "<system-interrupt>"})
    rows += [assistant([call("bash", command="ls")]) for _ in range(5)]
    (c / "s.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n")
    (run / "rollout.log").write_text(
        "[1/1] repo__c-3  repo=r/c  base=abc\n  env: venv ready (3.9, 2 pkgs)\n"
        "  env: setup committed 1 file(s), ignores 0 path(s)\n")
    sc = st.cell(run)["repo__c-3"]
    check("a two-call cycle is counted in turns, with its period", (sc["cycle"], sc["period"]) == (40, 2), sc)
    check("omp's interrupts are counted", sc["redirects"] == 1, sc["redirects"])
    check("the setup-commit line does not unset the environment", sc["env"] is True, sc)
    check("longest_cycle: period 1", st.longest_cycle(["a"] * 6 + ["b"]) == (6, 1))
    check("longest_cycle: period 3", st.longest_cycle(list("xabcabcabcy")) == (9, 3))
    check("longest_cycle: one repeat of a pair is not a loop", st.longest_cycle(list("abab"))[0] == 4
          and st.longest_cycle(list("abac"))[0] == 0, st.longest_cycle(list("abac")))
    check("longest_cycle: turns without a call do not match", st.longest_cycle(["", "", "", ""]) == (0, 0))
    t = st.totals(st.cell(run))
    check("totals count the looping session", (t["cycle_10"], t["cycle_turns"], t["redirects"]) == (1, 40, 1), t)

    # What a session's calls came to: tools the scaffold does not have, calls it rejected, commits,
    # and a session that ends in a first reply with no call in it.
    def result(tool, text, error=True):
        return {"type": "message", "message": {"role": "toolResult", "toolName": tool, "isError": error,
                                               "content": [{"type": "text", "text": text}]}}

    d, e = run / "sessions" / "repo__d-4", run / "sessions" / "repo__e-5"
    d.mkdir(parents=True)
    e.mkdir(parents=True)
    rows = [assistant([call("str_replace_editor", command="str_replace", path="x.py")]),
            result("str_replace_editor", "Tool str_replace_editor not found"),
            assistant([call("edit", input="+ x")]), result("edit", 'input must begin with "[PATH#HASH]"'),
            assistant([call("bash", command="grep -n 'Tool x not found' log.txt")]),
            result("bash", "Tool x not found", error=False),
            assistant([call("bash", command="cd /w && git add -A && git commit -m fix")]), result("bash", "ok", error=False),
            assistant([call("bash", command="git log --oneline | grep commit")]), result("bash", "", error=False),
            assistant([call("submit")]), result("submit", "Tool submit not found"),
            assistant([{"type": "text", "text": "x" * 50}], stop="length")]
    (d / "s.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (e / "s.jsonl").write_text(json.dumps(assistant([{"type": "text", "text": "<plan>read the code</plan>"}], stop="stop")) + "\n")
    cells = st.cell(run)
    sd, se = cells["repo__d-4"], cells["repo__e-5"]
    check("calls to a tool the scaffold does not have", sd["missing"] == {"str_replace_editor": 1, "submit": 1}, sd["missing"])
    check("a rejected call is not a missing tool", sd["rejected"] == {"edit": 1}, sd["rejected"])
    check("a result that is not an error is neither", sum(sd["missing"].values()) + sum(sd["rejected"].values()) == 3)
    check("git commit is counted, a grep for the word is not", sd["commits"] == 1, sd["commits"])
    check("a reply at the output cap ends the session as length", sd["end"] == "length" and not sd["first_reply"], sd["end"])
    check("a lone reply with no call is a first-reply end", se["first_reply"] and se["end"] == "own", se)
    check("a session with calls is not", not sa["first_reply"] and not cells["repo__c-3"]["first_reply"])
    check("a rejection is grouped by its first line, without the quoted input",
          sd["rejections"] == {"edit": {'input must begin with "[PATH#HASH]"': 1}}, sd["rejections"])
    check("rejection_kind drops the input, file names and numbers",
          (st.rejection_kind('line 12: payload line has no preceding hunk header. Got "+ x = 1".\nmore'),
           st.rejection_kind("File not found: trigsimp.py. Use the write tool to create new files."),
           st.rejection_kind('input must begin with "[PATH#HASH]" on the first non-blank line; got: "+ y"'),
           st.rejection_kind("This edit anchors to lines 34-36, 40 of xarray/core/concat.py that "
                             "[xarray/core/concat.py#BDF1] never displayed (it showed a partial range)"),
           st.rejection_kind("Edit rejected for docs/ref/settings.txt: hash #9E2F is not from this session."))
          == ("line N: payload line has no preceding hunk header", "File not found: <path>. Use the write tool to create new files.",
              'input must begin with "[PATH#HASH]" on the first non-blank line',
              "This edit anchors to lines N of <path> that <path> never displayed (it showed a partial range)",
              "Edit rejected for <path>: hash #TAG is not from this session."), "see rejection_kind")
    t = st.totals(cells)
    check("totals of the call outcomes", (t["first_reply"], t["output_cap"], t["commit_sessions"],
                                          sum(t["missing"].values()), t["rejected"]) == (1, 1, 1, 2, {"edit": 1}), t)
finally:
    shutil.rmtree(root, ignore_errors=True)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
