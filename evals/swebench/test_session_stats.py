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
finally:
    shutil.rmtree(root, ignore_errors=True)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
