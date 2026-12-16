#!/usr/bin/env python3
"""Request rewrites of the harness proxy (no_thinking_proxy.py), no server:
thinking forced off by default and left alone with KEEP_THINKING=1; INTENT_LAST
moves omp's metadata keys last in every tool schema in both modes.

    python3 evals/swebench/test_proxy_rewrites.py
"""
import importlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def proxy(**env):
    for k in ("KEEP_THINKING", "INTENT_LAST", "SAMPLING_DEFAULTS", "CYCLE_INTERRUPT", "CYCLE_LAPS", "CYCLE_MIN_PERIOD"):
        os.environ.pop(k, None)
    os.environ.update(env)
    import no_thinking_proxy
    return importlib.reload(no_thinking_proxy)


def body():
    return json.dumps({
        "model": "m", "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {
            "type": "object",
            "properties": {"i": {"type": "string"}, "command": {"type": "string"}, "timeout": {"type": "number"}},
            "required": ["i", "command"]}}}],
    }).encode()


def rewrite(p):
    return json.loads(p._inject_no_thinking(body()))


out = rewrite(proxy())
check("default: thinking forced off", out.get("chat_template_kwargs") == {"enable_thinking": False}, out.get("chat_template_kwargs"))
params = out["tools"][0]["function"]["parameters"]
check("default: tool schema untouched", list(params["properties"]) == ["i", "command", "timeout"])

out = rewrite(proxy(KEEP_THINKING="1"))
check("KEEP_THINKING: nothing about thinking on the wire", "chat_template_kwargs" not in out, out.get("chat_template_kwargs"))

out = rewrite(proxy(KEEP_THINKING="1", INTENT_LAST="1"))
params = out["tools"][0]["function"]["parameters"]
check("KEEP_THINKING + INTENT_LAST: intent key moves last", list(params["properties"])[-1] == "i" and params["required"][-1] == "i",
      (list(params["properties"]), params["required"]))
check("KEEP_THINKING + INTENT_LAST: still no thinking field", "chat_template_kwargs" not in out)

out = rewrite(proxy(INTENT_LAST="1"))
params = out["tools"][0]["function"]["parameters"]
check("INTENT_LAST: intent key moves last, thinking off", list(params["properties"])[-1] == "i"
      and out["chat_template_kwargs"] == {"enable_thinking": False})

p = proxy(KEEP_THINKING="1")
kept = json.loads(p._inject_no_thinking(json.dumps({"messages": [], "chat_template_kwargs": {"enable_thinking": True}}).encode()))
check("KEEP_THINKING: a client's own setting passes through", kept["chat_template_kwargs"] == {"enable_thinking": True})
check("a body that is not JSON passes through", p._inject_no_thinking(b"not json") == b"not json")

# Tool-call cycles: the same two to four calls made over and over with the same results.
def turn(n, name, result, **args):
    return [{"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": f"c{n}", "content": result}]


def conversation(*turns):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "fix it"}]
    for t in turns:
        msgs += t
    return msgs


def diff(n, **kw):
    return turn(n, "bash", "diff --git a/x.py", command="git diff", i=kw.get("i", "Final diff"))


def sed(n, result="    x = 1"):
    return turn(n, "bash", result, command="sed -n '35,35p' x.py", i=f"line {n}")


p = proxy(CYCLE_INTERRUPT="1")
loop = conversation(turn(0, "read", "...", path="x.py"), diff(1), sed(2), diff(3), sed(4), diff(5, i="Check diff"), sed(6))
found = p.find_cycle(loop)
check("a two-call cycle of three laps is found, whatever the intent text", found and found[:2] == (2, 3), found and found[:2])
payload = {"messages": list(loop)}
check("the request gets an interrupt after the last result",
      p._interrupt_cycle(payload) and payload["messages"][-1]["role"] == "user"
      and "tool_call_cycle_detected" in payload["messages"][-1]["content"]
      and "git diff" in payload["messages"][-1]["content"] and len(payload["messages"]) == len(loop) + 1)
check("the count starts again after an interrupt", p.find_cycle(payload["messages"] + diff(7) + sed(8)) is None)
check("two laps are not a cycle yet", p.find_cycle(conversation(diff(1), sed(2), diff(3), sed(4))) is None)
check("a result that changes is progress, not a cycle",
      p.find_cycle(conversation(diff(1), sed(2, "x = 1"), diff(3), sed(4, "x = 2"), diff(5), sed(6, "x = 3"))) is None)
timed = conversation(*[x for n in range(3) for x in (
    diff(2 * n), turn(2 * n + 1, "bash", f"4 passed in 1.{n}4s\n[raw output: artifact://{250 + n}]\nWall time: 1.{n} seconds",
                      command="pytest -q"))])
check("a test run that differs only by its duration is the same result", (p.find_cycle(timed) or (0, 0))[:2] == (2, 3))
counted = conversation(*[x for n in range(3) for x in (diff(2 * n), turn(2 * n + 1, "bash", f"{3 - n} failed in 1.2s", command="pytest -q"))])
check("a test count that changes is progress", p.find_cycle(counted) is None)
same = conversation(*[diff(n) for n in range(8)])
check("one call repeated is left to the scaffold's own guard", p.find_cycle(same) is None)
three = conversation(*[t for n in range(3) for t in (diff(3 * n), sed(3 * n + 1), turn(3 * n + 2, "bash", "ok", command="ls"))])
check("a three-call cycle", (p.find_cycle(three) or (0, 0))[:2] == (3, 3))
check("a request that does not end in a tool result is left alone",
      not p._interrupt_cycle({"messages": loop + [{"role": "user", "content": "go on"}]}))
out = json.loads(p._inject_no_thinking(json.dumps({"messages": loop}).encode()))
check("CYCLE_INTERRUPT=1: the forwarded body carries it", out["messages"][-1]["role"] == "user" and len(out["messages"]) == len(loop) + 1)
out = json.loads(proxy()._inject_no_thinking(json.dumps({"messages": loop}).encode()))
check("default: the conversation is forwarded as sent", out["messages"] == loop)
check("CYCLE_LAPS raises the bar", proxy(CYCLE_INTERRUPT="1", CYCLE_LAPS="4").find_cycle(loop) is None)
p1 = proxy(CYCLE_INTERRUPT="1", CYCLE_MIN_PERIOD="1")
found = p1.find_cycle(same)
check("CYCLE_MIN_PERIOD=1: one call repeated is a cycle of period 1", found and found[:2] == (1, 8), found and found[:2])
check("two repeats of one call are not", p1.find_cycle(conversation(diff(1), diff(2))) is None)
check("one call whose result changes is not",
      p1.find_cycle(conversation(sed(1, "x = 1"), sed(2, "x = 2"), sed(3, "x = 3"))) is None)
check("a two-call cycle is still found as period 2", (p1.find_cycle(loop) or (0, 0))[:2] == (2, 3))
text = p1.cycle_interrupt_text(*found)
check("the interrupt names the one call", "the same tool call 8 times" in text and "NEVER make this call again" in text, text[:160])
check("and the plural for a longer lap", "the same 2 tool calls 3 times" in p1.cycle_interrupt_text(*p1.find_cycle(loop)))

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
