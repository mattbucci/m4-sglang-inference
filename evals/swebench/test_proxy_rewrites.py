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
    for k in ("KEEP_THINKING", "INTENT_LAST", "SAMPLING_DEFAULTS"):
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

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
