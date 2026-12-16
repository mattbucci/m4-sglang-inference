#!/usr/bin/env python3
"""The cycle probe's request building (probe_cycle_break.py) and the capture
stub (capture_request.py) on a session laid out in a temp directory. No model.

  - a session file becomes the messages omp put on the wire: compact tool-call
    arguments, tool results as text, omp's loop interrupt as a user message
  - the cycle is located, and each variant is what its name says
  - the next turn is classified against the cycle's calls, whatever the intent
  - the stub records a request and answers with a tool call or a final reply

    python3 evals/swebench/test_cycle_probe.py
"""
import json
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_request  # noqa: E402
import probe_cycle_break as probe  # noqa: E402

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def assistant(n, name, **args):
    return {"type": "message", "message": {"role": "assistant", "content": [
        {"type": "toolCall", "id": f"c{n}", "name": name, "arguments": args}]}}


def result(n, text):
    return {"type": "message", "message": {"role": "toolResult", "toolCallId": f"c{n}",
                                           "content": [{"type": "text", "text": text}]}}


root = Path(tempfile.mkdtemp(prefix="probe-"))
try:
    print("1. a session with a two-call cycle and one of omp's interrupts")
    rows = [{"type": "session", "cwd": "/w/repo__a-1", "timestamp": "2026-12-15T16:00:00.000Z"},
            {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "Fix it."}]}},
            assistant(0, "read", path="x.py", i="look"), result(0, "x = 1")]
    for n in range(1, 9):
        if n % 2:
            rows += [assistant(n, "bash", command="git diff", i=f"Final diff {n}"), result(n, "diff --git a/x.py")]
        else:
            rows += [assistant(n, "bash", command="sed -n '35,35p' x.py", i="line"), result(n, "    x = 1")]
        if n == 4:
            rows.append({"type": "custom_message", "customType": "tool-call-loop-redirect",
                         "content": "<system-interrupt reason=\"tool_call_loop_detected\">\nstop\n</system-interrupt>"})
    path = root / "s.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    meta, turns, compacted = probe.load_session(path)
    check("the task is turn 0 and every assistant message a turn", len(turns) == 10 and turns[0]["assistant"] is None)
    wire = turns[2]["assistant"]
    check("tool-call arguments go out compact, in the order the model wrote them",
          wire["tool_calls"][0]["function"]["arguments"] == '{"command":"git diff","i":"Final diff 1"}', wire)
    check("a tool result is text with its call id", turns[2]["after"] == [
        {"role": "tool", "content": "diff --git a/x.py", "tool_call_id": "c1"}], turns[2]["after"])
    check("omp's interrupt follows the result as a user message",
          turns[5]["after"][-1]["role"] == "user" and "tool_call_loop_detected" in probe.text_of(turns[5]["after"][-1]["content"]))
    check("no compaction", compacted is False)
    start, length, period = probe.longest_stretch([t["key"] for t in turns])
    check("the cycle: from turn 2, 8 turns, period 2", (start, length, period) == (2, 8, 2), (start, length, period))

    print("2. variants")
    sets = probe.variants(meta, turns, start, period, 3)
    task = sets["as_sent"][0]
    check("the task carries omp's reminder with the session's directory and day",
          task["role"] == "user" and "/w/repo__a-1" in task["content"][0]["text"] and "2026-12-15" in task["content"][0]["text"]
          and task["content"][1]["text"] == "Fix it.")
    roles = lambda ms: "".join(m["role"][0] for m in ms)  # noqa: E731
    check("as_sent: the read, three laps, omp's interrupt where it was", roles(sets["as_sent"]) == "uat" + "atat" + "atatu" + "atat"[:4],
          roles(sets["as_sent"]))
    check("append: one user message more", roles(sets["append"]) == roles(sets["as_sent"]) + "u"
          and "tool_call_cycle_detected" in probe.text_of(sets["append"][-1]["content"]))
    check("collapse: one lap, no scaffold interrupt, then the interrupt", roles(sets["collapse"]) == "uat" + "atat" + "u"
          and "tool_call_loop_detected" not in json.dumps(sets["collapse"]), roles(sets["collapse"]))
    check("collapse_quiet: one lap and nothing after it", roles(sets["collapse_quiet"]) == "uat" + "atat")
    deep = probe.variants(meta, turns, start, period, 4)
    check("a deeper cut holds more laps as sent and the same collapse", len(deep["as_sent"]) > len(sets["as_sent"])
          and deep["collapse_quiet"] == sets["collapse_quiet"])
    one = probe.variants(meta, turns[:6], 2, 2, 2)   # ends on omp's interrupt
    check("no second interrupt after the scaffold's own", one["append"] == one["as_sent"] and one["as_sent"][-1]["role"] == "user")

    print("3. the next turn")
    keys = {t["key"] for t in turns[start:start + period]}
    call = lambda name, **args: {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]}  # noqa: E731
    check("the cycle's call again, with another intent", probe.classify(call("bash", command="git diff", i="once more"), "tool_calls", keys) == "repeat")
    check("another call", probe.classify(call("bash", command="pytest -q"), "tool_calls", keys) == "other")
    script = "python3 - <<'EOF'\nimport re\nnotes = ['FIXME', 'XXX', 'TODO']\nnotes_joined = '|'.join(notes)\n"
    skeys = {probe.session_stats.call_key("bash", {"command": "cd /work/x && " + script + "print(1)\nEOF"})}
    check("the same script with a line changed is a variant",
          probe.classify(call("bash", command="cd /work/x && " + script + "print(2)\nEOF"), "tool_calls", skeys) == "variant")
    check("another command after the same cd is another call",
          probe.classify(call("bash", command="cd /work/x && sed -n '120,130p' misc.py"), "tool_calls", skeys) == "other")
    check("a short command with an argument added is another call",
          probe.classify(call("bash", command="git diff lib/x.py"), "tool_calls", keys) == "other")
    receipt = {"calls": sorted(skeys), "variants": {"append": {"samples": [
        {"next": "other", "call": ["bash", json.dumps({"command": "cd /work/x && " + script + "print(3)\nEOF"})[:200]]},
        {"next": "other", "call": ["bash", json.dumps({"command": "git status"})]},
        {"next": "repeat", "call": ["bash", "{}"]}, {"next": "length", "call": None}]}}}
    got = probe.reclassified(receipt)["append"]
    check("a receipt's samples are told apart from the 200 characters it keeps",
          dict(got) == {"variant": 1, "other": 1, "repeat": 1, "length": 1}, dict(got))
    check("a row reads repeat / variant / other / end", probe.cells_of(got) == "1 / 1 / 1 / 1", probe.cells_of(got))
    check("no call ends the turn", probe.classify({"content": "Done."}, "stop", keys) == "end")
    check("a reply cut at the output cap", probe.classify({"content": "Let me think"}, "length", keys) == "length")

    print("4. the capture stub")
    server = ThreadingHTTPServer(("127.0.0.1", 0), capture_request.handler(root / "cap", tool_calls=1))
    (root / "cap").mkdir()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"

    def post(body):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.read().decode()

    first = json.loads(post({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function"}]}))
    check("the first reply is the scripted tool call", first["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "bash"
          and first["choices"][0]["finish_reason"] == "tool_calls")
    stream = post({"model": "m", "stream": True, "messages": []})
    check("the next is a final reply, streamed when asked", '"content": "Done."' in stream and stream.rstrip().endswith("data: [DONE]"))
    saved = json.loads((root / "cap" / "request-000.json").read_text())
    check("each request body is saved in order", saved["messages"][0]["content"] == "hi" and (root / "cap" / "request-001.json").is_file())
    server.shutdown()

    server = ThreadingHTTPServer(("127.0.0.1", 0), capture_request.handler(root / "err", tool_calls=3, error_at=(1, "too long")))
    (root / "err").mkdir()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    post({"model": "m", "messages": []})
    try:
        post({"model": "m", "messages": []})
        refused = None
    except urllib.error.HTTPError as e:
        refused = (e.code, json.loads(e.read()))
    check("--error-at answers that request with a 400 in the server's error shape",
          refused is not None and refused[0] == 400 and refused[1] == {"object": "error", "message": "too long",
                                                                       "type": "BadRequestError", "param": None, "code": 400}, refused)
    check("and the requests after it as scripted", "tool_calls" in post({"model": "m", "messages": []}))
    server.shutdown()

    print("5. the captured omp request")
    fixture = json.loads((Path(__file__).resolve().parent / "omp-request-18.12.2.json").read_text())
    body = probe.request_body(fixture, [{"role": "user", "content": "hi"}], 64)
    check("a sample carries omp's tools and system prompt, unstreamed, thinking off in the template kwargs",
          body["messages"][0] == {"role": "system", "content": fixture["system"]} and body["tools"] == fixture["tools"]
          and body["stream"] is False and "stream_options" not in body and body["max_completion_tokens"] == 64
          and body["chat_template_kwargs"] == {"preserve_thinking": True, "enable_thinking": False}
          and body["model"] == fixture["fields"]["model"], {k: v for k, v in body.items() if k not in ("messages", "tools")})
    other = probe.request_body(fixture, [], 64, model="qwen4-fp8", thinking="leave")
    check("for another server: its model name, and omp's own thinking fields",
          other["model"] == "qwen4-fp8" and other["chat_template_kwargs"] == fixture["fields"]["chat_template_kwargs"]
          and other["enable_thinking"] is False, {k: v for k, v in other.items() if k not in ("messages", "tools")})
    server = ThreadingHTTPServer(("127.0.0.1", 0), capture_request.handler(root / "ask"))
    (root / "ask").mkdir()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    message, finish, _ = probe.ask(f"http://127.0.0.1:{server.server_address[1]}/", fixture, [{"role": "user", "content": "hi"}], 64, 10)
    check("ask posts it and returns the reply", message.get("content") == "Done." and finish == "stop"
          and json.loads((root / "ask" / "request-000.json").read_text())["messages"][-1]["content"] == "hi")
    server.shutdown()
    names = [t["function"]["name"] for t in fixture["tools"]]
    check("the fixture holds the cell's tools and a system prompt", names == ["read", "bash", "edit", "eval", "glob", "grep", "wait", "todo", "write"]
          and len(fixture["system"]) > 1000, names)
    check("omp sends no sampling fields", not {"temperature", "top_p", "top_k"} & set(fixture["fields"]), fixture["fields"])
finally:
    shutil.rmtree(root, ignore_errors=True)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
