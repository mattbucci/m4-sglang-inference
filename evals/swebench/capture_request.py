#!/usr/bin/env python3
"""A stub OpenAI endpoint that records what a scaffold sends: the system
prompt, the tool schemas and the sampling fields of its chat requests. It
answers every chat request with one short assistant message and no tool
call, so a scaffold run against it ends after one turn. No model.

    python3 evals/swebench/capture_request.py --port 23399 --out /tmp/capture &
    # point the scaffold's provider at http://127.0.0.1:23399/v1 and run it once
    # <out>/request-000.json is the first chat request body

`--tool-calls N` answers the first N requests with the same tool call
(`--call NAME JSON`, default bash `echo hi`), so the later requests show how
the scaffold puts tool calls, tool results and its own loop interrupt on the
wire.

`--error-at N MESSAGE` answers request N with an HTTP 400 in the server's
error shape, which shows what the scaffold does with that wording: end the
session, or drop old tool results and send again. omp 18.12.2 does the
second for "This model's maximum context length is 65536 tokens." and the
first for "The input (66518 tokens) is longer than the model's context
length (65536 tokens)." (give the tool calls output worth dropping, e.g.
`--tool-calls 11 --call bash '{"command":"seq 1 3000"}' --error-at 8 ...`).

`probe_cycle_break.py` builds its prompts from such a capture, so they carry
the tools and system prompt a session's requests carried.
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPLY = "Done."


def chunk(model: str, delta: dict, finish=None) -> bytes:
    body = {"id": "capture", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(body)}\n\n".encode()


def handler(out: Path, tool_calls: int = 0, call=("bash", {"command": "echo hi", "i": "probe"}), error_at=None):
    """`error_at` is (request index, message): that request gets a 400."""
    count = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, body: dict, status: int = 200):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._json({"object": "list", "data": [{"id": "capture", "object": "model"}]}
                       if self.path.rstrip("/").endswith("/models") else {"status": "ok"})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                body = json.loads(raw)
            except ValueError:
                body = {}
            if "/chat/completions" not in self.path:
                self._json({})
                return
            n = count["n"]
            (out / f"request-{n:03d}.json").write_text(json.dumps(body, indent=1))
            count["n"] += 1
            model = body.get("model") or "capture"
            if error_at and n == error_at[0]:
                self._json({"object": "error", "message": error_at[1], "type": "BadRequestError", "param": None,
                            "code": 400}, status=400)
                return
            if n < tool_calls:
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"index": 0, "id": f"call_{n}", "type": "function",
                     "function": {"name": call[0], "arguments": json.dumps(call[1])}}]}
                finish = "tool_calls"
            else:
                message, finish = {"role": "assistant", "content": REPLY}, "stop"
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(chunk(model, message))
                self.wfile.write(chunk(model, {}, finish))
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self._json({"id": "capture", "object": "chat.completion", "created": int(time.time()), "model": model,
                            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=23399)
    ap.add_argument("--out", required=True, help="directory for request-NNN.json")
    ap.add_argument("--tool-calls", type=int, default=0, help="answer the first N requests with one tool call")
    ap.add_argument("--call", nargs=2, metavar=("NAME", "JSON"), default=None, help="the tool call to answer with")
    ap.add_argument("--error-at", nargs=2, metavar=("N", "MESSAGE"), default=None,
                    help="answer request N with HTTP 400 and this error message")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    call = (a.call[0], json.loads(a.call[1])) if a.call else ("bash", {"command": "echo hi", "i": "probe"})
    print(f"capturing chat requests on 127.0.0.1:{a.port} into {out}", flush=True)
    error_at = (int(a.error_at[0]), a.error_at[1]) if a.error_at else None
    ThreadingHTTPServer(("127.0.0.1", a.port), handler(out, a.tool_calls, call, error_at)).serve_forever()


if __name__ == "__main__":
    main()
