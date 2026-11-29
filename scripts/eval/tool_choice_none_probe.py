#!/usr/bin/env python3
"""oh-my-pi handoff under tool_choice "none": prefix reuse and handoff quality.

omp 18.12.2 compacts a session with a handoff: the same system prompt, tools and
messages plus a handoff instruction, sent with `tool_choice: "none"`. Upstream
`serving_chat.py` drops the tools from the template under "none", so the rendered
prompt diverges where the tools block starts and the request misses the cached
conversation. Adapted from the R9700's tool_choice_none_{prefix,handoff}_probe.py.

  prefix   one agent turn (tool_choice auto, 64 tokens) primes the conversation, then the
           handoff request under "none": prompt tokens, cached tokens, time to first token.
  handoff  N handoffs under "none" on the same prefix: structured (## Goal ... ## Next Steps),
           tool-call markup in the text, length stops, loops.

Needs a server started with --enable-cache-report. Sends no sampling fields, as omp
does, so the checkpoint's generation config applies.

usage: tool_choice_none_probe.py --port 23334 --session S.jsonl --tokens 30000 \
           [--mode prefix|handoff|both] [--samples 4] [--chat-template-kwargs JSON] [--out out.json]
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKUP = ("<tool_call>", "</tool_call>", "<function=", "<|tool_call", "[TOOL_CALLS]", "<|")


def load_messages(session: Path):
    """omp session rows -> OpenAI chat messages, in order, with the tool names seen."""
    msgs, names = [], set()
    for line in session.open():
        d = json.loads(line)
        m = d.get("message") or {}
        role = m.get("role")
        if role == "user":
            c = m["content"]
            msgs.append({"role": "user", "content": c if isinstance(c, str)
                         else "".join(p.get("text", "") for p in c)})
        elif role == "assistant":
            calls = [{"id": p["id"], "type": "function",
                      "function": {"name": p["name"], "arguments": json.dumps(p["arguments"])}}
                     for p in m["content"] if p.get("type") == "toolCall"]
            names.update(c["function"]["name"] for c in calls)
            a = {"role": "assistant",
                 "content": "".join(p.get("text", "") for p in m["content"] if p.get("type") == "text") or None,
                 "reasoning_content": "".join(p.get("thinking", "") for p in m["content"]
                                              if p.get("type") == "thinking") or None}
            if calls:
                a["tool_calls"] = calls
            msgs.append(a)
        elif role == "toolResult":
            msgs.append({"role": "tool", "tool_call_id": m["toolCallId"],
                         "content": "".join(p.get("text", "") for p in m["content"]
                                            if p.get("type") == "text")[:6000]})
    return msgs, names


def post(port, body, stream):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=7200)


def tokenize(port, model, msgs, tools):
    """Prompt length of a message list, through a 1-token request (cache-friendly)."""
    body = {"model": model, "messages": msgs, "tools": tools, "tool_choice": "auto", "max_tokens": 1}
    if CTK:
        body["chat_template_kwargs"] = CTK
    body.update(EXTRA)
    return json.load(post(port, body, False))["usage"]["prompt_tokens"]


def cut_to_tokens(port, model, base, rest, tools, target):
    """Longest prefix of `rest` ending on a tool result whose prompt is <= target tokens
    (character estimate first, then one server count to confirm)."""
    ends = [i for i, m in enumerate(rest, 1)
            if m["role"] == "tool" and (i == len(rest) or rest[i]["role"] != "tool")]
    chars, best = 0, None
    for i in ends:
        chars = sum(len(json.dumps(m)) for m in rest[:i])
        if chars / 3.2 > target:
            break
        best = i
    if best is None:
        best = ends[0]
    while True:
        n = tokenize(port, model, base + rest[:best], tools)
        if n <= target or best == ends[0]:
            return rest[:best], n
        best = max(e for e in ends if e < best)


CTK = {}
EXTRA = {}


def stream_call(port, model, msgs, tools, tool_choice, max_tokens):
    body = {"model": model, "messages": msgs, "tools": tools, "tool_choice": tool_choice,
            "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    if CTK:
        body["chat_template_kwargs"] = CTK
    t0, ttft, usage, text, finish = time.time(), None, None, [], None
    thinking = []
    with post(port, body, True) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                if ttft is None and (delta.get("content") or delta.get("reasoning_content")
                                     or delta.get("tool_calls")):
                    ttft = time.time() - t0
                if delta.get("content"):
                    text.append(delta["content"])
                if delta.get("reasoning_content"):
                    thinking.append(delta["reasoning_content"])
                finish = ch.get("finish_reason") or finish
            if d.get("usage"):
                usage = d["usage"]
    return {"prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": usage["completion_tokens"],
            "ttft_s": round(ttft, 2) if ttft is not None else None,
            "wall_s": round(time.time() - t0, 2), "finish": finish, "content": "".join(text),
            "reasoning": "".join(thinking)}


def grade(c):
    loop = (len(c) > 600 and any(c.count(c[k:k + 60]) >= 5 for k in range(0, len(c) - 60, 200)))
    # Empty means no answer text; a sample may still have spent its budget thinking.
    return {"structured": "## Goal" in c and "## Next Steps" in c,
            "markup": any(t in c for t in MARKUP), "loop": loop, "empty": not c.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--session", required=True)
    ap.add_argument("--tokens", type=int, default=30000, help="target conversation length")
    ap.add_argument("--mode", choices=("prefix", "handoff", "both"), default="both")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=8192, help="handoff output cap")
    ap.add_argument("--handoff-prompt", default=str(HERE / "omp_handoff_prompt.txt"))
    ap.add_argument("--chat-template-kwargs", default="{}",
                    help='JSON sent on every request, e.g. {"preserve_thinking": true}')
    ap.add_argument("--extra", default="{}", help='JSON merged into the handoff requests, e.g. {"temperature": 0.7}')
    ap.add_argument("--fill-reasoning", default="",
                    help="reasoning text given to every assistant turn that has none (a session recorded "
                         "with thinking off carries no reasoning for a template to drop)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out")
    a = ap.parse_args()
    CTK.update(json.loads(a.chat_template_kwargs))
    EXTRA.update(json.loads(a.extra))

    model = json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models"))["data"][0]["id"]
    rest, names = load_messages(Path(a.session))
    if a.fill_reasoning:
        for m in rest:
            if m["role"] == "assistant" and not m.get("reasoning_content"):
                m["reasoning_content"] = a.fill_reasoning
    schema = {"type": "object", "properties": {"command": {"type": "string"}, "path": {"type": "string"},
                                               "pattern": {"type": "string"}, "content": {"type": "string"}}}
    tools = [{"type": "function", "function": {"name": n, "description": f"The {n} tool.", "parameters": schema}}
             for n in sorted(names)]
    # A fresh system prompt per run keeps an earlier run's cache out of the measurement.
    base = [{"role": "system", "content": f"You are a coding agent. Use the tools to inspect and edit the "
                                          f"repository. Run {time.time():.0f}."}]
    conv, n_conv = cut_to_tokens(a.port, model, base, rest, tools, a.tokens)
    msgs = base + conv
    handoff = msgs + [{"role": "user", "content": Path(a.handoff_prompt).read_text()}]
    rec = {"tag": a.tag, "model": model, "chat_template_kwargs": CTK, "fill_reasoning": a.fill_reasoning,
           "session": a.session, "messages": len(msgs), "tools": len(tools),
           "conversation_tokens": n_conv}
    print(f"{model}: {len(msgs)} messages, {len(tools)} tools, {n_conv} conversation tokens", flush=True)

    if a.mode in ("prefix", "both"):
        # The 1-token sizing calls above already prefilled `msgs`; the agent turn reads it back.
        turn = stream_call(a.port, model, msgs, tools, "auto", 64)
        comp = stream_call(a.port, model, handoff, tools, "none", 64)
        rec["prefix"] = {"agent_turn_auto": {k: v for k, v in turn.items() if k != "content"},
                         "handoff_none": {k: v for k, v in comp.items() if k != "content"}}
        print("agent turn (auto):", rec["prefix"]["agent_turn_auto"], flush=True)
        print("handoff   (none):", rec["prefix"]["handoff_none"], flush=True)

    if a.mode in ("handoff", "both"):
        rows, tally = [], {"structured": 0, "markup": 0, "loop": 0, "empty": 0, "length": 0}
        for i in range(a.samples):
            r = stream_call(a.port, model, handoff, tools, "none", a.max_tokens)
            g = grade(r["content"])
            for k in ("structured", "markup", "loop", "empty"):
                tally[k] += g[k]
            tally["length"] += r["finish"] == "length"
            rows.append({**r, **g})
            print(i, r["finish"], r["prompt_tokens"], r["cached_tokens"], r["completion_tokens"], r["ttft_s"],
                  {k: v for k, v in g.items() if v}, repr(r["content"][:90]), flush=True)
        rec["handoff"] = {"samples": rows, "tally": tally}
        print("RESULT", json.dumps(tally), flush=True)

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
