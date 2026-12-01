#!/usr/bin/env python3
"""Time a reply outside thinking blocks (the rows LoopCD guides) on a running inkling2 server.

Greedy; the reply thinks first (reasoning_effort does not switch thinking off on this server), then
answers. Thinking and answer chunks are timed apart: answer rows are the ones LoopCD guides.

  python guided_reply.py --tag hidden --out guided-hidden.json
"""
import argparse
import json
import time
import urllib.request

PROMPTS = [
    "Write the numbers from one to one hundred and fifty in English words, one per line. Output only the list.",
    "Print the full text of a Python implementation of quicksort, mergesort and heapsort, each as its own "
    "function with a short docstring. Code only.",
]


def run(port, prompt, tokens):
    body = {
        "model": "inkling2", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
        "max_tokens": tokens, "stream": True, "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    # The stream carries one chunk per token; content chunks are the rows LoopCD guides.
    start, stamps, text, usage = time.time(), {"reasoning_content": [], "content": []}, [], None
    with urllib.request.urlopen(req, timeout=900) as resp:
        for line in resp:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                for kind in stamps:
                    if choice.get("delta", {}).get(kind):
                        stamps[kind].append(time.time())
                        if kind == "content":
                            text.append(choice["delta"][kind])
    rate = lambda t: round((len(t) - 1) / (t[-1] - t[0]), 2) if len(t) > 8 else None
    return {"prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "ttft_s": round(stamps["reasoning_content"][0] - start, 2) if stamps["reasoning_content"] else None,
            "thinking_chunks": len(stamps["reasoning_content"]), "thinking_tok_s": rate(stamps["reasoning_content"]),
            "answer_chunks": len(stamps["content"]), "answer_tok_s": rate(stamps["content"]), "text": "".join(text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--tokens", type=int, default=2200)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [run(a.port, p, a.tokens) for p in PROMPTS for _ in range(2)]
    for r in rows:
        print(a.tag, r["completion_tokens"], r["thinking_chunks"], r["thinking_tok_s"], r["answer_chunks"], r["answer_tok_s"], flush=True)
    json.dump({"tag": a.tag, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
