#!/usr/bin/env python3
"""Do several conversations taking turns each keep their prefix cache?

N conversations, each opening with its own document of about --tokens tokens,
take turns for --turns rounds: A1 B1 C1, A2 B2 C2, ... A follow-up that reuses
its conversation's history answers in about the time of its new tokens; one
that lost it pays the whole history again. Reports time to first token per
turn and the ratio of the mean follow-up to the mean opening turn. With
--concurrent the conversations of a round are sent at once.

  python scripts/eval/probe_interleaved_sessions.py --port 23334 --sessions 3 \
      --tokens 8000 --turns 3 --out <json>

The answers also check each conversation stays its own: every document hides
a different code word, asked for on the last turn.
"""
import argparse
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

WORDS = (
    "river stone lantern copper meadow orbit violet harbor ember canyon quartz "
    "willow signal marble thunder falcon cedar prism glacier saffron beacon"
).split()
CODES = ["HERON-41", "MAPLE-77", "COBALT-23", "TUNDRA-58", "QUARTZ-90", "EMBER-16"]


def document(i, tokens, seed):
    rng = random.Random(seed * 7919 + i)
    words = [rng.choice(WORDS) for _ in range(int(tokens / 1.3))]
    words.insert(len(words) // 2, f"(The code word of this document is {CODES[i % len(CODES)]}.)")
    return f"Document {i} ({rng.random():.6f}):\n" + " ".join(words)


def chat(port, model, messages, max_tokens):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens,
                       "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0, first, text = time.time(), None, []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0].get("delta", {})
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                first = first or time.time() - t0
                if delta.get("content"):
                    text.append(delta["content"])
    return {"ttft_s": round(first or time.time() - t0, 2), "total_s": round(time.time() - t0, 2), "text": "".join(text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=8000)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=600,
                    help="per turn; thinking models spend most of it before the answer")
    ap.add_argument("--concurrent", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--gate", action="store_true",
                    help="print a VERDICT line and exit 1 unless follow-ups keep their cache")
    a = ap.parse_args()
    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    history = [[{"role": "user", "content": document(i, a.tokens, a.seed) + "\n\nReply with the single word: ready"}]
               for i in range(a.sessions)]
    rows = []
    for turn in range(a.turns):
        last = turn == a.turns - 1
        if turn:
            for i in range(a.sessions):
                q = "What is the code word of the document? Reply with the code word only." if last \
                    else f"Reply with the single word: turn{turn}"
                history[i].append({"role": "user", "content": q})

        def one(i):
            return i, chat(a.port, model, history[i], a.max_tokens)

        if a.concurrent:
            with ThreadPoolExecutor(a.sessions) as pool:
                results = list(pool.map(one, range(a.sessions)))
        else:
            results = [one(i) for i in range(a.sessions)]
        for i, res in results:
            history[i].append({"role": "assistant", "content": res["text"]})
            row = {"turn": turn + 1, "session": i, "ttft_s": res["ttft_s"], "total_s": res["total_s"]}
            if last and turn:
                row["code_word_ok"] = CODES[i % len(CODES)] in res["text"]
                row["answer"] = res["text"][:80]
            rows.append(row)
            print(row, flush=True)
    opening = [r["ttft_s"] for r in rows if r["turn"] == 1]
    follow = [r["ttft_s"] for r in rows if r["turn"] > 1]
    out = {
        "model": model, "sessions": a.sessions, "document_tokens_target": a.tokens, "turns": a.turns,
        "concurrent": a.concurrent,
        "opening_ttft_mean_s": round(sum(opening) / len(opening), 2),
        "followup_ttft_mean_s": round(sum(follow) / len(follow), 2) if follow else None,
        "followup_ttft_max_s": max(follow) if follow else None,
        "code_words_ok": all(r.get("code_word_ok", True) for r in rows),
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
    if a.gate:
        # A follow-up that kept its history pays its new tokens only; one that
        # lost it pays the document again, about the opening turn's time.
        kept = bool(follow) and out["followup_ttft_max_s"] <= 0.25 * out["opening_ttft_mean_s"]
        verdict = "STRONG" if kept and out["code_words_ok"] else "WEAK"
        print(f"VERDICT: {verdict} ({a.sessions} conversations, worst follow-up {out['followup_ttft_max_s']} s, "
              f"opening {out['opening_ttft_mean_s']} s, code words {'ok' if out['code_words_ok'] else 'wrong'})")
        raise SystemExit(0 if verdict == "STRONG" else 1)


if __name__ == "__main__":
    main()
