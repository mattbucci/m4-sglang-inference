import json, random, sys, time, urllib.request, hashlib
WORDS = "river stone lantern copper meadow orbit violet harbor ember canyon quartz willow signal marble thunder falcon cedar prism glacier saffron beacon".split()
def run(port, model, words, seed):
    rng = random.Random(seed); text = f"Notes {seed}: " + " ".join(rng.choice(WORDS) for _ in range(words)) + "\n\nWhich word appears most often above? Answer in one sentence."
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 48, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0, first, out, usage = time.time(), None, [], None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            d = json.loads(line[6:]); usage = d.get("usage") or usage
            for c in d.get("choices", []):
                p = c.get("delta", {}).get("content") or c.get("delta", {}).get("reasoning_content")
                if p: first = first or time.time() - t0; out.append(p)
    return {"prompt_tokens": usage and usage["prompt_tokens"], "ttft_s": round(first, 3), "text_sha": hashlib.sha1("".join(out).encode()).hexdigest()[:12]}
model = json.load(urllib.request.urlopen("http://127.0.0.1:23334/v1/models"))["data"][0]["id"]
rows = []
for words, seed in ((300, 1), (6000, 2), (12000, 3), (21000, 4), (6000, 5), (12000, 6), (21000, 7)):
    r = run(23334, model, words, seed); r["seed"] = seed; rows.append(r); print(json.dumps(r), flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
