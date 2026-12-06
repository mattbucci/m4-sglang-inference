"""Chat-mode HumanEval as eval_and_chart.py grades it, keeping each raw reply and the failure.
   python he_chat_dump.py <port> <out.json> [n]"""
import json, sys, traceback
sys.path.insert(0, "scripts/eval")
import eval_and_chart as ec
from datasets import load_dataset
port, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20
rows = []
for item in list(load_dataset("openai/openai_humaneval", split="test"))[:n]:
    r = ec._post(f"http://localhost:{port}/v1/chat/completions", {"model": "default", "messages": [{"role": "user",
        "content": f"{ec._HUMANEVAL_CHAT_INSTRUCTION}\n\n```python\n{item['prompt']}```"}], "max_tokens": 4096, "temperature": 0}, timeout=900)
    raw = r["choices"][0]["message"]["content"] or ""
    comp = ec._indent_chat_body(ec._strip_chat_code(raw), item["prompt"])
    err = None
    try:
        g = {}; exec(item["prompt"] + comp + "\n" + item["test"], g); g["check"](g[item["entry_point"]])
    except BaseException as e:
        err = f"{type(e).__name__}: {e}"[:200]
    rows.append({"task": item["task_id"], "passed": err is None, "error": err, "finish": r["choices"][0]["finish_reason"], "raw": raw, "graded": comp})
    print(item["task_id"], "PASS" if err is None else err, flush=True)
json.dump(rows, open(out, "w"), indent=1)
print(sum(r["passed"] for r in rows), "/", len(rows))
