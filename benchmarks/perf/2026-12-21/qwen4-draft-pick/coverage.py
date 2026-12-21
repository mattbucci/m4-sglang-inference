"""Share of the tokens omp agent turns generated that a short list of token ids would cover.

Archived sessions (evals/swebench/runs/<run>/sessions): each assistant turn's text, thinking and tool
calls, tokenized with the model's tokenizer, against (a) the tokens of the task and of the turns before
it plus the N most frequent generated tokens of the other half of the sessions, and (b) those earlier
tokens plus every token id below N, which needs no corpus. The system prompt and the tool definitions
are not counted among a turn's earlier tokens, and special tokens are not in the text.

  python coverage.py <run dir> [<run dir> ...]   (sglang-101 env)
"""
import json, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "evals" / "swebench"))
import probe_cycle_break as pcb
from transformers import AutoTokenizer
import glob, os
M = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/")))[0]
tok = AutoTokenizer.from_pretrained(M)

def text_of(msg):
    c = msg.get("content")
    out = []
    if isinstance(c, str):
        out.append(c)
    elif isinstance(c, list):
        for part in c:
            if isinstance(part, dict):
                for k in ("text", "thinking", "content"):
                    v = part.get(k)
                    if isinstance(v, str):
                        out.append(v)
                if part.get("type") in ("toolCall", "tool_use", "tool_call"):
                    out.append(json.dumps(part.get("arguments") or part.get("input") or {}))
    for tc in msg.get("tool_calls") or []:
        out.append(json.dumps(tc.get("function") or tc))
    return "\n".join(out)

sessions = []
for run in sys.argv[1:]:
    for d in sorted((Path(run) / "sessions").iterdir()):
        files = sorted(d.glob("*.jsonl"))
        if not files:
            continue
        meta, turns, compacted = pcb.load_session(files[-1])
        if compacted or len(turns) < 3:
            continue
        rows = []   # (prompt token set so far, generated ids)
        seen = set(tok.encode(text_of(turns[0]["after"][0]), add_special_tokens=False))
        for t in turns[1:]:
            a = t.get("assistant")
            if a:
                ids = tok.encode(text_of(a), add_special_tokens=False)
                rows.append((set(seen), ids))
                seen.update(ids)
            for m in t.get("after") or []:
                seen.update(tok.encode(text_of(m), add_special_tokens=False))
        sessions.append(rows)
print(f"{len(sessions)} sessions, {sum(len(ids) for s in sessions for _, ids in s)} generated tokens", flush=True)
half = len(sessions) // 2
for name, train, test in (("first half frequent, second tested", sessions[:half], sessions[half:]),
                          ("second half frequent, first tested", sessions[half:], sessions[:half])):
    freq = collections.Counter(i for s in train for _, ids in s for i in ids)
    total = sum(len(ids) for s in test for _, ids in s)
    print(name)
    for n in (0, 2000, 4000, 8000, 16000, 32000):
        top = {i for i, _ in freq.most_common(n)}
        hit = sum(1 for s in test for seen, ids in s for i in ids if i in seen or i in top)
        size = sum(len(seen | top) for s in test for seen, _ in s) / max(1, sum(1 for s in test for _ in s))
        print(f"  prompt tokens + top {n:>5}: {100 * hit / total:6.2f} % of generated tokens, shortlist of {size:,.0f} tokens on average")

total = sum(len(ids) for s_ in sessions for _, ids in s_)
print("prompt tokens + every token id below N (no corpus)")
for n in (0, 8000, 16000, 32000, 64000, 100000):
    hit = sum(1 for s_ in sessions for seen, ids in s_ for i in ids if i in seen or i < n)
    alone = sum(1 for s_ in sessions for seen, ids in s_ for i in ids if i < n)
    print(f"  ids below {n:>6}: {100 * hit / total:6.2f} % with the prompt's tokens, {100 * alone / total:6.2f} % alone")
import statistics
ids_all = [i for s_ in sessions for _, ids in s_ for i in ids]
qs = statistics.quantiles(ids_all, n=100)
print("generated token id percentiles: 50 %", qs[49], "90 %", qs[89], "99 %", qs[98], "max", max(ids_all))
