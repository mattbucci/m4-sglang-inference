#!/usr/bin/env python3
"""Does a model that is repeating tool calls stop when the conversation changes?

Takes archived omp sessions that ended in a call cycle, rebuilds the chat
request as omp sent it at a turn inside the cycle, and samples the model's
next turn N times for each way of presenting that conversation:

  as_sent         the conversation as it was, omp's own loop interrupts included
  append          the same with an interrupt appended after the last tool result
                  (what CYCLE_INTERRUPT=1 on the eval proxy does). A conversation
                  that already ends in the scaffold's own interrupt gets none, as
                  from the proxy: the arm is then the `as_sent` request again, and
                  the output marks it `= as_sent`
  collapse        the repeated laps taken out: the cycle's first lap, then the
                  interrupt
  collapse_quiet  the first lap only, no interrupt: the model's own rate of
                  starting the second lap

and counts what the next turn is: a call of the cycle again (`repeat`), another
call (`other`), or no call (`end`). A model whose repeats come from the repeats
it reads in its own context stops under `collapse` and not under `append`; one
that repeats from the first lap on does not stop under any of them.

Requests carry the tools, system prompt and fields of a captured omp request
(`omp-request-18.12.2.json`, capture_request.py) and no sampling fields, so the
server's generation config decodes them, as in a cell.

    python3 evals/swebench/probe_cycle_break.py runs/<cell> --dry-run     # no server: what would be sent
    python3 evals/swebench/probe_cycle_break.py runs/<cell> --out probe.json
        [--port 23334] [--samples 10] [--laps 6] [--instances a b ...]

The server must hold the session's context (launch it at the cell's CTX).

Another build of the model can be sampled on the same conversations, which
tells the checkpoint apart from the conversation: `--base-url` and `--model`
name its server, and `--thinking leave` sends omp's own fields (a top-level
`enable_thinking: false`) for a server that refuses the template kwarg.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import no_thinking_proxy as proxy  # noqa: E402
import session_stats  # noqa: E402

VARIANTS = ("as_sent", "append", "collapse", "collapse_quiet")
INTERRUPT = "<system-interrupt"


def compact(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text") or "" for p in content or [] if isinstance(p, dict) and p.get("type") == "text")


def load_session(path: Path) -> tuple[dict, list[dict], bool]:
    """(session row, turns, compacted). A turn is {"key", "assistant", "after"}:
    the assistant message in wire form and what followed it before the next
    assistant message (tool results, omp's interrupts). turns[0] is the task:
    key None, assistant None, after = [the user message]."""
    meta, turns, compacted = {}, [{"key": None, "assistant": None, "after": []}], False
    for line in path.open(errors="replace"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        kind = row.get("type")
        if kind == "session":
            meta = row
        elif kind == "compaction":
            compacted = True
        elif kind == "custom_message":
            turns[-1]["after"].append({"role": "user", "content": [{"type": "text", "text": row.get("content") or ""}]})
        m = row.get("message")
        if not isinstance(m, dict):
            continue
        if m.get("role") == "user":
            turns[-1]["after"].append({"role": "user", "content": m.get("content")})
        elif m.get("role") == "assistant":
            blocks = [b for b in m.get("content") or [] if isinstance(b, dict)]
            calls = [b for b in blocks if b.get("type") == "toolCall"]
            wire = {"role": "assistant", "content": "".join(b.get("text") or "" for b in blocks if b.get("type") == "text")}
            if calls:
                wire["tool_calls"] = [{"id": b.get("id"), "type": "function",
                                       "function": {"name": b.get("name"), "arguments": compact(b.get("arguments") or {})}}
                                      for b in calls]
            key = "|".join(sorted(session_stats.call_key(b.get("name") or "?", b.get("arguments") or {}) for b in calls))
            turns.append({"key": key, "assistant": wire, "after": []})
        elif m.get("role") == "toolResult":
            turns[-1]["after"].append({"role": "tool", "content": text_of(m.get("content")), "tool_call_id": m.get("toolCallId")})
    return meta, turns, compacted


def longest_stretch(keys: list) -> tuple[int, int, int]:
    """(start, length, period) of the longest stretch in which every turn's
    calls equal those `period` turns earlier, the shortest period first."""
    best = (0, 0, 0)
    for period in range(1, session_stats.MAX_PERIOD + 1):
        run = 0
        for i in range(period, len(keys)):
            run = run + 1 if keys[i] and keys[i] == keys[i - period] else 0
            if run >= period and run + period > best[1]:
                best = (i - run - period + 1, run + period, period)
    return best


def reminder(meta: dict) -> dict:
    """The part omp puts in front of the task at request time."""
    day = (meta.get("timestamp") or "")[:10]
    return {"type": "text", "text": f"<system-reminder>\nToday: {day}; current working directory: '{meta.get('cwd')}'. "
                                    "Do not repeat this information in your reply.\n</system-reminder>"}


def flatten(turns: list[dict], keep_interrupts=True) -> list[dict]:
    out = []
    for t in turns:
        if t["assistant"]:
            out.append(t["assistant"])
        out += [m for m in t["after"] if keep_interrupts or not (m["role"] == "user" and INTERRUPT in text_of(m["content"]))]
    return out


def variants(meta: dict, turns: list[dict], start: int, period: int, laps: int) -> dict:
    """The message lists for a cut `laps` laps into the cycle that starts at turns[start]."""
    task = dict(turns[0]["after"][0])
    task["content"] = [reminder(meta)] + (task["content"] if isinstance(task["content"], list)
                                          else [{"type": "text", "text": task["content"]}])
    head = [task] + flatten([{"assistant": None, "after": turns[0]["after"][1:]}] + turns[1:start])
    cycle = turns[start:start + period * laps]
    lap = turns[start:start + period]
    note = {"role": "user", "content": [{"type": "text", "text": proxy.cycle_interrupt_text(
        period, laps, [t["assistant"] for t in lap])}]}
    as_sent = head + flatten(cycle)
    return {"as_sent": as_sent,
            "append": as_sent + ([] if as_sent[-1]["role"] == "user" else [note]),
            "collapse": head + flatten(lap, keep_interrupts=False) + [note],
            "collapse_quiet": head + flatten(lap, keep_interrupts=False)}


def classify(message: dict, finish: str, cycle_keys: set) -> str:
    calls = message.get("tool_calls") or []
    if not calls:
        return "length" if finish == "length" else "end"
    keys = set()
    for c in calls:
        fn = c.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = {}
        keys.add(session_stats.call_key(fn.get("name") or "?", args))
    return "repeat" if keys & cycle_keys else "other"


def request_body(fixture: dict, messages: list, max_tokens: int, model: str | None = None,
                 thinking: str = "off") -> dict:
    """The chat request for one sample: omp's fields, tools and system prompt around `messages`."""
    body = dict(fixture["fields"])
    body.update({"stream": False, "max_completion_tokens": max_tokens, "tools": fixture["tools"],
                 "messages": [{"role": "system", "content": fixture["system"]}] + messages})
    body.pop("stream_options", None)
    if model:
        body["model"] = model
    if thinking == "off":
        # What the eval proxy adds to every request of a thinking-off cell.
        body["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}), "enable_thinking": False}
    return body


def ask(base_url: str, fixture: dict, messages: list, max_tokens: int, timeout: int, model: str | None = None,
        thinking: str = "off") -> tuple[dict, str, dict]:
    body = request_body(fixture, messages, max_tokens, model, thinking)
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read())
    choice = out["choices"][0]
    return choice["message"], choice.get("finish_reason") or "", out.get("usage") or {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--instances", nargs="*", default=None, help="default: every session with a cycle of --min-cycle turns")
    ap.add_argument("--min-cycle", type=int, default=10)
    ap.add_argument("--laps", type=int, default=6, help="how many laps into the cycle the cut is")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--base-url", default=None, help="the server, in place of http://127.0.0.1:<port>")
    ap.add_argument("--model", default=None, help="model name to send (default: the captured request's)")
    ap.add_argument("--thinking", choices=("off", "leave"), default="off",
                    help="off: add chat_template_kwargs.enable_thinking=false, as the eval proxy does; "
                         "leave: send the captured request's own fields")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--fixture", default=str(HERE / "omp-request-18.12.2.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="build the requests and print their sizes; send nothing")
    a = ap.parse_args()
    fixture = json.loads(Path(a.fixture).read_text())
    base_url = a.base_url or f"http://127.0.0.1:{a.port}"
    run = Path(a.run)
    results = []
    for d in sorted((run / "sessions").iterdir()):
        files = sorted(d.glob("*.jsonl"))
        if not files or (a.instances and d.name not in a.instances):
            continue
        meta, turns, compacted = load_session(files[-1])
        start, length, period = longest_stretch([t["key"] for t in turns])
        if length < a.min_cycle:
            continue
        laps = min(a.laps, length // period)
        if compacted:
            print(f"{d.name}: skipped, the session was compacted (the archived rows are not what was sent)", flush=True)
            continue
        sets = variants(meta, turns, start, period, laps)
        cycle_keys = {t["key"] for t in turns[start:start + period]}
        row = {"instance": d.name, "cycle_turns": length, "period": period, "cycle_starts_at_turn": start,
               "cut_after_laps": laps, "calls": sorted(cycle_keys), "variants": {}}
        print(f"{d.name}: cycle of {length} turns, period {period}, from turn {start}; cut after {laps} laps", flush=True)
        for name in a.variants:
            messages = sets[name]
            chars = sum(len(json.dumps(m)) for m in messages)
            entry = {"messages": len(messages), "chars": chars, "next": collections.Counter(), "samples": []}
            same = name != "as_sent" and messages == sets["as_sent"]
            if same:
                entry["same_request_as"] = "as_sent"
            if a.dry_run:
                print(f"  {name:15s} {len(messages):4d} messages, {chars:7d} chars, last: {messages[-1]['role']}"
                      + ("  (= as_sent)" if same else ""), flush=True)
            else:
                for n in range(a.samples):
                    t0 = time.time()
                    try:
                        message, finish, usage = ask(base_url, fixture, messages, a.max_tokens, a.timeout,
                                                     a.model, a.thinking)
                    except Exception as e:  # a request that fails is a sample that says nothing
                        entry["samples"].append({"error": f"{type(e).__name__}: {e}"[:200]})
                        entry["next"]["error"] += 1
                        continue
                    kind = classify(message, finish, cycle_keys)
                    entry["next"][kind] += 1
                    first = ((message.get("tool_calls") or [{}])[0].get("function") or {})
                    entry["samples"].append({
                        "next": kind, "finish": finish, "seconds": round(time.time() - t0, 1),
                        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                        "call": (first.get("name"), (first.get("arguments") or "")[:200]) if first else None,
                        "text": (message.get("content") or "")[:200]})
                print(f"  {name:15s} " + ", ".join(f"{k} {v}" for k, v in sorted(entry["next"].items()))
                      + ("  (= as_sent: the conversation ends in the scaffold's interrupt)" if same else ""), flush=True)
            entry["next"] = dict(entry["next"])
            row["variants"][name] = entry
        results.append(row)
        if a.out and not a.dry_run:
            Path(a.out).write_text(json.dumps({"run": str(run), "samples": a.samples, "sessions": results}, indent=1) + "\n")
    if not a.dry_run and results:
        print("\n| Instance | period | " + " | ".join(f"{v}: repeat / other / end" for v in a.variants) + " |")
        print("|---|--:|" + ":-:|" * len(a.variants))
        total = {v: collections.Counter() for v in a.variants}
        for r in results:
            cells = []
            for v in a.variants:
                c = r["variants"][v]["next"]
                total[v].update(c)
                cells.append(f"{c.get('repeat', 0)} / {c.get('other', 0)} / {c.get('end', 0) + c.get('length', 0)}"
                             + (" (= as_sent)" if r["variants"][v].get("same_request_as") else ""))
            print(f"| `{r['instance']}` | {r['period']} | " + " | ".join(cells) + " |")
        print("| all | | " + " | ".join(
            f"{total[v].get('repeat', 0)} / {total[v].get('other', 0)} / {total[v].get('end', 0) + total[v].get('length', 0)}"
            for v in a.variants) + " |")


if __name__ == "__main__":
    main()
