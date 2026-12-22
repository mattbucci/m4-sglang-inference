#!/usr/bin/env python3
"""Replay omp turns from archived SWE-bench sessions on a served model and read how its
draft does on them (issue #66: which Qwen4 MTP head).

Each turn is the request omp sent before an assistant turn of an archived session (the
task, the earlier turns and tool results, omp's captured fields, tools and system
prompt), decoded greedily to --max-tokens. Greedy text does not depend on the draft, so
two heads are compared on the same tokens. Turns are spaced evenly through each session
the archive holds whole (a compacted session is skipped), --per-session of them, each
with a prompt under --max-chars.

--sampling defaults sends no sampling fields, as omp does, so the server decodes with the
checkpoint's generation config (Qwen4: temperature 1.0, top-k 20, top-p 0.95). That is how
the lane decodes; its text differs by request, so --repeats sends each turn several times
and arms compare on the pooled rate.

Per request the receipt keeps the client's decode rate (streamed: the tokens after the
first over the time after the first) and the server's lookup-decode line for it (tokens,
forwards, drafted, kept), matched by request id.

  python scripts/bench/mtp_head_replay.py --runs <run> [<run> ...] --thinking off|on \\
      --log <server log> --arm <name> --out <arm>.json [--per-session 2] [--max-tokens 192] \\
      [--sampling defaults --repeats 3]
  python scripts/bench/mtp_head_replay.py --dry-run --runs <run> ...      # the turns, no server
  python scripts/bench/mtp_head_replay.py --compare a.json b.json ...     # the table, no server
"""
import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals" / "swebench"))
import probe_cycle_break as pcb  # noqa: E402

LOOKUP = re.compile(r"MLX lookup decode, request (\w+): (\d+) tokens from (\d+) drafting, (\d+) replay-only and "
                    r"(\d+) ordinary forwards, (\d+) of (\d+) drafted tokens kept")


def turns_of(runs, per_session, max_chars, min_chars=0):
    """[(label, messages)]: per session, the cuts before `per_session` evenly spaced assistant turns."""
    out = []
    for run in runs:
        for d in sorted((Path(run) / "sessions").iterdir()):
            files = sorted(d.glob("*.jsonl"))
            if not files:
                continue
            meta, turns, compacted = pcb.load_session(files[-1])
            if compacted or len(turns) < 3:
                continue
            task = dict(turns[0]["after"][0])
            task["content"] = [pcb.reminder(meta)] + (task["content"] if isinstance(task["content"], list)
                                                      else [{"type": "text", "text": task["content"]}])
            head = [task] + pcb.flatten([{"assistant": None, "after": turns[0]["after"][1:]}])
            fits = [k for k in range(2, len(turns))
                    if min_chars <= sum(len(json.dumps(m)) for m in head + pcb.flatten(turns[1:k])) <= max_chars]
            if not fits:
                continue
            picks = sorted({fits[int(len(fits) * (i + 1) / (per_session + 1))] for i in range(per_session)})
            for k in picks:
                out.append((f"{Path(run).name}/{d.name}@{k}", head + pcb.flatten(turns[1:k])))
    return out


def body_for(fixture, messages, max_tokens, thinking, sampling="greedy"):
    body = pcb.request_body(fixture, messages, max_tokens, thinking="off" if thinking == "off" else "leave")
    if thinking == "on":
        # The captured request is omp at --thinking off; a thinking-on session sends neither switch.
        body.pop("enable_thinking", None)
        ctk = {k: v for k, v in (body.get("chat_template_kwargs") or {}).items() if k != "enable_thinking"}
        body["chat_template_kwargs"] = ctk
    body.update({"stream": True, "stream_options": {"include_usage": True}})
    if sampling == "greedy":
        body["temperature"] = 0
    else:
        for field in ("temperature", "top_p", "top_k", "min_p", "seed"):
            body.pop(field, None)
    return body


def stream(base_url, body, timeout):
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    rid, usage, text = None, {}, []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            rid = rid or ev.get("id")
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                for tc in delta.get("tool_calls") or []:
                    piece += json.dumps(tc.get("function") or {})
                if piece:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text.append(piece)
    n = usage.get("completion_tokens") or 0
    timed = bool(first and last and last > first and n > 1)
    return {"id": rid, "ttft_s": round(first - t0, 3) if first else None,
            "decode_tok_s": round((n - 1) / (last - first), 2) if timed else None,
            "decode_s": round(last - first, 4) if timed else None,
            "completion_tokens": n, "prompt_tokens": usage.get("prompt_tokens"), "text": "".join(text)}


def lookup_lines(log):
    out = {}
    for line in Path(log).open(errors="replace"):
        m = LOOKUP.search(line)
        if m:
            rid, *nums = m.groups()
            tok, draft, replay, plain, kept, drafted = map(int, nums)
            out[rid] = {"tokens": tok, "forwards": draft + replay + plain, "kept": kept, "drafted": drafted,
                        "ordinary": plain}
    return out


def compare(paths):
    arms = [json.loads(Path(p).read_text()) for p in paths]
    base = {r["turn"]: r for r in arms[0]["rows"]}
    print("| Arm | requests | tokens a forward | undrafted forwards | drafted kept | decode tok/s, median | pooled "
          "| same text as the first arm |")
    print("|---|--:|--:|--:|--:|--:|--:|--:|")
    for a in arms:
        rows = [r for r in a["rows"] if r.get("server")]
        tok = sum(r["server"]["tokens"] for r in rows)
        fw = sum(r["server"]["forwards"] for r in rows)
        kept = sum(r["server"]["kept"] for r in rows)
        dr = sum(r["server"]["drafted"] for r in rows)
        rates = [r["decode_tok_s"] for r in a["rows"] if r.get("decode_tok_s")]
        # Pooled: every timed token over every timed second (a receipt without decode_s gives it back).
        timed = [(r["completion_tokens"] - 1, r.get("decode_s") or (r["completion_tokens"] - 1) / r["decode_tok_s"])
                 for r in a["rows"] if r.get("decode_tok_s")]
        pooled = sum(n for n, _ in timed) / sum(s for _, s in timed)
        plain = sum(r["server"].get("ordinary", 0) for r in rows)
        undrafted = f"{100 * plain / fw:.0f} %" if fw and any("ordinary" in r["server"] for r in rows) else "-"
        same = sum(1 for r in a["rows"] if r["turn"] in base and base[r["turn"]]["text"] == r["text"])
        # An arm without a draft logs no lookup lines: its forwards are its tokens.
        per_forward = f"{tok / fw:.2f}" if fw else "1.00"
        kept_share = f"{100 * kept / dr:.1f} %" if dr else "-"
        print(f"| {a['arm']} | {len(a['rows'])} | {per_forward} | {undrafted} | {kept_share} | "
              f"{statistics.median(rates):.1f} | {pooled:.1f} | {same} of {len(a['rows'])} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--thinking", choices=("off", "on"), default="off")
    ap.add_argument("--per-session", type=int, default=2)
    ap.add_argument("--min-chars", type=int, default=0, help="only prompts at least this long (deep turns)")
    ap.add_argument("--max-chars", type=int, default=60000, help="prompt size cap, in characters of message JSON")
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--limit", type=int, default=0, help="at most this many turns (0: all)")
    ap.add_argument("--sampling", choices=("greedy", "defaults"), default="greedy",
                    help="defaults: no sampling fields, as omp sends (the checkpoint's generation config)")
    ap.add_argument("--repeats", type=int, default=1, help="requests a turn (sampled text differs by request)")
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--fixture", default=str(ROOT / "evals" / "swebench" / "omp-request-18.12.2.json"))
    ap.add_argument("--log", default=None, help="the server log, for the lookup-decode lines")
    ap.add_argument("--arm", default="arm")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--compare", nargs="+", default=None)
    a = ap.parse_args()
    if a.compare:
        compare(a.compare)
        return
    turns = turns_of(a.runs, a.per_session, a.max_chars, a.min_chars)
    if a.limit:
        turns = turns[:a.limit]
    if a.dry_run:
        for label, msgs in turns:
            print(f"{label}: {len(msgs)} messages, {sum(len(json.dumps(m)) for m in msgs)} chars")
        print(f"{len(turns)} turns")
        return
    fixture = json.loads(Path(a.fixture).read_text())
    base_url = f"http://127.0.0.1:{a.port}"
    rows = []
    for i, (label, msgs) in enumerate(turns):
        for rep in range(a.repeats):
            try:
                r = stream(base_url, body_for(fixture, msgs, a.max_tokens, a.thinking, a.sampling), a.timeout)
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                # A prompt past the context: the same turn is refused in every arm, the others count.
                print(f"[{i + 1}/{len(turns)}] {label}: refused, {e.read()[:200]!r}", flush=True)
                break
            r["turn"] = label if a.repeats == 1 else f"{label}#{rep}"
            rows.append(r)
            print(f"[{i + 1}/{len(turns)}] {r['turn']}: {r['completion_tokens']} tokens, {r['decode_tok_s']} tok/s",
                  flush=True)
    if a.log:
        time.sleep(1)
        lines = lookup_lines(a.log)
        for r in rows:
            r["server"] = lines.get(r["id"])
    rec = {"arm": a.arm, "runs": a.runs, "thinking": a.thinking, "max_tokens": a.max_tokens,
           "sampling": a.sampling, "repeats": a.repeats, "rows": rows}
    if a.out:
        Path(a.out).write_text(json.dumps(rec, indent=1))
    if a.log:
        compare_rows = [r for r in rows if r.get("server")]
        if compare_rows:
            tok = sum(r["server"]["tokens"] for r in compare_rows)
            fw = sum(r["server"]["forwards"] for r in compare_rows)
            if fw:
                print(f"{a.arm}: {tok / fw:.2f} tokens a forward over {len(compare_rows)} requests")


if __name__ == "__main__":
    main()
