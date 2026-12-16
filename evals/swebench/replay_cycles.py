#!/usr/bin/env python3
"""Where the proxy's cycle interrupt (no_thinking_proxy.py, CYCLE_INTERRUPT=1)
would have fired in archived omp sessions. No model: each session file is
turned back into the chat messages the proxy saw, and `find_cycle` is asked
after every tool result, starting again after each fire as the interrupt
itself would.

A fire in a session of a model that does not loop is a false positive; the
turn of the first fire says how much of a session the loop took.

    python3 evals/swebench/replay_cycles.py runs/<cell> [runs/<cell> ...]

A cell run with the interrupt on does not hold it: the proxy adds the message
to a request, not to the scaffold's history, and adds it again for as long as
the conversation ends in the cycle. `--carried` counts those requests (no
starting again after a fire) and what the model did on each: the last column
is how many of them were answered with a call outside the cycle or with the
end of the turn.

    python3 evals/swebench/replay_cycles.py --carried --min-period 1 runs/<cell>

`--repeats K` asks a looser question the proxy does not: where a request ends
in K turns that each repeat a call the session already made, with the same
result, in whatever order. A session that prints the same three line ranges in
changing order is not a cycle of any period and is found this way.

    python3 evals/swebench/replay_cycles.py --repeats 6 runs/<cell>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["CYCLE_INTERRUPT"] = "1"
import aggregate_bakeoff  # noqa: E402
import no_thinking_proxy as proxy  # noqa: E402


def messages_of(path: Path) -> list[dict]:
    """The chat messages of an omp session file (pi rows), as the API carries them."""
    out = []
    for line in path.open(errors="replace"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("type") == "custom_message":   # omp's own interrupts go out as user messages
            out.append({"role": "user", "content": row.get("content")})
            continue
        m = row.get("message")
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            out.append({"role": "assistant", "tool_calls": [
                {"id": b.get("id"), "function": {"name": b.get("name"), "arguments": json.dumps(b.get("arguments") or {})}}
                for b in m.get("content") or [] if isinstance(b, dict) and b.get("type") == "toolCall"]})
        elif m.get("role") == "toolResult":
            out.append({"role": "tool", "tool_call_id": m.get("toolCallId"), "content": m.get("content")})
        elif m.get("role") == "user":
            out.append({"role": "user", "content": m.get("content")})
    return out


def _calls(message: dict) -> set:
    """A turn's calls without their results: what an answer is compared on."""
    return {proxy._turn_key({"tool_calls": [c]}, {}) for c in message.get("tool_calls") or []}


def replay(messages: list[dict], carried: bool = False) -> tuple[list[tuple[int, int, int]], int, int]:
    """([(turn, period, laps)] of each fire, assistant turns, fires the model
    answered with a call outside the cycle or with no call). A fire is a
    request the proxy sees end in a cycle: the last tool result of a turn,
    with the model's next turn (or the end of the session) after it, not a
    scaffold message. With `carried` the interrupt is not kept in the
    conversation, as the proxy sends it."""
    fires, seen, turn, left = [], [], 0, 0
    for i, m in enumerate(messages):
        seen.append(m)
        turn += m["role"] == "assistant"
        answer = messages[i + 1] if i + 1 < len(messages) else None
        if m["role"] != "tool" or (answer is not None and answer["role"] != "assistant"):
            continue
        found = proxy.find_cycle(seen)
        if not found:
            continue
        fires.append((turn, found[0], found[1]))
        if answer is not None:
            lap = set().union(*(_calls(a) for a in found[2]))
            left += not _calls(answer) <= lap or not _calls(answer)
        if not carried:
            seen.append({"role": "user", "content": "interrupt"})
    return fires, turn, left


def repeat_runs(messages: list[dict], k: int) -> tuple[list[int], int, int]:
    """(turn of each request that ends in k or more turns repeating an earlier
    call and result, assistant turns, the longest such run). Turns since the
    last user message count, as in find_cycle; a turn is compared once its
    results are in, with durations masked the same way."""
    results, seen, pending = {}, set(), None
    hits, turn, run, longest = [], 0, 0, 0
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            turn += 1
            pending = m if m.get("tool_calls") else None
            if pending is None:
                run = 0
        elif m["role"] == "tool":
            results[m.get("tool_call_id")] = proxy.VOLATILE.sub("~", json.dumps(m.get("content"), sort_keys=True))
            answer = messages[i + 1] if i + 1 < len(messages) else None
            if pending is None or (answer is not None and answer["role"] == "tool"):
                continue
            key = proxy._turn_key(pending, results)
            run = run + 1 if key in seen else 0
            seen.add(key)
            longest = max(longest, run)
            pending = None
            if run >= k and (answer is None or answer["role"] == "assistant"):
                hits.append(turn)
        else:
            seen, run, pending = set(), 0, None
    return hits, turn, longest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--carried", action="store_true",
                    help="count every request the interrupt went out on (a cell run with CYCLE_INTERRUPT=1)")
    ap.add_argument("--min-period", type=int, default=proxy.CYCLE_MIN_PERIOD,
                    help="CYCLE_MIN_PERIOD of the replay (1 also counts one call repeated)")
    ap.add_argument("--laps", type=int, default=proxy.CYCLE_LAPS, help="CYCLE_LAPS of the replay")
    ap.add_argument("--repeats", type=int, metavar="K",
                    help="instead: requests that end in K turns each repeating an earlier call and result")
    a = ap.parse_args()
    proxy.CYCLE_MIN_PERIOD, proxy.CYCLE_LAPS = a.min_period, a.laps
    if a.repeats:
        print("| Cell | Instance | turns | first at turn | requests | longest run | resolved |")
        print("|---|---|--:|--:|--:|--:|:-:|")
        for run in a.runs:
            run = Path(run)
            try:
                scores = aggregate_bakeoff.local_scores(str(run.resolve().relative_to(HERE))) or {}
            except ValueError:
                scores = {}
            sessions = found = 0
            for d in sorted((run / "sessions").iterdir()) if (run / "sessions").is_dir() else []:
                files = sorted(d.glob("*.jsonl"))
                if not files:
                    continue
                sessions += 1
                hits, turns, longest = repeat_runs(messages_of(files[-1]), a.repeats)
                if hits:
                    found += 1
                    verdict = {True: "yes", False: "no"}.get(scores.get(d.name, {}).get("resolved"), "·")
                    print(f"| `{run.name}` | `{d.name}` | {turns} | {hits[0]} | {len(hits)} | {longest} | {verdict} |")
            print(f"| `{run.name}` | {found} of {sessions} sessions | | | | | |")
        return
    fires_head = "requests with the interrupt" if a.carried else "fires"
    print(f"| Cell | Instance | turns | first fire at turn | period | {fires_head} | left the cycle | resolved |")
    print("|---|---|--:|--:|--:|--:|--:|:-:|")
    for run in a.runs:
        run = Path(run)
        try:
            scores = aggregate_bakeoff.local_scores(str(run.resolve().relative_to(HERE))) or {}
        except ValueError:
            scores = {}
        sessions = with_fire = total = total_left = 0
        for d in sorted((run / "sessions").iterdir()) if (run / "sessions").is_dir() else []:
            files = sorted(d.glob("*.jsonl"))
            if not files:
                continue
            sessions += 1
            fires, turns, left = replay(messages_of(files[-1]), a.carried)
            if fires:
                with_fire += 1
                total += len(fires)
                total_left += left
                verdict = {True: "yes", False: "no"}.get(scores.get(d.name, {}).get("resolved"), "·")
                periods = "/".join(str(p) for p in sorted({f[1] for f in fires}))
                print(f"| `{run.name}` | `{d.name}` | {turns} | {fires[0][0]} | {periods} | {len(fires)} | {left} | {verdict} |")
        print(f"| `{run.name}` | {with_fire} of {sessions} sessions | | | | {total} | {total_left} | |")


if __name__ == "__main__":
    main()
