#!/usr/bin/env python3
"""Where the proxy's cycle interrupt (no_thinking_proxy.py, CYCLE_INTERRUPT=1)
would have fired in archived omp sessions. No model: each session file is
turned back into the chat messages the proxy saw, and `find_cycle` is asked
after every tool result, starting again after each fire as the interrupt
itself would.

A fire in a session of a model that does not loop is a false positive; the
turn of the first fire says how much of a session the loop took.

    python3 evals/swebench/replay_cycles.py runs/<cell> [runs/<cell> ...]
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


def replay(messages: list[dict]) -> tuple[list[tuple[int, int, int]], int]:
    """([(turn, period, laps)] of each fire, assistant turns)."""
    fires, seen, turn = [], [], 0
    for m in messages:
        seen.append(m)
        turn += m["role"] == "assistant"
        if m["role"] != "tool":
            continue
        found = proxy.find_cycle(seen)
        if found:
            fires.append((turn, found[0], found[1]))
            seen.append({"role": "user", "content": "interrupt"})
    return fires, turn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    print("| Cell | Instance | turns | first fire at turn | period | fires | resolved |")
    print("|---|---|--:|--:|--:|--:|:-:|")
    for run in a.runs:
        run = Path(run)
        try:
            scores = aggregate_bakeoff.local_scores(str(run.resolve().relative_to(HERE))) or {}
        except ValueError:
            scores = {}
        sessions = with_fire = 0
        for d in sorted((run / "sessions").iterdir()) if (run / "sessions").is_dir() else []:
            files = sorted(d.glob("*.jsonl"))
            if not files:
                continue
            sessions += 1
            fires, turns = replay(messages_of(files[-1]))
            if fires:
                with_fire += 1
                verdict = {True: "yes", False: "no"}.get(scores.get(d.name, {}).get("resolved"), "·")
                print(f"| `{run.name}` | `{d.name}` | {turns} | {fires[0][0]} | {fires[0][1]} | {len(fires)} | {verdict} |")
        print(f"| `{run.name}` | {with_fire} of {sessions} sessions | | | | | |")


if __name__ == "__main__":
    main()
