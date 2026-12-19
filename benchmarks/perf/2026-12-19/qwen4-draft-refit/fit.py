#!/usr/bin/env python3
"""ms a forward and tokens a forward per arm of fit.sh, from the mix's decode rates (client) and the
server's lookup-decode lines (forwards a request: the first twelve after the warm-up, since the
log goes on to serve the replay); `refit` is new.sh's arm. draft_mix_decode sends a warm-up request, then three
prompts a cell in the order greedy/prose, greedy/code, defaults/prose, defaults/code; each cell's decode
time is its tokens over its rate.   python3 fit.py <dir>"""
import json, re, sys
from pathlib import Path

D = Path(sys.argv[1])
CELLS = ("greedy/prose", "greedy/code", "defaults/prose", "defaults/code")
LINE = re.compile(r"lookup decode, request \w+: (\d+) tokens from (\d+) drafting, (\d+) replay-only and (\d+) ordinary "
                  r"forwards, (\d+) of (\d+) drafted tokens kept")


def forwards(log):
    rows = []
    for line in open(log, errors="replace"):
        if "server_args" in line:
            continue
        m = LINE.search(line)
        if m:
            t, dr, rp, pl, kept, prop = map(int, m.groups())
            rows.append((t, dr + rp + pl, dr, kept, prop))
    return rows


for tag in ("plain", "k1", "k2", "k3", "adaptive", "refit"):
    if not (D / f"{tag}.json").exists():
        continue
    mix = json.load(open(D / f"{tag}.json"))
    tokens = mix["tokens"] - 1
    rows = forwards(D / "logs" / f"{tag}-serve.log")
    print(f"{tag}:")
    for i, cell in enumerate(CELLS):
        rate = mix["cells"][cell]
        ms = 1e3 * 3 * tokens / rate
        if rows:
            part = rows[1:13][3 * i : 3 * i + 3]
            fw = sum(r[1] for r in part)
            tpf = sum(r[0] for r in part) / fw
            kept = sum(r[3] for r in part) / max(1, sum(r[4] for r in part))
            print(f"  {cell:15s} {rate:6.1f} tok/s  {ms / fw:5.2f} ms a forward  {tpf:4.2f} tokens a forward  "
                  f"{100 * kept:5.1f} % of drafts kept  {sum(r[2] for r in part)} of {fw} forwards drafting")
        else:
            print(f"  {cell:15s} {rate:6.1f} tok/s  {1e3 / rate:5.2f} ms a token")
