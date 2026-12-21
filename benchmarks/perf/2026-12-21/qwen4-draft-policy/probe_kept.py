#!/usr/bin/env python3
"""Share of drafts kept by depth for probe.sh's arms: one fixed draft a step (k1) against one draft tried
every N steps.

Reads each arm's serve log ("lookup decode, request ...: N tokens from A drafting, B replay-only and C
ordinary forwards, K of D drafted tokens kept"), skipping the warm-up request, and its decode_ab JSONs
(greedy, then sampled) for the depths, the runs a depth and the text hashes. The log's requests are in
the order decode_ab sent them. Greedy text is the same in every arm when the hashes match.

  python3 probe_kept.py <receipt dir> [arm ...]
"""
import json
import re
import sys
from pathlib import Path

LINE = re.compile(r"lookup decode, request \w+: (\d+) tokens from (\d+) drafting, (\d+) replay-only and (\d+) ordinary "
                  r"forwards, (\d+) of (\d+) drafted tokens kept")


def requests(log):
    rows = []
    for line in open(log, errors="replace"):
        if "server_args" in line:
            continue
        m = LINE.search(line)
        if m:
            rows.append(tuple(int(g) for g in m.groups()))
    return rows[1:]


def main():
    d = Path(sys.argv[1])
    arms = sys.argv[2:] or ["k1", "probe2", "probe4", "probe16", "probe4-nochain", "probe4-free"]
    arms = [a for a in arms if (d / f"{a}.json").exists()]
    for kind in ("", "-sampled"):
        present = [a for a in arms if (d / f"{a}{kind}.json").exists()]
        if not present:
            continue
        table, shas, depths = {}, {}, None
        for arm in present:
            reqs = requests(d / "logs" / f"{arm}-serve.log")
            if kind:
                # The sampled requests follow the greedy ones in the log.
                reqs = reqs[sum(len(c["runs"]) for c in json.load(open(d / f"{arm}.json"))["contexts"]):]
            ctxs = json.load(open(d / f"{arm}{kind}.json"))["contexts"]
            depths = [c["prompt_tokens"] for c in ctxs]
            at = 0
            for c in ctxs:
                mine = reqs[at:at + len(c["runs"])]
                at += len(c["runs"])
                table[arm, c["prompt_tokens"]] = (sum(r[4] for r in mine), sum(r[5] for r in mine), sum(r[3] for r in mine))
                shas[arm, c["prompt_tokens"]] = ",".join(c["text_shas"])
        print(f"{'sampled' if kind else 'greedy'}: drafts kept of drafts tried (undrafted ordinary forwards), by prompt tokens")
        print(f"{'arm':<16}" + "".join(f"{dep:>24}" for dep in depths) + f"{'all':>18}")
        for arm in present:
            cells, kept_all, tried_all = [], 0, 0
            for dep in depths:
                kept, tried, ordinary = table[arm, dep]
                kept_all += kept
                tried_all += tried
                differs = " *" if not kind and shas[arm, dep] != shas[present[0], dep] else ""
                cells.append(f"{kept:>4}/{tried:<4} {100 * kept / max(tried, 1):3.0f} % ({ordinary:>3}){differs:<2}")
            print(f"{arm:<16}" + "".join(f"{c:>24}" for c in cells) + f"{kept_all:>7}/{tried_all:<5} {100 * kept_all / max(tried_all, 1):3.0f} %")
        if not kind:
            print("* greedy text differs from the first arm's")


if __name__ == "__main__":
    main()
