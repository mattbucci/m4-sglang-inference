#!/usr/bin/env python3
"""Arms compared turn by turn on the greedy turns whose text is the same in every arm: the policy alone,
without the speed of a different text.  python3 same_text.py <prefix> <ship arms> <new arms> <group> ..."""
import json, statistics as st, sys
from pathlib import Path
H = Path(__file__).resolve().parent
prefix, ship, new, groups = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","), sys.argv[4:]
for g in groups:
    load = lambda arms: [json.load(open(H / f"{prefix}-{a}-{g}.json"))["rows"] for a in arms]
    A, B = load(ship), load(new)
    # A streamed rate over 300 tok/s is a tool call sent as one piece: no decode time to read.
    keep = [k for k in range(len(A[0])) if len({x[k]["text"] for x in A + B}) == 1 and all(x[k]["decode_tok_s"] for x in A + B) and A[0][k]["decode_tok_s"] < 300]
    ratio = [st.mean(x[k]["decode_tok_s"] for x in B) / st.mean(x[k]["decode_tok_s"] for x in A) - 1 for k in keep]
    total = [sum(st.mean(x[k]["decode_s"] for x in X) for k in keep) for X in (A, B)]
    print(f"{g}: {len(keep)} of {len(A[0])} turns with one text; per turn median {100 * st.median(ratio):+.1f} %, "
          f"worst {100 * min(ratio):+.1f} %, best {100 * max(ratio):+.1f} %; decode time summed {total[0]:.1f} -> {total[1]:.1f} s "
          f"({100 * (total[0] / total[1] - 1):+.1f} % speed)")
