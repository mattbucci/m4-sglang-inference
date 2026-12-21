#!/usr/bin/env python3
"""ms a forward by draft count and depth from fit.sh's arms: the client's decode time (decode_ab's runs)
over the server's forward counts (its lookup-decode lines, in request order after the warm-up; two runs a
depth). The policy's table holds a forward's ms without the proposals (QWEN4_DRAFT_MS_PER_TOKEN each), so the
last block subtracts them, and writes it as <prefix>-table.json for SGLANG_MLX_QWEN4_STEP_MS.
  python3 fit.py <dir> [prefix]     (prefix "fit": fit.sh's arms; "fitb": fit_bounded.sh's, with fit-plain)"""
import json, re, sys
from pathlib import Path

D = Path(sys.argv[1])
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "fit"
DRAFT_MS = 2.5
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
            rows.append((t, dr + rp + pl, kept, prop))
    return rows


table = {}
for k, tag in enumerate(("fit-plain", f"{PREFIX}-k1", f"{PREFIX}-k2", f"{PREFIX}-k3")):
    if not (D / f"{tag}.json").exists():
        continue
    data = json.load(open(D / f"{tag}.json"))
    rows = forwards(D / "logs" / f"{tag}-serve.log")[1:]   # the first line is the server's warm-up
    runs = data["runs"]
    print(f"{tag}:")
    for i, ctx in enumerate(data["contexts"]):
        ms = sum((r["completion_tokens"] - 1) * r["tpot_ms"] for r in ctx["runs"])
        tokens = sum(r["completion_tokens"] - 1 for r in ctx["runs"])
        depth = ctx["prompt_tokens"]
        if k == 0:
            per = ms / tokens
            print(f"  {depth:>7} tok: {per:6.2f} ms a step")
        else:
            part = rows[runs * i : runs * i + runs]
            fw = sum(r[1] for r in part)
            kept, prop = sum(r[2] for r in part), sum(r[3] for r in part)
            per = ms / fw
            print(f"  {depth:>7} tok: {per:6.2f} ms a forward, {tokens / fw:4.2f} tokens a forward, "
                  f"{100 * kept / max(prop, 1):3.0f} % of drafts kept, {ms / tokens:5.2f} ms a token")
        table.setdefault(depth, {})[k + 1] = per
print("table (ms a forward by verify rows, proposals subtracted):")
print("{")
out = {}
for depth in sorted(table):
    row = {rows: round(ms - (rows - 1) * DRAFT_MS, 1) for rows, ms in sorted(table[depth].items())}
    out[str(depth)] = {str(rows): ms for rows, ms in row.items()}
    print(f"    {depth}: {row},")
print("}")
json.dump(out, open(D / f"{PREFIX}-table.json", "w"), separators=(",", ":"))
