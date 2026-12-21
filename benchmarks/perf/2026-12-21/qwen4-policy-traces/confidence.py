#!/usr/bin/env python3
"""Does anything a policy could know predict which drafts are kept? On a profile with confidences.

A profile line (SGLANG_MLX_LOOKUP_PROFILE) holds, for one position of a request: how many of three drafts
a forward there would have kept, the head's probability of each draft (``conf``), and the target's
largest probability (``top``), its token (``best``) and the token drawn (``pick``) on the forward's row.

1. How well each signal separates positions whose first draft is kept from the rest: the area under
   the ROC curve, and the kept share by bin.
     conf      the head's probability of its first draft (known only after the head ran: using it
               to choose the draft count costs a wait, --sync-ms)
     top-1     the target's largest probability one position back (free: read with the token)
     hit-1     whether the position before kept its first draft (what the shipped policy counts)
2. What a policy gated on them would decode at, replayed on the requests with the fitted costs:
     gate      the head runs first; the forward carries the leading drafts whose probability is at
               least --thresholds t (the product of the probabilities so far, with --product)
     free      draft while the target's own probability one position back is at least t
   next to no drafts, the best fixed count, and drafting exactly what is kept.

  python3 confidence.py --world fit-table.json --trace "sampled on=profile-turns.jsonl:turns-defaults-on.json" ...
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "scripts" / "bench"))
import draft_policy_sim as sim  # noqa: E402

dp = sim.dp
# fit.py's convention for the proposals it takes out of a forward.
TABLE_DRAFT_MS = 2.5


def load(path, only=None):
    """[[record, ...] in position order], one list a request."""
    ids = {r["id"] for r in json.load(open(only))["rows"]} if only else None
    reqs = {}
    for line in open(path):
        rec = json.loads(line)
        if ids is None or rec["id"] in ids:
            reqs.setdefault(rec["id"], []).append(rec)
    return [sorted(v, key=lambda r: r["at"]) for v in reqs.values()]


def auc(scores, labels):
    """P(score of a kept position > score of a missed one), ties counted half."""
    pairs = sorted(zip(scores, labels))
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return float("nan")
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rank_sum += sum(1 for k in range(i, j) if pairs[k][1]) * (i + j + 1) / 2
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def bins(scores, labels, edges):
    out = []
    for lo, hi in zip(edges, edges[1:]):
        got = [lab for s, lab in zip(scores, labels) if lo <= s < hi]
        out.append(f"{lo:.2f}-{min(hi, 1):.2f}: {100 * sum(got) / len(got):3.0f} % of {len(got)}" if got else f"{lo:.2f}-{min(hi, 1):.2f}: -")
    return "; ".join(out)


def replay(reqs, world, choose, sync_ms, break_scale, head_ms):
    """ms and forwards for ``choose(request, index) -> (drafts, head picks run, waited)``.
    The fitted table holds a forward without its proposals at TABLE_DRAFT_MS each; a proposal
    costs ``head_ms``, so a carried draft's row takes the difference back."""
    ms = tokens = forwards = drafted = 0
    for req in reqs:
        i, gap = 0, 0
        while i < len(req):
            rec = req[i]
            room = min(3, len(req) - i - 1, rec["drafts"])
            k, ran, waited = choose(req, i)
            k = min(k, room)
            # The table's forward, the proposals actually run, the wait for the head's answer.
            ms += world.forward_ms(1 + k, rec["at"]) + k * (TABLE_DRAFT_MS - head_ms) + ran * head_ms
            ms += sync_ms if waited else 0.0
            ms += sim.break_ms(gap, break_scale) if k and not waited else 0.0
            gap = 0 if k else gap + 1
            accepted = min(rec["kept"], k)
            forwards += 1
            drafted += k
            i += 1 + accepted
            tokens += 1 + accepted
    return ms, tokens, forwards, drafted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--trace", nargs="+", required=True, help="name=<profile.jsonl>[:<replay receipt>]")
    ap.add_argument("--head-ms", type=float, default=1.3,
                    help="ms one proposal costs (the head's layer step and its short pick: 0.96 + 0.35)")
    ap.add_argument("--sync-ms", default="1.0,2.0,3.0", help="ms the forward waits for the head's answer")
    ap.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--break-scale", type=float, default=1.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    world = dp.CostTable(sim.load_table(a.world), 0.0)
    thresholds = [float(t) for t in a.thresholds.split(",")]
    syncs = [float(s) for s in a.sync_ms.split(",")]
    edges = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]
    res = {}
    for spec in a.trace:
        name, _, path = spec.rpartition("=")
        path, _, only = path.partition(":")
        reqs = [r for r in load(path, only or None) if r and "conf" in r[0]]
        flat = [(req, i) for req in reqs for i in range(len(req))]
        hit = [req[i]["kept"] >= 1 for req, i in flat]
        print(f"== {name}: {len(reqs)} requests, {len(flat)} positions, first draft kept at {100 * sum(hit) / len(hit):.0f} %")
        conf = [req[i]["conf"][0] for req, i in flat]
        print(f"  conf   AUC {auc(conf, hit):.3f}   kept by bin: {bins(conf, hit, edges)}")
        later = [(req, i) for req, i in flat if i]
        hit_l = [req[i]["kept"] >= 1 for req, i in later]
        top = [req[i - 1]["top"] for req, i in later]
        print(f"  top-1  AUC {auc(top, hit_l):.3f}   kept by bin: {bins(top, hit_l, edges)}")
        prev = [float(req[i - 1]["kept"] >= 1) for req, i in later]
        print(f"  hit-1  AUC {auc(prev, hit_l):.3f}")
        both = [0.5 * req[i - 1]["top"] + 0.5 * float(req[i - 1]["kept"] >= 1) for req, i in later]
        print(f"  top-1 and hit-1 averaged  AUC {auc(both, hit_l):.3f}")
        # second and third drafts: the head's probability against being kept, given the one before was
        for pos in (1, 2):
            sel = [(req[i]["conf"][pos], req[i]["kept"] > pos) for req, i in flat
                   if req[i]["kept"] >= pos and len(req[i]["conf"]) > pos]
            if sel:
                print(f"  conf of draft {pos + 1} after {pos} kept: AUC {auc([s for s, _ in sel], [k for _, k in sel]):.3f}"
                      f"   kept by bin: {bins([s for s, _ in sel], [k for _, k in sel], edges)}")

        def report(label, choose, sync=0.0):
            ms, tokens, forwards, drafted = replay(reqs, world, choose, sync, a.break_scale, a.head_ms)
            kept = f"{100 * (tokens - forwards) / drafted:3.0f} %" if drafted else "  -"
            print(f"  {label:<46}{ms / tokens:>7.2f} ms a token{1e3 * tokens / ms:>8.1f} tok/s{100 * (base / ms * tokens / base_tokens - 1):>+8.1f} %"
                  f"{tokens / forwards:>7.2f} a forward, kept {kept}")
            return round(ms / tokens, 3)

        base, base_tokens, _, _ = replay(reqs, world, lambda req, i: (0, 0, False), 0.0, a.break_scale, a.head_ms)
        group = {}
        print("  policy                                         decode                          vs no drafts")
        group["no drafts"] = report("no drafts", lambda req, i: (0, 0, False))
        for k in (1, 2, 3):
            group[f"fixed {k}"] = report(f"fixed {k}", lambda req, i, k=k: (k, k, False))
        group["drafts what is kept"] = report("drafts what is kept", lambda req, i: (req[i]["kept"], req[i]["kept"], False))

        def gate(t, product):
            def choose(req, i):
                conf, k, run = req[i]["conf"], 0, 1.0
                for c in conf:
                    run = run * c if product else c
                    if run < t:
                        break
                    k += 1
                # The head stops at its first unsure draft: it ran that pick too.
                return k, min(len(conf), k + 1), True
            return choose

        for sync in syncs:
            for product in (False, True):
                best = min(thresholds, key=lambda t: replay(reqs, world, gate(t, product), sync, a.break_scale, a.head_ms)[0])
                label = f"gate, wait {sync:g} ms, {'product' if product else 'each'} >= {best:g}"
                group[label] = report(label, gate(best, product), sync)

        def free(t, drafts):
            def choose(req, i):
                ok = i > 0 and req[i - 1]["top"] >= t
                return (drafts, drafts, False) if ok else (0, 0, False)
            return choose

        for drafts in (1, 2, 3):
            best = min(thresholds, key=lambda t: replay(reqs, world, free(t, drafts), 0.0, a.break_scale, a.head_ms)[0])
            label = f"free, {drafts} drafts while top-1 >= {best:g}"
            group[label] = report(label, free(best, drafts))
        res[name] = group
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
