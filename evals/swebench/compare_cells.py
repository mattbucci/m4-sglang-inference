#!/usr/bin/env python3
"""Paired comparison of two SWE-bench cells on the same instances.

Reads each run's predictions.jsonl, scores (score_local.py: rescore/scores.jsonl
when the run was scored again, else scores.jsonl; optional) and driver log, and prints a per-instance table with the instances that differ:
patch written by one arm only, resolved by one arm only. Two cells decoded by
sampling differ by chance, so the flips, not the totals, are the result; the
exact McNemar p-value over the discordant pairs says how far chance explains
them.

  python3 evals/swebench/compare_cells.py runs/<baseline> runs/<candidate> [--labels A B]
"""
import argparse
import json
import math
import os
import re


def load(run):
    preds, seconds, capped = {}, {}, set()
    with open(os.path.join(run, "predictions.jsonl")) as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                name = row["instance_id"]
                preds[name] = (row.get("model_patch") or "").strip()
                # run_rollouts.py records the session's wall time and exit status on the row.
                if row.get("rollout_seconds") is not None:
                    seconds[name] = float(row["rollout_seconds"])
                if row.get("rollout_returncode") == 124:
                    capped.add(name)
    scores = {}
    # A run scored again with the current scorer keeps that under rescore/ (its
    # scorer.txt is written when the rescoring has finished), and it is the one
    # to compare: two cells scored by different scorers differ by the scorer.
    path = os.path.join(run, "rescore", "scores.jsonl")
    if not os.path.exists(os.path.join(run, "rescore", "scorer.txt")):
        path = os.path.join(run, "scores.jsonl")
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    scores[row["instance_id"]] = row
    # Rows written before those fields existed: the driver log beside the run.
    log = run.rstrip("/") + ".driver.log"
    if not seconds and os.path.exists(log):
        with open(log) as fh:
            for name, rc, sec in re.findall(r"\[\d+/\d+\] (\S+).*?done rc=(\d+) elapsed=([\d.]+)s", fh.read(), flags=re.S):
                seconds[name] = float(sec)
                if rc == "124":
                    capped.add(name)
    return {"preds": preds, "scores": scores, "seconds": seconds, "capped": capped}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def verdict(cell, name):
    patch = cell["preds"].get(name)
    if patch is None:
        return "missing"
    if not patch:
        return "empty"
    score = cell["scores"].get(name)
    if score is None:
        return f"patch {len(patch.encode())} B"
    if score.get("resolved"):
        return "resolved"
    if score.get("error"):
        return score["error"]
    return f"f2p {score.get('f2p_passed')}/{score.get('f2p_total')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--labels", nargs=2, default=["baseline", "candidate"])
    a = ap.parse_args()
    cells = [load(a.baseline), load(a.candidate)]
    names = sorted(set(cells[0]["preds"]) & set(cells[1]["preds"]))
    la, lb = a.labels

    def count(cell, pred):
        return sum(1 for n in names if pred(cell, n))

    patched = lambda cell, n: bool(cell["preds"][n])
    resolved = lambda cell, n: bool(cell["scores"].get(n, {}).get("resolved"))
    print(f"{len(names)} instances in both cells\n")
    print(f"| | {la} | {lb} |")
    print("|---|---:|---:|")
    print(f"| non-empty patches | {count(cells[0], patched)} | {count(cells[1], patched)} |")
    if cells[0]["scores"] and cells[1]["scores"]:
        print(f"| resolved (local scorer) | {count(cells[0], resolved)} | {count(cells[1], resolved)} |")
    print(f"| at the time cap | {len(cells[0]['capped'] & set(names))} | {len(cells[1]['capped'] & set(names))} |")
    for cell, label in zip(cells, (la, lb)):
        if cell["seconds"]:
            total = sum(cell["seconds"].get(n, 0) for n in names)
            print(f"| rollout wall, min ({label}) | {total / 60:.0f} | |" if label == la else f"| rollout wall, min ({label}) | | {total / 60:.0f} |")
    for title, pred in (("patch", patched), ("resolved", resolved)):
        only_a = [n for n in names if pred(cells[0], n) and not pred(cells[1], n)]
        only_b = [n for n in names if pred(cells[1], n) and not pred(cells[0], n)]
        if title == "resolved" and not (cells[0]["scores"] and cells[1]["scores"]):
            continue
        print(f"\n{title}: only {la} {len(only_a)}, only {lb} {len(only_b)}, "
              f"exact McNemar p = {mcnemar_exact(len(only_a), len(only_b)):.2f}")
        for n in only_a:
            print(f"  only {la}: {n}")
        for n in only_b:
            print(f"  only {lb}: {n}")
    print(f"\n| Instance | {la} | s | {lb} | s |")
    print("|---|---|---:|---|---:|")
    for n in names:
        sa, sb = cells[0]["seconds"].get(n), cells[1]["seconds"].get(n)
        print(f"| {n} | {verdict(cells[0], n)} | {'' if sa is None else round(sa)} | "
              f"{verdict(cells[1], n)} | {'' if sb is None else round(sb)} |")


if __name__ == "__main__":
    main()
