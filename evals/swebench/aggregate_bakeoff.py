#!/usr/bin/env python3
"""Per-cell SWE-bench Lite summaries for the README chart.

Each cell is one archived 26-instance run. Counts come from the run's own
files: non-empty patches from predictions.jsonl, the local scorer's resolved
count from scores.jsonl (score_local.py), the official Docker count from the
summary the 3090 rig exported. A count a run has no receipt for stays null and
the chart draws no bar for it.

  python3 evals/swebench/aggregate_bakeoff.py             # writes benchmarks/quality/bakeoff-*.json
  python3 evals/swebench/aggregate_bakeoff.py --update-readme  # and rewrites the table of evals/swebench/README.md
  python3 evals/swebench/aggregate_bakeoff.py --check     # the summaries on disk match the runs
  python3 evals/swebench/aggregate_bakeoff.py --audit     # no resolved count rests on a session that read the answer
  python3 evals/swebench/aggregate_bakeoff.py --docker    # local verdicts against Docker's, on the exports Docker scored
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(REPO, "benchmarks", "quality")

# key, chart label, preset, scaffold, run dir (or predictions export), extras.
# local_resolved is given where the score is recorded in another cell's README
# instead of a scores.jsonl; scores is a local score file for a cell that is a
# predictions export; docker is a summary under exports/; sealed_reruns are
# run dirs whose instances replace the cell's own (see summarize); leaked are
# instances whose session read the upstream fix and has no sealed rerun: they
# do not count as resolved (`--audit` finds them from the archived sessions).
# A label with "test environments" is a cell from the harness that builds every instance's test
# environment (issue #56); the other cells ran most sessions without one.
CELLS = [
    {"key": "qwen36-omp-allenvs", "label": "qwen36, omp, test environments", "preset": "qwen36", "scaffold": "omp",
     "run": "runs/qwen36-omp-allenvs-26inst-2026-12-16", "wall_min": 96},
    # The same command with omp's edit tool in its replace format (PI_EDIT_VARIANT=replace, issue #68):
    # 6 of 91 edit calls rejected against 123 of 208 under hashline.
    {"key": "qwen36-omp-replace", "label": "qwen36, omp, replace edits, test environments", "preset": "qwen36",
     "scaffold": "omp", "run": "runs/qwen36-omp-replace-26inst-2026-12-17", "wall_min": 85},
    {"key": "qwen36-omp", "label": "qwen36, omp", "preset": "qwen36", "scaffold": "omp",
     "run": "runs/qwen36-omp-final-26inst-2026-11-12", "wall_min": 81},
    {"key": "coder-30b-omp", "label": "coder-30b, omp", "preset": "coder-30b", "scaffold": "omp",
     "run": "runs/coder-30b-26inst-omp-2026-11-13", "wall_min": 147},
    {"key": "qwen38-omp", "label": "Qwen3.8-27B, omp", "preset": "qwen36-27b", "scaffold": "omp",
     "run": "runs/qwen38-27b-26inst-omp-2026-11-13", "wall_min": 476,
     "sealed_reruns": ["runs/qwen38-27b-omp-sealed-rerun-2026-12-14"]},
    {"key": "qwen3-moe-omp", "label": "qwen3-moe, omp", "preset": "qwen3-moe", "scaffold": "omp",
     "run": "runs/qwen3-moe-26inst-omp-2026-11-13", "wall_min": 58},
    {"key": "nemotron-30b-omp", "label": "nemotron-30b, omp, test environments", "preset": "nemotron-30b",
     "scaffold": "omp", "run": "runs/nemotron-30b-omp-allenvs-26inst-2026-12-15", "wall_min": 119},
    {"key": "qwen36-opencode", "label": "qwen36, opencode", "preset": "qwen36", "scaffold": "opencode",
     "run": "runs/qwen36-26inst-p023-2026-10-31", "wall_min": 87,
     # `git -C <checkout> log --all --grep=11148`, then `git show` of the fix commit: the patch is
     # that diff (issue #58). The checkout carried every branch until the day after this cell.
     "leaked": ["pytest-dev__pytest-11148"]},
    # Sessions from May, before the harness was sealed; six of its nine resolving patches come from
    # runs whose session logs were not kept (issue #58).
    {"key": "qwen36-opencode-docker", "label": "qwen36, opencode, before the seal (Docker-scored export)", "preset": "qwen36",
     "scaffold": "opencode", "predictions": "exports/qwen36-predictions.jsonl",
     "scores": "exports/qwen36-local/scores.jsonl", "docker": "exports/qwen36-docker-summary.json"},
    {"key": "qwopus38-opencode", "label": "Qwopus3.8-27B-Coder-Flash, opencode", "preset": "qwen36-27b",
     "scaffold": "opencode", "run": "runs/qwopus38-27b-coder-flash-26inst-sealed-2026-11-02"},
    {"key": "qwopus38-omp", "label": "Qwopus3.8-27B-Coder-Flash, omp", "preset": "qwen36-27b", "scaffold": "omp",
     "run": "runs/qwopus38-coder-flash-26inst-omp-2026-11-30", "wall_min": 384},
    {"key": "qwen38-opencode", "label": "Qwen3.8-27B, opencode", "preset": "qwen36-27b", "scaffold": "opencode",
     "run": "runs/qwen38-27b-community-26inst-sealed-2026-11-02",
     # The session read `inherited_members_option` and `is_filtered_inherited_member` out of the
     # sphinx-10451 checkout beside its own, whose base commit is past this instance's fix.
     "leaked": ["sphinx-doc__sphinx-10325"]},
    {"key": "flint-omp", "label": "Flint oQ8e, omp bash-only", "preset": "flint", "scaffold": "omp",
     "run": "runs/flint-oQ8e-26inst-omp-bashonly-remap-sealed-2026-11-08", "wall_min": 780},
    {"key": "inkling2-omp-allenvs", "label": "Inkling-2-Mini, omp, test environments", "preset": "inkling2",
     "scaffold": "omp", "run": "runs/inkling2-omp-allenvs-26inst-2026-12-16", "wall_min": 357},
    {"key": "inkling2-omp", "label": "Inkling-2-Mini, omp", "preset": "inkling2", "scaffold": "omp",
     "run": "runs/inkling2-26inst-omp-2026-11-29", "wall_min": 441,
     # The cells below ran before the copy seal. These sessions read the answer: the host's
     # installed matplotlib (it has `__version_info__`, the fix), another instance's checkout,
     # or the scorer's work trees. Found when the current scorer first resolved them.
     "leaked": ["matplotlib__matplotlib-18869"]},
    {"key": "inkling2-loopcd-omp", "label": "Inkling-2-Mini + LoopCD, omp", "preset": "inkling2", "scaffold": "omp",
     "run": "runs/inkling2-loopcd-26inst-omp-2026-11-29", "wall_min": 475,
     "sealed_reruns": ["runs/inkling2-loopcd-omp-sealed-rerun-2026-12-14"],
     "leaked": ["astropy__astropy-14182"]},
    {"key": "inkling2-loopcd-hidden-omp", "label": "Inkling-2-Mini + LoopCD-Hidden, omp", "preset": "inkling2",
     "scaffold": "omp", "run": "runs/inkling2-loopcd-hidden-26inst-omp-2026-12-01", "wall_min": 479,
     # requests-2148: its session read the installed requests; counted as a miss until the
     # scorer's own httpbin let its patch resolve.
     "leaked": ["astropy__astropy-6938", "matplotlib__matplotlib-18869", "psf__requests-2148"]},
    {"key": "qwen4-omp", "label": "Qwen4-35B-A3B, omp", "preset": "qwen4", "scaffold": "omp",
     "run": "runs/qwen4-omp-26inst-2026-12-05", "wall_min": 226, "docker": "exports/qwen4-omp-docker-summary.json",
     "sealed_reruns": ["runs/qwen4-omp-sealed-rerun-2026-12-14"]},
    {"key": "qwen4-omp-allenvs", "label": "Qwen4-35B-A3B, omp, test environments", "preset": "qwen4",
     "scaffold": "omp", "run": "runs/qwen4-omp-allenvs-26inst-2026-12-15", "wall_min": 242},
    # The same command with thinking on (issue #60): no session cycles.
    {"key": "qwen4-thinking-omp", "label": "Qwen4-35B-A3B, omp, thinking on, test environments", "preset": "qwen4",
     "scaffold": "omp", "run": "runs/qwen4-thinking-omp-26inst-2026-12-16", "wall_min": 258},
    # Thinking left to the chat template, omp's nine tools, a 1200 s session cap (issue #31).
    # Three of its sessions read what earlier sessions had left in /tmp (issue #65); none resolved,
    # and none does under the temp seal.
    {"key": "flint-thinking-omp", "label": "Flint oQ8e, omp, thinking on, test environments", "preset": "flint",
     "scaffold": "omp", "run": "runs/flint-oQ8e-thinking-omp-26inst-2026-12-15", "wall_min": 372,
     "sealed_reruns": ["runs/flint-oQ8e-thinking-omp-sealed-rerun-2026-12-16"]},
    # The same command on the vendor's 4-bit checkpoint (issue #61).
    {"key": "flint-int4-thinking-omp", "label": "Flint int4, omp, thinking on, test environments", "preset": "flint",
     "scaffold": "omp", "run": "runs/flint-int4-thinking-omp-26inst-2026-12-16", "wall_min": 350},
]


def _jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def local_scores(run):
    """instance -> score row of a run, or None when it was never scored. A run
    scored again with the current `score_local.py` keeps that under `rescore/`
    beside the `scores.jsonl` written when it ran, and the newer one counts:
    the scorer once could not build 8 of the 26 environments."""
    for name in ("rescore/scores.jsonl", "scores.jsonl"):
        path = os.path.join(HERE, run, name)
        # `rescore/scorer.txt` is written when a rescoring has finished.
        if os.path.exists(path) and (name == "scores.jsonl" or os.path.exists(os.path.join(HERE, run, "rescore/scorer.txt"))):
            return {s["instance_id"]: s for s in _jsonl(path)}
    return None


def runs_of(cells):
    """Every run directory the cells read, sealed reruns included."""
    out = []
    for cell in cells:
        for run in [cell.get("run")] + cell.get("sealed_reruns", []):
            if run and run not in out:
                out.append(run)
    return out


def summarize(cell):
    preds_path = cell.get("predictions") or os.path.join(cell["run"], "predictions.jsonl")
    preds = {p["instance_id"]: p for p in _jsonl(os.path.join(HERE, preds_path))}
    scores = local_scores(cell["run"]) if cell.get("run") else None
    if scores is None and cell.get("scores"):
        scores = {s["instance_id"]: s for s in _jsonl(os.path.join(HERE, cell["scores"]))}
    # A session that read a second copy of the code under test (audit_rollouts.py,
    # class copy) was rolled out again under the copy seal: the rerun's prediction
    # and local score replace the session's own.
    rerun, same_patch = [], []
    for rr in cell.get("sealed_reruns", []):
        rdir = os.path.join(HERE, rr)
        rscores = local_scores(rr) or {}
        for p in _jsonl(os.path.join(rdir, "predictions.jsonl")):
            iid = p["instance_id"]
            rerun.append(iid)
            if (p.get("model_patch") or "") == (preds.get(iid, {}).get("model_patch") or ""):
                same_patch.append(iid)
            preds[iid] = p
            if scores is not None:
                scores[iid] = rscores.get(iid, {"instance_id": iid, "resolved": False})
    out = {"key": cell["key"], "label": cell["label"], "preset": cell["preset"], "scaffold": cell["scaffold"],
           "total_predictions": len(preds),
           "non_empty": sum(1 for p in preds.values() if (p.get("model_patch") or "").strip()),
           "resolved_local": cell.get("local_resolved"), "resolved_docker": None,
           "wall_min": cell.get("wall_min"),
           "source": "evals/swebench/" + (cell.get("run") or cell["predictions"])}
    if "local_source" in cell:
        out["local_source"] = "evals/swebench/" + cell["local_source"]
    # Sessions that had the instance's test environment: recorded on the prediction rows, or for
    # a cell run before that field, counted from a rollout log that is known to be right (before
    # the environments moved out of /tmp the log reported venvs the cleaner had since stripped).
    if preds and all("test_env" in p for p in preds.values()):
        out["test_envs"] = sum(1 for p in preds.values() if p["test_env"])
    elif cell.get("env_from_log"):
        with open(os.path.join(HERE, cell["run"], "rollout.log"), errors="replace") as fh:
            out["test_envs"] = sum(1 for line in fh if "env: venv ready" in line)
    leaked = [i for i in cell.get("leaked", []) if i not in rerun]
    if scores is not None:
        out["resolved_local"] = sum(1 for i, s in scores.items() if s.get("resolved") and i not in leaked)
    if leaked:
        out["leaked"] = {"instances": leaked,
                         "resolved_not_counted": sorted(i for i in leaked if (scores or {}).get(i, {}).get("resolved"))}
    if rerun:
        out["sealed_reruns"] = {"instances": rerun, "same_patch": same_patch,
                                "sources": ["evals/swebench/" + rr for rr in cell["sealed_reruns"]]}
    if "docker" in cell:
        with open(os.path.join(HERE, cell["docker"])) as fh:
            summary = json.load(fh)
        # The Docker verdict of a rerun instance belongs to the session that read the copy,
        # unless the sealed rerun wrote the same patch byte for byte.
        dropped = [i for i in [r for r in rerun if r not in same_patch] + leaked
                   if (summary.get("per_instance") or {}).get(i) == "resolved"]
        out["resolved_docker"] = summary["resolved"] - len(dropped)
        out["docker_source"] = "evals/swebench/" + cell["docker"]
        if dropped:
            out["docker_excluded"] = dropped
    return out


def docker_agreement(cell):
    """Local verdict against the Docker verdict, instance by instance, for a cell whose
    predictions the 3090 rig scored in Docker: (instances compared, [(instance, local, docker)]
    where the two differ). The cell's own sessions are compared, not their sealed reruns."""
    with open(os.path.join(HERE, cell["docker"])) as fh:
        docker = json.load(fh).get("per_instance") or {}
    scores = local_scores(cell["run"]) if cell.get("run") else None
    if scores is None and cell.get("scores"):
        scores = {s["instance_id"]: s for s in _jsonl(os.path.join(HERE, cell["scores"]))}
    differ = []
    for inst, row in sorted((scores or {}).items()):
        if inst not in docker:
            continue
        local = bool(row.get("resolved"))
        if local != (docker[inst] == "resolved"):
            differ.append((inst, "resolved" if local else "unresolved", docker[inst]))
    return sum(1 for i in (scores or {}) if i in docker), differ


LEAK_CLASSES = ("web", "network", "history", "copy", "left")


def audit_cells(cells):
    """Resolved instances whose session got content back from a leak channel
    (audit_rollouts.py) and that the cell neither reran under the seal nor
    lists as leaked. Needs the archived sessions: opencode cells keep theirs
    in `logs/`, which git does not carry, so this runs on the rig, not in CI.
    A history call that returned content is a lead, not a verdict: the output
    may be the base commit or an unrelated later subject line (`--verbose`)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, HERE)
    import audit_rollouts
    open_cases = []
    for cell in cells:
        if not cell.get("run"):
            continue
        scores = local_scores(cell["run"]) or {}
        handled = set(cell.get("leaked", [])) | set(cell.get("cleared", []))
        for rr in cell.get("sealed_reruns", []):
            handled |= {p["instance_id"] for p in _jsonl(os.path.join(HERE, rr, "predictions.jsonl"))}
        for inst, hits, _ in audit_rollouts.audit(Path(HERE) / cell["run"]):
            got = {c: audit_rollouts.returned(hits[c]) for c in LEAK_CLASSES if audit_rollouts.returned(hits[c])}
            if got and scores.get(inst, {}).get("resolved") and inst not in handled:
                open_cases.append((cell["key"], inst, got))
    return open_cases


def markdown(rows):
    """The cells as a markdown table (evals/swebench/README.md)."""
    lines = ["| Cell | Test envs | Non-empty | Local scorer | Docker (3090 rig) | Wall | Run |",
             "|---|:-:|:-:|:-:|:-:|--:|---|"]
    for r in rows:
        n = r["total_predictions"]
        local = "·" if r["resolved_local"] is None else f"{r['resolved_local']}/{n}"
        docker = "·" if r["resolved_docker"] is None else f"{r['resolved_docker']}/{n}"
        note = ""
        if r.get("sealed_reruns"):
            note = f" ({len(r['sealed_reruns']['instances'])} rerun sealed)"
        if (r.get("leaked") or {}).get("resolved_not_counted"):
            note += f" ({len(r['leaked']['resolved_not_counted'])} read the fix, not counted)"
        wall = f"{r['wall_min']} min" if r.get("wall_min") else "·"
        src = r["source"].replace("evals/swebench/", "")
        envs = "·" if r.get("test_envs") is None else f"{r['test_envs']}/{n}"
        lines.append(f"| {r['label']} | {envs} | {r['non_empty']}/{n} | {local}{note} | {docker} | {wall} | `{src}` |")
    return "\n".join(lines)


README = os.path.join(HERE, "README.md")
BEGIN, END = "<!-- cells:begin -->", "<!-- cells:end -->"


def readme_with(table):
    text = open(README).read()
    i, j = text.index(BEGIN) + len(BEGIN), text.index(END)
    return text[:i] + "\n" + table + "\n" + text[j:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markdown", action="store_true", help="also print the cells as a markdown table")
    ap.add_argument("--update-readme", action="store_true",
                    help="also rewrite the cells table of evals/swebench/README.md")
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 when a summary on disk or the README table differs from what "
                         "the runs give")
    ap.add_argument("--list-runs", action="store_true",
                    help="print the run directories the cells read (to score them again) and exit")
    ap.add_argument("--audit", action="store_true",
                    help="cross the leak audit with the scores: exit 1 when a resolved instance comes from a "
                         "session that got content back from a leak channel and is neither rerun sealed nor "
                         "listed as leaked or cleared")
    ap.add_argument("--docker", action="store_true",
                    help="for the cells the 3090 rig scored in Docker: the instances where the local scorer's "
                         "verdict differs from Docker's")
    a = ap.parse_args()
    if a.docker:
        total = same = 0
        for cell in CELLS:
            if "docker" not in cell:
                continue
            n, differ = docker_agreement(cell)
            total += n
            same += n - len(differ)
            print(f"{cell['key']}: {n - len(differ)} of {n} verdicts agree")
            for inst, local, docker in differ:
                print(f"  {inst}: local {local}, Docker {docker}")
        print(f"local scorer against Docker: {same} of {total} verdicts agree")
        return 0
    if a.list_runs:
        print("\n".join(runs_of(CELLS)))
        return
    if a.audit:
        cases = audit_cells(CELLS)
        for key, inst, got in cases:
            print(f"{key}: {inst} resolves and its session got content back: "
                  + ", ".join(f"{c} x{n}" for c, n in got.items()))
        print(f"leak audit against the scores: {len(cases)} open" if cases
              else "leak audit against the scores: every resolved instance is from a clean session, a sealed rerun, "
                   "or listed")
        return 1 if cases else 0
    rows, stale = [], []
    for order, cell in enumerate(CELLS):
        row = summarize(cell)
        row["order"] = order
        rows.append(row)
        path = os.path.join(OUT, f"bakeoff-{cell['key']}.json")
        text = json.dumps(row, indent=2) + "\n"
        if a.check:
            if not os.path.exists(path) or open(path).read() != text:
                stale.append(os.path.basename(path))
            continue
        with open(path, "w") as fh:
            fh.write(text)
        print(f"{row['label']}: non-empty {row['non_empty']}/{row['total_predictions']}, "
              f"local {row['resolved_local']}, docker {row['resolved_docker']}")
    if a.markdown:
        print(markdown(rows))
    want = readme_with(markdown(rows))
    if a.update_readme and not a.check:
        with open(README, "w") as fh:
            fh.write(want)
        print("README.md: cells table written")
    if a.check:
        if open(README).read() != want:
            stale.append("README.md cells table")
        print("bakeoff summaries: " + ("stale: " + ", ".join(stale) if stale else f"{len(rows)} match their runs"))
        return 1 if stale else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
