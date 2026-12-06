#!/usr/bin/env python3
"""eval_and_chart.py's reply extraction and cache rules, no server.

Chat-mode HumanEval: a reply body arrives indented, with only its first line at column 0 (the
reply's leading whitespace trimmed, as Gemma 4 serves it), at column 0 throughout, or fenced;
each must grade as the same function. Cache rules: a chat result graded by an older extractor,
or a multiple-choice section run at a smaller answer budget, re-runs.

    python scripts/eval/test_eval_extraction_unit.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_and_chart as ec

PROMPT = 'def close(numbers, t):\n    """True when two numbers are closer than t."""\n'
BODY = [
    "for i in range(len(numbers)):",
    "    for j in range(i + 1, len(numbers)):",
    "        if abs(numbers[i] - numbers[j]) < t:",
    "            return True",
    "return False",
]
INDENTED = "\n".join("    " + ln for ln in BODY)

checks = []


def check(name, ok):
    checks.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")


def runs(reply):
    comp = ec._indent_chat_body(ec._strip_chat_code(reply), PROMPT)
    g = {}
    try:
        exec(PROMPT + comp + "\n", g)
        return g["close"]([1.0, 1.05, 3.0], 0.1) is True and g["close"]([1.0, 2.0], 0.1) is False
    except Exception:
        return False


check("indented body", runs(INDENTED))
check("first line trimmed to column 0", runs(INDENTED.lstrip()))
check("body at column 0", runs("\n".join(BODY)))
check("fenced indented body", runs(f"```python\n{INDENTED}\n```"))
check("fenced body at column 0", runs("```python\n" + "\n".join(BODY) + "\n```"))
check("def repeated in a fence", runs(f"```python\n{PROMPT}{INDENTED}\n```"))
check("thinking trace before the body", runs(f"<think>loop over pairs</think>\n{INDENTED}"))
check("one-line body at column 0", ec._indent_chat_body("return 1", "def f():\n") == "    return 1")
check("unparseable reply is returned as it came", ec._indent_chat_body("for (", PROMPT) == "for (")

chat = {"passed": 12, "total": 20, "pass_rate": 0.6, "mode": "chat"}
check("chat result without an extractor version re-runs", not ec._humaneval_cache_ok(chat, 20, "chat"))
check("chat result at the current extractor is reused",
      ec._humaneval_cache_ok({**chat, "extractor": ec.HUMANEVAL_CHAT_EXTRACTOR}, 20, "chat"))
check("completions result needs no extractor version",
      ec._humaneval_cache_ok({"passed": 17, "total": 20, "mode": "completions"}, 20, "completions"))

mmlu = {"correct": 80, "total": 100, "accuracy": 0.8}
check("MMLU without a recorded budget counts as 1,024", ec._mmlu_cache_ok(mmlu, 100, 1024))
check("MMLU at a smaller budget re-runs", not ec._mmlu_cache_ok(mmlu, 100, 4096))
check("MMLU at the asked budget is reused", ec._mmlu_cache_ok({**mmlu, "max_tokens": 4096}, 100, 4096))
lab = {b: {"correct": 5, "total": 25} for b in ec.LAB_BENCH_BENCHMARKS}
lab["_overall"] = {"correct": 35, "total": 175}
check("LAB-Bench at a smaller budget re-runs", not ec._labbench_cache_ok(lab, 25, 4096))
lab["_overall"]["max_tokens"] = 4096
check("LAB-Bench at the asked budget is reused", ec._labbench_cache_ok(lab, 25, 4096))
needle = {"results": [{"context": 1024, "found": True}], "score": 1.0}
check("needle without haystack: full re-runs", not ec._needle_cache_ok(needle, [1024]))
check("needle with haystack: full is reused", ec._needle_cache_ok({**needle, "haystack": "full"}, [1024]))
miss = {"results": [{"context": 1024, "found": False}], "score": 0.0, "haystack": "full"}
check("a needle miss saved without its reply re-runs", not ec._needle_cache_ok(miss, [1024]))
miss["results"][0]["reply"] = "I'm not going to do that."
check("a needle miss saved with its reply is reused", ec._needle_cache_ok(miss, [1024]))

print(f"\n{sum(checks)}/{len(checks)} passed")
sys.exit(0 if all(checks) else 1)
