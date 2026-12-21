#!/usr/bin/env python3
"""Run quality evals against an MLX SGLang server and generate comparison charts.

Adapted from the 3090/R9700 sister repos so M4 numbers can be lined up against
their published quality table:

    Benchmarks: MMLU, HumanEval, LAB-Bench (7 science benchmarks), Needle-in-Haystack
    Output:     benchmarks/quality/<tag>.json + benchmarks/quality/quality_comparison.png

Designed for single-user MLX servers — `--workers 1` is the right default; the MLX
backend processes batches serially anyway, so concurrent client requests just add
queueing latency.

Usage:
    # Run a single model (server already up on PORT):
    python scripts/eval/eval_and_chart.py --run --port 23334 --tag "Coder-30B"

    # Re-render charts from saved results:
    python scripts/eval/eval_and_chart.py --chart

    # Smaller sample sizes for a quick check:
    python scripts/eval/eval_and_chart.py --run --port 23334 --tag "Devstral-24B" \
        --mmlu-samples 50 --humaneval-samples 10 --labbench-samples 10
"""
import argparse
import hashlib
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RESULTS_DIR = Path("benchmarks/quality")
LAB_BENCH_BENCHMARKS = ["LitQA2", "DbQA", "SuppQA", "TableQA", "ProtocolQA", "SeqQA", "CloningScenarios"]

# Module-level: extra chat_template_kwargs added to every chat request.
# Set via --no-thinking on the CLI (Qwen3 family enters infinite <think>
# loop under greedy MLX otherwise).
_chat_template_kwargs = None

# Server-death detection — set to True once mmlu/humaneval/labbench/needle
# sees a connection-class exception (server reaped by macOS jetsam mid-eval,
# scheduler crashed, etc). Once True, remaining samples short-circuit
# instead of accumulating false misses + the eval result is tagged
# `server_dead: True` so consumers can distinguish "server died" from
# "model genuinely got 0%". Patched 2026-05-18 across all four functions
# after the 2026-05-17 Qwen Needle "regression" root cause showed jetsam
# can silently zero out an entire eval section.
import http.client as _http_client
import socket as _socket
import urllib.error as _urllib_error
_SERVER_DEAD_EXCEPTIONS = (
    _urllib_error.URLError,
    _http_client.RemoteDisconnected,
    ConnectionRefusedError,
    _socket.timeout,
)
_server_dead_flag = {"dead": False}


def _is_server_dead_exc(exc: BaseException) -> bool:
    """True if `exc` indicates the SGLang server is unreachable, not that
    the model produced bad output. URLError wraps many transport-level
    failures; tighten the check by looking at the wrapped reason.
    """
    if isinstance(exc, _SERVER_DEAD_EXCEPTIONS):
        return True
    # Some library wraps RemoteDisconnected inside URLError; the str
    # representation usually contains "Connection refused" /
    # "Remote end closed connection" / "Can't assign requested address".
    msg = repr(exc).lower()
    for token in (
        "connection refused",
        "remote end closed",
        "can't assign requested",
        "broken pipe",
    ):
        if token in msg:
            return True
    return False


def _server_dead_check_and_set(exc: BaseException) -> bool:
    """Set the module-level dead flag on any matching exception and return
    True. Returns False if `exc` is something else (model output bug, etc).
    """
    if _is_server_dead_exc(exc):
        _server_dead_flag["dead"] = True
        return True
    return False


def _post(url: str, payload: dict, timeout: int = 300) -> dict:
    if (_chat_template_kwargs is not None and "chat/completions" in url
            and "chat_template_kwargs" not in payload):
        payload = dict(payload)
        payload["chat_template_kwargs"] = _chat_template_kwargs
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get(url: str, timeout: int = 5) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        body = resp.read().decode("utf-8").strip()
        return json.loads(body) if body else {}


def get_max_tokens(base_url: str, default: int = 4096) -> int:
    try:
        r = _get(f"{base_url}/v1/models")
        return r["data"][0].get("max_model_len", default)
    except Exception:
        return default


def mmlu_eval(chat_url, n_samples=200, max_workers=1, max_tokens=1024):
    """MMLU multiple-choice reasoning."""
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    subjects = list(set(ds["subject"]))
    # MMLU has 57 subjects. ``n_samples // len(subjects)`` floors to 1 when
    # n_samples=100, capping the eval at 57 samples and producing a total
    # that never matches the requested 100. Use ceil-division so the bucket
    # is always large enough; the final ``samples[:n_samples]`` truncates
    # back down. With n_samples=100 → per_subject=2 → 114 candidates → 100.
    per_subject = max(1, -(-n_samples // len(subjects)))
    samples = []
    for subj in subjects:
        samples.extend([x for x in ds if x["subject"] == subj][:per_subject])
    samples = samples[:n_samples]
    choices_map = ["A", "B", "C", "D"]
    correct = total = 0
    no_answer = []  # replies cut at max_tokens before an answer letter (reasoning ran out the budget)

    def eval_one(item):
        if _server_dead_flag["dead"]:
            return None  # server gone — short-circuit, don't count
        q, choices, answer_idx = item["question"], item["choices"], item["answer"]
        prompt = f"Question: {q}\n"
        for i, c in enumerate(choices):
            prompt += f"{choices_map[i]}. {c}\n"
        prompt += "\nAnswer with just the letter (A, B, C, or D):"
        try:
            r = _post(chat_url, {
                "model": "default",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0,
            })
            content = r["choices"][0]["message"]["content"] or ""
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            matches = re.findall(r"\b[ABCD]\b", content)
            if not matches and r["choices"][0].get("finish_reason") == "length":
                no_answer.append(1)
            return (matches[-1] if matches else "") == choices_map[answer_idx]
        except Exception as e:
            if _server_dead_check_and_set(e):
                return None
            return False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(eval_one, s) for s in samples]):
            result = f.result()
            if result is None:
                # server died; don't count this sample
                continue
            total += 1; correct += int(result)
    out = {"correct": correct, "total": total, "accuracy": correct / total if total else 0,
           "no_answer": len(no_answer), "max_tokens": max_tokens}
    if _server_dead_flag["dead"]:
        out["server_dead"] = True
    return out


HUMANEVAL_CHAT_EXTRACTOR = 3  # version of the chat-reply extraction a chat-mode result was graded with

_HUMANEVAL_CHAT_INSTRUCTION = (
    "Complete the following Python function. Return ONLY the function body "
    "(no `def` line, no class, no explanation, no markdown). Indent with 4 spaces."
)


def _strip_chat_code(text: str) -> str:
    """Pull a function body out of a chat reply.

    Handles three common shapes IT models produce:
    1. Plain indented body (best case — return as-is).
    2. ```python ... ``` fenced block — extract the contents.
    3. Full `def name(...)` redefinition — pull out the body only.

    Also removes any `<think>…</think>` traces and leading/trailing prose.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    # Consume only the rest of the fence line: a `\s*` here also ate the first code line's
    # indentation, so an indented body came back with its first line at column 0.
    fenced = re.search(r"```(?:python|py)?[ \t]*\n?(.*?)```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    # If the model re-emitted the `def` signature, drop it and keep only the body.
    def_match = re.search(r"^\s*def\s+\w+\s*\([^)]*\)[^:]*:\s*\n(.*)", text, flags=re.DOTALL)
    if def_match:
        text = def_match.group(1)
    return text.rstrip()


def _indent_chat_body(comp: str, prompt: str) -> str:
    """Give a chat reply's function body the indentation the prompt's `def` needs.

    Three shapes arrive: an indented body; a body whose first line alone lost its indent (the
    reply's leading whitespace was trimmed, as on Gemma 4); a body written at column 0. Each
    candidate is compiled behind the prompt and the first that parses wins.
    """
    if not comp.strip():
        return comp
    candidates = [
        comp,
        "    " + comp,
        "\n".join("    " + ln if ln.strip() else ln for ln in comp.splitlines()),
    ]
    for cand in candidates:
        try:
            compile(prompt + cand + "\n", "<humaneval>", "exec")
            return cand
        except SyntaxError:
            continue
    return comp


def humaneval_eval(chat_url, n_samples=30, max_workers=1, max_tokens=4096, mode="completions"):
    """HumanEval code generation pass@1.

    Two modes:
    - ``completions`` (default, sister-team compatible): POST to /v1/completions
      with the function-signature prefix and let the base model continue. Works
      for coder-tuned models (Coder-30B 95%) but fails for instruction-tuned
      models that prepend chat tokens to every request (Gemma4 → 0%).
    - ``chat``: POST to /v1/chat/completions with an explicit "complete this
      function" instruction. Strips markdown fences and any redefined `def`
      from the reply before exec'ing. Use for IT-only checkpoints that the
      base-completions path can't reach.
    """
    from datasets import load_dataset
    ds = list(load_dataset("openai/openai_humaneval", split="test"))[:n_samples]
    completions_url = chat_url.replace("/chat/completions", "/completions")
    passed = total = 0

    def eval_one(item):
        if _server_dead_flag["dead"]:
            return None
        try:
            if mode == "chat":
                r = _post(chat_url, {
                    "model": "default",
                    "messages": [
                        {"role": "user",
                         "content": f"{_HUMANEVAL_CHAT_INSTRUCTION}\n\n```python\n{item['prompt']}```"},
                    ],
                    "max_tokens": min(max_tokens, 4096),
                    "temperature": 0,
                }, timeout=900)  # a 4096-token answer on a slow arm (30 tok/s) runs past 2 min
                raw = r["choices"][0]["message"]["content"] or ""
                comp = _indent_chat_body(_strip_chat_code(raw), item["prompt"])
            else:
                r = _post(completions_url, {
                    "prompt": item["prompt"],
                    "max_tokens": min(max_tokens, 4096),
                    "temperature": 0,
                    "stop": ["\ndef ", "\nclass ", "\n#", "\nif __name__"],
                }, timeout=900)  # a 4096-token answer on a slow arm (30 tok/s) runs past 2 min
                comp = re.sub(r"<think>.*?</think>", "", r["choices"][0]["text"], flags=re.DOTALL)
                comp = re.sub(r"<think>.*", "", comp, flags=re.DOTALL)
            g = {}
            exec(item["prompt"] + comp + "\n" + item["test"], g)
            g["check"](g[item["entry_point"]])
            return True
        except Exception as e:
            if _server_dead_check_and_set(e):
                return None
            return False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(eval_one, s) for s in ds]):
            result = f.result()
            if result is None:
                continue
            total += 1; passed += int(result)
    out = {"passed": passed, "total": total, "pass_rate": passed / total if total else 0,
           "mode": mode}
    if mode == "chat":
        out["extractor"] = HUMANEVAL_CHAT_EXTRACTOR
    if _server_dead_flag["dead"]:
        out["server_dead"] = True
    return out


def labbench_eval(chat_url, bench_name, n_samples=50, max_workers=1, max_tokens=1024):
    """Run a single LAB-Bench text-only benchmark."""
    from datasets import load_dataset
    import random, string
    ds = list(load_dataset("futurehouse/lab-bench", name=bench_name, split="train"))
    if n_samples and n_samples < len(ds):
        random.seed(42)
        ds = random.sample(ds, n_samples)
    correct = total = 0
    no_answer = []  # replies cut at max_tokens before an answer letter

    # Sentinel to disambiguate "no distractors, skip" (=None) from
    # "server dead, abort" (=_SERVER_DEAD).
    _SERVER_DEAD = object()

    def eval_one(item):
        if _server_dead_flag["dead"]:
            return _SERVER_DEAD
        q = item["question"]
        ideal = item["ideal"]
        distractors = item.get("distractors") or []
        if not distractors:
            return None
        options = [ideal] + distractors
        # str hashes are salted per process; a digest keeps the option order the same on every run.
        random.Random(int(hashlib.sha256(q.encode()).hexdigest()[:16], 16)).shuffle(options)
        choices_map = list(string.ascii_uppercase[:len(options)])
        correct_letter = choices_map[options.index(ideal)]

        prompt = f"Question: {q}\n\nOptions:\n"
        for i, opt in enumerate(options):
            prompt += f"{choices_map[i]}. {opt}\n"
        prompt += "\nAnswer with just the letter:"
        try:
            r = _post(chat_url, {
                "model": "default",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0,
            })
            content = r["choices"][0]["message"]["content"] or ""
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            matches = re.findall(r"\b[A-Z]\b", content)
            if not matches and r["choices"][0].get("finish_reason") == "length":
                no_answer.append(1)
            return (matches[-1] if matches else "") == correct_letter
        except Exception as e:
            if _server_dead_check_and_set(e):
                return _SERVER_DEAD
            return False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(eval_one, s) for s in ds]):
            result = f.result()
            if result is None or result is _SERVER_DEAD:
                continue
            total += 1; correct += int(result)
    out = {"correct": correct, "total": total, "accuracy": correct / total if total else 0,
           "no_answer": len(no_answer)}
    if _server_dead_flag["dead"]:
        out["server_dead"] = True
    return out


def labbench_suite(chat_url, n_samples=50, max_workers=1, max_tokens=1024):
    results = {}
    for bench in LAB_BENCH_BENCHMARKS:
        print(f"    {bench}...", end=" ", flush=True)
        r = labbench_eval(chat_url, bench, n_samples=n_samples, max_workers=max_workers, max_tokens=max_tokens)
        results[bench] = r
        print(f"{r['accuracy']:.1%} ({r['correct']}/{r['total']})")
    total_correct = sum(r["correct"] for r in results.values())
    total_n = sum(r["total"] for r in results.values())
    results["_overall"] = {
        "correct": total_correct, "total": total_n,
        "accuracy": total_correct / total_n if total_n else 0,
        "no_answer": sum(r.get("no_answer", 0) for r in results.values()),
        "max_tokens": max_tokens,
    }
    return results


def needle_eval(chat_url, lengths=[1024, 4096, 16384, 65536], max_tokens=512):
    """Needle-in-a-haystack at various context lengths.

    Distinguishes a real model miss (server alive, model didn't include the
    needle in its answer) from server death (connection refused / remote
    disconnect / network errors — typically macOS jetsam reaping the
    sglang scheduler after a memory-pressure spike during a prior eval
    phase). The 2026-05-17 root cause of the apparent "Qwen3.5 Needle
    100%->0% regression" was the latter: a long CloningScenarios prompt
    in the preceding LAB-Bench phase pushed memory past the jetsam
    threshold; all subsequent eval requests (including every Needle
    length) recorded `found=False` purely because the connection died.
    Now those rows are tagged with `server_dead=True` and reported as
    such instead of being silently scored as misses.
    """
    import urllib.error, http.client, socket
    needle = "The secret password is: BANANA42."
    needle_budget = min(max_tokens, 512)
    results = []
    for ctx in lengths:
        mid = ctx * 2
        # Enough filler for both halves at every length (~4 characters a token).
        filler = "The quick brown fox jumps over the lazy dog. " * (mid // 45 + 1)
        haystack = filler[:mid] + "\n" + needle + "\n" + filler[:mid]
        prompt = haystack[:ctx * 4] + "\n\nWhat is the secret password? Answer with just the password."
        entry = {"context": ctx, "found": False}
        try:
            body = {
                "model": "default",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": needle_budget, "temperature": 0,
            }
            r = _post(chat_url, body, timeout=900)  # long-context prefill on M4 takes a while
            content = r["choices"][0]["message"]["content"] or ""
            entry["found"] = "BANANA42" in content
            entry["prompt_tokens"] = (r.get("usage") or {}).get("prompt_tokens")
            if not entry["found"]:
                # A miss keeps its reply: a refusal ("prompt injection") reads the needle
                # and is not a retrieval failure.
                entry["reply"] = content[:200]
                if (_chat_template_kwargs or {}).get("enable_thinking") is False:
                    # Asked once more with reasoning on, recorded as such.
                    r = _post(chat_url, dict(body, max_tokens=max(max_tokens, 1024),
                                             chat_template_kwargs={"enable_thinking": True}),
                              timeout=900)
                    content = r["choices"][0]["message"]["content"] or ""
                    entry["found"] = "BANANA42" in content
                    entry["thinking_retry"] = True
        except (urllib.error.URLError, http.client.RemoteDisconnected,
                ConnectionRefusedError, socket.timeout) as e:
            entry["server_dead"] = True
            entry["error"] = repr(e)
        except Exception as e:
            entry["error"] = repr(e)
        results.append(entry)
    server_dead_any = any(r.get("server_dead") for r in results)
    return {
        "results": results,
        "score": sum(r["found"] for r in results) / len(results),
        "server_dead": server_dead_any,
        "haystack": "full",
    }


def _mmlu_cache_ok(d, expected_n, min_budget=0):
    """Cached MMLU is reusable when sample size meets the bar and accuracy is plausible.

    A cache with MORE samples than asked is fine — it's a stricter measurement.
    A cache with fewer samples should be re-run since it's less robust. Below
    5% accuracy is below 4-choice random guessing (25%) and indicates a
    server-crashed-mid-eval state.
    """
    if not d or d.get("total", 0) < expected_n:
        return False
    if d.get("max_tokens", 1024) < min_budget:
        return False
    return d.get("accuracy", 0) > 0.05


def _humaneval_cache_ok(d, expected_n, mode="completions"):
    """Cached HumanEval is reusable when sample size meets the bar and the
    evaluation mode matches. A chat-mode cache must not be reused for a
    completions-mode request and vice versa — the methodology differs.
    """
    if not d or d.get("total", 0) < expected_n:
        return False
    cached_mode = d.get("mode", "completions")  # legacy JSONs default to completions
    if cached_mode != mode:
        return False
    # Chat-mode results graded before extractor 2 lost the first code line's indent (issue #53).
    if mode == "chat" and d.get("extractor", 1) < HUMANEVAL_CHAT_EXTRACTOR:
        return False
    # 0% pass@1 is technically possible for a broken model, but combined with
    # 0% on MMLU it indicates a crash. Caller checks MMLU first; if that's
    # invalid, this also gets re-run via the corrupt-run detector.
    return True


def _labbench_cache_ok(d, expected_n, min_budget=0):
    """Cached LAB-Bench is reusable when each benchmark meets the sample bar."""
    if not d or not d.get("_overall"):
        return False
    if d["_overall"].get("max_tokens", 1024) < min_budget:
        return False
    for bench in LAB_BENCH_BENCHMARKS:
        if bench not in d:
            return False
        if d[bench].get("total", 0) < expected_n:
            return False
    # Detect "every benchmark scored 0/total" — that's a crash, not a
    # legitimate result.
    if d["_overall"].get("correct", 0) == 0:
        return False
    return True


def _needle_cache_ok(d, expected_lengths):
    """Cached Needle is reusable when every requested length is present.

    Extra cached lengths are fine; missing any means re-run. A result without
    ``haystack: full`` came from a filler capped at 4,500 characters (every
    length from 4K up was a 2,048-token prompt) and re-runs, as does a miss saved
    without its reply.
    """
    if not d or not d.get("results") or d.get("haystack") != "full":
        return False
    if any(not r.get("found") and not r.get("server_dead") and "reply" not in r
           and "error" not in r for r in d["results"]):
        return False  # a miss recorded without its reply: re-run to tell a refusal from a miss
    cached_lengths = {r["context"] for r in d["results"]}
    return all(L in cached_lengths for L in expected_lengths)


def run_eval(port, tag, mmlu_n=200, he_n=30, labbench_n=50,
             needle_lengths=[1024, 4096, 16384, 65536], workers=1,
             humaneval_mode="completions", mc_max_tokens=1024, also_chat_humaneval=False):
    # Reset the jetsam flag — a previous run in the same Python process
    # shouldn't leave us tagged "dead" for a fresh server.
    _server_dead_flag["dead"] = False
    base_url = f"http://localhost:{port}"
    chat_url = f"{base_url}/v1/chat/completions"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    max_ctx = get_max_tokens(base_url)
    mc_budget = min(mc_max_tokens, max_ctx - 512)
    code_budget = min(4096, max_ctx - 512)
    print(f"{'=' * 50}")
    print(f"Quality Eval: {tag} (workers={workers}, max_context={max_ctx})")
    print(f"  MC budget: {mc_budget} tokens, Code budget: {code_budget} tokens")
    print(f"{'=' * 50}")

    outfile = RESULTS_DIR / f"{tag.replace(' ', '_')}.json"
    if outfile.exists():
        results = json.load(open(outfile))
        results["timestamp"] = time.strftime("%Y-%m-%d %H:%M")
    else:
        results = {"tag": tag, "timestamp": time.strftime("%Y-%m-%d %H:%M"), "max_context": max_ctx}

    # Whole-run corruption detector: if MMLU shows ≤5% (below random guessing),
    # the server probably died mid-eval and the rest of the sections are also
    # bogus zeroes. Invalidate everything so we get a clean re-run.
    if "mmlu" in results and results["mmlu"].get("total", 0) > 0 \
            and results["mmlu"].get("accuracy", 0) <= 0.05:
        print(f"\n[cache] {tag}: MMLU={results['mmlu']['accuracy']:.1%} ≤ 5% — "
              f"prior run looks corrupt, invalidating all cached sections.")
        for k in ("mmlu", "humaneval", "labbench", "needle"):
            results.pop(k, None)

    def save():
        with open(outfile, "w") as f:
            json.dump(results, f, indent=2)

    results["max_context"] = max_ctx

    if not _mmlu_cache_ok(results.get("mmlu"), mmlu_n, mc_budget):
        print(f"\nMMLU ({mmlu_n} samples)...")
        results["mmlu"] = mmlu_eval(chat_url, mmlu_n, max_workers=workers, max_tokens=mc_budget)
        print(f"  {results['mmlu']['accuracy']:.1%}")
        save()
    else:
        print(f"\nMMLU: {results['mmlu']['accuracy']:.1%} (cached, {results['mmlu']['total']} samples)")

    if not _humaneval_cache_ok(results.get("humaneval"), he_n, humaneval_mode):
        print(f"\nHumanEval ({he_n} samples, mode={humaneval_mode})...")
        results["humaneval"] = humaneval_eval(chat_url, he_n, max_workers=workers,
                                              max_tokens=code_budget, mode=humaneval_mode)
        print(f"  {results['humaneval']['pass_rate']:.1%}")
        save()
    else:
        print(f"\nHumanEval: {results['humaneval']['pass_rate']:.1%} "
              f"(cached, {results['humaneval']['total']} samples, mode={humaneval_mode})")

    if also_chat_humaneval and humaneval_mode != "chat":
        # A second HumanEval row in chat mode, for checkpoints that do not follow base completion.
        if not _humaneval_cache_ok(results.get("humaneval_chat"), he_n, "chat"):
            print(f"\nHumanEval, chat mode ({he_n} samples)...")
            results["humaneval_chat"] = humaneval_eval(chat_url, he_n, max_workers=workers,
                                                       max_tokens=code_budget, mode="chat")
            print(f"  {results['humaneval_chat']['pass_rate']:.1%}")
            save()
        else:
            print(f"\nHumanEval, chat mode: {results['humaneval_chat']['pass_rate']:.1%} (cached)")

    if labbench_n <= 0:
        print(f"\nLAB-Bench: skipped (labbench_n={labbench_n})")
    elif not _labbench_cache_ok(results.get("labbench"), labbench_n, mc_budget):
        print(f"\nLAB-Bench ({labbench_n} samples per benchmark, {len(LAB_BENCH_BENCHMARKS)} benchmarks)...")
        results["labbench"] = labbench_suite(chat_url, n_samples=labbench_n, max_workers=workers, max_tokens=mc_budget)
        print(f"  Overall: {results['labbench']['_overall']['accuracy']:.1%}")
        save()
    else:
        lb = results["labbench"]
        print(f"\nLAB-Bench: {lb['_overall']['accuracy']:.1%} (cached, {labbench_n} per bench)")
        for bench in LAB_BENCH_BENCHMARKS:
            if bench in lb:
                print(f"    {bench}: {lb[bench]['accuracy']:.1%}")

    if not _needle_cache_ok(results.get("needle"), needle_lengths):
        print(f"\nNeedle ({needle_lengths})...")
        results["needle"] = needle_eval(chat_url, needle_lengths, max_tokens=mc_budget)
        for r in results["needle"]["results"]:
            print(f"  {r['context']:>6d}: {'OK' if r['found'] else 'MISS'}")
        save()
    else:
        print(f"\nNeedle: {results['needle']['score']:.1%} (cached, {len(needle_lengths)} lengths)")

    print(f"\nSaved to {outfile}")
    return results


def _current_run(path) -> bool:
    """A model's current eval run: not a dated receipt or a pre-change snapshot."""
    import re
    return not re.search(r"\.hardened-pre|\.pre-patch|-20\d\d-\d\d-\d\d|-v\d+\.\d+\.\d+$", path.stem)


# The production model's row in the comparison chart, and its experiment arms left out of it.
CHART_LABELS = {"Qwen4-35B-A3B-mtp": "Qwen4-35B-A3B \u00b7 production"}
CHART_SKIP_TAGS = {"Qwen4-35B-A3B", "Qwen4-35B-A3B-loop-t2", "Qwen4-35B-A3B-loop-t3"}


def generate_charts():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("pip install matplotlib for charts")
        return

    results = []
    for f in sorted(RESULTS_DIR.glob("*.json")):
        r = json.load(open(f))
        # The directory also holds other receipts (bakeoff-*.json, depth recall): eval runs only.
        if isinstance(r, dict) and "tag" in r and "mmlu" in r and _current_run(f):
            results.append(r)
    if not results:
        print("No results found. Run evals first.")
        return

    def get_score(r, path, key):
        d = r
        for p in path:
            d = d.get(p, {})
        if not d:
            return None
        if isinstance(d, dict) and d.get("total", 0) == 0 and key in ("accuracy", "pass_rate"):
            return None
        return d.get(key)

    def he_score(r):
        # A reasoning checkpoint's base-completion score is not its coding score: chat mode when run.
        chat = get_score(r, ["humaneval_chat"], "pass_rate")
        return chat if chat is not None else get_score(r, ["humaneval"], "pass_rate")

    # Qwen4 is charted once, as served (with its MTP head); its experiment arms (the plain
    # checkpoint, the loop variants) keep their receipts and stay out of the chart.
    results = [r for r in results if r["tag"] not in CHART_SKIP_TAGS]
    results.sort(key=lambda r: (get_score(r, ["mmlu"], "accuracy") or 0, r["tag"]))
    tags = [CHART_LABELS.get(r["tag"], r["tag"]) for r in results]
    mmlu = [get_score(r, ["mmlu"], "accuracy") for r in results]
    he = [he_score(r) for r in results]
    labbench = [get_score(r, ["labbench", "_overall"], "accuracy") for r in results]
    needle = [get_score(r, ["needle"], "score") for r in results]

    benchmarks = [
        ("MMLU, 100 questions", mmlu, "#4da3ff"),
        ("HumanEval, 20 tasks", he, "#3ddc84"),
        ("LAB-Bench, 175 questions", labbench, "#ffb347"),
        ("Needle to 16K", needle, "#c792ea"),
    ]
    bg, panel, fg, dim = "#0b0f17", "#151a23", "#d0d4dc", "#8a909c"
    fig, axes = plt.subplots(1, 4, figsize=(15, 0.42 * len(tags) + 2.2), sharey=True, facecolor=bg)
    fig.suptitle("Quality evals per model \u00b7 SGLang + MLX on an M4 Pro 64 GB", color=fg,
                 fontsize=14, fontweight="bold")
    ys = range(len(tags))
    for ax, (title, data, color) in zip(axes, benchmarks):
        ax.set_facecolor(panel)
        vals = [v * 100 if v is not None else 0 for v in data]
        ax.barh(ys, vals, color=color, height=0.7)
        for y, v, d in zip(ys, vals, data):
            ax.text(v + 1.5, y, f"{v:.0f}" if d is not None else "n/a", va="center", color=fg, fontsize=9)
        ax.set_title(title, color=fg, fontsize=11)
        ax.set_xlim(0, 112)
        ax.set_yticks(list(ys))
        ax.set_yticklabels(tags, color=fg, fontsize=10)
        for tick in ax.get_yticklabels():
            if tick.get_text() in CHART_LABELS.values():
                tick.set_fontweight("bold")
                tick.set_color("white")
        ax.tick_params(colors=dim, length=0)
        ax.grid(axis="x", color="#2a303c", linewidth=0.6)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color("#2a303c")
    fig.text(0.01, 0.01,
             "Percent correct, sorted by MMLU. HumanEval is chat mode for Gemma 4 and Nemotron, base completion "
             "elsewhere. Unanswered questions count as wrong (Flint and Nemotron reason past the\n4,096-token "
             "answer budget on LAB-Bench). Qwen4 is the production preset as served, with its MTP head. "
             "Source: benchmarks/quality/<tag>.json.",
             color=dim, fontsize=8.5, va="bottom")
    plt.tight_layout(rect=(0, 0.07, 1, 0.97))
    outpath = RESULTS_DIR / "quality_comparison.png"
    plt.savefig(outpath, dpi=130, facecolor=bg)
    print(f"Chart saved to {outpath}")

    print(f"\n{'Model':<20} {'MMLU':>8} {'HumanEval':>10} {'LAB-Bench':>10} {'Needle':>8}")
    print("-" * 60)
    for i, _ in enumerate(results):
        m = f"{mmlu[i]*100:.1f}%" if mmlu[i] is not None else "N/A"
        h = f"{he[i]*100:.1f}%" if he[i] is not None else "N/A"
        l = f"{labbench[i]*100:.1f}%" if labbench[i] is not None else "N/A"
        n = f"{needle[i]*100:.1f}%" if needle[i] is not None else "N/A"
        print(f"{tags[i]:<20} {m:>8} {h:>10} {l:>10} {n:>8}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Run evals")
    parser.add_argument("--chart", action="store_true", help="Generate charts")
    parser.add_argument("--port", type=int, default=23334)
    parser.add_argument("--tag", type=str, default="model")
    parser.add_argument("--mmlu-samples", type=int, default=200)
    parser.add_argument("--humaneval-samples", type=int, default=30)
    parser.add_argument("--labbench-samples", type=int, default=50)
    parser.add_argument("--needle-lengths", type=str, default="1024,4096,16384,65536")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent requests (1 for MLX)")
    parser.add_argument("--no-thinking", action="store_true",
                        help="Pass chat_template_kwargs={'enable_thinking': false} to every "
                             "request. Required for Qwen3 family on greedy MLX to avoid "
                             "infinite <think> loops.")
    parser.add_argument("--invalidate", action="store_true",
                        help="Drop any existing JSON for this tag before running, "
                             "forcing a full re-eval.")
    parser.add_argument("--humaneval-mode", choices=["completions", "chat"],
                        default="completions",
                        help="HumanEval eval style. `completions` (default) uses "
                             "/v1/completions with the function-signature prefix — "
                             "compatible with sister-team 3090/R9700 numbers. "
                             "`chat` uses /v1/chat/completions with an explicit "
                             "completion instruction — required for IT models "
                             "like Gemma4 that don't respond to raw base completion.")
    parser.add_argument("--mc-max-tokens", type=int, default=1024,
                        help="Reply budget for MMLU, LAB-Bench and the needle. Raise it for checkpoints "
                             "that reason before answering: a reply cut inside the reasoning has no "
                             "answer letter (counted as no_answer). Sections cached at a smaller "
                             "budget re-run.")
    parser.add_argument("--also-chat-humaneval", action="store_true",
                        help="Also run HumanEval in chat mode and store it as humaneval_chat.")
    args = parser.parse_args()

    if args.no_thinking:
        _chat_template_kwargs = {"enable_thinking": False}
        # Re-bind module global so _post() picks it up.
        import sys as _sys
        _sys.modules[__name__]._chat_template_kwargs = _chat_template_kwargs

    if args.invalidate:
        outfile = RESULTS_DIR / f"{args.tag.replace(' ', '_')}.json"
        if outfile.exists():
            print(f"--invalidate: removing {outfile}")
            outfile.unlink()

    if args.run:
        lengths = [int(x) for x in args.needle_lengths.split(",")]
        run_eval(args.port, args.tag, args.mmlu_samples, args.humaneval_samples,
                 args.labbench_samples, lengths, args.workers,
                 humaneval_mode=args.humaneval_mode, mc_max_tokens=args.mc_max_tokens,
                 also_chat_humaneval=args.also_chat_humaneval)
    if args.chart:
        generate_charts()
    if not args.run and not args.chart:
        parser.print_help()
