#!/usr/bin/env python3
"""Unit test for the wording of the context-overflow error (patch 087). No server, no model.

An agent client decides from the text of a 400 whether the prompt outgrew the
context. oh-my-pi matches it against a list of patterns: on a match it drops
old tool results or compacts, and sends the turn again; on no match the
session ends there. The tokenizer manager's check is the one a too-long prompt
meets first, and its sentence ("The input (N tokens) is longer than the
model's context length (M tokens).") matches none of them: a Flint session at
64K ended on a 66,518-token request that way
(`evals/swebench/runs/flint-oQ8e-thinking-omp-26inst-2026-12-15/`).

  1. A prompt past the context raises an error that an oh-my-pi overflow
     pattern matches, with OpenAI's "This model's maximum context length is"
     sentence in it (LiteLLM keys on the same sentence).
  2. The sentence upstream's own tests look for is still there.
  3. The error for input plus `max_tokens` past the context matches as well.
  4. A prompt that fits raises neither.

`evals/swebench/capture_request.py --error-at N MESSAGE` answers an omp
session with either wording, which is how the two behaviours were seen.

  python scripts/eval/test_context_overflow_wording_unit.py
"""
import re
import sys
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import tokenizer_manager as tm_mod  # noqa: E402
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402

# The context-overflow patterns of oh-my-pi 18.12.2 (the harness's pin), as its binary carries them.
OMP_OVERFLOW = [re.compile(p, re.I) for p in (
    r"prompt is too long",
    r"input is too long for requested model",
    r"exceeds the context window",
    r"input token count.*exceeds the maximum",
    r"maximum prompt length is \d+",
    r"reduce the length of the messages",
    r"maximum context length is \d+ tokens",
    r"exceeds the available context size",
    r"requested tokens?.*exceed.*context (window|length|size)",
    r"context (window|length|size).*(exceeded|overflow|too small)",
    r"(prompt|input).*(too long|too large).*(context|n_ctx)",
    r"requested tokens?.*(exceeds?|greater than).*(n_ctx|context)",
    r"greater than the context length",
    r"context window exceeds limit",
    r"exceeded model token limit",
    r"context[_ ]length[_ ]exceeded",
    r"too many tokens",
    r"token limit exceeded",
)]
UPSTREAM_WORDING = "The input (66518 tokens) is longer than the model's context length (65536 tokens)."

checks = failures = 0


def check(name, ok, detail=""):
    global checks, failures
    checks += 1
    if not ok:
        failures += 1
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))


def manager(context_len):
    tm = object.__new__(TokenizerManager)
    tm.context_len = context_len
    tm.num_reserved_tokens = 0
    tm.allow_auto_truncate = False
    tm.validate_total_tokens = True
    tm.is_generation = True
    tm._validate_joint_schema_request = lambda obj, input_ids: None
    return tm


def error_of(tm, n_input, max_new_tokens=None):
    obj = SimpleNamespace(image_data=None, video_data=None, audio_data=None, input_embeds=None,
                          positional_embed_overrides=None,
                          sampling_params={} if max_new_tokens is None else {"max_new_tokens": max_new_tokens})
    try:
        tm._validate_one_request(obj, list(range(n_input)))
    except ValueError as e:
        return str(e)
    except Exception:  # past the two length checks: the stub request is not a full one
        return None
    return None


def matches(text):
    return [p.pattern for p in OMP_OVERFLOW if p.search(text)]


# The validator reads one server feature flag before the length checks.
tm_mod.get_exec = lambda: SimpleNamespace(features=SimpleNamespace(
    enable_encoder_swa_bounded_replay=False, return_hidden_states_mode=None, enable_custom_logit_processor=False))

print("1. A prompt past the context")
tm = manager(65536)
msg = error_of(tm, 66518)
check("raises", bool(msg), "no ValueError")
msg = msg or ""
check("an oh-my-pi overflow pattern matches", bool(matches(msg)), msg)
check("carries OpenAI's sentence with the context length",
      "This model's maximum context length is 65536 tokens" in msg, msg)
check("names the prompt's length", "66518 tokens" in msg, msg)
check("the upstream wording alone matches no pattern (what the patch is for)", not matches(UPSTREAM_WORDING))

print("2. Upstream's sentence")
check("kept", "is longer than the model's context length" in msg, msg)

print("3. Input plus max_tokens past the context")
msg = error_of(tm, 60000, max_new_tokens=8192) or ""
check("raises and an oh-my-pi overflow pattern matches", bool(matches(msg)), msg)

print("4. A prompt that fits")
check("no length error", error_of(tm, 1000, max_new_tokens=1024) is None)
check("at the last token that fits", error_of(tm, 65535) is None)
check("one past it", bool(error_of(tm, 65536)))

print(f"{checks - failures}/{checks} checks passed")
sys.exit(1 if failures else 0)
