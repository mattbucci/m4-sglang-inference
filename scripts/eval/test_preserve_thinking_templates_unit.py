#!/usr/bin/env python3
"""Unit test for the preserve_thinking chat templates (issue #38). CPU only, no server.

The Qwen3, Qwen3.5 and Gemma 4 checkpoint templates keep an assistant turn's
thinking only while that turn follows the last user message, so a handoff or a
typed follow-up re-renders every agent turn and misses the cache from the first
one on. scripts/{qwen3,qwen35,gemma4}_chat_template.jinja are the checkpoint
templates with one condition widened by Qwen3.6's `preserve_thinking` kwarg;
Nemotron's own template has `truncate_history_thinking` for the same thing.
Skips a checkpoint that is not in the HF cache.

  1. Off: without the kwarg each template renders byte-identical to the
     checkpoint's own, loaded the way SGLang loads --chat-template (newline
     strip, literal \\n rewrite), and SGLang detects the same content format,
     reasoning pattern and tool-result ordering.
  2. On: the handoff prompt (history plus a new user message) starts with the
     agent turn's prompt up to its generation tail.

  python scripts/eval/test_preserve_thinking_templates_unit.py
"""
import copy
import glob
import json
import os
import sys

from transformers import AutoTokenizer

from sglang.srt.parser.jinja_template_utils import detect_jinja_template_content_format
from sglang.srt.parser.template_manager import detect_reasoning_pattern, jinja_template_may_reorder_tool_results

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Run a shell command",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
AGENT = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "Fix the failing test in utils.py."},
    {"role": "assistant", "content": "Let me look.", "reasoning_content": "I should list the files first.",
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"command": "ls"}}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "utils.py\ntest_utils.py"},
    {"role": "assistant", "content": "Now the test.", "reasoning_content": "Read the test to see the failure.",
     "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": {"command": "cat test_utils.py"}}}]},
    {"role": "tool", "tool_call_id": "c2", "content": "def test_add(): assert add(1, 2) == 3"},
]
FOLLOW_UP = {"role": "user", "content": "Write a handoff summary."}
CHAT = [
    {"role": "user", "content": "What is 2 + 2?"},
    {"role": "assistant", "content": "4", "reasoning_content": "Simple sum."},
    {"role": "user", "content": "And 3 + 3?"},
]
# Tokens past the shared prefix: the agent prompt's generation tail.
TAIL = 6

CASES = [
    ("qwen3-32b / qwen3-moe", ["mlx-community/Qwen3-32B-4bit-DWQ", "mlx-community/Qwen3-30B-A3B-4bit-DWQ"],
     "scripts/qwen3_chat_template.jinja", {"preserve_thinking": True}),
    ("qwen35 / qwen35-9b-8bit", ["mlx-community/Qwen3.5-27B-4bit", "mlx-community/Qwen3.5-9B-MLX-8bit"],
     "scripts/qwen35_chat_template.jinja", {"preserve_thinking": True}),
    ("gemma4 / gemma4-31b", ["mlx-community/gemma-4-26b-a4b-it-4bit", "mlx-community/gemma-4-31b-it-mxfp4"],
     "scripts/gemma4_chat_template.jinja", {"preserve_thinking": True}),
    ("nemotron-30b", ["mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit"], None, {"truncate_history_thinking": False}),
]


def snapshot(repo):
    hits = sorted(glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{repo.replace('/', '--')}/snapshots/*")))
    return hits[-1] if hits else None


def as_sglang_loads(path):
    with open(os.path.join(REPO, path)) as fh:
        return "".join(fh.readlines()).strip("\n").replace("\\n", "\n")


def render(tok, msgs, template, tools=TOOLS, **kw):
    return tok.apply_chat_template(copy.deepcopy(msgs), tools=tools, tokenize=False, add_generation_prompt=True,
                                   chat_template=template, **kw)


for label, repos, path, kwargs in CASES:
    print(label)
    for repo in repos:
        root = snapshot(repo)
        if root is None:
            print(f"  SKIP {repo} (not cached)")
            continue
        tok = AutoTokenizer.from_pretrained(root)
        own = tok.chat_template
        ours = as_sglang_loads(path) if path else own
        name = repo.split("/")[1]
        if path:
            same = all(render(tok, m, ours, tools=t) == render(tok, m, own, tools=t)
                       for m in (AGENT, AGENT + [FOLLOW_UP], CHAT) for t in (TOOLS, None))
            check(f"{name}: off, renders as the checkpoint's own", same)
            check(f"{name}: off, same detected content format",
                  detect_jinja_template_content_format(ours) == detect_jinja_template_content_format(own))
            check(f"{name}: same reasoning pattern and tool-result order detection",
                  detect_reasoning_pattern(ours) == detect_reasoning_pattern(own)
                  and jinja_template_may_reorder_tool_results(ours) == jinja_template_may_reorder_tool_results(own),
                  (detect_reasoning_pattern(ours), detect_reasoning_pattern(own)))
        agent = tok.encode(render(tok, AGENT, ours, **kwargs), add_special_tokens=False)
        hand = tok.encode(render(tok, AGENT + [FOLLOW_UP], ours, **kwargs), add_special_tokens=False)
        shared = next((i for i, (a, b) in enumerate(zip(agent, hand)) if a != b), min(len(agent), len(hand)))
        check(f"{name}: on, the handoff keeps the agent prompt up to its generation tail",
              shared >= len(agent) - TAIL, f"{shared}/{len(agent)}")
        base = tok.encode(render(tok, AGENT, own), add_special_tokens=False)
        base_hand = tok.encode(render(tok, AGENT + [FOLLOW_UP], own), add_special_tokens=False)
        base_shared = next((i for i, (a, b) in enumerate(zip(base, base_hand)) if a != b), 0)
        check(f"{name}: the checkpoint's own default re-renders (the case this fixes)",
              base_shared < len(base) - TAIL, f"{base_shared}/{len(base)}")

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
