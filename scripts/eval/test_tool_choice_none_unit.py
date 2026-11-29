#!/usr/bin/env python3
"""Unit test for tool_choice "none" keeping the tools (patch 043). No server, no model.

oh-my-pi's handoff (its compaction) resends the session's system prompt, tools
and messages under ``tool_choice: "none"``. Upstream drops the tools from the
template there, so the prompt leaves the cached conversation where the tools
block starts. With the patch the tools stay and the format's call opener is
banned through ``logit_bias``.

  1. Opener: the call-opener ids of each preset parser against the cached
     tokenizers (Qwen3.6 ``<tool_call>``, Gemma 4 ``<|tool_call>``); a format
     whose opener is ordinary text gets none.
  2. Prompt (Qwen3.6 template): under "none" the handoff prompt keeps the agent
     turn's prompt through the task message, and through the whole conversation
     with preserve_thinking; with the patch off it leaves it inside the system
     turn. The opener is banned, a sent logit_bias is kept, parsing stays off.
  3. Fallback: a parser with no added-token opener drops the tools as upstream.
  4. Launcher: every tool-call parser launch.sh passes resolves to an opener
     ban (for the parsers whose checkpoint tokenizer is cached), except on a
     tokenizer with no added tokens (Devstral), which keeps the drop.

  python scripts/eval/test_tool_choice_none_unit.py
"""
import glob
import os
import re
import sys

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from transformers import AutoTokenizer  # noqa: E402

from sglang.srt.entrypoints.openai import serving_chat  # noqa: E402
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest  # noqa: E402
from sglang.srt.entrypoints.openai.serving_chat import (  # noqa: E402
    OpenAIServingChat,
    _tool_call_opener_ids,
)
from sglang.srt.function_call.function_call_parser import FunctionCallParser  # noqa: E402
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "components/sglang/test/registered/unit/entrypoints/openai"))
from test_serving_chat import _MockTemplateManager, _MockTokenizerManager  # noqa: E402

HUB = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))
fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def cached_tokenizer(repo):
    snaps = sorted(glob.glob(f"{HUB}/models--{repo.replace('/', '--')}/snapshots/*/tokenizer_config.json"))
    return AutoTokenizer.from_pretrained(os.path.dirname(snaps[-1])) if snaps else None


def opener_ids(parser, tok):
    return _tool_call_opener_ids(FunctionCallParser([], parser, tokenizer=tok).detector, tok)


QWEN36 = "mlx-community/Qwen3.6-35B-A3B-4bit"
qwen = cached_tokenizer(QWEN36)
gemma = cached_tokenizer("mlx-community/gemma-4-31b-it-mxfp4")
if qwen is None:
    sys.exit(f"needs the cached {QWEN36} tokenizer")

print("1. opener")
check("qwen3_coder on Qwen3.6: <tool_call>", opener_ids("qwen3_coder", qwen) == [qwen.convert_tokens_to_ids("<tool_call>")],
      opener_ids("qwen3_coder", qwen))
check("qwen25 on Qwen3.6: <tool_call>", opener_ids("qwen25", qwen) == [qwen.convert_tokens_to_ids("<tool_call>")],
      opener_ids("qwen25", qwen))
if gemma is not None:
    check("gemma4 on Gemma 4: <|tool_call>", opener_ids("gemma4", gemma) == [gemma.convert_tokens_to_ids("<|tool_call>")],
          opener_ids("gemma4", gemma))
check("mistral opener is plain text in Qwen's vocab: none", opener_ids("mistral", qwen) == [], opener_ids("mistral", qwen))
check("pythonic has no opener: none", opener_ids("pythonic", qwen) == [], opener_ids("pythonic", qwen))
devstral = cached_tokenizer("mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit")
if devstral is not None:
    check("mistral on Devstral's MistralCommonBackend: none, no error", opener_ids("mistral", devstral) == [])


def make_chat(parser, tok):
    reset_context()
    publish(ServerArgs(model_path="dummy", default_chat_template_kwargs=None), role="tokenizer")
    tm = _MockTokenizerManager()
    tm.server_args.tool_call_parser = parser
    tm.server_args.reasoning_parser = "qwen3"
    tm.tokenizer = tok
    template = _MockTemplateManager()
    template.chat_template_name = None
    template.jinja_template_content_format = "openai"
    return OpenAIServingChat(tm, template)


TOOLS = [{"type": "function", "function": {"name": n, "description": f"The {n} tool.",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}
         for n in ("bash", "read", "edit")]
CONV = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "Fix the failing test in utils.py."},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"pytest -q\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "1 failed: test_parse"},
]
HANDOFF = {"role": "user", "content": "Write a handoff document for another instance of yourself."}


def render(chat, messages, tool_choice, **extra):
    req = ChatCompletionRequest(model="x", messages=messages, tools=TOOLS, tool_choice=tool_choice, **extra)
    return req, chat._process_messages(req, is_multimodal=False)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


print("2. prompt")
PRESERVE = {"chat_template_kwargs": {"preserve_thinking": True}}
chat = make_chat("qwen3_coder", qwen)
_, turn = render(chat, CONV, "auto")
req, hand = render(chat, CONV + [HANDOFF], "none")
shared = common_prefix(turn.prompt_ids, hand.prompt_ids)
_, task_only = render(chat, CONV[:2], "auto")
task_end = len(task_only.prompt_ids) - 4  # without its "<|im_start|>assistant\n<think>\n" tail
# Qwen3.6 renders a think block only on assistant turns after the last user message
# unless preserve_thinking is set, so the handoff's new user message reshapes them.
check("handoff keeps the prompt through the task message", task_end <= shared < len(turn.prompt_ids) - 8,
      f"shared {shared}, task ends {task_end}, turn {len(turn.prompt_ids)}")
_, pturn = render(chat, CONV, "auto", **PRESERVE)
_, phand = render(chat, CONV + [HANDOFF], "none", **PRESERVE)
pshared = common_prefix(pturn.prompt_ids, phand.prompt_ids)
check("preserve_thinking: handoff keeps the prompt through the conversation", pshared >= len(pturn.prompt_ids) - 8,
      f"shared {pshared} of {len(pturn.prompt_ids)}")
check("preserve_thinking leaves the agent turn's own prompt unchanged", pturn.prompt_ids == turn.prompt_ids)
check("the tools are in the handoff prompt", "<tools>" in qwen.decode(hand.prompt_ids))
opener = str(qwen.convert_tokens_to_ids("<tool_call>"))
check("the opener is banned", (req.logit_bias or {}).get(opener) == serving_chat._TOOL_CALL_OPENER_BIAS, req.logit_bias)
check("tool-call parsing stays off under none", not chat._tool_call_parsing_active(req))
req2, _ = render(chat, CONV + [HANDOFF], "none", logit_bias={"42": 3.0})
check("a sent logit_bias is kept beside the ban", req2.logit_bias == {"42": 3.0, opener: serving_chat._TOOL_CALL_OPENER_BIAS},
      req2.logit_bias)
req3, auto_hand = render(chat, CONV + [HANDOFF], "auto")
check("auto renders the same prompt and bans nothing", auto_hand.prompt_ids == hand.prompt_ids and not req3.logit_bias)

serving_chat._TOOL_CHOICE_NONE_KEEPS_TOOLS = False
off_req, off = render(make_chat("qwen3_coder", qwen), CONV + [HANDOFF], "none", **PRESERVE)
serving_chat._TOOL_CHOICE_NONE_KEEPS_TOOLS = True
off_shared = common_prefix(pturn.prompt_ids, off.prompt_ids)
check("patch off: the handoff leaves the prompt inside the system turn", off_shared < 16, f"shared {off_shared}")
check("patch off: nothing banned", not off_req.logit_bias)

inkling = cached_tokenizer("mlx-community/Inkling-2-Mini-4bit")
if inkling is not None:
    print("2b. a format decided at the message header (Inkling 2)")
    ichat = make_chat("inkling2", inkling)
    ichat.tokenizer_manager.server_args.reasoning_parser = "inkling"
    ireq, ihand = render(ichat, CONV + [HANDOFF], "none")
    constraint = ihand.tool_call_constraint
    check("inkling2: the tools stay in the prompt", "bash" in inkling.decode(ihand.prompt_ids))
    check("inkling2: sampled under the no-call structural tag", constraint is not None and constraint[0] == "structural_tag",
          constraint and constraint[0])
    check("inkling2: no logit ban beside the tag", not ireq.logit_bias, ireq.logit_bias)

print("3. fallback")
fb_req, fb = render(make_chat("mistral", qwen), CONV + [HANDOFF], "none")
check("a plain-text opener drops the tools as upstream", "<tools>" not in qwen.decode(fb.prompt_ids) and not fb_req.logit_bias)

print("4. launcher")
launch = open(os.path.join(REPO, "scripts/launch.sh")).read()
blocks = re.split(r"\n\s{8}([a-z0-9-]+)\)\n", launch)
for name, body in zip(blocks[1::2], blocks[2::2]):
    body = body.split(";;")[0]
    parser = re.search(r"--tool-call-parser ([a-z0-9_]+)", body)
    model = re.search(r'MODEL="\$\{MODEL:-([^}]+)\}"', body)
    if not parser or not model:
        continue
    tok = cached_tokenizer(model.group(1))
    if tok is None:
        print(f"  [SKIP] {name}: {model.group(1)} not cached")
        continue
    ids = opener_ids(parser.group(1), tok)
    if not isinstance(tok.added_tokens_decoder, dict):
        # Devstral's MistralCommonBackend encodes control tokens as text: keeps upstream's drop.
        check(f"{name} ({parser.group(1)}): no added tokens, tools dropped", ids == [])
    else:
        check(f"{name} ({parser.group(1)}): opener banned", bool(ids))

reset_context()
print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
