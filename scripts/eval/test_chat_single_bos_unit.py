#!/usr/bin/env python3
"""Unit test for patch 079 (one BOS on a chat prompt the engine encodes as text).

SGLang 1.0 restores Gemma's add_bos_token, so a rendered chat prompt that already
starts with <bos> gained a second one when a multimodal server encoded it as text.
Uses the cached gemma-4-26b-a4b-it-4bit and Qwen3.6-35B-A3B-4bit tokenizers; no server.

  1. Gemma: the loader's tokenizer adds BOS, so the template's <bos> is dropped from
     the text and the encoded prompt starts with exactly one BOS.
  2. A prompt without a leading BOS, or a tokenizer that adds none (Qwen), is left alone.

  HF_HUB_OFFLINE=1 python scripts/eval/test_chat_single_bos_unit.py   (sglang-100 env)
"""
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat  # noqa: E402
from sglang.srt.hf_transformers.tokenizer import get_tokenizer  # noqa: E402

fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def serving(tokenizer):
    chat = object.__new__(OpenAIServingChat)
    chat.tokenizer_manager = SimpleNamespace(tokenizer=tokenizer)
    chat._tokenizer_auto_adds_specials = len(tokenizer.encode("")) > 0
    return chat


print("1. gemma")
gemma = get_tokenizer("mlx-community/gemma-4-26b-a4b-it-4bit")
chat = serving(gemma)
prompt = gemma.apply_chat_template([{"role": "user", "content": "Say hi."}], tokenize=False, add_generation_prompt=True)
check("the template starts with <bos>", prompt.startswith(gemma.bos_token), prompt[:20])
check("the loader's tokenizer adds BOS (the 1.0 behaviour)", gemma.encode("x")[:1] == [gemma.bos_token_id])
text = chat._strip_template_bos(prompt)
ids = gemma.encode(text)
check("the engine's encode of the text starts with one BOS",
      ids[:1] == [gemma.bos_token_id] and ids[1] != gemma.bos_token_id, ids[:4])
check("and equals the template encoded without specials", ids == gemma.encode(prompt, add_special_tokens=False))

print("2. left alone")
check("a prompt without a leading BOS", chat._strip_template_bos("hello") == "hello")
check("a non-string prompt", chat._strip_template_bos(None) is None)
qwen = get_tokenizer("mlx-community/Qwen3.6-35B-A3B-4bit")
qprompt = qwen.apply_chat_template([{"role": "user", "content": "Say hi."}], tokenize=False, add_generation_prompt=True)
check("a tokenizer that adds no BOS (Qwen)", serving(qwen)._strip_template_bos(qprompt) == qprompt)

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
