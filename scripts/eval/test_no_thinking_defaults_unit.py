#!/usr/bin/env python3
"""Unit test for patch 084: sampling defaults for chat requests that turn thinking off.

Qwen4's generation config is its card's thinking profile (temperature 1.0, top-p 0.95,
top-k 20); the card's non-thinking profile is temperature 0.7, top-p 0.8, top-k 20,
presence penalty 1.5. ``--sampling-defaults-no-thinking`` supplies the second for
requests that turn thinking off. No server, no model.

  1. Parse: unset is {}, the supported keys pass, an unknown key or a non-object fails.
  2. Argument: registered in the serving namespace and its field order.
  3. Thinking off: enable_thinking false, reasoning_effort none and a server default of
     enable_thinking false select the profile; thinking on or unspecified does not, nor
     does a request that sends any sampling field.
  4. Fields: a request sending none takes the profile, then the generation config; one
     sending temperature 0 (a gate) keeps the generation config and no penalty; a
     thinking request keeps the generation config and no penalty.
  5. Launcher: the card's profile parses; the qwen4 preset documents it as opt-in.

  python scripts/eval/test_no_thinking_defaults_unit.py
"""
import json
import os
import re
import sys

from sglang.srt.arg_groups import field_order
from sglang.srt.arg_groups.fields.serving import Serving
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import (
    OpenAIServingChat,
    parse_no_thinking_sampling_defaults,
)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GEN = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
CARD = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


print("1. parse")
check("unset is {}", parse_no_thinking_sampling_defaults(None) == {})
check("the card's profile parses", parse_no_thinking_sampling_defaults(json.dumps(CARD)) == CARD)
check("an unknown key fails", raises(lambda: parse_no_thinking_sampling_defaults('{"temp": 0.7}')))
check("a non-object fails", raises(lambda: parse_no_thinking_sampling_defaults("[0.7]")))

print("2. argument")
check("registered in the serving namespace, default None",
      Serving.__struct_defaults__[Serving.__struct_fields__.index("sampling_defaults_no_thinking")] is None)
check("listed in the field order after the fallback",
      '"sampling_defaults_fallback",\n    "sampling_defaults_no_thinking",' in open(field_order.__file__).read())


def serving(profile, template_kwargs=None):
    s = object.__new__(OpenAIServingChat)
    s.default_sampling_params = dict(GEN)
    s.no_thinking_sampling_params = dict(profile)
    s.default_chat_template_kwargs = dict(template_kwargs or {})
    return s


def req(**fields):
    return ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}], **fields)


def params(s, r):
    return s._request_sampling_params(r, stop=[])


print("3. thinking off")
s = serving(CARD)
check("enable_thinking false selects the profile",
      s._no_thinking_defaults(req(chat_template_kwargs={"enable_thinking": False})) == CARD)
check("reasoning_effort none selects it", s._no_thinking_defaults(req(reasoning_effort="none")) == CARD)
check("enable_thinking true does not", s._no_thinking_defaults(req(chat_template_kwargs={"enable_thinking": True})) == {})
check("no kwargs (the template's default, thinking) does not", s._no_thinking_defaults(req()) == {})
check("a server default of thinking off selects it",
      serving(CARD, {"enable_thinking": False})._no_thinking_defaults(req()) == CARD)
check("a request sending temperature 0 does not",
      s._no_thinking_defaults(req(temperature=0, chat_template_kwargs={"enable_thinking": False})) == {})
check("nor one sending only presence_penalty 0",
      s._no_thinking_defaults(req(presence_penalty=0.0, chat_template_kwargs={"enable_thinking": False})) == {})
check("without the flag nothing changes",
      serving({})._no_thinking_defaults(req(chat_template_kwargs={"enable_thinking": False})) == {})

print("4. fields")
off = {"chat_template_kwargs": {"enable_thinking": False}}
p = params(s, req(**off))
got = {k: p[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty")}
check("unsent fields take the profile", got == {**CARD, "frequency_penalty": 0.0}, got)
p = params(s, req(temperature=0, **off))
check("a gate's temperature 0 keeps the generation config and no penalty",
      p["temperature"] == 0 and p["presence_penalty"] == 0.0 and p["top_p"] == 0.95, p)
p = params(serving({"temperature": 0.5}), req(**off))
check("a partial profile falls back to the generation config", p["temperature"] == 0.5 and p["top_p"] == 0.95, p)
p = params(s, req())
check("a thinking request keeps the generation config and no penalty",
      p["temperature"] == 1.0 and p["top_p"] == 0.95 and p["presence_penalty"] == 0.0, p)

print("5. launcher")
launch = open(os.path.join(REPO, "scripts/launch.sh")).read()
m = re.search(r"^QWEN4_NO_THINKING='([^']+)'", launch, re.M)
check("launch.sh defines the qwen4 card's profile", bool(m) and json.loads(m.group(1)) == CARD, m and m.group(1))
block = re.search(r"^        qwen4\)\n(.*?)^            ;;", launch, re.M | re.S)
check("the qwen4 preset leaves it opt-in (documented, not set)",
      bool(block) and 'SAMPLING_NO_THINKING="$QWEN4_NO_THINKING"' in block.group(1)
      and not re.search(r"^\s*SAMPLING_NO_THINKING=", block.group(1), re.M))
check("the launcher passes the argument", '--sampling-defaults-no-thinking "$SAMPLING_NO_THINKING"' in launch)

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
