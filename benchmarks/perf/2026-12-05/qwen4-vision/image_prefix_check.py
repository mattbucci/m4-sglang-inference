#!/usr/bin/env python3
"""Patch 080's image-keyed prefix cache, served: a follow-up on the same image reuses the
cached image tokens; a different image of the same size and the same text does not, and
is described as itself. Reads the server log for the cached-token lines.
  python image_prefix_check.py --port 23340 --log <server log>"""
import argparse, base64, io, json, re, urllib.request
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=23340); ap.add_argument("--log", required=True)
a = ap.parse_args()

def png(colour, shape):
    im = Image.new("RGB", (448, 448), "white"); d = ImageDraw.Draw(im)
    (d.ellipse if shape == "circle" else d.rectangle)((112, 112, 336, 336), fill=colour)
    b = io.BytesIO(); im.save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

def chat(messages):
    body = {"model": "qwen4", "messages": messages, "max_tokens": 300, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{a.port}/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    return r["choices"][0]["message"]["content"] or "", r["usage"]["prompt_tokens"]

def cached_lines():
    return re.findall(r"native prefix cache: (\d+) of (\d+) prompt tokens cached", open(a.log).read())

q1 = "What colour is the shape? One word."
img_a, img_b = png("red", "circle"), png("blue", "square")
user_a = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_a}}, {"type": "text", "text": q1}]}
n0 = len(cached_lines())
ans1, p1 = chat([user_a])
ans2, p2 = chat([user_a, {"role": "assistant", "content": ans1}, {"role": "user", "content": "And what shape is it? One word."}])
lines = cached_lines()[n0:]
hit2 = int(lines[-1][0]) if lines else 0
user_b = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_b}}, {"type": "text", "text": q1}]}
n1 = len(cached_lines())
ans3, p3 = chat([user_b])
lines_b = cached_lines()[n1:]
hit3 = int(lines_b[-1][0]) if lines_b else 0
image_tokens = (448 // 32) ** 2
res = {
    "turn1": ans1.strip(), "turn2": ans2.strip(), "turn2_prompt": p2, "turn2_cached": hit2,
    "other_image": ans3.strip(), "other_prompt": p3, "other_cached": hit3, "image_tokens": image_tokens,
}
res["follow_up_reuses_image"] = hit2 > image_tokens
res["other_image_misses_image"] = hit3 < p3 - (p3 - image_tokens) + 1 and hit3 < image_tokens
res["answers_right"] = "red" in ans1.lower() and "circle" in ans2.lower() and "blue" in ans3.lower()
print(json.dumps(res, indent=1))
print("PASS" if res["follow_up_reuses_image"] and res["other_image_misses_image"] and res["answers_right"] else "FAIL")
