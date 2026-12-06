"""Served image checks for inkling2 (patch 085): shapes and colours drawn here, so each answer is known.
   python image_checks.py <port> <out.json>"""
import base64, io, json, sys, time, urllib.request
from PIL import Image, ImageDraw

port, out = sys.argv[1], sys.argv[2]


def shape(kind, colour, size=(320, 240), bg="white", mode="RGB"):
    im = Image.new(mode, size, (0, 0, 0, 0) if mode == "RGBA" else bg); d = ImageDraw.Draw(im); w, h = size
    r = min(w, h) // 4
    if kind == "circle": d.ellipse((w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r), fill=colour)
    elif kind == "square": d.rectangle((w // 2 - h // 4, h // 4, w // 2 + h // 4, 3 * h // 4), fill=colour)
    else: d.polygon([(w // 2, h // 5), (w // 4, 4 * h // 5), (3 * w // 4, 4 * h // 5)], fill=colour)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def chat(messages, max_tokens=400):
    body = {"model": "default", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none"}
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=600)); u = r["usage"]
    return {"text": (r["choices"][0]["message"]["content"] or "").strip(), "prompt_tokens": u["prompt_tokens"],
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "seconds": round(time.time() - t, 2)}


def img(url): return {"type": "image_url", "image_url": {"url": url}}
def txt(t): return {"type": "text", "text": t}


rows = []
def row(name, r, *words):
    r["name"], r["expected"] = name, list(words)
    r["ok"] = all(w in r["text"].lower() for w in words)
    rows.append(r); print(("PASS " if r["ok"] else "FAIL ") + name, r["prompt_tokens"], r["cached"], r["seconds"], repr(r["text"][:110]), flush=True)


Q = "Name the shape and its colour in three words or fewer."
blue_sq, green_tri, red_circ = shape("square", "blue"), shape("triangle", "green"), shape("circle", "red")
row("blue square", chat([{"role": "user", "content": [img(blue_sq), txt(Q)]}]), "blue", "square")
row("green triangle, same size (prefix key is per image)", chat([{"role": "user", "content": [img(green_tri), txt(Q)]}]), "green", "triangle")
row("blue square again (prefix cache hit)", chat([{"role": "user", "content": [img(blue_sq), txt(Q)]}]), "blue", "square")
two = [{"role": "user", "content": [img(red_circ), img(shape("square", "yellow", size=(200, 200))), txt("Two images. For each, in order, name the shape and its colour.")]}]
a = chat(two); row("two images of different sizes", dict(a), "red", "circle", "yellow", "square")
follow = two + [{"role": "assistant", "content": a["text"]}, {"role": "user", "content": "Which of the two images had the circle: the first or the second? One word."}]
row("follow-up turn over both images", chat(follow), "first")
row("text only on the image-enabled server", chat([{"role": "user", "content": "What is 17 + 25? Answer with the number only."}]), "42")
row("large image (2400 x 1800, scaled to the block limit)", chat([{"role": "user", "content": [img(shape("triangle", "purple", size=(2400, 1800))), txt(Q)]}]), "purple", "triangle")
row("tall image with transparency", chat([{"role": "user", "content": [img(shape("circle", "orange", size=(160, 480), mode="RGBA")), txt(Q)]}]), "orange", "circle")
json.dump(rows, open(out, "w"), indent=1)
print(sum(r["ok"] for r in rows), "/", len(rows))
