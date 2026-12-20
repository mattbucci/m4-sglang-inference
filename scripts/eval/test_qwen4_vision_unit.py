#!/usr/bin/env python3
"""Unit test for patch 080 (Qwen4 images in native cache mode). No server; loads only
the vision tower of the cached mlx-community/Qwen4-35B-A3B-4bit (about 1 GB, bf16).

  1. SGLang's processor for the release is Qwen3VLProcessor: one HF patch row per
     16-pixel patch, one image token per merged 2x2 block.
  2. The tower on HF patch rows (tower_rows) equals mlx-lm's tower on the (C, H, W)
     image bit for bit, and the HF rows match the patches mlx-lm cuts from that image.
  3. ImagePrompt: positions and deltas as mlx-lm's embed_inputs computes them; the
     prefix-cache key differs per image and repeats for the same pixels.
  4. Chunked inputs: the trunk's per-chunk embeddings and deltas, joined, equal the
     whole prompt's, from any start (a prefix-cache hit) and any chunk size.

  HF_HUB_OFFLINE=1 python scripts/eval/test_qwen4_vision_unit.py   (sglang-101-qwen4 env)
"""
import glob
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen4_vision  # noqa: E402
from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402

REPO = "mlx-community/Qwen4-35B-A3B-4bit"
fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    detail = "" if cond else str(detail)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")


snap = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{REPO.replace('/', '--')}/snapshots/*/"))[0]
cfg = json.load(open(snap + "config.json"))
TOKEN = cfg["image_token_id"]

print("1. processor")
proc = get_processor(REPO, trust_remote_code=True)
check("SGLang loads Qwen3VLProcessor for qwen4_moe", type(proc).__name__ == "Qwen3VLProcessor", type(proc).__name__)
rng = np.random.RandomState(0)
img_a = (rng.rand(300, 400, 3) * 255).astype(np.uint8)
img_b = (rng.rand(300, 400, 3) * 255).astype(np.uint8)
text = "<|vision_start|><|image_pad|><|vision_end|>Describe.<|vision_start|><|image_pad|><|vision_end|>"
out = proc(text=[text], images=[Image.fromarray(img_a), Image.fromarray(img_b)], return_tensors="np")
grid = out["image_grid_thw"]
ids = out["input_ids"][0].tolist()
check("rows = t*h*w per image", out["pixel_values"].shape[0] == int(grid.prod(axis=1).sum()), grid)
check("image tokens = h*w/4 per image", ids.count(TOKEN) == int((grid[:, 1] * grid[:, 2] // 4).sum()))

print("2. tower")
import importlib.util  # noqa: E402

if importlib.util.find_spec("mlx_lm.models.qwen4_exp") is None:
    print("SKIP: this env's mlx-lm has no qwen4_exp (run in sglang-101-qwen4)")
    raise SystemExit(0)

from mlx_lm.models.qwen4_exp.config import ModelArgs  # noqa: E402
from mlx_lm.models.qwen4_exp.processor import Processor  # noqa: E402
from mlx_lm.models.qwen4_exp.vision import VisionModel  # noqa: E402

args = ModelArgs.from_dict(cfg)
tower = VisionModel(args.vision)
weights = {}
for f in sorted(glob.glob(snap + "model-*.safetensors")):
    for k, v in mx.load(f).items():
        if k.startswith("model.vision_tower."):
            weights[k[len("model.vision_tower."):]] = v
tower.load_weights(list(weights.items()))
mx.eval(tower.parameters())
pixels, ntok = Processor.from_config(cfg).preprocess_image(img_a)
C, H, W = pixels.shape
P, M, T = tower.patch_size, tower.merge, tower.temporal
gh, gw = H // P, W // P
x = pixels.reshape(C, gh // M, M, P, gw // M, M, P).transpose(1, 4, 2, 5, 0, 3, 6)[..., None, :, :]
patches = mx.broadcast_to(x, x.shape[:5] + (T, P, P)).reshape(gh * gw, -1)
ref = tower(pixels)
got = qwen4_vision.tower_rows(tower, patches, gh, gw)
mx.eval(ref, got)
check("tower_rows equals the tower on the image, bit for bit", bool(mx.array_equal(ref, got)), (ref.shape, got.shape))
check("HF grid equals mlx-lm's for the same image", (int(grid[0, 1]), int(grid[0, 2])) == (gh, gw), (grid[0], gh, gw))
hf_rows = mx.array(out["pixel_values"][: gh * gw])
diff = float(mx.abs(hf_rows - patches.astype(mx.float32)).max())
check("HF patch rows match mlx-lm's patches (resize rounding only)", diff < 0.05, diff)
got_hf = qwen4_vision.tower_rows(tower, hf_rows, gh, gw)
cos = float((got_hf * ref).sum() / (mx.linalg.norm(got_hf) * mx.linalg.norm(ref)))
check("the tower on HF rows agrees with the tower on the image", cos > 0.999, cos)

print("3. ImagePrompt")
pv = mx.array(out["pixel_values"])
prompt = qwen4_vision.ImagePrompt(ids=ids, pixel_values=pv, grid_thw=grid, token_id=TOKEN, merge=M)
from mlx_lm.models.qwen4_exp.model import _image_deltas  # noqa: E402

ref_d = _image_deltas(np.array(ids), [(int(g[1]) // M, int(g[2]) // M) for g in grid], TOKEN)
check("deltas equal mlx-lm's", np.array_equal(np.array(prompt.deltas), ref_d))
key = prompt.prefix_key(ids)
check("key keeps the text ids", all(k == i for k, i in zip(key, ids) if i != TOKEN))
ka, kb = prompt.keys
check("two images, two keys", ka != kb and ka < 0 and kb < 0, (ka, kb))
again = qwen4_vision.ImagePrompt(ids=ids, pixel_values=pv, grid_thw=grid, token_id=TOKEN, merge=M)
check("the same pixels give the same key", again.prefix_key(ids) == key)

print("4. chunked inputs")


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(TOKEN + 16, 8)
        self.vision_tower = None
        self.first_attention = 0

    def __call__(self, ids, cache=None, input_embeddings=None, deltas=None):
        return input_embeddings, deltas


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Inner()


class _Tower:
    merge, patch_size = M, P

    def __init__(self):
        self.calls = 0


class _KV:
    def __init__(self, offset):
        self.offset = offset


fake = _Model()
fake.args = type("A", (), {"image_token_id": TOKEN})()
fake.model.vision_tower = _Tower()
vision = qwen4_vision.Qwen4Vision(fake)
n_img = ids.count(TOKEN)
rows_all = mx.arange(n_img * 8, dtype=mx.float32).reshape(n_img, 8)


def fake_embed_from(self, tower, start):
    first = next((i for i, (_, hi) in enumerate(self.spans) if hi > start), None)
    self.row_base = 0 if first is None else sum((gh // M) * (gw // M) for _, gh, gw in self.patches[:first])
    self.rows = None if first is None else rows_all[self.row_base:]


qwen4_vision.ImagePrompt.embed_from = fake_embed_from
full_h = fake.model.embed_tokens(mx.array([ids]))
from mlx_lm.layers.common import splice  # noqa: E402

full_h = splice(full_h, mx.array([ids]), rows=rows_all, token_id=TOKEN)
ok = True
for start, chunk in [(0, len(ids)), (0, 7), (5, 13), (ids.index(TOKEN) + 3, 32), (len(ids) - 4, 2)]:
    cache = [[_KV(start)]]
    p = qwen4_vision.ImagePrompt(ids=ids, pixel_values=pv, grid_thw=grid, token_id=TOKEN, merge=M)
    vision.bind(cache, p, start=start)
    hs, ds, pos = [], [], start
    while pos < len(ids):
        n = min(chunk, len(ids) - pos)
        h, d = fake.model(mx.array([ids[pos:pos + n]]), cache)
        hs.append(h)
        ds.append(d)
        pos += n
        cache[0][0].offset = pos
    h = mx.concatenate(hs, axis=1)
    d = mx.concatenate(ds, axis=1)
    same_h = bool(mx.array_equal(h, full_h[:, start:]))
    same_d = np.array_equal(np.array(d[0]), ref_d[start:])
    if not (same_h and same_d):
        ok = False
        print("    start", start, "chunk", chunk, same_h, same_d)
    h_dec, d_dec = fake.model(mx.array([[1]]), cache)
    if h_dec is not None or d_dec is not None:
        ok = False
check("chunks from any start join to the whole prompt's embeddings and deltas", ok)
check("decode past the prompt unbinds (no inputs injected)", ok and not vision._bound)
vision.bind([[_KV(0)]], None)
check("bind(None) clears", not vision._bound)

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
