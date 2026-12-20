#!/usr/bin/env python3
"""Unit test for patch 085 (Inkling 2 images in native cache mode). No server; loads only
the vision tower of the cached mlx-community/Inkling-2-Mini-4bit.

  1. Processor: the NumPy image steps (block canvas, -1 padding, checkerboard under
     transparency) equal mlx-lm's Inkling 2 processor; an image over the block limit is
     scaled down to fit; one image token per image becomes one per block, the feature a
     row per block.
  2. Tower: block rows put back into an image (block_image) are the reference's pixels,
     and the tower on them equals the tower on the reference's, bit for bit.
  3. ImagePrompt: spans per image, a prefix-cache key per image that repeats for the
     same pixels and differs for other pixels or another grid.
  4. Chunked embeddings: the text model's per-chunk embeddings, joined, equal
     embed_inputs on the whole prompt, from any start (a prefix-cache hit) and any chunk
     size; decode past the prompt unbinds; a text-only chunk gets no embeddings.

  HF_HUB_OFFLINE=1 python scripts/eval/test_inkling2_vision_unit.py   (sglang-101-inkling env)
"""
import glob
import io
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

try:
    from mlx_lm.models.inkling2.config import ModelArgs
    from mlx_lm.models.inkling2.processor import Processor
    from mlx_lm.models.inkling2.vision import VisionModel
except ImportError:
    print("SKIP: this env's mlx-lm has no inkling2 (run in sglang-101-inkling)")
    sys.exit(0)

from sglang.srt.hardware_backend.mlx import inkling2_vision  # noqa: E402
from sglang.srt.multimodal.processors import inkling2_mlx as proc  # noqa: E402

REPO = "mlx-community/Inkling-2-Mini-4bit"
fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    detail = "" if cond else str(detail)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")


snaps = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{REPO.replace('/', '--')}/snapshots/*/"))
if not snaps:
    print(f"SKIP: {REPO} is not in the Hugging Face cache")
    sys.exit(0)
snap = snaps[0]
cfg = json.load(open(snap + "config.json"))
args = ModelArgs.from_dict(cfg)
TOKEN = int(args.image_token_id)
BLOCK = args.vision.native_patch_size * args.vision.adapter_merge_size
reference = Processor.from_config(cfg)

print("1. processor")
rng = np.random.RandomState(0)
img_a = (rng.rand(130, 215, 3) * 255).astype(np.uint8)
img_b = (rng.rand(80, 80, 3) * 255).astype(np.uint8)
rgba = (rng.rand(64, 96, 4) * 255).astype(np.uint8)


def png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


check("block is 40 pixels", BLOCK == 40 and reference.block_size == 40, BLOCK)
loaded = proc.load_image(png(img_a), block=BLOCK, max_tokens=1024)
check("PNG bytes load as the same pixels", np.array_equal(loaded, img_a))
blocks, rows, cols = proc.image_blocks(loaded, BLOCK)
ref_pixels, ref_tokens = reference.preprocess_image(img_a)
check("one row per block", blocks.shape == (rows * cols, BLOCK * BLOCK * 3) and rows * cols == ref_tokens, blocks.shape)
check("grid is ceil(H / 40) x ceil(W / 40)", (rows, cols) == (4, 6), (rows, cols))
ref_alpha = reference.load_image(io.BytesIO(png(rgba)))
check("transparency goes on the reference's checkerboard",
      np.array_equal(proc.load_image(png(rgba), block=BLOCK, max_tokens=1024), ref_alpha))
big = (rng.rand(900, 2400, 3) * 255).astype(np.uint8)
small = proc.load_image(png(big), block=BLOCK, max_tokens=64)
sr, sc = -(-small.shape[0] // BLOCK), -(-small.shape[1] // BLOCK)
check("an image over the block limit is scaled down to fit", sr * sc <= 64 and sr * sc >= 40, small.shape)
check("the scaled image keeps its aspect ratio", abs(small.shape[1] / small.shape[0] - 2400 / 900) < 0.05, small.shape)
check("an image under the limit is not resized",
      proc.load_image(png(img_b), block=BLOCK, max_tokens=4).shape == img_b.shape)


class _Processor(proc.Inkling2MultimodalProcessor):
    def __init__(self):  # the pure part only: no server args, no tokenizer
        self.block, self.IMAGE_TOKEN_ID, self.max_tokens, self.enabled = BLOCK, TOKEN, 1024, True


p = _Processor()
text_ids = [11, 12, TOKEN, 13, 14, TOKEN, 15]
out = p.assemble(text_ids, [img_a, img_b])
n_a, n_b = 4 * 6, 2 * 2
check("each image token repeats once per block", out.input_ids.count(TOKEN) == n_a + n_b and len(out.input_ids) == 5 + n_a + n_b)
check("offsets are each image's token span",
      [i.offsets for i in out.mm_items] == [[(2, 2 + n_a - 1)], [(2 + n_a + 2, 2 + n_a + 2 + n_b - 1)]],
      [i.offsets for i in out.mm_items])
check("grid rows are (1, rows, cols)",
      [i.model_specific_data["image_grid_thw"].tolist() for i in out.mm_items] == [[[1, 4, 6]], [[1, 2, 2]]])
try:
    p.assemble(text_ids, [img_a])
    check("an image count that differs from the image tokens is refused", False)
except ValueError:
    check("an image count that differs from the image tokens is refused", True)

print("2. tower")
tower = VisionModel(args.vision, args.text.hidden_size)
weights = {}
for f in sorted(glob.glob(snap + "model-*.safetensors")):
    for k, v in mx.load(f).items():
        if k.startswith("model.vision_tower."):
            weights[k[len("model.vision_tower."):]] = v
tower.load_weights(list(weights.items()))
mx.eval(tower.parameters())
image = inkling2_vision.block_image(mx.array(blocks), rows, cols, BLOCK)
check("block rows put back equal the reference's pixels", bool(mx.array_equal(image, ref_pixels)), (image.shape, ref_pixels.shape))
ref_rows = tower(ref_pixels)
got_rows = tower(image)
mx.eval(ref_rows, got_rows)
check("the tower gives one row per block", ref_rows.shape == (rows * cols, args.text.hidden_size), ref_rows.shape)
check("the tower on rebuilt pixels equals the reference, bit for bit", bool(mx.array_equal(ref_rows, got_rows)))

print("3. ImagePrompt")
ids = out.input_ids
pv = mx.array(np.concatenate([i.feature.numpy() for i in out.mm_items], axis=0))
grid = np.concatenate([i.model_specific_data["image_grid_thw"].numpy() for i in out.mm_items], axis=0)
prompt = inkling2_vision.ImagePrompt(ids=ids, pixel_values=pv, grid_thw=grid, token_id=TOKEN, block=BLOCK)
check("spans per image", prompt.spans == [(2, 2 + n_a), (2 + n_a + 2, 2 + n_a + 2 + n_b)], prompt.spans)
key = prompt.prefix_key(ids)
check("key keeps the text ids", all(k == i for k, i in zip(key, ids) if i != TOKEN))
ka, kb = key[2], key[2 + n_a + 2]
check("two images, two keys", ka != kb and ka < 0 and kb < 0, (ka, kb))
again = inkling2_vision.ImagePrompt(ids=ids, pixel_values=pv, grid_thw=grid, token_id=TOKEN, block=BLOCK)
check("the same pixels give the same key", again.prefix_key(ids) == key)
wide = p.assemble([TOKEN], [np.zeros((40, 160, 3), np.uint8)])
tall = p.assemble([TOKEN], [np.zeros((160, 40, 3), np.uint8)])


def one_key(o):
    ip = inkling2_vision.ImagePrompt(
        ids=o.input_ids, pixel_values=mx.array(o.mm_items[0].feature.numpy()),
        grid_thw=o.mm_items[0].model_specific_data["image_grid_thw"].numpy(), token_id=TOKEN, block=BLOCK)
    return ip.prefix_key(o.input_ids)[0]


check("the same blocks on another grid give another key", one_key(wide) != one_key(tall))
try:
    inkling2_vision.ImagePrompt(ids=ids[:-3] + [TOKEN] * 3, pixel_values=pv, grid_thw=grid, token_id=TOKEN, block=BLOCK)
    check("a token count that differs from the blocks is refused", False)
except ValueError:
    check("a token count that differs from the blocks is refused", True)

print("4. chunked embeddings")


class _Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(TOKEN + 16, args.text.hidden_size)

    def embed(self, ids):
        return self.table(ids)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        return input_embeddings


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _Text()
        self.vision_tower = tower


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Inner()


class _KV:
    def __init__(self, offset):
        self.offset = offset


fake = _Model()
fake.args = args
check("supports() needs mlx-lm's inkling2 model", not inkling2_vision.supports(fake))
vision = inkling2_vision.Inkling2Vision(fake)
text = fake.model.language_model
from mlx_lm.layers.common import splice  # noqa: E402

arr = mx.array([ids])
all_rows = mx.concatenate([tower(im) for im in prompt.images])
full = splice(text.embed(arr), arr, rows=all_rows, token_id=TOKEN)
mx.eval(full)
ok = True
first_b = prompt.spans[1][0]
for start, chunk in [(0, len(ids)), (0, 7), (1, 5), (5, 13), (first_b, 3), (first_b + 2, 8), (len(ids) - 1, 4)]:
    cache = [[_KV(start)]]
    ip = inkling2_vision.ImagePrompt(ids=ids, pixel_values=pv, grid_thw=grid, token_id=TOKEN, block=BLOCK)
    vision.bind(cache, ip, start=start)
    parts, pos = [], start
    while pos < len(ids):
        n = min(chunk, len(ids) - pos)
        piece = mx.array([ids[pos:pos + n]])
        h = text(piece, cache)
        parts.append(text.embed(piece) if h is None else h)
        pos += n
        cache[0][0].offset = pos
    joined = mx.concatenate(parts, axis=1)
    if not bool(mx.array_equal(joined, full[:, start:])):
        ok = False
        print("    start", start, "chunk", chunk, "differs")
    if text(mx.array([[1]]), cache) is not None or vision._bound:
        ok = False
        print("    start", start, "chunk", chunk, "decode still bound")
check("chunks from any start join to embed_inputs on the whole prompt", ok)
cache = [[_KV(first_b + n_b)]]
ip = inkling2_vision.ImagePrompt(ids=ids, pixel_values=pv, grid_thw=grid, token_id=TOKEN, block=BLOCK)
vision.bind(cache, ip, start=first_b + n_b)
check("a prefix hit past every image runs no tower", ip.rows is None)
check("a text-only chunk gets no embeddings", text(mx.array([ids[-1:]]), cache) is None)
vision.bind(cache, None)
check("bind(None) clears", not vision._bound)
check("no cache, no lookup", text(mx.array([[1, 2]])) is None)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
