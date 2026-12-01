"""Flint decode at depth under MLX_SDPA_BLOCKS, one prefill per depth, arms
interleaved (issue #26). Raw MLX, pipelined loop, 96-step segments."""
import json, os, statistics, sys
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import mlx_decode_census as c

model = os.environ.get("MODEL", "mlx-community/flint-oQ8e")
mx.set_cache_limit(2 * 2**30)
d = c.resolve_model_dir(model)
# oQ checkpoints keep mlx-vlm's ``language_model.`` prefix; the serving tree's loader strips it
import pathlib
import mlx_lm.utils as mu
from sglang.srt.hardware_backend.mlx.text_checkpoint import load_text_model
mu.load_model = lambda path, **kw: load_text_model(pathlib.Path(path), False)
eng = c.Engine(d)
ARMS = [0, 128, 192, 256, 512]
out = {}
for depth in [int(x) for x in sys.argv[1].split(",")]:
    ids = c.prompt_ids(d, depth)
    eng.prefill(ids, 1024)
    y = mx.array([ids[-1]], dtype=mx.int32)
    y, _ = c.loop_pipelined(eng.step_full, y, 32)
    seg = {a: [] for a in ARMS}
    for rnd in range(4):
        for a in (ARMS if rnd % 2 == 0 else ARMS[::-1]):
            if a: os.environ["MLX_SDPA_BLOCKS"] = str(a)
            else: os.environ.pop("MLX_SDPA_BLOCKS", None)
            y, _ = c.loop_pipelined(eng.step_full, y, 8)
            y, t = c.loop_pipelined(eng.step_full, y, 96)
            seg[a].append(statistics.median(t))
    os.environ.pop("MLX_SDPA_BLOCKS", None)
    row = {str(a or "stock"): {"ms": round(statistics.median(v), 3), "tok_s": round(1000 / statistics.median(v), 2),
                               "segs": [round(x, 3) for x in v]} for a, v in seg.items()}
    out[depth] = row; print(depth, json.dumps(row), flush=True)
    json.dump({"model": model, "rows": out}, open(sys.argv[2], "w"), indent=1)
