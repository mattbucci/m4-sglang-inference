#!/usr/bin/env python3
"""Unit test for the SWE-bench chart and the ceiling report. CPU only, no server, no download.

  1. bakeoff     aggregate_bakeoff.summarize counts non-empty patches, takes the
                 local scorer's count from scores.jsonl over a recorded one, the
                 Docker count from its summary, and leaves a count with no
                 receipt null.
  2. receipts    every committed benchmarks/quality/bakeoff-*.json equals what the
                 aggregator writes from its run today (no stale cell).
  3. swe chart   cells load in their order, unreadable files are skipped, the
                 chart is written, and no cells draws nothing.
  4. ceiling     attention windows from layer_types, a hybrid pattern or the layer
                 count; checkpoint costs from safetensors headers (routed experts
                 at top_k / experts, embeddings and vision free, quantized
                 weights counted through their scales); KV bytes cut at a window;
                 the decode and prefill ceilings; the hardware rates and their
                 default; measured points from baselines and cold receipts.
  5. ceiling chart  a report with decode and prefill entries is drawn.

  python scripts/eval/test_swebench_ceiling_charts_unit.py
"""
import json
import os
import struct
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts", "bench"))
sys.path.insert(0, os.path.join(REPO, "evals", "swebench"))

import aggregate_bakeoff as ab  # noqa: E402
import ceiling_report as cr  # noqa: E402
import generate_charts as charts  # noqa: E402

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        if isinstance(data, list):
            fh.write("".join(json.dumps(row) + "\n" for row in data))
        else:
            json.dump(data, fh)


tmp = tempfile.mkdtemp()

print("1. bakeoff")
run = os.path.join(tmp, "runs", "cell")
write(os.path.join(run, "predictions.jsonl"), [
    {"instance_id": "a", "model_patch": "diff --git a/x b/x\n"},
    {"instance_id": "b", "model_patch": "  \n"},
    {"instance_id": "c", "model_patch": None},
    {"instance_id": "d", "model_patch": "diff --git a/y b/y\n"},
])
write(os.path.join(run, "scores.jsonl"), [{"instance_id": "a", "resolved": True}, {"instance_id": "d", "resolved": False}])
cell = {"key": "k", "label": "L", "preset": "p", "scaffold": "omp", "run": run, "wall_min": 12, "local_resolved": 3}
row = ab.summarize(cell)
check("every prediction counted", row["total_predictions"] == 4, row)
check("blank and missing patches are empty", row["non_empty"] == 2, row["non_empty"])
check("scores.jsonl overrides a recorded local count", row["resolved_local"] == 1, row["resolved_local"])
check("no Docker summary leaves the Docker count null", row["resolved_docker"] is None)
os.remove(os.path.join(run, "scores.jsonl"))
check("without scores.jsonl the recorded local count stands", ab.summarize(cell)["resolved_local"] == 3)
bare = dict(cell)
bare.pop("local_resolved")
check("no local receipt leaves the local count null", ab.summarize(bare)["resolved_local"] is None)
write(os.path.join(tmp, "exports", "docker.json"), {"resolved": 2})
export = {"key": "e", "label": "E", "preset": "p", "scaffold": "opencode",
          "predictions": os.path.join(run, "predictions.jsonl"), "docker": os.path.join(tmp, "exports", "docker.json")}
row = ab.summarize(export)
check("an export takes its Docker count from the summary", row["resolved_docker"] == 2 and row["resolved_local"] is None, row)

print("2. receipts")
stale = []
for order, c in enumerate(ab.CELLS):
    want = dict(ab.summarize(c), order=order)
    path = os.path.join(REPO, "benchmarks", "quality", f"bakeoff-{c['key']}.json")
    have = charts._read_json(path)
    if have != want:
        stale.append(c["key"])
check("committed cells equal the aggregator's output", not stale, stale)
committed = sorted(n for n in os.listdir(os.path.join(REPO, "benchmarks", "quality")) if n.startswith("bakeoff-"))
declared = sorted(f"bakeoff-{c['key']}.json" for c in ab.CELLS)
check("every committed cell is declared in CELLS", committed == declared, sorted(set(committed) ^ set(declared)))

print("3. swe chart")
bench = os.path.join(tmp, "bench")
write(os.path.join(bench, "quality", "bakeoff-b.json"),
      {"label": "second", "order": 1, "total_predictions": 26, "non_empty": 20, "resolved_local": 4,
       "resolved_docker": None, "wall_min": 60})
write(os.path.join(bench, "quality", "bakeoff-a.json"),
      {"label": "first", "order": 0, "total_predictions": 26, "non_empty": 25, "resolved_local": None,
       "resolved_docker": 9})
with open(os.path.join(bench, "quality", "bakeoff-broken.json"), "w") as fh:
    fh.write("{not json")
cells = charts.swebench_cells(bench)
check("cells load in their order, the unreadable one skipped", [c["label"] for c in cells] == ["first", "second"],
      [c.get("label") for c in cells])
out = charts.make_swebench_chart(os.path.join(tmp, "swe.png"), bench)
check("the chart is written", out and os.path.getsize(out) > 10_000, out)
empty = os.path.join(tmp, "empty")
os.makedirs(os.path.join(empty, "quality"))
check("no cells draws nothing", charts.make_swebench_chart(os.path.join(tmp, "none.png"), empty) is None
      and not os.path.exists(os.path.join(tmp, "none.png")))

print("4. ceiling")
check("layer_types: sliding layers take the window, others the prefix",
      cr.attention_layers({"layer_types": ["sliding_attention", "full_attention", "linear_attention"],
                           "sliding_window": 512}) == [512, None])
check("a hybrid pattern counts its attention layers", cr.attention_layers({"hybrid_override_pattern": "M*M-M*"}) == [None, None])
check("otherwise every layer attends to the prefix", cr.attention_layers({"num_hidden_layers": 3}) == [None] * 3)


def safetensors(path, tensors):
    header = json.dumps({name: {"dtype": dt, "shape": shape, "data_offsets": [0, 0]} for name, (dt, shape) in tensors.items()})
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header)) + header.encode())


ckpt = os.path.join(tmp, "ckpt")
os.makedirs(ckpt)
write(os.path.join(ckpt, "config.json"), {
    "quantization": {"group_size": 64, "bits": 4},
    "text_config": {"num_experts": 8, "num_experts_per_tok": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "head_dim": 16, "hidden_size": 64, "num_hidden_layers": 2,
                    "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 100},
})
safetensors(os.path.join(ckpt, "model.safetensors"), {
    # 8 experts x 32 rows x 8 packed U32 (64 four-bit values): one scale group per row
    "model.layers.0.mlp.switch_mlp.up_proj.weight": ("U32", [8, 32, 8]),
    "model.layers.0.mlp.switch_mlp.up_proj.scales": ("BF16", [8, 32, 1]),
    "model.layers.0.self_attn.q_proj.weight": ("BF16", [64, 64]),
    "model.embed_tokens.weight": ("BF16", [1000, 64]),
    "vision_tower.patch.weight": ("BF16", [64, 64]),
    "lm_head.weight": ("BF16", [1000, 64]),
})
costs = cr.checkpoint_costs(ckpt)
experts_bytes = (8 * 32 * 8 * 4 + 8 * 32 * 2) * 2 // 8
by = costs["read_bytes_by_family"]
check("routed experts read at top_k / experts", by.get("routed experts") == experts_bytes, by)
check("embeddings and the vision tower read nothing", "embedding" not in by and "vision tower" not in by, by)
check("attention and lm_head read whole", by.get("attention") == 64 * 64 * 2 and by.get("lm_head") == 1000 * 64 * 2, by)
check("total read is the family sum", costs["read_bytes"] == sum(by.values()))
# quantized experts: 8 x 32 scale groups x 64 = 16384 weights, 2 of 8 active; attention 4096; lm_head excluded
check("prefill weights count quantized weights through their scales, lm_head excluded",
      costs["prefill_weights"] == 16384 * 2 // 8 + 64 * 64, costs["prefill_weights"])
check("KV bytes per position: keys and values, bf16", costs["kv_bytes_per_position"] == 2 * 2 * 16 * 2)
check("a sliding layer stops growing at its window",
      cr.kv_bytes(costs, 1000) == costs["kv_bytes_per_position"] * (100 + 1000), cr.kv_bytes(costs, 1000))
dec = cr.decode_ceiling(costs, 1000, 100.0)
check("decode ceiling is the read rate over weights plus KV",
      abs(dec - 100e9 / (costs["read_bytes"] + cr.kv_bytes(costs, 1000))) < 1e-6, dec)
pre = cr.prefill_ceiling(costs, 1000, 1000.0)
attn = costs["attention_flops_per_position"] * (100 + 500)
check("prefill ceiling uses the mean prefix, cut at the window",
      abs(pre - 1000e9 / (2.0 * costs["prefill_weights"] + attn)) < 1e-6, pre)

probe = os.path.join(tmp, "probe.json")
write(probe, {"bandwidth": [{"case": "gpu stream read", "gb_per_s": 250.0}, {"case": "qmm one row 4bit", "gb_per_s": 180.0}],
              "compute": [{"case": "qmm 4bit 2048 rows", "gflops": 9000.0}, {"case": "bf16 matmul", "gflops": 12000.0}]})
hw = cr.hardware_rates([probe])
check("the bus and the best matmul set the rates",
      hw["read_gb_s"] == 250.0 and hw["prefill_gflops"] == 12000.0 and hw["one_row_qmm_gb_s"] == 180.0
      and hw["many_row_qmm_gflops"] == 9000.0, hw)
none = cr.hardware_rates([])
check("no probe receipt falls back to the default read rate",
      none["read_gb_s"] == cr.DEFAULT_READ_GB_S and none["prefill_gflops"] is None, none)

baselines = {"m": {"1024": {"actual_input_tokens": 1000, "tok_per_sec": 50.0, "ttft_ms": 500.0}, "_note": "skip"}}
write(os.path.join(bench, "cold-a.json"), {"cold": [
    {"target": 131072, "cold": {"prompt_tokens": 130000, "decode_tok_s": 20.0}, "prefill_tok_s": 400.0},
    {"target": 1024, "cold": {"prompt_tokens": 1010, "decode_tok_s": 99.0}},
    {"target": 60000, "cold": {"prompt_tokens": 60000, "decode_tok_s": 30.0}},
]})
write(os.path.join(bench, "cold-b.json"), {"cold": [
    {"target": 131072, "cold": {"prompt_tokens": 132000, "decode_tok_s": 22.0}, "prefill_tok_s": 600.0},
]})
points = cr.measured_points({"baseline": "m", "cold": ["cold-a.json", "cold-b.json"]}, baselines, bench)
check("a baseline rung gives decode and prefill from TTFT",
      points.get(1024) == {"decode": 50.0, "input": 1000, "prefill": 2000.0}, points.get(1024))
check("cold receipts average onto the nearest depth",
      points.get(131072) == {"decode": 21.0, "input": 131000, "prefill": 500.0}, points.get(131072))
check("a cold point never replaces a baseline rung, and one far from every depth is dropped",
      sorted(points) == [1024, 131072], sorted(points))

print("5. ceiling chart")
key = next(iter(charts.MODELS))
report = {"hardware": {"read_gb_s": 250.0, "prefill_gflops": 12000.0}, "models": [{
    "key": key, "label": charts.MODELS[key]["label"], "depths": {
        "1024": {"input_tokens": 1000, "decode_tok_s": 50.0, "decode_ceiling_tok_s": 80.0, "decode_pct": 62.5,
                 "prefill_tok_s": 2000.0, "prefill_ceiling_tok_s": 4000.0, "prefill_pct": 50.0},
        "131072": {"input_tokens": 131000, "decode_tok_s": 20.0, "decode_ceiling_tok_s": 30.0, "decode_pct": 66.7}}}]}
chart = os.path.join(tmp, "ceiling.png")
cr.make_chart(report, chart)
check("a decode and prefill report is drawn", os.path.isfile(chart) and os.path.getsize(chart) > 10_000)

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
