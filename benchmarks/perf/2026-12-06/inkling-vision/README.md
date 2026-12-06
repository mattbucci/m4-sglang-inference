# Patch 085 served: Inkling-2-Mini reads images

The `inkling2` preset as shipped (`--enable-multimodal`, four slots, DSpark draft, native prefix cache),
SGLang v1.0.0 with patches through 085, on port 23350 while the quality sweep held port 23340.

| Gate | Result |
|---|---|
| `validate_capabilities.py` | 3/3 |
| `probe_thinking.py` | VERIFIED |
| `probe_codegen.py --max-tokens 2048` | STRONG |
| `probe_defaults.py` | STRONG |
| `probe_vision.py` | STRONG ("A red circle with a thin black outline centered on a white background.", 49 image tokens) |

`image_checks.py` (shapes drawn in the script, thinking off, greedy), `image-checks.json`: 8/8.

| Check | Prompt tokens | Reply |
|---|---:|---|
| Blue square, 320 x 240 | 76 | Blue square |
| Green triangle, same size | 76 | Green triangle |
| Blue square again | 76 | Blue square |
| Red circle and a 200 x 200 yellow square in one turn | 108 | 1. Red circle 2. Yellow square |
| Follow-up turn: which image had the circle | 142 | first |
| Text only | 27 | 42 |
| Purple triangle, 2400 x 1800 | 1,000 | Purple triangle |
| Orange circle, 160 x 480 with a transparent background | 76 | Orange circle |

- A 320 x 240 image is 48 image tokens (8 x 6 blocks of 40 pixels).
- The 2400 x 1800 image is scaled to fit 1,024 blocks (`SGLANG_INKLING2_IMAGE_MAX_TOKENS`).
- The prefix cache serves a repeated image and the follow-up turn (serve log: "60 of 76 prompt tokens
  cached", "92 of 142"); the same-size green triangle after the blue square is read as its own image.

No traceback in the serve log. `logs/` holds the gate outputs and the serve log.
