# Qwen4 vision (patch 080)

`scripts/launch.sh qwen4` (now `--enable-multimodal`) on port 23340, SGLang v1.0.0 + 70 patches,
env `sglang-100-qwen4`. The server log shows "MLX Qwen4 vision enabled" and no traceback.

| Check | Result |
|-------|--------|
| `probe_vision.py` (red circle on white) | STRONG: colour and shape named, no degradation keywords |
| `probe_video.py` (frames sent as images) | STRONG |
| validate / thinking / codegen / defaults | 3/3, VERIFIED, STRONG, STRONG |
| sessions (4 conversations) | STRONG, worst follow-up 5.67 s |
| tool edit (`--n 6`) | STRONG, 6/6 |
| `image_prefix_check.py` | PASS (below) |

`image_prefix_check.py` asks "What colour is the shape?" about a red circle, follows up with "And
what shape is it?", then opens a new conversation with a blue square of the same size and the same
first question:

| Turn | Answer | Prompt tokens | Served from the native prefix cache |
|------|--------|--------------:|------------------------------------:|
| red circle, first turn | red | | |
| follow-up | circle | 252 | 214 (the image's 196 tokens included) |
| blue square, new conversation | blue | 230 | 0 |

The cache keys each image's pad tokens by a hash of its pixels: the follow-up reuses the image it
saw, and the second image, whose token ids are identical, is not served the first one's state.

`scripts/eval/test_qwen4_vision_unit.py` (14/14) covers the processor, the tower on HF patch rows
(bit-identical to mlx-lm's tower on the image), the deltas and keys, and chunked inputs from any
start.
