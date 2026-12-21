# The MTP head on a bounded history (099) and verify rows through the selection kernels (100)

`../../2026-12-20/qwen4-deep-serving/` found that the `qwen4` preset loses decode speed at depth because its
MTP head holds the whole prompt. These runs decide the fix. All served arms use the 256K recipe
(`CTX=262208 MEM_FRAC=0.5 CHUNKED=1024`), `decode_ab.py`, 256 tokens, display asleep.

## Three configurations, mirrored (`ab.sh`, `ab.out`)

- **shipped**: the preset before these changes (the head keeps the whole prompt).
- **bounded**: `SGLANG_MLX_MTP_HISTORY_ROWS=4096` (change 099).
- **rows**: bounded, plus `SGLANG_MLX_QWEN4_QSA_VERIFY_ROWS=1` with no depth gate (change 100).

Order shipped, bounded, rows, rows, bounded, shipped; the draft policy and its table are the same in all.
Median over both arms' runs, tok/s (ms a token). Greedy text is identical on every arm.

| Prompt tokens | Shipped, greedy | Bounded | Rows | Shipped, sampled | Bounded | Rows |
|--:|--:|--:|--:|--:|--:|--:|
| 479 | 119.1 (8.40) | 119.4 (8.37) | 117.2 (8.53) | 80.5 (12.43) | 80.3 (12.45) | 81.3 (12.30) |
| 3,799 | 85.1 (11.76) | 84.5 (11.83) | 83.4 (11.99) | 76.5 (13.07) | 73.1 (13.68) | 77.1 (12.97) |
| 7,583 | 104.1 (9.61) | 105.1 (9.51) | 104.5 (9.57) | 74.7 (13.39) | 74.2 (13.47) | 74.3 (13.46) |
| 30,391 | 94.3 (10.60) | 97.0 (10.31) | 97.3 (10.28) | 72.1 (13.86) | 73.1 (13.67) | 73.1 (13.68) |
| 60,792 | 84.5 (11.84) | 95.1 (10.51) | 95.8 (10.44) | 68.7 (14.55) | 71.6 (13.96) | 72.1 (13.88) |
| 121,606 | 68.8 (14.54) | 79.4 (12.60) | 81.0 (12.35) | 62.9 (15.91) | 72.9 (13.72) | 69.2 (14.45) |

Six-prompt mix, tok/s on the two arms: greedy prose 85.5 / 84.7 shipped, 84.8 / 84.6 bounded, 84.4 / 84.3
rows; greedy code 103.4 / 102.8, 103.3 / 103.0, 102.9 / 102.8; defaults prose 82.2 / 82.3, 82.9 / 84.7,
83.2 / 82.1; defaults code 101.4 / 99.5, 102.4 / 99.1, 94.6 / 98.2.

- **The bounded head is taken**: +12.6 % greedy at 61K, +15.4 % at 122K, +4 % and +16 % sampled, nothing
  lost below 30K.
- **Verify rows through the selection kernels are taken past 32K**: over the bounded head, greedy +0.7 % at
  61K and +2.0 % at 122K, level at 30K, and 1 % behind at 3.8K, where a launch pair a row loses to mlx-lm's
  batched selection. The shipped change has `VERIFY_MIN_KEYS = 32768`. Sampled arms differ by more than
  that between themselves (each run samples its own text), so they do not resolve it.
- **Two readings to discount.** The first shipped arm's first greedy run at 122K read 17.78 ms against
  14.04 on its second (the median above is the pooled one). And the first shipped arm and the first depth
  of the first bounded arm ran about 3 % faster than their mirrors at 479 tokens (8.25 and 8.30 ms
  against 8.52 and 8.54): a CPU-bound job was running on the performance cores then. The mirrored arms
  bound what that can explain; whether a busy performance core speeds the decode loop is its own question.

Raw drafting cycles with the bounded head, verify rows on mlx-lm's selection and on the kernels
(`cycles-bounded-gdn-hc.json`, `cycles-bounded-gdn-hc-qsa.json` in `../../2026-12-20/qwen4-deep-serving/`):
21.41 / 26.84 / 33.62 ms against 21.40 / 26.96 / 33.49 at 8K for one to three drafts, and 23.75 / 29.51 /
36.24 against 23.12 / 28.82 / 35.57 at 120K.

## The preset as shipped (`gates.sh`, `gates.out`)

Capability gates on the default preset: `validate_capabilities` 3/3, thinking VERIFIED, vision, codegen
and defaults STRONG. The server logs `head history bounded at 4096 rows` and `verify rows select through
them`.

One cold sampled request a depth, 256 tokens (`qwen4-deep.json`; the protocol and lengths of
`../../2026-12-20/deep-refresh/`):

| Prompt tokens | Decode tok/s | Prefill tok/s | Before these changes |
|--:|--:|--:|--:|
| 1,036 | 78.1 | 708 | |
| 32,743 | 71.1 | 617 | |
| 60,255 | 68.3 | 582 | 64.5 |
| 120,479 | 63.0 | 545 | 50.0 |

## Files

`ab.sh`, `ab.out`, `compare-greedy.md`, `compare-sampled.md`, `{base,bounded,rows}{1,2}[-sampled].{json,out}`,
`mix-*.json`, `gates.sh`, `gates.out`, `qwen4-deep.json`. Logs stay on the rig.
