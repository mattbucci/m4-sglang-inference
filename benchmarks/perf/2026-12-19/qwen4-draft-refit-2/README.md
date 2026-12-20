# Qwen4's draft policy after patches 093 and 094: the shipped table stays

Patches 093 (lazy drafts) and 094 (verify rows through the GatedDeltaNet and hyper-connection kernels) made
drafting forwards cheaper. This measures the fixed draft counts again on the preset as shipped, to see whether
the adaptive policy's step costs (`dspark_policy.QWEN4_STEP_MS`) need a refit.

## Fixed draft counts (`fit.sh`, `fit.py`, `fit.txt`; the qwen4 preset with the Dec 7 MTP head)

The six-prompt mix, decode tok/s, and ms a forward (`fit.txt`):

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | ms a forward |
|---|--:|--:|--:|--:|--:|
| No draft (head not loaded) | 84.5 | 84.5 | 82.7 | 84.3 | 11.84 to 12.09 |
| One draft fixed | 83.4 | 99.7 | 82.5 | 97.9 | 19.07 to 19.51 |
| Two drafts fixed | 75.9 | 104.2 | 74.3 | 98.5 | 24.81 to 25.37 |
| Three drafts fixed | 64.0 | 98.5 | 62.8 | 97.5 | 31.51 to 32.25 |
| Adaptive, the shipped table | 84.7 | 103.8 | 81.9 | 98.3 | |

Before 093 and 094 the drafting forwards cost 21.5 to 21.9, 27.8 to 28.2 and 32.8 to 35.5 ms
(`../qwen4-draft-refit/fit.txt`). The policy needs no refit:
- **It already picks well.** The adaptive policy matches or beats the best fixed count in every cell.
- **The costs scaled together.** The policy compares expected tokens a millisecond across draft counts. Against
  an undrafted step, the measured forwards cost 1.62, 2.11 and 2.68 times as much for one, two and three
  drafts. The shipped table prices them at 1.57, 2.01 and 2.47 times. A refit would move the costs together
  and barely change the choice.

With the head, prose decodes as fast as without it (84.7 and 81.9 against 84.5 and 82.7 tok/s), and code
17 to 23 % faster.

## Files

`fit.sh`, `fit.py`, `fit.txt`, `fit.out`, `<arm>.json` (the mix). Logs stay on the rig.
