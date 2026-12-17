# Qwen4's adaptive draft policy after patch 088: a refit that lost, and what a forward without a draft costs

With patch 088 and the release's Dec 7 MTP head, the six-prompt mix decodes prose faster with no draft at all
than with the head (`../qwen4-hc-kernels/`). The policy picks 0 to 3 drafts a step from
`dspark_policy.QWEN4_STEP_MS`, measured before 088 with a plain step of 13.7 ms. 088 brought the plain step
to 12.8 ms, so this measures the costs again and tries a refitted table.

## Fixed draft counts (`fit.sh`, `fit.py`, `fit.txt`; preset with 088 and the Dec 7 head, display asleep)

Decode tok/s on the mix and ms a forward (each cell's decode time over the server's forward count):

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | ms a forward |
|---|--:|--:|--:|--:|--:|
| No draft (head not loaded) | 79.0 | 79.2 | 77.7 | 77.6 | 12.6 to 12.9 |
| One draft fixed | 74.7 | 87.3 | 73.3 | 86.8 | 21.5 to 21.8 |
| Two drafts fixed | 67.3 | 90.7 | 64.7 | 89.1 | 27.8 to 28.2 |
| Three drafts fixed | 58.1 | 89.2 | 55.2 | 88.3 | 34.5 to 35.6 |
| Adaptive, the shipped table | 72.9 | 89.7 | 72.4 | 88.7 | |
| Adaptive, refitted table (`refit`) | 70.0 | 85.3 | 72.4 | 85.7 | |

The head keeps 59 to 63 % of single drafts on prose and 88 to 90 % on code. Tokens a forward at one, two and
three drafts are 1.62, 1.87 and 2.00 on greedy prose, against 1.88, 2.52 and 3.09 on greedy code.

## The refit (`new.sh`, `replay.sh`)

The refit put the measured plain step in row 1 and the fixed arms in rows 2 to 4 (12.8 / 19.2 / 22.9 / 27.4 ms
at 1K), with a prior from the fixed arms' tokens a forward. It lost everywhere:
- **The mix:** a mean of 78.3 tok/s against 80.9 with the shipped table.
- **One omp turn per archived session** (`mtp_head_replay.py`, as in `../qwen4-mtp-heads/`):

| Policy | Thinking off: tokens a forward | decode tok/s, median | Thinking on: tokens a forward | decode tok/s, median |
|---|--:|--:|--:|--:|
| Shipped table (`old-*`) | 2.80 | 104.7 | 2.59 | 99.6 |
| Refitted table (`new-*`) | 2.61 | 99.8 | 2.33 | 98.9 |

**A forward without a draft is not a plain step while the head is loaded.** The refit arm drafted on 57 of
564 greedy prose forwards and still averaged 15.1 ms a forward. Taking the drafting forwards at the fixed
one-draft cost leaves 14.4 ms for each forward without a draft (14.6 on sampled prose), against 12.8 with the
head not loaded: about 1.7 ms a step. With the head loaded, a step that drafts nothing still runs the
lookup-decode path (`model_runner.py`: the forward that captures the target's streams for the head, and the
head's proposal call). Which part costs the 1.7 ms is not yet measured. With 14.4 as the zero-draft cost,
one draft pays above 51 % acceptance, which prose reaches. The refit's 12.8 made the policy stop drafting
where drafting still paid. The shipped 13.7 sits nearer the real cost, so the shipped table stays.

What the head costs a step it does not draft is the open lever: prose decodes 8 % slower with the head
loaded than without it.

## Files

`fit.sh`, `fit.py`, `fit.txt`, `new.sh`, `replay.sh`, `<arm>.json` (the mix), `old-<off|on>.json` and
`new-<off|on>.json` (the replay, per-turn rows), `*.out`. Server logs stay on the rig.
