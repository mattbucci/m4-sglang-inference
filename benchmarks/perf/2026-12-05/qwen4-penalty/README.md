# Patches 083 and 084 served: Qwen4's non-thinking profile with the MTP head drafting

`check.sh`: the `qwen4` preset (MTP head, adaptive 0 to 3 drafts) and the preset with the head off
(`DSPARK_DRAFT=`), each running `scripts/bench/draft_mix_decode.py --repeats 2` (three prose and three
code prompts, 200 tokens, thinking off) in three passes: the base modes (greedy; no sampling fields), the
card's non-thinking profile sent by the client (`nothink`: temperature 0.7, top-p 0.8, top-k 20, presence
penalty 1.5) and the same without the penalty (`nothink-nopenalty`). Lookup-decode requests are counted from
the serve log per pass (12 requests a mode plus one warm-up request a pass).

| Arm | greedy | no fields (084: the profile) | profile, client-sent | profile without the penalty |
|---|---:|---:|---:|---:|
| MTP head, prose | 69.0 | 64.0 | 60.5 | 66.9 |
| MTP head, code | 81.7 | 74.2 | 72.9 | 76.7 |
| head off, prose | 61.9 | 52.8 | 54.0 | 62.0 |
| head off, code | 61.9 | 53.4 | 54.2 | 61.5 |

tok/s. Lookup-decode requests on the MTP arm: 25 in the base pass, 13 with the penalty and 13 without, so
every penalized request drafts (083). Without 083 a penalized request on this preset left lookup decode and
decoded at the head-off penalized rate: 54.0 / 54.2 tok/s against 60.5 / 72.9 with it.

The penalty still costs: 9.5 % on prose and 5 % on code with the head (fewer tokens a forward: 1.73 against
1.89, 70 % of drafts kept in both), 13 % with the head off, where a penalized batch never chains decode steps
(patch 050) and the worker rebuilds the penalty rows from the output every step.

084: both boots log `Chat requests with thinking off take default sampling params {'temperature': 0.7,
'top_p': 0.8, 'top_k': 20, 'min_p': 0.0, 'presence_penalty': 1.5}`, and the no-fields mode decodes at the
profile's rates (64.0 / 74.2 with the head, 52.8 / 53.4 without), not at the generation config's.

No traceback in either serve log. `mix-*.json`, `logs/`, `summary.txt`.
