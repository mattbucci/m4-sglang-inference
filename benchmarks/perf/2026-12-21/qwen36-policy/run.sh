#!/bin/bash
# qwen36's draft policy on agent turns (#72), with the short pick (65,536 ids) the preset is getting.
#   1. Fit: the preset at no draft and one, two and three fixed drafts; decode_ab greedy, depths 0.5K to
#      30K, two runs a depth (../qwen4-draft-policy/fit.py reads the arms).
#   2. Profiles (SGLANG_MLX_LOOKUP_PROFILE, three fixed drafts): qwen36's own omp turns, one a session,
#      256 tokens, thinking on and off, greedy once and the way omp sends them twice.
# draft_policy_sim.py --trace then replays policies on them.
#   bash run.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen36-policy
R=evals/swebench/runs/qwen36-omp-replace-26inst-2026-12-17
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
PICK=SGLANG_MLX_MTP_PICK_ROWS=65536
trap quiet_end EXIT
echo "queued $(date '+%m-%d %H:%M')"
for arm in fit-plain:DSPARK_DRAFT= fit-k1:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=1 \
           fit-k2:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=2 \
           fit-k3:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=3; do
    tag=${arm%%:*}; extra=${arm#*:}
    quiet_wait 43200 || { echo "  $tag: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 15
    echo "--- $tag $(date +%H:%M) $(quiet_state)"
    serve_arm qwen36 $B/logs/$tag-serve.log $PICK ${extra//,/ } > /dev/null || { echo "  $tag: boot failed"; continue; }
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts 512,4096,8192,32768 --runs 2 \
        --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-300)"
    serve_stop
done
python3 $REPO/benchmarks/perf/2026-12-21/qwen4-draft-policy/fit.py $B | tee $B/fit.txt
: > $B/profile-turns.jsonl
echo "--- profile $(date +%H:%M)"
serve_arm qwen36 $B/logs/turns-serve.log $PICK SGLANG_MLX_DSPARK_ADAPTIVE=0 SGLANG_MLX_DSPARK_DRAFTS=3 \
    SGLANG_MLX_LOOKUP_PROFILE=$B/profile-turns.jsonl > /dev/null || { echo "  profile: boot failed"; exit 1; }
for t in on off; do
    for s in greedy:1 defaults:2; do
        python scripts/bench/mtp_head_replay.py --runs $R --thinking $t --per-session 1 --max-tokens 256 \
            --sampling ${s%%:*} --repeats ${s#*:} --log $B/logs/turns-serve.log --arm turns-${s%%:*}-$t \
            --out $B/turns-${s%%:*}-$t.json > $B/turns-${s%%:*}-$t.out 2>&1
        echo "  turns-${s%%:*}-$t: rc=$?"
    done
done
echo "  tracebacks: $(grep -v server_args $B/logs/turns-serve.log | grep -c Traceback); records $(wc -l < $B/profile-turns.jsonl)"
serve_stop
echo "Q36-POLICY-DONE $(date '+%m-%d %H:%M')"
