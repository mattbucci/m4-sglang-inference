#!/bin/bash
# Does a draft tried after undrafted steps keep as often as a draft in a drafting run?
# The candidate policy at 122K greedy kept 2 of 9 drafts where one fixed draft keeps 85 % on the same text,
# and in sampled decode every arm drafts little (1.02 to 1.26 tokens a forward) on tries that keep about 25 %.
# The probe arms serve the preset with a cost table under which drafting never pays, so the policy drafts
# nothing and tries one draft every N steps (probe_every N). Each arm: decode_ab greedy (one run a depth,
# six depths) and sampled (three runs a depth). Greedy text does not depend on the drafts, so the share
# kept compares with one draft every step on the same text; sampled text differs by run, so its shares
# compare pooled. probe_kept.py prints the table.
#   k1              one fixed draft every step (the reference)
#   probe4          three undrafted steps (chained on the ordinary path), then one draft
#   probe2          one undrafted step, then one draft
#   probe16         the shipped interval
#   probe4-nochain  probe4 with SGLANG_MLX_LOOKUP_CHAIN=0 (undrafted steps on the lookup path)
#   probe4-free     probe4 with the head's history unbounded (ARMS= to run it)
#   bash probe.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-draft-policy
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
DEEP=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024)
DEPTHS=512,4096,8192,32768,65536,131072
SAMPLED='{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
NEVER='{"1024": {"1": 13.0, "2": 1000.0, "3": 1000.0, "4": 1000.0}}'
trap quiet_end EXIT
echo "queued $(date '+%m-%d %H:%M')"
for arm in ${ARMS:-k1:0:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=1 probe4:4: probe2:2: probe16:16: probe4-nochain:4:SGLANG_MLX_LOOKUP_CHAIN=0}; do
    tag=${arm%%:*}; rest=${arm#*:}; every=${rest%%:*}; extra=${rest#*:}
    quiet_wait 43200 || { echo "  $tag: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 20
    echo "--- $tag $(date +%H:%M) $(quiet_state)"
    serve_arm qwen4 $B/logs/$tag-serve.log "${DEEP[@]}" "SGLANG_MLX_QWEN4_STEP_MS=$NEVER" \
        "SGLANG_MLX_QWEN4_DRAFT_POLICY={\"probe_every\": $every}" ${extra//,/ } > /dev/null || { echo "  $tag: boot failed"; continue; }
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts $DEPTHS --runs 1 \
        --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag greedy: rc=$? $(grep -E '^\[' $B/$tag.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-420)"
    python scripts/bench/decode_ab.py --port 23334 --tag $tag-sampled --tokenizer $M --contexts $DEPTHS --runs 3 \
        --max-tokens 256 --extra-body "$SAMPLED" --out $B/$tag-sampled.json > $B/$tag-sampled.out 2>&1
    echo "  $tag sampled: rc=$? $(grep -E '^\[' $B/$tag-sampled.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-460)"
    echo "  tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
    python3 $B/probe_kept.py $B | sed 's/^/    /'
done
python3 $B/probe_kept.py $B | tee $B/probe.txt
echo "PROBE-DONE $(date '+%m-%d %H:%M')"
