#!/bin/bash
# Agent turns the way omp sends them: no sampling fields, so the server decodes with Qwen4's generation
# config (temperature 1.0, top-k 20, top-p 0.95). run.sh replayed the same turns greedily.
# Arms shipped, new, nohead, then mirrored. shipped = the preset; new = run.sh's candidate (the fitted
# table and '{"optimism": 16, "backoff": 10, "burst": true}'); nohead = DSPARK_DRAFT= (no MTP head).
# Each arm: mtp_head_replay.py --sampling defaults --repeats 3, 256 tokens: one turn a session with
# thinking on (26 turns), 13 turns with thinking off. Sampled text differs by request, so arms compare
# on the pooled rate (every timed token over every timed second).
#   bash turns.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-draft-policy
R=evals/swebench/runs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
DEEP=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024)
POLICY='{"optimism": 16, "backoff": 10, "burst": true}'
TABLE=$(cat $B/fit-table.json)
trap quiet_end EXIT
echo "queued $(date '+%m-%d %H:%M')"
for arm in ${ARMS:-shipped1 new1 nohead1 nohead2 new2 shipped2}; do
    tag=turns-$arm
    quiet_wait 43200 || { echo "  $tag: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 20
    echo "--- $tag $(date +%H:%M) $(quiet_state)"
    case $arm in
        new*)    serve_arm qwen4 $B/logs/$tag-serve.log "${DEEP[@]}" "SGLANG_MLX_QWEN4_STEP_MS=$TABLE" \
                     "SGLANG_MLX_QWEN4_DRAFT_POLICY=$POLICY" > /dev/null ;;
        nohead*) serve_arm qwen4 $B/logs/$tag-serve.log "${DEEP[@]}" DSPARK_DRAFT= > /dev/null ;;
        *)       serve_arm qwen4 $B/logs/$tag-serve.log "${DEEP[@]}" > /dev/null ;;
    esac || { echo "  $tag: boot failed"; continue; }
    python scripts/bench/mtp_head_replay.py --runs $R/qwen4-thinking-omp-26inst-2026-12-16 --thinking on --per-session 1 \
        --max-tokens 256 --sampling defaults --repeats 3 --log $B/logs/$tag-serve.log --arm $tag-on \
        --out $B/$tag-on.json > $B/$tag-on.out 2>&1
    echo "  $tag thinking on: rc=$? $(tail -1 $B/$tag-on.out | cut -c1-200)"
    python scripts/bench/mtp_head_replay.py --runs $R/qwen4-omp-allenvs-26inst-2026-12-15 --thinking off --per-session 1 \
        --limit 13 --max-tokens 256 --sampling defaults --repeats 3 --log $B/logs/$tag-serve.log --arm $tag-off \
        --out $B/$tag-off.json > $B/$tag-off.out 2>&1
    echo "  $tag thinking off: rc=$? $(tail -1 $B/$tag-off.out | cut -c1-200)"
    echo "  tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
    for t in on off; do
        python scripts/bench/mtp_head_replay.py --compare $(ls $B/turns-*-$t.json) | sed 's/^/    /'
    done
done
for t in on off; do
    python scripts/bench/mtp_head_replay.py --compare $B/turns-shipped1-$t.json $B/turns-new1-$t.json $B/turns-nohead1-$t.json \
        $B/turns-nohead2-$t.json $B/turns-new2-$t.json $B/turns-shipped2-$t.json > $B/compare-turns-$t.md 2>&1
    cat $B/compare-turns-$t.md
done
echo "TURNS-DONE $(date '+%m-%d %H:%M')"
