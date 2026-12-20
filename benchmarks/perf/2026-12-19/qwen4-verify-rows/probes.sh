#!/bin/bash
# Raw MLX for patch 094's final form (SGLANG_MLX_QWEN4_VERIFY_KERNELS: GatedDeltaNet and hyper-connection
# kernels on verify rows) against the preset: verify forwards of 1 to 4 rows (host or GPU paced), what each
# part costs a row, and how far verify rows drift from one-row decode (oracle drafts).   bash probes.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/qwen4-verify-rows
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100-qwen4
source scripts/bench/quiet_gpu.sh
export MLX_MAX_MB_PER_BUFFER=200 SGLANG_USE_MLX=1
quiet_begin
for d in 1024 8192; do
    python scripts/bench/qwen4_verify_rows_split.py --depth $d --verify-kernels gdn,hc --out $B/split-094-$d.json 2>&1 \
        | grep -E '^rows|Error|Trace' | sed "s/^/  094 $d: /"
done
python scripts/bench/qwen4_verify_parts.py --verify-kernels gdn,hc --out $B/parts-094.json 2>&1 | grep -E '^rows|Error|Trace' | sed 's/^/  094 parts: /'
F=moe_router,decode_linears,qwen4_hc,qwen4_gdn,qwen4_moe,qwen4_qsa
python scripts/bench/qwen4_verify_vs_plain.py --fuse $F --verify-kernels gdn,hc --out $B/fidelity-094.json 2>&1 \
    | grep -E '^oracle|^wrong|Error|Trace' | sed 's/^/  094 fidelity: /'
quiet_end
echo "PROBES-DONE $(date +%H:%M)"
# Served plain decode (no head) on decode_ab's prompts: whose greedy text, base's or 094's, matches it.
conda activate sglang-100
source scripts/bench/serve_arm.sh
M=$HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/8f55c0174eea7d6ee46ccaefdc1b59b219800209
serve_arm qwen4 $B/logs/plain-serve.log CTX=40960 DSPARK_DRAFT= > /dev/null && {
    quiet_begin
    python scripts/bench/decode_ab.py --port 23334 --tag plain --tokenizer $M --contexts 512,4096,8192,32768 \
        --runs 1 --max-tokens 256 --out $B/plain.json > $B/plain.out 2>&1
    quiet_end
    python scripts/bench/decode_ab.py --compare $B/plain.json $B/base1.json $B/rows1.json > $B/compare-plain.md 2>&1
    cat $B/compare-plain.md
}
serve_stop
echo "PLAIN-DONE $(date +%H:%M)"
