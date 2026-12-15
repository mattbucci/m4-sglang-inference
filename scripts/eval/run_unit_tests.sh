#!/bin/bash
# run_unit_tests.sh: every test that needs no server.
#
#   scripts/eval/test_*_unit.py, scripts/eval/test_incremental_tokenizer.py   per-patch tests (MLX, CPU or GPU)
#   evals/swebench/test_*.py                                                  harness tests (sandbox, proxy)
#
# A test passes with exit 0; one that prints a line starting with SKIP (a checkpoint that is not
# in the Hugging Face cache, an mlx-lm without the model family) counts as skipped. Tests for the
# Inkling 2 and Qwen4 model families skip in the main env and run in theirs
# (`conda activate sglang-100-inkling`, `sglang-100-qwen4`).
#
#   bash scripts/eval/run_unit_tests.sh              # all
#   bash scripts/eval/run_unit_tests.sh sandbox swa  # names containing any of these words
#   KEEP_LOGS=<dir> bash scripts/eval/run_unit_tests.sh
#
# Exit 0 when nothing failed. HF_HUB_OFFLINE=1 is set: a test never downloads.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
PY="${PYTHON:-python}"
LOGS="${KEEP_LOGS:-$(mktemp -d)}"; mkdir -p "$LOGS"
TESTS=(scripts/eval/test_*_unit.py scripts/eval/test_incremental_tokenizer.py evals/swebench/test_*.py)
pass=0; skip=0; fail=0; failed=()
for t in "${TESTS[@]}"; do
    [ -f "$t" ] || continue
    name=$(basename "$t" .py)
    if [ $# -gt 0 ]; then
        want=0; for w in "$@"; do case "$name" in *"$w"*) want=1 ;; esac; done
        [ "$want" = 1 ] || continue
    fi
    log="$LOGS/$name.log"
    t0=$SECONDS
    if "$PY" "$t" > "$log" 2>&1; then
        if grep -q "^SKIP" "$log"; then
            skip=$((skip + 1)); printf '  SKIP  %-52s %s\n' "$name" "$(grep -m1 '^SKIP' "$log" | cut -c1-90)"
        else
            pass=$((pass + 1)); printf '  ok    %-52s %3ds  %s\n' "$name" $((SECONDS - t0)) "$(tail -1 "$log" | cut -c1-50)"
        fi
    else
        fail=$((fail + 1)); failed+=("$name"); printf '  FAIL  %-52s (log: %s)\n' "$name" "$log"
        tail -8 "$log" | sed 's/^/        /'
    fi
done
echo "unit tests: $pass passed, $skip skipped, $fail failed"
[ "$fail" = 0 ] || { echo "failed: ${failed[*]}"; exit 1; }
