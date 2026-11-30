#!/bin/bash
# Extract the multi-token-prediction head of a Qwen3.5-family checkpoint into a
# standalone draft directory (patch 067). MLX conversions drop the head, so it
# comes from the original repo: only the shards holding `mtp.*` tensors are
# fetched (4.5 GB for Qwen3.6-27B, 6 GB for Qwen3.6-35B-A3B) and removed again.
#
#   scripts/extract_qwen_mtp.sh Qwen/Qwen3.6-27B        # -> $MTP_DRAFTS/Qwen3.6-27B-mtp
#
# MTP_DRAFTS defaults to ~/AI/models/mtp-drafts, where launch.sh looks.
set -euo pipefail
REPO="${1:?usage: extract_qwen_mtp.sh <hf repo of the original checkpoint>}"
OUT="${MTP_DRAFTS:-$HOME/AI/models/mtp-drafts}/$(basename "$REPO")-mtp"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
activate_venv
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
python3 - "$REPO" "$WORK" <<'PY'
import json, sys
from huggingface_hub import hf_hub_download
repo, work = sys.argv[1:3]
index = hf_hub_download(repo, "model.safetensors.index.json", local_dir=work)
shards = sorted({f for k, f in json.load(open(index))["weight_map"].items() if k.startswith("mtp.")})
if not shards:
    sys.exit(f"{repo} has no mtp.* tensors")
for name in ["config.json", *shards]:
    print("fetching", name, flush=True)
    hf_hub_download(repo, name, local_dir=work)
PY
python3 -m mlx_vlm.speculative.drafters.qwen3_5_mtp.split --model "$WORK" --output "$OUT"
du -sh "$OUT"
