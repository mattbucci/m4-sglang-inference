#!/usr/bin/env bash
# Third conda env for the `qwen4` preset: a clone of the main env with mlx-lm
# pinned to ml-explore/mlx-lm#2141 (Qwen4 MoE with image input), which sits on
# mlx-lm's per-model package layout (#2082) like the Inkling env. The main env
# keeps the pinned mlx-lm every other preset is gated on; patch 044 lets the
# backend import under both layouts. SGLang itself is the shared editable tree.
#
#   bash scripts/setup.sh            # main env first
#   bash scripts/setup_qwen4_env.sh
#
# QWEN4_CONDA_ENV / CONDA_ENV override the env names.
set -euo pipefail
SRC_ENV="${CONDA_ENV:-sglang-0523}"
DST_ENV="${QWEN4_CONDA_ENV:-sglang-0523-qwen4}"
# Head of ml-explore/mlx-lm#2141 (qwen4_exp: QSA sparse attention, hyper-connections,
# n-gram embedding, vision tower).
MLX_LM_QWEN4="9e1accb772d078c8702a5173b0ba4dfc3d50d030"

source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | awk '{print $1}' | grep -qx "$DST_ENV"; then
    echo "env $DST_ENV exists; reinstalling mlx-lm only"
else
    conda create -q -y -n "$DST_ENV" --clone "$SRC_ENV"
fi
conda activate "$DST_ENV"
pip install -q --no-deps "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@$MLX_LM_QWEN4"
python -c 'from mlx_lm.models.qwen4_exp import Model; import mlx_lm; print("mlx-lm", mlx_lm.__version__, "with Qwen4")'
