#!/usr/bin/env bash
# Second conda env for the `inkling2` preset: a clone of the main env with
# mlx-lm pinned to ml-explore/mlx-lm#2086 (Inkling 2 Mini), which sits on
# mlx-lm's per-model package layout (#2082). The main env keeps the pinned
# mlx-lm every other preset is gated on; patch 044 lets the backend import
# under both layouts. SGLang itself is the shared editable tree.
#
#   bash scripts/setup.sh            # main env first
#   bash scripts/setup_inkling_env.sh
#
# INKLING_CONDA_ENV / CONDA_ENV override the env names.
set -euo pipefail
SRC_ENV="${CONDA_ENV:-sglang-0523}"
DST_ENV="${INKLING_CONDA_ENV:-sglang-0523-inkling}"
# Head of ml-explore/mlx-lm#2086; contains the main env's pin (736ab0d).
MLX_LM_INKLING="e2b5bbd3bd9d186dea895e60802aa765e70b9d93"

source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | awk '{print $1}' | grep -qx "$DST_ENV"; then
    echo "env $DST_ENV exists; reinstalling mlx-lm only"
else
    conda create -q -y -n "$DST_ENV" --clone "$SRC_ENV"
fi
conda activate "$DST_ENV"
pip install -q --no-deps "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@$MLX_LM_INKLING"
python -c 'from mlx_lm.models.inkling2 import Model; import mlx_lm; print("mlx-lm", mlx_lm.__version__, "with Inkling 2")'
