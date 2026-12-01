"""Prefill attention that skips the keys a causal mask would discard.

A prefill chunk of ``Q`` rows at depth ``d`` attends ``d + Q`` keys under a
causal mask. MLX computes the whole ``Q x (d + Q)`` score matrix and masks the
upper triangle of its last ``Q`` columns: ``Q * Q / 2`` scores that are never
used. Row ``i`` only needs the keys up to its own position, so the queries are
split into blocks and each block reads the keys through its last row, still
under the causal mask. Each row's arithmetic is unchanged and the output has
the same bits (measured on qwen36's shape at 4,096 / 2,048 / 1,024 rows and
depths 4,096 and 28,672).

On qwen36's attention shape a 4,096-row chunk at depth 4,096 takes 96 ms in
one call and 77 ms in 512-row blocks. At depth 0 MLX's square causal path is
already as fast, and that call is left alone.

``SGLANG_MLX_CAUSAL_QUERY_BLOCKS`` sets the block rows (default 512); 0 keeps
MLX's single call.
"""

from __future__ import annotations

import os
from functools import cache
from typing import Any

import mlx.core as mx

# Fewer query rows than this and the call is left alone.
MIN_QUERIES = 1024


@cache
def block_rows() -> int:
    return max(0, int(os.environ.get("SGLANG_MLX_CAUSAL_QUERY_BLOCKS", "512")))


def applies(queries: Any, keys: Any, values: Any, mask: Any) -> bool:
    block = block_rows()
    return (
        block > 0
        and isinstance(mask, str)
        and mask == "causal"
        and isinstance(keys, mx.array)
        and isinstance(values, mx.array)
        and queries.ndim == 4
        and queries.shape[2] >= max(MIN_QUERIES, 2 * block)
        and keys.shape[2] > queries.shape[2]
    )


def install(module: Any) -> bool:
    """Route ``module.scaled_dot_product_attention`` through query blocks for
    causal prefill calls. Returns whether it was installed (once per module)."""
    stock = getattr(module, "scaled_dot_product_attention", None)
    if block_rows() == 0 or stock is None or getattr(stock, "_sglang_query_blocks", False):
        return False

    def scaled_dot_product_attention(queries, keys, values, cache, scale, mask, **kwargs):
        if kwargs or not applies(queries, keys, values, mask):
            return stock(queries, keys, values, cache=cache, scale=scale, mask=mask, **kwargs)
        block, rows = block_rows(), queries.shape[2]
        depth = keys.shape[2] - rows
        return mx.concatenate(
            [
                stock(
                    queries[:, :, start : start + block],
                    keys[:, :, : depth + min(start + block, rows)],
                    values[:, :, : depth + min(start + block, rows)],
                    cache=cache,
                    scale=scale,
                    mask=mask,
                )
                for start in range(0, rows, block)
            ],
            axis=2,
        )

    scaled_dot_product_attention._sglang_query_blocks = True
    module.scaled_dot_product_attention = scaled_dot_product_attention
    return True
