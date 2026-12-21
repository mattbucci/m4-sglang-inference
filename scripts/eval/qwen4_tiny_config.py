"""A tiny Qwen4 (mlx-lm qwen4_exp) config for the patch 081/082 unit tests: four layers
(three GatedDeltaNet, the second with the n-gram layer, then one sparse-attention layer),
hidden 64, four hyper-connection streams, four experts."""

TEXT = {
    "model_type": "qwen4_moe_text", "hidden_size": 64, "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "ple_layer_ids": [2], "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
    "partial_rotary_factor": 0.25,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25,
                        "rope_theta": 10000, "rope_type": "default"},
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2,
    "linear_num_value_heads": 4, "linear_value_head_dim": 16, "num_experts": 4, "num_experts_per_tok": 2,
    "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32, "hc_count": 4, "hc_lowrank": 16,
    "indexer_budget": 8, "indexer_compress_ratio": 4, "indexer_head_dim": 16, "indexer_kv_heads": 1,
    "indexer_n_heads": 2, "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 1000,
    "make_ngram_vocab_size_divisible_by": 8, "ple_conv_kernel_size": 4, "ple_embed_dim": 32,
    "vocab_size": 512, "eos_token_id": 511, "bos_token_id": 511, "rms_norm_eps": 1e-6,
    "full_attention_interval": 4, "output_gate_type": "sigmoid", "tie_word_embeddings": False,
    "max_position_embeddings": 4096, "split_ngram_parts": 1, "mtp_num_hidden_layers": 1,
}
CFG = {"model_type": "qwen4_moe", "text_config": TEXT, "image_token_id": 500, "video_token_id": 501,
       "vision_start_token_id": 502, "vision_end_token_id": 503, "tie_word_embeddings": False}


def qwen4_gap():
    """What this env's mlx-lm lacks for the Qwen4 unit tests, or None. The Inkling env
    carries an older qwen4_exp: no sparse-attention path, no processor, no vision tower."""
    import importlib.util

    if importlib.util.find_spec("mlx_lm.models.qwen4_exp") is None:
        return "no qwen4_exp"
    from mlx_lm.models.qwen4_exp import layers

    if (not hasattr(layers.Attention, "_sparse_attention")
            or importlib.util.find_spec("mlx_lm.models.qwen4_exp.processor") is None):
        return "an older qwen4_exp"
    return None


def skip_without_qwen4():
    """Exit 0 with a SKIP line unless this env's mlx-lm is the Qwen4 build."""
    gap = qwen4_gap()
    if gap:
        print(f"SKIP: this env's mlx-lm has {gap} (run in sglang-101-qwen4)")
        raise SystemExit(0)
