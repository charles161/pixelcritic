# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Phase 3/4 SFT, online GSPO+DAPO RLVR, and BF16/GGUF merge & export pipeline."""

from __future__ import annotations

import importlib
from typing import Any

from pixelcritic.training.data_utils import (
    GRPO_EXTRA_COLUMNS,
    GRPO_REQUIRED_COLUMNS,
    IGNORE_INDEX,
    SFT_REQUIRED_COLUMNS,
    GRPOPromptRecord,
    ParquetGRPOPrompts,
    ParquetSFTSamples,
    SFTRecord,
    append_jsonl_atomic,
    apply_chat_template_compat,
    atomic_mirror_checkpoint,
    build_sft_messages,
    compute_cosine_lr,
    compute_prompt_length_verified,
    decode_image_bytes,
    discover_parquet_files,
    find_latest_checkpoint,
    freeze_vision_encoder_params,
    list_checkpoints,
    load_grpo_prompts,
    load_training_config,
    load_vlm_model_and_processor,
    mask_assistant_labels,
    prune_old_checkpoints,
    resolve_lora_target_modules,
)

# Lazily resolve CLI entry-point submodules so `python -m pixelcritic.training.train_*`
# executes cleanly with zero runpy sys.modules RuntimeWarnings.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SFTConfig": ("pixelcritic.training.train_sft", "SFTConfig"),
    "collate_sft_batch": ("pixelcritic.training.train_sft", "collate_sft_batch"),
    "run_sft": ("pixelcritic.training.train_sft", "run_sft"),
    "GRPOConfig": ("pixelcritic.training.train_grpo", "GRPOConfig"),
    "GSPOLossResult": ("pixelcritic.training.train_grpo", "GSPOLossResult"),
    "PromptRolloutTelemetry": ("pixelcritic.training.train_grpo", "PromptRolloutTelemetry"),
    "compute_group_advantages": ("pixelcritic.training.train_grpo", "compute_group_advantages"),
    "compute_gspo_dapo_loss": ("pixelcritic.training.train_grpo", "compute_gspo_dapo_loss"),
    "compute_gspo_dapo_loss_from_advantages_torch": (
        "pixelcritic.training.train_grpo",
        "compute_gspo_dapo_loss_from_advantages_torch",
    ),
    "compute_gspo_dapo_loss_torch": (
        "pixelcritic.training.train_grpo",
        "compute_gspo_dapo_loss_torch",
    ),
    "run_grpo": ("pixelcritic.training.train_grpo", "run_grpo"),
    "score_prompt_rollouts": ("pixelcritic.training.train_grpo", "score_prompt_rollouts"),
    "DEFAULT_GGUF_QUANTS": ("pixelcritic.training.merge_and_export", "DEFAULT_GGUF_QUANTS"),
    "GGUFExportPlan": ("pixelcritic.training.merge_and_export", "GGUFExportPlan"),
    "build_gguf_export_commands": (
        "pixelcritic.training.merge_and_export",
        "build_gguf_export_commands",
    ),
    "export_to_gguf": ("pixelcritic.training.merge_and_export", "export_to_gguf"),
    "merge_lora_to_bf16": ("pixelcritic.training.merge_and_export", "merge_lora_to_bf16"),
    "parse_quant_list": ("pixelcritic.training.merge_and_export", "parse_quant_list"),
    "resolve_llama_cpp_tools": (
        "pixelcritic.training.merge_and_export",
        "resolve_llama_cpp_tools",
    ),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(mod_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_GGUF_QUANTS",
    "GGUFExportPlan",
    "GRPOConfig",
    "GRPO_EXTRA_COLUMNS",
    "GRPO_REQUIRED_COLUMNS",
    "GRPOPromptRecord",
    "GSPOLossResult",
    "IGNORE_INDEX",
    "ParquetGRPOPrompts",
    "ParquetSFTSamples",
    "PromptRolloutTelemetry",
    "SFTConfig",
    "SFTRecord",
    "SFT_REQUIRED_COLUMNS",
    "append_jsonl_atomic",
    "apply_chat_template_compat",
    "atomic_mirror_checkpoint",
    "build_gguf_export_commands",
    "build_sft_messages",
    "collate_sft_batch",
    "compute_cosine_lr",
    "compute_group_advantages",
    "compute_gspo_dapo_loss",
    "compute_gspo_dapo_loss_from_advantages_torch",
    "compute_gspo_dapo_loss_torch",
    "compute_prompt_length_verified",
    "decode_image_bytes",
    "discover_parquet_files",
    "export_to_gguf",
    "find_latest_checkpoint",
    "freeze_vision_encoder_params",
    "list_checkpoints",
    "load_grpo_prompts",
    "load_training_config",
    "load_vlm_model_and_processor",
    "mask_assistant_labels",
    "merge_lora_to_bf16",
    "parse_quant_list",
    "prune_old_checkpoints",
    "resolve_llama_cpp_tools",
    "resolve_lora_target_modules",
    "run_grpo",
    "run_sft",
    "score_prompt_rollouts",
]
