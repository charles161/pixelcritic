# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Stage-2 Online GSPO + DAPO RLVR runner with live in-Colab Playwright verification.

Implements:
- Batched G-rollout sampling per prompt (G=4 on 40GB, auto-upgraded to G=8 on 80GB GPUs)
- Live 4-worker persistent Chromium Playwright reward oracle (score_rollouts_batch)
- Exact 5-component verifiable reward with hard 0.0 anti-reward-hacking gate
- DAPO Dynamic Sampling Filter (skips zero-variance degenerate groups)
- GSPO sequence-level length-normalized importance ratios + DAPO asymmetric clipping [0.20, 0.28]
- Reverse-KL penalty anchored to pi_ref via model.disable_adapter() (zero extra base-model VRAM)
- Preemption-proof atomic checkpointing every 50 steps + Drive mirror & auto-resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.reward_server import RewardBreakdown, score_rollouts_batch
from pixelcritic.training.data_utils import (
    GRPOPromptRecord,
    append_jsonl_atomic,
    apply_chat_template_compat,
    atomic_mirror_checkpoint,
    build_sft_messages,
    compute_cosine_lr,
    decode_image_bytes,
    find_latest_checkpoint,
    freeze_vision_encoder_params,
    load_grpo_prompts,
    load_training_config,
    load_vlm_model_and_processor,
    prune_old_checkpoints,
    resolve_lora_target_modules,
)

_LOG_RATIO_CLAMP = 10.0


# ---------------------------------------------------------------------------
# Pure-Python / NumPy GSPO + DAPO Math Core (CPU-Testable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GSPOLossResult:
    """Exact GSPO + DAPO loss and diagnostics for one rollout group."""

    loss: float
    policy_loss: float
    kl: float
    mean_ratio: float
    clip_fraction: float
    advantages: list[float]
    ratios: list[float]
    clipped_ratios: list[float]
    skipped: bool


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    min_std: float = 1e-6,
    eps: float = 1e-6,
) -> tuple[list[float], bool]:
    """Compute group-normalized advantages with DAPO dynamic zero-variance group skipping.

    Returns ``(advantages, skipped)`` where ``skipped=True`` when ``len(rewards) < 2``
    or ``std(rewards) < min_std`` so degenerate zero-variance groups produce zero gradient.
    """
    n = len(rewards)
    if n < 2:
        return [0.0] * n, True

    vals = [float(r) for r in rewards]
    mean_r = sum(vals) / float(n)
    var_r = sum((r - mean_r) ** 2 for r in vals) / float(n)
    std_r = math.sqrt(max(0.0, var_r))
    if std_r < float(min_std):
        return [0.0] * n, True

    denom = std_r + float(eps)
    adv = [(r - mean_r) / denom for r in vals]
    return adv, False


def compute_gspo_dapo_loss(
    logp_theta: Sequence[Any] | np.ndarray,
    logp_old: Sequence[Any] | np.ndarray,
    logp_ref: Sequence[Any] | np.ndarray,
    rewards: Sequence[float],
    *,
    completion_mask: Sequence[Any] | np.ndarray | None = None,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.02,
    min_reward_std: float = 1e-6,
) -> GSPOLossResult:
    """Pure-NumPy reference implementation of GSPO + DAPO clipped surrogate + Schulman k3 KL.

    Accepts either:
    - 2D token-level log-probs ``(G, T)`` with optional ``completion_mask`` ``(G, T)``
    - 1D sequence-mean log-probs ``(G,)`` when ``completion_mask is None``
    """
    theta = np.asarray(logp_theta, dtype=np.float64)
    old = np.asarray(logp_old, dtype=np.float64)
    ref = np.asarray(logp_ref, dtype=np.float64)

    if theta.shape != old.shape or theta.shape != ref.shape:
        raise ValueError(
            f"Log-prob shape mismatch: theta={theta.shape}, old={old.shape}, ref={ref.shape}"
        )
    if theta.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D log-prob arrays, got ndim={theta.ndim}")

    group_size = int(theta.shape[0])
    if len(rewards) != group_size:
        raise ValueError(f"Group size mismatch: {group_size} log-probs vs {len(rewards)} rewards")

    advantages, skipped = compute_group_advantages(rewards, min_std=min_reward_std)
    if skipped:
        ones = [1.0] * group_size
        return GSPOLossResult(
            loss=0.0,
            policy_loss=0.0,
            kl=0.0,
            mean_ratio=1.0,
            clip_fraction=0.0,
            advantages=advantages,
            ratios=ones,
            clipped_ratios=ones,
            skipped=True,
        )

    adv_arr = np.asarray(advantages, dtype=np.float64)

    if theta.ndim == 2:
        if completion_mask is None:
            mask = np.ones_like(theta, dtype=np.float64)
        else:
            mask = np.asarray(completion_mask, dtype=np.float64)
            if mask.shape != theta.shape:
                raise ValueError(
                    f"completion_mask shape {mask.shape} != logp shape {theta.shape}"
                )
        lengths = np.maximum(mask.sum(axis=-1), 1.0)
        # GSPO sequence-level length-normalized log importance ratio
        seq_log_ratio = ((theta - old) * mask).sum(axis=-1) / lengths
        # Schulman k3 reverse-KL estimator per token averaged over valid completion tokens
        log_diff_ref = np.clip(ref - theta, -_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)
        kl_tok = np.exp(log_diff_ref) - log_diff_ref - 1.0
        kl_seq = (kl_tok * mask).sum(axis=-1) / lengths
    else:
        seq_log_ratio = theta - old
        log_diff_ref = np.clip(ref - theta, -_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)
        kl_seq = np.exp(log_diff_ref) - log_diff_ref - 1.0

    ratios = np.exp(np.clip(seq_log_ratio, -_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP))
    low_bound = 1.0 - float(clip_low)
    high_bound = 1.0 + float(clip_high)
    clipped_ratios = np.clip(ratios, low_bound, high_bound)

    surr1 = ratios * adv_arr
    surr2 = clipped_ratios * adv_arr
    policy_loss = float(-np.mean(np.minimum(surr1, surr2)))
    kl_mean = float(np.mean(kl_seq))
    total_loss = policy_loss + float(kl_beta) * kl_mean

    is_clipped = (ratios < low_bound) | (ratios > high_bound)
    clip_fraction = float(np.mean(is_clipped.astype(np.float64)))

    return GSPOLossResult(
        loss=total_loss,
        policy_loss=policy_loss,
        kl=kl_mean,
        mean_ratio=float(np.mean(ratios)),
        clip_fraction=clip_fraction,
        advantages=advantages,
        ratios=[float(x) for x in ratios.tolist()],
        clipped_ratios=[float(x) for x in clipped_ratios.tolist()],
        skipped=False,
    )


def compute_gspo_dapo_loss_from_advantages_torch(
    token_logp_theta: Any,
    token_logp_old: Any,
    token_logp_ref: Any,
    completion_mask: Any,
    advantages: Any,
    *,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.02,
) -> tuple[Any, dict[str, float]]:
    """Differentiable PyTorch GSPO + DAPO surrogate + Schulman k3 KL on a group or micro-batch."""
    import torch  # type: ignore[import-not-found]

    mask = completion_mask.to(dtype=torch.float32)
    lengths = mask.sum(dim=-1).clamp(min=1.0)

    logp_t = token_logp_theta.to(dtype=torch.float32)
    logp_o = token_logp_old.detach().to(dtype=torch.float32)
    logp_r = token_logp_ref.detach().to(dtype=torch.float32)
    adv = advantages.detach().to(dtype=torch.float32, device=logp_t.device)

    # GSPO: sequence-level length-normalized importance ratio
    seq_log_ratio = ((logp_t - logp_o) * mask).sum(dim=-1) / lengths
    ratio = torch.exp(seq_log_ratio.clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP))

    low_bound = 1.0 - float(clip_low)
    high_bound = 1.0 + float(clip_high)
    clipped_ratio = torch.clamp(ratio, low_bound, high_bound)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    policy_loss = -torch.minimum(surr1, surr2).mean()

    # Non-negative Schulman k3 reverse-KL estimator
    log_diff_ref = (logp_r - logp_t).clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)
    kl_tok = torch.exp(log_diff_ref) - log_diff_ref - 1.0
    kl_loss = ((kl_tok * mask).sum(dim=-1) / lengths).mean()

    total_loss = policy_loss + float(kl_beta) * kl_loss

    with torch.no_grad():
        clip_frac = ((ratio < low_bound) | (ratio > high_bound)).to(torch.float32).mean()
        stats = {
            "loss": float(total_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "kl": float(kl_loss.item()),
            "mean_ratio": float(ratio.mean().item()),
            "clip_fraction": float(clip_frac.item()),
        }
    return total_loss, stats


def compute_gspo_dapo_loss_torch(
    token_logp_theta: Any,
    token_logp_old: Any,
    token_logp_ref: Any,
    completion_mask: Any,
    rewards: Sequence[float],
    *,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.02,
    min_reward_std: float = 1e-6,
) -> tuple[Any, dict[str, Any]]:
    """Full-group differentiable PyTorch GSPO + DAPO loss with dynamic zero-variance skipping."""
    import torch  # type: ignore[import-not-found]

    adv_list, skipped = compute_group_advantages(rewards, min_std=min_reward_std)
    if skipped:
        zero = token_logp_theta.sum() * 0.0
        return zero, {
            "loss": 0.0,
            "policy_loss": 0.0,
            "kl": 0.0,
            "mean_ratio": 1.0,
            "clip_fraction": 0.0,
            "advantages": adv_list,
            "skipped": True,
        }

    adv_tensor = torch.tensor(adv_list, dtype=torch.float32, device=token_logp_theta.device)
    loss_tensor, stats = compute_gspo_dapo_loss_from_advantages_torch(
        token_logp_theta=token_logp_theta,
        token_logp_old=token_logp_old,
        token_logp_ref=token_logp_ref,
        completion_mask=completion_mask,
        advantages=adv_tensor,
        clip_low=clip_low,
        clip_high=clip_high,
        kl_beta=kl_beta,
    )
    out_stats: dict[str, Any] = dict(stats)
    out_stats["advantages"] = adv_list
    out_stats["skipped"] = False
    return loss_tensor, out_stats


# ---------------------------------------------------------------------------
# Live Playwright Reward-Server Bridge & Telemetry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptRolloutTelemetry:
    """Aggregated reward breakdown and safety diagnostics for one prompt's G rollouts."""

    case_id: str
    is_clean_prompt: bool
    rewards: list[float]
    breakdowns: list[RewardBreakdown]
    mean_reward: float
    reward_std: float
    r_format: float
    r_loc_iou: float
    r_class_f1_fp: float
    r_playwright_fix_pass: float
    r_taste_calib: float
    parse_ok_rate: float
    anti_hack_rate: float
    clean_fp_count: int
    clean_rollout_count: int


def score_prompt_rollouts(
    pool: BrowserPool,
    record: GRPOPromptRecord,
    completions: Sequence[str],
) -> PromptRolloutTelemetry:
    """Score G rollouts for one prompt LIVE in Playwright via pixelcritic.oracle.reward_server."""
    gt = record.to_ground_truth_record()
    breakdowns = score_rollouts_batch(pool, gt, completions, mode=record.mode)
    n = max(1, len(breakdowns))
    rewards = [float(bd.total) for bd in breakdowns]

    mean_r = sum(rewards) / float(n)
    std_r = math.sqrt(max(0.0, sum((r - mean_r) ** 2 for r in rewards) / float(n)))

    is_clean = len(gt.defects) == 0
    clean_fp_count = 0
    clean_rollout_count = len(breakdowns) if is_clean else 0
    if is_clean:
        for bd in breakdowns:
            # Clean-page false positive: parsed output predicted defects or non-clean verdict.
            if bd.parse_ok and (bd.r_loc_iou < 1.0 or bd.r_class_f1_fp < 1.0):
                clean_fp_count += 1

    return PromptRolloutTelemetry(
        case_id=record.case_id,
        is_clean_prompt=is_clean,
        rewards=rewards,
        breakdowns=breakdowns,
        mean_reward=mean_r,
        reward_std=std_r,
        r_format=sum(bd.r_format for bd in breakdowns) / float(n),
        r_loc_iou=sum(bd.r_loc_iou for bd in breakdowns) / float(n),
        r_class_f1_fp=sum(bd.r_class_f1_fp for bd in breakdowns) / float(n),
        r_playwright_fix_pass=sum(bd.r_playwright_fix_pass for bd in breakdowns) / float(n),
        r_taste_calib=sum(bd.r_taste_calib for bd in breakdowns) / float(n),
        parse_ok_rate=sum(1.0 for bd in breakdowns if bd.parse_ok) / float(n),
        anti_hack_rate=sum(1.0 for bd in breakdowns if bd.anti_hack_triggered) / float(n),
        clean_fp_count=clean_fp_count,
        clean_rollout_count=clean_rollout_count,
    )


# ---------------------------------------------------------------------------
# GRPO Runtime Configuration
# ---------------------------------------------------------------------------


@dataclass
class GRPOConfig:
    """Resolved Stage-2 Online GSPO + DAPO RLVR configuration."""

    model_id: str
    data_dir: str
    output_dir: str
    sft_adapter: str | None = None
    merge_sft_before_rl: bool = True
    run_name: str = "pixelcritic_grpo"
    dtype: str = "bfloat16"
    attn_implementation: str | None = "sdpa"
    trust_remote_code: bool = False
    min_pixels: int | None = 200704
    max_pixels: int | None = 501760
    max_prompt_len: int = 1792
    enable_thinking_in_fast: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lora_bias: str = "none"
    train_projector: bool = True
    freeze_vision_encoder: bool = True
    group_size: int = 4
    auto_group_size_80gb: int = 8
    group_size_explicit: bool = False
    learning_rate: float = 5.0e-6
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    kl_beta: float = 0.02
    clip_low: float = 0.20
    clip_high: float = 0.28
    min_reward_std: float = 1e-6
    temperature: float = 0.85
    top_p: float = 0.95
    max_new_tokens: int = 384
    prompts_per_step: int = 4
    rollout_micro_batch_size: int = 2
    ppo_epochs: int = 1
    epochs: int = 1
    max_steps: int = 400
    lr_total_steps: int | None = None
    max_samples: int | None = None
    gradient_checkpointing: bool = True
    seed: int = 42
    log_steps: int = 5
    save_steps: int = 50
    keep_last_checkpoints: int = 4
    playwright_workers: int = 4
    playwright_timeout_ms: int = 5000
    sync_dir: str | None = None
    resume: bool = False
    resume_from: str | None = None
    init_rl_adapter: str | None = None

    @classmethod
    def from_yaml_and_args(
        cls,
        yaml_cfg: dict[str, Any] | None,
        args: argparse.Namespace,
    ) -> GRPOConfig:
        base = yaml_cfg or {}
        lora = base.get("lora", {}) if isinstance(base.get("lora"), dict) else {}
        grpo = base.get("grpo", {}) if isinstance(base.get("grpo"), dict) else {}

        model_id = args.model_id or base.get("model_id") or "Qwen/Qwen3-VL-4B-Instruct"
        data_dir = args.data_dir or base.get("data_dir")
        output_dir = args.output_dir or base.get("output_dir")
        if not data_dir:
            raise ValueError("--data-dir is required for GRPO training")
        if not output_dir:
            raise ValueError("--output-dir is required for GRPO training")

        sft_adapter = args.sft_adapter or base.get("sft_adapter_path")
        if args.merge_sft_before_rl is not None:
            merge_sft = bool(args.merge_sft_before_rl)
        else:
            merge_sft = bool(base.get("merge_sft_before_rl", True))

        return cls(
            model_id=str(model_id),
            data_dir=str(data_dir),
            output_dir=str(output_dir),
            sft_adapter=str(sft_adapter) if sft_adapter else None,
            merge_sft_before_rl=merge_sft,
            run_name=str(base.get("run_name", "pixelcritic_grpo")),
            dtype=str(base.get("dtype", "bfloat16")),
            attn_implementation=base.get("attn_implementation", "sdpa"),
            trust_remote_code=bool(base.get("trust_remote_code", False)),
            min_pixels=base.get("min_pixels", 200704),
            max_pixels=base.get("max_pixels", 501760),
            max_prompt_len=int(
                args.max_prompt_len
                if getattr(args, "max_prompt_len", None) is not None
                else base.get("max_prompt_len", 1792)
            ),
            enable_thinking_in_fast=bool(base.get("enable_thinking_in_fast", False)),
            lora_r=int(lora.get("r", 32)),
            lora_alpha=int(lora.get("lora_alpha", 64)),
            lora_dropout=float(lora.get("lora_dropout", 0.0)),
            lora_bias=str(lora.get("bias", "none")),
            train_projector=bool(lora.get("train_projector", True)),
            freeze_vision_encoder=bool(lora.get("freeze_vision_encoder", True)),
            group_size=int(
                args.group_size if args.group_size is not None else grpo.get("group_size", 4)
            ),
            auto_group_size_80gb=int(grpo.get("auto_group_size_80gb", 8)),
            group_size_explicit=args.group_size is not None,
            learning_rate=float(
                args.lr if args.lr is not None else grpo.get("learning_rate", 5.0e-6)
            ),
            min_lr_ratio=float(grpo.get("min_lr_ratio", 0.1)),
            warmup_ratio=float(grpo.get("warmup_ratio", 0.05)),
            weight_decay=float(grpo.get("weight_decay", 0.01)),
            max_grad_norm=float(grpo.get("max_grad_norm", 1.0)),
            kl_beta=float(args.kl_beta if args.kl_beta is not None else grpo.get("kl_beta", 0.02)),
            clip_low=float(grpo.get("clip_low", 0.20)),
            clip_high=float(grpo.get("clip_high", 0.28)),
            min_reward_std=float(
                args.min_reward_std
                if getattr(args, "min_reward_std", None) is not None
                else grpo.get("min_reward_std", 1e-6)
            ),
            temperature=float(
                args.temperature if args.temperature is not None else grpo.get("temperature", 0.85)
            ),
            top_p=float(grpo.get("top_p", 0.95)),
            max_new_tokens=int(
                args.max_new_tokens
                if args.max_new_tokens is not None
                else grpo.get("max_new_tokens", 384)
            ),
            prompts_per_step=int(
                args.prompts_per_step
                if args.prompts_per_step is not None
                else grpo.get("prompts_per_step", 4)
            ),
            rollout_micro_batch_size=int(
                args.rollout_micro_batch_size
                if getattr(args, "rollout_micro_batch_size", None) is not None
                else grpo.get("rollout_micro_batch_size", 2)
            ),
            ppo_epochs=int(grpo.get("ppo_epochs", 1)),
            epochs=int(args.epochs if args.epochs is not None else grpo.get("epochs", 1)),
            max_steps=int(
                args.max_steps if args.max_steps is not None else grpo.get("max_steps", 400)
            ),
            lr_total_steps=(
                int(args.lr_total_steps)
                if getattr(args, "lr_total_steps", None) is not None
                else (
                    int(grpo["lr_total_steps"])
                    if grpo.get("lr_total_steps") is not None
                    else None
                )
            ),
            max_samples=int(args.max_samples) if args.max_samples is not None else None,
            gradient_checkpointing=bool(grpo.get("gradient_checkpointing", True)),
            seed=int(args.seed if args.seed is not None else grpo.get("seed", 42)),
            log_steps=int(
                args.log_steps if args.log_steps is not None else grpo.get("log_steps", 5)
            ),
            save_steps=int(
                args.save_steps if args.save_steps is not None else grpo.get("save_steps", 50)
            ),
            keep_last_checkpoints=int(grpo.get("keep_last_checkpoints", 4)),
            playwright_workers=int(
                args.playwright_workers
                if args.playwright_workers is not None
                else grpo.get("playwright_workers", 4)
            ),
            playwright_timeout_ms=int(grpo.get("playwright_timeout_ms", 5000)),
            sync_dir=str(args.sync_dir) if args.sync_dir else None,
            resume=bool(args.resume),
            resume_from=str(args.resume_from) if args.resume_from else None,
            init_rl_adapter=(
                str(args.init_rl_adapter) if getattr(args, "init_rl_adapter", None) else None
            ),
        )


# ---------------------------------------------------------------------------
# GPU Rollout Generation, Log-Prob Helpers & Preemption-Proof Checkpointing
# ---------------------------------------------------------------------------


def _build_completion_mask_torch(
    completion_ids: Any,
    eos_token_ids: Sequence[int],
    pad_token_id: int | None,
) -> Any:
    """Return float mask (G, C) marking tokens up to and including the first EOS token."""
    import torch  # type: ignore[import-not-found]

    bsz, seq_len = completion_ids.shape
    mask = torch.zeros((bsz, seq_len), dtype=torch.float32, device=completion_ids.device)
    eos_set = {int(x) for x in eos_token_ids if x is not None}

    ids_cpu = completion_ids.detach().cpu().tolist()
    for i, row in enumerate(ids_cpu):
        for t, tok in enumerate(row):
            tok_i = int(tok)
            if pad_token_id is not None and tok_i == int(pad_token_id) and tok_i not in eos_set:
                break
            mask[i, t] = 1.0
            if tok_i in eos_set:
                break
    return mask


def _slice_vlm_inputs(
    inputs: dict[str, Any],
    start: int,
    end: int,
) -> dict[str, Any]:
    """Slice a batched Qwen3-VL / Qwen3.5 input dict along batch indices [start:end]."""
    sliced: dict[str, Any] = {}
    grid_thw = inputs.get("image_grid_thw")

    for key, val in inputs.items():
        if not hasattr(val, "shape"):
            sliced[key] = val
            continue
        if key == "pixel_values" and grid_thw is not None and val.ndim == 2:
            counts = [int(grid_thw[i].prod().item()) for i in range(int(grid_thw.shape[0]))]
            pv_start = sum(counts[:start])
            pv_end = sum(counts[:end])
            sliced[key] = val[pv_start:pv_end]
        elif val.ndim >= 1 and int(val.shape[0]) >= end:
            sliced[key] = val[start:end]
        else:
            sliced[key] = val
    return sliced


def _set_model_use_cache(model: Any, enabled: bool) -> None:
    """Toggle ``use_cache`` on both top-level and composite text_config (Qwen3-VL / Qwen3.5)."""
    seen: set[int] = set()
    candidates: list[Any] = [model]
    if hasattr(model, "get_base_model"):
        try:
            candidates.append(model.get_base_model())
        except Exception:
            pass
    for obj in candidates:
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        cfg = getattr(obj, "config", None)
        if cfg is not None:
            if hasattr(cfg, "use_cache"):
                cfg.use_cache = bool(enabled)
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None and hasattr(text_cfg, "use_cache"):
                text_cfg.use_cache = bool(enabled)


def _compute_completion_logprobs(
    model: Any,
    full_inputs: dict[str, Any],
    prompt_len: int,
    completion_ids: Any,
    *,
    use_bf16: bool,
) -> Any:
    """Compute float32 per-token log-probabilities for completion_ids using fused cross_entropy.

    Uses ``logits_to_keep=comp_len + 1`` when supported by the model (Qwen3-VL / Qwen3.5)
    to avoid materializing full-sequence lm_head logits, cutting peak VRAM by ~4-5x.
    """
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    comp_len = int(completion_ids.shape[1])
    device_type = completion_ids.device.type
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
        try:
            outputs = model(**full_inputs, logits_to_keep=comp_len + 1, use_cache=False)
            logits = outputs.logits
            if int(logits.shape[1]) == comp_len + 1:
                comp_logits = logits[:, :-1, :].float()
            else:
                comp_logits = logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :].float()
        except TypeError:
            try:
                outputs = model(**full_inputs, logits_to_keep=comp_len + 1)
                logits = outputs.logits
                if int(logits.shape[1]) == comp_len + 1:
                    comp_logits = logits[:, :-1, :].float()
                else:
                    comp_logits = logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :].float()
            except TypeError:
                outputs = model(**full_inputs)
                logits = outputs.logits
                comp_logits = logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :].float()

    bsz, seq_len, vocab_size = comp_logits.shape
    neg_logp = F.cross_entropy(
        comp_logits.reshape(bsz * seq_len, vocab_size),
        completion_ids.reshape(bsz * seq_len),
        reduction="none",
    )
    return (-neg_logp).reshape(bsz, seq_len)


def _resolve_eos_token_ids(tokenizer: Any) -> list[int]:
    ids: list[int] = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(eos)
    elif isinstance(eos, Sequence):
        ids.extend(int(x) for x in eos if x is not None)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for tok in ("<|im_end|>", "<|endoftext|>"):
            try:
                tid = tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid not in ids:
                    ids.append(tid)
            except Exception:
                pass
    return ids


def _set_seed(seed: int) -> None:
    import torch  # type: ignore[import-not-found]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_grpo_checkpoint(
    *,
    output_dir: Path,
    step: int,
    epoch: int,
    prompt_cursor: int,
    skipped_zero_var_groups: int,
    model: Any,
    processor: Any,
    optimizer: Any,
    cfg: GRPOConfig,
    metrics_history: list[dict[str, Any]],
    metrics_path: Path,
) -> Path:
    import torch  # type: ignore[import-not-found]

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / f".tmp-checkpoint-{step}-{os.getpid()}"
    final_dir = output_dir / f"checkpoint-{step}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(tmp_dir)
    processor.save_pretrained(tmp_dir)

    state_payload = {
        "stage": "grpo",
        "step": int(step),
        "epoch": int(epoch),
        "prompt_cursor": int(prompt_cursor),
        "skipped_zero_var_groups": int(skipped_zero_var_groups),
        "seed": int(cfg.seed),
        "model_id": cfg.model_id,
        "sft_adapter": cfg.sft_adapter,
        "merge_sft_before_rl": bool(cfg.merge_sft_before_rl),
        "learning_rate": float(cfg.learning_rate),
        "lr_total_steps": cfg.lr_total_steps,
        "metrics_tail": metrics_history[-20:],
    }
    (tmp_dir / "trainer_state.json").write_text(
        json.dumps(state_payload, indent=2) + "\n", encoding="utf-8"
    )

    training_state: dict[str, Any] = {
        "optimizer": optimizer.state_dict(),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        training_state["rng_cuda"] = torch.cuda.get_rng_state_all()
    torch.save(training_state, tmp_dir / "training_state.pt")

    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.replace(tmp_dir, final_dir)

    prune_old_checkpoints(output_dir, cfg.keep_last_checkpoints)

    if cfg.sync_dir:
        atomic_mirror_checkpoint(
            final_dir,
            cfg.sync_dir,
            metrics_path=metrics_path,
            keep_last=cfg.keep_last_checkpoints,
        )

    return final_dir


def run_grpo(cfg: GRPOConfig) -> dict[str, Any]:
    """Execute Stage-2 Online GSPO + DAPO RLVR with live local Playwright BrowserPool."""
    try:
        import torch  # type: ignore[import-not-found]
        from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "train_grpo requires 'torch', 'transformers', and 'peft'. "
            "Install with: pip install 'pixelcritic[train]'"
        ) from exc

    _set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    prompts = load_grpo_prompts(
        cfg.data_dir,
        max_samples=cfg.max_samples,
        seed=cfg.seed,
        shuffle=True,
    )
    if len(prompts) == 0:
        raise ValueError(f"No GRPO prompt rows found in {cfg.data_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and cfg.dtype in ("bfloat16", "bf16")

    # Auto-upgrade group_size to 8 on 80GB A100/H100 unless caller set --group-size explicitly.
    group_size = cfg.group_size
    if not cfg.group_size_explicit and device.type == "cuda":
        total_vram_gb = float(torch.cuda.get_device_properties(device).total_memory) / 1e9
        if total_vram_gb >= 70.0 and cfg.auto_group_size_80gb > group_size:
            group_size = cfg.auto_group_size_80gb
            print(
                f"[grpo] Detected {total_vram_gb:.1f}GB GPU -> auto-upgrading group_size={group_size}",
                flush=True,
            )

    print(
        f"[grpo] Loading {cfg.model_id} on {device} (prompts={len(prompts)}, G={group_size}, "
        f"sft_adapter={cfg.sft_adapter})",
        flush=True,
    )
    base_model, processor = load_vlm_model_and_processor(
        cfg.model_id,
        dtype=cfg.dtype,
        attn_implementation=cfg.attn_implementation,
        trust_remote_code=cfg.trust_remote_code,
        min_pixels=cfg.min_pixels,
        max_pixels=cfg.max_pixels,
        device_map=None,
    )

    resume_ckpt: Path | None = None
    if cfg.resume_from:
        resume_ckpt = Path(cfg.resume_from)
        if not resume_ckpt.is_dir():
            raise FileNotFoundError(f"--resume-from checkpoint not found: {resume_ckpt}")
    elif cfg.resume:
        resume_ckpt = find_latest_checkpoint(output_dir, cfg.sync_dir)

    # Merge Stage-1 SFT LoRA into base when merge_sft_before_rl=True so model.disable_adapter()
    # provides exact pi_ref = pi_SFT with zero extra base-model VRAM copy!
    if cfg.sft_adapter and cfg.merge_sft_before_rl:
        print(
            f"[grpo] Merging Stage-1 SFT adapter {cfg.sft_adapter} into base for exact pi_ref",
            flush=True,
        )
        sft_peft = PeftModel.from_pretrained(base_model, cfg.sft_adapter)
        base_model = sft_peft.merge_and_unload()

    if resume_ckpt is not None:
        print(f"[grpo] Resuming RLVR LoRA adapter from {resume_ckpt}", flush=True)
        model = PeftModel.from_pretrained(base_model, str(resume_ckpt), is_trainable=True)
    elif cfg.init_rl_adapter:
        init_path = Path(cfg.init_rl_adapter)
        if not init_path.is_dir():
            raise FileNotFoundError(f"--init-rl-adapter not found: {init_path}")
        print(
            f"[grpo] Initializing fresh RLVR pass from existing RLVR adapter {init_path} "
            "(fresh optimizer & step=0, exact pi_ref preserved)",
            flush=True,
        )
        model = PeftModel.from_pretrained(base_model, str(init_path), is_trainable=True)
    elif cfg.sft_adapter and not cfg.merge_sft_before_rl:
        print(f"[grpo] Continuing Stage-1 SFT LoRA directly from {cfg.sft_adapter}", flush=True)
        model = PeftModel.from_pretrained(base_model, cfg.sft_adapter, is_trainable=True)
    else:
        target_modules = resolve_lora_target_modules(
            base_model,
            train_projector=cfg.train_projector,
            freeze_vision_encoder=cfg.freeze_vision_encoder,
        )
        if not target_modules:
            raise RuntimeError("resolve_lora_target_modules returned zero target modules")
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias=cfg.lora_bias,  # type: ignore[arg-type]
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
        print(
            f"[grpo] Initialized RLVR LoRA (r={cfg.lora_r}, alpha={cfg.lora_alpha}) on "
            f"{len(target_modules)} modules",
            flush=True,
        )

    if cfg.freeze_vision_encoder:
        freeze_vision_encoder_params(model)

    if cfg.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )

    global_step = 0
    start_epoch = 0
    resume_cursor = 0
    skipped_zero_var_groups = 0
    metrics_history: list[dict[str, Any]] = []

    if resume_ckpt is not None:
        state_file = resume_ckpt / "trainer_state.json"
        if state_file.is_file():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            global_step = int(state.get("step", 0))
            start_epoch = int(state.get("epoch", 0))
            resume_cursor = int(state.get("prompt_cursor", 0))
            skipped_zero_var_groups = int(state.get("skipped_zero_var_groups", 0))
            metrics_history = list(state.get("metrics_tail", []))

        pt_state = resume_ckpt / "training_state.pt"
        if pt_state.is_file():
            saved = torch.load(pt_state, map_location="cpu", weights_only=False)
            if "optimizer" in saved:
                optimizer.load_state_dict(saved["optimizer"])
            if "rng_python" in saved:
                random.setstate(saved["rng_python"])
            if "rng_numpy" in saved:
                np.random.set_state(saved["rng_numpy"])
            if "rng_torch" in saved:
                torch.set_rng_state(saved["rng_torch"])
            if torch.cuda.is_available() and "rng_cuda" in saved:
                try:
                    torch.cuda.set_rng_state_all(saved["rng_cuda"])
                except Exception:
                    pass
        print(
            f"[grpo] Restored cursor: step={global_step}/{cfg.max_steps}, "
            f"epoch={start_epoch}, prompt_cursor={resume_cursor}, "
            f"skipped_zero_var={skipped_zero_var_groups}",
            flush=True,
        )

    tokenizer = getattr(processor, "tokenizer", processor)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)
    eos_token_ids = _resolve_eos_token_ids(tokenizer)

    total_steps = int(cfg.max_steps)
    lr_schedule_steps = max(
        1,
        int(cfg.lr_total_steps) if cfg.lr_total_steps is not None else total_steps,
    )
    warmup_steps = int(round(lr_schedule_steps * cfg.warmup_ratio))
    micro_bs = max(1, min(cfg.rollout_micro_batch_size, group_size))

    print(
        f"[grpo] Starting live {cfg.playwright_workers}-worker Playwright BrowserPool "
        f"(total_steps={total_steps}, lr_schedule_steps={lr_schedule_steps}, micro_bs={micro_bs}, "
        f"max_prompt_len={cfg.max_prompt_len}, max_new_tokens={cfg.max_new_tokens})...",
        flush=True,
    )
    pool = BrowserPool(
        num_workers=cfg.playwright_workers,
        timeout_ms=cfg.playwright_timeout_ms,
    )

    t_start = time.perf_counter()
    current_epoch = start_epoch
    current_prompt_cursor = resume_cursor
    last_saved_step = global_step if resume_ckpt is not None else -1
    skipped_long_prompts = 0
    try:
        optimizer.zero_grad(set_to_none=True)
        accum_prompts = 0
        step_telemetries: list[PromptRolloutTelemetry] = []
        step_kls: list[float] = []
        step_policy_losses: list[float] = []
        step_clip_fracs: list[float] = []
        reached_max = global_step >= total_steps

        for epoch in range(start_epoch, cfg.epochs):
            if reached_max:
                break

            indices = prompts.ordered_indices_for_epoch(epoch=epoch)
            start_pos = resume_cursor if epoch == start_epoch else 0
            resume_cursor = 0
            current_epoch = epoch
            current_prompt_cursor = start_pos

            for cursor_pos in range(start_pos, len(indices)):
                if reached_max:
                    break

                next_cursor = cursor_pos + 1
                if next_cursor >= len(indices):
                    current_epoch = epoch + 1
                    current_prompt_cursor = 0
                else:
                    current_epoch = epoch
                    current_prompt_cursor = next_cursor

                record: GRPOPromptRecord = prompts[indices[cursor_pos]]
                pil_image = decode_image_bytes(record.image_bytes)
                prompt_msgs = build_sft_messages(
                    record, include_assistant=False, pil_image=pil_image
                )
                prompt_text = apply_chat_template_compat(
                    processor,
                    prompt_msgs,
                    add_generation_prompt=True,
                    mode=record.mode,
                    enable_thinking_in_fast=cfg.enable_thinking_in_fast,
                )

                if hasattr(tokenizer, "padding_side"):
                    tokenizer.padding_side = "left"
                gen_inputs = processor(
                    text=[prompt_text] * group_size,
                    images=[pil_image] * group_size,
                    padding=True,
                    return_tensors="pt",
                )
                prompt_len = int(gen_inputs["input_ids"].shape[1])
                if prompt_len > cfg.max_prompt_len:
                    skipped_long_prompts += 1
                    continue

                gen_inputs = {
                    k: v.to(device) if hasattr(v, "to") else v for k, v in gen_inputs.items()
                }

                # 1. Batched G-rollout sampling (use_cache=True across top & text configs!)
                # Use torch.no_grad() (NOT inference_mode) so generated_ids can enter autograd cleanly.
                model.eval()
                _set_model_use_cache(model, True)
                with torch.no_grad():
                    generated_ids = model.generate(
                        **gen_inputs,
                        max_new_tokens=cfg.max_new_tokens,
                        do_sample=True,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        pad_token_id=pad_token_id,
                        use_cache=True,
                    )
                generated_ids = generated_ids.detach().clone()

                completion_ids = generated_ids[:, prompt_len:].clone()
                if int(completion_ids.shape[1]) == 0:
                    del gen_inputs, generated_ids, completion_ids
                    continue

                completions = processor.batch_decode(
                    completion_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                completions = [c.strip() for c in completions]

                # 2. Live Playwright 5-component reward verification (single warm page load!)
                telemetry = score_prompt_rollouts(pool, record, completions)
                step_telemetries.append(telemetry)

                # 3. DAPO Dynamic Sampling Filter: skip zero-variance groups!
                adv_list, skipped = compute_group_advantages(
                    telemetry.rewards,
                    min_std=cfg.min_reward_std,
                )
                if skipped:
                    skipped_zero_var_groups += 1
                    del gen_inputs, generated_ids, completion_ids
                    continue

                completion_mask = _build_completion_mask_torch(
                    completion_ids, eos_token_ids=eos_token_ids, pad_token_id=pad_token_id
                )

                # Build full prompt+completion input dict (reusing exact vision tensors & extending masks)
                full_inputs: dict[str, Any] = dict(gen_inputs)
                full_inputs["input_ids"] = generated_ids
                comp_len_now = int(completion_ids.shape[1])
                comp_attn = (completion_mask > 0).to(dtype=gen_inputs["attention_mask"].dtype)
                full_inputs["attention_mask"] = torch.cat(
                    [gen_inputs["attention_mask"], comp_attn], dim=1
                )
                for tt_key in ("token_type_ids", "mm_token_type_ids"):
                    if tt_key in gen_inputs and hasattr(gen_inputs[tt_key], "shape"):
                        tt_pad = torch.zeros(
                            (group_size, comp_len_now),
                            dtype=gen_inputs[tt_key].dtype,
                            device=gen_inputs[tt_key].device,
                        )
                        full_inputs[tt_key] = torch.cat([gen_inputs[tt_key], tt_pad], dim=1)

                # 4. Precompute log_pi_old and log_pi_ref (via model.disable_adapter(), 0 extra VRAM)
                _set_model_use_cache(model, False)
                old_chunks: list[Any] = []
                ref_chunks: list[Any] = []
                with torch.no_grad():
                    for mb_start in range(0, group_size, micro_bs):
                        mb_end = min(group_size, mb_start + micro_bs)
                        mb_inputs = _slice_vlm_inputs(full_inputs, mb_start, mb_end)
                        mb_comp = completion_ids[mb_start:mb_end]
                        old_chunks.append(
                            _compute_completion_logprobs(
                                model, mb_inputs, prompt_len, mb_comp, use_bf16=use_bf16
                            )
                        )
                        with model.disable_adapter():
                            ref_chunks.append(
                                _compute_completion_logprobs(
                                    model, mb_inputs, prompt_len, mb_comp, use_bf16=use_bf16
                                )
                            )
                token_logp_old = torch.cat(old_chunks, dim=0)
                token_logp_ref = torch.cat(ref_chunks, dim=0)
                adv_tensor = torch.tensor(adv_list, dtype=torch.float32, device=device)

                # 5. Differentiable GSPO + DAPO micro-batched backward pass
                model.train()
                for _ppo_ep in range(max(1, cfg.ppo_epochs)):
                    for mb_start in range(0, group_size, micro_bs):
                        mb_end = min(group_size, mb_start + micro_bs)
                        mb_inputs = _slice_vlm_inputs(full_inputs, mb_start, mb_end)
                        mb_comp = completion_ids[mb_start:mb_end]
                        mb_mask = completion_mask[mb_start:mb_end]
                        mb_old = token_logp_old[mb_start:mb_end]
                        mb_ref = token_logp_ref[mb_start:mb_end]
                        mb_adv = adv_tensor[mb_start:mb_end]

                        mb_logp_theta = _compute_completion_logprobs(
                            model, mb_inputs, prompt_len, mb_comp, use_bf16=use_bf16
                        )
                        mb_loss, mb_stats = compute_gspo_dapo_loss_from_advantages_torch(
                            token_logp_theta=mb_logp_theta,
                            token_logp_old=mb_old,
                            token_logp_ref=mb_ref,
                            completion_mask=mb_mask,
                            advantages=mb_adv,
                            clip_low=cfg.clip_low,
                            clip_high=cfg.clip_high,
                            kl_beta=cfg.kl_beta,
                        )
                        scale = float(mb_end - mb_start) / float(group_size * cfg.prompts_per_step)
                        if torch.isfinite(mb_loss):
                            (mb_loss * scale).backward()
                            step_kls.append(mb_stats["kl"])
                            step_policy_losses.append(mb_stats["policy_loss"])
                            step_clip_fracs.append(mb_stats["clip_fraction"])

                del (
                    gen_inputs,
                    full_inputs,
                    generated_ids,
                    completion_ids,
                    completion_mask,
                    token_logp_old,
                    token_logp_ref,
                    adv_tensor,
                    old_chunks,
                    ref_chunks,
                )

                accum_prompts += 1

                if accum_prompts >= cfg.prompts_per_step:
                    lr_now = compute_cosine_lr(
                        global_step,
                        lr_schedule_steps,
                        cfg.learning_rate,
                        warmup_steps,
                        min_lr_ratio=cfg.min_lr_ratio,
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = lr_now

                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    global_step += 1
                    accum_prompts = 0

                    # Aggregate rich reward + anti-hack + clean-FP telemetry
                    n_tel = max(1, len(step_telemetries))
                    clean_fp_tot = sum(t.clean_fp_count for t in step_telemetries)
                    clean_roll_tot = sum(t.clean_rollout_count for t in step_telemetries)
                    clean_fp_rate = (
                        float(clean_fp_tot) / float(clean_roll_tot)
                        if clean_roll_tot > 0
                        else 0.0
                    )
                    vram_gb = (
                        float(torch.cuda.max_memory_allocated(device)) / 1e9
                        if device.type == "cuda"
                        else 0.0
                    )
                    rec = {
                        "step": global_step,
                        "epoch": round(epoch + (cursor_pos + 1) / max(1, len(indices)), 4),
                        "lr": round(lr_now, 10),
                        "mean_reward": round(
                            sum(t.mean_reward for t in step_telemetries) / n_tel, 4
                        ),
                        "r_format": round(sum(t.r_format for t in step_telemetries) / n_tel, 4),
                        "r_loc_iou": round(sum(t.r_loc_iou for t in step_telemetries) / n_tel, 4),
                        "r_class_f1_fp": round(
                            sum(t.r_class_f1_fp for t in step_telemetries) / n_tel, 4
                        ),
                        "r_playwright_fix_pass": round(
                            sum(t.r_playwright_fix_pass for t in step_telemetries) / n_tel, 4
                        ),
                        "r_taste_calib": round(
                            sum(t.r_taste_calib for t in step_telemetries) / n_tel, 4
                        ),
                        "parse_ok_rate": round(
                            sum(t.parse_ok_rate for t in step_telemetries) / n_tel, 4
                        ),
                        "anti_hack_rate": round(
                            sum(t.anti_hack_rate for t in step_telemetries) / n_tel, 4
                        ),
                        "clean_fp_rate": round(clean_fp_rate, 4),
                        "kl": round(sum(step_kls) / max(1, len(step_kls)), 5),
                        "policy_loss": round(
                            sum(step_policy_losses) / max(1, len(step_policy_losses)), 5
                        ),
                        "clip_fraction": round(
                            sum(step_clip_fracs) / max(1, len(step_clip_fracs)), 4
                        ),
                        "skipped_zero_var_groups": skipped_zero_var_groups,
                        "skipped_long_prompts": skipped_long_prompts,
                        "vram_gb": round(vram_gb, 2),
                        "elapsed_s": round(time.perf_counter() - t_start, 2),
                    }
                    metrics_history.append(rec)
                    append_jsonl_atomic(metrics_path, rec)

                    if global_step % cfg.log_steps == 0 or global_step == 1 or global_step == total_steps:
                        print(
                            f"[grpo] step={global_step}/{total_steps} (sched={lr_schedule_steps}) "
                            f"lr={lr_now:.2e} R={rec['mean_reward']:.3f} "
                            f"(fmt={rec['r_format']:.2f} iou={rec['r_loc_iou']:.2f} "
                            f"cls={rec['r_class_f1_fp']:.2f} fix={rec['r_playwright_fix_pass']:.2f} "
                            f"taste={rec['r_taste_calib']:.2f}) "
                            f"hack={rec['anti_hack_rate']:.3f} cleanFP={rec['clean_fp_rate']:.3f} "
                            f"kl={rec['kl']:.4f} skip0v={skipped_zero_var_groups} "
                            f"vram={vram_gb:.2f}GB elapsed={rec['elapsed_s']:.0f}s",
                            flush=True,
                        )

                    step_telemetries.clear()
                    step_kls.clear()
                    step_policy_losses.clear()
                    step_clip_fracs.clear()

                    if global_step % cfg.save_steps == 0:
                        saved_path = _save_grpo_checkpoint(
                            output_dir=output_dir,
                            step=global_step,
                            epoch=current_epoch,
                            prompt_cursor=current_prompt_cursor,
                            skipped_zero_var_groups=skipped_zero_var_groups,
                            model=model,
                            processor=processor,
                            optimizer=optimizer,
                            cfg=cfg,
                            metrics_history=metrics_history,
                            metrics_path=metrics_path,
                        )
                        last_saved_step = global_step
                        print(f"[grpo] Saved checkpoint -> {saved_path}", flush=True)

                    if global_step >= total_steps:
                        reached_max = True
                        break

        # Save final checkpoint (preserving exact mid-epoch resume cursor) + canonical final_adapter.
        existing_final = output_dir / f"checkpoint-{global_step}"
        if last_saved_step == global_step and existing_final.is_dir():
            final_ckpt = existing_final
        else:
            final_ckpt = _save_grpo_checkpoint(
                output_dir=output_dir,
                step=global_step,
                epoch=current_epoch,
                prompt_cursor=current_prompt_cursor,
                skipped_zero_var_groups=skipped_zero_var_groups,
                model=model,
                processor=processor,
                optimizer=optimizer,
                cfg=cfg,
                metrics_history=metrics_history,
                metrics_path=metrics_path,
            )
        final_adapter_dir = output_dir / "final_adapter"
        if final_adapter_dir.exists():
            shutil.rmtree(final_adapter_dir)
        final_adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(final_adapter_dir)
        processor.save_pretrained(final_adapter_dir)
        if cfg.sync_dir:
            atomic_mirror_checkpoint(final_adapter_dir, cfg.sync_dir, metrics_path=metrics_path)

        summary = {
            "stage": "grpo",
            "model_id": cfg.model_id,
            "sft_adapter": cfg.sft_adapter,
            "steps": global_step,
            "lr_total_steps": lr_schedule_steps,
            "epoch": current_epoch,
            "prompt_cursor": current_prompt_cursor,
            "group_size": group_size,
            "skipped_zero_var_groups": skipped_zero_var_groups,
            "skipped_long_prompts": skipped_long_prompts,
            "final_checkpoint": str(final_ckpt),
            "final_adapter": str(final_adapter_dir),
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "last_metrics": metrics_history[-1] if metrics_history else None,
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[grpo] Complete: {json.dumps(summary)}", flush=True)
        return summary
    finally:
        pool.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PixelCritic Stage-2 Online GSPO + DAPO RLVR Runner (Live Playwright Oracle)"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to GRPO YAML config")
    parser.add_argument("--model-id", type=str, default=None, help="Base HuggingFace model ID")
    parser.add_argument("--sft-adapter", type=str, default=None, help="Stage-1 SFT LoRA adapter dir")
    parser.add_argument(
        "--merge-sft-before-rl",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Merge SFT adapter into base before RLVR so disable_adapter() gives exact pi_SFT",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="GRPO prompt Parquet dir/file")
    parser.add_argument("--output-dir", type=str, default=None, help="Checkpoint & metrics dir")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap GRPO prompt count")
    parser.add_argument("--epochs", type=int, default=None, help="Number of RLVR epochs")
    parser.add_argument("--max-steps", type=int, default=None, help="Max policy optimizer steps")
    parser.add_argument(
        "--lr-total-steps",
        type=int,
        default=None,
        help="Total cosine LR schedule horizon across chunked runs (defaults to --max-steps)",
    )
    parser.add_argument("--group-size", type=int, default=None, help="Rollouts G per prompt")
    parser.add_argument("--prompts-per-step", type=int, default=None, help="Prompts per update")
    parser.add_argument(
        "--rollout-micro-batch-size",
        type=int,
        default=None,
        help="Micro-batch size for log-prob forward/backward over G rollouts",
    )
    parser.add_argument("--max-prompt-len", type=int, default=None, help="Max prompt token length")
    parser.add_argument("--lr", type=float, default=None, help="Peak RLVR learning rate")
    parser.add_argument("--kl-beta", type=float, default=None, help="Reverse-KL coefficient")
    parser.add_argument(
        "--min-reward-std",
        type=float,
        default=None,
        help="DAPO dynamic sampling minimum reward std threshold",
    )
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max completion tokens")
    parser.add_argument("--playwright-workers", type=int, default=None, help="Chromium pool size")
    parser.add_argument("--log-steps", type=int, default=None, help="Metrics log interval")
    parser.add_argument("--save-steps", type=int, default=None, help="Checkpoint save interval")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed")
    parser.add_argument("--sync-dir", type=str, default=None, help="Off-VM mirror directory")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume automatically from latest checkpoint in --output-dir or --sync-dir",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Explicit checkpoint directory to resume from",
    )
    parser.add_argument(
        "--init-rl-adapter",
        type=str,
        default=None,
        help="Initialize RLVR LoRA weights from a prior RLVR adapter with fresh optimizer & step=0",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    yaml_cfg = load_training_config(args.config) if args.config else None
    cfg = GRPOConfig.from_yaml_and_args(yaml_cfg, args)
    run_grpo(cfg)
    return 0


__all__ = [
    "GRPOConfig",
    "GSPOLossResult",
    "PromptRolloutTelemetry",
    "build_arg_parser",
    "compute_group_advantages",
    "compute_gspo_dapo_loss",
    "compute_gspo_dapo_loss_from_advantages_torch",
    "compute_gspo_dapo_loss_torch",
    "main",
    "run_grpo",
    "score_prompt_rollouts",
]

if __name__ == "__main__":
    raise SystemExit(main())
