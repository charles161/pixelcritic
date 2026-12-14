# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Stage-1 Cold-Start SFT runner for PixelCritic VLMs (Qwen3-VL-4B/2B, Qwen3.5-4B).

Pure PyTorch + transformers + peft training loop with:
- Exact multimodal chat templating matching pixelcritic.runtime.backends
- Verified assistant-only cross-entropy label masking (-100 on system/user/image/pad)
- Dynamic LLM + multimodal projector LoRA with strictly frozen vision encoder
- Preemption-proof atomic checkpointing + optional Google Drive mirror & auto-resume
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pixelcritic.training.data_utils import (
    IGNORE_INDEX,
    ParquetSFTSamples,
    append_jsonl_atomic,
    apply_chat_template_compat,
    atomic_mirror_checkpoint,
    build_sft_messages,
    compute_cosine_lr,
    compute_prompt_length_verified,
    decode_image_bytes,
    find_latest_checkpoint,
    freeze_vision_encoder_params,
    load_training_config,
    load_vlm_model_and_processor,
    mask_assistant_labels,
    prune_old_checkpoints,
    resolve_lora_target_modules,
)


@dataclass
class SFTConfig:
    """Resolved Stage-1 SFT runtime configuration."""

    model_id: str
    data_dir: str
    output_dir: str
    run_name: str = "pixelcritic_sft"
    dtype: str = "bfloat16"
    attn_implementation: str | None = "sdpa"
    trust_remote_code: bool = False
    min_pixels: int | None = 200704
    max_pixels: int | None = 501760
    max_seq_len: int = 2048
    enable_thinking_in_fast: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    train_projector: bool = True
    freeze_vision_encoder: bool = True
    epochs: int = 2
    max_steps: int | None = None
    lr_total_steps: int | None = None
    max_samples: int | None = None
    per_device_batch_size: int = 2
    grad_accum_steps: int = 16
    learning_rate: float = 1.5e-4
    min_lr_ratio: float = 0.05
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    optimizer: str = "adamw_torch"
    seed: int = 42
    log_steps: int = 10
    save_steps: int = 250
    keep_last_checkpoints: int = 3
    sync_dir: str | None = None
    resume: bool = False
    resume_from: str | None = None
    init_adapter: str | None = None

    @classmethod
    def from_yaml_and_args(
        cls,
        yaml_cfg: dict[str, Any] | None,
        args: argparse.Namespace,
    ) -> SFTConfig:
        base = yaml_cfg or {}
        lora = base.get("lora", {}) if isinstance(base.get("lora"), dict) else {}
        train = base.get("training", {}) if isinstance(base.get("training"), dict) else {}

        model_id = args.model_id or base.get("model_id") or "Qwen/Qwen3-VL-4B-Instruct"
        data_dir = args.data_dir or base.get("data_dir")
        output_dir = args.output_dir or base.get("output_dir")
        if not data_dir:
            raise ValueError("--data-dir is required for SFT training")
        if not output_dir:
            raise ValueError("--output-dir is required for SFT training")

        batch_size = int(
            args.batch_size
            if args.batch_size is not None
            else train.get("per_device_batch_size", 2)
        )
        if args.grad_accum is not None:
            grad_accum = int(args.grad_accum)
        elif args.batch_size is not None and train.get("effective_batch_size"):
            eff = int(train["effective_batch_size"])
            grad_accum = max(1, (eff + batch_size - 1) // batch_size)
        else:
            grad_accum = int(train.get("grad_accum_steps", 16))

        return cls(
            model_id=str(model_id),
            data_dir=str(data_dir),
            output_dir=str(output_dir),
            run_name=str(base.get("run_name", "pixelcritic_sft")),
            dtype=str(base.get("dtype", "bfloat16")),
            attn_implementation=base.get("attn_implementation", "sdpa"),
            trust_remote_code=bool(base.get("trust_remote_code", False)),
            min_pixels=base.get("min_pixels", 200704),
            max_pixels=base.get("max_pixels", 501760),
            max_seq_len=int(
                args.max_seq_len if args.max_seq_len is not None else base.get("max_seq_len", 2048)
            ),
            enable_thinking_in_fast=bool(base.get("enable_thinking_in_fast", False)),
            lora_r=int(lora.get("r", 32)),
            lora_alpha=int(lora.get("lora_alpha", 64)),
            lora_dropout=float(lora.get("lora_dropout", 0.05)),
            lora_bias=str(lora.get("bias", "none")),
            train_projector=bool(lora.get("train_projector", True)),
            freeze_vision_encoder=bool(lora.get("freeze_vision_encoder", True)),
            epochs=int(args.epochs if args.epochs is not None else train.get("epochs", 2)),
            max_steps=(
                int(args.max_steps)
                if args.max_steps is not None
                else (int(train["max_steps"]) if train.get("max_steps") is not None else None)
            ),
            lr_total_steps=(
                int(args.lr_total_steps)
                if getattr(args, "lr_total_steps", None) is not None
                else (
                    int(train["lr_total_steps"])
                    if train.get("lr_total_steps") is not None
                    else None
                )
            ),
            max_samples=(
                int(args.max_samples)
                if args.max_samples is not None
                else (int(train["max_samples"]) if train.get("max_samples") is not None else None)
            ),
            per_device_batch_size=batch_size,
            grad_accum_steps=grad_accum,
            learning_rate=float(
                args.lr if args.lr is not None else train.get("learning_rate", 1.5e-4)
            ),
            min_lr_ratio=float(train.get("min_lr_ratio", 0.05)),
            warmup_ratio=float(train.get("warmup_ratio", 0.05)),
            weight_decay=float(train.get("weight_decay", 0.01)),
            max_grad_norm=float(train.get("max_grad_norm", 1.0)),
            gradient_checkpointing=bool(train.get("gradient_checkpointing", True)),
            optimizer=str(args.optimizer or train.get("optimizer", "adamw_torch")),
            seed=int(args.seed if args.seed is not None else train.get("seed", 42)),
            log_steps=int(
                args.log_steps if args.log_steps is not None else train.get("log_steps", 10)
            ),
            save_steps=int(
                args.save_steps if args.save_steps is not None else train.get("save_steps", 250)
            ),
            keep_last_checkpoints=int(train.get("keep_last_checkpoints", 3)),
            sync_dir=str(args.sync_dir) if args.sync_dir else None,
            resume=bool(args.resume),
            resume_from=str(args.resume_from) if args.resume_from else None,
            init_adapter=(
                str(args.init_adapter) if getattr(args, "init_adapter", None) else None
            ),
        )


def _detect_assistant_header_ids(tokenizer: Any) -> list[int] | None:
    """Resolve token IDs for Qwen3-VL / Qwen3.5 '<|im_start|>assistant\\n' when supported."""
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return None
    try:
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        if "<|im_start|>" in vocab:
            ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
            if isinstance(ids, list) and len(ids) >= 2:
                return [int(x) for x in ids]
    except Exception:
        pass
    return None


def _resolve_pad_token_id(processor: Any) -> int | None:
    tokenizer = getattr(processor, "tokenizer", processor)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    return int(pad_id) if pad_id is not None else None


def collate_sft_batch(
    rows: Sequence[dict[str, Any]],
    processor: Any,
    *,
    max_seq_len: int = 2048,
    enable_thinking_in_fast: bool = False,
    assistant_header_ids: Sequence[int] | None = None,
) -> dict[str, Any] | None:
    """Build padded multimodal batch with verified assistant-only label masking.

    Runs the multimodal image processor ONCE per micro-batch (avoiding redundant
    PIL/ViT preprocessing) while verifying exact prompt boundaries via both text-delta
    alignment and the ``<|im_start|>assistant\\n`` token header (with automatic fallback
    to explicit prompt-only multimodal tokenization if needed).
    Never truncates inside multimodal visual tokens.
    """
    tokenizer = getattr(processor, "tokenizer", processor)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"
    pad_token_id = _resolve_pad_token_id(processor)

    full_texts: list[str] = []
    prompt_texts: list[str] = []
    pil_images: list[Any] = []

    for row in rows:
        mode = str(row.get("mode", "FAST"))
        pil_image = decode_image_bytes(bytes(row["image_bytes"]))
        full_msgs = build_sft_messages(row, include_assistant=True, pil_image=pil_image)
        prompt_msgs = build_sft_messages(row, include_assistant=False, pil_image=pil_image)

        full_texts.append(
            apply_chat_template_compat(
                processor,
                full_msgs,
                add_generation_prompt=False,
                mode=mode,  # type: ignore[arg-type]
                enable_thinking_in_fast=enable_thinking_in_fast,
            )
        )
        prompt_texts.append(
            apply_chat_template_compat(
                processor,
                prompt_msgs,
                add_generation_prompt=True,
                mode=mode,  # type: ignore[arg-type]
                enable_thinking_in_fast=enable_thinking_in_fast,
            )
        )
        pil_images.append(pil_image)

    if not full_texts:
        return None

    batch = processor(
        text=full_texts,
        images=pil_images,
        padding=True,
        return_tensors="pt",
    )

    input_ids_tensor = batch["input_ids"]
    attn_mask_tensor = batch.get("attention_mask")
    keep_indices: list[int] = []
    verified_prompt_lens: list[int] = []

    for i in range(len(full_texts)):
        if attn_mask_tensor is not None:
            unpadded_len = int(attn_mask_tensor[i].sum().item())
        elif pad_token_id is not None:
            unpadded_len = int((input_ids_tensor[i] != pad_token_id).sum().item())
        else:
            unpadded_len = int(input_ids_tensor.shape[1])

        full_ids = input_ids_tensor[i, :unpadded_len].tolist()
        prompt_len: int | None = None

        # Fast path: text-only length delta preserves exact expanded visual token count,
        # verified directly against the assistant header in full_ids.
        if hasattr(tokenizer, "encode"):
            text_full_ids = tokenizer.encode(full_texts[i], add_special_tokens=False)
            text_prompt_ids = tokenizer.encode(prompt_texts[i], add_special_tokens=False)
            if len(text_full_ids) >= len(text_prompt_ids):
                assistant_len = len(text_full_ids) - len(text_prompt_ids)
                candidate = unpadded_len - assistant_len
                if 0 < candidate <= unpadded_len:
                    if assistant_header_ids:
                        hdr = [int(x) for x in assistant_header_ids]
                        window = full_ids[max(0, candidate - len(hdr) - 8) : candidate]
                        if (
                            len(window) >= len(hdr)
                            and any(
                                window[j : j + len(hdr)] == hdr
                                for j in range(len(window) - len(hdr) + 1)
                            )
                        ):
                            prompt_len = candidate
                    elif text_full_ids[: len(text_prompt_ids)] == text_prompt_ids:
                        prompt_len = candidate

        # Exact fallback if tokenizer lacks encode or BPE boundary differed.
        if prompt_len is None:
            prompt_toks = processor(
                text=[prompt_texts[i]], images=[pil_images[i]], return_tensors="pt"
            )
            prompt_ids = prompt_toks["input_ids"][0].tolist()
            prompt_len = compute_prompt_length_verified(
                full_ids,
                prompt_ids,
                assistant_header_ids=assistant_header_ids,
            )

        # Never slice inside image tokens; require at least 2 assistant tokens inside max_seq_len.
        if prompt_len >= max_seq_len - 1:
            continue

        keep_indices.append(i)
        verified_prompt_lens.append(prompt_len)

    if not keep_indices:
        return None

    # Re-batch cleanly only if any oversized sample was filtered out.
    if len(keep_indices) < len(full_texts):
        batch = processor(
            text=[full_texts[i] for i in keep_indices],
            images=[pil_images[i] for i in keep_indices],
            padding=True,
            return_tensors="pt",
        )

    # Safe post-prompt truncation (all visual tokens lie strictly before prompt_len < max_seq_len).
    seq_len = int(batch["input_ids"].shape[1])
    if seq_len > max_seq_len:
        for seq_key in ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"):
            if seq_key in batch and hasattr(batch[seq_key], "shape") and batch[seq_key].ndim >= 2:
                batch[seq_key] = batch[seq_key][:, :max_seq_len]

    labels = mask_assistant_labels(
        batch["input_ids"],
        verified_prompt_lens,
        pad_token_id=pad_token_id,
    )
    if not bool((labels != IGNORE_INDEX).any()):
        return None

    batch["labels"] = labels
    return dict(batch)


def _build_optimizer(model: Any, cfg: SFTConfig, device: Any) -> Any:
    import torch  # type: ignore[import-not-found]

    decay_params: list[Any] = []
    no_decay_params: list[Any] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bias" in name or "norm" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    if cfg.optimizer == "adamw_8bit":
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]

            return bnb.optim.AdamW8bit(param_groups, lr=cfg.learning_rate, betas=(0.9, 0.95))
        except ImportError:
            print("[sft] bitsandbytes not installed; falling back to torch.optim.AdamW", flush=True)

    kwargs: dict[str, Any] = {"lr": cfg.learning_rate, "betas": (0.9, 0.95), "eps": 1e-8}
    if cfg.optimizer == "adamw_fused" and device.type == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(param_groups, **kwargs)
    except TypeError:
        kwargs.pop("fused", None)
        return torch.optim.AdamW(param_groups, **kwargs)


def _set_seed(seed: int) -> None:
    import torch  # type: ignore[import-not-found]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_sft_checkpoint(
    *,
    output_dir: Path,
    step: int,
    epoch: int,
    samples_in_epoch: int,
    samples_seen: int,
    model: Any,
    processor: Any,
    optimizer: Any,
    cfg: SFTConfig,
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
        "stage": "sft",
        "step": int(step),
        "epoch": int(epoch),
        "samples_in_epoch": int(samples_in_epoch),
        "samples_seen": int(samples_seen),
        "seed": int(cfg.seed),
        "model_id": cfg.model_id,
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


def run_sft(cfg: SFTConfig) -> dict[str, Any]:
    """Execute Stage-1 multimodal SFT with checkpointing, Drive mirroring, and resume."""
    try:
        import torch  # type: ignore[import-not-found]
        from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "train_sft requires 'torch', 'transformers', and 'peft'. "
            "Install with: pip install 'pixelcritic[train]'"
        ) from exc

    _set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    dataset = ParquetSFTSamples(
        cfg.data_dir,
        max_samples=cfg.max_samples,
        seed=cfg.seed,
        shuffle=True,
    )
    if len(dataset) == 0:
        raise ValueError(f"No SFT rows found in {cfg.data_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and cfg.dtype in ("bfloat16", "bf16")

    print(
        f"[sft] Loading {cfg.model_id} on {device} (dtype={cfg.dtype}, samples={len(dataset)})",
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
    if hasattr(base_model, "config"):
        base_model.config.use_cache = False

    resume_ckpt: Path | None = None
    if cfg.resume_from:
        resume_ckpt = Path(cfg.resume_from)
        if not resume_ckpt.is_dir():
            raise FileNotFoundError(f"--resume-from checkpoint not found: {resume_ckpt}")
    elif cfg.resume:
        resume_ckpt = find_latest_checkpoint(output_dir, cfg.sync_dir)

    if resume_ckpt is not None:
        print(f"[sft] Resuming LoRA adapter from {resume_ckpt}", flush=True)
        model = PeftModel.from_pretrained(base_model, str(resume_ckpt), is_trainable=True)
    elif cfg.init_adapter:
        init_path = Path(cfg.init_adapter)
        if not init_path.is_dir():
            raise FileNotFoundError(f"--init-adapter directory not found: {init_path}")
        print(f"[sft] Initializing trainable LoRA weights from {init_path} (fresh step=0)", flush=True)
        model = PeftModel.from_pretrained(base_model, str(init_path), is_trainable=True)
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
            f"[sft] Attached LoRA (r={cfg.lora_r}, alpha={cfg.lora_alpha}) to "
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
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"[sft] Trainable params: {n_trainable:,} / {total_params:,} "
        f"({100.0 * n_trainable / max(1, total_params):.2f}%)",
        flush=True,
    )

    eff_batch = cfg.per_device_batch_size * cfg.grad_accum_steps
    steps_per_epoch = max(1, (len(dataset) + eff_batch - 1) // eff_batch)
    total_steps = steps_per_epoch * cfg.epochs
    if cfg.max_steps is not None:
        total_steps = min(total_steps, cfg.max_steps)
    lr_schedule_steps = (
        max(1, int(cfg.lr_total_steps)) if cfg.lr_total_steps is not None else max(1, total_steps)
    )
    warmup_steps = int(round(lr_schedule_steps * cfg.warmup_ratio))

    optimizer = _build_optimizer(model, cfg, device)

    global_step = 0
    start_epoch = 0
    resume_samples_in_epoch = 0
    samples_seen = 0
    metrics_history: list[dict[str, Any]] = []

    if resume_ckpt is not None:
        state_file = resume_ckpt / "trainer_state.json"
        if state_file.is_file():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            global_step = int(state.get("step", 0))
            start_epoch = int(state.get("epoch", 0))
            resume_samples_in_epoch = int(state.get("samples_in_epoch", 0))
            samples_seen = int(state.get("samples_seen", 0))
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
            f"[sft] Restored cursor: step={global_step}/{total_steps}, "
            f"epoch={start_epoch}, samples_in_epoch={resume_samples_in_epoch}",
            flush=True,
        )

    tokenizer = getattr(processor, "tokenizer", processor)
    assistant_header_ids = _detect_assistant_header_ids(tokenizer)

    t_start = time.perf_counter()
    t_window = t_start
    window_tokens = 0
    running_loss = 0.0
    running_loss_count = 0

    optimizer.zero_grad(set_to_none=True)
    micro_accum = 0
    step_loss_accum = 0.0
    reached_max = global_step >= total_steps
    current_epoch = start_epoch
    current_samples_in_epoch = resume_samples_in_epoch
    last_saved_step: int | None = None

    for epoch in range(start_epoch, cfg.epochs):
        if reached_max:
            break

        indices = dataset.ordered_indices_for_epoch(epoch=epoch)
        start_offset = resume_samples_in_epoch if epoch == start_epoch else 0
        resume_samples_in_epoch = 0

        idx_pos = start_offset
        current_epoch = epoch
        current_samples_in_epoch = idx_pos
        while idx_pos < len(indices):
            if reached_max:
                break

            batch_indices = indices[idx_pos : idx_pos + cfg.per_device_batch_size]
            idx_pos += len(batch_indices)
            samples_seen += len(batch_indices)
            is_epoch_end = idx_pos >= len(indices)
            current_epoch = epoch + 1 if is_epoch_end else epoch
            current_samples_in_epoch = 0 if is_epoch_end else idx_pos

            rows = [dataset[i] for i in batch_indices]
            batch = collate_sft_batch(
                rows,
                processor,
                max_seq_len=cfg.max_seq_len,
                enable_thinking_in_fast=cfg.enable_thinking_in_fast,
                assistant_header_ids=assistant_header_ids,
            )
            if batch is None:
                continue

            batch_device = {
                k: v.to(device, non_blocking=True) if hasattr(v, "to") else v
                for k, v in batch.items()
            }
            window_tokens += int(batch_device["input_ids"].numel())

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                outputs = model(**batch_device)
                loss = outputs.loss

            if loss is None or not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                micro_accum = 0
                step_loss_accum = 0.0
                continue

            scaled_loss = loss / float(cfg.grad_accum_steps)
            scaled_loss.backward()
            step_loss_accum += float(loss.detach().item())
            micro_accum += 1

            if micro_accum >= cfg.grad_accum_steps or (is_epoch_end and micro_accum > 0):
                if micro_accum < cfg.grad_accum_steps:
                    rescale = float(cfg.grad_accum_steps) / float(micro_accum)
                    for param in trainable_params:
                        if param.grad is not None:
                            param.grad.mul_(rescale)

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

                step_loss = step_loss_accum / float(micro_accum)
                running_loss += step_loss
                running_loss_count += 1
                global_step += 1
                micro_accum = 0
                step_loss_accum = 0.0

                if global_step % cfg.log_steps == 0 or global_step == 1 or global_step == total_steps:
                    now = time.perf_counter()
                    dt = max(1e-6, now - t_window)
                    tok_per_sec = float(window_tokens) / dt
                    vram_gb = (
                        float(torch.cuda.max_memory_allocated(device)) / 1e9
                        if device.type == "cuda"
                        else 0.0
                    )
                    avg_loss = running_loss / max(1, running_loss_count)
                    rec = {
                        "step": global_step,
                        "epoch": round(epoch + idx_pos / max(1, len(indices)), 4),
                        "loss": round(avg_loss, 6),
                        "lr": round(lr_now, 10),
                        "tok_per_sec": round(tok_per_sec, 1),
                        "vram_gb": round(vram_gb, 2),
                        "elapsed_s": round(now - t_start, 2),
                    }
                    metrics_history.append(rec)
                    append_jsonl_atomic(metrics_path, rec)
                    print(
                        f"[sft] step={global_step}/{total_steps} (sched={lr_schedule_steps}) "
                        f"epoch={rec['epoch']:.2f} loss={avg_loss:.4f} lr={lr_now:.2e} "
                        f"tok/s={tok_per_sec:.0f} vram={vram_gb:.2f}GB elapsed={rec['elapsed_s']:.0f}s",
                        flush=True,
                    )
                    t_window = now
                    window_tokens = 0
                    running_loss = 0.0
                    running_loss_count = 0

                if global_step % cfg.save_steps == 0:
                    saved_path = _save_sft_checkpoint(
                        output_dir=output_dir,
                        step=global_step,
                        epoch=current_epoch,
                        samples_in_epoch=current_samples_in_epoch,
                        samples_seen=samples_seen,
                        model=model,
                        processor=processor,
                        optimizer=optimizer,
                        cfg=cfg,
                        metrics_history=metrics_history,
                        metrics_path=metrics_path,
                    )
                    last_saved_step = global_step
                    print(f"[sft] Saved checkpoint -> {saved_path}", flush=True)

                if global_step >= total_steps:
                    reached_max = True
                    break

    # Save final checkpoint (preserving exact mid-epoch resume cursor) + canonical final_adapter.
    existing_final = output_dir / f"checkpoint-{global_step}"
    if last_saved_step == global_step and existing_final.is_dir():
        final_ckpt = existing_final
    else:
        final_ckpt = _save_sft_checkpoint(
            output_dir=output_dir,
            step=global_step,
            epoch=current_epoch,
            samples_in_epoch=current_samples_in_epoch,
            samples_seen=samples_seen,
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
        "stage": "sft",
        "model_id": cfg.model_id,
        "steps": global_step,
        "lr_total_steps": lr_schedule_steps,
        "epoch": current_epoch,
        "samples_in_epoch": current_samples_in_epoch,
        "samples_seen": samples_seen,
        "final_checkpoint": str(final_ckpt),
        "final_adapter": str(final_adapter_dir),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "last_loss": metrics_history[-1]["loss"] if metrics_history else None,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[sft] Complete: {json.dumps(summary)}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PixelCritic Stage-1 Cold-Start SFT Runner")
    parser.add_argument("--config", type=str, default=None, help="Path to SFT YAML config")
    parser.add_argument("--model-id", type=str, default=None, help="HuggingFace model ID or path")
    parser.add_argument("--data-dir", type=str, default=None, help="Parquet file or shard directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Checkpoint & metrics directory")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap dataset size (e.g. 2000)")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--max-steps", type=int, default=None, help="Hard cap on optimizer steps")
    parser.add_argument(
        "--lr-total-steps",
        type=int,
        default=None,
        help="Total horizon for cosine LR schedule across chunked --max-steps resumes",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Per-device micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Maximum sequence length")
    parser.add_argument("--log-steps", type=int, default=None, help="Telemetry flush interval")
    parser.add_argument("--save-steps", type=int, default=None, help="Checkpoint save interval")
    parser.add_argument("--optimizer", type=str, default=None, help="adamw_torch|adamw_fused|adamw_8bit")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed")
    parser.add_argument(
        "--sync-dir",
        type=str,
        default=None,
        help="Optional off-VM mirror directory (e.g. mounted Drive folder)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Automatically resume from latest checkpoint in --output-dir or --sync-dir",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Explicit checkpoint directory to resume from",
    )
    parser.add_argument(
        "--init-adapter",
        type=str,
        default=None,
        help="Initialize trainable LoRA weights from an adapter dir with fresh step=0 & LR schedule",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    yaml_cfg = load_training_config(args.config) if args.config else None
    cfg = SFTConfig.from_yaml_and_args(yaml_cfg, args)
    run_sft(cfg)
    return 0


__all__ = [
    "SFTConfig",
    "build_arg_parser",
    "collate_sft_batch",
    "main",
    "run_sft",
]

if __name__ == "__main__":
    raise SystemExit(main())
