#!/usr/bin/env python3
# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Reusable Colab/GPU inference runner for PixelCritic HF VLMs (+ optional PEFT LoRA).

Loads any Hugging Face Qwen3-VL / Qwen3.5 VLM, optionally attaches and merges a
PEFT LoRA adapter in memory for zero-overhead inference, and evaluates strictly
inputs-only PixelCritic-Bench archives (``inputs_index.json`` + JPEG screenshots,
zero ground-truth labels):

1. Warmup (1 desktop + 1 mobile) to compile CUDA/Triton kernels.
2. Honest single-request (``batch_size=1``, ``torch.cuda.synchronize()``) latency
   probe across a deterministic viewport-balanced subset (default 20: 12 desktop,
   8 mobile on PixelCritic-Bench v1.0).
3. Fast viewport-grouped left-padded batched inference across remaining cases
   with automatic ``batch_size=1`` OOM/error fallback and incremental flushing.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tarfile
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from pixelcritic.runtime.backends import (
    SYSTEM_PROMPT_FAST,
    build_audit_prompt,
    system_prompt_for_mode,
)
from pixelcritic.schema import AuditMode
from pixelcritic.training.data_utils import (
    apply_chat_template_compat,
    load_vlm_model_and_processor,
)

FORBIDDEN_GT_KEYS: frozenset[str] = frozenset(
    {
        "gt_output",
        "gt_output_json",
        "partition",
        "is_hard_negative",
        "taste_pair_id",
        "taste_rank_target",
    }
)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy.percentile defaults."""
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def select_probe_indices(items: Sequence[dict[str, Any]], probe_n: int) -> list[int]:
    """Deterministically pick viewport-balanced indices (12 desktop / 8 mobile for n=20)."""
    total = len(items)
    if total == 0 or probe_n <= 0:
        return []
    n = min(int(probe_n), total)
    desktop_idxs = [i for i, item in enumerate(items) if item.get("viewport") == "desktop"]
    mobile_idxs = [i for i, item in enumerate(items) if item.get("viewport") == "mobile"]
    other_idxs = [
        i for i, item in enumerate(items) if item.get("viewport") not in ("desktop", "mobile")
    ]

    def _even_pick(idxs: Sequence[int], k: int) -> list[int]:
        if k <= 0 or not idxs:
            return []
        if k >= len(idxs):
            return list(idxs)
        step = len(idxs) / k
        return [idxs[int(i * step)] for i in range(k)]

    if desktop_idxs and mobile_idxs:
        k_desktop = round(n * len(desktop_idxs) / total)
        k_desktop = max(1, min(len(desktop_idxs), k_desktop))
        k_mobile = min(len(mobile_idxs), n - k_desktop)
        picked = _even_pick(desktop_idxs, k_desktop) + _even_pick(mobile_idxs, k_mobile)
        if len(picked) < n:
            picked_set = set(picked)
            for idx in range(total):
                if idx not in picked_set:
                    picked.append(idx)
                    picked_set.add(idx)
                    if len(picked) >= n:
                        break
        return sorted(picked[:n])

    return sorted(_even_pick(desktop_idxs or mobile_idxs or other_idxs or list(range(total)), n))


def _template_supports_thinking(processor: Any) -> bool:
    tpl = getattr(processor, "chat_template", None)
    if not tpl and getattr(processor, "tokenizer", None) is not None:
        tpl = getattr(processor.tokenizer, "chat_template", None)
    return "enable_thinking" in str(tpl or "")


def _build_messages(
    pil_image: Image.Image,
    viewport: str,
    dom_json: str | None,
    mode: AuditMode,
) -> list[dict[str, Any]]:
    sys_prompt = SYSTEM_PROMPT_FAST if mode == "FAST" else system_prompt_for_mode(mode)
    user_prompt = build_audit_prompt(viewport, dom_json, mode=mode)
    return [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]


def _load_model_with_optional_adapter(
    base_model: str,
    *,
    sft_adapter: str | None = None,
    lora_adapter: str | None,
    dtype: str,
    attn_impl: str,
    min_pixels: int | None,
    max_pixels: int | None,
    trust_remote_code: bool,
    merge_adapter: bool,
) -> tuple[Any, Any, dict[str, Any]]:
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]

    device_map: Any = {"": 0} if torch.cuda.is_available() else None
    model, processor = load_vlm_model_and_processor(
        base_model,
        dtype=dtype,
        attn_implementation=attn_impl,
        trust_remote_code=trust_remote_code,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        device_map=device_map,
    )

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

    sft_adapter_merged = False
    if sft_adapter:
        sft_path = Path(sft_adapter)
        if not sft_path.is_dir():
            raise FileNotFoundError(f"SFT adapter directory not found: {sft_path}")
        from peft import PeftModel  # type: ignore[import-not-found]

        sft_peft = PeftModel.from_pretrained(model, str(sft_path))
        model = sft_peft.merge_and_unload()
        sft_adapter_merged = True

    adapter_merged = False
    if lora_adapter:
        adapter_path = Path(lora_adapter)
        if not adapter_path.is_dir():
            raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_path}")
        from peft import PeftModel  # type: ignore[import-not-found]

        peft_model = PeftModel.from_pretrained(model, str(adapter_path))
        if merge_adapter:
            try:
                model = peft_model.merge_and_unload()
                adapter_merged = True
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[eval] WARN merge_and_unload() failed ({type(exc).__name__}: {exc}); "
                    "continuing with unmerged PeftModel",
                    flush=True,
                )
                model = peft_model
        else:
            model = peft_model

    if torch.cuda.is_available():
        model.to(torch.device("cuda:0"))

    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = True

    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(gen_cfg, attr):
                setattr(gen_cfg, attr, None)

    meta = {
        "base_model": base_model,
        "sft_adapter": str(sft_adapter) if sft_adapter else None,
        "sft_adapter_merged": sft_adapter_merged,
        "lora_adapter": str(lora_adapter) if lora_adapter else None,
        "adapter_merged": adapter_merged,
        "model_class": type(model).__name__,
        "dtype": dtype,
        "attn_implementation": attn_impl,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "template_mentions_enable_thinking": _template_supports_thinking(processor),
    }
    return model, processor, meta


def _run_batch(
    model: Any,
    processor: Any,
    batch_items: Sequence[dict[str, Any]],
    images_root: Path,
    *,
    mode: AuditMode,
    max_new_tokens: int,
    enable_thinking_in_fast: bool = False,
) -> tuple[list[str], list[int], float, float, str]:
    import torch  # type: ignore[import-not-found]

    use_cuda_sync = bool(torch.cuda.is_available())
    if use_cuda_sync:
        torch.cuda.synchronize()
    t_e2e_0 = time.perf_counter()

    images: list[Image.Image] = []
    chat_texts: list[str] = []

    for item in batch_items:
        img_path = images_root / str(item["image_rel"])
        with Image.open(img_path) as im:
            rgb_img = im.convert("RGB")
        images.append(rgb_img)
        messages = _build_messages(
            rgb_img,
            str(item["viewport"]),
            item.get("dom_json"),
            mode,
        )
        chat_text = apply_chat_template_compat(
            processor,
            messages,
            add_generation_prompt=True,
            mode=mode,
            enable_thinking_in_fast=enable_thinking_in_fast,
        )
        chat_texts.append(chat_text)

    inputs = None
    generated_ids = None
    trimmed = None
    try:
        inputs = processor(
            text=chat_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        target_device = getattr(model, "device", None)
        if target_device is not None:
            inputs = {
                k: v.to(target_device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

        prompt_len = int(inputs["input_ids"].shape[1])
        tokenizer = getattr(processor, "tokenizer", None)
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        eos_token_id = getattr(tokenizer, "eos_token_id", None)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
        }
        if pad_token_id is not None:
            gen_kwargs["pad_token_id"] = pad_token_id
        elif eos_token_id is not None:
            gen_kwargs["pad_token_id"] = eos_token_id

        if use_cuda_sync:
            torch.cuda.synchronize()
        t_gen_0 = time.perf_counter()
        with torch.inference_mode():
            generated_ids = model.generate(**inputs, **gen_kwargs)
        if use_cuda_sync:
            torch.cuda.synchronize()
        gen_ms = (time.perf_counter() - t_gen_0) * 1000.0

        trimmed = generated_ids[:, prompt_len:]
        special_ids: set[int] = set()
        if pad_token_id is not None:
            special_ids.add(int(pad_token_id))
        if isinstance(eos_token_id, int):
            special_ids.add(eos_token_id)
        elif isinstance(eos_token_id, (list, tuple)):
            special_ids.update(int(x) for x in eos_token_id)

        token_counts = [
            sum(1 for tok in row if tok not in special_ids) for row in trimmed.tolist()
        ]
        decoded = processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        texts = [str(t).strip() for t in decoded]

        if use_cuda_sync:
            torch.cuda.synchronize()
        e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
        sample_tail = chat_texts[0][-120:] if chat_texts else ""
        return texts, token_counts, gen_ms, e2e_ms, sample_tail
    finally:
        del trimmed
        del generated_ids
        del inputs


def validate_inputs_only(items: Sequence[dict[str, Any]]) -> None:
    """Enforce zero ground-truth leakage on the GPU VM."""
    for entry in items:
        leaked = FORBIDDEN_GT_KEYS.intersection(entry.keys())
        if leaked:
            raise ValueError(
                f"Refusing to run on archive containing ground-truth keys: {sorted(leaked)}"
            )


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    if not args.inputs_tar.is_file():
        raise FileNotFoundError(f"Inputs archive not found: {args.inputs_tar}")

    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    args.out_latency.parent.mkdir(parents=True, exist_ok=True)
    partial_path = args.out_preds.with_suffix(args.out_preds.suffix + ".partial")

    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )

    model_label = args.model_label or (
        f"{args.base_model}+lora" if args.lora_adapter else args.base_model
    )

    with tempfile.TemporaryDirectory(prefix="pixelcritic-eval-") as tmp_dir:
        extract_root = Path(tmp_dir)
        with tarfile.open(args.inputs_tar, "r:gz") as tf:
            tf.extractall(extract_root)

        index_path = extract_root / "inputs_index.json"
        if not index_path.is_file():
            raise FileNotFoundError("inputs_index.json missing from archive")
        items = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(items, list) or not items:
            raise ValueError("inputs_index.json is empty or invalid")
        validate_inputs_only(items)

        print(
            f"[eval] {model_label} | cases={len(items)} | gpu={gpu_name} ({vram_gb:.1f}GB) "
            f"| dtype={args.dtype} | batch_size={args.batch_size} | mode={args.mode}",
            flush=True,
        )

        model = None
        processor = None
        try:
            t_load_0 = time.perf_counter()
            model, processor, load_meta = _load_model_with_optional_adapter(
                args.base_model,
                sft_adapter=args.sft_adapter,
                lora_adapter=args.lora_adapter,
                dtype=args.dtype,
                attn_impl=args.attn_impl,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
                trust_remote_code=args.trust_remote_code,
                merge_adapter=not args.no_merge,
            )
            load_s = time.perf_counter() - t_load_0
            print(
                f"[eval] Loaded in {load_s:.1f}s | class={load_meta['model_class']} "
                f"| sft_merged={load_meta['sft_adapter_merged']} "
                f"| adapter_merged={load_meta['adapter_merged']} "
                f"| template_has_enable_thinking={load_meta['template_mentions_enable_thinking']}",
                flush=True,
            )

            # Warmup on 1 desktop + 1 mobile before latency timing.
            warmup_indices: list[int] = []
            for vp in ("desktop", "mobile"):
                for idx, item in enumerate(items):
                    if item.get("viewport") == vp:
                        warmup_indices.append(idx)
                        break
            while len(warmup_indices) < args.warmup_n and len(warmup_indices) < len(items):
                warmup_indices.append(len(warmup_indices))
            warmup_indices = warmup_indices[: args.warmup_n]

            prompt_tail_preview = ""
            warmup_previews: list[str] = []
            for w_num, item_idx in enumerate(warmup_indices, start=1):
                w_texts, w_toks, w_gen_ms, w_e2e_ms, tail = _run_batch(
                    model,
                    processor,
                    [items[item_idx]],
                    extract_root,
                    mode=args.mode,
                    max_new_tokens=args.max_new_tokens,
                )
                if not prompt_tail_preview:
                    prompt_tail_preview = tail
                preview = w_texts[0].replace("\n", " ")[:140]
                warmup_previews.append(preview)
                print(
                    f"[eval] warmup {w_num}/{len(warmup_indices)} ({items[item_idx]['viewport']}): "
                    f"gen={w_gen_ms:.1f}ms e2e={w_e2e_ms:.1f}ms toks={w_toks[0]} | out={preview!r}",
                    flush=True,
                )

            probe_indices = select_probe_indices(items, args.latency_probe_n)
            probe_index_set = set(probe_indices)

            predictions_by_id: dict[str, dict[str, Any]] = {}
            probe_records: list[dict[str, Any]] = []

            if partial_path.is_file():
                partial_path.unlink()

            with partial_path.open("w", encoding="utf-8") as partial_fh:
                # Phase A: Single-request CUDA-synchronized latency probe.
                for p_num, idx in enumerate(probe_indices, start=1):
                    item = items[idx]
                    texts, toks, gen_ms, e2e_ms, _ = _run_batch(
                        model,
                        processor,
                        [item],
                        extract_root,
                        mode=args.mode,
                        max_new_tokens=args.max_new_tokens,
                    )
                    rec = {
                        "case_id": str(item["case_id"]),
                        "raw_text": texts[0],
                        "latency_ms": round(e2e_ms, 3),
                        "cost_usd": 0.0,
                        "model_id": model_label,
                        "error": None,
                    }
                    predictions_by_id[str(item["case_id"])] = rec
                    partial_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    probe_records.append(
                        {
                            "case_id": str(item["case_id"]),
                            "viewport": str(item["viewport"]),
                            "generate_ms": round(gen_ms, 3),
                            "e2e_ms": round(e2e_ms, 3),
                            "gen_tokens": int(toks[0]),
                        }
                    )
                    if p_num % 5 == 0 or p_num == len(probe_indices):
                        partial_fh.flush()
                        cur_e2e = [r["e2e_ms"] for r in probe_records]
                        cur_gen = [r["generate_ms"] for r in probe_records]
                        print(
                            f"[eval] probe {p_num}/{len(probe_indices)} | "
                            f"e2e p50={percentile(cur_e2e, 50):.1f}ms p95={percentile(cur_e2e, 95):.1f}ms | "
                            f"gen p50={percentile(cur_gen, 50):.1f}ms p95={percentile(cur_gen, 95):.1f}ms",
                            flush=True,
                        )

                # Phase B: Viewport-grouped left-padded batched inference.
                remaining_indices = [i for i in range(len(items)) if i not in probe_index_set]
                desktop_rem = [i for i in remaining_indices if items[i].get("viewport") == "desktop"]
                mobile_rem = [i for i in remaining_indices if items[i].get("viewport") == "mobile"]
                other_rem = [
                    i
                    for i in remaining_indices
                    if items[i].get("viewport") not in ("desktop", "mobile")
                ]

                batches: list[list[dict[str, Any]]] = []
                for group in (desktop_rem, mobile_rem, other_rem):
                    for start in range(0, len(group), args.batch_size):
                        batches.append([items[i] for i in group[start : start + args.batch_size]])

                fallback_batches = 0
                batched_done = 0
                t_batch_0 = time.perf_counter()

                for b_num, batch_items in enumerate(batches, start=1):
                    batch_recs: list[dict[str, Any]] = []
                    try:
                        texts, _, _, batch_e2e_ms, _ = _run_batch(
                            model,
                            processor,
                            batch_items,
                            extract_root,
                            mode=args.mode,
                            max_new_tokens=args.max_new_tokens,
                        )
                        per_item_ms = batch_e2e_ms / max(1, len(batch_items))
                        for item, raw_text in zip(batch_items, texts):
                            batch_recs.append(
                                {
                                    "case_id": str(item["case_id"]),
                                    "raw_text": raw_text,
                                    "latency_ms": round(per_item_ms, 3),
                                    "cost_usd": 0.0,
                                    "model_id": model_label,
                                    "error": None,
                                }
                            )
                    except Exception as exc:  # noqa: BLE001
                        fallback_batches += 1
                        print(
                            f"[eval] WARN batch {b_num}/{len(batches)} failed "
                            f"({type(exc).__name__}: {exc}); falling back to batch_size=1",
                            flush=True,
                        )
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        for item in batch_items:
                            try:
                                s_texts, _, _, s_e2e_ms, _ = _run_batch(
                                    model,
                                    processor,
                                    [item],
                                    extract_root,
                                    mode=args.mode,
                                    max_new_tokens=args.max_new_tokens,
                                )
                                batch_recs.append(
                                    {
                                        "case_id": str(item["case_id"]),
                                        "raw_text": s_texts[0],
                                        "latency_ms": round(s_e2e_ms, 3),
                                        "cost_usd": 0.0,
                                        "model_id": model_label,
                                        "error": None,
                                    }
                                )
                            except Exception as item_exc:  # noqa: BLE001
                                batch_recs.append(
                                    {
                                        "case_id": str(item["case_id"]),
                                        "raw_text": "",
                                        "latency_ms": 0.0,
                                        "cost_usd": 0.0,
                                        "model_id": model_label,
                                        "error": f"{type(item_exc).__name__}: {item_exc}",
                                    }
                                )
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

                    for rec in batch_recs:
                        predictions_by_id[str(rec["case_id"])] = rec
                        partial_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    batched_done += len(batch_items)
                    if b_num % 10 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if b_num % 2 == 0 or b_num == len(batches):
                        partial_fh.flush()
                        elapsed = max(1e-6, time.perf_counter() - t_batch_0)
                        rate = batched_done / elapsed
                        eta = (len(remaining_indices) - batched_done) / max(rate, 1e-6)
                        print(
                            f"[eval] done={len(predictions_by_id)}/{len(items)} "
                            f"(batch {b_num}/{len(batches)}, vp={batch_items[0]['viewport']}) | "
                            f"{rate:.2f} items/s | eta={eta:.0f}s",
                            flush=True,
                        )

            batch_wall_s = time.perf_counter() - t_batch_0

            # Write final JSONL in exact inputs_index.json order.
            with args.out_preds.open("w", encoding="utf-8") as out_fh:
                for item in items:
                    out_fh.write(
                        json.dumps(predictions_by_id[str(item["case_id"])], ensure_ascii=False)
                        + "\n"
                    )
            if partial_path.is_file():
                partial_path.unlink()

            e2e_vals = [r["e2e_ms"] for r in probe_records]
            gen_vals = [r["generate_ms"] for r in probe_records]
            tok_vals = [r["gen_tokens"] for r in probe_records]
            desktop_e2e = [r["e2e_ms"] for r in probe_records if r["viewport"] == "desktop"]
            mobile_e2e = [r["e2e_ms"] for r in probe_records if r["viewport"] == "mobile"]
            total_wall_s = time.perf_counter() - t_start

            latency_summary: dict[str, Any] = {
                "model_id": model_label,
                "base_model": args.base_model,
                "sft_adapter": args.sft_adapter,
                "lora_adapter": args.lora_adapter,
                "mode": args.mode,
                "gpu_name": gpu_name,
                "vram_gb": round(vram_gb, 2),
                "total_cases": len(items),
                "batch_size": int(args.batch_size),
                "max_new_tokens": int(args.max_new_tokens),
                "min_pixels": args.min_pixels,
                "max_pixels": args.max_pixels,
                "load_seconds": round(load_s, 2),
                "total_wall_seconds": round(total_wall_s, 2),
                "load_meta": load_meta,
                "prompt_tail_preview": prompt_tail_preview,
                "warmup_output_previews": warmup_previews,
                "single_request_probe": {
                    "n": len(probe_records),
                    "desktop_n": len(desktop_e2e),
                    "mobile_n": len(mobile_e2e),
                    "warmup_n": len(warmup_indices),
                    "p50_ms": round(percentile(e2e_vals, 50), 2),
                    "p95_ms": round(percentile(e2e_vals, 95), 2),
                    "mean_ms": round(sum(e2e_vals) / max(1, len(e2e_vals)), 2),
                    "min_ms": round(min(e2e_vals), 2) if e2e_vals else 0.0,
                    "max_ms": round(max(e2e_vals), 2) if e2e_vals else 0.0,
                    "generate_p50_ms": round(percentile(gen_vals, 50), 2),
                    "generate_p95_ms": round(percentile(gen_vals, 95), 2),
                    "desktop_p50_ms": round(percentile(desktop_e2e, 50), 2) if desktop_e2e else None,
                    "mobile_p50_ms": round(percentile(mobile_e2e, 50), 2) if mobile_e2e else None,
                    "mean_gen_tokens": round(sum(tok_vals) / max(1, len(tok_vals)), 2),
                    "max_gen_tokens": max(tok_vals) if tok_vals else 0,
                    "samples": probe_records,
                },
                "batched_run": {
                    "n_cases": len(remaining_indices),
                    "batch_size": int(args.batch_size),
                    "wall_seconds": round(batch_wall_s, 2),
                    "items_per_sec": round(len(remaining_indices) / max(batch_wall_s, 1e-6), 3),
                    "amortized_ms_per_item": round(
                        (batch_wall_s * 1000.0) / max(1, len(remaining_indices)), 2
                    ),
                    "fallback_batches": fallback_batches,
                },
                "predictions_file": args.out_preds.name,
            }
            args.out_latency.write_text(
                json.dumps(latency_summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(
                f"[eval] COMPLETE {model_label} in {total_wall_s:.1f}s | "
                f"single-req e2e p50={latency_summary['single_request_probe']['p50_ms']}ms "
                f"p95={latency_summary['single_request_probe']['p95_ms']}ms | "
                f"gen p50={latency_summary['single_request_probe']['generate_p50_ms']}ms "
                f"p95={latency_summary['single_request_probe']['generate_p95_ms']}ms | "
                f"out={args.out_preds}",
                flush=True,
            )
            return latency_summary
        finally:
            del model
            del processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:  # noqa: BLE001
                    pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a PixelCritic HF VLM (optionally with PEFT LoRA) on inputs-only bench archive."
    )
    parser.add_argument("--base-model", type=str, required=True, help="Hugging Face base model ID")
    parser.add_argument(
        "--sft-adapter",
        type=str,
        default=None,
        help="Optional Stage-1 SFT LoRA adapter dir merged into base BEFORE loading --lora-adapter",
    )
    parser.add_argument("--lora-adapter", type=str, default=None, help="Optional PEFT LoRA adapter dir")
    parser.add_argument("--model-label", type=str, default=None, help="Optional model_id label in JSONL")
    parser.add_argument("--inputs-tar", type=Path, required=True, help="Path to bench_inputs_only.tar.gz")
    parser.add_argument("--out-preds", type=Path, required=True, help="Output predictions JSONL path")
    parser.add_argument("--out-latency", type=Path, required=True, help="Output latency telemetry JSON path")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--attn-impl", type=str, default="sdpa")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--latency-probe-n", type=int, default=20)
    parser.add_argument("--warmup-n", type=int, default=2)
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=501760)
    parser.add_argument("--mode", choices=["FAST", "GROUNDED"], default="FAST")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-merge", action="store_true", help="Do not call merge_and_unload() on LoRA")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
