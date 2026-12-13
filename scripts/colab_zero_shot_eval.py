#!/usr/bin/env python3
# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Self-contained Colab GPU zero-shot baseline runner for PixelCritic-Bench.

Takes a strictly inputs-only benchmark archive (``inputs_index.json`` + JPEG
screenshots, zero ground-truth labels) and runs:
1. Warmup + honest single-request (``batch_size=1``, CUDA-synchronized) latency
   probing on a deterministic viewport-balanced subset.
2. Fast left-padded batched inference (grouped by viewport for uniform visual
   grids, with automatic ``batch_size=1`` fallback on error) across the
   remaining cases.
3. Clean GPU memory release between models.

Outputs per model:
- ``preds_<slug>.jsonl``: compatible with ``pixelcritic.runtime.backends.ReplayJSONLBackend``
- ``latency_<slug>.json``: exact single-request ``p50_ms`` / ``p95_ms`` telemetry
"""

from __future__ import annotations

import argparse
import gc
import inspect
import io
import json
import re
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Literal, Sequence

AuditMode = Literal["FAST", "GROUNDED"]
ViewportKind = Literal["desktop", "mobile"]

VIEWPORT_DIMENSIONS: dict[ViewportKind, tuple[int, int]] = {
    "desktop": (1440, 900),
    "mobile": (390, 844),
}

STRUCTURAL_CATEGORIES: tuple[str, ...] = (
    "horizontal_overflow",
    "text_clipping_truncation",
    "element_overlap_collision",
    "wcag_contrast_fail",
    "touch_target_under_44px",
    "nav_wrap_break",
    "z_index_occlusion",
    "broken_or_unmatted_image",
    "baseline_grid_misalignment",
    "viewport_cta_below_fold_or_cut",
)

CRAFT_CATEGORIES: tuple[str, ...] = (
    "ai_slop_card_or_badge_confetti",
    "typography_hierarchy_collapse",
    "cramped_spacing_or_dead_void",
    "material_or_palette_clash",
)

_TAXONOMY_BLOCK = "\n".join(
    [
        "Canonical 14-class defect taxonomy (use exact category strings only):",
        "Group A - Structural & Accessibility (10): " + ", ".join(STRUCTURAL_CATEGORIES),
        "Group B - Craft & Anti-Slop (4): " + ", ".join(CRAFT_CATEGORIES),
    ]
)

_CORE_RULES = f"""You are PixelCritic, a strict UI visual quality auditor and CSS repair engine.

{_TAXONOMY_BLOCK}

Coordinate & schema contract:
- All bounding boxes use normalized 0..1000 integer coordinates: [x1, y1, x2, y2] with 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000.
- Emit a JSON object matching this exact top-level schema:
  {{
    "verdict": "clean" | "needs_polish" | "broken",
    "scores": {{"visual_craft": 0.0-10.0, "usability_a11y": 0.0-10.0, "anti_slop": 0.0-10.0}},
    "defects": [
      {{
        "id": "d1",
        "category": "<one of the 14 canonical categories>",
        "severity": "critical" | "major" | "minor",
        "viewport": "desktop" | "mobile",
        "bbox_1000": [x1, y1, x2, y2],
        "selector": "<unique CSS selector>",
        "explanation": "<concise root-cause diagnosis>",
        "css_patch": {{"selector": "<valid CSS selector>", "declarations": {{"prop": "value"}}}}
      }}
    ]
  }}
- Return at most 6 highest-impact defects, ordered by (severity: critical, major, minor; then y1; then x1) with sequential IDs d1..dN.
- Verdict consistency:
  * "clean" iff defects is [] AND all three scores >= 7.5.
  * "broken" iff at least one "critical" defect OR at least 3 "major" defects.
  * "needs_polish" otherwise.
- CSS patches: 1 to 6 standard declarations per patch; never use global wipeout selectors (*, html, body, :root); never hide real content with display:none, visibility:hidden, or opacity<0.15 (only allowed for purely decorative ai_slop_card_or_badge_confetti).

Clean-page restraint rule (CRITICAL):
- If the interface has no genuine, actionable visual, accessibility, or anti-slop defect, output "verdict": "clean" and "defects": [].
- Do NOT invent nitpicks on clean UIs, intentional dark themes, dense financial/data tables, or bold editorial palettes."""

SYSTEM_PROMPT_FAST: str = (
    "MODE=FAST\n\n"
    f"{_CORE_RULES}\n\n"
    "Output format (MODE=FAST):\n"
    "- Output ONLY the raw strict JSON object.\n"
    "- Do NOT emit <think> tags, markdown code fences, or any surrounding text."
)

SYSTEM_PROMPT_GROUNDED: str = (
    "MODE=GROUNDED\n\n"
    f"{_CORE_RULES}\n\n"
    "Output format (MODE=GROUNDED):\n"
    "- First emit a concise <think>...</think> block (<= 120 tokens) citing exact visual regions, DOM signals, and CSS root cause.\n"
    "- Immediately follow </think> with ONLY the raw strict JSON object (no markdown code fences or extra commentary)."
)


def system_prompt_for_mode(mode: AuditMode = "FAST") -> str:
    """Return the canonical system prompt for FAST or GROUNDED mode."""
    if mode == "FAST":
        return SYSTEM_PROMPT_FAST
    if mode == "GROUNDED":
        return SYSTEM_PROMPT_GROUNDED
    raise ValueError(f"Unsupported mode: {mode!r}; expected 'FAST' or 'GROUNDED'")


def build_audit_prompt(
    viewport: str,
    dom_json: str | None,
    mode: AuditMode = "FAST",
) -> str:
    """Build the exact PixelCritic user prompt matching pixelcritic.runtime.backends."""
    if viewport not in VIEWPORT_DIMENSIONS:
        valid = ", ".join(sorted(VIEWPORT_DIMENSIONS))
        raise ValueError(f"Unsupported viewport {viewport!r}; expected one of: {valid}")
    if mode not in ("FAST", "GROUNDED"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'FAST' or 'GROUNDED'")

    vw, vh = VIEWPORT_DIMENSIONS[viewport]  # type: ignore[index]
    dom_clean = dom_json.strip() if isinstance(dom_json, str) else ""

    lines = [
        f"MODE={mode}",
        f"Audit this {viewport} UI screenshot ({vw}x{vh} CSS px; normalized bbox space 0..1000).",
    ]

    if dom_clean:
        lines.append("Ground selectors and computed metrics in the pruned DOM context below:")
        lines.append("PRUNED_DOM_JSON:")
        lines.append(dom_clean)
    else:
        lines.append(
            "PRUNED_DOM_JSON: NONE (vision-only audit). Inspect the rendered pixels directly "
            "and emit semantic CSS selectors for any genuine defects."
        )

    if mode == "FAST":
        lines.append(
            'Return strict JSON only (no <think>, no markdown fences). '
            'If no genuine defects exist, return "verdict": "clean" and "defects": [].'
        )
    else:
        lines.append(
            'Return <think>...</think> (<= 120 tokens) immediately followed by strict JSON '
            '(no markdown fences). If no genuine defects exist, return "verdict": "clean" and "defects": [].'
        )
    return "\n".join(lines)


def model_slug(model_id: str) -> str:
    """Convert a Hugging Face model ID into a clean filesystem slug."""
    base = model_id.strip().split("/")[-1].lower()
    return re.sub(r"[^a-z0-9]+", "_", base).strip("_")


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
    """Deterministically select viewport-balanced indices for single-request latency probing."""
    total = len(items)
    if total == 0 or probe_n <= 0:
        return []
    n = min(probe_n, total)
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


def _apply_chat_template_safe(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    disable_thinking: bool,
) -> tuple[str, bool]:
    """Render a multimodal chat prompt, disabling thinking cleanly when supported."""
    if disable_thinking:
        try:
            sig = inspect.signature(processor.apply_chat_template)
            accepts_kw = "enable_thinking" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_kw = True

        if accepts_kw:
            try:
                text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                return text, True
            except TypeError:
                pass

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return text, False


def _template_supports_thinking(processor: Any) -> bool:
    tpl = getattr(processor, "chat_template", None)
    if not tpl and getattr(processor, "tokenizer", None) is not None:
        tpl = getattr(processor.tokenizer, "chat_template", None)
    return "enable_thinking" in str(tpl or "")


def _load_model_and_processor(
    model_id: str,
    *,
    dtype_name: str,
    attn_impl: str,
    max_pixels: int | None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load HF VLM + processor with BF16, SDPA fallback, and left padding."""
    import torch
    import transformers

    dtype_map: dict[str, Any] = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; expected one of {sorted(dtype_map)}")
    resolved_dtype = dtype_map[dtype_name]

    proc_kwargs: dict[str, Any] = {}
    if max_pixels is not None and max_pixels > 0:
        proc_kwargs["max_pixels"] = int(max_pixels)

    try:
        processor = transformers.AutoProcessor.from_pretrained(model_id, **proc_kwargs)
    except TypeError:
        processor = transformers.AutoProcessor.from_pretrained(model_id)
        img_proc = getattr(processor, "image_processor", None)
        if img_proc is not None and max_pixels is not None and hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = int(max_pixels)

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

    candidate_names = (
        "AutoModelForImageTextToText",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
        "AutoModelForVision2Seq",
    )
    candidate_classes = [
        (name, getattr(transformers, name, None)) for name in candidate_names
    ]
    candidate_classes = [(name, cls) for name, cls in candidate_classes if cls is not None]
    if not candidate_classes:
        raise RuntimeError(
            f"transformers=={transformers.__version__} lacks vision-language AutoModel classes"
        )

    attn_attempts: list[str | None] = []
    for cand in (attn_impl, "eager", None):
        if cand not in attn_attempts:
            attn_attempts.append(cand)
    device_map_attempts: list[Any] = (
        [{"": 0}, "auto"] if torch.cuda.is_available() else ["auto"]
    )
    model = None
    used_class = ""
    used_attn: str | None = None
    last_exc: Exception | None = None

    for attn_candidate in attn_attempts:
        for dev_map in device_map_attempts:
            for cls_name, model_cls in candidate_classes:
                kwargs: dict[str, Any] = {
                    "device_map": dev_map,
                    "low_cpu_mem_usage": True,
                }
                if attn_candidate is not None:
                    kwargs["attn_implementation"] = attn_candidate
                try:
                    try:
                        model = model_cls.from_pretrained(model_id, dtype=resolved_dtype, **kwargs)
                    except TypeError:
                        model = model_cls.from_pretrained(
                            model_id,
                            torch_dtype=resolved_dtype,
                            **kwargs,
                        )
                    used_class = cls_name
                    used_attn = attn_candidate or "default"
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
            if model is not None:
                break
        if model is not None:
            break

    if model is None:
        raise RuntimeError(f"Failed to load {model_id!r}: {last_exc}") from last_exc

    model.eval()
    # Keep deterministic greedy decoding free of stale sampling config warnings.
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(gen_cfg, attr):
                setattr(gen_cfg, attr, None)

    load_meta = {
        "model_class": used_class,
        "attn_implementation": used_attn,
        "dtype": str(resolved_dtype),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "template_mentions_enable_thinking": _template_supports_thinking(processor),
    }
    return model, processor, load_meta


def _build_messages(
    pil_image: Any,
    viewport: str,
    dom_json: str | None,
    mode: AuditMode,
) -> list[dict[str, Any]]:
    sys_prompt = system_prompt_for_mode(mode)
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


def _run_batch(
    model: Any,
    processor: Any,
    batch_items: Sequence[dict[str, Any]],
    images_root: Path,
    *,
    mode: AuditMode,
    max_new_tokens: int,
    disable_thinking: bool,
) -> tuple[list[str], list[int], float, float, bool, str]:
    """Run one inference batch (size 1 or N) and return texts, token counts, and timings."""
    import torch
    from PIL import Image

    use_cuda_sync = bool(torch.cuda.is_available())
    if use_cuda_sync:
        torch.cuda.synchronize()
    t_e2e_0 = time.perf_counter()

    images: list[Any] = []
    chat_texts: list[str] = []
    thinking_flag_used = False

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
        chat_text, flag_used = _apply_chat_template_safe(
            processor,
            messages,
            disable_thinking=disable_thinking,
        )
        thinking_flag_used = thinking_flag_used or flag_used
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
        pad_token_id = getattr(getattr(processor, "tokenizer", None), "pad_token_id", None)
        eos_token_id = getattr(getattr(processor, "tokenizer", None), "eos_token_id", None)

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
        token_counts: list[int] = []
        special_ids: set[int] = set()
        if pad_token_id is not None:
            special_ids.add(int(pad_token_id))
        if isinstance(eos_token_id, int):
            special_ids.add(eos_token_id)
        elif isinstance(eos_token_id, (list, tuple)):
            special_ids.update(int(x) for x in eos_token_id)

        for row in trimmed.tolist():
            non_special = [tok for tok in row if tok not in special_ids]
            token_counts.append(len(non_special))

        decoded = processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        texts = [str(t).strip() for t in decoded]

        if use_cuda_sync:
            torch.cuda.synchronize()
        e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
        sample_prompt_tail = chat_texts[0][-120:] if chat_texts else ""
        return texts, token_counts, gen_ms, e2e_ms, thinking_flag_used, sample_prompt_tail
    finally:
        del trimmed
        del generated_ids
        del inputs


def evaluate_model(
    model_id: str,
    items: Sequence[dict[str, Any]],
    images_root: Path,
    out_dir: Path,
    *,
    mode: AuditMode,
    batch_size: int,
    max_new_tokens: int,
    latency_probe_n: int,
    warmup_n: int,
    max_pixels: int | None,
    dtype_name: str,
    attn_impl: str,
    resume: bool,
) -> dict[str, Any]:
    """Run warmup, single-request latency probe, and batched inference for one model."""
    import torch

    slug = model_slug(model_id)
    preds_path = out_dir / f"preds_{slug}.jsonl"
    partial_path = out_dir / f"preds_{slug}.partial.jsonl"
    latency_path = out_dir / f"latency_{slug}.json"

    if resume and preds_path.is_file() and latency_path.is_file():
        existing_lines = [ln for ln in preds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(existing_lines) == len(items):
            print(f"[{model_id}] Resume hit: {preds_path.name} ({len(existing_lines)} cases) already complete.", flush=True)
            return json.loads(latency_path.read_text(encoding="utf-8"))

    t_model_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"\n=== Loading {model_id} on {gpu_name} ({vram_gb:.1f} GB VRAM, {dtype_name}, "
        f"attn={attn_impl}, batch_size={batch_size}) ===",
        flush=True,
    )

    model = None
    processor = None
    try:
        t_load_0 = time.perf_counter()
        model, processor, load_meta = _load_model_and_processor(
            model_id,
            dtype_name=dtype_name,
            attn_impl=attn_impl,
            max_pixels=max_pixels,
        )
        load_s = time.perf_counter() - t_load_0
        print(
            f"[{model_id}] Loaded in {load_s:.1f}s | class={load_meta['model_class']} "
            f"| attn={load_meta['attn_implementation']} "
            f"| template_has_enable_thinking={load_meta['template_mentions_enable_thinking']}",
            flush=True,
        )

        disable_thinking = mode == "FAST"
        probe_indices = select_probe_indices(items, latency_probe_n)
        probe_index_set = set(probe_indices)

        # Warmup on 1 desktop + 1 mobile (when available) so CUDA/Triton kernels compile before timing.
        warmup_indices: list[int] = []
        for vp in ("desktop", "mobile"):
            for idx, item in enumerate(items):
                if item.get("viewport") == vp:
                    warmup_indices.append(idx)
                    break
        while len(warmup_indices) < warmup_n and len(warmup_indices) < len(items):
            warmup_indices.append(len(warmup_indices))
        warmup_indices = warmup_indices[:warmup_n]

        thinking_flag_applied = False
        prompt_tail_preview = ""
        warmup_previews: list[str] = []
        for w_idx, item_idx in enumerate(warmup_indices, start=1):
            w_texts, w_toks, w_gen_ms, w_e2e_ms, flag_used, tail = _run_batch(
                model,
                processor,
                [items[item_idx]],
                images_root,
                mode=mode,
                max_new_tokens=max_new_tokens,
                disable_thinking=disable_thinking,
            )
            thinking_flag_applied = thinking_flag_applied or flag_used
            if not prompt_tail_preview:
                prompt_tail_preview = tail
            preview = w_texts[0].replace("\n", " ")[:140]
            warmup_previews.append(preview)
            print(
                f"[{model_id}] warmup {w_idx}/{len(warmup_indices)} "
                f"({items[item_idx]['viewport']}): gen={w_gen_ms:.1f}ms e2e={w_e2e_ms:.1f}ms "
                f"toks={w_toks[0]} | tail={tail[-45:]!r} | out={preview!r}",
                flush=True,
            )

        thinking_disabled_in_prompt = bool(
            thinking_flag_applied
            and (
                load_meta["template_mentions_enable_thinking"]
                or "</think>" in prompt_tail_preview
            )
        )
        print(
            f"[{model_id}] thinking_disable_kwarg_accepted={thinking_flag_applied} "
            f"| thinking_disabled_in_template={thinking_disabled_in_prompt}",
            flush=True,
        )

        # Phase A: Honest single-request latency probe (batch_size=1, CUDA-synchronized).
        predictions_by_id: dict[str, dict[str, Any]] = {}
        if resume and partial_path.is_file():
            for raw_ln in partial_path.read_text(encoding="utf-8").splitlines():
                raw_ln = raw_ln.strip()
                if not raw_ln:
                    continue
                try:
                    rec = json.loads(raw_ln)
                    if isinstance(rec, dict) and "case_id" in rec:
                        predictions_by_id[str(rec["case_id"])] = rec
                except json.JSONDecodeError:
                    continue
            if predictions_by_id:
                print(
                    f"[{model_id}] Resumed {len(predictions_by_id)} partial predictions from {partial_path.name}",
                    flush=True,
                )

        probe_records: list[dict[str, Any]] = []
        out_dir.mkdir(parents=True, exist_ok=True)
        partial_fh = partial_path.open("a", encoding="utf-8")
        try:
            for p_num, idx in enumerate(probe_indices, start=1):
                item = items[idx]
                texts, toks, gen_ms, e2e_ms, _, _ = _run_batch(
                    model,
                    processor,
                    [item],
                    images_root,
                    mode=mode,
                    max_new_tokens=max_new_tokens,
                    disable_thinking=disable_thinking,
                )
                rec = {
                    "case_id": str(item["case_id"]),
                    "raw_text": texts[0],
                    "latency_ms": round(e2e_ms, 3),
                    "cost_usd": 0.0,
                    "model_id": model_id,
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
                        f"[{model_id}] probe {p_num}/{len(probe_indices)} | "
                        f"single-req e2e p50={percentile(cur_e2e, 50):.1f}ms p95={percentile(cur_e2e, 95):.1f}ms | "
                        f"gen p50={percentile(cur_gen, 50):.1f}ms p95={percentile(cur_gen, 95):.1f}ms",
                        flush=True,
                    )

            # Phase B: Fast batched inference across remaining cases (grouped by viewport).
            remaining_indices = [
                i
                for i in range(len(items))
                if i not in probe_index_set and str(items[i]["case_id"]) not in predictions_by_id
            ]
            desktop_rem = [i for i in remaining_indices if items[i].get("viewport") == "desktop"]
            mobile_rem = [i for i in remaining_indices if items[i].get("viewport") == "mobile"]
            other_rem = [
                i for i in remaining_indices if items[i].get("viewport") not in ("desktop", "mobile")
            ]

            batches: list[list[dict[str, Any]]] = []
            for group in (desktop_rem, mobile_rem, other_rem):
                for start in range(0, len(group), batch_size):
                    batches.append([items[i] for i in group[start : start + batch_size]])

            batched_fallbacks = 0
            batched_items_done = 0
            t_batch_loop_0 = time.perf_counter()

            for b_num, batch_items in enumerate(batches, start=1):
                batch_recs: list[dict[str, Any]] = []
                try:
                    texts, _, _, batch_e2e_ms, _, _ = _run_batch(
                        model,
                        processor,
                        batch_items,
                        images_root,
                        mode=mode,
                        max_new_tokens=max_new_tokens,
                        disable_thinking=disable_thinking,
                    )
                    per_item_ms = batch_e2e_ms / max(1, len(batch_items))
                    for item, raw_text in zip(batch_items, texts):
                        rec = {
                            "case_id": str(item["case_id"]),
                            "raw_text": raw_text,
                            "latency_ms": round(per_item_ms, 3),
                            "cost_usd": 0.0,
                            "model_id": model_id,
                            "error": None,
                        }
                        batch_recs.append(rec)
                except Exception as exc:  # noqa: BLE001
                    batched_fallbacks += 1
                    print(
                        f"[{model_id}] WARN batch {b_num}/{len(batches)} failed "
                        f"({type(exc).__name__}: {exc}); falling back to batch_size=1",
                        flush=True,
                    )
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    for item in batch_items:
                        try:
                            s_texts, _, _, s_e2e_ms, _, _ = _run_batch(
                                model,
                                processor,
                                [item],
                                images_root,
                                mode=mode,
                                max_new_tokens=max_new_tokens,
                                disable_thinking=disable_thinking,
                            )
                            rec = {
                                "case_id": str(item["case_id"]),
                                "raw_text": s_texts[0],
                                "latency_ms": round(s_e2e_ms, 3),
                                "cost_usd": 0.0,
                                "model_id": model_id,
                                "error": None,
                            }
                        except Exception as item_exc:  # noqa: BLE001
                            rec = {
                                "case_id": str(item["case_id"]),
                                "raw_text": "",
                                "latency_ms": 0.0,
                                "cost_usd": 0.0,
                                "model_id": model_id,
                                "error": f"{type(item_exc).__name__}: {item_exc}",
                            }
                        batch_recs.append(rec)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                for rec in batch_recs:
                    predictions_by_id[str(rec["case_id"])] = rec
                    partial_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

                batched_items_done += len(batch_items)
                if b_num % 10 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if b_num % 2 == 0 or b_num == len(batches):
                    partial_fh.flush()
                    elapsed_s = max(1e-6, time.perf_counter() - t_batch_loop_0)
                    rate = batched_items_done / elapsed_s
                    rem_items = len(remaining_indices) - batched_items_done
                    eta_s = rem_items / max(rate, 1e-6)
                    total_done = len(predictions_by_id)
                    print(
                        f"[{model_id}] done={total_done}/{len(items)} "
                        f"(batch {b_num}/{len(batches)}, vp={batch_items[0]['viewport']}) | "
                        f"{rate:.2f} items/s | eta={eta_s:.0f}s",
                        flush=True,
                    )
        finally:
            partial_fh.close()

        batch_loop_s = time.perf_counter() - t_batch_loop_0

        # Persist predictions in exact input manifest order.
        with preds_path.open("w", encoding="utf-8") as fh:
            for item in items:
                rec = predictions_by_id[str(item["case_id"])]
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if partial_path.is_file():
            partial_path.unlink()

        e2e_vals = [r["e2e_ms"] for r in probe_records]
        gen_vals = [r["generate_ms"] for r in probe_records]
        tok_vals = [r["gen_tokens"] for r in probe_records]
        desktop_e2e = [r["e2e_ms"] for r in probe_records if r["viewport"] == "desktop"]
        mobile_e2e = [r["e2e_ms"] for r in probe_records if r["viewport"] == "mobile"]
        total_wall_s = time.perf_counter() - t_model_start

        latency_summary: dict[str, Any] = {
            "model_id": model_id,
            "slug": slug,
            "mode": mode,
            "gpu_name": gpu_name,
            "total_cases": len(items),
            "batch_size": int(batch_size),
            "max_new_tokens": int(max_new_tokens),
            "max_pixels": max_pixels,
            "load_seconds": round(load_s, 2),
            "total_wall_seconds": round(total_wall_s, 2),
            "load_meta": load_meta,
            "thinking_disable_requested": disable_thinking,
            "thinking_disable_kwarg_accepted": thinking_flag_applied,
            "thinking_disabled_in_template": thinking_disabled_in_prompt,
            "prompt_tail_preview": prompt_tail_preview,
            "single_request_probe": {
                "n": len(probe_records),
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
                "batch_size": int(batch_size),
                "wall_seconds": round(batch_loop_s, 2),
                "items_per_sec": round(len(remaining_indices) / max(batch_loop_s, 1e-6), 3),
                "amortized_ms_per_item": round(
                    (batch_loop_s * 1000.0) / max(1, len(remaining_indices)), 2
                ),
                "fallback_batches": batched_fallbacks,
            },
            "warmup_output_previews": warmup_previews,
            "predictions_file": preds_path.name,
        }
        latency_path.write_text(
            json.dumps(latency_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"[{model_id}] COMPLETE in {total_wall_s:.1f}s | "
            f"Single-req ({gpu_name}, {dtype_name}) p50={latency_summary['single_request_probe']['p50_ms']}ms, "
            f"p95={latency_summary['single_request_probe']['p95_ms']}ms "
            f"(gen p50={latency_summary['single_request_probe']['generate_p50_ms']}ms, "
            f"p95={latency_summary['single_request_probe']['generate_p95_ms']}ms) | "
            f"saved {preds_path.name}",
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
            alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            print(f"[{model_id}] GPU memory released (allocated={alloc_mb:.1f} MB)", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Colab GPU zero-shot VLM baselines on inputs-only PixelCritic-Bench archive."
    )
    parser.add_argument(
        "--inputs-tar",
        type=Path,
        required=True,
        help="Path to strictly inputs-only tar.gz containing inputs_index.json and images/*.jpg",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="Qwen/Qwen3-VL-4B-Instruct,Qwen/Qwen3-VL-2B-Instruct,Qwen/Qwen3.5-4B",
        help="Comma-separated Hugging Face model IDs to evaluate sequentially",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for preds_<slug>.jsonl and latency_<slug>.json files",
    )
    parser.add_argument("--mode", choices=["FAST", "GROUNDED"], default="FAST")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--model-batch-sizes",
        type=str,
        default="",
        help="Optional comma-separated per-model batch size overrides (e.g. Qwen/Qwen3-VL-2B-Instruct=4,Qwen/Qwen3-VL-4B-Instruct=2)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--latency-probe-n", type=int, default=20)
    parser.add_argument("--warmup-n", type=int, default=2)
    parser.add_argument("--max-pixels", type=int, default=896 * 560)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--attn-impl", type=str, default="sdpa")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_ids:
        print("Error: --models must contain at least one Hugging Face model ID", file=sys.stderr)
        return 2

    if not args.inputs_tar.is_file():
        print(f"Error: inputs archive not found: {args.inputs_tar}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pixelcritic-inputs-") as tmp_dir:
        extract_root = Path(tmp_dir)
        with tarfile.open(args.inputs_tar, "r:gz") as tf:
            tf.extractall(extract_root)

        index_path = extract_root / "inputs_index.json"
        if not index_path.is_file():
            print("Error: inputs_index.json missing from archive", file=sys.stderr)
            return 2

        items = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(items, list) or not items:
            print("Error: inputs_index.json is empty or invalid", file=sys.stderr)
            return 2

        # Enforce strictly inputs-only invariant on the GPU VM.
        forbidden_keys = {
            "gt_output",
            "partition",
            "is_hard_negative",
            "taste_pair_id",
            "taste_rank_target",
        }
        for entry in items:
            leaked = forbidden_keys.intersection(entry.keys())
            if leaked:
                raise ValueError(f"Refusing to run on archive containing GT/label keys: {sorted(leaked)}")

        print(
            f"Loaded {len(items)} inputs-only cases from {args.inputs_tar.name} "
            f"| models={model_ids} | mode={args.mode} | batch_size={args.batch_size}",
            flush=True,
        )

        batch_size_overrides: dict[str, int] = {}
        for part in args.model_batch_sizes.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Invalid --model-batch-sizes entry {part!r}; expected MODEL=INT")
            k, v = part.split("=", 1)
            batch_size_overrides[k.strip()] = int(v.strip())

        all_summaries: list[dict[str, Any]] = []
        for model_id in model_ids:
            model_bs = batch_size_overrides.get(
                model_id,
                batch_size_overrides.get(model_slug(model_id), args.batch_size),
            )
            summary = evaluate_model(
                model_id=model_id,
                items=items,
                images_root=extract_root,
                out_dir=args.out_dir,
                mode=args.mode,
                batch_size=model_bs,
                max_new_tokens=args.max_new_tokens,
                latency_probe_n=args.latency_probe_n,
                warmup_n=args.warmup_n,
                max_pixels=args.max_pixels,
                dtype_name=args.dtype,
                attn_impl=args.attn_impl,
                resume=args.resume,
            )
            all_summaries.append(summary)

        manifest_out = args.out_dir / "colab_run_summary.json"
        manifest_out.write_text(
            json.dumps({"models": all_summaries}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nAll {len(all_summaries)} models complete. Summary: {manifest_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
