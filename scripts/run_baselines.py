#!/usr/bin/env python3
# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Reusable baseline evaluation runner for PixelCritic-Bench v1.0.

Supports:
- ``oracle``: Ground-truth upper-bound replay proving 100% harness + live Playwright integrity.
- ``hf``: Colab/GPU HuggingFace VLM runner (Qwen/Qwen3-VL-4B-Instruct, Qwen/Qwen3-VL-2B-Instruct, Qwen/Qwen3.5-4B).
- ``openai``: OpenAI-compatible vision endpoints (vLLM, Ollama, llama.cpp server).
- ``codex``: Local Codex CLI frontier baseline slice (never passes --ephemeral).
- ``replay``: Deterministic offline replay of saved JSONL predictions.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

from pixelcritic.bench.evaluate import (
    BenchCase,
    EvalSummary,
    evaluate_predictions,
    load_bench_manifest,
    render_leaderboard_markdown,
)
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.runtime.backends import (
    CallableBackend,
    CodexCLIBackend,
    HuggingFaceVLMBackend,
    InferenceBackend,
    InferenceRequest,
    InferenceResponse,
    OpenAICompatBackend,
    ReplayJSONLBackend,
    save_predictions_jsonl,
)
from pixelcritic.schema import AuditMode


def select_stratified_slice(cases: Sequence[BenchCase], n: int) -> list[BenchCase]:
    """Deterministically select a balanced stratified subset across P1, P2, P3 (std+hard), and P4 pairs."""
    if n <= 0 or n >= len(cases):
        return list(cases)

    p1 = [c for c in cases if c.partition == "P1"]
    p2 = [c for c in cases if c.partition == "P2"]
    p3_std = [c for c in cases if c.partition == "P3" and not c.is_hard_negative]
    p3_hard = [c for c in cases if c.partition == "P3" and c.is_hard_negative]
    p4_by_pair: dict[str, list[BenchCase]] = {}
    for c in cases:
        if c.partition == "P4":
            key = c.taste_pair_id or c.case_id
            p4_by_pair.setdefault(key, []).append(c)
    p4_pairs = [pair for _, pair in sorted(p4_by_pair.items()) if len(pair) == 2]

    def _even_pick(items: Sequence[Any], k: int) -> list[Any]:
        if k <= 0 or not items:
            return []
        if k >= len(items):
            return list(items)
        step = len(items) / k
        return [items[int(i * step)] for i in range(k)]

    # Allocate proportions: ~35% P1, ~20% P2, ~25% P3 (half std, half hard), ~20% P4 (even pairs)
    k_p4_pairs = max(1, min(len(p4_pairs), (n // 5) // 2))
    k_p4 = k_p4_pairs * 2
    k_p3 = max(2, min(len(p3_std) + len(p3_hard), round(n * 0.25)))
    k_p3_hard = min(len(p3_hard), max(1, k_p3 // 2))
    k_p3_std = min(len(p3_std), k_p3 - k_p3_hard)
    remaining = max(0, n - k_p4 - k_p3_hard - k_p3_std)
    k_p2 = min(len(p2), max(1, round(remaining * 0.4)))
    k_p1 = min(len(p1), max(0, remaining - k_p2))

    selected: list[BenchCase] = []
    # Spread P1 picks across distinct primary categories
    by_cat: dict[str, list[BenchCase]] = {}
    for c in p1:
        cat = c.gt_output.defects[0].category if c.gt_output.defects else "other"
        by_cat.setdefault(cat, []).append(c)
    cat_keys = sorted(by_cat)
    p1_picked: list[BenchCase] = []
    idx = 0
    while len(p1_picked) < k_p1 and cat_keys:
        cat = cat_keys[idx % len(cat_keys)]
        bucket = by_cat[cat]
        round_idx = idx // len(cat_keys)
        if round_idx < len(bucket):
            p1_picked.append(bucket[round_idx])
        idx += 1
        if idx > len(p1) + len(cat_keys) * 2:
            break

    selected.extend(p1_picked)
    selected.extend(_even_pick(p2, k_p2))
    selected.extend(_even_pick(p3_std, k_p3_std))
    selected.extend(_even_pick(p3_hard, k_p3_hard))
    for pair in _even_pick(p4_pairs, k_p4_pairs):
        selected.extend(pair)

    return selected[:n]


def run_inference_requests(
    cases: Sequence[BenchCase],
    backend: InferenceBackend,
    *,
    mode: AuditMode = "FAST",
    max_workers: int = 1,
    drop_dom: bool = False,
) -> list[InferenceResponse]:
    """Run ``backend.predict`` across ``cases`` sequentially or with bounded thread concurrency."""
    requests: list[InferenceRequest] = []
    for case in cases:
        image_bytes = Path(case.image_path).read_bytes()
        requests.append(
            InferenceRequest(
                case_id=case.case_id,
                viewport=case.viewport,
                image_bytes=image_bytes,
                dom_json=None if drop_dom else case.dom_json,
                mode=mode,
            )
        )

    if max_workers <= 1:
        return [backend.predict(req) for req in requests]

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(backend.predict, requests))


def build_backend(args: argparse.Namespace, cases: Sequence[BenchCase]) -> InferenceBackend:
    if args.backend == "oracle":
        case_map = {c.case_id: c.gt_output.model_dump_json() for c in cases}

        def _oracle_fn(req: InferenceRequest) -> tuple[str, float, float]:
            return (case_map[req.case_id], 1.0, 0.0)

        return CallableBackend(
            fn=_oracle_fn,
            model_id="Oracle Ground-Truth (Upper Bound)",
            runtime_label="Deterministic Reference",
            cost_per_1k_usd=0.0,
        )

    if args.backend == "hf":
        return HuggingFaceVLMBackend(
            model_id=args.model,
            runtime_label=args.runtime_label or "4B Local (HF BF16)",
            dtype=args.dtype,
            lora_adapter_path=args.lora_adapter,
            max_new_tokens=args.max_new_tokens,
        )

    if args.backend == "openai":
        if not args.base_url:
            raise ValueError("--base-url is required for --backend openai")
        return OpenAICompatBackend(
            model_id=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            runtime_label=args.runtime_label or "OpenAI-Compat",
            cost_per_1k_usd=args.cost_per_1k,
            use_json_schema=not args.no_json_schema,
            timeout_s=args.timeout_s,
        )

    if args.backend == "codex":
        return CodexCLIBackend(
            model_id=args.model,
            cli_model=args.cli_model or args.model,
            runtime_label=args.runtime_label or "Frontier CLI (Codex)",
            cost_per_1k_usd=args.cost_per_1k,
            timeout_s=args.timeout_s,
            use_output_schema=False,
        )

    if args.backend == "replay":
        if not args.predictions:
            raise ValueError("--predictions is required for --backend replay")
        return ReplayJSONLBackend(
            predictions_path=args.predictions,
            model_id=args.model or None,
            runtime_label=args.runtime_label or "Replay JSONL",
        )

    raise ValueError(f"Unsupported backend: {args.backend!r}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PixelCritic-Bench v1.0 baselines")
    parser.add_argument("--manifest", type=Path, default=Path("bench/v1/manifest.json"))
    parser.add_argument(
        "--backend",
        choices=["oracle", "hf", "openai", "codex", "replay"],
        required=True,
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--cli-model", type=str, default=None)
    parser.add_argument("--runtime-label", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--lora-adapter", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--cost-per-1k", type=float, default=0.0)
    parser.add_argument("--mode", choices=["FAST", "GROUNDED"], default="FAST")
    parser.add_argument("--slice-n", type=int, default=0, help="0 = full 500 cases; >0 = stratified slice")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent inference workers")
    parser.add_argument("--playwright-workers", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=90.0)
    parser.add_argument("--no-json-schema", action="store_true")
    parser.add_argument("--drop-dom", action="store_true", help="Vision-only ablation (omit <=2KB DOM)")
    parser.add_argument("--skip-playwright", action="store_true")
    parser.add_argument("--predictions", type=Path, default=None, help="Input JSONL for replay backend")
    parser.add_argument("--save-predictions", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    all_cases = load_bench_manifest(args.manifest, verify_hashes=True)
    cases = select_stratified_slice(all_cases, args.slice_n) if args.slice_n > 0 else all_cases

    backend = build_backend(args, cases)
    responses = run_inference_requests(
        cases,
        backend,
        mode=args.mode,
        max_workers=args.workers,
        drop_dom=args.drop_dom,
    )

    if args.save_predictions is not None:
        save_predictions_jsonl(args.save_predictions, responses)

    if args.skip_playwright:
        summary, _ = evaluate_predictions(
            cases,
            responses,
            mode=args.mode,
            model_id=backend.model_id,
            runtime_label=backend.runtime_label,
            verify_playwright=False,
        )
    else:
        with BrowserPool(num_workers=args.playwright_workers) as pool:
            summary, _ = evaluate_predictions(
                cases,
                responses,
                mode=args.mode,
                model_id=backend.model_id,
                runtime_label=backend.runtime_label,
                verify_playwright=True,
                pool=pool,
            )

    summary_dict = summary.to_dict()
    print(json.dumps(summary_dict, indent=2))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary_dict, indent=2) + "\n", encoding="utf-8")

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_leaderboard_markdown([summary]) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
