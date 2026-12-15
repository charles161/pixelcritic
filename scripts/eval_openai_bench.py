#!/usr/bin/env python3
# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Evaluate any OpenAI-compatible VLM server (llama-server, Ollama, vLLM) on PixelCritic-Bench.

Reads strictly inputs-only benchmark archives (``inputs_index.json`` + JPEG screenshots,
zero ground-truth labels), runs:
1. Warmup requests (1 desktop + 1 mobile) to prime KV cache and GPU kernels.
2. Honest single-request (``concurrency=1``) latency probe across a deterministic
   viewport-balanced subset (default 20: 12 desktop, 8 mobile on v1.0).
3. Full evaluation across all remaining cases (optionally with concurrent HTTP workers
   matching ``llama-server --parallel N``), saving ``preds_*.jsonl`` and ``latency_*.json``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import tarfile
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pixelcritic.runtime.backends import (
    InferenceRequest,
    InferenceResponse,
    OpenAICompatBackend,
)
from pixelcritic.schema import AuditMode, build_gbnf_grammar
from scripts.colab_eval_adapter import FORBIDDEN_GT_KEYS, percentile, select_probe_indices


def _load_inputs_from_tar(inputs_tar: Path) -> tuple[Path, list[dict[str, Any]]]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="pc_oai_eval_"))
    with tarfile.open(inputs_tar, "r:*") as tf:
        tf.extractall(tmp_dir)
    index_path = tmp_dir / "inputs_index.json"
    if not index_path.is_file():
        matches = list(tmp_dir.rglob("inputs_index.json"))
        if not matches:
            raise FileNotFoundError(f"inputs_index.json not found inside {inputs_tar}")
        index_path = matches[0]
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    items = raw["cases"] if isinstance(raw, dict) and "cases" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"No cases found in {index_path}")
    for idx, item in enumerate(items):
        leaked = FORBIDDEN_GT_KEYS.intersection(item.keys())
        if leaked:
            raise ValueError(
                f"Inputs archive violated zero-GT policy at index {idx}: {sorted(leaked)}"
            )
    return index_path.parent, items


def _build_request(root: Path, item: dict[str, Any], mode: AuditMode) -> InferenceRequest:
    img_rel = (
        item.get("image_rel")
        or item.get("screenshot_relpath")
        or item.get("image_path")
        or item.get("screenshot_path")
    )
    if not img_rel:
        raise KeyError(f"Case {item.get('case_id')} missing screenshot path")
    img_path = root / str(img_rel)
    if not img_path.is_file():
        raise FileNotFoundError(f"Screenshot not found: {img_path}")
    return InferenceRequest(
        case_id=str(item["case_id"]),
        viewport=str(item["viewport"]),  # type: ignore[arg-type]
        image_bytes=img_path.read_bytes(),
        dom_json=item.get("dom_json"),
        mode=mode,
    )


def evaluate_server(
    *,
    backend: OpenAICompatBackend,
    inputs_tar: Path,
    out_preds: Path,
    out_latency: Path,
    mode: AuditMode = "FAST",
    latency_probe_n: int = 20,
    concurrency: int = 1,
    limit: int = 0,
    progress_every: int = 25,
) -> dict[str, Any]:
    """Run warmup + single-req latency probe + full eval against an OpenAI-compat backend."""
    root, items = _load_inputs_from_tar(inputs_tar)
    if limit > 0:
        items = items[:limit]

    # 1. Warmup (1 desktop + 1 mobile)
    warm_idxs: list[int] = []
    for vp in ("desktop", "mobile"):
        for idx, it in enumerate(items):
            if it.get("viewport") == vp:
                warm_idxs.append(idx)
                break
    for widx in warm_idxs:
        wreq = _build_request(root, items[widx], mode)
        wresp = backend.predict(wreq)
        print(
            f"[eval_oai] warmup {wreq.case_id} ({wreq.viewport}): "
            f"{wresp.latency_ms:.1f}ms err={wresp.error}",
            flush=True,
        )

    # 2. Honest single-request latency probe (concurrency=1)
    probe_idxs = select_probe_indices(items, latency_probe_n)
    probe_set = set(probe_idxs)
    results_by_idx: dict[int, InferenceResponse] = {}
    probe_latencies: list[float] = []
    probe_clean_latencies: list[float] = []
    probe_faulty_latencies: list[float] = []

    t_probe_0 = time.perf_counter()
    for pos, idx in enumerate(probe_idxs, start=1):
        req = _build_request(root, items[idx], mode)
        resp = backend.predict(req)
        results_by_idx[idx] = resp
        probe_latencies.append(resp.latency_ms)
        if '"verdict":"clean"' in resp.raw_text or '"verdict": "clean"' in resp.raw_text:
            probe_clean_latencies.append(resp.latency_ms)
        else:
            probe_faulty_latencies.append(resp.latency_ms)
        if pos % 5 == 0 or pos == len(probe_idxs):
            print(
                f"[eval_oai] probe {pos}/{len(probe_idxs)} last={resp.latency_ms:.1f}ms "
                f"p50={percentile(probe_latencies, 50):.1f}ms "
                f"p95={percentile(probe_latencies, 95):.1f}ms",
                flush=True,
            )
    probe_wall_s = time.perf_counter() - t_probe_0

    # 3. Remaining cases
    rem_idxs = [idx for idx in range(len(items)) if idx not in probe_set]
    t_rem_0 = time.perf_counter()
    done = len(probe_idxs)
    total = len(items)

    def _run_one(idx: int) -> tuple[int, InferenceResponse]:
        req = _build_request(root, items[idx], mode)
        return idx, backend.predict(req)

    if concurrency <= 1:
        for idx in rem_idxs:
            _, resp = _run_one(idx)
            results_by_idx[idx] = resp
            done += 1
            if done % progress_every == 0 or done == total:
                elapsed = time.perf_counter() - t_rem_0
                rate = (done - len(probe_idxs)) / max(elapsed, 1e-6)
                print(
                    f"[eval_oai] progress {done}/{total} ({rate:.2f} items/s) "
                    f"last={resp.latency_ms:.1f}ms err={resp.error}",
                    flush=True,
                )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = [ex.submit(_run_one, idx) for idx in rem_idxs]
            for fut in concurrent.futures.as_completed(futures):
                idx, resp = fut.result()
                results_by_idx[idx] = resp
                done += 1
                if done % progress_every == 0 or done == total:
                    elapsed = time.perf_counter() - t_rem_0
                    rate = (done - len(probe_idxs)) / max(elapsed, 1e-6)
                    print(
                        f"[eval_oai] progress {done}/{total} ({rate:.2f} items/s) "
                        f"last={resp.latency_ms:.1f}ms err={resp.error}",
                        flush=True,
                    )

    rem_wall_s = time.perf_counter() - t_rem_0

    ordered_responses = [results_by_idx[i] for i in range(len(items))]
    out_preds.parent.mkdir(parents=True, exist_ok=True)
    with out_preds.open("w", encoding="utf-8") as fh:
        for resp in ordered_responses:
            fh.write(json.dumps(resp.to_dict(), ensure_ascii=False) + "\n")

    all_latencies = [r.latency_ms for r in ordered_responses]
    errors = sum(1 for r in ordered_responses if r.error is not None)
    latency_summary: dict[str, Any] = {
        "model_id": backend.model_id,
        "runtime_label": backend.runtime_label,
        "mode": mode,
        "total_cases": len(ordered_responses),
        "errors": errors,
        "concurrency": concurrency,
        "probe_n": len(probe_latencies),
        "probe_wall_s": round(probe_wall_s, 3),
        "single_req_p50_ms": round(percentile(probe_latencies, 50), 2),
        "single_req_p95_ms": round(percentile(probe_latencies, 95), 2),
        "single_req_mean_ms": round(sum(probe_latencies) / max(len(probe_latencies), 1), 2),
        "single_req_clean_p50_ms": round(percentile(probe_clean_latencies, 50), 2),
        "single_req_faulty_p50_ms": round(percentile(probe_faulty_latencies, 50), 2),
        "all_cases_p50_ms": round(percentile(all_latencies, 50), 2),
        "all_cases_p95_ms": round(percentile(all_latencies, 95), 2),
        "rem_wall_s": round(rem_wall_s, 3),
        "throughput_items_per_s": round(
            len(ordered_responses) / max(probe_wall_s + rem_wall_s, 1e-6), 3
        ),
    }
    out_latency.parent.mkdir(parents=True, exist_ok=True)
    out_latency.write_text(json.dumps(latency_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[eval_oai] DONE -> {out_preds} | summary={json.dumps(latency_summary)}", flush=True)
    return latency_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate an OpenAI-compatible VLM server on PixelCritic-Bench inputs archive."
    )
    parser.add_argument("--base-url", type=str, required=True, help="Server /v1 URL")
    parser.add_argument("--model-id", type=str, default="pixelcritic-4b", help="Model ID label")
    parser.add_argument("--runtime-label", type=str, default="llama.cpp-Q4_K_M", help="Runtime label")
    parser.add_argument("--inputs-tar", type=Path, required=True, help="bench_inputs_only.tar.gz")
    parser.add_argument("--out-preds", type=Path, required=True, help="Output predictions JSONL")
    parser.add_argument("--out-latency", type=Path, required=True, help="Output latency JSON")
    parser.add_argument("--mode", type=str, default="FAST", choices=("FAST", "GROUNDED"))
    parser.add_argument("--max-tokens", type=int, default=640)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--latency-probe-n", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--use-json-object", action="store_true")
    parser.add_argument("--use-json-schema", action="store_true")
    parser.add_argument(
        "--use-gbnf-grammar",
        action="store_true",
        help="Send PixelCritic GBNF grammar via extra_body={'grammar': ...} (llama-server)",
    )
    parser.add_argument("--extra-body-json", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    extra_body: dict[str, Any] = {}
    if args.extra_body_json:
        extra_body.update(json.loads(args.extra_body_json))
    if args.use_gbnf_grammar:
        extra_body["grammar"] = build_gbnf_grammar()

    backend = OpenAICompatBackend(
        base_url=args.base_url,
        model_id=args.model_id,
        runtime_label=args.runtime_label,
        api_key_env=None,
        timeout_s=args.timeout_s,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        use_json_object=args.use_json_object,
        use_json_schema=args.use_json_schema,
        extra_body=extra_body or None,
    )
    evaluate_server(
        backend=backend,
        inputs_tar=args.inputs_tar,
        out_preds=args.out_preds,
        out_latency=args.out_latency,
        mode=args.mode,
        latency_probe_n=args.latency_probe_n,
        concurrency=args.concurrency,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
