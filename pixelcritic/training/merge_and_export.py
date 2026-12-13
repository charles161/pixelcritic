# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Merge LoRA adapters into BF16 safetensors and export llama.cpp GGUF + mmproj artifacts."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pixelcritic.training.data_utils import load_vlm_model_and_processor

DEFAULT_GGUF_QUANTS: tuple[str, ...] = ("Q4_K_M", "Q8_0")


@dataclass(frozen=True)
class GGUFExportPlan:
    """Deterministic llama.cpp GGUF + mmproj export plan."""

    merged_dir: Path
    gguf_out_dir: Path
    convert_script: Path
    quantize_bin: Path | None
    f16_path: Path
    mmproj_path: Path
    quant_paths: dict[str, Path]
    commands: list[list[str]]


def resolve_llama_cpp_tools(
    llama_cpp_dir: str | Path | None = None,
    *,
    require_quantize: bool = True,
) -> tuple[Path, Path | None]:
    """Locate llama.cpp ``convert_hf_to_gguf.py`` and ``llama-quantize`` with clear error diagnostics."""
    candidate_dir: Path | None = None
    if llama_cpp_dir:
        candidate_dir = Path(llama_cpp_dir)
    elif os.environ.get("LLAMA_CPP_DIR"):
        candidate_dir = Path(os.environ["LLAMA_CPP_DIR"])

    convert_script: Path | None = None
    if candidate_dir is not None:
        script_path = candidate_dir / "convert_hf_to_gguf.py"
        if script_path.is_file():
            convert_script = script_path

    if convert_script is None:
        which_convert = shutil.which("convert_hf_to_gguf.py")
        if which_convert:
            convert_script = Path(which_convert)

    if convert_script is None:
        hint_dir = str(candidate_dir) if candidate_dir is not None else "<llama.cpp directory>"
        raise FileNotFoundError(
            f"Could not find 'convert_hf_to_gguf.py' in {hint_dir} or on PATH. "
            "Clone and build llama.cpp first:\n"
            "  git clone https://github.com/ggml-org/llama.cpp.git\n"
            "  cmake -B llama.cpp/build -S llama.cpp && cmake --build llama.cpp/build "
            "--target llama-quantize -j\n"
            "Then pass --llama-cpp-dir ./llama.cpp (or set LLAMA_CPP_DIR)."
        )

    quantize_bin: Path | None = None
    quant_candidates: list[Path] = []
    if candidate_dir is not None:
        quant_candidates.extend(
            [
                candidate_dir / "build" / "bin" / "llama-quantize",
                candidate_dir / "build" / "llama-quantize",
                candidate_dir / "llama-quantize",
            ]
        )
    for cand in quant_candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            quantize_bin = cand
            break

    if quantize_bin is None:
        which_q = shutil.which("llama-quantize")
        if which_q:
            quantize_bin = Path(which_q)

    if require_quantize and quantize_bin is None:
        raise FileNotFoundError(
            "Found 'convert_hf_to_gguf.py' but could not find executable 'llama-quantize'. "
            "Build it with:\n"
            "  cmake -B <llama.cpp>/build -S <llama.cpp> && "
            "cmake --build <llama.cpp>/build --target llama-quantize -j"
        )

    return convert_script, quantize_bin


def build_gguf_export_commands(
    merged_dir: str | Path,
    gguf_out_dir: str | Path,
    llama_cpp_dir: str | Path | None = None,
    *,
    quants: Sequence[str] = DEFAULT_GGUF_QUANTS,
    model_prefix: str = "pixelcritic",
    python_bin: str | None = None,
) -> GGUFExportPlan:
    """Validate llama.cpp tools and build exact main-model, mmproj, and quantization commands."""
    merged_path = Path(merged_dir)
    out_dir = Path(gguf_out_dir)
    norm_quants = [q.strip().upper() for q in quants if q and q.strip()]
    need_quant = any(q not in ("F16", "BF16") for q in norm_quants)

    convert_script, quantize_bin = resolve_llama_cpp_tools(
        llama_cpp_dir,
        require_quantize=need_quant,
    )

    py = python_bin or sys.executable
    f16_path = out_dir / f"{model_prefix}-f16.gguf"
    mmproj_path = out_dir / f"{model_prefix}-mmproj-f16.gguf"

    commands: list[list[str]] = [
        [
            py,
            str(convert_script),
            str(merged_path),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        [
            py,
            str(convert_script),
            str(merged_path),
            "--mmproj",
            "--outfile",
            str(mmproj_path),
            "--outtype",
            "f16",
        ],
    ]

    quant_paths: dict[str, Path] = {}
    for quant in norm_quants:
        if quant in ("F16", "BF16"):
            quant_paths[quant] = f16_path
            continue
        assert quantize_bin is not None
        q_path = out_dir / f"{model_prefix}-{quant.lower()}.gguf"
        quant_paths[quant] = q_path
        commands.append([str(quantize_bin), str(f16_path), str(q_path), quant])

    return GGUFExportPlan(
        merged_dir=merged_path,
        gguf_out_dir=out_dir,
        convert_script=convert_script,
        quantize_bin=quantize_bin,
        f16_path=f16_path,
        mmproj_path=mmproj_path,
        quant_paths=quant_paths,
        commands=commands,
    )


def merge_lora_to_bf16(
    base_model: str,
    lora_adapter: str | Path,
    out_bf16: str | Path,
    *,
    sft_adapter: str | Path | None = None,
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
) -> Path:
    """Merge one (or stacked SFT + RLVR) LoRA adapter into BF16 safetensors + processor."""
    try:
        from peft import PeftModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "merge_lora_to_bf16 requires 'peft'. Install with: pip install 'pixelcritic[train]'"
        ) from exc

    adapter_path = Path(lora_adapter)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_path}")
    if sft_adapter is not None and not Path(sft_adapter).is_dir():
        raise FileNotFoundError(f"SFT LoRA adapter directory not found: {sft_adapter}")

    out_dir = Path(out_bf16)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[merge] Loading base model {base_model} ({dtype})...", flush=True)
    model, processor = load_vlm_model_and_processor(
        base_model,
        dtype=dtype,
        attn_implementation="sdpa",
        trust_remote_code=trust_remote_code,
        device_map="cpu",
    )

    if sft_adapter is not None:
        print(f"[merge] Merging prerequisite Stage-1 SFT adapter: {sft_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(sft_adapter)).merge_and_unload()

    print(f"[merge] Merging LoRA adapter: {adapter_path}", flush=True)
    merged = PeftModel.from_pretrained(model, str(adapter_path)).merge_and_unload()

    print(f"[merge] Saving merged BF16 safetensors + processor -> {out_dir}", flush=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    processor.save_pretrained(out_dir)

    saved_files = sorted(
        (p.name, p.stat().st_size) for p in out_dir.iterdir() if p.is_file()
    )
    manifest = {
        "base_model": base_model,
        "sft_adapter": str(sft_adapter) if sft_adapter is not None else None,
        "lora_adapter": str(adapter_path),
        "dtype": dtype,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "files": [{"name": name, "bytes": size} for name, size in saved_files],
    }
    (out_dir / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[merge] Complete in {manifest['elapsed_s']:.1f}s -> {out_dir}", flush=True)
    return out_dir


def export_to_gguf(
    merged_dir: str | Path,
    gguf_out_dir: str | Path,
    llama_cpp_dir: str | Path | None = None,
    *,
    quants: Sequence[str] = DEFAULT_GGUF_QUANTS,
    model_prefix: str = "pixelcritic",
    dry_run: bool = False,
) -> GGUFExportPlan:
    """Convert merged HF safetensors to F16 GGUF + mmproj-f16.gguf and quantize via llama.cpp."""
    plan = build_gguf_export_commands(
        merged_dir=merged_dir,
        gguf_out_dir=gguf_out_dir,
        llama_cpp_dir=llama_cpp_dir,
        quants=quants,
        model_prefix=model_prefix,
    )
    if dry_run:
        for cmd in plan.commands:
            print("[export:dry-run]", " ".join(cmd), flush=True)
        return plan

    plan.gguf_out_dir.mkdir(parents=True, exist_ok=True)
    for cmd in plan.commands:
        print("[export] Running:", " ".join(cmd), flush=True)
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"llama.cpp export command failed (exit={result.returncode}): {' '.join(cmd)}"
            )

    summary = {
        "merged_dir": str(plan.merged_dir),
        "f16_gguf": str(plan.f16_path),
        "mmproj_gguf": str(plan.mmproj_path),
        "quants": {q: str(p) for q, p in plan.quant_paths.items()},
    }
    (plan.gguf_out_dir / "gguf_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return plan


def parse_quant_list(raw: str) -> list[str]:
    """Parse comma-separated quantization names (e.g. 'Q4_K_M,Q8_0')."""
    items = [tok.strip().upper() for tok in raw.split(",") if tok.strip()]
    if not items:
        raise ValueError("Expected at least one GGUF quantization target (e.g. 'Q4_K_M,Q8_0')")
    return items


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge PixelCritic LoRA weights into BF16 safetensors and export GGUF + mmproj."
    )
    parser.add_argument("--base-model", type=str, required=True, help="Base HF model ID or path")
    parser.add_argument(
        "--sft-adapter",
        type=str,
        default=None,
        help="Optional Stage-1 SFT LoRA adapter to merge prior to --lora-adapter",
    )
    parser.add_argument("--lora-adapter", type=str, default=None, help="LoRA adapter dir to merge")
    parser.add_argument(
        "--out-bf16",
        type=str,
        required=True,
        help="Output directory for merged BF16 safetensors + processor",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="Target merge precision (default: bfloat16)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom modeling code when loading base model",
    )
    parser.add_argument(
        "--export-gguf",
        nargs="?",
        const="",
        default=None,
        help="Export GGUF + mmproj; optionally pass target directory (default: <out-bf16>/gguf)",
    )
    parser.add_argument(
        "--gguf-quants",
        type=str,
        default="Q4_K_M,Q8_0",
        help="Comma-separated GGUF quantization types (default: Q4_K_M,Q8_0)",
    )
    parser.add_argument(
        "--model-prefix",
        type=str,
        default="pixelcritic",
        help="Output filename prefix for GGUF files (default: pixelcritic)",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=str,
        default=None,
        help="Path to llama.cpp checkout containing convert_hf_to_gguf.py and llama-quantize",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned GGUF export commands without executing them",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    merged_dir = Path(args.out_bf16)
    if args.lora_adapter:
        if args.dry_run:
            print(
                f"[merge:dry-run] Would merge {args.lora_adapter} into {args.base_model} -> {merged_dir}",
                flush=True,
            )
        else:
            merged_dir = merge_lora_to_bf16(
                base_model=args.base_model,
                lora_adapter=args.lora_adapter,
                out_bf16=merged_dir,
                sft_adapter=args.sft_adapter,
                dtype=args.dtype,
                trust_remote_code=args.trust_remote_code,
            )

    if args.export_gguf is not None:
        gguf_out = Path(args.export_gguf) if args.export_gguf else merged_dir / "gguf"
        quants = parse_quant_list(args.gguf_quants)
        export_to_gguf(
            merged_dir=merged_dir,
            gguf_out_dir=gguf_out,
            llama_cpp_dir=args.llama_cpp_dir,
            quants=quants,
            model_prefix=args.model_prefix,
            dry_run=args.dry_run,
        )

    return 0


__all__ = [
    "DEFAULT_GGUF_QUANTS",
    "GGUFExportPlan",
    "build_arg_parser",
    "build_gguf_export_commands",
    "export_to_gguf",
    "main",
    "merge_lora_to_bf16",
    "parse_quant_list",
    "resolve_llama_cpp_tools",
]

if __name__ == "__main__":
    raise SystemExit(main())
