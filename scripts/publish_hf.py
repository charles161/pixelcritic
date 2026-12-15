#!/usr/bin/env python3
# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Publish PixelCritic-4B quantized GGUF release weights and model card to Hugging Face Hub."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODEL_CARD_TEMPLATE = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
tags:
  - vision-language
  - ui-qa
  - playwright
  - css-repair
  - gguf
  - llama-cpp
  - rlvr
library_name: gguf
---

# PixelCritic-4B (GGUF Release)

Optional local 4B Vision-Language SLM companion to **[PixelCritic](https://github.com/charles161/pixelcritic)** (an Apache-2.0 sub-second deterministic-first browser-verified visual QA engine for coding agents and CI).

Trained from `Qwen/Qwen3.5-4B` using a 3-stream live-Playwright-verified dataset (`54,804` samples), Stage-1 SFT + wild-bug polish, Stage-2 online **GSPO + DAPO RLVR** against headless Chromium rewards with anti-reward-hacking invariants, and exact parameter-space WARP-RL interpolation.

## Included Files

| File | Quant / Role | Size | `PixelCritic-Bench v1.0` Fix Pass@1 | Clean Spec (`Hard Neg`) | Anti-Hack | Taste Pairwise (`P4 rho`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `pixelcritic-4b-Q8_0.gguf` | Recommended 8-bit GGUF | `4.29 GiB` | `83.7%` (`71.5%` Full-Page) | `96.0%` (`100%`) | `0.00%` | `100.0%` (`0.852`) |
| `pixelcritic-4b-Q4_K_M.gguf` | Compact 4-bit GGUF | `2.62 GiB` | `83.2%` (`69.1%` Full-Page) | `96.0%` (`100%`) | `0.53%` | `96.0%` (`0.845`) |
| `mmproj-pixelcritic-4b-f16.gguf` | Vision projector (`f16`, required) | `0.63 GiB` | — | — | — | — |
| `SHA256SUMS.txt` | Cryptographic checksums | — | — | — | — | — |

## Honest Attribution Note

In our 500-case attribution ablation (`scripts/eval_deterministic_ablation.py`), PixelCritic's **deterministic Playwright engine alone (`0 MB` weights, `106 ms` CPU)** outperforms the standalone 4B VLM on structural/accessibility bugs (`88.5%` vs `83.7%` Fix Pass@1; `100%` vs `22.7%` across the 22 held-out external benchmark cases spanning 5 page families). Use PixelCritic's deterministic default for fast CI/PR checks, and attach these GGUF weights via `--backend openai` or `--backend ollama` when you want local visual ambiguity and aesthetic taste scoring (`P3-only rho = 0.230` vs deterministic `0.000`) behind live-DOM grounding (`pixelcritic/runtime/grounding.py`).

## Quickstart (`llama.cpp` + PixelCritic CLI)

```bash
llama-server \\
  -m pixelcritic-4b-Q8_0.gguf \\
  --mmproj mmproj-pixelcritic-4b-f16.gguf \\
  --host 127.0.0.1 --port 8080 -ngl 999 -c 4096 -fa on \\
  --reasoning-budget 0 --cache-reuse 256

pixelcritic audit http://localhost:3000 \\
  --backend openai \\
  --base-url http://127.0.0.1:8080/v1 \\
  --model pixelcritic-4b-Q8_0 \\
  --verify-fix
```

## License

Apache License 2.0.
"""

RELEASE_FILES = (
    "mmproj-pixelcritic-4b-f16.gguf",
    "pixelcritic-4b-Q4_K_M.gguf",
    "pixelcritic-4b-Q8_0.gguf",
    "SHA256SUMS.txt",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Upload PixelCritic-4B GGUF weights and model card to Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Hugging Face model repo ID (e.g. username/pixelcritic-4b-gguf)",
    )
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=Path("artifacts/releases/v1"),
        help="Directory containing verified GGUF files and SHA256SUMS.txt",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate README.md model card and verify files without uploading",
    )
    args = parser.parse_args(argv)

    release_dir = args.release_dir.resolve()
    missing = [f for f in RELEASE_FILES if not (release_dir / f).is_file()]
    if missing:
        sys.stderr.write(f"ERROR: Missing release files in {release_dir}: {missing}\n")
        return 2

    card_path = release_dir / "README.md"
    card_path.write_text(MODEL_CARD_TEMPLATE, encoding="utf-8")
    print(f"Wrote model card: {card_path} ({card_path.stat().st_size} bytes)")

    for fname in (*RELEASE_FILES, "README.md"):
        fpath = release_dir / fname
        print(f"  ready: {fname} ({fpath.stat().st_size / (1024**2):.1f} MiB)")

    if args.dry_run:
        print("Dry-run complete (no network upload performed).")
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    whoami = api.whoami()
    print(f"Authenticated on Hugging Face as: {whoami.get('name')}")
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=False)

    for fname in ("README.md", *RELEASE_FILES):
        fpath = release_dir / fname
        print(f"Uploading {fname} -> https://huggingface.co/{args.repo_id} ...")
        api.upload_file(
            path_or_fileobj=str(fpath),
            path_in_repo=fname,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload {fname}",
        )
    print(f"Published: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
