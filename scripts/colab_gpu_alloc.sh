#!/usr/bin/env bash
# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0
#
# Allocate a Paid Colab GPU session cleanly with fast fallback:
#   1. A100 --high-mem
#   2. H100 (standard; never pass --high-mem on H100)
#   3. L4 (24GB Ada native BF16)
# Usage: bash scripts/colab_gpu_alloc.sh <session-name> [preferred_order]
set -euo pipefail

SESSION="${1:?Usage: colab_gpu_alloc.sh <session-name>}"
export COLAB_CLI_ASSIGN_RETRIES="${COLAB_CLI_ASSIGN_RETRIES:-1}"

try_alloc() {
  local label="$1"
  shift
  echo "[colab_gpu_alloc] Trying ${label} for session '${SESSION}'..." >&2
  if colab new -s "${SESSION}" "$@"; then
    echo "${label}"
    return 0
  fi
  # Ensure no half-registered session lingers before trying next tier
  colab stop -s "${SESSION}" >/dev/null 2>&1 || true
  return 1
}

if try_alloc "A100_HM" --gpu A100 --high-mem; then
  exit 0
fi
if try_alloc "H100" --gpu H100; then
  exit 0
fi
if try_alloc "A100" --gpu A100; then
  exit 0
fi
if try_alloc "L4" --gpu L4; then
  exit 0
fi

echo "[colab_gpu_alloc] ERROR: Could not allocate A100_HM, H100, A100, or L4." >&2
exit 1
