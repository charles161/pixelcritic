<!-- Copyright 2026 PixelCritic Contributors -->
<!-- Licensed under the Apache License, Version 2.0 -->

# PixelCritic-Bench v2

`PixelCritic-Bench v2` is a frozen, SHA-256 verified **paired buggy-vs-fixed revision benchmark** for autonomous browser UI fuzzing and regression-test generation.

Unlike screenshot-only static datasets, every buggy case ships an isolated, offline-clean `buggy.html` and `fixed.html` revision pair modeling concrete real-world browser failure classes alongside a clean negative control (`case06`) containing modern web layout and ARIA patterns that must produce **0 false alerts**.

## Frozen Cases (`manifest.json`)

| Case ID | Synthetic App | Failure Class | Expected Category / Visual / Signature | Min Depth | Clean Control? |
|---|---|---|---|---:|---|
| `case01_reduced_motion_canvas` | `wellness-canvas` | `'use strict'` undeclared variable inside `prefers-reduced-motion: reduce` canvas startup draw leaving hero canvas blank -> fixed with `const` declaration & painted canvas | `uncaught_js_exception` (`ReferenceError`) | `0` | No |
| `case02_missing_viewport_and_contrast` | `api-explorer` | Omitted `<meta name="viewport">` (980px mobile fallback overflow) + `2.03:1` white-on-mint badge -> fixed with viewport meta + dark accessible emerald (`7.68:1`) badge | `visual_regression` (`horizontal_overflow`, `wcag_contrast_fail`) | `1` | No |
| `case03_gallery_tab_focus_trap` | `design-gallery` | Modal search input hijacking `Tab`/`Shift+Tab` with `evt.preventDefault()` so keyboard users cannot reach filter pills or Close -> fixed natural focus cycling | `keyboard_focus_trap` | `1` | No |
| `case04_accessible_modal_deep_crash` | `billing-modal` | Depth-2 workflow inside an accessible, Escape-closable `<dialog>` where an inner button throws `TypeError: Cannot read properties of undefined` -> fixed with optional chaining | `uncaught_js_exception` (`TypeError`) | `2` | No |
| `case05_standalone_toggle_and_overflow` | `prefs-panel` | Standalone `<button aria-pressed="true">Mute Alerts</button>` with dead click handler + rigid nowrap container causing mobile horizontal overflow -> fixed toggle & responsive wrapping | `dead_click_no_effect`, `visual_regression` (`horizontal_overflow`) | `1` | No |
| `case06_clean_modern_patterns` | `modern-clean-portal` | Closed `<details>`, sticky topbar with scrollable content, `.sr-only` span, wrapped inline `<a>` siblings, open `<details class="dropdown">`, `align-items: end` header, and multi-option `aria-pressed` segmented control | `0` findings (`buggy.html == fixed.html`) | `0` | Yes |

## What the Evaluator Measures (`scripts/eval_bench_v2.py`)

1. **SHA-256 Manifest Integrity:** Every `buggy.html`, `fixed.html`, and canonical case list checksum is verified before running a browser.
2. **Root-Cause Discovery Recall:** Fraction of buggy cases (and individual defect clauses) where `fuzz_target` discovers the exact expected category, visual sub-category, and error signature at or above `min_depth`.
3. **Internal Replay Reproduction Rate:** Fraction of matched root-cause findings verified via independent fresh-context replay (`evidence_level == "reproduced"`).
4. **Live Paired Python Repro Reliability (`fail-on-buggy -> pass-on-fixed`):** Runs each exported `test_repro_*.py` against `buggy.html` (must exit non-zero with the expected error/category signature, never a timeout or import error), swaps the ephemeral `127.0.0.1` server to `fixed.html`, and re-runs the exact same `test_repro_*.py` (must exit `0`).
5. **Live Paired TypeScript Repro Reliability (`--run-ts`):** Optionally auto-detects `@playwright/test` via `PIXELCRITIC_PW_NODE_MODULES` or standard search paths and runs exported `.spec.ts` files against `buggy.html` (fail) and `fixed.html` (pass).
6. **Clean-Revision False Alerts:** Total findings reported on `case06_clean_modern_patterns` (target: `0`).
7. **Depth & Runtime Metrics:** `max_depth_reached`, `duration_ms`, and confirmed defects per minute.

## Usage

```bash
# Verify SHA-256 manifest integrity only
python3 scripts/eval_bench_v2.py --verify-only

# Run full benchmark and write JSON + Markdown scorecard
python3 scripts/eval_bench_v2.py --out-dir artifacts/bench_v2 --strict

# Run a subset of cases with optional live TypeScript repro execution
python3 scripts/eval_bench_v2.py \
  --cases case01_reduced_motion_canvas,case06_clean_modern_patterns \
  --out-dir artifacts/bench_v2_quick \
  --run-ts
```
