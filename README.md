# PixelCritic

Open-source 3B-4B Vision-Language Small Language Model (SLM), benchmark, and closed-loop Playwright verification toolkit for sub-400ms local UI bug localization, anti-slop craft critique, and surgical CSS repair.

## Architecture & Phase 1 Status

Phase 1 delivers the complete deterministic core engine, contamination-free benchmark, and evaluation harness:

1. **Strict I/O Contract & 14-Class Taxonomy (`pixelcritic/schema.py`, `pixelcritic/taxonomy.py`)**
   - 10 structural & accessibility defect classes (`horizontal_overflow`, `text_clipping_truncation`, `element_overlap_collision`, `wcag_contrast_fail`, `touch_target_under_44px`, `nav_wrap_break`, `z_index_occlusion`, `broken_or_unmatted_image`, `baseline_grid_misalignment`, `viewport_cta_below_fold_or_cut`) plus 4 calibrated craft & anti-slop classes (`ai_slop_card_or_badge_confetti`, `typography_hierarchy_collapse`, `cramped_spacing_or_dead_void`, `material_or_palette_clash`).
   - Strict Pydantic v2 validation (`verdict` consistency, normalized `[x1, y1, x2, y2]` `0..1000` bounding boxes, safe selector-grounded CSS patches, `MODE=FAST` vs `MODE=GROUNDED` parsing) and llama.cpp GBNF grammar generation.
2. **Deterministic `<= 2,048 B` DOM Pruner (`pixelcritic/dom_pruner.py`)**
   - Extracts viewport telemetry, alpha-composited WCAG contrast, canonical unique CSS selectors, Tier 1 anomaly flags, and Tier 2 fold anchors while hard-capping serialized UTF-8 context at `<= 2,048` bytes (supporting `drop_flags=True` for 50% DOM-flag dropout).
3. **Playwright Oracle, Anti-Hack Verifier & GRPO Reward Server (`pixelcritic/oracle/`)**
   - 4-worker persistent Chromium pool (`browser_pool.py`) with strict offline route blocking (`1440x900 -> 896x560` desktop, `390x844 -> 392x840` mobile).
   - Deterministic 14-class oracle (`detector.py`), warm in-place `add_style_tag` CSS patch verifier (`verifier.py`, ~34ms median), non-negotiable anti-reward-hacking guards (`anti_hack.py`: vanishing, off-screen banishment, cross-class regression, and blank-canvas drops), and 5-component GRPO reward scorer (`reward_server.py`).
4. **14-Class Mutator Engine & Contamination Firewall (`pixelcritic/data_factory/`)**
   - All 14 fault & slop mutators with orthogonal 1-to-3 multi-fault composition, visible pixel MAE verification (`> 3.5`), and live Playwright round-trip verified inverse patches (`mutators.py`).
   - Pure-NumPy/PIL 64-bit DCT pHash (`Hamming <= 8`) + 128-permutation DOM-tag trigram MinHash (`Jaccard >= 0.70`) contamination firewall (`dedup_pack.py`).
5. **SHA-256 Frozen `PixelCritic-Bench v1.0` (`bench/v1/`, `pixelcritic/bench/`)**
   - Strictly disjoint template-family split lock (`bench/v1/split_lock.json`, `0` overlap between bench and train families).
   - 500 stratified gold cases (`P1`: 250 structural/a11y single+multi, `P2`: 125 wild real-world bugs, `P3`: 75 clean negatives incl. 25 hard negatives, `P4`: 50 matched taste/anti-slop calibration pairs), 100% live Playwright round-trip verified and SHA-256 locked (`bench/v1/manifest.json`, `bench/v1/fingerprints.json`).

## Quickstart

```bash
# Editable install (core + dev)
pip install -e ".[dev]"
playwright install chromium

# Run full unit + live Playwright test suite and repository hygiene check
pytest -q
python3 scripts/hygiene_check.py

# Validate PixelCritic-Bench v1.0 end-to-end with Oracle reference replay
python3 scripts/run_baselines.py --backend oracle --manifest bench/v1/manifest.json

# Run zero-shot GPU baselines (e.g., on Colab A100 with pixelcritic[train])
python3 scripts/run_baselines.py --backend hf --model Qwen/Qwen3-VL-4B-Instruct \
  --save-predictions artifacts/preds_qwen3_vl_4b.jsonl \
  --out-json artifacts/eval_qwen3_vl_4b.json \
  --out-md bench/v1/leaderboard.md
```

See [bench/v1/leaderboard.md](bench/v1/leaderboard.md) for current Phase 1 baseline results and upcoming Phase 3/4 SFT + GRPO targets.

## License

Licensed under the [Apache License 2.0](LICENSE).
