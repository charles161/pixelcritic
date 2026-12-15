# PixelCritic

**PixelCritic-4B** is an open-source (`Apache-2.0`) 4B Vision-Language Small Language Model (SLM), contamination-free benchmark (`PixelCritic-Bench v1.0`), and closed-loop Playwright verification toolkit for **local UI bug localization, anti-slop visual craft critique, and browser-verified surgical CSS repair**.

Built on `Qwen/Qwen3.5-4B` via a 3-stream live-Playwright-verified dataset (`54,804` samples), Stage-1 SFT + unseen wild-bug polish, and Stage-2 online **GSPO + DAPO RLVR** directly against headless Chromium execution rewards with non-negotiable anti-reward-hacking guards.

## Verified `PixelCritic-Bench v1.0` Results (500 Frozen Cases, Live Chromium Verification)

| Model | Runtime / Size | Valid Strict JSON (`Syntax`) | Defect F1 (Macro / Micro) | BBox mAP@0.5 (`mIoU`) | Clean Spec (`Hard Neg`) | Playwright Fix Pass@1 (`Full-Page`) | Anti-Hack | Taste Pairwise (`P4 rho`) | Latency (`Clean p50` / `All p50`) | Cost / 1k |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-VL-4B-Instruct` (Zero-Shot) | 4B FP16 | `100.0%` (`100%`) | `0.000 / 0.000` | `0.000` (`0.000`) | `100.0%` (`100%`) | `0.0%` (`0.0%`) | `0.00%` | `24.0%` (`—`) | `4.65 s / —` | `$0.00` |
| `Qwen/Qwen3.5-4B` (Zero-Shot) | 4B FP16 | `91.4%` (`91.4%`) | `0.000 / 0.000` | `0.000` (`0.000`) | `100.0%` (`100%`) | `0.0%` (`0.0%`) | `0.00%` | `8.0%` (`—`) | `6.52 s / —` | `$0.00` |
| **PixelCritic-4B SFT (Stage-1)** | 4B BF16 (`LoRA Soup`) | `95.6%` (`100%`) | `0.813 / 0.817` | `0.699` (`0.984`) | `96.0%` (`100%`) | `80.3%` (`69.3%`) | `0.00%` | `96.0%` (`0.794`) | `2.75 s / 10.02 s` | `$0.00` |
| **PixelCritic-4B v1.0 BF16 (SFT+RLVR)** | 4B BF16 (`WARP-RL`) | **`97.0%`** (`100%`) | **`0.834 / 0.835`** | **`0.722`** (`0.983`) | **`96.0%`** (`100%`) | `82.9%` (**`71.5%`**) | **`0.00%`** | **`100.0%`** (`0.797`) | `2.39 s / 11.79 s` | `$0.00` |
| **PixelCritic-4B v1.0 `Q8_0` (Recommended)** | `llama.cpp` (`4.29 GiB`) | `96.6%` (`100%`) | `0.827 / 0.832` | `0.713` (`0.982`) | **`96.0%`** (`100%`) | **`83.7%`** (**`71.5%`**) | **`0.00%`** | **`100.0%`** (**`0.852`**) | `682 ms / 1,455 ms` | **`$0.00`** |
| **PixelCritic-4B v1.0 `Q4_K_M` (Compact)** | `llama.cpp` (`2.62 GiB`) | `94.8%` (`100%`) | `0.798 / 0.807` | `0.674` (`0.988`) | **`96.0%`** (`100%`) | **`83.2%`** (`69.1%`) | `0.53%` | `96.0%` (`0.845`) | **`668 ms / 1,319 ms`** | **`$0.00`** |

> Full benchmark methodology, per-class F1 breakdown (`11/14` classes at `0.827–0.986` F1), zero-shot failure analysis, and reproduction commands live in [bench/v1/leaderboard.md](bench/v1/leaderboard.md).

## Why PixelCritic Works

1. **14-Class Defect & Anti-Slop Taxonomy (`pixelcritic/taxonomy.py`, `pixelcritic/schema.py`):**
   - **10 Structural & Accessibility classes:** `horizontal_overflow`, `text_clipping_truncation`, `element_overlap_collision`, `wcag_contrast_fail`, `touch_target_under_44px`, `nav_wrap_break`, `z_index_occlusion`, `broken_or_unmatted_image`, `baseline_grid_misalignment`, `viewport_cta_below_fold_or_cut`.
   - **4 Calibrated Craft & Anti-Slop classes:** `ai_slop_card_or_badge_confetti`, `typography_hierarchy_collapse`, `cramped_spacing_or_dead_void`, `material_or_palette_clash`.
   - Strict Pydantic v2 JSON contract (`[x1, y1, x2, y2]` `0..1000` boxes, selector-grounded CSS patches, `MODE=FAST` and `MODE=GROUNDED`) plus `llama.cpp` GBNF grammar generation.
2. **Deterministic `<= 2,048 B` DOM Pruner (`pixelcritic/dom_pruner.py`):**
   - Extracts viewport geometry, alpha-composited WCAG contrast, canonical CSS selectors, anomaly flags, and fold anchors while hard-capping UTF-8 payload size at `<= 2 KB`.
3. **Closed-Loop Playwright Oracle & Anti-Hack Verifier (`pixelcritic/oracle/`):**
   - Persistent Chromium pool (`browser_pool.py`) with offline route blocking (`1440x900` desktop, `390x844` mobile) and `~34 ms` warm in-place `add_style_tag` CSS patch verification (`verifier.py`).
   - Hard anti-reward-hacking guards (`anti_hack.py`) reject global wipeouts (`*, html, body, :root`), element hiding (`display:none`, `visibility:hidden`, `opacity<0.15`), off-screen banishment, cross-class regressions, and blank-canvas drops.
4. **Zero-Contamination `PixelCritic-Bench v1.0` (`bench/v1/`):**
   - 500 SHA-256 frozen cases (`P1`: 250 structural/a11y, `P2`: 125 wild real-world bugs, `P3`: 75 clean incl. 25 hard negatives, `P4`: 50 matched craft-vs-slop pairs) locked with disjoint template families (`split_lock.json`) and 64-bit DCT pHash + 128-perm DOM MinHash firewall (`dedup_pack.py`).

## Quickstart

### 1. Install CLI & Playwright

```bash
pip install -e ".[dev]"
playwright install chromium
```

### 2. Run a Local Visual Audit with Live CSS Verification & Annotated Proofs

```bash
# Zero-GPU deterministic oracle audit (great for CI)
pixelcritic audit ./index.html --viewport both --verify-fix --annotate ./qa_report

# Against a local PixelCritic-4B llama-server (Q8_0 or Q4_K_M)
llama-server \
  -m pixelcritic-4b-Q8_0.gguf \
  --mmproj mmproj-pixelcritic-4b-f16.gguf \
  --host 127.0.0.1 --port 8080 -ngl 999 -c 4096 -fa on \
  --reasoning-budget 0 --cache-reuse 256

pixelcritic audit http://localhost:3000 \
  --backend openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model pixelcritic-4b-Q8_0 \
  --viewport both \
  --verify-fix \
  --annotate ./qa_report \
  --fail-on broken
```

### 3. Ollama, MCP Server & GitHub Action

```bash
# Ollama (using integrations/ollama/Modelfile)
ollama create pixelcritic -f integrations/ollama/Modelfile
pixelcritic audit http://localhost:3000 --backend ollama --model pixelcritic --verify-fix

# MCP Server for coding agents (4 tools: audit_url, audit_html, verify_css_patch, prune_dom)
pixelcritic-mcp

# Extract <=2KB pruned DOM summary or verify an existing CSS patch JSON
pixelcritic prune ./index.html --viewport mobile
pixelcritic verify ./index.html --css-json ./patch.json --viewport desktop
```

Drop-in PR visual QA gate: see [integrations/github-action/action.yml](integrations/github-action/action.yml).

## Training & Reproducibility

```bash
# Full test suite (unit + live Chromium oracle + data factory + training + CLI/MCP)
pytest -q
python3 scripts/hygiene_check.py

# Stage-1 SFT (Qwen3.5-4B BF16 LoRA r=32)
python3 -m pixelcritic.training.train_sft --config configs/sft_qwen35_4b.yaml --data-dir ./sft_shards --output-dir ./out_sft

# Stage-2 Online Playwright GSPO+DAPO RLVR
python3 -m pixelcritic.training.train_grpo --config configs/grpo_qwen35_4b.yaml \
  --sft-adapter ./out_sft/final_adapter --merge-sft-before-rl \
  --data-dir ./grpo_prompts.parquet --output-dir ./out_grpo

# Merge LoRA into BF16 and export llama.cpp GGUF + mmproj
python3 -m pixelcritic.training.merge_and_export \
  --base-model Qwen/Qwen3.5-4B --sft-adapter ./out_sft/final_adapter \
  --lora-adapter ./out_grpo/final_adapter --out-bf16 ./pixelcritic-4b-bf16 \
  --export-gguf ./gguf_out --gguf-quants Q4_K_M,Q8_0 --llama-cpp-dir ./llama.cpp
```

## License

Licensed under the [Apache License 2.0](LICENSE).
