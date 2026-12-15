# PixelCritic

**PixelCritic** is an open-source (`Apache-2.0`), **sub-second local browser-verified visual QA engine for coding agents & CI**, paired with an optional local `4B` Vision-Language SLM (`PixelCritic-4B`, `Qwen3.5-4B` SFT + Playwright RLVR) for subjective taste and visual ambiguity critique.

- **Deterministic-first (`< 150 ms` warm CPU, `0 MB` weights):** Real Playwright Chromium geometry, alpha-composited WCAG contrast, floating-overlay occlusion, broken-asset detection, sibling-aware surgical CSS auto-repair (`0` `!important` hacks, byte-for-byte verified diffs), anti-hack + collateral CTA-shrink guards, PR baseline regression diffing (`--baseline`), and repository source-file mapping (`--repo`).
- **Optional 4B VLM escalation (`--backend openai|ollama|hf`):** Local `llama.cpp` GGUF (`Q8_0` / `Q4_K_M`) filtered by strict live-DOM grounding (`grounding.py`) so hallucinated selectors, non-existent tags, and bogus CSS patches for 404 assets are rejected before verification.

## Live Sub-Second Before / After Results (CPU, Plain CSS, `0` `!important`)

| Unseen App (OOD Stress Test) | Defects Resolved | Remaining CSS | Non-CSS Asset Flags | Wall Time (End-to-End) |
| :--- | :---: | :---: | :---: | :---: |
| **Meridian Treasury** (Fintech Desktop — floating overlay + low contrast + clipped title) | **`6 / 6`** (`100%`) | `0` | `0` | **`658 ms`** |
| **Veloce Espresso** (Mobile Checkout — 4 tiny chips + horizontal overflow + contrast) | **`7 / 7`** (`100%`) | `0` | `0` | **`406 ms`** |
| **HyperNova AI** (AI-Slop SaaS + wrapped nav + 404 image) | **`16 / 16`** (`100%` CSS) | `0` | `1` (honest 404 flag) | **`607 ms`** |

![Meridian Treasury Before and After](docs/assets/example_fintech_desktop.png)

![Veloce Espresso Mobile Checkout Before and After](docs/assets/example_checkout_mobile.png)

![HyperNova AI Slop SaaS Before and After](docs/assets/example_slop_saas_desktop.png)

## Honest 500-Case Attribution: Deterministic Engine vs. Local 4B VLM (`PixelCritic-Bench v1.0`)

Following an external technical critique, we benchmarked the **blind deterministic engine alone (`0 MB` weights, CPU)** against our trained `PixelCritic-4B` models on all `500` frozen cases (`bench/v1/manifest.json`, family-disjoint templates; note that `PixelCritic-Bench v1.0` shares oracle/mutator conventions and should be read as a regression benchmark alongside real-web OOD stress tests):

| Engine / Model | Runtime / Size | Valid JSON | Defect F1 (Macro / Micro) | Clean Spec (`Hard Neg`) | Playwright Fix Pass@1 (`Full-Page`) | Real External Sites (`P2_ext`, `n=22`) | Anti-Hack | Taste Pairwise (`P3-only rho`) | Latency (`All p50` / `p95`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deterministic Engine (Default)** | **CPU Playwright (`0 MB`)** | **`100.0%`** | **`1.000 / 1.000`** | **`100.0%`** (`100%`) | **`88.5%`** (**`81.1%`**) | **`100.0%` (`100.0%`)** | `1.87%` | `100.0%` (`0.000`) | **`106 ms / 155 ms`** |
| **PixelCritic-4B v1.0 `Q8_0`** | A100 `llama.cpp` (`4.29 GiB`) | `96.6%` | `0.827 / 0.832` | `96.0%` (`100%`) | `83.7%` (`71.5%`) | `22.7%` (`4.5%`) | **`0.00%`** | **`100.0%`** (**`0.230`**) | `1,455 ms / 2,954 ms` |
| **PixelCritic-4B v1.0 `Q4_K_M`** | A100 `llama.cpp` (`2.62 GiB`) | `94.8%` | `0.798 / 0.807` | `96.0%` (`100%`) | `83.2%` (`69.1%`) | `22.7%` (`4.5%`) | `0.53%` | `96.0%` (`0.194`) | `1,319 ms / 2,621 ms` |
| `Qwen/Qwen3.5-4B` (Zero-Shot) | 4B FP16 | `91.4%` | `0.000 / 0.000` | `100.0%` (`100%`) | `0.0%` (`0.0%`) | `0.0%` (`0.0%`) | `0.00%` | `8.0%` (`—`) | `6,516 ms / 26,830 ms` |

**Takeaway:** The deterministic browser engine handles structural/accessibility bugs faster (`13.7x` faster than an A100 GPU, `~500x` faster than CPU VLM) and generalizes dramatically better to unseen real websites (`100%` vs `22.7%`), while the 4B VLM adds complementary root-cause fixes on `P1` (`375/375` union Fix@1) and non-constant clean-page aesthetic scoring (`P3-only rho = 0.230` vs `0.000`). Full progression & methodology live in [bench/v1/leaderboard.md](bench/v1/leaderboard.md).

## Why PixelCritic Works

1. **Sub-Second Browser Oracle & Verified Surgical Auto-Repair (`pixelcritic/oracle/`):**
   - **14-Class Defect & Anti-Slop Taxonomy (`pixelcritic/taxonomy.py`, `pixelcritic/schema.py`):** 10 structural/accessibility classes (`horizontal_overflow`, `text_clipping_truncation`, `element_overlap_collision`, `wcag_contrast_fail`, `touch_target_under_44px`, `nav_wrap_break`, `z_index_occlusion`, `broken_or_unmatted_image`, `baseline_grid_misalignment`, `viewport_cta_below_fold_or_cut`) + 4 craft/anti-slop classes.
   - **Sibling-Aware Auto-Repair (`auto_repair.py`):** Groups sibling components (`.size-chip`, `.kpi-delta`, `.slop-pill`) with live-DOM purity checks so primary CTAs are never shrunk, pairs light/dark contrast-safe colors on slop cleanup, restores occluding floating overlays into flow, and **strictly separates non-CSS asset errors** (e.g. 404 `<img src>`) instead of emitting bogus `object-fit` CSS.
   - **Byte-for-Byte Verified Diffs & Anti-Hack Guards (`verifier.py`, `anti_hack.py`):** Verifies plain CSS (`force_important=False` by default, so verified CSS == exported CSS == after screenshot) and blocks global wipeouts (`*, html, body, :root`), element hiding (`display:none`, `opacity<0.15`), off-screen banishment, cross-class regressions, and **collateral CTA/button shrink (>25%)**.
2. **Grounded `<= 2,048 B` DOM Pruner & Hallucination Filter (`pixelcritic/dom_pruner.py`, `pixelcritic/runtime/grounding.py`):**
   - Stamps deterministic `data-pc-id` handles, collapses identical sibling groups (`button.size-chip (x4)`), packs categories round-robin within `<= 2 KB`, and hard-rejects fabricated VLM selectors, non-existent tag claims (`h1` when `h1:0`), and CSS patches on missing 404 images.
3. **Coding-Agent & CI Workflow (`pixelcritic/runtime/baseline.py`, `pixelcritic/cli.py`, `pixelcritic/mcp_server.py`):**
   - **PR Baseline Diff (`--save-baseline` / `--baseline`):** Fails CI (`exit 2`) **only on NEW regressions introduced by a PR** (ignoring pre-existing tech debt on legacy pages and non-blocking subjective taste rules unless `--include-taste`).
   - **Source-File Mapping (`--repo`):** Maps defect and patch selectors directly to exact `file:line` snippets across `.css`, `.scss`, `.html`, `.tsx`, `.jsx`, `.vue`, and `.svelte`.

## Quickstart

### 1. Install CLI & Playwright

```bash
pip install -e ".[dev]"
playwright install chromium
```

### 2. Run a Sub-Second Local Audit, PR Baseline Diff, & Source Map

```bash
# Sub-second deterministic audit + byte-for-byte verified plain CSS + before/after PNGs
pixelcritic audit ./index.html --viewport both --verify-fix --annotate ./qa_report --repo .

# PR regression gate on any live app or legacy site (fail ONLY on new regressions)
pixelcritic audit http://localhost:3000 --viewport both --save-baseline .pixelcritic-baseline.json
pixelcritic audit http://localhost:3000 --viewport both --baseline .pixelcritic-baseline.json --repo .

# Optional: escalate to local PixelCritic-4B llama-server (with live-DOM grounding filter)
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

### 3. MCP Server (Claude Code / Cursor / Codex), Ollama & GitHub Action

```bash
# MCP Server for coding agents (5 tools: audit_url, audit_html, diff_baseline, verify_css_patch, prune_dom)
pixelcritic-mcp

# Ollama (optional local 4B VLM via integrations/ollama/Modelfile)
ollama create pixelcritic -f integrations/ollama/Modelfile
pixelcritic audit http://localhost:3000 --backend ollama --model pixelcritic --verify-fix

# Standalone <=2KB DOM pruner or live CSS patch verifier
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
