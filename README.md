# PixelCritic (v2.2 Beta)

**Turn browser failures into reproducible Playwright tests.**  
Local Playwright visual & behavioral QA (`pixelcritic audit` + `pixelcritic fuzz`), multi-step stateful UI exploration with read-only HTTP mutation guards across localhost and external hosts, baseline-aware CI, reviewed CSS repair suggestions, and a zero-dependency MCP server for coding agents. **No GPU required.**

- **Stateful Browser Fuzzer & Repro Generator (`pixelcritic fuzz <url>`):** Seeded multi-step BFS crawler (`--seed 42`, `--max-depth 3`, `--storage-state auth.json`) across modern web apps (React, Next.js, Vue, Svelte, Shadow DOM, plain HTML) with **read-only defaults enforced across both localhost and external targets** (blocks HTTP `POST`/`PUT`/`PATCH`/`DELETE` across same- and cross-origin requests unless `--allow-mutations` is explicitly passed, and refuses unattended mutating mode on non-localhost hosts without `--allow-external-host`). Explores open modals before keyboard-dismissal probing, stresses interactive states, typed input boundaries, dirty-data/RTL layout, viewports/dark-mode/200% zoom, API/network chaos (`[]`/`500`), and keyboard focus traps; groups repeated dynamic-ID alerts into component families; verifies traces in a fresh Chromium context (`observed` vs `reproduced`); and exports standalone runnable **Python + TypeScript Playwright regression tests** plus an offline HTML report (`report.html`).
- **Deterministic-first Visual Audit (`~106 ms` p50 on CPU benchmarks, `0 MB` weights):** Real Playwright Chromium geometry, alpha-composited WCAG contrast, floating-overlay occlusion, missing-asset detection, sibling-aware surgical CSS repair suggestions (plain CSS by default, escalating to `!important` only when inline styles block cascade, with byte-for-byte verified diffs and media-scoped multi-viewport output), collateral CTA-shrink guards, baseline-aware PR regression diffing (`--baseline`), and candidate source-file locations (`--repo`).
- **Optional 4B VLM escalation (`--backend openai|ollama|hf`):** Local `llama.cpp` GGUF (`PixelCritic-4B`, `Q8_0` / `Q4_K_M`) filtered by live-DOM grounding (`grounding.py`) so hallucinated selectors, non-existent tags, and bogus CSS patches for 404 assets are rejected before verification.

## Stateful Browser Fuzzing (`pixelcritic fuzz`) — Paired Buggy/Fixed & Real-World Verification

Point `pixelcritic fuzz` at a local dev/staging URL (or pass `--storage-state auth.json` for authenticated flows) with zero test files written:

```bash
pixelcritic fuzz http://localhost:3000 \
  --seed 42 \
  --max-depth 3 \
  --viewports desktop,mobile \
  --vectors all \
  --out ./fuzz_report \
  --repo . \
  --fail-on critical
```

### Paired Buggy-vs-Fixed Verification (`PixelCritic-Bench v2`, `scripts/eval_bench_v2.py --run-ts --strict`)

To measure real end-to-end usefulness (not just synthetic unit assertions), `bench/v2/` freezes **6 SHA-256-locked paired `buggy.html` / `fixed.html` revisions** modeled on real browser failure classes and executes **both exported Python AND TypeScript Playwright tests live** against both revisions:

| Benchmark Metric (`PixelCritic-Bench v2.0`, `seed=42`) | Result | Detail |
| :--- | :---: | :--- |
| **Root-Cause Discovery Recall** | **`100.0%`** | `5 / 5` buggy apps (`7 / 7` defect clauses, incl. depth-2 modal crash) |
| **Internal Replay Reproduction Rate** | **`100.0%`** | `7 / 7` matched clauses (`evidence_level == "reproduced"`) |
| **Live Python Repro Paired (`Fail on Buggy -> Pass on Fixed`)** | **`100.0%`** | `7 / 7` (exact failure-signature verified on buggy, exit `0` on fixed) |
| **Live TypeScript Repro Paired (`Fail on Buggy -> Pass on Fixed`)** | **`100.0%`** | `7 / 7` executed via `@playwright/test` (`Fail -> Pass`) |
| **Clean-Revision False Alerts (`case06_clean_modern_patterns`)** | **`0`** | `0` alerts across closed `<details>`, sticky topbar scroll, `.sr-only`, inline `<a>`, dropdowns, `align-items: end`, and segmented controls |

### Real-World Open-Source Audits (Independent Agentic Double-Checks)

We also ran `pixelcritic fuzz` (`seed=42`, `desktop` + `mobile`, `35s` budget) on **4 popular open-source GitHub repositories**, executed top auto-generated Python repros live, and independently inspected screenshots & upstream `file:line` source:

| Open-Source Target | Stack | Selected Repros Run | Verified Findings & Honest Scope Notes |
| :--- | :--- | :---: | :--- |
| **`swagger-api/swagger-ui`** (`v5.36.0`) | React + SCSS | `5 / 5` (`100%`) | Confirmed real: official `dist/index.html` omits `<meta name="viewport">` (`980px` mobile fallback, `0.398x` shrink); `POST` (`2.03:1`), `GET` (`2.31:1`), and Authorize modal `select all` (`3.30:1`) WCAG AA contrast failures (`src/style/_variables.scss:48-49`, `oauth2.jsx:237`) |
| **`tastejs/todomvc`** (`React 19.2.5`) | React 19 SPA | `5 / 5` (`100%`) | Depth-2 BFS adds a todo to unlock hidden footer/item states: confirmed `25px` mobile filter touch targets (`footer.jsx:18-28`, usability policy) & hover `×` destroy text collision (`item.jsx:43-51`, observed without hover replay); top-5 sample also included `2` stress edge cases (`200%` zoom, RTL) and `2` contrast findings after following the sidebar link to sibling `typescript-react` |
| **`StartBootstrap/sb-admin-2`** | Bootstrap + jQuery | `5 / 5` (`100%`) | Pre-fix run hit `5/5` mobile flyout overlap FPs (now fixed); post-fix top-5 surfaced real broken remote avatar in Messages dropdown, `1.94:1` pale sidebar header (`#b7b9cc` on `#fff`, `_sidebar.scss:65`), `3.56:1` DataTable labels, and `31px` mobile inputs |
| **`picocss/examples`** (`v2-html`) | Semantic HTML + CSS | `4 / 4` (`100%`) | Pre-fix run had `4` open-dropdown FPs (now fixed); post-fix output narrowed to `4` mobile touch-target findings (`36px` dropdown items `v2-html/index.html:30-32`, `24px` checkbox/radio/switch under our configurable 44px mobile touch-target policy) |
| **Live Read-Only Check: `news.ycombinator.com`** | Production (`safe_mode=True`) | `0` HTTP mutations | Initial mobile load (`set_viewport` + `goto`) collapsed `4` repeated `span.sitebit` dynamic-ID instances into `1` grouped component family (`td > span.titleline > span.sitebit`, `4-to-1` grouping, `budget_reached` after 1 action) |

> **Honest Scope & Precision Notes:** Real-world testing exposed browser-oracle false positives (Chromium 131+ closed `<details>` `content-visibility: hidden` phantom rects, sticky topbar scroll occlusion, `.sr-only` `1x1` spans, wrapped inline `<a>` union-box overlap, open dropdown/flyout popovers, and standalone vs grouped `aria-pressed="true"` toggles). Each fix is tested with **paired negative-control (clean) AND positive-control (broken) recall fixtures** in `tests/test_v22_real_world_fp_regressions.py`. Generated tests on complex SPAs remain advisory beta artifacts meant for developer review before becoming mandatory merge gates.

![PixelCritic Real-World Open-Source Audit Proof](docs/assets/example_oss_real_world_proof.png)

### Controlled 5-App Multi-Stack Benchmark (`scripts/fuzz_benchmark.py --strict`, `seed=42`)

Executed with explicit `safe_mode=False, allow_mutations=True` against our disposable in-memory localhost fixture server (`tests/fixtures/fuzzer_apps.py`):
- **4 / 4 buggy apps reproduced** across SPA Dashboard, E-Commerce Checkout, Search/XSS, and open Shadow DOM (`46` grouped findings).
- **0 false positives** across all 6 vectors and 3 viewports (`desktop`, `mobile`, `se`) on the clean accessible reference app (`/clean`).
- **Deterministic repeated runs (`Run 1 == Run 2`):** identical SHA-1 finding fingerprints on repeated `seed=42` runs with runnable `test_repro_*.py` and `repro_*.spec.ts` exports.

![PixelCritic Fuzz Benchmark Verification Contact Sheet](docs/assets/example_fuzz_proof_sheet.png)

## Live Before / After Examples (CPU, Reviewed Plain CSS Suggestions)

> **Beta Scope Note:** PixelCritic's browser-tested CSS suggestions are designed for **developer review**, not blind autonomous merges. Deterministic clearance can still leave layout aesthetics or nested horizontal scroll containers that benefit from a human-authored responsive grid (for example, the scrollable spec strip on Veloce Espresso below).

| Unseen App (OOD Demo) | Defects Resolved | Remaining CSS | Non-CSS Asset Flags | Wall Time (End-to-End) |
| :--- | :---: | :---: | :---: | :---: |
| **Meridian Treasury** (Fintech Desktop — floating overlay + low contrast + clipped title) | **`6 / 6`** (`100%`) | `0` | `0` | **`658 ms`** |
| **Veloce Espresso** (Mobile Checkout — 4 tiny chips + horizontal overflow + contrast) | **`7 / 7`** (`100%`) | `0` | `0` | **`406 ms`** |
| **HyperNova AI** (AI-Slop SaaS + wrapped nav + 404 image; preserves all 6 badge labels) | **`16 / 16`** (`100%` CSS) | `0` | `1` (honest 404 flag) | **`607 ms`** |

![Meridian Treasury Before and After](docs/assets/example_fintech_desktop.png)

![Veloce Espresso Mobile Checkout Before and After](docs/assets/example_checkout_mobile.png)

![HyperNova AI Slop SaaS Before and After](docs/assets/example_slop_saas_desktop.png)

## Honest 500-Case Attribution: Deterministic Engine vs. Local 4B VLM (`PixelCritic-Bench v1.0`)

Following an external technical audit, we benchmarked the **blind deterministic engine alone (`0 MB` weights, CPU)** against our trained `PixelCritic-4B` models on all `500` frozen cases (`bench/v1/manifest.json`, family-disjoint templates). Note two important caveats:
1. `PixelCritic-Bench v1.0` shares oracle/mutator conventions, so the deterministic engine's `1.000 F1` reflects oracle-vs-oracle reference alignment rather than independent human ground truth.
2. The `P2_ext` slice (`n = 22` cases) comes from `5` held-out external page families (`split_lock.json`), not 22 independent production sites; treat `PixelCritic-Bench v1.0` as an in-taxonomy regression suite alongside independent real-web testing.

| Engine / Model | Runtime / Size | Valid JSON | Defect F1 (Macro / Micro) | Clean Spec (`Hard Neg`) | Playwright Fix Pass@1 (`Full-Page`) | Held-Out External Slice (`P2_ext`, `n=22`) | Anti-Hack | Taste Pairwise (`P3-only rho`) | Latency (`All p50` / `p95`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deterministic Engine (Legacy Ablation)** | **CPU Playwright (`0 MB`)** | **`100.0%`** | `1.000* / 1.000*` | **`100.0%`** (`100%`) | **`88.5%`** (**`81.1%`**) | **`100.0%` (`100.0%`)** | `1.87%` | `100.0%` (`0.000`) | **`106 ms / 155 ms`** |
| **PixelCritic-4B v1.0 `Q8_0`** | A100 `llama.cpp` (`4.29 GiB`) | `96.6%` | `0.827 / 0.832` | `96.0%` (`100%`) | `83.7%` (`71.5%`) | `22.7%` (`4.5%`) | **`0.00%`** | **`100.0%`** (**`0.230`**) | `1,455 ms / 2,954 ms` |
| **PixelCritic-4B v1.0 `Q4_K_M`** | A100 `llama.cpp` (`2.62 GiB`) | `94.8%` | `0.798 / 0.807` | `96.0%` (`100%`) | `83.2%` (`69.1%`) | `22.7%` (`4.5%`) | `0.53%` | `96.0%` (`0.194`) | `1,319 ms / 2,621 ms` |
| `Qwen/Qwen3.5-4B` (Zero-Shot) | 4B FP16 | `91.4%` | `0.000 / 0.000` | `100.0%` (`100%`) | `0.0%` (`0.0%`) | `0.0%` (`0.0%`) | `0.00%` | `8.0%` (`—`) | `6,516 ms / 26,830 ms` |

*\*Oracle-vs-oracle reference alignment on benchmark labels.* **Takeaway:** Deterministic browser auditing handles structural/accessibility regressions much faster (`13.7x` faster than an A100 GPU, `~500x` faster than CPU VLM) and transfers much more reliably to unseen layouts, while the 4B VLM provides `0.00%` anti-hack on `P1` and complementary retrospective union coverage (`375/375` upper bound) plus non-constant `P3` score variation (`rho = 0.230` vs `0.000`). Full progression & methodology live in [bench/v1/leaderboard.md](bench/v1/leaderboard.md).

## Why PixelCritic Works

1. **Sub-Second Browser Oracle & Verified Surgical Auto-Repair (`pixelcritic/oracle/`):**
   - **14-Class Defect & Anti-Slop Taxonomy (`pixelcritic/taxonomy.py`, `pixelcritic/schema.py`):** 10 structural/accessibility classes (`horizontal_overflow`, `text_clipping_truncation`, `element_overlap_collision`, `wcag_contrast_fail`, `touch_target_under_44px`, `nav_wrap_break`, `z_index_occlusion`, `broken_or_unmatted_image`, `baseline_grid_misalignment`, `viewport_cta_below_fold_or_cut`) + 4 craft/anti-slop classes.
   - **Sibling-Aware Auto-Repair (`auto_repair.py`):** Groups sibling components (`.size-chip`, `.kpi-delta`, `.slop-pill`) with live-DOM purity checks so primary CTAs are never shrunk, pairs light/dark contrast-safe colors on slop cleanup, restores occluding floating overlays into flow, and **strictly separates non-CSS asset errors** (e.g. 404 `<img src>`) instead of emitting bogus `object-fit` CSS.
   - **Byte-for-Byte Verified Diffs & Anti-Hack Guards (`verifier.py`, `anti_hack.py`):** Verifies plain CSS (`force_important=False` by default, so verified CSS == exported CSS == after screenshot) and blocks global wipeouts (`*, html, body, :root`), element hiding (`display:none`, `opacity<0.15`), off-screen banishment, cross-class regressions, and **collateral CTA/button shrink (>25%)**.
2. **Grounded `<= 2,048 B` DOM Pruner & Hallucination Filter (`pixelcritic/dom_pruner.py`, `pixelcritic/runtime/grounding.py`):**
   - Stamps deterministic `data-pc-id` handles, collapses identical sibling groups (`button.size-chip (x4)`), packs categories round-robin within `<= 2 KB`, and hard-rejects fabricated VLM selectors, non-existent tag claims (`h1` when `h1:0`), and CSS patches on missing 404 images.
3. **Coding-Agent & CI Workflow (`pixelcritic/runtime/baseline.py`, `pixelcritic/cli.py`, `pixelcritic/mcp_server.py`):**
   - **PR Baseline Diff (`--save-baseline` / `--baseline`):** Fails CI (`exit 2`) **only on NEW regressions introduced by a PR** (ignoring pre-existing tech debt on legacy pages and non-blocking subjective taste rules unless `--include-taste`).
   - **Candidate Source-File Locations (`--repo`):** Performs ranked token search to surface candidate `file:line` snippets across `.css`, `.scss`, `.html`, `.tsx`, `.jsx`, `.vue`, and `.svelte`.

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
# MCP Server for coding agents (6 zero-dependency stdio tools: audit_url, audit_html, diff_baseline, fuzz_app, verify_css_patch, prune_dom)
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
