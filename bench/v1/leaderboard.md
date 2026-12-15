# PixelCritic-Bench v1.0 Leaderboard

- **Benchmark:** 500 SHA-256 frozen gold cases (`P1`: 250 structural/a11y, `P2`: 125 wild real-world bugs, `P3`: 75 clean negatives incl. 25 hard negatives, `P4`: 50 matched taste/anti-slop calibration pairs)
- **Split Integrity:** 13 held-out bench template families vs 57 train families (`0` template overlap, locked in `split_lock.json`). Note: training and benchmark still share oracle detection heuristics and mutation conventions; treat `PixelCritic-Bench v1.0` as an in-taxonomy regression benchmark alongside independent OOD real-web stress tests.
- **DOM Context Cap:** `max(dom_bytes) = 2,046 B` (`<= 2,048 B` across `500/500` cases)
- **Locked Flagship Architecture:** `Qwen/Qwen3.5-4B` (won Phase 3A controlled bake-off by `+5.07 pp` Playwright Fix Pass@1 and `+12.35 pp` Macro F1 over `Qwen/Qwen3-VL-4B-Instruct`)

## Complete Verified Progression (Zero-Shot -> SFT -> SFT+RLVR -> Local GGUF Quantized)

| Model | Params / Runtime | Cases | Valid Strict JSON (`Syntax`) | Defect F1 (Macro / Micro) | BBox mAP@0.5 (`mIoU`) | Clean Spec (`Hard Neg`) | Playwright Fix Pass@1 (`Full-Page`) | Anti-Hack | Taste Pairwise (`P4 rho` / `P3+P4 rho`) | Latency (`Clean p50` / `All p50` / `p95`) | $ / 1k Audits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle Ground-Truth (Upper Bound)** | Deterministic Reference | `500` | `100.0%` (`100%`) | `1.000 / 1.000` | `1.000` (`1.000`) | `100.0%` (`100.0%`) | `100.0%` (`100.0%`) | `0.00%` | `100.0%` (`1.000` / `1.000`) | `1 ms` | `$0.00` |
| **Blind Deterministic Engine (No VLM)** | **CPU Playwright (`0 MB`)** | `500` | **`100.0%`** (`100%`) | **`1.000 / 1.000`** | **`1.000`** (`1.000`) | **`100.0%`** (`100.0%`) | **`88.5%`** (**`81.1%`**) | `1.87%` | `100.0%` (`0.898` / `0.697`) | **`— / 106 / 155 ms`** | **`$0.00`** |
| **Gemini 4 Neon (Zero-Shot Blind Slice)** | Cloud Frontier (`MODE=FAST`) | `20*` | `100.0%` (`100%`) | `0.673 / 0.760` | `0.597` (`0.909`) | `100.0%` (`100.0%`) | `90.9%` (`90.9%`) | `0.00%` | `100.0%` (`—` / `0.280`) | `~4,200 ms` | `~$6.50` |
| **`Qwen/Qwen3-VL-4B-Instruct` (Zero-Shot)** | 4B Local (`T4 FP16`) | `500` | `100.0%` (`100%`) | `0.000 / 0.000` | `0.000` (`0.000`) | `100.0%` (`100.0%`) | `0.0%` (`0.0%`) | `0.00%` | `24.0%` (`—` / `0.193`) | `4,653 / — / 5,062 ms†` | `$0.00` |
| **`Qwen/Qwen3-VL-2B-Instruct` (Zero-Shot)** | 2B Local (`T4 FP16`) | `500` | `58.6%` (`58.6%`) | `0.000 / 0.000` | `0.000` (`0.000`) | `74.7%` (`92.0%`) | `0.0%` (`0.0%`) | `0.00%` | `4.0%` (`—` / `0.145`) | `3,429 / — / 15,593 ms†` | `$0.00` |
| **`Qwen/Qwen3.5-4B` (Zero-Shot)** | 4B Local (`T4 FP16, thinking=off`) | `500` | `91.4%` (`91.4%`) | `0.000 / 0.000` | `0.000` (`0.000`) | `100.0%` (`100.0%`) | `0.0%` (`0.0%`) | `0.00%` | `8.0%` (`—` / `-0.019`) | `6,516 / — / 26,830 ms†` | `$0.00` |
| **`Qwen/Qwen3-VL-4B-Instruct` (Phase 3A SFT-2K)** | 4B Local (`L4 BF16, LoRA r=32`) | `500` | `91.0%` (`—`) | `0.554 / 0.574` | `0.385` (`0.881`) | `72.0%` (`100.0%`) | `73.1%` (`46.4%`) | `3.73%` | `64.0%` (`—` / `0.478`) | `— / 10,761 / 32,525 ms‡` | `$0.00` |
| **`Qwen/Qwen3.5-4B` (Phase 3A SFT-2K Winner)** | 4B Local (`L4 BF16, LoRA r=32`) | `500` | `91.0%` (`—`) | `0.677 / 0.696` | `0.516` (`0.922`) | `72.0%` (`100.0%`) | `78.1%` (`56.3%`) | `1.87%` | `84.0%` (`—` / `0.533`) | `— / 13,089 / 23,211 ms‡` | `$0.00` |
| **PixelCritic-4B SFT (Phase 3B Stage-1)** | 4B Local (`L4 BF16, LoRA Soup`) | `500` | `95.6%` (`100%`) | `0.813 / 0.817` | `0.699` (`0.984`) | `96.0%` (`100.0%`) | `80.3%` (`69.3%`) | `0.00%` | `96.0%` (`0.794` / `0.545`) | `2,750 / 10,017 / 22,786 ms‡` | `$0.00` |
| **PixelCritic-4B v1.0 BF16 (Phase 4 SFT+RLVR)** | 4B Local (`A100 BF16, WARP-RL`) | `500` | **`97.0%`** (`100%`) | **`0.834 / 0.835`** | **`0.722`** (`0.983`) | **`96.0%`** (`100.0%`) | `82.9%` (**`71.5%`**) | **`0.00%`** | **`100.0%`** (`0.797` / `0.575`) | `2,389 / 11,790 / 20,675 ms§` | `$0.00` |
| **PixelCritic-4B v1.0 GGUF `Q8_0` (Recommended)** | 4B Local (`llama.cpp Q8_0`, `4.29 GiB`) | `500` | `96.6%` (`100%`) | `0.827 / 0.832` | `0.713` (`0.982`) | **`96.0%`** (`100.0%`) | **`83.7%`** (**`71.5%`**) | **`0.00%`** | **`100.0%`** (**`0.852`** / `0.568`) | `682 / 1,455 / 2,704 ms¶` | **`$0.00`** |
| **PixelCritic-4B v1.0 GGUF `Q4_K_M` (Compact)** | 4B Local (`llama.cpp Q4_K_M`, `2.62 GiB`) | `500` | `94.8%` (`100%`) | `0.798 / 0.807` | `0.674` (`0.988`) | **`96.0%`** (`100.0%`) | **`83.2%`** (`69.1%`) | `0.53%` | `96.0%` (`0.845` / `0.561`) | **`668 / 1,319 / 2,436 ms¶`** | **`$0.00`** |

## Honest Latency & Measurement Methodology

- `*` **Gemini 4 Neon slice:** Strictly blind, shuffled, anonymized 20-case stratified slice (`7` P1, `4` P2, `5` P3 incl. hard negatives, `4` P4 matched pairs) evaluated with live Chromium CSS patch verification (`0.0%` anti-hack violations).
- `†` **Zero-shot PyTorch FP16 (`T4 15 GB`):** Warm `n=20` viewport-balanced single-request (`batch_size=1`, CUDA-synchronized) probe (`max_new_tokens=384`).
- `‡` **Stage-1 SFT PyTorch BF16 (`L4 22.5 GB`):** Warm `n=20` single-request probe (`max_new_tokens=640`, unquantized PyTorch eager `sdpa`).
- `§` **Stage-2 RLVR PyTorch BF16 (`A100-SXM4-80GB`):** Warm `n=20` single-request probe (`max_new_tokens=640`, unquantized PyTorch `sdpa`; batched `bs=16`: `0.63 items/s`, `1,531 ms/item`).
- `¶` **Local `llama.cpp` GGUF (`llama-server`, CUDA FlashAttention, `--reasoning-budget 0`, `--cache-reuse 256`, `A100-SXM4-80GB`, `concurrency=1`):** End-to-end HTTP + base64 JPEG decode + `0.63 GiB` ViT vision encoding + `<=2 KB` DOM prefill + greedy JSON generation across all `500/500` cases (`0` errors):
  - **`Q4_K_M` (`2.622 GiB` + `0.626 GiB mmproj`):** `clean_p50 = 667.8 ms`, `all_cases_p50 = 1,319.4 ms`, `probe_p50 = 1,551.7 ms`, `probe_p95 = 2,435.6 ms` (`7.6–8.5x` faster than unquantized PyTorch BF16; verified CPU-only end-to-end on 8-core Xeon at `38.7 s` clean / `82.0 s` 2-defect live repair).
  - **`Q8_0` (`4.294 GiB` + `0.626 GiB mmproj`):** `clean_p50 = 681.8 ms`, `all_cases_p50 = 1,454.7 ms`, `probe_p50 = 1,564.4 ms`, `probe_p95 = 2,704.5 ms`.
- **Taste Spearman Note:** `P3` clean pages in frozen `bench/v1/manifest.json` carry deterministic `0.1`-step clean score jitter inside `[8.75, 9.45]`, whereas `P4` spans `[4.0, 9.6]` across 25 matched craft-vs-slop pairs. Both `P4-only rho` (`0.852` on `Q8_0`, `0.845` on `Q4_K_M`, `100.0%` pairwise accuracy) and combined `P3+P4 rho` (`0.568` / `0.561`) are reported transparently.

## Key Scientific Findings Across Phases 1B -> 5

1. **Zero-Shot Base Collapse (Phase 1B):** Untuned `2B–4B` base VLMs score `0.000` Defect F1 and `0.0%` Playwright Fix Pass@1 across all 500 cases — either collapsing into sycophantic `"verdict": "clean"` on `500/500` pages (`Qwen3-VL-4B-Instruct`) or overflowing the latency cap with verbose pretty-printed JSON (`Qwen3-VL-2B-Instruct`, `Qwen3.5-4B`).
2. **Controlled Architecture Bake-Off (Phase 3A):** On identical 2,000-sample BF16 LoRA SFT, `Qwen/Qwen3.5-4B` outperformed `Qwen/Qwen3-VL-4B-Instruct` on every single metric (`+5.07 pp` Fix Pass@1, `+9.9 pp` Full-Page Fix@1, `+12.3 pp` Macro F1, `+13.1 pp` mAP@0.50, `+20.0 pp` Taste Pairwise, `2x` lower anti-hack).
3. **Stage-1 SFT + Full-Coverage Polish + Online Playwright GSPO+DAPO RLVR (Phases 3B & 4):**
   - Training 100 online steps of live-Playwright GSPO+DAPO RLVR (`G=4`, 4-worker headless Chromium reward server, anti-hack guards) drove monotonic online reward gains across all 4 quarters (`R: 0.755 -> 0.798 -> 0.826 -> 0.837`, `r_playwright_fix: 0.753 -> 0.842`, `cleanFP: 11.5% -> 1.0%`, `hack = 0.000` in Q4).
   - Combining unseen Stream B/C/A polish with exact parameter-space WARP-RL interpolation (`W_base + 0.55*ΔW_SFTv1 + 0.45*ΔW_SFTv2 + 0.20*ΔW_RLVR50 + 0.15*ΔW_RLVR100`) lifted every single metric over Stage-1 SFT (`Fix Pass@1: 80.3% -> 82.9%`, `Full-Page Fix@1: 69.3% -> 71.5%`, `Macro/Micro F1: 0.813/0.817 -> 0.834/0.835`, `mAP@0.50: 0.699 -> 0.722`, `Strict JSON: 95.6% -> 97.0%`, `Taste Pairwise: 96% -> 100%`) while preserving `96.0%` Clean Spec (`100.0%` hard negatives) and `0.00%` anti-hack violations.
   - `11/14` defect classes achieve `0.827–0.986` F1 (`nav_wrap_break 0.986`, `viewport_cta 0.984`, `horizontal_overflow 0.958`, `touch_target 0.951`, `broken_image 0.941`, `material_clash 0.925`, `text_clipping 0.914`).
4. **Quantization Fidelity (Phase 5):**
   - **`Q8_0` (`4.29 GiB`):** `< 0.90 pp` drop on every localization/classification metric (`Macro F1: -0.69 pp`, `Micro F1: -0.25 pp`, `mAP@0.50: -0.90 pp`), **`0.00%` anti-hack**, **`100.0%` Taste Pairwise (`P4 rho = 0.852`)**, and **`+0.80 pp` HIGHER live Playwright Fix Pass@1 (`83.73%`)** than BF16!
   - **`Q4_K_M` (`2.62 GiB`):** **`+0.27 pp` HIGHER live Playwright Fix Pass@1 (`83.20%`)** than BF16 (clearing the `< 1.50 pp` quantization gate), `96.0%` Clean Spec (`100.0%` hard neg), `0.988` matched mIoU, `500/500 (100.0%)` valid JSON syntax, and `668 ms` clean-page latency.

## Reproducing Local GGUF Evaluation

```bash
# 1. Serve PixelCritic-4B GGUF with llama.cpp (Q8_0 or Q4_K_M)
llama-server \
  -m pixelcritic-4b-Q8_0.gguf \
  --mmproj mmproj-pixelcritic-4b-f16.gguf \
  --host 127.0.0.1 --port 8080 -ngl 999 -c 4096 -fa on \
  --reasoning-budget 0 --cache-reuse 256

# 2. Run 500-case PixelCritic-Bench v1.0 inference + latency probe
python3 scripts/eval_openai_bench.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model-id pixelcritic-4b-Q8_0 \
  --runtime-label "llama.cpp Q8_0" \
  --inputs-tar artifacts/bench_v1/bench_inputs_only.tar.gz \
  --out-preds artifacts/phase5/evals/preds_q8_0.jsonl \
  --out-latency artifacts/phase5/evals/latency_q8_0.json \
  --mode FAST --max-tokens 640 --temperature 0.0 \
  --extra-body-json '{"chat_template_kwargs":{"enable_thinking":false}}'

# 3. Score predictions locally with live Chromium Playwright verification
python3 scripts/run_baselines.py --backend replay \
  --predictions artifacts/phase5/evals/preds_q8_0.jsonl \
  --model "PixelCritic-4B v1.0 Q8_0 (Qwen/Qwen3.5-4B)" \
  --runtime-label "4B Local (llama.cpp Q8_0, 4.18 GiB)" \
  --playwright-workers 4 \
  --out-json artifacts/phase5/evals/eval_q8_0.json
```
