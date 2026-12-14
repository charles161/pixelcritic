# PixelCritic-Bench v1.0 Leaderboard

- **Benchmark:** 500 SHA-256 frozen gold cases (`P1`: 250 structural/a11y, `P2`: 125 wild real-world bugs, `P3`: 75 clean negatives incl. 25 hard negatives, `P4`: 50 matched taste/anti-slop calibration pairs)
- **Split Integrity:** 13 held-out bench template families vs 57 train families (`0` overlap, locked in `split_lock.json`)
- **DOM Context Cap:** `max(dom_bytes) = 2,046 B` (`<= 2,048 B` across `500/500` cases)

## Evaluated Baselines, Stage-1 SFT & Phase Targets

| Model | Params / Runtime | Cases | Valid JSON | Defect F1 (Macro / Micro) | BBox mAP@0.5 (mIoU) | Clean Specificity (Hard Neg) | Playwright Fix Pass@1 (Full-Page) | Taste Spearman rho (Pairwise) | p95 Latency | $ / 1k Audits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle Ground-Truth (Upper Bound)** | Deterministic Reference | `500` | `100.0%` | `1.000 / 1.000` | `1.000 (1.000)` | `100.0% (100.0%)` | `100.0% (100.0%)` | `1.000 (100.0%)` | `1 ms` | `$0.00` |
| **Gemini 4 Neon (Zero-Shot Blind Slice)** | Cloud Frontier (`MODE=FAST`) | `20*` | `100.0%` | `0.673 / 0.760` | `0.597 (0.909)` | `100.0% (100.0%)` | `90.9% (90.9%)` | `0.280 (100.0%)` | `~4,200 ms` | `~$6.50` |
| **`Qwen/Qwen3-VL-4B-Instruct` (Zero-Shot Base)** | 4B Local (`Colab T4 FP16`) | `500` | `100.0%` | `0.000 / 0.000` | `0.000 (0.000)` | `100.0% (100.0%)` | `0.0% (0.0%)` | `0.193 (24.0%)` | `5,062 ms†` | `$0.00` |
| **`Qwen/Qwen3-VL-2B-Instruct` (Zero-Shot Base)** | 2B Local (`Colab T4 FP16`) | `500` | `58.6%` | `0.000 / 0.000` | `0.000 (0.000)` | `74.7% (92.0%)` | `0.0% (0.0%)` | `0.145 (4.0%)` | `15,593 ms†` | `$0.00` |
| **`Qwen/Qwen3.5-4B` (Zero-Shot Base)** | 4B Local (`Colab T4 FP16, thinking=off`) | `500` | `91.4%` | `0.000 / 0.000` | `0.000 (0.000)` | `100.0% (100.0%)` | `0.0% (0.0%)` | `-0.019 (8.0%)` | `26,830 ms†` | `$0.00` |
| **`Qwen/Qwen3-VL-4B-Instruct` (Phase 3A SFT-2K)** | 4B Local (`Colab L4 BF16, LoRA r=32`) | `500` | `91.0%` | `0.554 / 0.574` | `0.385 (0.881)` | `72.0% (100.0%)` | `73.1% (46.4%)` | `0.478 (64.0%)` | `32,525 ms‡` | `$0.00` |
| **`Qwen/Qwen3.5-4B` (Phase 3A SFT-2K Winner)** | 4B Local (`Colab L4 BF16, LoRA r=32`) | `500` | `91.0%` | `0.677 / 0.696` | `0.516 (0.922)` | `72.0% (100.0%)` | `78.1% (56.3%)` | `0.533 (84.0%)` | `23,211 ms‡` | `$0.00` |
| **PixelCritic-4B SFT (`Qwen/Qwen3.5-4B`, Phase 3B)** | 4B Local (`Colab L4 BF16, LoRA Soup`) | `500` | `95.6%` | **`0.813 / 0.817`** | `0.699 (0.984)` | **`96.0% (100.0%)`** | **`80.3% (69.3%)`** | `0.545 (96.0%)` | `22,786 ms‡` | `$0.00` |
| *PixelCritic-4B SFT (Phase 3 Target)* | 4B Local (`Q4_K_M / MLX`) | `500` | `>= 99.0%` | `>= 0.78` | `>= 0.70` | `>= 90.0%` | `>= 65.0%` | `>= 0.75` | `< 380 ms` | `$0.00` |
| *PixelCritic-4B SFT+GRPO (Phase 4 Target)* | 4B Local (`Q4_K_M / MLX`) | `500` | `>= 99.5%` | `>= 0.85` | `>= 0.78` | `>= 95.0%` | `>= 80.0%` | `>= 0.82` | `< 380 ms` | `$0.00` |

`*` Strictly blind, shuffled, anonymized 20-case stratified slice (`7` P1, `4` P2, `5` P3 incl. hard negatives, `4` P4 matched pairs) evaluated with live Chromium CSS patch verification (`0.0%` anti-hack violations).

`†` Honest single-request (`batch_size=1`, CUDA-synchronized, warm `n=20` viewport-balanced probe: 12 desktop + 8 mobile) end-to-end latency measured on **NVIDIA Tesla T4 (`15 GB`, `float16`, `sdpa`, `max_new_tokens=384`)**:
- `Qwen/Qwen3-VL-4B-Instruct`: `p50 = 4,653 ms`, `p95 = 5,062 ms` (`mean = 60.0` tokens; batched `bs=2`: `0.30 items/s`).
- `Qwen/Qwen3-VL-2B-Instruct`: `p50 = 3,429 ms`, `p95 = 15,593 ms` (`mean = 190.4` tokens, hitting `384`-token cap on defective screens; batched `bs=4`: `0.25 items/s`).
- `Qwen/Qwen3.5-4B` (`enable_thinking=False` verified in Jinja chat template): `p50 = 6,516 ms`, `p95 = 26,830 ms` (`mean = 130.4` tokens, hitting `384`-token cap on defective screens; batched `bs=2`: `0.17 items/s`).

`‡` Honest single-request (`batch_size=1`, CUDA-synchronized, warm `n=20` viewport-balanced probe: 12 desktop + 8 mobile) end-to-end latency measured on **NVIDIA L4 (`22.5 GB`, unquantized `bfloat16`, PyTorch `sdpa`, `max_new_tokens=640`, prior to Phase 5 GGUF/MLX quantization)**:
- `Qwen/Qwen3-VL-4B-Instruct` (Phase 3A SFT-2K): `p50 = 10,761 ms`, `p95 = 32,525 ms` (`mean = 213.4` tokens; batched `bs=4`: `0.195 items/s`, `5,129 ms/item`).
- `Qwen/Qwen3.5-4B` (Phase 3A SFT-2K): `p50 = 13,089 ms`, `p95 = 23,211 ms` (`mean = 217.0` tokens; batched `bs=4`: `0.197 items/s`, `5,086 ms/item`).
- **PixelCritic-4B SFT (`Qwen/Qwen3.5-4B`, Phase 3B LoRA Soup)**: `p50 = 10,017 ms`, `p95 = 22,786 ms` (`mean = 196.8` tokens, clean screens `~2.75 s`; batched `bs=4`: `0.199 items/s`, `5,036 ms/item`).

## Key Zero-Shot Base VLM Findings (Phase 1B)

Evaluating all three untuned `2B-4B` base VLMs across all `500` `PixelCritic-Bench v1.0` cases with live Playwright verification (`n=375` faulty P1+P2 cases, `0.0%` anti-hack violations) exposes two severe failure modes that justify PixelCritic's SFT + Playwright RLVR pipeline:

1. **Sycophantic Grade-Inflation Collapse (`Qwen/Qwen3-VL-4B-Instruct`):** Under the clean-page restraint rule, untuned `Qwen3-VL-4B-Instruct` emits `100.0%` valid JSON (`500/500`), but classifies **all 500/500 pages as `"verdict": "clean"`** with inflated scores (`9.5 / 9.0 / 9.0` on `417/500` cases), yielding `0.000` Defect F1, `0.0%` Playwright Fix Pass@1, and `24.0%` pairwise taste accuracy despite trivial `100.0%` clean specificity.
2. **Verbose Pretty-Printed JSON Truncation (`Qwen/Qwen3-VL-2B-Instruct` & `Qwen/Qwen3.5-4B`):** Whenever `Qwen3-VL-2B-Instruct` (`207/500` cases) or `Qwen3.5-4B` (`43/500` cases) attempts to report defects instead of defaulting to `"clean"`, pretty-printed multi-defect JSON overflows the `384`-token `MODE=FAST` latency cap before closing the JSON object (`0` valid defective parses, `0.000` Defect F1, `0.0%` Playwright Fix Pass@1).

## Key Stage-1 SFT Findings (Phase 3A Bake-Off & Phase 3B)

1. **Phase 3A Controlled Bake-Off (`Qwen/Qwen3.5-4B` Locked Winner):** On identical 2,000-sample (125-step) `r=32, alpha=64` BF16 LoRA SFT, `Qwen/Qwen3.5-4B` outperformed `Qwen/Qwen3-VL-4B-Instruct` on every benchmark metric: `+5.07 pp` Playwright Fix Pass@1 (`78.1%` vs `73.1%`), `+9.9 pp` Full-Page Fix@1 (`56.3%` vs `46.4%`), `+12.3 pp` Macro F1 (`0.677` vs `0.554`), `+13.1 pp` BBox mAP@0.50 (`0.516` vs `0.385`), and `+20.0 pp` Taste Pairwise Accuracy (`84.0%` vs `64.0%`).
2. **Phase 3B Stage-1 SFT (`PixelCritic-4B SFT`):** Scaling `Qwen/Qwen3.5-4B` across 16,000 strided samples (1,000 steps, cosine `1.5e-4 -> 7.5e-6`, loss `0.833 -> 0.037`) + a 250-step low-LR targeted remediation pass (`4,000` disjoint rows) combined into a 3-way LoRA checkpoint soup (`0.35*step750 + 0.45*step1000 + 0.20*remed1_step1250`) delivers:
   - **`80.3%` Playwright Fix Pass@1** (`69.3%` Full-Page Fix@1, **`0.0%` anti-hack violations** across all `375` faulty cases — already beating even the `>= 80.0%` Phase 4 GRPO target on SFT alone).
   - **`96.0%` Clean-Page Specificity (`100.0%` hard negatives)** — beating both Phase 3 (`>= 90%`) and Phase 4 (`>= 95%`) gates.
   - **`0.813` Macro / `0.817` Micro Defect F1** (11/14 defect classes between `0.812` and `0.993` F1) and **`0.699` BBox mAP@0.50 (`0.984` matched mIoU)**.
   - **`500/500 (100.0%)` syntactically valid JSON with zero truncations** (`95.6%` strict schema pass; remaining `22` errors are `19` autoregressive `(SEVERITY_RANK, y1, x1)` sort-order swaps + `3` verdict-boundary mismatches) and **`96.0%` P4 Taste Pairwise Accuracy (`P4-only rho = 0.793`, `P3+P4 rho = 0.545`)** — setting up exact non-differentiable reward targets (`R_schema`, `R_map`, `R_taste`, `R_fix`) for Phase 4 GSPO+DAPO GRPO RLVR.

## Reproducing Zero-Shot & Stage-1 SFT Baselines

1. Run GPU inference on an inputs-only archive (`inputs_index.json` + 500 JPEGs, zero ground-truth labels):

```bash
python3 scripts/colab_eval_adapter.py \
  --base-model Qwen/Qwen3.5-4B \
  --lora-adapter artifacts/phase3b/best_sft_adapter \
  --model-label "PixelCritic-4B SFT (Qwen3.5-4B)" \
  --inputs-tar artifacts/bench_v1/bench_inputs_only.tar.gz \
  --out-preds artifacts/phase3b/evals/preds_sft_soup_750_1000_r1.jsonl \
  --out-latency artifacts/phase3b/evals/latency_sft_soup_750_1000_r1.json \
  --dtype bfloat16 \
  --batch-size 4 \
  --max-new-tokens 640 \
  --latency-probe-n 20 \
  --mode FAST
```

2. Score saved JSONL predictions locally with live Chromium Playwright verification:

```bash
python3 scripts/run_baselines.py --backend replay \
  --predictions artifacts/phase3b/evals/preds_sft_soup_750_1000_r1.jsonl \
  --model "PixelCritic-4B SFT (Qwen3.5-4B, Phase 3B Stage-1)" \
  --runtime-label "4B Local (Colab L4 BF16, LoRA Soup)" \
  --playwright-workers 4 \
  --out-json artifacts/phase3b/evals/eval_soup_750_1000_r1.json
```
