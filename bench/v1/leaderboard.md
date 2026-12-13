# PixelCritic-Bench v1.0 Leaderboard

- **Benchmark:** 500 SHA-256 frozen gold cases (`P1`: 250 structural/a11y, `P2`: 125 wild real-world bugs, `P3`: 75 clean negatives incl. 25 hard negatives, `P4`: 50 matched taste/anti-slop calibration pairs)
- **Split Integrity:** 13 held-out bench template families vs 57 train families (`0` overlap, locked in `split_lock.json`)
- **DOM Context Cap:** `max(dom_bytes) = 2,046 B` (`<= 2,048 B` across `500/500` cases)

## Evaluated Baselines & Phase Targets

| Model | Params / Runtime | Cases | Valid JSON | Defect F1 (Macro / Micro) | BBox mAP@0.5 (mIoU) | Clean Specificity (Hard Neg) | Playwright Fix Pass@1 (Full-Page) | Taste Spearman rho (Pairwise) | p95 Latency | $ / 1k Audits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle Ground-Truth (Upper Bound)** | Deterministic Reference | `500` | `100.0%` | `1.000 / 1.000` | `1.000 (1.000)` | `100.0% (100.0%)` | `100.0% (100.0%)` | `1.000 (100.0%)` | `1 ms` | `$0.00` |
| **Gemini 4 Neon (Zero-Shot Blind Slice)** | Cloud Frontier (`MODE=FAST`) | `20*` | `100.0%` | `0.673 / 0.760` | `0.597 (0.909)` | `100.0% (100.0%)` | `90.9% (90.9%)` | `0.280 (100.0%)` | `~4,200 ms` | `~$6.50` |
| **`Qwen/Qwen3-VL-4B-Instruct` (Zero-Shot Base)** | 4B Local (`Colab T4 FP16`) | `500` | `100.0%` | `0.000 / 0.000` | `0.000 (0.000)` | `100.0% (100.0%)` | `0.0% (0.0%)` | `0.193 (24.0%)` | `5,062 ms†` | `$0.00` |
| **`Qwen/Qwen3-VL-2B-Instruct` (Zero-Shot Base)** | 2B Local (`Colab T4 FP16`) | `500` | `58.6%` | `0.000 / 0.000` | `0.000 (0.000)` | `74.7% (92.0%)` | `0.0% (0.0%)` | `0.145 (4.0%)` | `15,593 ms†` | `$0.00` |
| **`Qwen/Qwen3.5-4B` (Zero-Shot Base)** | 4B Local (`Colab T4 FP16, thinking=off`) | `500` | `91.4%` | `0.000 / 0.000` | `0.000 (0.000)` | `100.0% (100.0%)` | `0.0% (0.0%)` | `-0.019 (8.0%)` | `26,830 ms†` | `$0.00` |
| *PixelCritic-4B SFT (Phase 3 Target)* | 4B Local (`Q4_K_M / MLX`) | `500` | `>= 99.0%` | `>= 0.78` | `>= 0.70` | `>= 90.0%` | `>= 65.0%` | `>= 0.75` | `< 380 ms` | `$0.00` |
| *PixelCritic-4B SFT+GRPO (Phase 4 Target)* | 4B Local (`Q4_K_M / MLX`) | `500` | `>= 99.5%` | `>= 0.85` | `>= 0.78` | `>= 95.0%` | `>= 80.0%` | `>= 0.82` | `< 380 ms` | `$0.00` |

`*` Strictly blind, shuffled, anonymized 20-case stratified slice (`7` P1, `4` P2, `5` P3 incl. hard negatives, `4` P4 matched pairs) evaluated with live Chromium CSS patch verification (`0.0%` anti-hack violations).

`†` Honest single-request (`batch_size=1`, CUDA-synchronized, warm `n=20` viewport-balanced probe: 12 desktop + 8 mobile) end-to-end latency measured on **NVIDIA Tesla T4 (`15 GB`, `float16`, `sdpa`, `max_new_tokens=384`)**:
- `Qwen/Qwen3-VL-4B-Instruct`: `p50 = 4,653 ms`, `p95 = 5,062 ms` (`mean = 60.0` tokens; batched `bs=2`: `0.30 items/s`).
- `Qwen/Qwen3-VL-2B-Instruct`: `p50 = 3,429 ms`, `p95 = 15,593 ms` (`mean = 190.4` tokens, hitting `384`-token cap on defective screens; batched `bs=4`: `0.25 items/s`).
- `Qwen/Qwen3.5-4B` (`enable_thinking=False` verified in Jinja chat template): `p50 = 6,516 ms`, `p95 = 26,830 ms` (`mean = 130.4` tokens, hitting `384`-token cap on defective screens; batched `bs=2`: `0.17 items/s`).

## Key Zero-Shot Base VLM Findings (Phase 1B)

Evaluating all three untuned `2B-4B` base VLMs across all `500` `PixelCritic-Bench v1.0` cases with live Playwright verification (`n=375` faulty P1+P2 cases, `0.0%` anti-hack violations) exposes two severe failure modes that justify PixelCritic's SFT + Playwright RLVR pipeline:

1. **Sycophantic Grade-Inflation Collapse (`Qwen/Qwen3-VL-4B-Instruct`):** Under the clean-page restraint rule, untuned `Qwen3-VL-4B-Instruct` emits `100.0%` valid JSON (`500/500`), but classifies **all 500/500 pages as `"verdict": "clean"`** with inflated scores (`9.5 / 9.0 / 9.0` on `417/500` cases), yielding `0.000` Defect F1, `0.0%` Playwright Fix Pass@1, and `24.0%` pairwise taste accuracy despite trivial `100.0%` clean specificity.
2. **Verbose Pretty-Printed JSON Truncation (`Qwen/Qwen3-VL-2B-Instruct` & `Qwen/Qwen3.5-4B`):** Whenever `Qwen3-VL-2B-Instruct` (`207/500` cases) or `Qwen3.5-4B` (`43/500` cases) attempts to report defects instead of defaulting to `"clean"`, pretty-printed multi-defect JSON overflows the `384`-token `MODE=FAST` latency cap before closing the JSON object (`0` valid defective parses, `0.000` Defect F1, `0.0%` Playwright Fix Pass@1).

## Reproducing Zero-Shot Colab GPU Baselines

1. Run GPU inference on an inputs-only archive (`inputs_index.json` + 500 JPEGs, zero ground-truth labels):

```bash
python3 scripts/colab_zero_shot_eval.py \
  --inputs-tar artifacts/bench_v1/bench_inputs_only.tar.gz \
  --models Qwen/Qwen3-VL-2B-Instruct,Qwen/Qwen3-VL-4B-Instruct,Qwen/Qwen3.5-4B \
  --out-dir artifacts/bench_v1 \
  --mode FAST \
  --dtype float16 \
  --attn-impl sdpa \
  --batch-size 2 \
  --model-batch-sizes Qwen/Qwen3-VL-2B-Instruct=4,Qwen/Qwen3-VL-4B-Instruct=2,Qwen/Qwen3.5-4B=2 \
  --max-new-tokens 384 \
  --latency-probe-n 20
```

2. Score saved JSONL predictions locally with live Chromium Playwright verification:

```bash
python3 scripts/run_baselines.py --backend replay \
  --predictions artifacts/bench_v1/preds_qwen3_vl_4b_instruct.jsonl \
  --model "Qwen/Qwen3-VL-4B-Instruct" \
  --runtime-label "4B Local (Colab T4 FP16)" \
  --playwright-workers 2 \
  --out-json artifacts/bench_v1/eval_qwen3_vl_4b_instruct.json

python3 scripts/run_baselines.py --backend replay \
  --predictions artifacts/bench_v1/preds_qwen3_vl_2b_instruct.jsonl \
  --model "Qwen/Qwen3-VL-2B-Instruct" \
  --runtime-label "2B Local (Colab T4 FP16)" \
  --playwright-workers 2 \
  --out-json artifacts/bench_v1/eval_qwen3_vl_2b_instruct.json

python3 scripts/run_baselines.py --backend replay \
  --predictions artifacts/bench_v1/preds_qwen3_5_4b.jsonl \
  --model "Qwen/Qwen3.5-4B" \
  --runtime-label "4B Local (Colab T4 FP16, thinking=off)" \
  --playwright-workers 2 \
  --out-json artifacts/bench_v1/eval_qwen3_5_4b.json
```
