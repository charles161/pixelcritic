# PixelCritic-Bench v1.0 Leaderboard

- **Benchmark:** 500 SHA-256 frozen gold cases (`P1`: 250 structural/a11y, `P2`: 125 wild real-world bugs, `P3`: 75 clean negatives incl. 25 hard negatives, `P4`: 50 matched taste/anti-slop calibration pairs)
- **Split Integrity:** 13 held-out bench template families vs 57 train families (`0` overlap, locked in `split_lock.json`)
- **DOM Context Cap:** `max(dom_bytes) = 2,046 B` (`<= 2,048 B` across `500/500` cases)

## Evaluated Baselines & Phase Targets

| Model | Params / Runtime | Cases | Valid JSON | Defect F1 (Macro / Micro) | BBox mAP@0.5 (mIoU) | Clean Specificity (Hard Neg) | Playwright Fix Pass@1 (Full-Page) | Taste Spearman rho (Pairwise) | p95 Latency | $ / 1k Audits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle Ground-Truth (Upper Bound)** | Deterministic Reference | `500` | `100.0%` | `1.000 / 1.000` | `1.000 (1.000)` | `100.0% (100.0%)` | `100.0% (100.0%)` | `1.000 (100.0%)` | `1 ms` | `$0.00` |
| **Gemini 4 Neon (Zero-Shot Blind Slice)** | Cloud Frontier (`MODE=FAST`) | `20*` | `100.0%` | `0.673 / 0.760` | `0.597 (0.909)` | `100.0% (100.0%)` | `90.9% (90.9%)` | `0.280 (100.0%)` | `~4,200 ms` | `~$6.50` |
| `Qwen/Qwen3-VL-4B-Instruct` (Zero-Shot) | 4B Local (`BF16`, Colab A100) | `500` | `Queued (Colab)` | `Queued` | `Queued` | `Queued` | `Queued` | `Queued` | `~360 ms` | `$0.00` |
| `Qwen/Qwen3-VL-2B-Instruct` (Zero-Shot) | 2B Local (`BF16`, Colab A100) | `500` | `Queued (Colab)` | `Queued` | `Queued` | `Queued` | `Queued` | `Queued` | `~240 ms` | `$0.00` |
| `Qwen/Qwen3.5-4B` (Zero-Shot Ablation) | 4B Local (`BF16`, Colab A100) | `500` | `Queued (Colab)` | `Queued` | `Queued` | `Queued` | `Queued` | `Queued` | `~380 ms` | `$0.00` |
| *PixelCritic-4B SFT (Phase 3 Target)* | 4B Local (`Q4_K_M / MLX`) | `500` | `>= 99.0%` | `>= 0.78` | `>= 0.70` | `>= 90.0%` | `>= 65.0%` | `>= 0.75` | `< 380 ms` | `$0.00` |
| *PixelCritic-4B SFT+GRPO (Phase 4 Target)* | 4B Local (`Q4_K_M / MLX`) | `500` | `>= 99.5%` | `>= 0.85` | `>= 0.78` | `>= 95.0%` | `>= 80.0%` | `>= 0.82` | `< 380 ms` | `$0.00` |

`*` Strictly blind, shuffled, anonymized 20-case stratified slice (`7` P1, `4` P2, `5` P3 incl. hard negatives, `4` P4 matched pairs) evaluated with live Chromium CSS patch verification (`0.0%` anti-hack violations).

## Reproducing Zero-Shot Colab GPU Baselines

```bash
python3 scripts/run_baselines.py --backend hf --model Qwen/Qwen3-VL-4B-Instruct \
  --save-predictions artifacts/bench_v1/preds_qwen3_vl_4b.jsonl \
  --out-json artifacts/bench_v1/eval_qwen3_vl_4b.json

python3 scripts/run_baselines.py --backend hf --model Qwen/Qwen3-VL-2B-Instruct \
  --save-predictions artifacts/bench_v1/preds_qwen3_vl_2b.jsonl \
  --out-json artifacts/bench_v1/eval_qwen3_vl_2b.json

python3 scripts/run_baselines.py --backend hf --model Qwen/Qwen3.5-4B \
  --save-predictions artifacts/bench_v1/preds_qwen35_4b.jsonl \
  --out-json artifacts/bench_v1/eval_qwen35_4b.json
```
