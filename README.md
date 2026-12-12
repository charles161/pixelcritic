# PixelCritic

Open-source 3B-4B Vision-Language Small Language Model (SLM), benchmark, and closed-loop Playwright verification toolkit for sub-400ms local UI bug localization, anti-slop craft critique, and surgical CSS repair.

## Core Capabilities (Planned)

1. **Pixel-Grounded Defect Localization:** Normalized `[x1, y1, x2, y2]` bounding boxes (`0..1000`) across 14 deterministic UI/accessibility and visual craft defect classes on desktop (`1440x900`) and mobile (`390x844`) viewports.
2. **Zero-Hallucination Restraint:** Calibrated clean-page detection trained with verified clean and hard-negative examples.
3. **Playwright-Verified CSS Repair:** Minimal selector-grounded CSS patches trained via SFT and live Playwright verifiable RL (GSPO/DAPO).
4. **Local Edge Distribution:** Quantized `GGUF`, `MLX`, and `Ollama` weights, plus `pixelcritic` CLI, GitHub Action, and MCP server.

## License

Licensed under the [Apache License 2.0](LICENSE).
