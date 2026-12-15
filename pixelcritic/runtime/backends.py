# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Unified inference backends for local VLMs, OpenAI-compatible servers, CLI, and replay."""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from pixelcritic.schema import AuditMode, PixelCriticOutput, ViewportKind
from pixelcritic.taxonomy import CRAFT_CATEGORIES, STRUCTURAL_CATEGORIES

VIEWPORT_DIMENSIONS: dict[ViewportKind, tuple[int, int]] = {
    "desktop": (1440, 900),
    "mobile": (390, 844),
}

_TAXONOMY_BLOCK = "\n".join(
    [
        "Canonical 14-class defect taxonomy (use exact category strings only):",
        "Group A - Structural & Accessibility (10): " + ", ".join(STRUCTURAL_CATEGORIES),
        "Group B - Craft & Anti-Slop (4): " + ", ".join(CRAFT_CATEGORIES),
    ]
)

_CORE_RULES = f"""You are PixelCritic, a strict UI visual quality auditor and CSS repair engine.

{_TAXONOMY_BLOCK}

Coordinate & schema contract:
- All bounding boxes use normalized 0..1000 integer coordinates: [x1, y1, x2, y2] with 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000.
- Emit a JSON object matching this exact top-level schema:
  {{
    "verdict": "clean" | "needs_polish" | "broken",
    "scores": {{"visual_craft": 0.0-10.0, "usability_a11y": 0.0-10.0, "anti_slop": 0.0-10.0}},
    "defects": [
      {{
        "id": "d1",
        "category": "<one of the 14 canonical categories>",
        "severity": "critical" | "major" | "minor",
        "viewport": "desktop" | "mobile",
        "bbox_1000": [x1, y1, x2, y2],
        "selector": "<unique CSS selector>",
        "explanation": "<concise root-cause diagnosis>",
        "css_patch": {{"selector": "<valid CSS selector>", "declarations": {{"prop": "value"}}}}
      }}
    ]
  }}
- Return at most 6 highest-impact defects, ordered by (severity: critical, major, minor; then y1; then x1) with sequential IDs d1..dN.
- Verdict consistency:
  * "clean" iff defects is [] AND all three scores >= 7.5.
  * "broken" iff at least one "critical" defect OR at least 3 "major" defects.
  * "needs_polish" otherwise.
- CSS patches: 1 to 6 standard declarations per patch; never use global wipeout selectors (*, html, body, :root); never hide real content with display:none, visibility:hidden, or opacity<0.15 (only allowed for purely decorative ai_slop_card_or_badge_confetti).

Clean-page restraint rule (CRITICAL):
- If the interface has no genuine, actionable visual, accessibility, or anti-slop defect, output "verdict": "clean" and "defects": [].
- Do NOT invent nitpicks on clean UIs, intentional dark themes, dense financial/data tables, or bold editorial palettes."""

SYSTEM_PROMPT_FAST: str = (
    "MODE=FAST\n\n"
    f"{_CORE_RULES}\n\n"
    "Output format (MODE=FAST):\n"
    "- Output ONLY the raw strict JSON object.\n"
    "- Do NOT emit <think> tags, markdown code fences, or any surrounding text."
)

SYSTEM_PROMPT_GROUNDED: str = (
    "MODE=GROUNDED\n\n"
    f"{_CORE_RULES}\n\n"
    "Output format (MODE=GROUNDED):\n"
    "- First emit a concise <think>...</think> block (<= 120 tokens) citing exact visual regions, DOM signals, and CSS root cause.\n"
    "- Immediately follow </think> with ONLY the raw strict JSON object (no markdown code fences or extra commentary)."
)


def system_prompt_for_mode(mode: AuditMode = "FAST") -> str:
    """Return the canonical system prompt for FAST or GROUNDED mode."""
    if mode == "FAST":
        return SYSTEM_PROMPT_FAST
    if mode == "GROUNDED":
        return SYSTEM_PROMPT_GROUNDED
    raise ValueError(f"Unsupported mode: {mode!r}; expected 'FAST' or 'GROUNDED'")


def build_audit_prompt(
    viewport: str,
    dom_json: str | None,
    mode: AuditMode = "FAST",
) -> str:
    """Build the user prompt for a single-viewport visual audit."""
    if viewport not in VIEWPORT_DIMENSIONS:
        valid = ", ".join(sorted(VIEWPORT_DIMENSIONS))
        raise ValueError(f"Unsupported viewport {viewport!r}; expected one of: {valid}")
    if mode not in ("FAST", "GROUNDED"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'FAST' or 'GROUNDED'")

    vw, vh = VIEWPORT_DIMENSIONS[viewport]  # type: ignore[index]
    dom_clean = dom_json.strip() if isinstance(dom_json, str) else ""

    lines = [
        f"MODE={mode}",
        f"Audit this {viewport} UI screenshot ({vw}x{vh} CSS px; normalized bbox space 0..1000).",
    ]

    if dom_clean:
        lines.append("Ground selectors and computed metrics in the pruned DOM context below:")
        lines.append("PRUNED_DOM_JSON:")
        lines.append(dom_clean)
    else:
        lines.append(
            "PRUNED_DOM_JSON: NONE (vision-only audit). Inspect the rendered pixels directly "
            "and emit semantic CSS selectors for any genuine defects."
        )

    if mode == "FAST":
        lines.append(
            'Return strict JSON only (no <think>, no markdown fences). '
            'If no genuine defects exist, return "verdict": "clean" and "defects": [].'
        )
    else:
        lines.append(
            'Return <think>...</think> (<= 120 tokens) immediately followed by strict JSON '
            '(no markdown fences). If no genuine defects exist, return "verdict": "clean" and "defects": [].'
        )
    return "\n".join(lines)


def detect_image_mime(image_bytes: bytes) -> str:
    """Detect image MIME type from magic header bytes (defaults to image/jpeg)."""
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(image_bytes) >= 12 and image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "image/jpeg"


def _extension_for_mime(mime: str) -> str:
    return {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
        "image/gif": ".gif",
    }.get(mime, ".jpg")


def build_json_schema() -> dict[str, Any]:
    """Build a JSON Schema for PixelCriticOutput suitable for structured-output APIs."""
    schema = PixelCriticOutput.model_json_schema()
    schema["required"] = ["verdict", "scores", "defects"]
    defs = schema.get("$defs", {})
    defect_def = defs.get("DefectItem", {})
    bbox_prop = defect_def.get("properties", {}).get("bbox_1000")
    if isinstance(bbox_prop, dict) and "prefixItems" in bbox_prop:
        bbox_prop.pop("prefixItems", None)
        bbox_prop["items"] = {"type": "integer", "minimum": 0, "maximum": 1000}
    return schema


@dataclass(frozen=True)
class InferenceRequest:
    """Single visual audit inference request."""

    case_id: str
    viewport: ViewportKind
    image_bytes: bytes
    dom_json: str | None = None
    mode: AuditMode = "FAST"


@dataclass(frozen=True)
class InferenceResponse:
    """Single visual audit inference response with timing and cost telemetry."""

    case_id: str
    raw_text: str
    latency_ms: float
    cost_usd: float
    model_id: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "raw_text": self.raw_text,
            "latency_ms": float(self.latency_ms),
            "cost_usd": float(self.cost_usd),
            "model_id": self.model_id,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], default_model_id: str = "unknown") -> InferenceResponse:
        return cls(
            case_id=str(payload["case_id"]),
            raw_text=str(payload.get("raw_text", "")),
            latency_ms=float(payload.get("latency_ms", 0.0)),
            cost_usd=float(payload.get("cost_usd", 0.0)),
            model_id=str(payload.get("model_id") or default_model_id),
            error=None if payload.get("error") is None else str(payload["error"]),
        )


def save_predictions_jsonl(
    path: str | Path,
    responses: Sequence[InferenceResponse],
) -> None:
    """Persist inference responses deterministically as UTF-8 JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for resp in responses:
            fh.write(json.dumps(resp.to_dict(), ensure_ascii=False) + "\n")


def load_predictions_jsonl(path: str | Path) -> list[InferenceResponse]:
    """Load saved inference responses from a UTF-8 JSONL file."""
    in_path = Path(path)
    responses: list[InferenceResponse] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {in_path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict) or "case_id" not in obj:
                raise ValueError(f"Expected JSON object with 'case_id' at {in_path}:{line_no}")
            responses.append(InferenceResponse.from_dict(obj))
    return responses


class InferenceBackend(ABC):
    """Abstract base interface for all PixelCritic evaluation and runtime backends."""

    model_id: str
    runtime_label: str
    cost_per_1k_usd: float

    @abstractmethod
    def predict(self, req: InferenceRequest) -> InferenceResponse:
        """Run inference on one audit request and return raw text, timing, and cost."""

    def predict_batch(self, requests: Sequence[InferenceRequest]) -> list[InferenceResponse]:
        """Run inference across a sequence of requests in order."""
        return [self.predict(req) for req in requests]


class OpenAICompatBackend(InferenceBackend):
    """Vision-capable OpenAI-compatible HTTP adapter (vLLM, llama.cpp, Ollama /v1, APIs)."""

    def __init__(
        self,
        base_url: str,
        model_id: str,
        runtime_label: str = "openai-compat",
        cost_per_1k_usd: float = 0.0,
        api_key_env: str | None = "OPENAI_API_KEY",
        api_key: str | None = None,
        timeout_s: float = 180.0,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        use_json_schema: bool = False,
        use_json_object: bool = False,
        response_format: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.runtime_label = runtime_label
        self.cost_per_1k_usd = float(cost_per_1k_usd)
        self.api_key_env = api_key_env
        self._explicit_api_key = api_key
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.use_json_schema = bool(use_json_schema)
        self.use_json_object = bool(use_json_object)
        self.response_format = dict(response_format) if response_format is not None else None
        self.extra_headers = dict(extra_headers) if extra_headers is not None else {}
        self.extra_body = dict(extra_body) if extra_body is not None else {}

    def _resolve_api_key(self) -> str | None:
        if self._explicit_api_key:
            return self._explicit_api_key
        if self.api_key_env:
            val = os.environ.get(self.api_key_env)
            if val:
                return val
        return None

    def _endpoint_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _extract_content(self, payload: dict[str, Any]) -> str:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Response JSON missing non-empty 'choices'")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ValueError("Response choice missing 'message' object")
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(str(part.get("text", "")))
                elif isinstance(part, str):
                    parts.append(part)
            return "".join(parts)
        return str(content)

    def predict(self, req: InferenceRequest) -> InferenceResponse:
        mime = detect_image_mime(req.image_bytes)
        b64 = base64.b64encode(req.image_bytes).decode("ascii")
        data_uri = f"data:{mime};base64,{b64}"

        sys_prompt = system_prompt_for_mode(req.mode)
        user_prompt = build_audit_prompt(req.viewport, req.dom_json, mode=req.mode)

        body: dict[str, Any] = {
            "model": self.model_id,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
        }

        if self.response_format is not None:
            body["response_format"] = self.response_format
        elif req.mode == "FAST" and self.use_json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "pixelcritic_output",
                    "strict": False,
                    "schema": build_json_schema(),
                },
            }
        elif req.mode == "FAST" and self.use_json_object:
            body["response_format"] = {"type": "json_object"}

        if self.extra_body:
            body.update(self.extra_body)

        headers = {"Content-Type": "application/json", **self.extra_headers}
        api_key = self._resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        http_req = urllib.request.Request(
            url=self._endpoint_url(),
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
                raw_bytes = resp.read()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            parsed = json.loads(raw_bytes.decode("utf-8"))
            text = self._extract_content(parsed)
            cost_usd = self.cost_per_1k_usd / 1000.0
            usage = parsed.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)):
                cost_usd = float(usage["cost"])
            return InferenceResponse(
                case_id=req.case_id,
                raw_text=text,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                model_id=self.model_id,
                error=None,
            )
        except urllib.error.HTTPError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            return InferenceResponse(
                case_id=req.case_id,
                raw_text="",
                latency_ms=latency_ms,
                cost_usd=0.0,
                model_id=self.model_id,
                error=f"HTTP {exc.code}: {detail or exc.reason}",
            )
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return InferenceResponse(
                case_id=req.case_id,
                raw_text="",
                latency_ms=latency_ms,
                cost_usd=0.0,
                model_id=self.model_id,
                error=f"{type(exc).__name__}: {exc}",
            )


class HuggingFaceVLMBackend(InferenceBackend):
    """Local / Colab GPU HuggingFace VLM adapter (Qwen3-VL-4B/2B, Qwen3.5-4B, optional LoRA)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-4B",
        runtime_label: str | None = None,
        lora_adapter_path: str | Path | None = None,
        sft_adapter_path: str | Path | None = None,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        attn_implementation: str | None = None,
        max_new_tokens: int = 640,
        temperature: float = 0.0,
        trust_remote_code: bool = False,
        min_pixels: int | None = None,
        max_pixels: int | None = 896 * 560,
        lazy_load: bool = True,
    ) -> None:
        self.model_id = model_id
        self.sft_adapter_path = str(sft_adapter_path) if sft_adapter_path is not None else None
        self.lora_adapter_path = str(lora_adapter_path) if lora_adapter_path is not None else None
        suffix = "+lora" if (self.lora_adapter_path or self.sft_adapter_path) else ""
        self.runtime_label = runtime_label or f"hf-{dtype}{suffix}"
        self.cost_per_1k_usd = 0.0
        self.dtype = dtype
        self.device_map = device_map
        self.attn_implementation = attn_implementation
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.trust_remote_code = bool(trust_remote_code)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

        self._torch: Any = None
        self._processor: Any = None
        self._model: Any = None

        if not lazy_load:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        try:
            import torch  # type: ignore[import-not-found]
            import transformers  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFaceVLMBackend requires 'torch' and 'transformers'. "
                "Install optional training/inference extras with: pip install 'pixelcritic[train]'"
            ) from exc

        dtype_map: dict[str, Any] = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "auto": "auto",
        }
        if self.dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype {self.dtype!r}; expected one of {sorted(dtype_map)}")
        resolved_dtype = dtype_map[self.dtype]

        proc_kwargs: dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        if self.min_pixels is not None:
            proc_kwargs["min_pixels"] = self.min_pixels
        if self.max_pixels is not None:
            proc_kwargs["max_pixels"] = self.max_pixels

        processor = transformers.AutoProcessor.from_pretrained(self.model_id, **proc_kwargs)

        model_kwargs: dict[str, Any] = {
            "device_map": self.device_map,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.attn_implementation is not None:
            model_kwargs["attn_implementation"] = self.attn_implementation

        candidate_classes = [
            getattr(transformers, name, None)
            for name in (
                "AutoModelForImageTextToText",
                "Qwen3VLForConditionalGeneration",
                "AutoModelForVision2Seq",
            )
        ]
        candidate_classes = [cls for cls in candidate_classes if cls is not None]
        if not candidate_classes:
            raise RuntimeError(
                "Installed 'transformers' version lacks AutoModelForImageTextToText / "
                "Qwen3VLForConditionalGeneration."
            )

        model = None
        last_exc: Exception | None = None
        for model_cls in candidate_classes:
            try:
                try:
                    model = model_cls.from_pretrained(
                        self.model_id,
                        dtype=resolved_dtype,
                        **model_kwargs,
                    )
                except TypeError:
                    model = model_cls.from_pretrained(
                        self.model_id,
                        torch_dtype=resolved_dtype,
                        **model_kwargs,
                    )
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue

        if model is None:
            raise RuntimeError(
                f"Failed to load HuggingFace VLM {self.model_id!r}: {last_exc}"
            ) from last_exc

        if self.sft_adapter_path is not None or self.lora_adapter_path is not None:
            try:
                from peft import PeftModel  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Loading a LoRA adapter requires 'peft'. Install with: pip install 'pixelcritic[train]'"
                ) from exc
            if self.sft_adapter_path is not None:
                model = PeftModel.from_pretrained(model, self.sft_adapter_path).merge_and_unload()
            if self.lora_adapter_path is not None:
                model = PeftModel.from_pretrained(model, self.lora_adapter_path)

        model.eval()
        self._torch = torch
        self._processor = processor
        self._model = model

    def predict(self, req: InferenceRequest) -> InferenceResponse:
        self._ensure_loaded()
        torch = self._torch
        processor = self._processor
        model = self._model

        pil_image = Image.open(io.BytesIO(req.image_bytes)).convert("RGB")
        sys_prompt = system_prompt_for_mode(req.mode)
        user_prompt = build_audit_prompt(req.viewport, req.dom_json, mode=req.mode)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]

        if req.mode == "FAST":
            try:
                chat_text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                chat_text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            chat_text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = processor(
            text=[chat_text],
            images=[pil_image],
            padding=True,
            return_tensors="pt",
        )

        target_device = getattr(model, "device", None)
        if target_device is not None:
            inputs = {
                k: v.to(target_device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        use_cuda_sync = bool(torch.cuda.is_available())
        if use_cuda_sync:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            generated_ids = model.generate(**inputs, **gen_kwargs)
        if use_cuda_sync:
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        prompt_len = int(inputs["input_ids"].shape[1])
        trimmed = generated_ids[:, prompt_len:]
        decoded = processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        raw_text = decoded[0].strip() if decoded else ""
        return InferenceResponse(
            case_id=req.case_id,
            raw_text=raw_text,
            latency_ms=latency_ms,
            cost_usd=0.0,
            model_id=self.model_id,
            error=None,
        )


CallableReturn = tuple[str, float] | tuple[str, float, float] | InferenceResponse


class CallableBackend(InferenceBackend):
    """Wraps a Python callable ``(InferenceRequest) -> (raw_text, cost_usd)``.

    Also accepts a 3-tuple ``(raw_text, latency_ms, cost_usd)`` for deterministic
    latency tests or an ``InferenceResponse`` directly.
    """

    def __init__(
        self,
        fn: Callable[[InferenceRequest], CallableReturn],
        model_id: str = "callable",
        runtime_label: str = "python-callable",
        cost_per_1k_usd: float = 0.0,
        catch_errors: bool = True,
    ) -> None:
        self._fn = fn
        self.model_id = model_id
        self.runtime_label = runtime_label
        self.cost_per_1k_usd = float(cost_per_1k_usd)
        self.catch_errors = bool(catch_errors)

    def predict(self, req: InferenceRequest) -> InferenceResponse:
        t0 = time.perf_counter()
        try:
            result = self._fn(req)
        except Exception as exc:  # noqa: BLE001
            if not self.catch_errors:
                raise
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return InferenceResponse(
                case_id=req.case_id,
                raw_text="",
                latency_ms=latency_ms,
                cost_usd=0.0,
                model_id=self.model_id,
                error=f"{type(exc).__name__}: {exc}",
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(result, InferenceResponse):
            return result
        if isinstance(result, tuple) and len(result) == 2:
            raw_text, cost_usd = result
            return InferenceResponse(
                case_id=req.case_id,
                raw_text=str(raw_text),
                latency_ms=elapsed_ms,
                cost_usd=float(cost_usd),
                model_id=self.model_id,
                error=None,
            )
        if isinstance(result, tuple) and len(result) == 3:
            raw_text, latency_ms, cost_usd = result
            return InferenceResponse(
                case_id=req.case_id,
                raw_text=str(raw_text),
                latency_ms=float(latency_ms),
                cost_usd=float(cost_usd),
                model_id=self.model_id,
                error=None,
            )
        raise TypeError(
            "CallableBackend fn must return (raw_text, cost_usd), "
            "(raw_text, latency_ms, cost_usd), or InferenceResponse"
        )


class CodexCLIBackend(InferenceBackend):
    """Frontier CLI adapter invoking ``codex exec`` with image attachment (never --ephemeral)."""

    def __init__(
        self,
        model_id: str = "codex-frontier",
        runtime_label: str = "codex-cli",
        cost_per_1k_usd: float = 0.0,
        codex_bin: str = "codex",
        cli_model: str | None = None,
        sandbox: str = "read-only",
        timeout_s: float = 120.0,
        use_output_schema: bool = False,
        skip_git_repo_check: bool = True,
        extra_args: Sequence[str] = (),
    ) -> None:
        if any(arg == "--ephemeral" or arg.startswith("--ephemeral=") for arg in extra_args):
            raise ValueError("CodexCLIBackend strictly forbids passing --ephemeral")

        self.model_id = model_id
        self.runtime_label = runtime_label
        self.cost_per_1k_usd = float(cost_per_1k_usd)
        self.codex_bin = codex_bin
        self.cli_model = cli_model
        self.sandbox = sandbox
        self.timeout_s = float(timeout_s)
        self.use_output_schema = bool(use_output_schema)
        self.skip_git_repo_check = bool(skip_git_repo_check)
        self.extra_args = tuple(extra_args)

    @classmethod
    def is_available(cls, codex_bin: str = "codex") -> bool:
        """Return True if the codex CLI executable is discoverable on PATH."""
        return shutil.which(codex_bin) is not None

    def predict(self, req: InferenceRequest) -> InferenceResponse:
        resolved_bin = shutil.which(self.codex_bin)
        if resolved_bin is None:
            return InferenceResponse(
                case_id=req.case_id,
                raw_text="",
                latency_ms=0.0,
                cost_usd=0.0,
                model_id=self.model_id,
                error=f"Codex CLI executable {self.codex_bin!r} not found on PATH",
            )

        sys_prompt = system_prompt_for_mode(req.mode)
        user_prompt = build_audit_prompt(req.viewport, req.dom_json, mode=req.mode)
        full_prompt = f"{sys_prompt}\n\n{user_prompt}\n"

        mime = detect_image_mime(req.image_bytes)
        ext = _extension_for_mime(mime)

        t0 = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory(prefix="pixelcritic-codex-") as tmp_dir:
                tmp_root = Path(tmp_dir)
                img_path = tmp_root / f"viewport{ext}"
                out_path = tmp_root / "last_message.txt"
                img_path.write_bytes(req.image_bytes)

                cmd: list[str] = [
                    resolved_bin,
                    "exec",
                    "-s",
                    self.sandbox,
                    "-i",
                    str(img_path),
                    "-o",
                    str(out_path),
                ]
                if self.skip_git_repo_check:
                    cmd.append("--skip-git-repo-check")
                if self.cli_model:
                    cmd.extend(["-m", self.cli_model])
                if self.use_output_schema and req.mode == "FAST":
                    schema_path = tmp_root / "output_schema.json"
                    schema_path.write_text(
                        json.dumps(build_json_schema(), indent=2),
                        encoding="utf-8",
                    )
                    cmd.extend(["--output-schema", str(schema_path)])
                if self.extra_args:
                    cmd.extend(self.extra_args)
                cmd.append("-")

                proc = subprocess.run(
                    cmd,
                    input=full_prompt,
                    text=True,
                    capture_output=True,
                    timeout=self.timeout_s,
                    check=False,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0

                raw_text = ""
                if out_path.is_file():
                    raw_text = out_path.read_text(encoding="utf-8").strip()
                if not raw_text and proc.stdout:
                    raw_text = proc.stdout.strip()

                if proc.returncode != 0 and not raw_text:
                    stderr_snippet = (proc.stderr or "").strip()[:400]
                    return InferenceResponse(
                        case_id=req.case_id,
                        raw_text="",
                        latency_ms=latency_ms,
                        cost_usd=0.0,
                        model_id=self.model_id,
                        error=f"codex exec failed (rc={proc.returncode}): {stderr_snippet}",
                    )

                return InferenceResponse(
                    case_id=req.case_id,
                    raw_text=raw_text,
                    latency_ms=latency_ms,
                    cost_usd=self.cost_per_1k_usd / 1000.0,
                    model_id=self.model_id,
                    error=None,
                )
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return InferenceResponse(
                case_id=req.case_id,
                raw_text="",
                latency_ms=latency_ms,
                cost_usd=0.0,
                model_id=self.model_id,
                error=f"{type(exc).__name__}: {exc}",
            )


class ReplayJSONLBackend(InferenceBackend):
    """Offline deterministic replay backend backed by a saved predictions JSONL file."""

    def __init__(
        self,
        predictions_path: str | Path,
        model_id: str | None = None,
        runtime_label: str = "replay-jsonl",
        cost_per_1k_usd: float | None = None,
        strict: bool = True,
    ) -> None:
        self.predictions_path = Path(predictions_path)
        self.strict = bool(strict)
        responses = load_predictions_jsonl(self.predictions_path)
        self._by_case_id: dict[str, InferenceResponse] = {
            resp.case_id: resp for resp in responses
        }

        if model_id is not None:
            self.model_id = model_id
        elif responses:
            self.model_id = responses[0].model_id
        else:
            self.model_id = "replay"

        self.runtime_label = runtime_label
        if cost_per_1k_usd is not None:
            self.cost_per_1k_usd = float(cost_per_1k_usd)
        elif responses:
            self.cost_per_1k_usd = (sum(r.cost_usd for r in responses) / len(responses)) * 1000.0
        else:
            self.cost_per_1k_usd = 0.0

    def predict(self, req: InferenceRequest) -> InferenceResponse:
        resp = self._by_case_id.get(req.case_id)
        if resp is None:
            if self.strict:
                raise KeyError(
                    f"Case {req.case_id!r} not found in replay predictions {self.predictions_path}"
                )
            return InferenceResponse(
                case_id=req.case_id,
                raw_text="",
                latency_ms=0.0,
                cost_usd=0.0,
                model_id=self.model_id,
                error=f"Missing saved prediction for case_id={req.case_id!r}",
            )
        return resp


__all__ = [
    "CallableBackend",
    "CodexCLIBackend",
    "HuggingFaceVLMBackend",
    "InferenceBackend",
    "InferenceRequest",
    "InferenceResponse",
    "OpenAICompatBackend",
    "ReplayJSONLBackend",
    "SYSTEM_PROMPT_FAST",
    "SYSTEM_PROMPT_GROUNDED",
    "VIEWPORT_DIMENSIONS",
    "build_audit_prompt",
    "build_json_schema",
    "detect_image_mime",
    "load_predictions_jsonl",
    "save_predictions_jsonl",
    "system_prompt_for_mode",
]
