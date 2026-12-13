# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Dataset loaders, multimodal chat formatting, assistant-only masking, and LoRA/checkpoint utilities."""

from __future__ import annotations

import io
import json
import math
import os
import random
import re
import shutil
import tempfile
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image

from pixelcritic.oracle.reward_server import GroundTruthRecord
from pixelcritic.runtime.backends import build_audit_prompt, system_prompt_for_mode
from pixelcritic.schema import AuditMode, PixelCriticOutput, ViewportKind

IGNORE_INDEX = -100

SFT_REQUIRED_COLUMNS: tuple[str, ...] = (
    "case_id",
    "stream",
    "family_id",
    "viewport",
    "mode",
    "dom_mode",
    "dom_json",
    "image_bytes",
    "assistant_text",
    "verdict",
    "categories",
    "is_hard_negative",
    "gt_scores_json",
    "phash64_hex",
    "roundtrip_verified",
)

GRPO_EXTRA_COLUMNS: tuple[str, ...] = ("html", "gt_output_json")
GRPO_REQUIRED_COLUMNS: tuple[str, ...] = SFT_REQUIRED_COLUMNS + GRPO_EXTRA_COLUMNS

_LLM_EXACT_PROJECTIONS: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "out_proj",
    }
)
_EXCLUDED_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "lm_head",
        "embed_tokens",
        "wte",
        "wpe",
    }
)
_PROJECTOR_SEGMENTS: frozenset[str] = frozenset(
    {
        "merger",
        "multi_modal_projector",
        "mm_projector",
        "visual_projector",
        "vision_projector",
        "projector",
    }
)
_VISION_ENCODER_BLOCK_SEGMENTS: frozenset[str] = frozenset(
    {
        "blocks",
        "patch_embed",
        "patch_embedding",
        "embeddings",
        "encoder",
        "layers",
    }
)
_VISION_ROOT_SEGMENTS: frozenset[str] = frozenset(
    {
        "visual",
        "vision_tower",
        "vision_model",
        "vision_encoder",
    }
)
_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")

_DEFAULT_SCORES: dict[str, float] = {
    "visual_craft": 9.3,
    "usability_a11y": 9.5,
    "anti_slop": 9.5,
}


# ---------------------------------------------------------------------------
# YAML Config Loader & Validator
# ---------------------------------------------------------------------------


def load_training_config(path: str | Path) -> dict[str, Any]:
    """Load and validate an SFT or GRPO YAML training configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Training config file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Training config must be a YAML mapping: {cfg_path}")

    stage = raw.get("stage")
    if stage not in ("sft", "grpo"):
        raise ValueError(f"Config 'stage' must be 'sft' or 'grpo', got {stage!r}")

    model_id = raw.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Config requires a non-empty string 'model_id'")

    lora = raw.get("lora")
    if not isinstance(lora, dict):
        raise ValueError("Config requires a 'lora' mapping")
    for key in ("r", "lora_alpha"):
        val = lora.get(key)
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            raise ValueError(f"Config 'lora.{key}' must be a positive integer, got {val!r}")

    if stage == "sft":
        train_cfg = raw.get("training")
        if not isinstance(train_cfg, dict):
            raise ValueError("SFT config requires a 'training' mapping")
        for key in ("epochs", "effective_batch_size", "learning_rate", "save_steps"):
            if key not in train_cfg or train_cfg[key] is None:
                raise ValueError(f"SFT config missing required key 'training.{key}'")
        if float(train_cfg["learning_rate"]) <= 0.0:
            raise ValueError("SFT 'training.learning_rate' must be > 0")
        if int(train_cfg["save_steps"]) <= 0:
            raise ValueError("SFT 'training.save_steps' must be > 0")
    else:
        grpo_cfg = raw.get("grpo")
        if not isinstance(grpo_cfg, dict):
            raise ValueError("GRPO config requires a 'grpo' mapping")
        for key in (
            "group_size",
            "learning_rate",
            "kl_beta",
            "clip_low",
            "clip_high",
            "temperature",
            "top_p",
            "max_new_tokens",
            "save_steps",
            "max_steps",
        ):
            if key not in grpo_cfg or grpo_cfg[key] is None:
                raise ValueError(f"GRPO config missing required key 'grpo.{key}'")
        if int(grpo_cfg["group_size"]) < 2:
            raise ValueError("GRPO 'grpo.group_size' must be >= 2")
        if not (0.0 < float(grpo_cfg["clip_low"]) < 1.0):
            raise ValueError("GRPO 'grpo.clip_low' must be in (0, 1)")
        if float(grpo_cfg["clip_high"]) <= 0.0:
            raise ValueError("GRPO 'grpo.clip_high' must be > 0")

    return raw


# ---------------------------------------------------------------------------
# Parquet Dataset Contracts & Memory-Safe Lazy Shard Readers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SFTRecord:
    """Typed view over one Parquet SFT training row."""

    case_id: str
    stream: str
    family_id: str
    viewport: ViewportKind
    mode: AuditMode
    dom_mode: str
    dom_json: str | None
    image_bytes: bytes
    assistant_text: str
    verdict: str
    categories: list[str]
    is_hard_negative: bool
    gt_scores_json: str
    phash64_hex: str
    roundtrip_verified: bool

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> SFTRecord:
        cats_raw = row.get("categories") or []
        cats = [str(c) for c in cats_raw] if not isinstance(cats_raw, str) else [cats_raw]
        dom_raw = row.get("dom_json")
        dom_json = None if dom_raw is None else str(dom_raw)
        return cls(
            case_id=str(row["case_id"]),
            stream=str(row.get("stream", "")),
            family_id=str(row.get("family_id", "")),
            viewport=str(row["viewport"]),  # type: ignore[arg-type]
            mode=str(row["mode"]),  # type: ignore[arg-type]
            dom_mode=str(row.get("dom_mode", "full")),
            dom_json=dom_json,
            image_bytes=bytes(row["image_bytes"]),
            assistant_text=str(row.get("assistant_text", "")),
            verdict=str(row.get("verdict", "")),
            categories=cats,
            is_hard_negative=bool(row.get("is_hard_negative", False)),
            gt_scores_json=str(row.get("gt_scores_json", "{}")),
            phash64_hex=str(row.get("phash64_hex", "")),
            roundtrip_verified=bool(row.get("roundtrip_verified", False)),
        )


@dataclass(frozen=True)
class GRPOPromptRecord:
    """Typed view over one Parquet GRPO prompt row (includes HTML + GT output for live Playwright)."""

    case_id: str
    stream: str
    family_id: str
    viewport: ViewportKind
    mode: AuditMode
    dom_mode: str
    dom_json: str | None
    image_bytes: bytes
    html: str
    gt_output_json: str
    verdict: str = ""
    categories: tuple[str, ...] = ()
    is_hard_negative: bool = False
    gt_scores_json: str = "{}"
    phash64_hex: str = ""
    roundtrip_verified: bool = True
    assistant_text: str = ""

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> GRPOPromptRecord:
        cats_raw = row.get("categories") or []
        cats = tuple(str(c) for c in cats_raw) if not isinstance(cats_raw, str) else (cats_raw,)
        dom_raw = row.get("dom_json")
        dom_json = None if dom_raw is None else str(dom_raw)
        return cls(
            case_id=str(row["case_id"]),
            stream=str(row.get("stream", "")),
            family_id=str(row.get("family_id", "")),
            viewport=str(row["viewport"]),  # type: ignore[arg-type]
            mode=str(row.get("mode", "FAST")),  # type: ignore[arg-type]
            dom_mode=str(row.get("dom_mode", "full")),
            dom_json=dom_json,
            image_bytes=bytes(row["image_bytes"]),
            html=str(row["html"]),
            gt_output_json=str(row["gt_output_json"]),
            verdict=str(row.get("verdict", "")),
            categories=cats,
            is_hard_negative=bool(row.get("is_hard_negative", False)),
            gt_scores_json=str(row.get("gt_scores_json", "{}")),
            phash64_hex=str(row.get("phash64_hex", "")),
            roundtrip_verified=bool(row.get("roundtrip_verified", True)),
            assistant_text=str(row.get("assistant_text", "")),
        )

    def to_ground_truth_record(self) -> GroundTruthRecord:
        """Convert this GRPO prompt record into a GroundTruthRecord for reward_server."""
        defects: list[Any] = []
        scores: dict[str, float] = dict(_DEFAULT_SCORES)

        if self.gt_scores_json and self.gt_scores_json.strip():
            try:
                parsed_scores = json.loads(self.gt_scores_json)
                if isinstance(parsed_scores, dict):
                    for key in ("visual_craft", "usability_a11y", "anti_slop"):
                        if key in parsed_scores and parsed_scores[key] is not None:
                            scores[key] = float(parsed_scores[key])
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        if self.gt_output_json and self.gt_output_json.strip():
            raw_gt = json.loads(self.gt_output_json)
            try:
                validated = PixelCriticOutput.model_validate(raw_gt)
                defects = list(validated.defects)
                scores = {
                    "visual_craft": float(validated.scores.visual_craft),
                    "usability_a11y": float(validated.scores.usability_a11y),
                    "anti_slop": float(validated.scores.anti_slop),
                }
            except Exception:
                if isinstance(raw_gt, dict):
                    raw_defects = raw_gt.get("defects", [])
                    if isinstance(raw_defects, list):
                        defects = list(raw_defects)
                    raw_scores = raw_gt.get("scores", {})
                    if isinstance(raw_scores, dict):
                        for key in ("visual_craft", "usability_a11y", "anti_slop"):
                            if key in raw_scores and raw_scores[key] is not None:
                                scores[key] = float(raw_scores[key])

        return GroundTruthRecord(
            html=self.html,
            viewport=self.viewport,
            defects=defects,
            scores=scores,
        )


def discover_parquet_files(data_path: str | Path | Sequence[str | Path]) -> list[Path]:
    """Resolve a file, directory, or sequence of paths into a sorted list of Parquet shard paths."""
    if isinstance(data_path, (str, Path)):
        p = Path(data_path)
        if p.is_file():
            return [p]
        if p.is_dir():
            files = sorted(f for f in p.glob("*.parquet") if f.is_file())
            if not files:
                files = sorted(f for f in p.rglob("*.parquet") if f.is_file())
            if not files:
                raise FileNotFoundError(f"No .parquet files found under directory: {p}")
            return files
        raise FileNotFoundError(f"Parquet path does not exist: {p}")

    resolved: list[Path] = []
    for item in data_path:
        resolved.extend(discover_parquet_files(item))
    if not resolved:
        raise FileNotFoundError("No Parquet files resolved from empty path sequence")
    return sorted(dict.fromkeys(resolved))


class _LazyParquetReader:
    """Memory-safe multi-shard PyArrow reader with bounded row-group LRU caching.

    Reads only Parquet footer metadata at initialization, never materializing all
    embedded image bytes in RAM. Deterministic shuffling and ``max_samples`` capping
    sample uniformly across all shards.
    """

    def __init__(
        self,
        data_path: str | Path | Sequence[str | Path],
        *,
        columns: Sequence[str] | None = None,
        required_columns: Sequence[str] = (),
        max_samples: int | None = None,
        seed: int = 42,
        shuffle: bool = True,
        max_cached_row_groups: int = 2,
    ) -> None:
        if max_samples is not None and max_samples < 0:
            raise ValueError(f"max_samples must be >= 0 or None, got {max_samples}")
        if max_cached_row_groups < 1:
            raise ValueError(f"max_cached_row_groups must be >= 1, got {max_cached_row_groups}")

        self.shard_paths = discover_parquet_files(data_path)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.max_cached_row_groups = int(max_cached_row_groups)
        self._requested_columns = list(columns) if columns is not None else None

        # Lightweight metadata-only index: each entry is (shard_idx, row_group_idx, row_in_rg).
        self._locations: list[tuple[int, int, int]] = []
        self._available_columns: list[list[str]] = []
        for shard_idx, shard_path in enumerate(self.shard_paths):
            pf = pq.ParquetFile(shard_path)
            schema_names = list(pf.schema_arrow.names)
            missing = [col for col in required_columns if col not in schema_names]
            if missing:
                raise ValueError(
                    f"Parquet shard {shard_path.name} missing required column(s): {missing}"
                )
            self._available_columns.append(schema_names)
            meta = pf.metadata
            for rg_idx in range(meta.num_row_groups):
                rg_rows = meta.row_group(rg_idx).num_rows
                for local_row in range(rg_rows):
                    self._locations.append((shard_idx, rg_idx, local_row))

        self.total_available = len(self._locations)
        if self.shuffle and len(self._locations) > 1:
            rng = random.Random(self.seed)
            rng.shuffle(self._locations)

        if max_samples is not None and max_samples < len(self._locations):
            self._locations = self._locations[:max_samples]

        # Bounded LRU cache: (shard_idx, rg_idx) -> dict[col_name, list[Any]]
        self._rg_cache: OrderedDict[tuple[int, int], dict[str, list[Any]]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._locations)

    def _load_row_group(self, shard_idx: int, rg_idx: int) -> dict[str, list[Any]]:
        key = (shard_idx, rg_idx)
        cached = self._rg_cache.get(key)
        if cached is not None:
            self._rg_cache.move_to_end(key)
            return cached

        shard_path = self.shard_paths[shard_idx]
        avail = set(self._available_columns[shard_idx])
        cols = (
            [c for c in self._requested_columns if c in avail]
            if self._requested_columns is not None
            else None
        )
        pf = pq.ParquetFile(shard_path)
        table = pf.read_row_group(rg_idx, columns=cols)
        data_dict: dict[str, list[Any]] = table.to_pydict()

        self._rg_cache[key] = data_dict
        while len(self._rg_cache) > self.max_cached_row_groups:
            self._rg_cache.popitem(last=False)
        return data_dict

    def get_raw_row(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self._locations)
        if not (0 <= index < len(self._locations)):
            raise IndexError(f"Row index {index} out of range for dataset of size {len(self._locations)}")
        shard_idx, rg_idx, local_row = self._locations[index]
        rg_dict = self._load_row_group(shard_idx, rg_idx)
        return {col: values[local_row] for col, values in rg_dict.items()}

    def ordered_indices_for_epoch(self, epoch: int = 0) -> list[int]:
        """Return dataset indices ordered by shuffled row groups to minimize disk thrashing.

        Groups dataset indices by ``(shard_idx, rg_idx)``, shuffles the order of row groups
        deterministically for ``epoch``, and shuffles row order within each row group.
        Every row group is loaded sequentially once per epoch while preserving stochasticity.
        """
        grouped: dict[tuple[int, int], list[int]] = {}
        for idx, (shard_idx, rg_idx, _) in enumerate(self._locations):
            grouped.setdefault((shard_idx, rg_idx), []).append(idx)

        rg_keys = sorted(grouped.keys())
        rng = random.Random(self.seed + 1009 * int(epoch))
        if self.shuffle:
            rng.shuffle(rg_keys)

        ordered: list[int] = []
        for key in rg_keys:
            bucket = list(grouped[key])
            if self.shuffle:
                rng.shuffle(bucket)
            ordered.extend(bucket)
        return ordered

    def clear_cache(self) -> None:
        self._rg_cache.clear()


class ParquetSFTSamples(Sequence[dict[str, Any]]):
    """Lazy, memory-safe SFT Parquet dataset compatible with PyTorch indexing & epoch streaming."""

    def __init__(
        self,
        data_path: str | Path | Sequence[str | Path],
        *,
        max_samples: int | None = None,
        seed: int = 42,
        shuffle: bool = True,
        max_cached_row_groups: int = 2,
        strict_schema: bool = False,
    ) -> None:
        req_cols: tuple[str, ...] = (
            SFT_REQUIRED_COLUMNS
            if strict_schema
            else ("case_id", "viewport", "mode", "image_bytes", "assistant_text")
        )
        self._reader = _LazyParquetReader(
            data_path=data_path,
            columns=None,
            required_columns=req_cols,
            max_samples=max_samples,
            seed=seed,
            shuffle=shuffle,
            max_cached_row_groups=max_cached_row_groups,
        )

    @property
    def shard_paths(self) -> list[Path]:
        return list(self._reader.shard_paths)

    @property
    def total_available(self) -> int:
        return self._reader.total_available

    def __len__(self) -> int:
        return len(self._reader)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self._reader.get_raw_row(i) for i in range(*index.indices(len(self)))]
        return self._reader.get_raw_row(index)

    def get_record(self, index: int) -> SFTRecord:
        return SFTRecord.from_row(self._reader.get_raw_row(index))

    def ordered_indices_for_epoch(self, epoch: int = 0) -> list[int]:
        return self._reader.ordered_indices_for_epoch(epoch=epoch)

    def iter_epoch(self, epoch: int = 0) -> Iterator[dict[str, Any]]:
        for idx in self.ordered_indices_for_epoch(epoch=epoch):
            yield self._reader.get_raw_row(idx)

    def clear_cache(self) -> None:
        self._reader.clear_cache()


class ParquetGRPOPrompts(Sequence[GRPOPromptRecord]):
    """Lazy, memory-safe GRPO Prompt Parquet dataset yielding typed GRPOPromptRecord items."""

    def __init__(
        self,
        data_path: str | Path | Sequence[str | Path],
        *,
        max_samples: int | None = None,
        seed: int = 42,
        shuffle: bool = True,
        max_cached_row_groups: int = 2,
    ) -> None:
        req_cols = ("case_id", "viewport", "image_bytes", "html", "gt_output_json")
        self._reader = _LazyParquetReader(
            data_path=data_path,
            columns=None,
            required_columns=req_cols,
            max_samples=max_samples,
            seed=seed,
            shuffle=shuffle,
            max_cached_row_groups=max_cached_row_groups,
        )

    @property
    def shard_paths(self) -> list[Path]:
        return list(self._reader.shard_paths)

    def __len__(self) -> int:
        return len(self._reader)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [
                GRPOPromptRecord.from_row(self._reader.get_raw_row(i))
                for i in range(*index.indices(len(self)))
            ]
        return GRPOPromptRecord.from_row(self._reader.get_raw_row(index))

    def ordered_indices_for_epoch(self, epoch: int = 0) -> list[int]:
        return self._reader.ordered_indices_for_epoch(epoch=epoch)

    def clear_cache(self) -> None:
        self._reader.clear_cache()


def load_grpo_prompts(
    data_path: str | Path | Sequence[str | Path],
    *,
    max_samples: int | None = None,
    seed: int = 42,
    shuffle: bool = True,
    max_cached_row_groups: int = 2,
) -> ParquetGRPOPrompts:
    """Load GRPO prompts lazily from one or more Parquet shards without RAM explosion."""
    return ParquetGRPOPrompts(
        data_path=data_path,
        max_samples=max_samples,
        seed=seed,
        shuffle=shuffle,
        max_cached_row_groups=max_cached_row_groups,
    )


# ---------------------------------------------------------------------------
# Multimodal Chat Formatting & Assistant-Only Label Masking
# ---------------------------------------------------------------------------


def decode_image_bytes(image_bytes: bytes) -> Image.Image:
    """Decode JPEG/PNG/WebP bytes into a canonical RGB PIL Image."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        return img.convert("RGB")


def _extract_field(row: Mapping[str, Any] | SFTRecord | GRPOPromptRecord, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def build_sft_messages(
    row: Mapping[str, Any] | SFTRecord | GRPOPromptRecord,
    *,
    include_assistant: bool = True,
    pil_image: Image.Image | None = None,
) -> list[dict[str, Any]]:
    """Format exact multimodal chat messages matching pixelcritic.runtime.backends 100%.

    Produces ``[system, user(image + audit_prompt), assistant(assistant_text)]`` when
    ``include_assistant=True``, or ``[system, user]`` for prompt-only tokenization / GRPO.
    """
    viewport = str(_extract_field(row, "viewport"))
    mode_raw = str(_extract_field(row, "mode", "FAST"))
    mode: AuditMode = mode_raw  # type: ignore[assignment]
    dom_mode = str(_extract_field(row, "dom_mode", "full"))
    dom_json_raw = _extract_field(row, "dom_json", None)

    if dom_mode == "vision_only" or dom_json_raw is None or not str(dom_json_raw).strip():
        effective_dom_json: str | None = None
    else:
        effective_dom_json = str(dom_json_raw)

    if pil_image is None:
        img_bytes = _extract_field(row, "image_bytes")
        if img_bytes is None:
            raise ValueError("Row must include 'image_bytes' when pil_image is not supplied")
        pil_image = decode_image_bytes(bytes(img_bytes))

    sys_prompt = system_prompt_for_mode(mode)
    user_prompt = build_audit_prompt(viewport, effective_dom_json, mode=mode)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]

    if include_assistant:
        assistant_text = _extract_field(row, "assistant_text", "")
        if assistant_text is None:
            raise ValueError("Row 'assistant_text' cannot be None when include_assistant=True")
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": str(assistant_text)}]}
        )

    return messages


def apply_chat_template_compat(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    mode: AuditMode = "FAST",
    enable_thinking_in_fast: bool = False,
) -> str:
    """Apply HF processor chat template with Qwen3.5 ``enable_thinking=False`` compatibility."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if mode == "FAST" and not enable_thinking_in_fast:
        try:
            return str(processor.apply_chat_template(messages, enable_thinking=False, **kwargs))
        except TypeError:
            pass
    return str(processor.apply_chat_template(messages, **kwargs))


def find_subsequence_last(seq: Sequence[int], pattern: Sequence[int]) -> int | None:
    """Return the start index of the last occurrence of ``pattern`` inside ``seq``, or None."""
    n = len(seq)
    m = len(pattern)
    if m == 0 or m > n:
        return None
    for idx in range(n - m, -1, -1):
        if all(int(seq[idx + j]) == int(pattern[j]) for j in range(m)):
            return idx
    return None


def compute_prompt_length_verified(
    full_ids: Sequence[int],
    prompt_ids: Sequence[int],
    *,
    assistant_header_ids: Sequence[int] | None = None,
) -> int:
    """Verify and return the exact token offset where assistant completion begins.

    Compares prompt-only tokenization against full conversation tokenization and
    optionally cross-checks the Qwen3-VL / Qwen3.5 ``<|im_start|>assistant\\n`` header.
    """
    full_list = [int(x) for x in full_ids]
    prompt_list = [int(x) for x in prompt_ids]
    p_len = len(prompt_list)
    f_len = len(full_list)

    if p_len == 0:
        raise ValueError("prompt_ids must be non-empty")
    if p_len > f_len:
        raise ValueError(f"prompt_ids length ({p_len}) exceeds full_ids length ({f_len})")

    # Exact prefix match (the standard case for Qwen3-VL / Qwen3.5 chat templates).
    if full_list[:p_len] == prompt_list:
        if assistant_header_ids:
            hdr = [int(x) for x in assistant_header_ids]
            hdr_pos = find_subsequence_last(prompt_list, hdr)
            if hdr_pos is None:
                raise ValueError(
                    "Verified prompt_ids does not contain expected assistant header token sequence"
                )
        return p_len

    # Fallback: locate exact longest common prefix and verify assistant header boundary.
    lcp = 0
    limit = min(p_len, f_len)
    while lcp < limit and full_list[lcp] == prompt_list[lcp]:
        lcp += 1

    if assistant_header_ids:
        hdr = [int(x) for x in assistant_header_ids]
        # Search within the prompt region of full_ids so assistant body text cannot spoof it.
        search_window = full_list[: min(f_len, p_len + len(hdr) + 8)]
        hdr_pos = find_subsequence_last(search_window, hdr)
        if hdr_pos is not None:
            header_end = hdr_pos + len(hdr)
            return max(lcp, header_end)

    # Require substantial prefix alignment if no explicit header was found.
    if lcp < max(1, p_len - 2):
        raise ValueError(
            f"Prompt tokenization diverges from full tokenization at token {lcp} "
            f"(prompt_len={p_len}, full_len={f_len})"
        )
    return lcp


def _mask_single_row(
    row: Sequence[int],
    prompt_len: int,
    pad_token_id: int | None,
) -> list[int]:
    if prompt_len < 0:
        raise ValueError(f"prompt_len must be >= 0, got {prompt_len}")

    seq_len = len(row)
    labels = [IGNORE_INDEX] * seq_len

    # Automatically support both right-padded (left_pad == 0) and left-padded batches.
    left_pad = 0
    if pad_token_id is not None:
        while left_pad < seq_len and int(row[left_pad]) == int(pad_token_id):
            left_pad += 1

    start_idx = left_pad + prompt_len
    for pos in range(start_idx, seq_len):
        tok = int(row[pos])
        if pad_token_id is not None and tok == int(pad_token_id):
            labels[pos] = IGNORE_INDEX
        else:
            labels[pos] = tok
    return labels


def mask_assistant_labels(
    input_ids: Any,
    prompt_lengths: int | Sequence[int],
    pad_token_id: int | None = None,
) -> Any:
    """Mask system, user, image, header, and pad tokens strictly to -100.

    Pure-Python / NumPy / PyTorch-agnostic helper returning the same container type
    as ``input_ids`` (1D or 2D ``list``, ``np.ndarray``, or ``torch.Tensor``).
    """
    is_torch = type(input_ids).__module__.startswith("torch")
    is_numpy = isinstance(input_ids, np.ndarray)

    if is_torch:
        device = input_ids.device
        torch_mod = __import__("torch")
        arr = input_ids.detach().cpu().tolist()
        is_1d = input_ids.ndim == 1
    elif is_numpy:
        arr = input_ids.tolist()
        is_1d = input_ids.ndim == 1
    elif isinstance(input_ids, Sequence):
        if len(input_ids) == 0:
            return []
        is_1d = not isinstance(input_ids[0], (list, tuple, np.ndarray))
        arr = list(input_ids)
    else:
        raise TypeError(f"Unsupported input_ids type: {type(input_ids).__name__}")

    if is_1d:
        if isinstance(prompt_lengths, int):
            p_len = prompt_lengths
        elif isinstance(prompt_lengths, Sequence) and len(prompt_lengths) == 1:
            p_len = int(prompt_lengths[0])
        else:
            raise ValueError("1D input_ids requires an int or length-1 prompt_lengths")
        masked: Any = _mask_single_row(arr, p_len, pad_token_id)
    else:
        if isinstance(prompt_lengths, int):
            lengths = [prompt_lengths] * len(arr)
        else:
            lengths = [int(x) for x in prompt_lengths]
        if len(lengths) != len(arr):
            raise ValueError(
                f"Batch size mismatch: {len(arr)} sequences vs {len(lengths)} prompt_lengths"
            )
        masked = [_mask_single_row(row, p_len, pad_token_id) for row, p_len in zip(arr, lengths)]

    if is_torch:
        return torch_mod.tensor(masked, dtype=torch_mod.long, device=device)
    if is_numpy:
        return np.asarray(masked, dtype=np.int64)
    return masked


# ---------------------------------------------------------------------------
# Dynamic LoRA Target Discovery & Vision Freezing
# ---------------------------------------------------------------------------


def _is_linear_module(module: Any) -> bool:
    cls_name = type(module).__name__
    if cls_name in {"Linear", "Linear4bit", "Linear8bitLt", "MockLinear"}:
        return True
    return hasattr(module, "in_features") and hasattr(module, "out_features")


def _is_projector_path(parts: Sequence[str]) -> bool:
    """Return True if module path belongs to a multimodal projector / merger (not ViT blocks)."""
    if any(seg in _VISION_ENCODER_BLOCK_SEGMENTS for seg in parts):
        return False
    for seg in parts[:-1]:
        if seg in _PROJECTOR_SEGMENTS or "merger" in seg or "projector" in seg:
            return True
    return False


def _is_frozen_vision_path(parts: Sequence[str]) -> bool:
    """Return True if module path lies inside the frozen vision encoder backbone."""
    if _is_projector_path(parts):
        return False
    return any(seg in _VISION_ROOT_SEGMENTS for seg in parts[:-1])


def resolve_lora_target_modules(
    model: Any,
    *,
    train_projector: bool = True,
    freeze_vision_encoder: bool = True,
) -> list[str]:
    """Dynamically resolve exact full module paths for multimodal + LLM LoRA.

    Includes:
    - All LLM linear projections (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``,
      ``gate_proj``, ``up_proj``, ``down_proj``, plus Qwen3.5 ``in_proj_*`` / ``out_proj``).
    - Multimodal projector / merger linear layers (``visual.merger.*``,
      ``deepstack_merger_list.*``, ``multi_modal_projector.*``) when ``train_projector=True``.

    Strictly excludes:
    - Frozen vision encoder modules (``visual.blocks.*``, ``vision_tower.*``,
      ``visual.patch_embed.*``, ``vision_model.*``) when ``freeze_vision_encoder=True``.
    - Output/embedding heads (``lm_head``, ``embed_tokens``).

    Returns exact full module names so PEFT never leaks LoRA onto vision blocks sharing
    identical leaf names (such as Qwen3-VL ``linear_fc1`` / ``linear_fc2``).
    """
    targets: list[str] = []
    seen: set[str] = set()

    for name, module in model.named_modules():
        if not name or not _is_linear_module(module):
            continue
        parts = name.split(".")
        leaf = parts[-1]
        if leaf in _EXCLUDED_LEAF_NAMES:
            continue

        if _is_projector_path(parts):
            if train_projector and name not in seen:
                targets.append(name)
                seen.add(name)
            continue

        if _is_frozen_vision_path(parts):
            if freeze_vision_encoder:
                continue
            if name not in seen:
                targets.append(name)
                seen.add(name)
            continue

        is_llm_proj = leaf in _LLM_EXACT_PROJECTIONS or leaf.startswith("in_proj_")
        if is_llm_proj and name not in seen:
            targets.append(name)
            seen.add(name)

    return targets


def freeze_vision_encoder_params(model: Any) -> int:
    """Explicitly freeze all parameters inside the vision encoder backbone (excluding mergers)."""
    frozen_count = 0
    for name, param in model.named_parameters():
        parts = name.split(".")
        if _is_frozen_vision_path(parts):
            if getattr(param, "requires_grad", False):
                param.requires_grad = False
                frozen_count += 1
    return frozen_count


# ---------------------------------------------------------------------------
# LR Scheduling & Preemption-Proof Checkpoint / Mirror Utilities
# ---------------------------------------------------------------------------


def compute_cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
) -> float:
    """Linear warmup followed by cosine decay down to ``base_lr * min_lr_ratio``."""
    if total_steps <= 0:
        return float(base_lr)
    step = max(0, min(step, total_steps))
    if warmup_steps > 0 and step < warmup_steps:
        return float(base_lr) * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * (float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine)


def _is_valid_checkpoint_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return (path / "trainer_state.json").is_file() or (path / "adapter_config.json").is_file()


def list_checkpoints(directory: str | Path | None) -> list[tuple[int, Path]]:
    """Return sorted list of ``(step, path)`` for completed ``checkpoint-<step>`` dirs."""
    if directory is None:
        return []
    root = Path(directory)
    if not root.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in root.iterdir():
        match = _CHECKPOINT_DIR_RE.fullmatch(child.name)
        if match and _is_valid_checkpoint_dir(child):
            found.append((int(match.group(1)), child))
    found.sort(key=lambda item: item[0])
    return found


def find_latest_checkpoint(
    output_dir: str | Path,
    sync_dir: str | Path | None = None,
) -> Path | None:
    """Find the highest-step completed ``checkpoint-*`` across ``output_dir`` and ``sync_dir``."""
    candidates: dict[int, Path] = {}
    # Load sync_dir first so output_dir wins ties (faster local SSD read).
    for step, path in list_checkpoints(sync_dir):
        candidates[step] = path
    for step, path in list_checkpoints(output_dir):
        candidates[step] = path
    if not candidates:
        return None
    best_step = max(candidates.keys())
    return candidates[best_step]


def prune_old_checkpoints(directory: str | Path, keep_last: int) -> list[Path]:
    """Remove older ``checkpoint-*`` directories keeping only the newest ``keep_last``."""
    if keep_last <= 0:
        return []
    ckpts = list_checkpoints(directory)
    if len(ckpts) <= keep_last:
        return []
    removed: list[Path] = []
    for _, old_path in ckpts[:-keep_last]:
        shutil.rmtree(old_path, ignore_errors=True)
        removed.append(old_path)
    return removed


def append_jsonl_atomic(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append one compact JSON record to a JSONL file and flush immediately."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), ensure_ascii=False) + "\n"
    with target.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".tmp-{dst.name}-", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_mirror_checkpoint(
    ckpt_dir: str | Path,
    sync_dir: str | Path,
    *,
    metrics_path: str | Path | None = None,
    keep_last: int | None = None,
) -> Path:
    """Atomically mirror a completed checkpoint directory and metrics.jsonl to ``sync_dir``."""
    src_dir = Path(ckpt_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {src_dir}")

    dst_root = Path(sync_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    final_dst = dst_root / src_dir.name
    tmp_dst = dst_root / f".tmp-{src_dir.name}-{os.getpid()}"
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst)

    shutil.copytree(src_dir, tmp_dst)
    if final_dst.exists():
        backup = dst_root / f".old-{src_dir.name}-{os.getpid()}"
        if backup.exists():
            shutil.rmtree(backup)
        os.replace(final_dst, backup)
        try:
            os.replace(tmp_dst, final_dst)
        except Exception:
            os.replace(backup, final_dst)
            raise
        shutil.rmtree(backup, ignore_errors=True)
    else:
        os.replace(tmp_dst, final_dst)

    if metrics_path is not None:
        m_src = Path(metrics_path)
        if m_src.is_file():
            _atomic_copy_file(m_src, dst_root / m_src.name)

    # Atomically update latest.json pointer in sync_dir.
    latest_payload = {"checkpoint": src_dir.name}
    state_file = src_dir / "trainer_state.json"
    if state_file.is_file():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(state, dict) and "step" in state:
                latest_payload["step"] = state["step"]
        except json.JSONDecodeError:
            pass
    fd, tmp_latest = tempfile.mkstemp(prefix=".tmp-latest-", dir=str(dst_root))
    os.close(fd)
    try:
        Path(tmp_latest).write_text(json.dumps(latest_payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_latest, dst_root / "latest.json")
    finally:
        if Path(tmp_latest).exists():
            Path(tmp_latest).unlink(missing_ok=True)

    if keep_last is not None and keep_last > 0:
        prune_old_checkpoints(dst_root, keep_last)

    return final_dst


# ---------------------------------------------------------------------------
# Lazy HuggingFace VLM Model & Processor Loader (GPU Training / Merge)
# ---------------------------------------------------------------------------


def load_vlm_model_and_processor(
    model_id: str,
    *,
    dtype: str = "bfloat16",
    attn_implementation: str | None = "sdpa",
    trust_remote_code: bool = False,
    min_pixels: int | None = None,
    max_pixels: int | None = 501760,
    device_map: str | dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Load a Qwen3-VL / Qwen3.5 VLM and AutoProcessor with clean transformers v4/v5 fallback."""
    try:
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "VLM training/export requires 'torch' and 'transformers'. "
            "Install extras with: pip install 'pixelcritic[train]'"
        ) from exc

    dtype_map: dict[str, Any] = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(dtype_map)}")
    resolved_dtype = dtype_map[dtype]

    proc_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if min_pixels is not None:
        proc_kwargs["min_pixels"] = int(min_pixels)
    if max_pixels is not None:
        proc_kwargs["max_pixels"] = int(max_pixels)
    processor = transformers.AutoProcessor.from_pretrained(model_id, **proc_kwargs)

    candidate_classes = [
        getattr(transformers, name, None)
        for name in (
            "AutoModelForImageTextToText",
            "Qwen3VLForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "AutoModelForVision2Seq",
        )
    ]
    candidate_classes = [cls for cls in candidate_classes if cls is not None]
    if not candidate_classes:
        raise RuntimeError("Installed transformers lacks multimodal conditional generation classes")

    attn_candidates: list[str | None] = [attn_implementation]
    if attn_implementation == "flash_attention_2":
        attn_candidates.append("sdpa")
    if None not in attn_candidates:
        attn_candidates.append(None)

    last_exc: Exception | None = None
    for attn_impl in attn_candidates:
        model_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if device_map is not None:
            model_kwargs["device_map"] = device_map
        if attn_impl is not None:
            model_kwargs["attn_implementation"] = attn_impl

        for model_cls in candidate_classes:
            try:
                try:
                    model = model_cls.from_pretrained(
                        model_id, dtype=resolved_dtype, **model_kwargs
                    )
                except TypeError:
                    model = model_cls.from_pretrained(
                        model_id, torch_dtype=resolved_dtype, **model_kwargs
                    )
                return model, processor
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue

    raise RuntimeError(f"Failed to load VLM {model_id!r}: {last_exc}") from last_exc


__all__ = [
    "GRPO_EXTRA_COLUMNS",
    "GRPO_REQUIRED_COLUMNS",
    "GRPOPromptRecord",
    "IGNORE_INDEX",
    "ParquetGRPOPrompts",
    "ParquetSFTSamples",
    "SFTRecord",
    "SFT_REQUIRED_COLUMNS",
    "append_jsonl_atomic",
    "apply_chat_template_compat",
    "atomic_mirror_checkpoint",
    "build_sft_messages",
    "compute_cosine_lr",
    "compute_prompt_length_verified",
    "decode_image_bytes",
    "discover_parquet_files",
    "find_latest_checkpoint",
    "find_subsequence_last",
    "freeze_vision_encoder_params",
    "list_checkpoints",
    "load_grpo_prompts",
    "load_training_config",
    "load_vlm_model_and_processor",
    "mask_assistant_labels",
    "prune_old_checkpoints",
    "resolve_lora_target_modules",
]
