# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Baseline-aware PR regression diff engine for PixelCritic CI/CD workflows.

Enables adopting PixelCritic immediately on messy legacy websites (e.g., pages with
hundreds of pre-existing contrast or touch-target issues) by fingerprinting defects
stably across minor layout jitter and failing CI strictly on NEW PR regressions.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASELINE_SCHEMA_VERSION = "1.0"
MAX_TEXT_PREFIX_CHARS = 32

# Subjective craft/anti-slop categories are non-blocking in default CI strict mode
# unless `--include-taste` / `include_taste=True` is explicitly requested.
DEFAULT_NON_BLOCKING_TASTE_CATEGORIES: frozenset[str] = frozenset(
    {
        "ai_slop_card_or_badge_confetti",
        "weak_visual_hierarchy",
        "typography_hierarchy_collapse",
        "cramped_spacing_or_dead_void",
        "material_or_palette_clash",
    }
)

_PC_ID_ATTR_RE = re.compile(r"""\[data-pc-id\s*=\s*['"][^'"]+['"]\]""")
_COMBINATOR_RE = re.compile(r"\s*([>+~])\s*")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class BaselineEntry:
    """Single fingerprinted defect recorded in a versioned baseline snapshot."""

    fingerprint: str
    category: str
    severity: str
    viewport: str
    selector: str
    text_prefix: str = ""
    bbox_1000: tuple[int, int, int, int] | None = None
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "fingerprint": self.fingerprint,
            "category": self.category,
            "severity": self.severity,
            "viewport": self.viewport,
            "selector": self.selector,
            "text_prefix": self.text_prefix,
        }
        if self.bbox_1000 is not None:
            payload["bbox_1000"] = list(self.bbox_1000)
        if self.explanation:
            payload["explanation"] = self.explanation
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineEntry:
        raw_bbox = data.get("bbox_1000")
        bbox: tuple[int, int, int, int] | None = None
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            bbox = (int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3]))
        fp = str(data.get("fingerprint") or "").strip()
        if not fp:
            fp = make_defect_fingerprint(data)
        return cls(
            fingerprint=fp,
            category=str(data.get("category", "")).strip().lower(),
            severity=str(data.get("severity", "major")).strip().lower(),
            viewport=str(data.get("viewport", "desktop")).strip().lower(),
            selector=str(data.get("selector", "")).strip(),
            text_prefix=str(data.get("text_prefix", "")).strip(),
            bbox_1000=bbox,
            explanation=str(data.get("explanation", "")).strip(),
        )


@dataclass(frozen=True)
class BaselineSnapshot:
    """Versioned baseline snapshot saved to disk for PR regression diffing."""

    schema_version: str
    created_at: str
    url: str
    viewport: str
    entries: tuple[BaselineEntry, ...]

    @property
    def defect_count(self) -> int:
        return len(self.entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "url": self.url,
            "viewport": self.viewport,
            "defect_count": len(self.entries),
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineSnapshot:
        version = str(data.get("schema_version", "")).strip()
        if version != BASELINE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported baseline schema_version {version!r}; expected {BASELINE_SCHEMA_VERSION!r}"
            )
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("Baseline JSON must contain an 'entries' list")
        entries = tuple(
            BaselineEntry.from_dict(item) for item in raw_entries if isinstance(item, dict)
        )
        return cls(
            schema_version=version,
            created_at=str(data.get("created_at", "")),
            url=str(data.get("url", "")),
            viewport=str(data.get("viewport", "")),
            entries=entries,
        )


@dataclass(frozen=True)
class BaselineDiff:
    """Result of comparing current defects against a saved baseline snapshot."""

    new_defects: list[dict[str, Any]]
    existing_defects: list[dict[str, Any]]
    fixed_defects: list[dict[str, Any]]
    ignored_defects: list[dict[str, Any]]
    ignored_categories: tuple[str, ...]
    exit_code: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "new_defects": list(self.new_defects),
            "existing_defects": list(self.existing_defects),
            "fixed_defects": list(self.fixed_defects),
            "ignored_defects": list(self.ignored_defects),
            "ignored_categories": list(self.ignored_categories),
            "new_count": len(self.new_defects),
            "existing_count": len(self.existing_defects),
            "fixed_count": len(self.fixed_defects),
            "ignored_count": len(self.ignored_defects),
            "exit_code": self.exit_code,
        }

    def summary(self) -> str:
        status = "FAIL" if self.exit_code != 0 else "PASS"
        noun = "regression" if len(self.new_defects) == 1 else "regressions"
        return (
            f"{len(self.new_defects)} new {noun} "
            f"({len(self.existing_defects)} existing, {len(self.fixed_defects)} fixed, "
            f"{len(self.ignored_defects)} ignored) -> {status}"
        )


def _coerce_defect_dict(defect: Any) -> dict[str, Any]:
    """Convert DefectItem, DetectedDefect, GroundedDefect, BaselineEntry, or dict to dict."""
    if isinstance(defect, BaselineEntry):
        return defect.to_dict()
    if hasattr(defect, "model_dump") and callable(defect.model_dump):
        return dict(defect.model_dump())
    if hasattr(defect, "to_dict") and callable(defect.to_dict):
        return dict(defect.to_dict())
    if isinstance(defect, dict):
        return dict(defect)
    # Support plain dataclasses such as oracle DetectedDefect without to_dict().
    if hasattr(defect, "__dataclass_fields__"):
        return {field_name: getattr(defect, field_name) for field_name in defect.__dataclass_fields__}
    raise TypeError(f"Unsupported defect object type: {type(defect).__name__}")


def _canonicalize_selector(raw_selector: str) -> str:
    sel = raw_selector.strip()
    if not sel:
        return ""
    # Strip volatile runtime data-pc-id handles when accompanied by a structural selector.
    stripped = _PC_ID_ATTR_RE.sub("", sel).strip()
    if stripped:
        sel = stripped
    sel = _COMBINATOR_RE.sub(r" \1 ", sel)
    sel = _WHITESPACE_RE.sub(" ", sel).strip()
    return sel


def _normalize_text_prefix(raw_text: str) -> str:
    collapsed = _WHITESPACE_RE.sub(" ", raw_text.strip().lower())
    return collapsed[:MAX_TEXT_PREFIX_CHARS]


def make_defect_fingerprint(defect: Any) -> str:
    """Compute a stable SHA-1 semantic fingerprint over
    (category, canonical_selector_or_group, viewport, normalized_text_prefix).

    Intentionally excludes raw pixel coordinates so +/-4px layout jitter never causes
    false-positive CI regressions while genuinely new defects get distinct keys.
    """
    d = _coerce_defect_dict(defect)
    category = str(d.get("category", "")).strip().lower()
    raw_sel = (
        d.get("group_selector")
        or d.get("selector")
        or d.get("element_signature")
        or ""
    )
    canonical_sel = _canonicalize_selector(str(raw_sel))
    viewport = str(d.get("viewport") or "desktop").strip().lower()
    raw_txt = str(d.get("text_prefix") or d.get("text") or d.get("txt") or "")
    text_prefix = _normalize_text_prefix(raw_txt)

    canonical_key = f"{category}|{canonical_sel}|{viewport}|{text_prefix}"
    digest = hashlib.sha1(canonical_key.encode("utf-8")).hexdigest()[:16]
    return f"{category}:{viewport}:{digest}"


def _to_baseline_entry(defect: Any, default_viewport: str = "") -> BaselineEntry:
    d = _coerce_defect_dict(defect)
    if default_viewport and not d.get("viewport"):
        d["viewport"] = default_viewport
    raw_bbox = d.get("bbox_1000")
    bbox: tuple[int, int, int, int] | None = None
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        bbox = (int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3]))
    raw_txt = str(d.get("text_prefix") or d.get("text") or d.get("txt") or "")
    return BaselineEntry(
        fingerprint=make_defect_fingerprint(d),
        category=str(d.get("category", "")).strip().lower(),
        severity=str(d.get("severity", "major")).strip().lower(),
        viewport=str(d.get("viewport") or default_viewport or "desktop").strip().lower(),
        selector=_canonicalize_selector(
            str(d.get("group_selector") or d.get("selector") or d.get("element_signature") or "")
        ),
        text_prefix=_normalize_text_prefix(raw_txt),
        bbox_1000=bbox,
        explanation=str(d.get("explanation", "")).strip(),
    )


def save_baseline(
    path: Path | str,
    defects: Sequence[Any],
    *,
    url: str = "",
    viewport: str = "",
) -> BaselineSnapshot:
    """Persist a versioned baseline JSON file from a list of defects."""
    entries = tuple(_to_baseline_entry(d, default_viewport=viewport) for d in defects)
    snapshot = BaselineSnapshot(
        schema_version=BASELINE_SCHEMA_VERSION,
        created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        url=url,
        viewport=viewport,
        entries=entries,
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(snapshot.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return snapshot


def load_baseline(path: Path | str) -> BaselineSnapshot:
    """Load and validate a versioned baseline JSON file."""
    src_path = Path(path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Baseline file not found: {src_path}")
    raw = json.loads(src_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Baseline file must contain a JSON object")
    return BaselineSnapshot.from_dict(raw)


def _extract_baseline_entries(
    baseline: BaselineSnapshot | dict[str, Any] | Sequence[Any] | None,
) -> list[BaselineEntry]:
    if baseline is None:
        return []
    if isinstance(baseline, BaselineSnapshot):
        return list(baseline.entries)
    if isinstance(baseline, dict):
        if "entries" in baseline:
            return list(BaselineSnapshot.from_dict(baseline).entries)
        if "defects" in baseline and isinstance(baseline["defects"], list):
            return [_to_baseline_entry(d) for d in baseline["defects"]]
        raise ValueError("Baseline dict must contain either 'entries' or 'defects'")
    return [_to_baseline_entry(d) for d in baseline]


def diff_against_baseline(
    current_defects: Sequence[Any],
    baseline: BaselineSnapshot | dict[str, Any] | Sequence[Any] | None,
    *,
    ignore_categories: Collection[str] | None = None,
    include_taste: bool = False,
) -> BaselineDiff:
    """Compare current defects against a saved baseline using multiset fingerprint matching.

    Returns new_defects (blocking PR regressions), existing_defects (pre-existing debt),
    fixed_defects (resolved since baseline), ignored_defects (non-blocking taste/ignored
    categories), and exit_code (1 iff len(new_defects) > 0, else 0).
    """
    if ignore_categories is not None:
        effective_ignored = frozenset(str(c).strip().lower() for c in ignore_categories)
    elif include_taste:
        effective_ignored = frozenset()
    else:
        effective_ignored = DEFAULT_NON_BLOCKING_TASTE_CATEGORIES

    baseline_entries = _extract_baseline_entries(baseline)
    baseline_buckets: dict[str, list[dict[str, Any]]] = {}
    for entry in baseline_entries:
        if entry.category in effective_ignored:
            continue
        baseline_buckets.setdefault(entry.fingerprint, []).append(entry.to_dict())

    new_defects: list[dict[str, Any]] = []
    existing_defects: list[dict[str, Any]] = []
    ignored_defects: list[dict[str, Any]] = []

    for raw_defect in current_defects:
        d = _coerce_defect_dict(raw_defect)
        category = str(d.get("category", "")).strip().lower()
        fp = make_defect_fingerprint(d)
        enriched = {**d, "fingerprint": fp}

        if category in effective_ignored:
            ignored_defects.append(enriched)
            continue

        bucket = baseline_buckets.get(fp)
        if bucket:
            bucket.pop(0)
            existing_defects.append(enriched)
        else:
            new_defects.append(enriched)

    fixed_defects: list[dict[str, Any]] = []
    for remaining_list in baseline_buckets.values():
        fixed_defects.extend(remaining_list)

    exit_code = 1 if len(new_defects) > 0 else 0
    return BaselineDiff(
        new_defects=new_defects,
        existing_defects=existing_defects,
        fixed_defects=fixed_defects,
        ignored_defects=ignored_defects,
        ignored_categories=tuple(sorted(effective_ignored)),
        exit_code=exit_code,
    )


__all__ = [
    "BASELINE_SCHEMA_VERSION",
    "BaselineDiff",
    "BaselineEntry",
    "BaselineSnapshot",
    "DEFAULT_NON_BLOCKING_TASTE_CATEGORIES",
    "diff_against_baseline",
    "load_baseline",
    "make_defect_fingerprint",
    "save_baseline",
]
