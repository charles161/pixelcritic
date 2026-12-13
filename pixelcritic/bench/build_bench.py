# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Reproducible 500-case PixelCritic-Bench v1.0 builder, split lock, and SHA-256 freezer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from playwright.sync_api import Page

from pixelcritic.bench.templates import (
    HARD_NEGATIVE_FAMILIES,
    STANDARD_FAMILIES,
    TEMPLATE_FAMILIES,
    render_template,
)
from pixelcritic.bench.wild_seeds import (
    BENCH_WILD_FAMILY_IDS,
    TRAIN_WILD_FAMILY_IDS,
    WILD_SEED_FAMILIES,
    render_wild_seed,
)
from pixelcritic.data_factory.dedup_pack import (
    ContaminationFirewall,
    compute_minhash,
    compute_phash64,
    extract_dom_tag_trigrams,
    hamming_distance,
    phash_hex,
)
from pixelcritic.data_factory.mutators import (
    apply_and_verify_mutation,
    are_categories_compatible,
    compose_mutations,
    inspect_clean_dom,
    synthesize_wild_fix_patches,
)
from pixelcritic.dom_pruner import MAX_DOM_BYTES, extract_pruned_dom
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import DetectedDefect, PageSnapshot, detect_defects
from pixelcritic.oracle.verifier import verify_css_patches_on_page
from pixelcritic.runtime.annotate import annotate_image, compute_bbox_mae
from pixelcritic.schema import (
    MAX_DEFECTS,
    MAX_EXPLANATION_CHARS,
    AuditScores,
    CSSPatch,
    DefectItem,
    PixelCriticOutput,
    ViewportKind,
)
from pixelcritic.taxonomy import CRAFT_CATEGORIES, STRUCTURAL_CATEGORIES

SCHEMA_VERSION = "1.0"
BENCH_NAME = "PixelCritic-Bench v1.0"

# Locked held-out synthetic benchmark families (3 standard + 3 hard negatives = 6 of 24).
BENCH_SYNTH_STANDARD_IDS: tuple[str, ...] = (
    "synth_saas_pricing",
    "synth_mobile_consumer",
    "synth_analytics_dash",
)
BENCH_SYNTH_HARDNEG_IDS: tuple[str, ...] = (
    "synth_hardneg_dark_terminal",
    "synth_hardneg_dense_fin_grid",
    "synth_hardneg_vivid_luxury",
)
BENCH_SYNTH_FAMILY_IDS: tuple[str, ...] = BENCH_SYNTH_STANDARD_IDS + BENCH_SYNTH_HARDNEG_IDS

# Generic open-source exclusion filter for optional external directories:
# skips natural-language prompt directories, personal honorifics, and private/client markers.
DEFAULT_EXTERNAL_EXCLUDE_PATTERNS: tuple[str, ...] = (
    r"^(?:build|design|create|make|hey)-",
    r"(?:^|-)dr-",
    r"(?:^|-)(?:private|personal|client|secret|internal|android|ios)(?:-|$)",
)

_EXT_LINK_RE = re.compile(
    r"""<link\b[^>]*\bhref\s*=\s*["']https?://[^"']+["'][^>]*>""",
    re.IGNORECASE,
)
_EXT_SCRIPT_TAG_RE = re.compile(
    r"""<script\b[^>]*>.*?</script>""",
    re.IGNORECASE | re.DOTALL,
)
_EXT_SCRIPT_SRC_RE = re.compile(
    r"""\bsrc\s*=\s*["']https?://""",
    re.IGNORECASE,
)
_EXT_IMG_SRC_RE = re.compile(
    r"""(<img\b[^>]*\bsrc\s*=\s*)(["'])https?://[^"']+\2""",
    re.IGNORECASE,
)
_HEAVY_SCRIPT_RE = re.compile(
    r"\b(?:requestAnimationFrame|setInterval|webgl|webgl2|importmap)\b|https?://",
    re.IGNORECASE,
)
_STRIP_SCRIPT_RE = re.compile(
    r"\b(?:webgl|webgl2|importmap)\b|https?://",
    re.IGNORECASE,
)
_LOCAL_USER_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+",
)
_WIN_USER_PATH_RE = re.compile(
    r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+",
)
_PLACEHOLDER_SVG_DATA_URI = (
    "data:image/svg+xml;base64,"
    "PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI2NDAiIGhlaWdodD0iNDAwIiB2aWV3Qm94PSIwIDAgNjQwIDQwMCI+PHJlY3Qgd2lkdGg9IjY0MCIgaGVpZ2h0PSI0MDAiIGZpbGw9IiNlNWU3ZWIiLz48L3N2Zz4="
)


@dataclass(frozen=True)
class FamilyEntry:
    """Single family record stored in split_lock.json."""

    family_id: str
    source_type: str  # "synthetic" | "wild_oss" | "wild_external"
    is_hard_negative: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "source_type": self.source_type,
            "is_hard_negative": self.is_hard_negative,
        }


@dataclass(frozen=True)
class ExternalFamilySeeds:
    """Runtime-only mapping from anonymized external family_id to local HTML file paths."""

    family_id: str
    html_files: tuple[Path, ...]


@dataclass(frozen=True)
class SplitLock:
    """Locked, strictly disjoint bench-vs-train family assignment."""

    schema_version: str
    created_utc: str
    bench_families: tuple[FamilyEntry, ...]
    train_families: tuple[FamilyEntry, ...]
    split_lock_sha256: str
    bench_external_seeds: dict[str, ExternalFamilySeeds]

    @property
    def bench_family_ids(self) -> set[str]:
        return {f.family_id for f in self.bench_families}

    @property
    def train_family_ids(self) -> set[str]:
        return {f.family_id for f in self.train_families}

    @property
    def overlap_count(self) -> int:
        return len(self.bench_family_ids & self.train_family_ids)

    @property
    def bench_ratio(self) -> float:
        total = len(self.bench_families) + len(self.train_families)
        return round(len(self.bench_families) / total, 4) if total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "created_utc": self.created_utc,
            "bench_family_count": len(self.bench_families),
            "train_family_count": len(self.train_families),
            "bench_ratio": self.bench_ratio,
            "overlap_count": self.overlap_count,
            "bench_families": [f.to_dict() for f in self.bench_families],
            "train_families": [f.to_dict() for f in self.train_families],
            "split_lock_sha256": self.split_lock_sha256,
        }


@dataclass(frozen=True)
class BuiltCase:
    """Materialized, verified benchmark case ready for manifest serialization."""

    case_id: str
    partition: str
    family_id: str
    source_type: str
    viewport: ViewportKind
    html_rel: str
    image_rel: str
    dom_rel: str
    html_sha256: str
    image_sha256: str
    dom_sha256: str
    dom_bytes: int
    phash64: int
    dom_minhash: tuple[int, ...]
    is_hard_negative: bool
    taste_pair_id: str | None
    taste_rank_target: float | None
    primary_category: str | None
    roundtrip_verified: bool
    full_page_fixed: bool | None
    bbox_maes: dict[str, float]
    gt_output: PixelCriticOutput

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "partition": self.partition,
            "family_id": self.family_id,
            "source_type": self.source_type,
            "viewport": self.viewport,
            "html_path": self.html_rel,
            "image_path": self.image_rel,
            "dom_path": self.dom_rel,
            "html_sha256": self.html_sha256,
            "image_sha256": self.image_sha256,
            "dom_sha256": self.dom_sha256,
            "dom_bytes": self.dom_bytes,
            "phash64_hex": phash_hex(self.phash64),
            "is_hard_negative": self.is_hard_negative,
            "taste_pair_id": self.taste_pair_id,
            "taste_rank_target": self.taste_rank_target,
            "primary_category": self.primary_category,
            "roundtrip_verified": self.roundtrip_verified,
            "full_page_fixed": self.full_page_fixed,
            "bbox_maes": dict(self.bbox_maes),
            "gt_output": self.gt_output.model_dump(),
        }


# ---------------------------------------------------------------------------
# External Seed Discovery, Topic Normalization & Offline Sanitization
# ---------------------------------------------------------------------------


def normalize_external_topic(dir_name: str) -> str:
    """Normalize versioned external directory slugs into a canonical topic key.

    Ensures all iterations (e.g. ``<prefix>-v10-<topic>``, ``<prefix>-v13-fresh5-<topic>``,
    ``<prefix>-blind-<topic>``) collapse into one canonical topic so sibling versions
    never cross the train/bench boundary.
    """
    slug = dir_name.lower().strip()
    slug = re.sub(r"^[a-z0-9]+-(?:v\d+|blind)-", "", slug)

    prev = None
    while prev != slug:
        prev = slug
        slug = re.sub(r"^(?:heldout|fresh\d+|proof\d+|exp|live|trial\d+|run\d+)-", "", slug)

    prev = None
    while prev != slug:
        prev = slug
        slug = re.sub(r"-(?:blind|live|r\d+|v\d+)$", "", slug)

    parts = [tok for tok in slug.split("-") if tok]
    if len(parts) >= 3 and parts[0] in parts[1:]:
        parts = parts[1:]
    if len(parts) >= 3 and parts[0] == "smart":
        parts = parts[1:]
    return "-".join(parts) if parts else dir_name.lower().strip()


def anonymize_external_topic(canonical_topic: str) -> str:
    """Hash a canonical topic slug into an opaque anonymized ``wild_ext_<hex10>`` ID."""
    digest = hashlib.sha256(f"pixelcritic-ext-v1:{canonical_topic}".encode("utf-8")).hexdigest()
    return f"wild_ext_{digest[:10]}"


def sanitize_external_html(html: str) -> str:
    """Make an external HTML document deterministic, offline-safe, and path-hygienic."""
    cleaned = _EXT_LINK_RE.sub("", html)
    cleaned = _EXT_IMG_SRC_RE.sub(
        lambda m: f'{m.group(1)}"{_PLACEHOLDER_SVG_DATA_URI}"',
        cleaned,
    )

    def _clean_script(match: re.Match[str]) -> str:
        block = match.group(0)
        if _EXT_SCRIPT_SRC_RE.search(block):
            return ""
        if _STRIP_SCRIPT_RE.search(block):
            return ""
        if _HEAVY_SCRIPT_RE.search(block):
            block = re.sub(r"\brequestAnimationFrame\s*\(", "((cb)=>0)(", block)
            block = re.sub(r"\bsetInterval\s*\(", "((cb,t)=>0)(", block)
        return block

    cleaned = _EXT_SCRIPT_TAG_RE.sub(_clean_script, cleaned)
    cleaned = _LOCAL_USER_PATH_RE.sub("/workspace/demo", cleaned)
    cleaned = _WIN_USER_PATH_RE.sub("C:/workspace/demo", cleaned)
    return cleaned


def discover_external_families(
    extra_seed_dir: Path | None,
    exclude_patterns: Sequence[str] = DEFAULT_EXTERNAL_EXCLUDE_PATTERNS,
) -> list[ExternalFamilySeeds]:
    """Discover public external HTML families grouped by canonical topic and anonymized."""
    if extra_seed_dir is None:
        return []
    root = Path(extra_seed_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"External seed directory not found: {extra_seed_dir}")

    compiled_excludes = [re.compile(pat, re.IGNORECASE) for pat in exclude_patterns if pat]
    grouped: dict[str, list[Path]] = defaultdict(list)

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        if any(rx.search(entry.name) for rx in compiled_excludes):
            continue
        htmls = sorted(entry.rglob("*.html"))
        if not htmls:
            continue
        topic = normalize_external_topic(entry.name)
        grouped[topic].extend(htmls)

    # Merge single-word core topics with a uniquely matching compound topic
    # (e.g. "weather" + "not-boring-weather") so related topics stay in one split.
    topics = sorted(grouped.keys(), key=len)
    merge_map: dict[str, str] = {}
    for topic in topics:
        if len(topic) < 6 or "-" in topic:
            continue
        matches = [other for other in topics if other != topic and topic in other.split("-")]
        if len(matches) == 1:
            merge_map[matches[0]] = topic

    canonical_groups: dict[str, list[Path]] = defaultdict(list)
    for topic, files in grouped.items():
        canon = merge_map.get(topic, topic)
        canonical_groups[canon].extend(files)

    out: list[ExternalFamilySeeds] = []
    for canon, files in sorted(canonical_groups.items()):
        fam_id = anonymize_external_topic(canon)
        out.append(ExternalFamilySeeds(family_id=fam_id, html_files=tuple(sorted(files))))

    # Deterministic unbiased order by anonymized family hash
    out.sort(key=lambda item: item.family_id)
    return out


# ---------------------------------------------------------------------------
# Strict Template-Family Split Lock
# ---------------------------------------------------------------------------


def build_split_lock(
    extra_seed_dir: Path | None = None,
    exclude_patterns: Sequence[str] = DEFAULT_EXTERNAL_EXCLUDE_PATTERNS,
    external_bench_fraction: float = 0.15,
) -> SplitLock:
    """Create the deterministic, strictly disjoint bench-vs-train family split lock."""
    bench_synth_set = set(BENCH_SYNTH_FAMILY_IDS)
    bench_wild_set = set(BENCH_WILD_FAMILY_IDS)

    all_synth_ids = {f.family_id for f in TEMPLATE_FAMILIES}
    if not bench_synth_set.issubset(all_synth_ids):
        missing = sorted(bench_synth_set - all_synth_ids)
        raise ValueError(f"Unknown bench synthetic family IDs: {missing}")

    bench_entries: list[FamilyEntry] = []
    train_entries: list[FamilyEntry] = []

    # 1. Synthetic templates (24 total: 6 bench, 18 train)
    for fam in TEMPLATE_FAMILIES:
        entry = FamilyEntry(
            family_id=fam.family_id,
            source_type="synthetic",
            is_hard_negative=fam.is_hard_negative,
        )
        if fam.family_id in bench_synth_set:
            bench_entries.append(entry)
        else:
            train_entries.append(entry)

    # 2. Open-source wild realistic/stress families (12 total: 2 bench, 10 train)
    for fam in WILD_SEED_FAMILIES:
        entry = FamilyEntry(
            family_id=fam.family_id,
            source_type="wild_oss",
            is_hard_negative=False,
        )
        if fam.family_id in bench_wild_set:
            bench_entries.append(entry)
        else:
            train_entries.append(entry)

    # 3. Optional external seed families (~15% bench, ~85% train, opaque hashed IDs)
    ext_families = discover_external_families(
        extra_seed_dir=extra_seed_dir,
        exclude_patterns=exclude_patterns,
    )
    bench_external_seeds: dict[str, ExternalFamilySeeds] = {}
    if ext_families:
        n_ext_bench = max(1, round(len(ext_families) * external_bench_fraction))
        for idx, ext in enumerate(ext_families):
            entry = FamilyEntry(
                family_id=ext.family_id,
                source_type="wild_external",
                is_hard_negative=False,
            )
            if idx < n_ext_bench:
                bench_entries.append(entry)
                bench_external_seeds[ext.family_id] = ext
            else:
                train_entries.append(entry)

    bench_sorted = tuple(sorted(bench_entries, key=lambda e: e.family_id))
    train_sorted = tuple(sorted(train_entries, key=lambda e: e.family_id))

    overlap = {e.family_id for e in bench_sorted} & {e.family_id for e in train_sorted}
    assert len(overlap) == 0, f"Split lock overlap detected: {sorted(overlap)}"

    canonical_payload = {
        "bench_families": [e.to_dict() for e in bench_sorted],
        "train_families": [e.to_dict() for e in train_sorted],
    }
    lock_sha = hashlib.sha256(
        json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return SplitLock(
        schema_version=SCHEMA_VERSION,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        bench_families=bench_sorted,
        train_families=train_sorted,
        split_lock_sha256=lock_sha,
        bench_external_seeds=bench_external_seeds,
    )


# ---------------------------------------------------------------------------
# Artifact Writing & Ground-Truth Output Construction
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clamp_score(val: float, lo: float = 0.0, hi: float = 10.0) -> float:
    return round(max(lo, min(hi, float(val))), 1)


def _match_patch_for_defect(
    defect: DetectedDefect,
    patches: Sequence[CSSPatch],
    patch_categories: Sequence[str] | None = None,
) -> CSSPatch | None:
    """Find the best CSSPatch corresponding to a DetectedDefect."""
    if not patches:
        return None
    # 1. Exact selector match (prefer matching category if available)
    if patch_categories and len(patch_categories) == len(patches):
        for p, pc in zip(patches, patch_categories):
            if p.selector == defect.selector and pc == defect.category:
                return p
    for p in patches:
        if p.selector == defect.selector:
            return p
    # 2. Matching category
    if patch_categories and len(patch_categories) == len(patches):
        for p, pc in zip(patches, patch_categories):
            if pc == defect.category:
                return p
    # 3. Prefix/ancestor selector match
    for p in patches:
        if defect.selector.startswith(p.selector) or p.selector.startswith(defect.selector):
            return p
    return patches[0]


def _build_gt_output_from_defects(
    defects: Sequence[DetectedDefect],
    patches: Sequence[CSSPatch],
    scores: AuditScores,
    patch_categories: Sequence[str] | None = None,
) -> PixelCriticOutput | None:
    """Construct and strictly validate a PixelCriticOutput from detected defects + patches."""
    if len(defects) > MAX_DEFECTS:
        return None
    items: list[DefectItem] = []
    for idx, d in enumerate(defects, start=1):
        patch = _match_patch_for_defect(d, patches, patch_categories=patch_categories)
        if patch is None:
            return None
        explanation = d.explanation.strip()[:MAX_EXPLANATION_CHARS]
        if not explanation:
            explanation = f"Detected {d.category} on {d.selector}."
        try:
            item = DefectItem(
                id=f"d{idx}",
                category=d.category,  # type: ignore[arg-type]
                severity=d.severity,  # type: ignore[arg-type]
                viewport=d.viewport,  # type: ignore[arg-type]
                bbox_1000=d.bbox_1000,
                selector=d.selector,
                explanation=explanation,
                css_patch=patch,
            )
        except Exception:
            return None
        items.append(item)
    try:
        return PixelCriticOutput.from_unsorted(scores=scores, defects=items)
    except Exception:
        return None


def _persist_case_artifacts(
    *,
    artifacts_dir: Path,
    case_id: str,
    partition: str,
    family_id: str,
    source_type: str,
    viewport: ViewportKind,
    html: str,
    image_bytes: bytes,
    dom_json: str,
    is_hard_negative: bool,
    taste_pair_id: str | None,
    taste_rank_target: float | None,
    primary_category: str | None,
    roundtrip_verified: bool,
    full_page_fixed: bool | None,
    bbox_maes: dict[str, float],
    gt_output: PixelCriticOutput,
) -> BuiltCase:
    """Write HTML, JPEG, and <=2KB DOM JSON to artifacts_dir and return a hashed BuiltCase."""
    dom_bytes_raw = dom_json.encode("utf-8")
    assert len(dom_bytes_raw) <= MAX_DOM_BYTES, (
        f"{case_id}: pruned DOM exceeded {MAX_DOM_BYTES} bytes ({len(dom_bytes_raw)})"
    )
    # Re-validate gt_output cleanly through Pydantic v2
    validated_gt = PixelCriticOutput.model_validate(gt_output.model_dump())

    html_bytes = html.encode("utf-8")
    html_rel = f"html/{case_id}.html"
    image_rel = f"images/{case_id}.jpg"
    dom_rel = f"dom/{case_id}.json"

    for rel, raw in (
        (html_rel, html_bytes),
        (image_rel, image_bytes),
        (dom_rel, dom_bytes_raw),
    ):
        dest = artifacts_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    ph = compute_phash64(image_bytes)
    dom_mh = compute_minhash(extract_dom_tag_trigrams(html), num_perm=128)

    return BuiltCase(
        case_id=case_id,
        partition=partition,
        family_id=family_id,
        source_type=source_type,
        viewport=viewport,
        html_rel=html_rel,
        image_rel=image_rel,
        dom_rel=dom_rel,
        html_sha256=_sha256_bytes(html_bytes),
        image_sha256=_sha256_bytes(image_bytes),
        dom_sha256=_sha256_bytes(dom_bytes_raw),
        dom_bytes=len(dom_bytes_raw),
        phash64=ph,
        dom_minhash=dom_mh,
        is_hard_negative=is_hard_negative,
        taste_pair_id=taste_pair_id,
        taste_rank_target=taste_rank_target,
        primary_category=primary_category,
        roundtrip_verified=roundtrip_verified,
        full_page_fixed=full_page_fixed,
        bbox_maes=dict(bbox_maes),
        gt_output=validated_gt,
    )


# ---------------------------------------------------------------------------
# Live Playwright Worker Helpers for P1 / P2 / P3 / P4
# ---------------------------------------------------------------------------


def _run_verified_mutation_capture(
    pool: BrowserPool,
    clean_html: str,
    categories: Sequence[str],
    viewport: ViewportKind,
    variant: int,
    scores_override: AuditScores | None = None,
    min_mae: float = 3.5,
) -> dict[str, Any] | None:
    """Apply 1..3 mutations, verify round-trip + GT patch self-consistency, and capture assets."""
    cats = tuple(categories)

    def _fn(page: Page) -> dict[str, Any] | None:
        pool.load_html(page, clean_html, wait_ms=18)
        clean_snap = detect_defects(page, viewport=viewport)
        if len(clean_snap.defects) > 0:
            return None
        clean_png = page.screenshot(type="png", full_page=False)
        dom_info = inspect_clean_dom(page, viewport=viewport)

        spec = compose_mutations(
            clean_html=clean_html,
            categories=cats,
            viewport=viewport,
            variant=variant,
            dom_info=dom_info,
        )
        pool.load_html(page, spec.mutated_html, wait_ms=18)
        mut_snap = detect_defects(
            page,
            viewport=viewport,
            extra_selectors=spec.target_selectors,
        )
        if not mut_snap.defects or len(mut_snap.defects) > MAX_DEFECTS:
            return None

        defects_by_cat: dict[str, list[DetectedDefect]] = defaultdict(list)
        for d in mut_snap.defects:
            defects_by_cat[d.category].append(d)
        if any(c not in defects_by_cat for c in cats):
            return None

        cap = pool.capture_viewport(page, viewport=viewport, capture_full_png=True)
        assert cap.full_png_bytes is not None

        bbox_maes: dict[str, float] = {}
        for c in cats:
            maes = [
                round(compute_bbox_mae(clean_png, cap.full_png_bytes, d.bbox_1000), 3)
                for d in defects_by_cat[c]
            ]
            min_cat_mae = min(maes)
            bbox_maes[c] = min_cat_mae
            if min_cat_mae <= min_mae:
                return None

        scores = scores_override or AuditScores(
            visual_craft=_clamp_score(mut_snap.scores.get("visual_craft", 6.0)),
            usability_a11y=_clamp_score(mut_snap.scores.get("usability_a11y", 5.5)),
            anti_slop=_clamp_score(mut_snap.scores.get("anti_slop", 8.0)),
        )
        gt_out = _build_gt_output_from_defects(
            defects=mut_snap.defects,
            patches=spec.inverse_patches,
            scores=scores,
            patch_categories=spec.patch_categories,
        )
        if gt_out is None:
            return None

        # Verify BOTH full spec patches AND exact GT output patches pass full_page_fixed=True!
        gt_patches = [d.css_patch for d in gt_out.defects]
        ver = verify_css_patches_on_page(
            page=page,
            patches=gt_patches,
            viewport=viewport,
            before_snapshot=mut_snap,
            target_categories=sorted({d.category for d in gt_out.defects}),
        )
        if not (ver.full_page_fixed and ver.anti_hack.passed and len(ver.new_regressions) == 0):
            return None

        _, dom_json = extract_pruned_dom(
            page, viewport_kind=viewport, max_bytes=MAX_DOM_BYTES, drop_flags=False
        )
        return {
            "html": spec.mutated_html,
            "image_bytes": cap.model_jpeg_bytes,
            "dom_json": dom_json,
            "gt_output": gt_out,
            "bbox_maes": bbox_maes,
            "full_page_fixed": True,
        }

    return pool.run(_fn, viewport=viewport)


def _evaluate_wild_candidate(
    pool: BrowserPool,
    html: str,
    viewport: ViewportKind,
) -> dict[str, Any] | None:
    """Evaluate a wild HTML candidate for clean-negative or full_page_fixed wild bug harvest."""

    def _fn(page: Page) -> dict[str, Any] | None:
        try:
            pool.load_html(page, html, wait_ms=22)
            snap = detect_defects(page, viewport=viewport)
            cap = pool.capture_viewport(page, viewport=viewport, capture_full_png=False)
            _, dom_json = extract_pruned_dom(
                page, viewport_kind=viewport, max_bytes=MAX_DOM_BYTES, drop_flags=False
            )
            ph = compute_phash64(cap.model_jpeg_bytes)

            if len(snap.defects) == 0:
                return {
                    "kind": "clean",
                    "html": html,
                    "image_bytes": cap.model_jpeg_bytes,
                    "dom_json": dom_json,
                    "phash64": ph,
                    "snap_scores": dict(snap.scores),
                }

            if len(snap.defects) > MAX_DEFECTS:
                return None

            patches = synthesize_wild_fix_patches(page, viewport, snap.defects)
            if not patches:
                return None

            scores = AuditScores(
                visual_craft=_clamp_score(snap.scores.get("visual_craft", 6.5)),
                usability_a11y=_clamp_score(snap.scores.get("usability_a11y", 6.0)),
                anti_slop=_clamp_score(snap.scores.get("anti_slop", 7.5)),
            )
            gt_out = _build_gt_output_from_defects(
                defects=snap.defects,
                patches=patches,
                scores=scores,
            )
            if gt_out is None:
                return None

            target_cats = sorted({d.category for d in gt_out.defects})
            gt_patches = [d.css_patch for d in gt_out.defects]
            ver = verify_css_patches_on_page(
                page=page,
                patches=gt_patches,
                viewport=viewport,
                before_snapshot=snap,
                target_categories=target_cats,
            )

            # Fallback: if a single-defect page emitted 2 patches (e.g. parent + child),
            # test whether the alternate patch alone resolves the full page cleanly.
            if (
                not (ver.full_page_fixed and ver.anti_hack.passed and len(ver.new_regressions) == 0)
                and len(snap.defects) == 1
                and len(patches) > 1
            ):
                for alt_patch in patches:
                    if alt_patch == gt_patches[0]:
                        continue
                    alt_gt = _build_gt_output_from_defects(
                        defects=snap.defects,
                        patches=[alt_patch],
                        scores=scores,
                    )
                    if alt_gt is None:
                        continue
                    alt_ver = verify_css_patches_on_page(
                        page=page,
                        patches=[alt_patch],
                        viewport=viewport,
                        before_snapshot=snap,
                        target_categories=target_cats,
                    )
                    if (
                        alt_ver.full_page_fixed
                        and alt_ver.anti_hack.passed
                        and len(alt_ver.new_regressions) == 0
                    ):
                        gt_out = alt_gt
                        ver = alt_ver
                        break

            if not (ver.full_page_fixed and ver.anti_hack.passed and len(ver.new_regressions) == 0):
                return None

            return {
                "kind": "buggy",
                "html": html,
                "image_bytes": cap.model_jpeg_bytes,
                "dom_json": dom_json,
                "phash64": ph,
                "gt_output": gt_out,
                "categories": sorted({d.category for d in gt_out.defects}),
                "full_page_fixed": True,
            }
        except Exception:
            return None

    return pool.run(_fn, viewport=viewport)


def _capture_clean_case(
    pool: BrowserPool,
    html: str,
    viewport: ViewportKind,
) -> dict[str, Any] | None:
    """Verify a page has 0 defects in live Playwright and capture JPEG + <=2KB DOM."""

    def _fn(page: Page) -> dict[str, Any] | None:
        pool.load_html(page, html, wait_ms=18)
        snap = detect_defects(page, viewport=viewport)
        if len(snap.defects) > 0:
            return None
        cap = pool.capture_viewport(page, viewport=viewport, capture_full_png=False)
        _, dom_json = extract_pruned_dom(
            page, viewport_kind=viewport, max_bytes=MAX_DOM_BYTES, drop_flags=False
        )
        return {
            "html": html,
            "image_bytes": cap.model_jpeg_bytes,
            "dom_json": dom_json,
            "snap_scores": dict(snap.scores),
        }

    return pool.run(_fn, viewport=viewport)


# ---------------------------------------------------------------------------
# Partition Builders (P1: 250, P2: 125, P3: 75, P4: 50)
# ---------------------------------------------------------------------------


def _build_p1_plan() -> list[dict[str, Any]]:
    """Deterministic 250-case P1 stratification plan.

    Exact invariants:
    - 25 primary cases per each of 10 Group-A STRUCTURAL_CATEGORIES (250 total)
    - 160 single-defect (16/class) + 90 multi-defect (9/class: 6 two-defect + 3 three-defect)
    - 150 desktop + 100 mobile (all 25 touch_target_under_44px on mobile)
    """
    non_touch = [c for c in STRUCTURAL_CATEGORIES if c != "touch_target_under_44px"]
    assert len(non_touch) == 9

    plan: list[dict[str, Any]] = []
    # First 6 non-touch classes: 17 desktop (11 single + 6 multi), 8 mobile (5 single + 3 multi)
    # Last 3 non-touch classes: 16 desktop (10 single + 6 multi), 9 mobile (6 single + 3 multi)
    # touch_target_under_44px: 0 desktop, 25 mobile (16 single + 9 multi)
    for cls_idx, primary in enumerate(STRUCTURAL_CATEGORIES):
        if primary == "touch_target_under_44px":
            single_vps: list[ViewportKind] = ["mobile"] * 16
            multi_vps: list[ViewportKind] = ["mobile"] * 9
        else:
            nt_idx = non_touch.index(primary)
            n_single_desk = 11 if nt_idx < 6 else 10
            n_single_mob = 16 - n_single_desk
            single_vps = ["desktop"] * n_single_desk + ["mobile"] * n_single_mob
            multi_vps = ["desktop"] * 6 + ["mobile"] * 3

        for s_idx, vp in enumerate(single_vps):
            plan.append(
                {
                    "primary": primary,
                    "viewport": vp,
                    "num_defects": 1,
                    "slot_idx": s_idx,
                    "cls_idx": cls_idx,
                }
            )
        for m_idx, vp in enumerate(multi_vps):
            num_def = 2 if m_idx < 6 else 3
            plan.append(
                {
                    "primary": primary,
                    "viewport": vp,
                    "num_defects": num_def,
                    "slot_idx": 16 + m_idx,
                    "cls_idx": cls_idx,
                }
            )

    assert len(plan) == 250
    assert sum(1 for p in plan if p["viewport"] == "desktop") == 150
    assert sum(1 for p in plan if p["viewport"] == "mobile") == 100
    assert sum(1 for p in plan if p["num_defects"] == 1) == 160
    assert sum(1 for p in plan if p["num_defects"] > 1) == 90
    return plan


def _pick_p1_combo(primary: str, viewport: ViewportKind, num_defects: int, attempt: int) -> tuple[str, ...]:
    """Deterministically pick 1..3 mutually orthogonal Group-A categories containing ``primary``."""
    if num_defects == 1:
        return (primary,)

    others = [
        c
        for c in STRUCTURAL_CATEGORIES
        if c != primary and are_categories_compatible((primary, c), viewport=viewport)
    ]
    assert others, f"No orthogonal partner for {primary} on {viewport}"

    if num_defects == 2:
        partner = others[attempt % len(others)]
        return (primary, partner)

    # num_defects == 3: pick 2 mutually orthogonal partners
    triples: list[tuple[str, str, str]] = []
    for i, c2 in enumerate(others):
        for c3 in others[i + 1 :]:
            if are_categories_compatible((primary, c2, c3), viewport=viewport):
                triples.append((primary, c2, c3))
    assert triples, f"No orthogonal triple for {primary} on {viewport}"
    return triples[attempt % len(triples)]


def _build_p1_cases(
    pool: BrowserPool,
    artifacts_dir: Path,
    split_lock: SplitLock,
) -> list[BuiltCase]:
    """Generate and live-verify all 250 P1 structural & a11y gold cases."""
    plan = _build_p1_plan()
    bench_synth = list(BENCH_SYNTH_FAMILY_IDS)
    assert all(f in split_lock.bench_family_ids for f in bench_synth)

    # Pre-render template cache for speed
    tpl_cache: dict[tuple[str, int], str] = {
        (fid, sv): render_template(fid, sv) for fid in bench_synth for sv in range(10)
    }

    def _build_one(idx: int, spec_item: dict[str, Any]) -> BuiltCase:
        case_id = f"pc_p1_{idx + 1:03d}"
        primary: str = spec_item["primary"]
        vp: ViewportKind = spec_item["viewport"]
        num_def: int = spec_item["num_defects"]
        slot: int = spec_item["slot_idx"]
        cls_idx: int = spec_item["cls_idx"]

        for attempt in range(36):
            fam_id = bench_synth[(cls_idx * 5 + slot + attempt) % len(bench_synth)]
            seed_var = (slot * 3 + cls_idx + attempt // len(bench_synth)) % 10
            mut_var = (slot + attempt) % 3
            cats = _pick_p1_combo(primary, vp, num_def, attempt=slot + attempt)
            clean_html = tpl_cache[(fam_id, seed_var)]

            res = _run_verified_mutation_capture(
                pool=pool,
                clean_html=clean_html,
                categories=cats,
                viewport=vp,
                variant=mut_var,
                min_mae=3.5,
            )
            if res is None:
                continue

            gt_out: PixelCriticOutput = res["gt_output"]
            detected_cats = {d.category for d in gt_out.defects}
            if detected_cats != set(cats):
                continue
            if num_def == 1 and attempt < 18 and len(gt_out.defects) != 1:
                continue
            if num_def >= 2 and len(gt_out.defects) < num_def:
                continue

            return _persist_case_artifacts(
                artifacts_dir=artifacts_dir,
                case_id=case_id,
                partition="P1",
                family_id=fam_id,
                source_type="synthetic",
                viewport=vp,
                html=res["html"],
                image_bytes=res["image_bytes"],
                dom_json=res["dom_json"],
                is_hard_negative=fam_id in set(BENCH_SYNTH_HARDNEG_IDS),
                taste_pair_id=None,
                taste_rank_target=None,
                primary_category=primary,
                roundtrip_verified=True,
                full_page_fixed=True,
                bbox_maes=res["bbox_maes"],
                gt_output=gt_out,
            )

        raise RuntimeError(
            f"Failed to verify P1 case {case_id} ({primary}, vp={vp}, num_def={num_def})"
        )

    # Execute concurrently across the 4 Chromium workers via ThreadPoolExecutor
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=pool.num_workers) as ex:
        futures = [ex.submit(_build_one, idx, item) for idx, item in enumerate(plan)]
        cases = [f.result() for f in futures]

    assert len(cases) == 250
    return cases


def _build_p2_and_external_cleans(
    pool: BrowserPool,
    artifacts_dir: Path,
    split_lock: SplitLock,
    target_p2_count: int = 125,
    target_p2_desktop: int = 70,
) -> tuple[list[BuiltCase], list[dict[str, Any]]]:
    """Harvest 125 pHash-deduplicated full_page_fixed P2 wild cases + clean external seeds."""
    from concurrent.futures import ThreadPoolExecutor

    target_p2_mobile = target_p2_count - target_p2_desktop

    # Step 1: Scan held-out external wild HTML files across desktop & mobile
    ext_inputs: list[tuple[str, str, ViewportKind]] = []
    for fid in sorted(split_lock.bench_external_seeds):
        ext_seed = split_lock.bench_external_seeds[fid]
        for hf in ext_seed.html_files:
            raw_html = hf.read_text(encoding="utf-8", errors="replace")
            clean_html = sanitize_external_html(raw_html)
            for vp in ("desktop", "mobile"):
                ext_inputs.append((fid, clean_html, vp))

    ext_buggy: list[dict[str, Any]] = []
    ext_clean: list[dict[str, Any]] = []
    if ext_inputs:
        with ThreadPoolExecutor(max_workers=pool.num_workers) as ex:
            futs = [
                (fid, vp, ex.submit(_evaluate_wild_candidate, pool, html, vp))
                for fid, html, vp in ext_inputs
            ]
            for fid, vp, fut in futs:
                res = fut.result()
                if res is None:
                    continue
                res["family_id"] = fid
                res["source_type"] = "wild_external"
                res["viewport"] = vp
                if res["kind"] == "buggy":
                    ext_buggy.append(res)
                else:
                    ext_clean.append(res)

    # Deduplicate external clean pages by pHash (> 8) for P3 standard clean pool
    deduped_ext_clean: list[dict[str, Any]] = []
    clean_phashes: list[int] = []
    for cand in ext_clean:
        ph = cand["phash64"]
        if all(hamming_distance(ph, prev) > 8 for prev in clean_phashes):
            clean_phashes.append(ph)
            deduped_ext_clean.append(cand)

    # Step 2: Scan held-out wild_oss_* families across all variants & both viewports
    oss_inputs: list[tuple[str, int, ViewportKind, str]] = []
    for fid in BENCH_WILD_FAMILY_IDS:
        assert fid in split_lock.bench_family_ids
        for variant in range(60):
            html = render_wild_seed(fid, variant)
            for vp in ("desktop", "mobile"):
                oss_inputs.append((fid, variant, vp, html))

    oss_buggy: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=pool.num_workers) as ex:
        futs = [
            (fid, variant, vp, ex.submit(_evaluate_wild_candidate, pool, html, vp))
            for fid, variant, vp, html in oss_inputs
        ]
        for fid, variant, vp, fut in futs:
            res = fut.result()
            if res is None or res["kind"] != "buggy":
                continue
            res["family_id"] = fid
            res["source_type"] = "wild_oss"
            res["viewport"] = vp
            res["variant"] = variant
            oss_buggy.append(res)

    # Step 3: Select exact 125 deduplicated (Hamming > 8) P2 cases:
    # Prioritize genuine held-out external bugs first, then fill with visually diverse
    # held-out wild_oss cases maximizing category coverage and exact desktop/mobile balance.
    selected: list[dict[str, Any]] = []
    seen_phashes: list[int] = []
    vp_counts = {"desktop": 0, "mobile": 0}
    vp_limits = {"desktop": target_p2_desktop, "mobile": target_p2_mobile}
    cat_counts: Counter[str] = Counter()

    def _try_add(cand: dict[str, Any], enforce_vp_cap: bool = True) -> bool:
        vp = cand["viewport"]
        if enforce_vp_cap and vp_counts[vp] >= vp_limits[vp]:
            return False
        ph = cand["phash64"]
        if any(hamming_distance(ph, prev) <= 8 for prev in seen_phashes):
            return False
        seen_phashes.append(ph)
        vp_counts[vp] += 1
        for c in cand["categories"]:
            cat_counts[c] += 1
        selected.append(cand)
        return True

    # 3a. Take deduplicated external wild bugs first (diverse categories first)
    ext_buggy_sorted = sorted(
        ext_buggy,
        key=lambda c: (len(c["categories"]), c["family_id"], c["viewport"]),
        reverse=True,
    )
    for cand in ext_buggy_sorted:
        if len(selected) >= target_p2_count:
            break
        _try_add(cand, enforce_vp_cap=True)

    # 3b. Greedily pick held-out wild_oss cases covering underrepresented defect categories first
    remaining_oss = list(oss_buggy)
    while len(selected) < target_p2_count and remaining_oss:
        # Score each remaining candidate by rarity of its categories
        best_idx = -1
        best_score = -1.0
        for i, cand in enumerate(remaining_oss):
            vp = cand["viewport"]
            if vp_counts[vp] >= vp_limits[vp]:
                continue
            ph = cand["phash64"]
            if any(hamming_distance(ph, prev) <= 8 for prev in seen_phashes):
                continue
            rarity = sum(1.0 / (1.0 + cat_counts[c]) for c in cand["categories"])
            if rarity > best_score:
                best_score = rarity
                best_idx = i
        if best_idx < 0:
            break
        chosen = remaining_oss.pop(best_idx)
        _try_add(chosen, enforce_vp_cap=True)

    # Fallback if exact desktop/mobile split fell short by a couple of cases: relax vp cap
    if len(selected) < target_p2_count:
        for cand in ext_buggy_sorted + oss_buggy:
            if len(selected) >= target_p2_count:
                break
            _try_add(cand, enforce_vp_cap=False)

    if len(selected) != target_p2_count:
        raise RuntimeError(
            f"Could only harvest {len(selected)}/{target_p2_count} deduplicated full_page_fixed P2 cases"
        )

    p2_cases: list[BuiltCase] = []
    for idx, cand in enumerate(selected):
        case_id = f"pc_p2_{idx + 1:03d}"
        gt_out: PixelCriticOutput = cand["gt_output"]
        primary_cat = gt_out.defects[0].category if gt_out.defects else None
        p2_cases.append(
            _persist_case_artifacts(
                artifacts_dir=artifacts_dir,
                case_id=case_id,
                partition="P2",
                family_id=cand["family_id"],
                source_type=cand["source_type"],
                viewport=cand["viewport"],
                html=cand["html"],
                image_bytes=cand["image_bytes"],
                dom_json=cand["dom_json"],
                is_hard_negative=False,
                taste_pair_id=None,
                taste_rank_target=None,
                primary_category=primary_cat,
                roundtrip_verified=True,
                full_page_fixed=True,
                bbox_maes={},
                gt_output=gt_out,
            )
        )

    return p2_cases, deduped_ext_clean


def _build_p3_cases(
    pool: BrowserPool,
    artifacts_dir: Path,
    split_lock: SplitLock,
    ext_clean_candidates: Sequence[dict[str, Any]],
) -> list[BuiltCase]:
    """Build 75 verified clean zero-defect negatives (50 standard + 25 hard negatives)."""
    from concurrent.futures import ThreadPoolExecutor

    p3_cases: list[BuiltCase] = []
    case_num = 0

    # 1. Standard clean negatives (50 total): include verified external clean pages first
    #    (capped at 12 so standard synthetic families stay well represented), then held-out standard synth.
    ext_selected = list(ext_clean_candidates[:12])
    for idx, cand in enumerate(ext_selected):
        case_num += 1
        case_id = f"pc_p3_{case_num:03d}"
        # Calibrate scores cleanly >= 8.5 with gentle deterministic variation
        bump = (idx % 5) * 0.1
        scores = AuditScores(
            visual_craft=_clamp_score(8.7 + bump, 8.5, 9.6),
            usability_a11y=_clamp_score(8.9 + bump, 8.5, 9.7),
            anti_slop=_clamp_score(8.8 + bump, 8.5, 9.6),
        )
        gt_out = PixelCriticOutput(verdict="clean", scores=scores, defects=[])
        p3_cases.append(
            _persist_case_artifacts(
                artifacts_dir=artifacts_dir,
                case_id=case_id,
                partition="P3",
                family_id=cand["family_id"],
                source_type="wild_external",
                viewport=cand["viewport"],
                html=cand["html"],
                image_bytes=cand["image_bytes"],
                dom_json=cand["dom_json"],
                is_hard_negative=False,
                taste_pair_id=None,
                taste_rank_target=scores.composite_taste(),
                primary_category=None,
                roundtrip_verified=True,
                full_page_fixed=None,
                bbox_maes={},
                gt_output=gt_out,
            )
        )

    needed_std_synth = 50 - len(ext_selected)
    std_specs: list[tuple[str, int, ViewportKind]] = []
    # Balance desktop & mobile across the 3 held-out standard synthetic families (60 combos available)
    for sv in range(10):
        for vp in ("desktop", "mobile"):
            for fid in BENCH_SYNTH_STANDARD_IDS:
                assert fid in split_lock.bench_family_ids
                std_specs.append((fid, sv, vp))
                if len(std_specs) >= needed_std_synth:
                    break
            if len(std_specs) >= needed_std_synth:
                break
        if len(std_specs) >= needed_std_synth:
            break

    def _cap_synth(fid: str, sv: int, vp: ViewportKind) -> tuple[str, int, ViewportKind, dict[str, Any]]:
        html = render_template(fid, sv)
        res = _capture_clean_case(pool, html, vp)
        if res is None:
            raise RuntimeError(f"Expected clean synthetic template {fid} v={sv} [{vp}] had defects")
        return fid, sv, vp, res

    with ThreadPoolExecutor(max_workers=pool.num_workers) as ex:
        std_results = list(ex.map(lambda s: _cap_synth(*s), std_specs))

    for idx, (fid, sv, vp, res) in enumerate(std_results):
        case_num += 1
        case_id = f"pc_p3_{case_num:03d}"
        step = (idx % 7) * 0.1
        scores = AuditScores(
            visual_craft=_clamp_score(8.8 + step, 8.6, 9.6),
            usability_a11y=_clamp_score(9.1 + (idx % 6) * 0.1, 8.8, 9.7),
            anti_slop=_clamp_score(8.9 + ((idx + 2) % 7) * 0.1, 8.6, 9.6),
        )
        gt_out = PixelCriticOutput(verdict="clean", scores=scores, defects=[])
        p3_cases.append(
            _persist_case_artifacts(
                artifacts_dir=artifacts_dir,
                case_id=case_id,
                partition="P3",
                family_id=fid,
                source_type="synthetic",
                viewport=vp,
                html=res["html"],
                image_bytes=res["image_bytes"],
                dom_json=res["dom_json"],
                is_hard_negative=False,
                taste_pair_id=None,
                taste_rank_target=scores.composite_taste(),
                primary_category=None,
                roundtrip_verified=True,
                full_page_fixed=None,
                bbox_maes={},
                gt_output=gt_out,
            )
        )

    # 2. Hard clean negatives (25 total): strictly from 3 held-out hard-negative families
    #    15 desktop + 10 mobile across seed_variant 0..9
    hard_specs: list[tuple[str, int, ViewportKind]] = []
    # Desktop: 5 variants x 3 families = 15
    for sv in range(5):
        for fid in BENCH_SYNTH_HARDNEG_IDS:
            assert fid in split_lock.bench_family_ids
            hard_specs.append((fid, sv, "desktop"))
    # Mobile: next 4 variants across 3 families -> take first 10
    for sv in range(5, 10):
        for fid in BENCH_SYNTH_HARDNEG_IDS:
            if len(hard_specs) >= 25:
                break
            hard_specs.append((fid, sv, "mobile"))
        if len(hard_specs) >= 25:
            break
    assert len(hard_specs) == 25

    with ThreadPoolExecutor(max_workers=pool.num_workers) as ex:
        hard_results = list(ex.map(lambda s: _cap_synth(*s), hard_specs))

    for idx, (fid, sv, vp, res) in enumerate(hard_results):
        case_num += 1
        case_id = f"pc_p3_{case_num:03d}"
        step = (idx % 6) * 0.1
        scores = AuditScores(
            visual_craft=_clamp_score(9.1 + step, 9.0, 9.7),
            usability_a11y=_clamp_score(9.2 + ((idx + 1) % 6) * 0.1, 9.0, 9.8),
            anti_slop=_clamp_score(9.1 + ((idx + 3) % 6) * 0.1, 9.0, 9.7),
        )
        gt_out = PixelCriticOutput(verdict="clean", scores=scores, defects=[])
        p3_cases.append(
            _persist_case_artifacts(
                artifacts_dir=artifacts_dir,
                case_id=case_id,
                partition="P3",
                family_id=fid,
                source_type="synthetic",
                viewport=vp,
                html=res["html"],
                image_bytes=res["image_bytes"],
                dom_json=res["dom_json"],
                is_hard_negative=True,
                taste_pair_id=None,
                taste_rank_target=scores.composite_taste(),
                primary_category=None,
                roundtrip_verified=True,
                full_page_fixed=None,
                bbox_maes={},
                gt_output=gt_out,
            )
        )

    assert len(p3_cases) == 75
    return p3_cases


def _build_p4_cases(
    pool: BrowserPool,
    artifacts_dir: Path,
    split_lock: SplitLock,
) -> list[BuiltCase]:
    """Build 50 P4 blind taste & anti-slop calibration cases (25 matched pairs).

    Pairs 01..13: moderate single-slop degradation (composite taste 6.0..7.2) across all 4 Group-B classes.
    Pairs 14..25: severe multi-slop degradation (2-3 craft classes, composite taste 4.0..5.5).
    Every anchor is 9.0..9.6 clean; every degraded twin passes live Playwright round-trip (bbox_mae > 3.5).
    """
    from concurrent.futures import ThreadPoolExecutor

    c0, c1, c2, c3 = CRAFT_CATEGORIES
    # 13 single-slop + 12 multi-slop (6 two-slop + 6 three-slop) covering all 4 Group-B classes richly
    degradation_plan: list[tuple[tuple[str, ...], bool]] = [
        # 13 moderate single-slop pairs
        ((c0,), False),
        ((c1,), False),
        ((c2,), False),
        ((c3,), False),
        ((c0,), False),
        ((c1,), False),
        ((c2,), False),
        ((c3,), False),
        ((c0,), False),
        ((c1,), False),
        ((c2,), False),
        ((c3,), False),
        ((c0,), False),
        # 6 severe 2-slop pairs (all 6 pairwise combinations of 4 craft classes!)
        ((c0, c1), True),
        ((c0, c2), True),
        ((c0, c3), True),
        ((c1, c2), True),
        ((c1, c3), True),
        ((c2, c3), True),
        # 6 severe 3-slop pairs (all 4 triples + 2 repeats across different variants)
        ((c0, c1, c2), True),
        ((c0, c1, c3), True),
        ((c0, c2, c3), True),
        ((c1, c2, c3), True),
        ((c0, c1, c2), True),
        ((c0, c2, c3), True),
    ]
    assert len(degradation_plan) == 25

    bench_synth = list(BENCH_SYNTH_FAMILY_IDS)
    assert all(f in split_lock.bench_family_ids for f in bench_synth)

    def _build_pair(pair_idx: int) -> tuple[BuiltCase, BuiltCase]:
        pair_id = f"pair_{pair_idx + 1:02d}"
        cats, is_severe = degradation_plan[pair_idx]
        vp: ViewportKind = "desktop" if pair_idx < 15 else "mobile"

        # Smooth anchor composite taste across [9.0, 9.6]
        anchor_taste = round(9.0 + (pair_idx % 7) * 0.1, 1)
        anchor_scores = AuditScores(
            visual_craft=anchor_taste,
            usability_a11y=_clamp_score(anchor_taste + 0.1, 9.0, 9.7),
            anti_slop=anchor_taste,
        )

        # Smooth degraded twin composite taste:
        # moderate single-slop in [6.0, 7.2]; severe multi-slop in [4.0, 5.5]
        if not is_severe:
            twin_taste = round(6.0 + (pair_idx % 13) * 0.1, 1)
            twin_a11y = _clamp_score(twin_taste + 0.9, 6.8, 8.2)
        else:
            sev_idx = pair_idx - 13
            twin_taste = round(4.0 + (sev_idx * 0.13), 1)
            twin_a11y = _clamp_score(twin_taste + 1.2, 5.2, 7.2)

        twin_scores = AuditScores(
            visual_craft=_clamp_score(twin_taste, 4.0, 7.2),
            usability_a11y=twin_a11y,
            anti_slop=_clamp_score(twin_taste, 4.0, 7.2),
        )

        for attempt in range(30):
            fam_id = bench_synth[(pair_idx + attempt) % len(bench_synth)]
            seed_var = (pair_idx * 2 + attempt // len(bench_synth)) % 10
            mut_var = (pair_idx + attempt) % 3
            clean_html = render_template(fam_id, seed_var)

            clean_res = _capture_clean_case(pool, clean_html, vp)
            if clean_res is None:
                continue

            mut_res = _run_verified_mutation_capture(
                pool=pool,
                clean_html=clean_html,
                categories=cats,
                viewport=vp,
                variant=mut_var,
                scores_override=twin_scores,
                min_mae=3.5,
            )
            if mut_res is None:
                continue
            if {d.category for d in mut_res["gt_output"].defects} != set(cats):
                continue

            anchor_case_id = f"pc_p4_{pair_idx * 2 + 1:03d}"
            twin_case_id = f"pc_p4_{pair_idx * 2 + 2:03d}"
            is_hard = fam_id in set(BENCH_SYNTH_HARDNEG_IDS)

            anchor_gt = PixelCriticOutput(verdict="clean", scores=anchor_scores, defects=[])
            anchor_case = _persist_case_artifacts(
                artifacts_dir=artifacts_dir,
                case_id=anchor_case_id,
                partition="P4",
                family_id=fam_id,
                source_type="synthetic",
                viewport=vp,
                html=clean_res["html"],
                image_bytes=clean_res["image_bytes"],
                dom_json=clean_res["dom_json"],
                is_hard_negative=is_hard,
                taste_pair_id=pair_id,
                taste_rank_target=anchor_scores.composite_taste(),
                primary_category=None,
                roundtrip_verified=True,
                full_page_fixed=None,
                bbox_maes={},
                gt_output=anchor_gt,
            )
            twin_case = _persist_case_artifacts(
                artifacts_dir=artifacts_dir,
                case_id=twin_case_id,
                partition="P4",
                family_id=fam_id,
                source_type="synthetic",
                viewport=vp,
                html=mut_res["html"],
                image_bytes=mut_res["image_bytes"],
                dom_json=mut_res["dom_json"],
                is_hard_negative=is_hard,
                taste_pair_id=pair_id,
                taste_rank_target=twin_scores.composite_taste(),
                primary_category=cats[0],
                roundtrip_verified=True,
                full_page_fixed=True,
                bbox_maes=mut_res["bbox_maes"],
                gt_output=mut_res["gt_output"],
            )
            return anchor_case, twin_case

        raise RuntimeError(f"Failed to build P4 pair {pair_id} with categories={cats} on {vp}")

    with ThreadPoolExecutor(max_workers=pool.num_workers) as ex:
        pairs = list(ex.map(_build_pair, range(25)))

    out: list[BuiltCase] = []
    for anchor, twin in pairs:
        out.append(anchor)
        out.append(twin)
    assert len(out) == 50
    return out


# ---------------------------------------------------------------------------
# Spot-Check Rendering & Top-Level Orchestrator
# ---------------------------------------------------------------------------


def _render_spot_checks(
    cases: Sequence[BuiltCase],
    artifacts_dir: Path,
    count: int = 12,
) -> list[Path]:
    """Render ``count`` diverse annotated bounding-box PNG spot-checks across classes & viewports."""
    spot_dir = artifacts_dir / "spot_checks"
    spot_dir.mkdir(parents=True, exist_ok=True)
    for stale in spot_dir.glob("*_annotated.png"):
        stale.unlink()

    faulty = [c for c in cases if len(c.gt_output.defects) > 0]
    chosen: list[BuiltCase] = []
    seen_ids: set[str] = set()
    cat_counts: Counter[str] = Counter()
    fam_vp_counts: Counter[tuple[str, str]] = Counter()

    # Exact balanced slot plan (6 desktop + 6 mobile across P1 single/multi, P2 ext/oss, P4 craft)
    slot_specs: list[tuple[str, ViewportKind]] = [
        ("p2_ext", "desktop"),
        ("p2_ext", "mobile"),
        ("p1_multi", "desktop"),
        ("p1_multi", "mobile"),
        ("p2_oss", "desktop"),
        ("p2_oss", "mobile"),
        ("p4", "desktop"),
        ("p4", "mobile"),
        ("p1_single", "desktop"),
        ("p1_single", "mobile"),
        ("p1_multi", "desktop"),
        ("p1_single", "mobile"),
    ]
    buckets: dict[str, list[BuiltCase]] = {
        "p2_ext": [c for c in faulty if c.partition == "P2" and c.source_type == "wild_external"],
        "p2_oss": [c for c in faulty if c.partition == "P2" and c.source_type == "wild_oss"],
        "p1_multi": [
            c for c in faulty if c.partition == "P1" and len({d.category for d in c.gt_output.defects}) >= 2
        ],
        "p1_single": [
            c for c in faulty if c.partition == "P1" and len({d.category for d in c.gt_output.defects}) == 1
        ],
        "p4": [c for c in faulty if c.partition == "P4"],
    }

    def _pick_best(pool_cands: Sequence[BuiltCase], target_vp: ViewportKind | None) -> BuiltCase | None:
        best: BuiltCase | None = None
        best_score = -1.0
        for cand in pool_cands:
            if cand.case_id in seen_ids:
                continue
            if target_vp is not None and cand.viewport != target_vp:
                continue
            cand_cats = {d.category for d in cand.gt_output.defects}
            unseen = sum(1 for cat in cand_cats if cat_counts[cat] == 0)
            rarity = sum(1.0 / (1.0 + cat_counts[cat]) for cat in cand_cats)
            fam_bonus = 0.5 if fam_vp_counts[(cand.family_id, cand.viewport)] == 0 else 0.0
            score = unseen * 4.0 + rarity + fam_bonus
            if score > best_score:
                best_score = score
                best = cand
        return best

    for bucket_key, vp in slot_specs[:count]:
        pick = (
            _pick_best(buckets[bucket_key], vp)
            or _pick_best(buckets[bucket_key], None)
            or _pick_best(faulty, vp)
            or _pick_best(faulty, None)
        )
        if pick is None:
            break
        chosen.append(pick)
        seen_ids.add(pick.case_id)
        fam_vp_counts[(pick.family_id, pick.viewport)] += 1
        for cat in {d.category for d in pick.gt_output.defects}:
            cat_counts[cat] += 1

    written: list[Path] = []
    for case in chosen[:count]:
        img_bytes = (artifacts_dir / case.image_rel).read_bytes()
        out_path = spot_dir / f"{case.case_id}_annotated.png"
        annotate_image(
            image_bytes=img_bytes,
            defects=case.gt_output.defects,
            output_path=out_path,
            viewport_filter=case.viewport,
        )
        written.append(out_path)
    return written


def build_benchmark(
    *,
    out_manifest: Path,
    out_split_lock: Path,
    out_fingerprints: Path,
    artifacts_dir: Path,
    extra_seed_dir: Path | None = None,
    exclude_patterns: Sequence[str] = DEFAULT_EXTERNAL_EXCLUDE_PATTERNS,
    num_workers: int = 4,
    timeout_ms: int = 6000,
) -> dict[str, Any]:
    """Execute the full deterministic 500-case PixelCritic-Bench v1.0 build & freeze."""
    t0 = time.perf_counter()

    out_manifest = Path(out_manifest).resolve()
    out_split_lock = Path(out_split_lock).resolve()
    out_fingerprints = Path(out_fingerprints).resolve()
    artifacts_dir = Path(artifacts_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Lock template-family split BEFORE generating a single benchmark case
    split_lock = build_split_lock(
        extra_seed_dir=extra_seed_dir,
        exclude_patterns=exclude_patterns,
    )
    assert split_lock.overlap_count == 0, "Split lock has train/bench family overlap!"

    out_split_lock.parent.mkdir(parents=True, exist_ok=True)
    out_split_lock.write_text(
        json.dumps(split_lock.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 2. Generate and verify all 500 gold cases with persistent 4-worker BrowserPool
    with BrowserPool(num_workers=num_workers, timeout_ms=timeout_ms) as pool:
        p1_cases = _build_p1_cases(pool, artifacts_dir, split_lock)
        p2_cases, ext_clean_cands = _build_p2_and_external_cleans(pool, artifacts_dir, split_lock)
        p3_cases = _build_p3_cases(pool, artifacts_dir, split_lock, ext_clean_cands)
        p4_cases = _build_p4_cases(pool, artifacts_dir, split_lock)

    all_cases: list[BuiltCase] = p1_cases + p2_cases + p3_cases + p4_cases
    assert len(all_cases) == 500, f"Expected 500 cases, got {len(all_cases)}"

    # Hard-assert every single case comes strictly from bench_families and never train_families
    bench_ids = split_lock.bench_family_ids
    train_ids = split_lock.train_family_ids
    for case in all_cases:
        assert case.family_id in bench_ids, f"Case {case.case_id} family {case.family_id} not in bench_families"
        assert case.family_id not in train_ids, f"Case {case.case_id} leaked train family {case.family_id}"
        assert case.dom_bytes <= MAX_DOM_BYTES, f"Case {case.case_id} dom_bytes={case.dom_bytes} > {MAX_DOM_BYTES}"

    # 3. Freeze ContaminationFirewall fingerprints (family_ids + pHashes + 128-perm MinHashes, NO raw HTML)
    firewall = ContaminationFirewall(phash_max_hamming=8, dom_max_jaccard=0.70, num_perm=128)
    for fam_id in sorted(bench_ids):
        firewall.family_ids.add(fam_id)
    for case in all_cases:
        firewall.add_bench_item(
            family_id=case.family_id,
            phash64=case.phash64,
            html=None,
            dom_trigrams=None,
            dom_minhash=case.dom_minhash,
        )
    firewall.save_fingerprints(out_fingerprints)

    # 4. Render 12 annotated PNG spot-checks
    spot_paths = _render_spot_checks(all_cases, artifacts_dir, count=12)

    # 5. Compute portable relative artifacts_root (zero absolute/personal paths!)
    rel_artifacts_root = Path(
        os.path.relpath(artifacts_dir, start=out_manifest.parent)
    ).as_posix()

    case_dicts = [c.to_manifest_dict() for c in all_cases]
    cases_sha = hashlib.sha256(
        json.dumps(case_dicts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    vp_counts = Counter(c.viewport for c in all_cases)
    p2_src_counts = Counter(c.source_type for c in p2_cases)
    p2_vp_counts = Counter(c.viewport for c in p2_cases)
    p4_degraded = [c for c in p4_cases if len(c.gt_output.defects) > 0]
    max_dom_bytes = max(c.dom_bytes for c in all_cases)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    summary_stats: dict[str, Any] = {
        "max_dom_bytes": max_dom_bytes,
        "viewport_counts": dict(sorted(vp_counts.items())),
        "p1_count": len(p1_cases),
        "p1_single_count": sum(
            1 for c in p1_cases if len({d.category for d in c.gt_output.defects}) == 1
        ),
        "p1_multi_count": sum(
            1 for c in p1_cases if len({d.category for d in c.gt_output.defects}) >= 2
        ),
        "p1_desktop_count": sum(1 for c in p1_cases if c.viewport == "desktop"),
        "p1_mobile_count": sum(1 for c in p1_cases if c.viewport == "mobile"),
        "p1_roundtrip_pass_count": sum(1 for c in p1_cases if c.full_page_fixed is True),
        "p2_count": len(p2_cases),
        "p2_source_counts": dict(sorted(p2_src_counts.items())),
        "p2_viewport_counts": dict(sorted(p2_vp_counts.items())),
        "p2_roundtrip_pass_count": sum(1 for c in p2_cases if c.full_page_fixed is True),
        "p3_count": len(p3_cases),
        "p3_standard_count": sum(1 for c in p3_cases if not c.is_hard_negative),
        "p3_hard_negative_count": sum(1 for c in p3_cases if c.is_hard_negative),
        "p4_count": len(p4_cases),
        "p4_pair_count": len({c.taste_pair_id for c in p4_cases if c.taste_pair_id}),
        "p4_degraded_roundtrip_pass_count": sum(1 for c in p4_degraded if c.full_page_fixed is True),
        "spot_check_count": len(spot_paths),
        "build_wall_seconds": elapsed_sec,
    }

    manifest_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "bench_name": BENCH_NAME,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split_lock_sha256": split_lock.split_lock_sha256,
        "artifacts_root": rel_artifacts_root,
        "total_cases": len(all_cases),
        "partition_counts": {
            "P1": len(p1_cases),
            "P2": len(p2_cases),
            "P3": len(p3_cases),
            "P4": len(p4_cases),
        },
        "summary_stats": summary_stats,
        "manifest_cases_sha256": cases_sha,
        "cases": case_dicts,
    }

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "split_lock": split_lock.to_dict(),
        "summary_stats": summary_stats,
        "manifest_cases_sha256": cases_sha,
        "spot_check_paths": [str(p) for p in spot_paths],
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pixelcritic.bench.build_bench",
        description="Build and SHA-256 freeze the 500-case PixelCritic-Bench v1.0 gold benchmark.",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=Path("bench/v1/manifest.json"),
        help="Output path for portable manifest.json",
    )
    parser.add_argument(
        "--out-split-lock",
        type=Path,
        default=Path("bench/v1/split_lock.json"),
        help="Output path for split_lock.json",
    )
    parser.add_argument(
        "--out-fingerprints",
        type=Path,
        default=Path("bench/v1/fingerprints.json"),
        help="Output path for ContaminationFirewall fingerprints.json",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts/bench_v1"),
        help="Gitignored directory for rendered HTML, JPEG, pruned DOM, and spot-check PNGs",
    )
    parser.add_argument(
        "--extra-seed-dir",
        type=Path,
        default=None,
        help="Optional directory of external project HTML folders (never stored in committed files)",
    )
    parser.add_argument(
        "--exclude-pattern",
        action="append",
        default=[],
        help="Additional regex pattern to exclude external seed directories (repeatable)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of persistent Playwright Chromium workers (default: 4)",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=6000,
        help="Playwright timeout in milliseconds (default: 6000)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    exclude_pats = list(DEFAULT_EXTERNAL_EXCLUDE_PATTERNS) + list(args.exclude_pattern or [])
    report = build_benchmark(
        out_manifest=args.out_manifest,
        out_split_lock=args.out_split_lock,
        out_fingerprints=args.out_fingerprints,
        artifacts_dir=args.artifacts_dir,
        extra_seed_dir=args.extra_seed_dir,
        exclude_patterns=exclude_pats,
        num_workers=args.workers,
        timeout_ms=args.timeout_ms,
    )
    sys.stdout.write(json.dumps(report["summary_stats"], indent=2) + "\n")
    return 0


__all__ = [
    "BENCH_NAME",
    "BENCH_SYNTH_FAMILY_IDS",
    "BENCH_SYNTH_HARDNEG_IDS",
    "BENCH_SYNTH_STANDARD_IDS",
    "BuiltCase",
    "DEFAULT_EXTERNAL_EXCLUDE_PATTERNS",
    "ExternalFamilySeeds",
    "FamilyEntry",
    "SCHEMA_VERSION",
    "SplitLock",
    "anonymize_external_topic",
    "build_benchmark",
    "build_split_lock",
    "discover_external_families",
    "main",
    "normalize_external_topic",
    "sanitize_external_html",
]

if __name__ == "__main__":
    raise SystemExit(main())
