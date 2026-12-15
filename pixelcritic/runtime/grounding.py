# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Strict browser-telemetry grounding filter and pure-Python selector-to-source mapper.

Prevents fabricated VLM findings (missing selectors, non-existent h1/tags, CSS patches on
404/naturalWidth=0 images, and unsupported numeric occlusion/overlap/distortion claims)
from reaching developers or CI checks, and maps grounded CSS selectors directly to exact
file:line locations in the repository.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pixelcritic.dom_pruner import PageGroundingFacts, extract_grounding_facts

FixType = Literal["css", "asset_or_markup"]
HallucinationAction = Literal["rejected_defect", "stripped_css_patch", "flagged_claim"]

SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {".css", ".scss", ".html", ".tsx", ".jsx", ".vue", ".svelte", ".ts", ".js"}
)
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "artifacts",
        "dist",
        "build",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".next",
        ".nuxt",
        "coverage",
    }
)
MAX_SOURCE_FILE_BYTES = 2 * 1024 * 1024
MAX_SNIPPET_CHARS = 160

_PSEUDO_RE = re.compile(r":{1,2}[a-zA-Z_-][a-zA-Z0-9_-]*(?:\([^)]*\))?")
_ATTR_BLOCK_RE = re.compile(r"\[[^\]]*\]")
_DATA_TESTID_RE = re.compile(r"""\[data-testid\s*=\s*['"]([^'"]+)['"]\]""")
_DATA_PC_ID_RE = re.compile(r"""\[data-pc-id\s*=\s*['"]([^'"]+)['"]\]""")
_CLASS_TOKEN_RE = re.compile(r"\.([a-zA-Z_-][a-zA-Z0-9_-]*)")
_ID_TOKEN_RE = re.compile(r"#([a-zA-Z_-][a-zA-Z0-9_-]*)")
_TAG_PREFIX_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9-]*)")

_H1_CLAIM_RE = re.compile(r"(?:<\s*h1\b|\bh1\b)", re.IGNORECASE)
_OCCLUSION_PCT_RE = re.compile(
    r"(?:occlud\w*\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*occlus\w*)",
    re.IGNORECASE,
)
_ELEMENT_FROM_POINT_RE = re.compile(r"\belementFromPoint\b", re.IGNORECASE)
_OVERLAP_CONTEXT_RE = re.compile(r"\b(?:overlap\w*|collid\w*|collision|intersect\w*)\b", re.IGNORECASE)
_OVERLAP_PX_RE = re.compile(r"(\d+)\s*[x×]\s*(\d+)\s*px", re.IGNORECASE)
_OVERLAP_PCT_RE = re.compile(
    r"(?:collid\w*\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*(?:overlap|collision))",
    re.IGNORECASE,
)
_DISTORTION_PCT_RE = re.compile(
    r"(?:distort\w*\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*(?:aspect\s*(?:ratio\s*)?)?distort\w*)",
    re.IGNORECASE,
)
_OVERFLOW_PX_RE = re.compile(
    r"(?:scrollWidth\s*\(\d+px\)\s*exceeds|overflow\w*\s*(?:viewport\s*)?by\s*(\d+(?:\.\d+)?)\s*px)",
    re.IGNORECASE,
)
_CONTRAST_RATIO_RE = re.compile(r"(\d+(?:\.\d+)?)\s*:\s*1\b")


@dataclass(frozen=True)
class HallucinationRecord:
    """Transparent audit log entry for a rejected defect, stripped patch, or ungrounded claim."""

    defect_id: str | None
    category: str | None
    selector: str | None
    reason_code: str
    message: str
    action: HallucinationAction
    claimed_value: str | None = None
    grounded_value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "defect_id": self.defect_id,
            "category": self.category,
            "selector": self.selector,
            "reason_code": self.reason_code,
            "message": self.message,
            "action": self.action,
            "claimed_value": self.claimed_value,
            "grounded_value": self.grounded_value,
        }


@dataclass(frozen=True)
class GroundedDefect:
    """Telemetry-grounded UI defect with explicit CSS vs non-CSS asset repair classification."""

    id: str
    category: str
    severity: str
    viewport: str
    bbox_1000: tuple[int, int, int, int]
    selector: str
    explanation: str
    css_patch: dict[str, Any] | None
    fix_type: FixType = "css"
    repair_hint: str | None = None
    grounded_evidence: dict[str, Any] = field(default_factory=dict)
    telemetry_warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "severity": self.severity,
            "viewport": self.viewport,
            "bbox_1000": list(self.bbox_1000),
            "selector": self.selector,
            "explanation": self.explanation,
            "css_patch": self.css_patch,
            "fix_type": self.fix_type,
            "repair_hint": self.repair_hint,
            "grounded_evidence": dict(self.grounded_evidence),
            "telemetry_warnings": list(self.telemetry_warnings),
        }


@dataclass(frozen=True)
class GroundingResult:
    """Result of grounding a raw VLM or audit report against real browser telemetry."""

    verdict: str
    scores: dict[str, float]
    defects: list[GroundedDefect]
    rejected_defects: list[dict[str, Any]]
    rejected_hallucinations: list[HallucinationRecord]
    css_patches: list[dict[str, Any]]
    non_css_repairs: list[dict[str, Any]]
    facts_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "scores": dict(self.scores),
            "defects": [d.to_dict() for d in self.defects],
            "rejected_defects": list(self.rejected_defects),
            "rejected_hallucinations": [h.to_dict() for h in self.rejected_hallucinations],
            "css_patches": list(self.css_patches),
            "non_css_repairs": list(self.non_css_repairs),
            "facts_summary": dict(self.facts_summary),
        }


@dataclass(frozen=True)
class SourceLocation:
    """Exact repository file:line pointer matching a CSS selector token."""

    file: str
    line: int
    snippet: str
    token: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "snippet": self.snippet,
            "token": self.token,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


def _coerce_report(report: Any) -> tuple[str, dict[str, float], list[dict[str, Any]]]:
    """Normalize PixelCriticOutput, ViewportAuditReport, AuditRunResult, or dict."""
    if hasattr(report, "model_dump") and callable(report.model_dump):
        raw = report.model_dump()
    elif hasattr(report, "to_dict") and callable(report.to_dict):
        raw = report.to_dict()
    elif isinstance(report, dict):
        raw = report
    else:
        raise TypeError(f"Unsupported report type: {type(report).__name__}")

    verdict = str(raw.get("verdict", "needs_polish"))
    scores_raw = raw.get("scores") or {}
    scores = {
        "visual_craft": float(scores_raw.get("visual_craft", 5.0)),
        "usability_a11y": float(scores_raw.get("usability_a11y", 5.0)),
        "anti_slop": float(scores_raw.get("anti_slop", 5.0)),
    }
    raw_defects = raw.get("defects") or []
    defects: list[dict[str, Any]] = []
    for item in raw_defects:
        if hasattr(item, "model_dump") and callable(item.model_dump):
            defects.append(item.model_dump())
        elif hasattr(item, "to_dict") and callable(item.to_dict):
            defects.append(item.to_dict())
        elif isinstance(item, dict):
            defects.append(dict(item))
    return verdict, scores, defects


def _infer_viewport_kind(defects: Sequence[dict[str, Any]], live_page: Any | None) -> str:
    for d in defects:
        vp = str(d.get("viewport", "")).strip().lower()
        if vp in ("desktop", "mobile"):
            return vp
    if live_page is not None:
        vp_size = getattr(live_page, "viewport_size", None) or {}
        width = int(vp_size.get("width", 1440) or 1440)
        return "mobile" if width <= 600 else "desktop"
    return "desktop"


def _resolve_facts_and_page(
    page_or_facts: Any,
    live_page: Any | None,
    defects: Sequence[dict[str, Any]],
) -> tuple[PageGroundingFacts, Any | None]:
    active_page = live_page
    if callable(getattr(page_or_facts, "evaluate", None)):
        active_page = page_or_facts
        vp_kind = _infer_viewport_kind(defects, active_page)
        return extract_grounding_facts(active_page, viewport_kind=vp_kind), active_page

    if isinstance(page_or_facts, PageGroundingFacts):
        return page_or_facts, active_page

    if isinstance(page_or_facts, str):
        parsed = json.loads(page_or_facts)
        if not isinstance(parsed, dict):
            raise ValueError("Serialized grounding facts must decode to a JSON object")
        return PageGroundingFacts.from_dict(parsed), active_page

    if isinstance(page_or_facts, dict):
        return PageGroundingFacts.from_dict(page_or_facts), active_page

    raise TypeError(
        f"page_or_facts must be a Playwright Page, PageGroundingFacts, dict, or JSON str; "
        f"got {type(page_or_facts).__name__}"
    )


def _split_selector_branches(selector: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    for ch in selector:
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch in ("(", "["):
            depth += 1
            buf.append(ch)
            continue
        if ch in (")", "]"):
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if ch == "," and depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_branch_tokens(branch: str) -> tuple[list[str], list[str], list[str], list[str]]:
    """Extract (tags, classes, ids, pc_ids) from a single CSS selector branch."""
    pc_ids = _DATA_PC_ID_RE.findall(branch)
    stripped = _ATTR_BLOCK_RE.sub("", branch)
    stripped = _PSEUDO_RE.sub("", stripped)
    segments = [seg for seg in re.split(r"[\s>+~]+", stripped.strip()) if seg]

    tags: list[str] = []
    classes: list[str] = []
    ids: list[str] = []
    for seg in segments:
        if seg == "*":
            continue
        m_tag = _TAG_PREFIX_RE.match(seg)
        if m_tag:
            tags.append(m_tag.group(1).lower())
        classes.extend(_CLASS_TOKEN_RE.findall(seg))
        ids.extend(_ID_TOKEN_RE.findall(seg))
    return tags, classes, ids, pc_ids


def _count_selector_matches(
    selector: str,
    facts: PageGroundingFacts,
    live_page: Any | None,
) -> int | None:
    """Return exact selector match count (0 when absent, None only when indeterminate offline)."""
    sel = selector.strip()
    if not sel:
        return 0

    if live_page is not None:
        count = live_page.evaluate(
            "(s) => { try { return document.querySelectorAll(s).length; } catch (_e) { return -1; } }",
            sel,
        )
        return 0 if count < 0 else int(count)

    norm_sel = re.sub(r"\s*([>+~])\s*", r" \1 ", sel)
    norm_sel = re.sub(r"\s+", " ", norm_sel).strip()
    if sel in facts.selectors_present:
        return facts.selectors_present[sel]
    if norm_sel in facts.selectors_present:
        return facts.selectors_present[norm_sel]

    branches = _split_selector_branches(sel)
    if not branches:
        return 0

    class_set = set(facts.classes_present)
    id_set = set(facts.ids_present)
    has_full_tags = facts.telemetry_complete or len(facts.tag_counts) > 1
    has_full_classes = facts.telemetry_complete or len(class_set) > 0
    has_full_ids = facts.telemetry_complete or len(id_set) > 0

    all_definitely_zero = True
    for branch in branches:
        tags, classes, ids, pc_ids = _parse_branch_tokens(branch)
        branch_zero = False

        if pc_ids and facts.node_id_map:
            if any(pid not in facts.node_id_map for pid in pc_ids):
                branch_zero = True

        if not branch_zero:
            for tag in tags:
                if tag == "h1" and facts.h1_count == 0:
                    branch_zero = True
                    break
                if has_full_tags and facts.tag_counts.get(tag, 0) == 0:
                    branch_zero = True
                    break

        if not branch_zero and has_full_classes:
            for cls_name in classes:
                if cls_name not in class_set:
                    branch_zero = True
                    break

        if not branch_zero and has_full_ids:
            for id_name in ids:
                if id_name not in id_set:
                    branch_zero = True
                    break

        if not branch_zero:
            all_definitely_zero = False
            break

    return 0 if all_definitely_zero else None


def _selector_targets_missing_tag(
    selector: str,
    facts: PageGroundingFacts,
) -> str | None:
    """Return missing tag name if selector strictly requires a tag whose DOM count is 0."""
    branches = _split_selector_branches(selector)
    if not branches:
        return None
    has_full_tags = facts.telemetry_complete or len(facts.tag_counts) > 1
    missing_per_branch: list[str | None] = []
    for branch in branches:
        tags, _classes, _ids, _pc = _parse_branch_tokens(branch)
        missing_tag: str | None = None
        for tag in tags:
            if tag == "h1" and facts.h1_count == 0:
                missing_tag = "h1"
                break
            if has_full_tags and facts.tag_counts.get(tag, 0) == 0:
                missing_tag = tag
                break
        missing_per_branch.append(missing_tag)
    if all(m is not None for m in missing_per_branch):
        return missing_per_branch[0]
    return None


def _find_matching_image_fact(
    selector: str,
    facts: PageGroundingFacts,
    live_page: Any | None,
) -> dict[str, Any] | None:
    """Find image telemetry for a defect targeting an <img> element."""
    if live_page is not None:
        info = live_page.evaluate(
            """(sel) => {
              try {
                const el = document.querySelector(sel);
                if (!el) return null;
                const img = el.tagName.toLowerCase() === "img" ? el : el.querySelector("img");
                if (!img) return null;
                const rect = img.getBoundingClientRect();
                const nw = img.naturalWidth || 0;
                const nh = img.naturalHeight || 0;
                const complete = Boolean(img.complete);
                const missing = !complete || nw === 0;
                let dist = null;
                if (!missing && nh > 0 && rect.width > 10 && rect.height > 10) {
                  dist = Math.round(Math.abs((nw / nh) / (rect.width / rect.height) - 1) * 1000) / 10;
                }
                return {
                  selector: sel,
                  src: img.getAttribute("src") || img.currentSrc || "",
                  complete,
                  natural_width: nw,
                  natural_height: nh,
                  rendered_width: Math.round(rect.width),
                  rendered_height: Math.round(rect.height),
                  aspect_distortion_pct: dist,
                  missing_resource: missing,
                };
              } catch (_e) {
                return null;
              }
            }""",
            selector,
        )
        if isinstance(info, dict):
            return info

    sel_clean = selector.strip()
    branches = _split_selector_branches(sel_clean)
    req_classes: set[str] = set()
    req_ids: set[str] = set()
    for b in branches:
        _tags, cls_list, id_list, _pc = _parse_branch_tokens(b)
        req_classes.update(cls_list)
        req_ids.update(id_list)

    for img in facts.images:
        if img.get("selector") == sel_clean:
            return img
        img_id = str(img.get("id") or "")
        img_classes = set(img.get("classes") or ())
        if req_ids and img_id in req_ids:
            return img
        if req_classes and req_classes.issubset(img_classes):
            return img

    if len(facts.images) == 1 and "img" in sel_clean.lower():
        return facts.images[0]
    return None


def _selector_matches_any_overlap(
    selector: str,
    facts: PageGroundingFacts,
    live_page: Any | None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Check whether browser overlap telemetry recorded any collision involving `selector`."""
    if not facts.overlaps:
        return False, []

    sel_clean = selector.strip()
    matched: list[dict[str, Any]] = []
    for ov in facts.overlaps:
        candidates = {
            str(ov.get("selector_a", "")),
            str(ov.get("selector_b", "")),
            *(str(a) for a in (ov.get("ancestors_a") or ())),
            *(str(b) for b in (ov.get("ancestors_b") or ())),
        }
        if sel_clean in candidates:
            matched.append(ov)

    if matched:
        return True, matched

    # When live_page is available, verify DOM containment between `selector` and overlap nodes.
    if live_page is not None:
        matched_indices: list[int] = live_page.evaluate(
            """([sel, pairs]) => {
              let targets;
              try { targets = Array.from(document.querySelectorAll(sel)); } catch (_e) { return []; }
              if (targets.length === 0) return [];
              const hits = [];
              for (let i = 0; i < pairs.length; i++) {
                const [sa, sb] = pairs[i];
                let ea = null, eb = null;
                try { ea = sa ? document.querySelector(sa) : null; } catch (_e) {}
                try { eb = sb ? document.querySelector(sb) : null; } catch (_e) {}
                const ok = targets.some((t) =>
                  (ea && (t === ea || t.contains(ea) || ea.contains(t))) ||
                  (eb && (t === eb || t.contains(eb) || eb.contains(t)))
                );
                if (ok) hits.push(i);
              }
              return hits;
            }""",
            [sel_clean, [[ov.get("selector_a", ""), ov.get("selector_b", "")] for ov in facts.overlaps]],
        )
        if matched_indices:
            return True, [facts.overlaps[idx] for idx in matched_indices]

    return False, []


def _selector_matches_any_occlusion(
    selector: str,
    facts: PageGroundingFacts,
    live_page: Any | None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Check whether browser elementFromPoint telemetry recorded occlusion on `selector`."""
    if not facts.occlusions:
        return False, []

    sel_clean = selector.strip()
    matched: list[dict[str, Any]] = []
    for occ in facts.occlusions:
        candidates = {
            str(occ.get("target_selector", "")),
            str(occ.get("target_tag", "")),
            str(occ.get("occluder_selector", "")),
            *(str(a) for a in (occ.get("target_ancestors") or ())),
        }
        if sel_clean in candidates:
            matched.append(occ)
    if matched:
        return True, matched

    if live_page is not None:
        matched_indices: list[int] = live_page.evaluate(
            """([sel, targets]) => {
              let els;
              try { els = Array.from(document.querySelectorAll(sel)); } catch (_e) { return []; }
              if (els.length === 0) return [];
              const hits = [];
              for (let i = 0; i < targets.length; i++) {
                let tEl = null;
                try { tEl = targets[i] ? document.querySelector(targets[i]) : null; } catch (_e) {}
                if (tEl && els.some((e) => e === tEl || e.contains(tEl) || tEl.contains(e))) {
                  hits.push(i);
                }
              }
              return hits;
            }""",
            [sel_clean, [occ.get("target_selector", "") for occ in facts.occlusions]],
        )
        if matched_indices:
            return True, [facts.occlusions[idx] for idx in matched_indices]

    return False, []


def _infer_grounded_verdict(scores: dict[str, float], defects: Sequence[GroundedDefect]) -> str:
    if len(defects) == 0:
        if (
            scores.get("visual_craft", 0.0) >= 7.5
            and scores.get("usability_a11y", 0.0) >= 7.5
            and scores.get("anti_slop", 0.0) >= 7.5
        ):
            return "clean"
        return "needs_polish"

    critical_count = sum(1 for d in defects if d.severity == "critical")
    major_count = sum(1 for d in defects if d.severity == "major")
    if critical_count >= 1 or major_count >= 3:
        return "broken"
    return "needs_polish"


def filter_grounded_output(
    report: Any,
    page_or_facts: Any,
    *,
    live_page: Any | None = None,
) -> GroundingResult:
    """Filter a VLM or audit report against real browser DOM & computed-style telemetry.

    Hard-rejects fabricated selectors, non-existent elements (e.g. h1 when h1_count==0),
    unsupported numeric telemetry (e.g. 92% occlusion or 1182px overlap with no measured
    intersection), and strips bogus CSS patches attached to missing/404 images
    (naturalWidth===0) by reclassifying them as non-CSS asset repairs.
    """
    _raw_verdict, scores, raw_defects = _coerce_report(report)
    facts, active_page = _resolve_facts_and_page(page_or_facts, live_page, raw_defects)

    kept_defects: list[GroundedDefect] = []
    rejected_defects: list[dict[str, Any]] = []
    hallucinations: list[HallucinationRecord] = []
    css_patches: list[dict[str, Any]] = []
    non_css_repairs: list[dict[str, Any]] = []

    for defect in raw_defects:
        defect_id = str(defect.get("id", "")) or None
        category = str(defect.get("category", "")).strip()
        severity = str(defect.get("severity", "major")).strip()
        viewport = str(defect.get("viewport", facts.viewport.get("k", "desktop"))).strip()
        selector = str(defect.get("selector", "")).strip()
        explanation = str(defect.get("explanation", "")).strip()
        raw_bbox = defect.get("bbox_1000") or [0, 0, 1, 1]
        bbox = (int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3]))

        raw_patch = defect.get("css_patch")
        patch_dict: dict[str, Any] | None = dict(raw_patch) if isinstance(raw_patch, dict) else None
        patch_selector = str(patch_dict.get("selector", "")).strip() if patch_dict else ""

        reject_defect = False
        warnings: list[str] = []
        evidence: dict[str, Any] = {}

        # 1. Check fabricated element claims (e.g. h1 claimed when h1_count == 0).
        missing_tag = _selector_targets_missing_tag(selector, facts)
        if missing_tag is not None:
            reject_defect = True
            hallucinations.append(
                HallucinationRecord(
                    defect_id=defect_id,
                    category=category,
                    selector=selector,
                    reason_code="fabricated_element_claim",
                    message=(
                        f"Defect selector {selector!r} targets <{missing_tag}>, "
                        f"but DOM telemetry reports {missing_tag}_count=0."
                    ),
                    action="rejected_defect",
                    claimed_value=missing_tag,
                    grounded_value=f"{missing_tag}_count=0",
                )
            )
        elif facts.h1_count == 0 and _H1_CLAIM_RE.search(explanation):
            reject_defect = True
            hallucinations.append(
                HallucinationRecord(
                    defect_id=defect_id,
                    category=category,
                    selector=selector,
                    reason_code="fabricated_element_claim",
                    message="Defect explanation references an <h1> heading, but DOM telemetry reports h1_count=0.",
                    action="rejected_defect",
                    claimed_value="h1",
                    grounded_value="h1_count=0",
                )
            )

        # 2. Check defect selector existence on real DOM.
        sel_count = _count_selector_matches(selector, facts, active_page)
        if sel_count == 0:
            reject_defect = True
            if missing_tag is None:
                hallucinations.append(
                    HallucinationRecord(
                        defect_id=defect_id,
                        category=category,
                        selector=selector,
                        reason_code="selector_zero_matches",
                        message=f"Defect selector {selector!r} matched 0 elements on the DOM.",
                        action="rejected_defect",
                        claimed_value=selector,
                        grounded_value="0 matches",
                    )
                )
        elif sel_count is not None:
            evidence["selector_matches"] = sel_count

        # 3. Check CSS patch selector existence on real DOM (always log even if defect already rejected!).
        if patch_dict is not None and patch_selector:
            patch_count = _count_selector_matches(patch_selector, facts, active_page)
            if patch_count == 0:
                hallucinations.append(
                    HallucinationRecord(
                        defect_id=defect_id,
                        category=category,
                        selector=patch_selector,
                        reason_code="patch_selector_zero_matches",
                        message=f"CSS patch selector {patch_selector!r} matched 0 elements on the DOM.",
                        action="rejected_defect" if reject_defect else "stripped_css_patch",
                        claimed_value=patch_selector,
                        grounded_value="0 matches",
                    )
                )
                patch_dict = None
                warnings.append(f"Stripped CSS patch targeting non-existent selector {patch_selector!r}.")

        # 4. Check unsupported numeric telemetry hallucinations.
        # 4a. Occlusion % / elementFromPoint claims
        occ_match = _OCCLUSION_PCT_RE.search(explanation)
        claims_occlusion_metric = bool(occ_match or _ELEMENT_FROM_POINT_RE.search(explanation))
        if claims_occlusion_metric or category == "z_index_occlusion":
            has_occ, matched_occs = _selector_matches_any_occlusion(selector, facts, active_page)
            claimed_pct_str = (
                (occ_match.group(1) or occ_match.group(2)) if occ_match else None
            )
            if not has_occ and (facts.telemetry_complete or claims_occlusion_metric):
                claimed_label = f"{claimed_pct_str}% occlusion" if claimed_pct_str else "elementFromPoint occlusion"
                hallucinations.append(
                    HallucinationRecord(
                        defect_id=defect_id,
                        category=category,
                        selector=selector,
                        reason_code="unsupported_numeric_telemetry",
                        message=(
                            f"Claimed {claimed_label} on {selector!r}, but browser telemetry "
                            f"recorded 0 fixed/sticky occlusions."
                        ),
                        action="rejected_defect" if (reject_defect or category == "z_index_occlusion") else "flagged_claim",
                        claimed_value=claimed_label,
                        grounded_value="0% occlusion (0 measured occlusions)",
                    )
                )
                if category == "z_index_occlusion":
                    reject_defect = True
            elif has_occ and claimed_pct_str is not None:
                claimed_val = float(claimed_pct_str)
                max_occ = max(float(o.get("occlusion_pct", 0.0)) for o in matched_occs)
                evidence["measured_occlusion_pct"] = max_occ
                if abs(claimed_val - max_occ) > 35.0:
                    hallucinations.append(
                        HallucinationRecord(
                            defect_id=defect_id,
                            category=category,
                            selector=selector,
                            reason_code="unsupported_numeric_telemetry",
                            message=(
                                f"Claimed {claimed_val:.1f}% occlusion on {selector!r} diverges "
                                f"from measured browser occlusion ({max_occ:.1f}%)."
                            ),
                            action="flagged_claim",
                            claimed_value=f"{claimed_pct_str}%",
                            grounded_value=f"{max_occ:.1f}%",
                        )
                    )
                    warnings.append(f"Measured occlusion is {max_occ:.1f}%, not {claimed_pct_str}%.")

        # 4b. Overlap collision px / % claims
        has_overlap_context = category == "element_overlap_collision" or bool(
            _OVERLAP_CONTEXT_RE.search(explanation)
        )
        ov_px_match = _OVERLAP_PX_RE.search(explanation) if has_overlap_context else None
        ov_pct_match = _OVERLAP_PCT_RE.search(explanation)
        if category == "element_overlap_collision" or ov_px_match or ov_pct_match:
            has_ov, matched_ovs = _selector_matches_any_overlap(selector, facts, active_page)
            if facts.telemetry_complete and not has_ov:
                claimed_desc = (
                    f"{ov_px_match.group(1)}x{ov_px_match.group(2)}px overlap"
                    if ov_px_match
                    else (
                        f"{ov_pct_match.group(1) or ov_pct_match.group(2)}% overlap"
                        if ov_pct_match
                        else "element overlap collision"
                    )
                )
                hallucinations.append(
                    HallucinationRecord(
                        defect_id=defect_id,
                        category=category,
                        selector=selector,
                        reason_code="unsupported_numeric_telemetry",
                        message=(
                            f"Claimed {claimed_desc} on {selector!r}, but browser geometry "
                            f"telemetry recorded no overlap involving this element."
                        ),
                        action="rejected_defect" if category == "element_overlap_collision" else "flagged_claim",
                        claimed_value=claimed_desc,
                        grounded_value="0 overlaps",
                    )
                )
                if category == "element_overlap_collision":
                    reject_defect = True
            elif has_ov and ov_px_match:
                claimed_w = int(ov_px_match.group(1))
                claimed_h = int(ov_px_match.group(2))
                max_w = max(int(o.get("overlap_w", 0)) for o in matched_ovs)
                max_h = max(int(o.get("overlap_h", 0)) for o in matched_ovs)
                evidence["measured_overlap_px"] = [max_w, max_h]
                if claimed_w > max(max_w * 2.5 + 40, 120) or claimed_h > max(max_h * 2.5 + 40, 120):
                    hallucinations.append(
                        HallucinationRecord(
                            defect_id=defect_id,
                            category=category,
                            selector=selector,
                            reason_code="unsupported_numeric_telemetry",
                            message=(
                                f"Claimed {claimed_w}x{claimed_h}px overlap on {selector!r} exceeds "
                                f"measured browser intersection ({max_w}x{max_h}px)."
                            ),
                            action="flagged_claim",
                            claimed_value=f"{claimed_w}x{claimed_h}px",
                            grounded_value=f"{max_w}x{max_h}px",
                        )
                    )
                    warnings.append(
                        f"Measured overlap is {max_w}x{max_h}px, not {claimed_w}x{claimed_h}px."
                    )

        # 4c. Horizontal overflow px claim when scrollWidth <= viewport width
        if (category == "horizontal_overflow" or _OVERFLOW_PX_RE.search(explanation)) and facts.overflow_x_px == 0:
            if facts.telemetry_complete or category == "horizontal_overflow":
                hallucinations.append(
                    HallucinationRecord(
                        defect_id=defect_id,
                        category=category,
                        selector=selector,
                        reason_code="unsupported_numeric_telemetry",
                        message=(
                            f"Claimed horizontal overflow on {selector!r}, but browser telemetry "
                            f"reports scroll_width={facts.scroll_width} <= viewport_w={facts.viewport.get('w')} (ovx=0)."
                        ),
                        action="rejected_defect" if category == "horizontal_overflow" else "flagged_claim",
                        claimed_value="horizontal_overflow",
                        grounded_value=f"scroll_width={facts.scroll_width}, ovx=0",
                    )
                )
                if category == "horizontal_overflow":
                    reject_defect = True

        # 4d. Contrast ratio claim contradicted by measured contrast telemetry
        if category == "wcag_contrast_fail" and selector in facts.contrast_samples:
            measured_cr = facts.contrast_samples[selector]
            evidence["measured_contrast_ratio"] = measured_cr
            cr_match = _CONTRAST_RATIO_RE.search(explanation)
            if cr_match:
                claimed_cr = float(cr_match.group(1))
                if measured_cr >= 4.5 and claimed_cr < 4.5:
                    hallucinations.append(
                        HallucinationRecord(
                            defect_id=defect_id,
                            category=category,
                            selector=selector,
                            reason_code="unsupported_numeric_telemetry",
                            message=(
                                f"Claimed contrast ratio {claimed_cr}:1 on {selector!r}, but browser "
                                f"telemetry measured passing contrast {measured_cr}:1."
                            ),
                            action="rejected_defect",
                            claimed_value=f"{claimed_cr}:1",
                            grounded_value=f"{measured_cr}:1",
                        )
                    )
                    reject_defect = True

        if reject_defect:
            rejected_defects.append(defect)
            continue

        # 5. Missing/404 image check: strip bogus CSS patch when naturalWidth === 0
        #    and reclassify repair hint as non-CSS asset repair (`fix_type="asset_or_markup"`).
        fix_type: FixType = "css"
        repair_hint: str | None = None
        grounded_explanation = explanation

        if category == "broken_or_unmatted_image":
            img_info = _find_matching_image_fact(selector, facts, active_page)
            if img_info is not None:
                evidence["image"] = {
                    "src": img_info.get("src", ""),
                    "natural_width": img_info.get("natural_width", 0),
                    "natural_height": img_info.get("natural_height", 0),
                    "missing_resource": bool(img_info.get("missing_resource", False)),
                    "aspect_distortion_pct": img_info.get("aspect_distortion_pct"),
                }
                dist_match = _DISTORTION_PCT_RE.search(explanation)
                claimed_dist_pct = (
                    (dist_match.group(1) or dist_match.group(2)) if dist_match else None
                )

                if img_info.get("missing_resource") or int(img_info.get("natural_width", 0)) == 0:
                    fix_type = "asset_or_markup"
                    src = str(img_info.get("src") or "<empty>")
                    repair_hint = (
                        f"Missing or failed image asset (naturalWidth=0, src={src!r}). "
                        f"Fix the image URL, asset path, or HTML fallback markup; CSS rules "
                        f"(such as object-fit/width/height) cannot restore a missing resource."
                    )
                    if patch_dict is not None:
                        hallucinations.append(
                            HallucinationRecord(
                                defect_id=defect_id,
                                category=category,
                                selector=selector,
                                reason_code="missing_asset_css_patch_stripped",
                                message=(
                                    f"Stripped CSS patch on {selector!r} because target <img> has "
                                    f"naturalWidth=0 (missing asset {src!r}); reclassified to asset_or_markup."
                                ),
                                action="stripped_css_patch",
                                claimed_value=json.dumps(patch_dict.get("declarations", {}), sort_keys=True),
                                grounded_value="naturalWidth=0 (missing asset)",
                            )
                        )
                        patch_dict = None
                    if claimed_dist_pct is not None:
                        hallucinations.append(
                            HallucinationRecord(
                                defect_id=defect_id,
                                category=category,
                                selector=selector,
                                reason_code="unsupported_numeric_telemetry",
                                message=(
                                    f"Claimed {claimed_dist_pct}% aspect distortion on {selector!r}, "
                                    f"but target <img> failed to load (naturalWidth=0; distortion is undefined)."
                                ),
                                action="flagged_claim",
                                claimed_value=f"{claimed_dist_pct}%",
                                grounded_value="naturalWidth=0 (distortion undefined)",
                            )
                        )
                        warnings.append(
                            f"Rejected fabricated {claimed_dist_pct}% distortion claim (naturalWidth=0)."
                        )
                        grounded_explanation = (
                            f"Image asset failed to load (naturalWidth=0, src={src!r}); "
                            f"requires asset/markup repair rather than CSS."
                        )
                elif claimed_dist_pct is not None and img_info.get("aspect_distortion_pct") is not None:
                    actual_dist = float(img_info["aspect_distortion_pct"])
                    claimed_dist = float(claimed_dist_pct)
                    if abs(claimed_dist - actual_dist) > max(20.0, actual_dist * 0.5):
                        hallucinations.append(
                            HallucinationRecord(
                                defect_id=defect_id,
                                category=category,
                                selector=selector,
                                reason_code="unsupported_numeric_telemetry",
                                message=(
                                    f"Claimed {claimed_dist:.1f}% aspect distortion on {selector!r}, "
                                    f"but measured distortion is {actual_dist:.1f}%."
                                ),
                                action="flagged_claim",
                                claimed_value=f"{claimed_dist_pct}%",
                                grounded_value=f"{actual_dist:.1f}%",
                            )
                        )
                        warnings.append(
                            f"Measured aspect distortion is {actual_dist:.1f}%, not {claimed_dist_pct}%."
                        )

        reindexed_id = f"d{len(kept_defects) + 1}"
        grounded_item = GroundedDefect(
            id=reindexed_id,
            category=category,
            severity=severity,
            viewport=viewport,
            bbox_1000=bbox,
            selector=selector,
            explanation=grounded_explanation,
            css_patch=patch_dict,
            fix_type=fix_type,
            repair_hint=repair_hint,
            grounded_evidence=evidence,
            telemetry_warnings=tuple(warnings),
        )
        kept_defects.append(grounded_item)

        if patch_dict is not None:
            css_patches.append(patch_dict)
        elif fix_type == "asset_or_markup":
            non_css_repairs.append(
                {
                    "defect_id": reindexed_id,
                    "category": category,
                    "selector": selector,
                    "fix_type": fix_type,
                    "repair_hint": repair_hint,
                    "src": (evidence.get("image") or {}).get("src", ""),
                }
            )

    grounded_verdict = _infer_grounded_verdict(scores, kept_defects)
    return GroundingResult(
        verdict=grounded_verdict,
        scores=scores,
        defects=kept_defects,
        rejected_defects=rejected_defects,
        rejected_hallucinations=hallucinations,
        css_patches=css_patches,
        non_css_repairs=non_css_repairs,
        facts_summary={
            "viewport": dict(facts.viewport),
            "h1_count": facts.h1_count,
            "scroll_width": facts.scroll_width,
            "overflow_x_px": facts.overflow_x_px,
            "broken_img_count": len(facts.broken_img_srcs),
            "measured_overlaps": len(facts.overlaps),
            "measured_occlusions": len(facts.occlusions),
        },
    )


# ---------------------------------------------------------------------------
# Pure-Python Selector -> Source-File Mapper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SelectorQuery:
    raw_selector: str
    # List of (priority_rank, display_token, compiled_regex, extensions_hint)
    # Lower priority_rank wins when ranking matches for a selector.
    matchers: tuple[tuple[int, str, re.Pattern[str], frozenset[str] | None], ...]


def _build_selector_query(selector: str) -> _SelectorQuery:
    """Compile prioritized source-code regex matchers for a CSS selector."""
    branches = _split_selector_branches(selector)
    matchers: list[tuple[int, str, re.Pattern[str], frozenset[str] | None]] = []
    seen_tokens: set[tuple[int, str, str]] = set()

    def _add(
        rank: int,
        token: str,
        pattern: str,
        exts: frozenset[str] | None = None,
        flags: int = 0,
    ) -> None:
        key = (rank, token, pattern)
        if key in seen_tokens:
            return
        seen_tokens.add(key)
        matchers.append((rank, token, re.compile(pattern, flags), exts))

    css_exts = frozenset({".css", ".scss", ".html", ".vue", ".svelte"})
    markup_exts = frozenset({".html", ".tsx", ".jsx", ".vue", ".svelte", ".ts", ".js"})

    for branch in branches:
        # Extract data-testid attributes first (highest precision).
        for tid in _DATA_TESTID_RE.findall(branch):
            esc_tid = re.escape(tid)
            _add(
                0,
                f'[data-testid="{tid}"]',
                rf"""data-testid\s*=\s*["'`{{][^"'`}}]*\b{esc_tid}\b|["']data-testid["']\s*:\s*["']{esc_tid}["']""",
                markup_exts,
            )

        stripped = _ATTR_BLOCK_RE.sub("", branch)
        stripped = _PSEUDO_RE.sub("", stripped)
        segments = [seg for seg in re.split(r"[\s>+~]+", stripped.strip()) if seg and seg != "*"]
        if not segments:
            continue

        # Process rightmost (leaf target) segment first at higher priority, then ancestors.
        for depth_from_leaf, seg in enumerate(reversed(segments)):
            base_rank = 0 if depth_from_leaf == 0 else 10 + depth_from_leaf * 2
            m_tag = _TAG_PREFIX_RE.match(seg)
            tag = m_tag.group(1).lower() if m_tag else None
            cls_list = _CLASS_TOKEN_RE.findall(seg)
            id_list = _ID_TOKEN_RE.findall(seg)

            # Tag + Class compound match (e.g. `aside.banner-float` -> `<aside ... class="...banner-float..."` or `aside.banner-float {`)
            if tag and cls_list:
                for cls_name in cls_list:
                    esc_tag = re.escape(tag)
                    esc_cls = re.escape(cls_name)
                    token = f"{tag}.{cls_name}"
                    # CSS compound selector
                    _add(
                        base_rank,
                        token,
                        rf"\b{esc_tag}\.{esc_cls}(?![a-zA-Z0-9_-])",
                        css_exts,
                    )
                    # Markup tag with matching class/className
                    _add(
                        base_rank,
                        token,
                        rf"<\s*{esc_tag}\b[^>]*\b(?:class|className)\s*=\s*[^>]*?(?<![a-zA-Z0-9_-]){esc_cls}(?![a-zA-Z0-9_-])",
                        markup_exts,
                        flags=re.IGNORECASE,
                    )

            # ID selectors (e.g. `#hero-cta`)
            for id_name in id_list:
                esc_id = re.escape(id_name)
                token = f"#{id_name}"
                _add(
                    base_rank + 1,
                    token,
                    rf"#{esc_id}(?![a-zA-Z0-9_-])",
                    css_exts,
                )
                _add(
                    base_rank + 2,
                    token,
                    rf"""\bid\s*=\s*["'`{{][^"'`}}]*?(?<![a-zA-Z0-9_-]){esc_id}(?![a-zA-Z0-9_-])""",
                    markup_exts,
                )

            # Class selectors (e.g. `.size-chip`)
            for cls_name in cls_list:
                esc_cls = re.escape(cls_name)
                token = f".{cls_name}"
                # CSS rule definition
                _add(
                    base_rank + 1,
                    token,
                    rf"(?<![a-zA-Z0-9_-])\.{esc_cls}(?![a-zA-Z0-9_-])",
                    css_exts,
                )
                # HTML/JSX/TSX/Vue/Svelte class or className attribute or string literal
                _add(
                    base_rank + 2,
                    token,
                    rf"""\b(?:class|className)\s*=\s*(?:["'`]|{{)[^"'`}}\n]*?(?<![a-zA-Z0-9_-]){esc_cls}(?![a-zA-Z0-9_-])""",
                    markup_exts,
                )
                # Utility / clsx / cn class token inside JS/TS/TSX/JSX string literal
                _add(
                    base_rank + 4,
                    token,
                    rf"""["'`][^"'`\n]*?(?<![a-zA-Z0-9_-]){esc_cls}(?![a-zA-Z0-9_-])[^"'`\n]*?["'`]""",
                    frozenset({".tsx", ".jsx", ".ts", ".js"}),
                )

            # Pure semantic tag selector (only when the whole selector has NO class/id/testid)
            if depth_from_leaf == 0 and tag and not cls_list and not id_list and not matchers:
                esc_tag = re.escape(tag)
                _add(
                    base_rank + 5,
                    tag,
                    rf"(?:^|[\s,>+~]){esc_tag}\s*\{{",
                    css_exts,
                )
                _add(
                    base_rank + 6,
                    tag,
                    rf"<\s*{esc_tag}(?:\s|>|/)",
                    markup_exts,
                    flags=re.IGNORECASE,
                )

    return _SelectorQuery(raw_selector=selector, matchers=tuple(matchers))


def _is_binary_source_file(path: Path) -> bool:
    try:
        if path.stat().st_size > MAX_SOURCE_FILE_BYTES:
            return True
        with path.open("rb") as fh:
            chunk = fh.read(4096)
        return b"\x00" in chunk
    except OSError:
        return True


def _iter_source_files(root: Path) -> list[tuple[str, str, str]]:
    """Walk `root` skipping ignored directories & binary files, returning (rel_path, ext, text)."""
    files: list[tuple[str, str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")
        )
        for filename in sorted(filenames):
            fpath = Path(dirpath) / filename
            ext = fpath.suffix.lower()
            if ext not in SOURCE_EXTENSIONS:
                continue
            if _is_binary_source_file(fpath):
                continue
            try:
                text = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel_path = fpath.relative_to(root).as_posix()
            files.append((rel_path, ext, text))
    return files


def map_selectors_to_source(
    selectors: Sequence[str],
    repo_root: Path | str,
    *,
    max_matches_per_selector: int = 5,
) -> dict[str, list[SourceLocation]]:
    """Scan repository source files (.css/.scss/.html/.tsx/.jsx/.vue/.svelte/.ts/.js)
    and return exact file:line SourceLocation pointers for each CSS selector.
    """
    if max_matches_per_selector <= 0:
        raise ValueError(
            f"max_matches_per_selector must be positive, got {max_matches_per_selector}"
        )

    root = Path(repo_root).resolve()
    unique_selectors = list(dict.fromkeys(selectors))
    results: dict[str, list[SourceLocation]] = {sel: [] for sel in unique_selectors}
    if not unique_selectors or not root.is_dir():
        return results

    queries = [_build_selector_query(sel) for sel in unique_selectors]
    # Per selector: map (rel_path, line_no) -> (best_rank, SourceLocation)
    hits_by_selector: dict[str, dict[tuple[str, int], tuple[int, SourceLocation]]] = {
        sel: {} for sel in unique_selectors
    }

    for rel_path, ext, text in _iter_source_files(root):
        lines = text.splitlines()
        for query in queries:
            if not query.matchers:
                continue
            sel_hits = hits_by_selector[query.raw_selector]
            applicable = [m for m in query.matchers if m[3] is None or ext in m[3]]
            if not applicable:
                continue
            for line_no, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                for rank, token, regex, _exts in applicable:
                    if regex.search(line):
                        loc_key = (rel_path, line_no)
                        prev = sel_hits.get(loc_key)
                        if prev is None or rank < prev[0]:
                            snippet = line.strip()[:MAX_SNIPPET_CHARS]
                            sel_hits[loc_key] = (
                                rank,
                                SourceLocation(
                                    file=rel_path,
                                    line=line_no,
                                    snippet=snippet,
                                    token=token,
                                ),
                            )
                        break

    for sel in unique_selectors:
        ranked = sorted(
            hits_by_selector[sel].values(),
            key=lambda item: (item[0], item[1].file, item[1].line),
        )
        results[sel] = [loc for _rank, loc in ranked[:max_matches_per_selector]]

    return results


__all__ = [
    "FixType",
    "GroundedDefect",
    "GroundingResult",
    "HallucinationAction",
    "HallucinationRecord",
    "SKIP_DIRS",
    "SOURCE_EXTENSIONS",
    "SourceLocation",
    "filter_grounded_output",
    "map_selectors_to_source",
]
