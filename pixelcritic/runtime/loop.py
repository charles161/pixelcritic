# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Closed-loop visual audit, Playwright CSS patch verification, and annotated PNG generator."""

from __future__ import annotations

import contextlib
import json
import time
import urllib.parse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from playwright.sync_api import ElementHandle, Page

from pixelcritic.dom_pruner import MAX_DOM_BYTES, extract_pruned_dom
from pixelcritic.oracle.auto_repair import (
    AutoRepairResult,
    classify_non_css_defects,
    plan_css_patches,
    synthesize_verified_repairs,
)
from pixelcritic.oracle.browser_pool import (
    VIEWPORT_SPECS,
    BrowserPool,
    _SETTLE_JS,
    capture_viewport,
    load_html,
)
from pixelcritic.oracle.detector import DetectedDefect, PageSnapshot, detect_defects
from pixelcritic.oracle.verifier import (
    VerificationResult,
    render_patches_css,
    verify_css_patches_on_page,
)
from pixelcritic.runtime.annotate import annotate_image
from pixelcritic.runtime.backends import InferenceBackend, InferenceRequest
from pixelcritic.runtime.baseline import diff_against_baseline, load_baseline, save_baseline
from pixelcritic.runtime.grounding import filter_grounded_output, map_selectors_to_source
from pixelcritic.schema import (
    MAX_DEFECTS,
    MAX_EXPLANATION_CHARS,
    AuditMode,
    AuditScores,
    CSSPatch,
    DefectItem,
    PixelCriticOutput,
    ViewportKind,
    parse_model_output,
)

TargetType = Literal["url", "html_file"]

_VERDICT_SEVERITY: dict[str, int] = {
    "clean": 0,
    "needs_polish": 1,
    "broken": 2,
    "error": 3,
}


@dataclass(frozen=True)
class ViewportAuditReport:
    """Structured result for a single viewport pass inside a PixelCritic audit run."""

    viewport: ViewportKind
    width: int
    height: int
    verdict: str
    scores: dict[str, float]
    defects: list[DefectItem]
    output: PixelCriticOutput | None
    dom_json: str
    dom_bytes: int
    source: str
    mode: AuditMode
    render_ms: float
    inference_ms: float
    verify_ms: float | None = None
    cost_usd: float = 0.0
    parse_ok: bool = True
    parse_error: str | None = None
    think_text: str | None = None
    verification: dict[str, Any] | None = None
    css_diff: str = ""
    before_annotated_path: str | None = None
    after_fixed_path: str | None = None
    non_css_defects: list[dict[str, Any]] = field(default_factory=list)
    rejected_hallucinations: list[dict[str, Any]] = field(default_factory=list)
    raw_defect_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the viewport report to a plain JSON-compatible dictionary."""
        return {
            "viewport": self.viewport,
            "width": self.width,
            "height": self.height,
            "verdict": self.verdict,
            "scores": dict(self.scores),
            "defects": [d.model_dump() for d in self.defects],
            "non_css_defects": list(self.non_css_defects),
            "rejected_hallucinations": list(self.rejected_hallucinations),
            "raw_defect_count": int(self.raw_defect_count),
            "dom_json": self.dom_json,
            "dom_bytes": self.dom_bytes,
            "source": self.source,
            "mode": self.mode,
            "render_ms": round(self.render_ms, 2),
            "inference_ms": round(self.inference_ms, 2),
            "verify_ms": None if self.verify_ms is None else round(self.verify_ms, 2),
            "cost_usd": round(self.cost_usd, 6),
            "parse_ok": self.parse_ok,
            "parse_error": self.parse_error,
            "think_text": self.think_text,
            "verification": self.verification,
            "css_diff": self.css_diff,
            "before_annotated_path": self.before_annotated_path,
            "after_fixed_path": self.after_fixed_path,
        }


@dataclass(frozen=True)
class AuditRunResult:
    """Aggregated multi-viewport result for a closed-loop PixelCritic visual audit."""

    target: str
    target_type: TargetType
    mode: AuditMode
    verdict: str
    scores: dict[str, float]
    defects: list[DefectItem]
    reports: list[ViewportAuditReport]
    verified_fix: bool | None
    full_page_fixed: bool | None
    css_diff: str
    annotate_dir: str | None = None
    report_path: str | None = None
    total_ms: float = 0.0
    full_css_fixed: bool | None = None
    non_css_defects: list[dict[str, Any]] = field(default_factory=list)
    rejected_hallucinations: list[dict[str, Any]] = field(default_factory=list)
    source_locations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    baseline_diff: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full audit run result to a plain JSON-compatible dictionary."""
        return {
            "target": self.target,
            "target_type": self.target_type,
            "mode": self.mode,
            "verdict": self.verdict,
            "scores": dict(self.scores),
            "defects": [d.model_dump() for d in self.defects],
            "non_css_defects": list(self.non_css_defects),
            "rejected_hallucinations": list(self.rejected_hallucinations),
            "reports": [r.to_dict() for r in self.reports],
            "verified_fix": self.verified_fix,
            "full_css_fixed": self.full_css_fixed,
            "full_page_fixed": self.full_page_fixed,
            "css_diff": self.css_diff,
            "source_locations": dict(self.source_locations),
            "baseline_diff": self.baseline_diff,
            "annotate_dir": self.annotate_dir,
            "report_path": self.report_path,
            "total_ms": round(self.total_ms, 2),
        }


def _parse_runtime_output(
    raw_text: str,
    mode: AuditMode,
) -> tuple[bool, PixelCriticOutput | None, str | None, str | None]:
    """Parse model output strictly first, falling back to canonical sort/verdict recovery for live CLI/MCP."""
    parsed = parse_model_output(raw_text, mode=mode)
    if parsed.ok and parsed.output is not None:
        return True, parsed.output, None, parsed.think_text

    text = raw_text.strip()
    think_text = parsed.think_text
    if mode == "GROUNDED" and "</think>" in text:
        think_part, text = text.split("</think>", 1)
        think_text = think_part.replace("<think>", "").strip()
        text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()

    try:
        obj = json.loads(text)
    except Exception:  # noqa: BLE001
        return False, None, parsed.error, think_text

    if not isinstance(obj, dict) or not isinstance(obj.get("scores"), dict):
        return False, None, parsed.error, think_text

    raw_defects = obj.get("defects")
    if not isinstance(raw_defects, list):
        return False, None, parsed.error, think_text

    try:
        scores = AuditScores.model_validate(obj["scores"])
        valid_defects: list[DefectItem] = []
        for idx, item in enumerate(raw_defects[:MAX_DEFECTS], start=1):
            if not isinstance(item, dict):
                continue
            fixed_item = dict(item)
            fixed_item["id"] = f"d{idx}"
            valid_defects.append(DefectItem.model_validate(fixed_item))
        canonical = PixelCriticOutput.from_unsorted(scores=scores, defects=valid_defects)
        return True, canonical, None, think_text
    except Exception:  # noqa: BLE001
        return False, None, parsed.error, think_text


def _normalize_mode(mode: str) -> AuditMode:
    upper = mode.strip().upper()
    if upper not in ("FAST", "GROUNDED"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'FAST' or 'GROUNDED'")
    return upper  # type: ignore[return-value]


def _normalize_viewports(viewports: Sequence[str]) -> list[ViewportKind]:
    resolved: list[ViewportKind] = []
    for raw in viewports:
        vp = raw.strip().lower()
        if vp == "both":
            for item in ("desktop", "mobile"):
                if item not in resolved:
                    resolved.append(item)  # type: ignore[arg-type]
        elif vp in ("desktop", "mobile"):
            if vp not in resolved:
                resolved.append(vp)  # type: ignore[arg-type]
        else:
            raise ValueError(
                f"Unsupported viewport {raw!r}; expected 'desktop', 'mobile', or 'both'"
            )
    if not resolved:
        raise ValueError("At least one viewport ('desktop' or 'mobile') must be specified")
    return resolved


def _resolve_target(target: str | Path) -> tuple[str, TargetType, str | None]:
    """Classify target as a live HTTP(S) URL or a local HTML file and read local content."""
    if isinstance(target, str):
        stripped = target.strip()
        lower = stripped.lower()
        if lower.startswith("http://") or lower.startswith("https://"):
            return stripped, "url", None
        if lower.startswith("file://"):
            parsed = urllib.parse.urlparse(stripped)
            local_path = Path(urllib.parse.unquote(parsed.path))
            if not local_path.is_file():
                raise FileNotFoundError(f"HTML target not found: {target}")
            return str(local_path), "html_file", local_path.read_text(encoding="utf-8")
        path = Path(stripped)
    else:
        path = target

    if not path.is_file():
        raise FileNotFoundError(f"HTML target not found: {target}")
    return str(path), "html_file", path.read_text(encoding="utf-8")


@contextlib.contextmanager
def _loaded_target_page(
    pool_page: Page,
    *,
    target_str: str,
    target_type: TargetType,
    html: str | None,
    viewport: ViewportKind,
    allow_network: bool,
    timeout_ms: int,
) -> Iterator[tuple[Page, float]]:
    """Load target on a warm page, using an isolated temporary context when network is allowed.

    This guarantees ``BrowserPool``'s default offline route guard and warm contexts
    are never modified or weakened.
    """
    use_temp_context = target_type == "url" or allow_network
    t0 = time.perf_counter()

    if not use_temp_context:
        assert html is not None
        load_html(pool_page, html, wait_ms=40, timeout_ms=timeout_ms)
        load_ms = (time.perf_counter() - t0) * 1000.0
        yield pool_page, load_ms
        return

    browser = pool_page.context.browser
    if browser is None:
        raise RuntimeError("Active Playwright context has no backing browser instance")

    spec = VIEWPORT_SPECS[viewport]
    nav_timeout = max(timeout_ms, 15000)
    tmp_ctx = browser.new_context(
        viewport={"width": int(spec["width"]), "height": int(spec["height"])},
        device_scale_factor=1,
        is_mobile=bool(spec["is_mobile"]),
        has_touch=bool(spec["has_touch"]),
        reduced_motion="reduce",
    )
    tmp_page = tmp_ctx.new_page()
    tmp_page.set_default_timeout(nav_timeout)
    tmp_page.set_default_navigation_timeout(nav_timeout)

    try:
        if target_type == "url":
            tmp_page.goto(target_str, wait_until="load", timeout=nav_timeout)
        else:
            assert html is not None
            tmp_page.set_content(html, wait_until="load", timeout=nav_timeout)
        tmp_page.evaluate(_SETTLE_JS)
        tmp_page.wait_for_timeout(40)
        load_ms = (time.perf_counter() - t0) * 1000.0
        yield tmp_page, load_ms
    finally:
        try:
            if not tmp_page.is_closed():
                tmp_page.close()
        except Exception:
            pass
        try:
            tmp_ctx.close()
        except Exception:
            pass


def _clamp_score(val: float) -> float:
    return round(max(0.0, min(10.0, float(val))), 1)


def _match_patch_for_defect(
    defect: DetectedDefect,
    patches: Sequence[CSSPatch],
    used_indices: set[int],
) -> CSSPatch | None:
    if not patches:
        return None
    # 1. Exact selector match (prefer unused first)
    for idx, patch in enumerate(patches):
        if patch.selector == defect.selector and idx not in used_indices:
            used_indices.add(idx)
            return patch
    for patch in patches:
        if patch.selector == defect.selector:
            return patch
    # 2. Ancestor/descendant selector match
    for idx, patch in enumerate(patches):
        if idx not in used_indices and (
            defect.selector.startswith(patch.selector) or patch.selector.startswith(defect.selector)
        ):
            used_indices.add(idx)
            return patch
    # 3. First unused patch, else first patch
    for idx, patch in enumerate(patches):
        if idx not in used_indices:
            used_indices.add(idx)
            return patch
    return patches[0]


def _detected_defect_to_baseline_dict(defect: DetectedDefect) -> dict[str, Any]:
    return {
        "category": defect.category,
        "severity": defect.severity,
        "viewport": defect.viewport,
        "selector": defect.selector,
        "bbox_1000": list(defect.bbox_1000),
        "explanation": defect.explanation,
        "text_prefix": str(defect.evidence.get("text", "") or defect.explanation[:60]),
    }


def _non_css_to_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return dict(item)
    return {
        "category": str(getattr(item, "category", "")),
        "severity": str(getattr(item, "severity", "critical")),
        "selector": str(getattr(item, "selector", "")),
        "fix_type": str(getattr(item, "fix_type", "asset_or_markup")),
        "reason": str(getattr(item, "reason", "")),
        "src": str(getattr(item, "src", "")),
    }


def _build_oracle_output(
    page: Page,
    viewport: ViewportKind,
    snap: PageSnapshot,
    *,
    patches_override: Sequence[CSSPatch] | None = None,
) -> tuple[PixelCriticOutput, list[CSSPatch], list[dict[str, Any]]]:
    """Build a strict PixelCriticOutput from deterministic oracle findings and surgical patches."""
    scores = AuditScores(
        visual_craft=_clamp_score(snap.scores.get("visual_craft", 9.3)),
        usability_a11y=_clamp_score(snap.scores.get("usability_a11y", 9.5)),
        anti_slop=_clamp_score(snap.scores.get("anti_slop", 9.5)),
    )
    if not snap.defects:
        return PixelCriticOutput.from_unsorted(scores=scores, defects=[]), [], []

    css_defects, non_css_defects = classify_non_css_defects(snap.defects)
    non_css_dicts = [_non_css_to_dict(nc) for nc in non_css_defects]
    synthesized = (
        list(patches_override)
        if patches_override is not None
        else plan_css_patches(page, css_defects, viewport=viewport)
    )

    # Prefer representative category-diverse defects up to MAX_DEFECTS so multi-category
    # pages don't fill all 6 slots with identical sibling entries.
    selected_defects: list[DetectedDefect] = []
    seen_cat_sel: set[tuple[str, str]] = set()
    by_cat: dict[str, list[DetectedDefect]] = {}
    for d in css_defects:
        by_cat.setdefault(d.category, []).append(d)
    while len(selected_defects) < MAX_DEFECTS and any(by_cat.values()):
        progressed = False
        for cat in list(by_cat.keys()):
            bucket = by_cat[cat]
            while bucket:
                cand = bucket.pop(0)
                key = (cand.category, cand.selector)
                if key in seen_cat_sel:
                    continue
                seen_cat_sel.add(key)
                selected_defects.append(cand)
                progressed = True
                break
            if len(selected_defects) >= MAX_DEFECTS:
                break
        if not progressed:
            break

    items: list[DefectItem] = []
    used_indices: set[int] = set()
    for idx, defect in enumerate(selected_defects, start=1):
        patch = _match_patch_for_defect(defect, synthesized, used_indices)
        if patch is None:
            continue
        explanation = defect.explanation.strip()[:MAX_EXPLANATION_CHARS]
        if not explanation:
            explanation = f"Detected {defect.category} on {defect.selector}."
        try:
            item = DefectItem(
                id=f"d{idx}",
                category=defect.category,  # type: ignore[arg-type]
                severity=defect.severity,  # type: ignore[arg-type]
                viewport=defect.viewport,  # type: ignore[arg-type]
                bbox_1000=defect.bbox_1000,
                selector=defect.selector,
                explanation=explanation,
                css_patch=patch,
            )
        except Exception:
            continue
        items.append(item)

    output = PixelCriticOutput.from_unsorted(scores=scores, defects=items)
    return output, synthesized, non_css_dicts


def _verification_to_dict(ver: VerificationResult) -> dict[str, Any]:
    """Convert a VerificationResult dataclass into a JSON-serializable dict."""
    return {
        "passed": bool(ver.passed),
        "full_page_fixed": bool(ver.full_page_fixed),
        "full_css_fixed": bool(ver.full_css_fixed),
        "fixed_count": int(ver.fixed_count),
        "resolved_count": int(ver.resolved_count if ver.resolved_count else ver.fixed_count),
        "total_before": int(ver.total_before),
        "fixed_fraction": float(ver.fixed_fraction),
        "remaining_count": int(ver.remaining_count if ver.remaining_defects else 0),
        "remaining_css_count": int(ver.remaining_css_count),
        "non_css_count": int(ver.non_css_count),
        "remaining_categories": [d.category for d in ver.remaining_defects],
        "new_regressions_count": len(ver.new_regressions),
        "new_regression_categories": [d.category for d in ver.new_regressions],
        "invalid_selectors": list(ver.invalid_selectors),
        "partial_improvement": bool(ver.partial_improvement),
        "verified_css": str(ver.verified_css),
        "force_important": bool(ver.force_important),
        "verify_ms": float(ver.verify_ms),
        "anti_hack": {
            "passed": bool(ver.anti_hack.passed),
            "violations": list(ver.anti_hack.violations),
            "vanished_selectors": list(ver.anti_hack.vanished_selectors),
            "offscreen_selectors": list(ver.anti_hack.offscreen_selectors),
            "regression_categories": list(ver.anti_hack.regression_categories),
            "text_drop_ratio": float(ver.anti_hack.text_drop_ratio),
            "interactive_drop_ratio": float(ver.anti_hack.interactive_drop_ratio),
        },
    }


def _auto_repair_to_verification_dict(ar: AutoRepairResult) -> dict[str, Any]:
    """Convert an AutoRepairResult into the canonical verification dict schema."""
    total_before = len(ar.before_defects)
    non_css_count = len(ar.non_css_defects)
    remaining_count = len(ar.after_defects)
    fixed_fraction = (
        round(ar.resolved_count / total_before, 4) if total_before > 0 else 1.0
    )
    passed = bool(
        ar.anti_hack.passed
        and (
            total_before == 0
            or ar.resolved_count > 0
            or (ar.full_css_fixed and ar.remaining_css_count == 0 and non_css_count == 0)
        )
    )
    return {
        "passed": passed,
        "full_page_fixed": bool(ar.full_page_fixed and ar.anti_hack.passed),
        "full_css_fixed": bool(ar.full_css_fixed and ar.anti_hack.passed),
        "fixed_count": int(ar.resolved_count),
        "resolved_count": int(ar.resolved_count),
        "total_before": int(total_before),
        "fixed_fraction": float(fixed_fraction),
        "remaining_count": int(remaining_count),
        "remaining_css_count": int(ar.remaining_css_count),
        "non_css_count": int(non_css_count),
        "remaining_categories": [d.category for d in ar.after_defects],
        "new_regressions_count": 0,
        "new_regression_categories": [],
        "invalid_selectors": [],
        "partial_improvement": bool(ar.resolved_count > 0 and not ar.full_page_fixed),
        "verified_css": str(ar.verified_css),
        "force_important": bool(ar.used_force_important),
        "verify_ms": float(ar.verify_ms),
        "anti_hack": {
            "passed": bool(ar.anti_hack.passed),
            "violations": list(ar.anti_hack.violations),
            "vanished_selectors": list(ar.anti_hack.vanished_selectors),
            "offscreen_selectors": list(ar.anti_hack.offscreen_selectors),
            "regression_categories": list(ar.anti_hack.regression_categories),
            "text_drop_ratio": float(ar.anti_hack.text_drop_ratio),
            "interactive_drop_ratio": float(ar.anti_hack.interactive_drop_ratio),
        },
    }


def _capture_patched_png(
    page: Page,
    patches: Sequence[CSSPatch],
    *,
    verified_css: str | None = None,
    force_important: bool = False,
) -> bytes:
    """Temporarily inject exact verified CSS, capture PNG, and remove style tag cleanly."""
    css_rules = (
        verified_css
        if verified_css is not None
        else render_patches_css(patches, force_important=force_important)
    )
    style_handle: ElementHandle | None = None
    try:
        style_handle = page.add_style_tag(content=css_rules)
        page.evaluate(
            """(el) => {
                if (el) el.setAttribute('data-pixelcritic-patch', '1');
                return new Promise(resolve =>
                    requestAnimationFrame(() => requestAnimationFrame(resolve))
                );
            }""",
            style_handle,
        )
        return page.screenshot(type="png", full_page=False)
    finally:
        try:
            page.evaluate(
                """(el) => {
                    if (el && el.isConnected) el.remove();
                    document
                        .querySelectorAll('style[data-pixelcritic-patch="1"]')
                        .forEach(node => node.remove());
                    void document.documentElement.offsetHeight;
                }""",
                style_handle,
            )
        except Exception:
            pass
        if style_handle is not None:
            try:
                style_handle.dispose()
            except Exception:
                pass


def format_css_diff(
    defects: Sequence[DefectItem | CSSPatch | dict[str, Any]],
) -> str:
    """Format localized defects or CSS patches into clean, copy-pasteable CSS rules."""
    blocks: list[str] = []
    for idx, item in enumerate(defects, start=1):
        comment: str | None = None
        selector: str = ""
        declarations: dict[str, str] = {}

        if isinstance(item, DefectItem):
            comment = f"/* {item.id} [{item.severity}] {item.category} ({item.viewport}) */"
            selector = item.css_patch.selector
            declarations = dict(item.css_patch.declarations)
        elif isinstance(item, CSSPatch):
            selector = item.selector
            declarations = dict(item.declarations)
        elif isinstance(item, dict):
            if "css_patch" in item and isinstance(item["css_patch"], dict):
                d_id = item.get("id", f"d{idx}")
                sev = item.get("severity", "major")
                cat = item.get("category", "defect")
                vp = item.get("viewport", "")
                vp_part = f" ({vp})" if vp else ""
                comment = f"/* {d_id} [{sev}] {cat}{vp_part} */"
                selector = str(item["css_patch"].get("selector", "")).strip()
                raw_decls = item["css_patch"].get("declarations", {})
                if isinstance(raw_decls, dict):
                    declarations = {str(k): str(v) for k, v in raw_decls.items()}
            elif "selector" in item and "declarations" in item:
                selector = str(item.get("selector", "")).strip()
                raw_decls = item.get("declarations", {})
                if isinstance(raw_decls, dict):
                    declarations = {str(k): str(v) for k, v in raw_decls.items()}

        if not selector or not declarations:
            continue

        decl_lines = [f"  {prop}: {val};" for prop, val in declarations.items()]
        rule = f"{selector} {{\n" + "\n".join(decl_lines) + "\n}"
        blocks.append(f"{comment}\n{rule}" if comment else rule)

    return "\n\n".join(blocks)


def parse_css_patches_payload(
    raw_patches: str | dict[str, Any] | Sequence[CSSPatch | dict[str, Any]],
) -> list[CSSPatch]:
    """Normalize a JSON string, patch dict, defect payload, or sequence into validated CSSPatches."""
    data: Any = raw_patches
    if isinstance(raw_patches, str):
        data = json.loads(raw_patches)

    if isinstance(data, CSSPatch):
        return [data]

    items: list[Any]
    if isinstance(data, dict):
        if "defects" in data and isinstance(data["defects"], list):
            items = [
                entry["css_patch"]
                for entry in data["defects"]
                if isinstance(entry, dict) and "css_patch" in entry
            ]
        elif "css_patch" in data and isinstance(data["css_patch"], dict):
            items = [data["css_patch"]]
        else:
            items = [data]
    elif isinstance(data, Sequence) and not isinstance(data, (bytes, bytearray)):
        items = list(data)
    else:
        raise ValueError("css_patches must be a CSSPatch, dict, list of patches, or JSON string")

    patches: list[CSSPatch] = []
    for entry in items:
        if isinstance(entry, CSSPatch):
            patches.append(entry)
        elif isinstance(entry, dict):
            if "css_patch" in entry and isinstance(entry["css_patch"], dict):
                patches.append(CSSPatch.model_validate(entry["css_patch"]))
            else:
                patches.append(CSSPatch.model_validate(entry))
        else:
            raise ValueError(f"Unsupported patch entry type: {type(entry).__name__}")
    return patches


def audit_target(
    target: str | Path,
    *,
    viewports: Sequence[str] = ("desktop", "mobile"),
    mode: AuditMode = "FAST",
    backend: InferenceBackend | None = None,
    use_oracle_fallback: bool = False,
    verify_fix: bool = True,
    annotate_dir: str | Path | None = None,
    pool: BrowserPool | None = None,
    allow_network: bool = False,
    timeout_ms: int = 10000,
    repo_root: str | Path | None = None,
    baseline_path: str | Path | None = None,
    save_baseline_path: str | Path | None = None,
    include_taste: bool = False,
) -> AuditRunResult:
    """Run a closed-loop visual audit with verified repair, grounding, PR baseline diff, and source mapping."""
    t_total = time.perf_counter()
    resolved_mode = _normalize_mode(mode)
    resolved_viewports = _normalize_viewports(viewports)

    if backend is None and not use_oracle_fallback:
        raise ValueError("Either 'backend' must be provided or 'use_oracle_fallback=True'")

    target_str, target_type, html_content = _resolve_target(target)
    effective_allow_network = bool(allow_network or target_type == "url")

    ann_path: Path | None = None
    if annotate_dir is not None:
        ann_path = Path(annotate_dir)
        ann_path.mkdir(parents=True, exist_ok=True)

    owned_pool: BrowserPool | None = None
    active_pool = pool
    if active_pool is None:
        owned_pool = BrowserPool(num_workers=1, timeout_ms=timeout_ms)
        active_pool = owned_pool

    reports: list[ViewportAuditReport] = []
    raw_defects_for_baseline: list[dict[str, Any]] = []
    all_selectors_for_source: list[str] = []
    try:
        for viewport in resolved_viewports:
            spec = VIEWPORT_SPECS[viewport]

            def _audit_viewport(
                pool_page: Page,
                _vp: ViewportKind = viewport,
            ) -> tuple[ViewportAuditReport, list[dict[str, Any]], list[str]]:
                with _loaded_target_page(
                    pool_page,
                    target_str=target_str,
                    target_type=target_type,
                    html=html_content,
                    viewport=_vp,
                    allow_network=effective_allow_network,
                    timeout_ms=timeout_ms,
                ) as (page, load_ms):
                    cap = capture_viewport(
                        page,
                        viewport=_vp,
                        capture_full_png=True,
                        jpeg_quality=active_pool.jpeg_quality,
                    )
                    render_ms = load_ms + cap.render_ms
                    _, dom_json = extract_pruned_dom(
                        page,
                        viewport_kind=_vp,
                        max_bytes=MAX_DOM_BYTES,
                        drop_flags=False,
                    )
                    dom_bytes = len(dom_json.encode("utf-8"))

                    before_snap: PageSnapshot | None = None
                    output: PixelCriticOutput | None = None
                    parse_ok = True
                    parse_error: str | None = None
                    think_text: str | None = None
                    cost_usd = 0.0
                    non_css_dicts: list[dict[str, Any]] = []
                    rejected_hallucinations: list[dict[str, Any]] = []
                    vp_raw_defects: list[dict[str, Any]] = []
                    vp_selectors: list[str] = []
                    ver_dict: dict[str, Any] | None = None
                    verify_ms: float | None = None
                    verified_patches: list[CSSPatch] = []
                    exact_verified_css: str | None = None
                    used_force_important = False

                    if backend is not None:
                        req = InferenceRequest(
                            case_id=f"{Path(target_str).name or 'target'}:{_vp}",
                            viewport=_vp,
                            image_bytes=cap.model_jpeg_bytes,
                            dom_json=dom_json,
                            mode=resolved_mode,
                        )
                        resp = backend.predict(req)
                        inference_ms = float(resp.latency_ms)
                        cost_usd = float(resp.cost_usd)
                        source_label = resp.model_id or backend.model_id
                        if resp.error:
                            parse_ok = False
                            parse_error = resp.error
                        else:
                            parse_ok, output, parse_error, think_text = _parse_runtime_output(
                                resp.raw_text, mode=resolved_mode
                            )

                        # Hard-reject fabricated selectors, non-existent tags (e.g. h1:0),
                        # and bogus CSS patches for 404 images before display or verification.
                        if output is not None:
                            g_res = filter_grounded_output(output, page, live_page=page)
                            rejected_hallucinations = [
                                rec.to_dict() for rec in g_res.rejected_hallucinations
                            ]
                            non_css_dicts = [_non_css_to_dict(nc) for nc in g_res.non_css_repairs]
                            grounded_items: list[DefectItem] = []
                            for idx_g, gd in enumerate(g_res.defects, start=1):
                                vp_raw_defects.append(gd.to_dict())
                                if gd.selector:
                                    vp_selectors.append(gd.selector)
                                if gd.fix_type != "css" or gd.css_patch is None:
                                    continue
                                try:
                                    patch_obj = CSSPatch.model_validate(gd.css_patch)
                                    item_obj = DefectItem(
                                        id=f"d{idx_g}",
                                        category=gd.category,  # type: ignore[arg-type]
                                        severity=gd.severity,  # type: ignore[arg-type]
                                        viewport=gd.viewport,  # type: ignore[arg-type]
                                        bbox_1000=gd.bbox_1000,
                                        selector=gd.selector,
                                        explanation=gd.explanation[:MAX_EXPLANATION_CHARS],
                                        css_patch=patch_obj,
                                    )
                                    grounded_items.append(item_obj)
                                    vp_selectors.append(patch_obj.selector)
                                except Exception:
                                    continue
                            output = PixelCriticOutput.from_unsorted(
                                scores=output.scores,
                                defects=grounded_items,
                            )

                        defects_list: list[DefectItem] = list(output.defects) if output else []
                        scores_dict: dict[str, float] = (
                            output.scores.model_dump() if output is not None else {}
                        )
                        verdict_str = output.verdict if output is not None else "error"
                        if verdict_str == "clean" and non_css_dicts:
                            verdict_str = "broken"

                        verified_patches = [d.css_patch for d in defects_list]
                        if verify_fix and output is not None and defects_list:
                            target_cats = sorted({d.category for d in defects_list})
                            ver_result = verify_css_patches_on_page(
                                page=page,
                                patches=verified_patches,
                                viewport=_vp,
                                before_snapshot=before_snap,
                                target_categories=target_cats,
                                force_important=False,
                            )
                            # Closed-loop anti-hack pruning for multi-patch VLM bundles
                            if (
                                not (ver_result.passed and ver_result.anti_hack.passed)
                                and len(defects_list) > 1
                            ):
                                safe_defects: list[DefectItem] = []
                                for cand_def in defects_list:
                                    indiv = verify_css_patches_on_page(
                                        page=page,
                                        patches=[cand_def.css_patch],
                                        viewport=_vp,
                                        before_snapshot=before_snap,
                                        target_categories=[cand_def.category],
                                        force_important=False,
                                    )
                                    if indiv.anti_hack.passed and indiv.fixed_count > 0:
                                        safe_defects.append(cand_def)
                                if safe_defects and len(safe_defects) < len(defects_list):
                                    safe_patches = [d.css_patch for d in safe_defects]
                                    safe_ver = verify_css_patches_on_page(
                                        page=page,
                                        patches=safe_patches,
                                        viewport=_vp,
                                        before_snapshot=before_snap,
                                        target_categories=sorted({d.category for d in safe_defects}),
                                        force_important=False,
                                    )
                                    if safe_ver.passed and safe_ver.anti_hack.passed:
                                        ver_result = safe_ver
                                        verified_patches = safe_patches
                            verify_ms = float(ver_result.verify_ms)
                            ver_dict = _verification_to_dict(ver_result)
                            exact_verified_css = ver_result.verified_css
                            used_force_important = bool(ver_result.force_important)
                            css_diff_str = ver_result.verified_css
                        else:
                            css_diff_str = render_patches_css(
                                verified_patches, force_important=False
                            )
                    else:
                        t_inf = time.perf_counter()
                        before_snap = detect_defects(page, viewport=_vp)
                        vp_raw_defects = [
                            _detected_defect_to_baseline_dict(d) for d in before_snap.defects
                        ]
                        vp_selectors.extend(d.selector for d in before_snap.defects if d.selector)

                        if verify_fix and before_snap.defects:
                            auto_res = synthesize_verified_repairs(
                                page,
                                before_snap.defects,
                                viewport=_vp,
                                before_snapshot=before_snap,
                                max_rounds=2,
                                force_important=False,
                            )
                            output, _, non_css_dicts = _build_oracle_output(
                                page,
                                _vp,
                                before_snap,
                                patches_override=auto_res.css_patches,
                            )
                            inference_ms = max(
                                0.0,
                                (time.perf_counter() - t_inf) * 1000.0 - auto_res.verify_ms,
                            )
                            verify_ms = float(auto_res.verify_ms)
                            ver_dict = _auto_repair_to_verification_dict(auto_res)
                            verified_patches = list(auto_res.css_patches)
                            exact_verified_css = auto_res.verified_css
                            used_force_important = bool(auto_res.used_force_important)
                            css_diff_str = auto_res.verified_css
                        else:
                            output, planned_patches, non_css_dicts = _build_oracle_output(
                                page, _vp, before_snap
                            )
                            inference_ms = (time.perf_counter() - t_inf) * 1000.0
                            verified_patches = list(planned_patches)
                            css_diff_str = render_patches_css(
                                verified_patches, force_important=False
                            )

                        vp_selectors.extend(p.selector for p in verified_patches if p.selector)
                        source_label = "deterministic"
                        defects_list = list(output.defects) if output else []
                        scores_dict = output.scores.model_dump() if output is not None else {}
                        verdict_str = output.verdict if output is not None else "error"
                        if verdict_str == "clean" and (non_css_dicts or before_snap.defects):
                            verdict_str = "broken"

                    before_ann_str: str | None = None
                    after_fix_str: str | None = None
                    if ann_path is not None:
                        assert cap.full_png_bytes is not None
                        before_file = ann_path / f"{_vp}_before_annotated.png"
                        annotate_image(
                            cap.full_png_bytes,
                            defects_list,
                            output_path=before_file,
                            viewport_filter=_vp,
                        )
                        before_ann_str = str(before_file)

                        if (
                            ver_dict is not None
                            and ver_dict["passed"]
                            and ver_dict["anti_hack"]["passed"]
                            and (exact_verified_css or verified_patches)
                        ):
                            after_png = _capture_patched_png(
                                page,
                                verified_patches,
                                verified_css=exact_verified_css,
                                force_important=used_force_important,
                            )
                            after_file = ann_path / f"{_vp}_after_fixed.png"
                            after_file.write_bytes(after_png)
                            after_fix_str = str(after_file)

                    report_obj = ViewportAuditReport(
                        viewport=_vp,
                        width=int(spec["width"]),
                        height=int(spec["height"]),
                        verdict=verdict_str,
                        scores=scores_dict,
                        defects=defects_list,
                        output=output,
                        dom_json=dom_json,
                        dom_bytes=dom_bytes,
                        source=source_label,
                        mode=resolved_mode,
                        render_ms=render_ms,
                        inference_ms=inference_ms,
                        verify_ms=verify_ms,
                        cost_usd=cost_usd,
                        parse_ok=parse_ok,
                        parse_error=parse_error,
                        think_text=think_text,
                        verification=ver_dict,
                        css_diff=css_diff_str,
                        before_annotated_path=before_ann_str,
                        after_fixed_path=after_fix_str,
                        non_css_defects=non_css_dicts,
                        rejected_hallucinations=rejected_hallucinations,
                        raw_defect_count=len(vp_raw_defects),
                    )
                    return report_obj, vp_raw_defects, vp_selectors

            vp_report, vp_raw, vp_sels = active_pool.run(_audit_viewport, viewport=viewport)
            reports.append(vp_report)
            raw_defects_for_baseline.extend(vp_raw)
            all_selectors_for_source.extend(vp_sels)
    finally:
        if owned_pool is not None:
            owned_pool.close()

    # Aggregate verdict, scores, defects, and verification status across viewports
    agg_verdict = max(
        (r.verdict for r in reports),
        key=lambda v: _VERDICT_SEVERITY.get(v, 3),
        default="clean",
    )

    valid_score_reports = [r.scores for r in reports if r.scores]
    if valid_score_reports:
        agg_scores = {
            key: round(
                sum(s[key] for s in valid_score_reports) / len(valid_score_reports),
                1,
            )
            for key in ("visual_craft", "usability_a11y", "anti_slop")
            if all(key in s for s in valid_score_reports)
        }
    else:
        agg_scores = {}

    all_defects: list[DefectItem] = [d for r in reports for d in r.defects]
    all_non_css: list[dict[str, Any]] = [nc for r in reports for nc in r.non_css_defects]
    all_hallucinations: list[dict[str, Any]] = [
        h for r in reports for h in r.rejected_hallucinations
    ]
    non_empty_css_reports = [r for r in reports if r.css_diff]
    if len(reports) > 1 and non_empty_css_reports:
        scoped_blocks: list[str] = []
        for r in non_empty_css_reports:
            media = "(max-width: 767px)" if r.viewport == "mobile" else "(min-width: 768px)"
            indented = "\n".join(
                f"  {line}" if line.strip() else ""
                for line in r.css_diff.splitlines()
            )
            scoped_blocks.append(f"@media {media} {{\n{indented}\n}}")
        combined_css_diff = "\n\n".join(scoped_blocks)
    else:
        combined_css_diff = "\n\n".join(r.css_diff for r in non_empty_css_reports)

    verified_reports = [r.verification for r in reports if r.verification is not None]
    if verified_reports:
        verified_fix: bool | None = all(
            bool(v["passed"]) and bool(v["anti_hack"]["passed"]) for v in verified_reports
        )
        full_css_fixed: bool | None = all(
            bool(v.get("full_css_fixed", v["full_page_fixed"])) and bool(v["anti_hack"]["passed"])
            for v in verified_reports
        )
        full_page_fixed: bool | None = all(
            bool(v["full_page_fixed"]) and bool(v["anti_hack"]["passed"])
            for v in verified_reports
        )
    else:
        verified_fix = None
        full_css_fixed = None
        full_page_fixed = None

    source_locations_dict: dict[str, list[dict[str, Any]]] = {}
    if repo_root is not None:
        unique_sels: list[str] = []
        seen_sels: set[str] = set()
        for sel in all_selectors_for_source:
            s_clean = sel.strip()
            if s_clean and s_clean not in seen_sels:
                seen_sels.add(s_clean)
                unique_sels.append(s_clean)
            if len(unique_sels) >= 40:
                break
        if unique_sels:
            mapped = map_selectors_to_source(unique_sels, repo_root)
            source_locations_dict = {
                sel: [loc.to_dict() for loc in locs]
                for sel, locs in mapped.items()
                if locs
            }

    baseline_diff_dict: dict[str, Any] | None = None
    if baseline_path is not None:
        loaded_base = load_baseline(baseline_path)
        b_diff = diff_against_baseline(
            raw_defects_for_baseline,
            loaded_base,
            include_taste=bool(include_taste),
        )
        baseline_diff_dict = {
            "baseline_path": str(baseline_path),
            "new_count": len(b_diff.new_defects),
            "existing_count": len(b_diff.existing_defects),
            "fixed_count": len(b_diff.fixed_defects),
            "ignored_count": len(b_diff.ignored_defects),
            "exit_code": int(b_diff.exit_code),
            "ignored_categories": list(b_diff.ignored_categories),
            "new_defects": list(b_diff.new_defects),
            "existing_defects": list(b_diff.existing_defects),
            "fixed_defects": list(b_diff.fixed_defects),
        }

    if save_baseline_path is not None:
        save_baseline(
            save_baseline_path,
            raw_defects_for_baseline,
            url=target_str,
            viewport=",".join(resolved_viewports),
        )

    total_ms = (time.perf_counter() - t_total) * 1000.0
    report_path_str = str(ann_path / "report.json") if ann_path is not None else None

    result = AuditRunResult(
        target=target_str,
        target_type=target_type,
        mode=resolved_mode,
        verdict=agg_verdict,
        scores=agg_scores,
        defects=all_defects,
        reports=reports,
        verified_fix=verified_fix,
        full_css_fixed=full_css_fixed,
        full_page_fixed=full_page_fixed,
        css_diff=combined_css_diff,
        non_css_defects=all_non_css,
        rejected_hallucinations=all_hallucinations,
        source_locations=source_locations_dict,
        baseline_diff=baseline_diff_dict,
        annotate_dir=str(ann_path) if ann_path is not None else None,
        report_path=report_path_str,
        total_ms=total_ms,
    )

    if ann_path is not None:
        (ann_path / "report.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return result


def prune_target_dom(
    target: str | Path,
    *,
    viewport: str = "desktop",
    drop_flags: bool = False,
    max_bytes: int = MAX_DOM_BYTES,
    pool: BrowserPool | None = None,
    allow_network: bool = False,
    timeout_ms: int = 10000,
) -> tuple[dict[str, Any], str]:
    """Load a URL or local HTML file and extract its compact <=2KB pruned DOM summary."""
    vp_list = _normalize_viewports([viewport])
    if len(vp_list) != 1:
        raise ValueError(f"prune_target_dom requires a single viewport ('desktop' or 'mobile'), got {viewport!r}")
    vp = vp_list[0]

    target_str, target_type, html_content = _resolve_target(target)
    effective_allow_network = bool(allow_network or target_type == "url")

    owned_pool: BrowserPool | None = None
    active_pool = pool
    if active_pool is None:
        owned_pool = BrowserPool(num_workers=1, timeout_ms=timeout_ms)
        active_pool = owned_pool

    try:
        def _prune(pool_page: Page) -> tuple[dict[str, Any], str]:
            with _loaded_target_page(
                pool_page,
                target_str=target_str,
                target_type=target_type,
                html=html_content,
                viewport=vp,
                allow_network=effective_allow_network,
                timeout_ms=timeout_ms,
            ) as (page, _load_ms):
                return extract_pruned_dom(
                    page,
                    viewport_kind=vp,
                    max_bytes=max_bytes,
                    drop_flags=drop_flags,
                )

        return active_pool.run(_prune, viewport=vp)
    finally:
        if owned_pool is not None:
            owned_pool.close()


def verify_target_css_patches(
    target: str | Path,
    patches: str | dict[str, Any] | Sequence[CSSPatch | dict[str, Any]],
    *,
    viewport: str = "desktop",
    target_categories: Sequence[str] | None = None,
    pool: BrowserPool | None = None,
    allow_network: bool = False,
    timeout_ms: int = 10000,
    force_important: bool = False,
) -> dict[str, Any]:
    """Load a URL or local HTML file and verify CSS patches with live Playwright anti-hack checks."""
    vp_list = _normalize_viewports([viewport])
    if len(vp_list) != 1:
        raise ValueError(
            f"verify_target_css_patches requires a single viewport ('desktop' or 'mobile'), got {viewport!r}"
        )
    vp = vp_list[0]

    validated_patches = parse_css_patches_payload(patches)
    target_str, target_type, html_content = _resolve_target(target)
    effective_allow_network = bool(allow_network or target_type == "url")

    owned_pool: BrowserPool | None = None
    active_pool = pool
    if active_pool is None:
        owned_pool = BrowserPool(num_workers=1, timeout_ms=timeout_ms)
        active_pool = owned_pool

    try:
        def _verify(pool_page: Page) -> dict[str, Any]:
            with _loaded_target_page(
                pool_page,
                target_str=target_str,
                target_type=target_type,
                html=html_content,
                viewport=vp,
                allow_network=effective_allow_network,
                timeout_ms=timeout_ms,
            ) as (page, _load_ms):
                ver = verify_css_patches_on_page(
                    page=page,
                    patches=validated_patches,
                    viewport=vp,
                    before_snapshot=None,
                    target_categories=target_categories,
                    force_important=bool(force_important),
                )
                payload = _verification_to_dict(ver)
                payload["target"] = target_str
                payload["viewport"] = vp
                payload["patch_count"] = len(validated_patches)
                payload["css_diff"] = ver.verified_css
                return payload

        return active_pool.run(_verify, viewport=vp)
    finally:
        if owned_pool is not None:
            owned_pool.close()


__all__ = [
    "AuditRunResult",
    "TargetType",
    "ViewportAuditReport",
    "audit_target",
    "format_css_diff",
    "parse_css_patches_payload",
    "prune_target_dom",
    "verify_target_css_patches",
]
