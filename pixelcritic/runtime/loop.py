# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Closed-loop visual audit, Playwright CSS patch verification, and annotated PNG generator."""

from __future__ import annotations

import contextlib
import json
import time
import urllib.parse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from playwright.sync_api import ElementHandle, Page

from pixelcritic.data_factory.mutators import synthesize_wild_fix_patches
from pixelcritic.dom_pruner import MAX_DOM_BYTES, extract_pruned_dom
from pixelcritic.oracle.browser_pool import (
    VIEWPORT_SPECS,
    BrowserPool,
    _SETTLE_JS,
    capture_viewport,
    load_html,
)
from pixelcritic.oracle.detector import DetectedDefect, PageSnapshot, detect_defects
from pixelcritic.oracle.verifier import VerificationResult, verify_css_patches_on_page
from pixelcritic.runtime.annotate import annotate_image
from pixelcritic.runtime.backends import InferenceBackend, InferenceRequest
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

    def to_dict(self) -> dict[str, Any]:
        """Serialize the viewport report to a plain JSON-compatible dictionary."""
        return {
            "viewport": self.viewport,
            "width": self.width,
            "height": self.height,
            "verdict": self.verdict,
            "scores": dict(self.scores),
            "defects": [d.model_dump() for d in self.defects],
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

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full audit run result to a plain JSON-compatible dictionary."""
        return {
            "target": self.target,
            "target_type": self.target_type,
            "mode": self.mode,
            "verdict": self.verdict,
            "scores": dict(self.scores),
            "defects": [d.model_dump() for d in self.defects],
            "reports": [r.to_dict() for r in self.reports],
            "verified_fix": self.verified_fix,
            "full_page_fixed": self.full_page_fixed,
            "css_diff": self.css_diff,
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


def _build_oracle_output(
    page: Page,
    viewport: ViewportKind,
    snap: PageSnapshot,
) -> tuple[PixelCriticOutput, list[CSSPatch]]:
    """Build a strict PixelCriticOutput from deterministic 14-class oracle findings."""
    scores = AuditScores(
        visual_craft=_clamp_score(snap.scores.get("visual_craft", 9.3)),
        usability_a11y=_clamp_score(snap.scores.get("usability_a11y", 9.5)),
        anti_slop=_clamp_score(snap.scores.get("anti_slop", 9.5)),
    )
    if not snap.defects:
        return PixelCriticOutput.from_unsorted(scores=scores, defects=[]), []

    top_defects = snap.defects[:MAX_DEFECTS]
    synthesized = synthesize_wild_fix_patches(page, viewport, top_defects)

    items: list[DefectItem] = []
    used_indices: set[int] = set()
    for idx, defect in enumerate(top_defects, start=1):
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
    return output, synthesized


def _verification_to_dict(ver: VerificationResult) -> dict[str, Any]:
    """Convert a VerificationResult dataclass into a JSON-serializable dict."""
    return {
        "passed": bool(ver.passed),
        "full_page_fixed": bool(ver.full_page_fixed),
        "fixed_count": int(ver.fixed_count),
        "total_before": int(ver.total_before),
        "fixed_fraction": float(ver.fixed_fraction),
        "remaining_count": len(ver.remaining_defects),
        "remaining_categories": [d.category for d in ver.remaining_defects],
        "new_regressions_count": len(ver.new_regressions),
        "new_regression_categories": [d.category for d in ver.new_regressions],
        "invalid_selectors": list(ver.invalid_selectors),
        "partial_improvement": bool(ver.partial_improvement),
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


def _capture_patched_png(page: Page, patches: Sequence[CSSPatch]) -> bytes:
    """Temporarily inject verified CSS patches, capture PNG, and remove style tag cleanly."""
    css_rules = "\n".join(patch.to_css_rule(important=True) for patch in patches)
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
) -> AuditRunResult:
    """Run a closed-loop visual audit with optional live Playwright fix verification and PNG export."""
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
    try:
        for viewport in resolved_viewports:
            spec = VIEWPORT_SPECS[viewport]

            def _audit_viewport(
                pool_page: Page,
                _vp: ViewportKind = viewport,
            ) -> ViewportAuditReport:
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
                    synthesized_candidates: list[CSSPatch] = []
                    output: PixelCriticOutput | None = None
                    parse_ok = True
                    parse_error: str | None = None
                    think_text: str | None = None
                    cost_usd = 0.0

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
                    else:
                        t_inf = time.perf_counter()
                        before_snap = detect_defects(page, viewport=_vp)
                        output, synthesized_candidates = _build_oracle_output(
                            page, _vp, before_snap
                        )
                        inference_ms = (time.perf_counter() - t_inf) * 1000.0
                        source_label = "oracle"

                    defects_list: list[DefectItem] = list(output.defects) if output else []
                    scores_dict: dict[str, float] = (
                        output.scores.model_dump() if output is not None else {}
                    )
                    verdict_str = output.verdict if output is not None else "error"

                    ver_dict: dict[str, Any] | None = None
                    verify_ms: float | None = None
                    ver_result: VerificationResult | None = None
                    verified_patches: list[CSSPatch] = [d.css_patch for d in defects_list]

                    if verify_fix and output is not None and defects_list:
                        target_cats = sorted({d.category for d in defects_list})
                        ver_result = verify_css_patches_on_page(
                            page=page,
                            patches=verified_patches,
                            viewport=_vp,
                            before_snapshot=before_snap,
                            target_categories=target_cats,
                        )
                        # In oracle mode, if a single defect synthesized alternate candidate patches
                        # and the first did not pass cleanly, test alternates so the reported diff
                        # matches the verified passing CSS patch.
                        if (
                            backend is None
                            and not (ver_result.passed and ver_result.anti_hack.passed)
                            and len(defects_list) == 1
                            and len(synthesized_candidates) > 1
                        ):
                            for alt_patch in synthesized_candidates:
                                if alt_patch == verified_patches[0]:
                                    continue
                                alt_ver = verify_css_patches_on_page(
                                    page=page,
                                    patches=[alt_patch],
                                    viewport=_vp,
                                    before_snapshot=before_snap,
                                    target_categories=target_cats,
                                )
                                if alt_ver.passed and alt_ver.anti_hack.passed:
                                    ver_result = alt_ver
                                    updated = defects_list[0].model_copy(
                                        update={"css_patch": alt_patch}
                                    )
                                    defects_list = [updated]
                                    output = PixelCriticOutput.from_unsorted(
                                        scores=output.scores,
                                        defects=defects_list,
                                    )
                                    verified_patches = [alt_patch]
                                    break

                        # Closed-loop anti-hack pruning: if a multi-patch bundle fails anti-hack
                        # (e.g., removing a gradient exposes low-contrast text), drop only the
                        # regressing patch(es) and re-verify the safe passing subset!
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
                                )
                                if safe_ver.passed and safe_ver.anti_hack.passed:
                                    ver_result = safe_ver
                                    verified_patches = safe_patches
                                    css_diff_defects = safe_defects
                                else:
                                    css_diff_defects = defects_list
                            else:
                                css_diff_defects = defects_list
                        else:
                            css_diff_defects = defects_list

                        verify_ms = float(ver_result.verify_ms)
                        ver_dict = _verification_to_dict(ver_result)
                    else:
                        css_diff_defects = defects_list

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
                            ver_result is not None
                            and ver_result.passed
                            and ver_result.anti_hack.passed
                            and verified_patches
                        ):
                            after_png = _capture_patched_png(page, verified_patches)
                            after_file = ann_path / f"{_vp}_after_fixed.png"
                            after_file.write_bytes(after_png)
                            after_fix_str = str(after_file)

                    css_diff_str = format_css_diff(css_diff_defects)

                    return ViewportAuditReport(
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
                    )

            reports.append(active_pool.run(_audit_viewport, viewport=viewport))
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
    combined_css_diff = "\n\n".join(r.css_diff for r in reports if r.css_diff)

    verified_reports = [r.verification for r in reports if r.verification is not None]
    if verified_reports:
        verified_fix: bool | None = all(
            bool(v["passed"]) and bool(v["anti_hack"]["passed"]) for v in verified_reports
        )
        full_page_fixed: bool | None = all(
            bool(v["full_page_fixed"]) and bool(v["anti_hack"]["passed"])
            for v in verified_reports
        )
    else:
        verified_fix = None
        full_page_fixed = None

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
        full_page_fixed=full_page_fixed,
        css_diff=combined_css_diff,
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
                )
                payload = _verification_to_dict(ver)
                payload["target"] = target_str
                payload["viewport"] = vp
                payload["patch_count"] = len(validated_patches)
                payload["css_diff"] = format_css_diff(validated_patches)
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
