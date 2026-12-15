# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Fast in-place Playwright CSS patch verifier with guaranteed style-tag cleanup."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from playwright.sync_api import ElementHandle, Page

from pixelcritic.oracle.anti_hack import AntiHackResult, check_anti_hack
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import (
    DetectedDefect,
    PageSnapshot,
    detect_defects,
    inspect_selectors,
    is_non_css_defect,
)
from pixelcritic.schema import CSSPatch

PARTIAL_IMPROVEMENT_FRACTION = 0.50
_IMPORTANT_SUFFIX_RE = re.compile(r"\s*!important\s*$", re.IGNORECASE)


def render_patches_css(
    patches: Sequence[CSSPatch],
    *,
    force_important: bool = False,
) -> str:
    """Render CSS patches into the exact stylesheet string injected and verified by Playwright."""
    blocks: list[str] = []
    for patch in patches:
        decl_lines: list[str] = []
        for prop, raw_val in patch.declarations.items():
            val = raw_val.strip()
            if force_important:
                base_val = _IMPORTANT_SUFFIX_RE.sub("", val).strip()
                decl_lines.append(f"  {prop}: {base_val} !important;")
            else:
                decl_lines.append(f"  {prop}: {val};")
        if decl_lines:
            blocks.append(f"{patch.selector} {{\n" + "\n".join(decl_lines) + "\n}")
    return "\n\n".join(blocks)


@dataclass(frozen=True)
class VerificationResult:
    """Deterministic result of injecting and verifying CSS patches on a live page."""

    passed: bool
    full_page_fixed: bool
    fixed_count: int
    total_before: int
    fixed_fraction: float
    remaining_defects: list[DetectedDefect]
    new_regressions: list[DetectedDefect]
    anti_hack: AntiHackResult
    invalid_selectors: list[str]
    partial_improvement: bool
    verify_ms: float
    verified_css: str = ""
    force_important: bool = True
    resolved_count: int = 0
    remaining_count: int = 0
    non_css_count: int = 0
    remaining_css_count: int = 0
    full_css_fixed: bool = False


def _diff_defects(
    before_defects: Sequence[DetectedDefect],
    after_defects: Sequence[DetectedDefect],
) -> tuple[
    int,
    list[DetectedDefect],
    list[DetectedDefect],
    list[tuple[DetectedDefect, DetectedDefect]],
]:
    """Partition after defects into remaining vs regressions and count fixed defects."""
    before_groups: dict[tuple[str, str], list[DetectedDefect]] = defaultdict(list)
    after_groups: dict[tuple[str, str], list[DetectedDefect]] = defaultdict(list)

    for d in before_defects:
        before_groups[(d.category, d.element_signature)].append(d)
    for d in after_defects:
        after_groups[(d.category, d.element_signature)].append(d)

    fixed_count = 0
    remaining: list[DetectedDefect] = []
    new_regressions: list[DetectedDefect] = []
    matched_pairs: list[tuple[DetectedDefect, DetectedDefect]] = []

    all_keys = list(dict.fromkeys(list(before_groups.keys()) + list(after_groups.keys())))
    for key in all_keys:
        b_list = before_groups.get(key, [])
        a_list = after_groups.get(key, [])
        kept = min(len(b_list), len(a_list))
        for i in range(kept):
            remaining.append(a_list[i])
            matched_pairs.append((b_list[i], a_list[i]))
        if len(b_list) > kept:
            fixed_count += len(b_list) - kept
        if len(a_list) > kept:
            new_regressions.extend(a_list[kept:])

    return fixed_count, remaining, new_regressions, matched_pairs


def _has_partial_improvement(
    matched_pairs: Sequence[tuple[DetectedDefect, DetectedDefect]],
) -> bool:
    """Return True if any remaining defect improved >= 50% toward its pass threshold."""
    for before_d, after_d in matched_pairs:
        if before_d.higher_is_better:
            dist_before = max(0.0, before_d.threshold - before_d.metric_value)
            dist_after = max(0.0, before_d.threshold - after_d.metric_value)
        else:
            dist_before = max(0.0, before_d.metric_value - before_d.threshold)
            dist_after = max(0.0, after_d.metric_value - before_d.threshold)

        if dist_before <= 1e-9:
            continue
        progress = (dist_before - dist_after) / dist_before
        if progress >= PARTIAL_IMPROVEMENT_FRACTION:
            return True
    return False


def verify_css_patches_on_page(
    page: Page,
    patches: Sequence[CSSPatch],
    viewport: str = "desktop",
    before_snapshot: PageSnapshot | None = None,
    target_categories: Sequence[str] | None = None,
    *,
    force_important: bool = True,
) -> VerificationResult:
    """Inject CSS patches in-place on a warm loaded page, verify, and restore cleanly."""
    t0 = time.perf_counter()

    patch_list = list(patches)
    patch_selectors = list(dict.fromkeys(p.selector for p in patch_list if p.selector))

    if before_snapshot is None:
        before = detect_defects(page, viewport=viewport, extra_selectors=patch_selectors)
        before_patch_states: dict[str, dict[str, Any]] = {
            sel: before.element_states[sel]
            for sel in patch_selectors
            if sel in before.element_states
        }
    else:
        before = before_snapshot
        missing = [sel for sel in patch_selectors if sel not in before.element_states]
        inspected = inspect_selectors(page, missing) if missing else {}
        before_patch_states = {}
        for sel in patch_selectors:
            if sel in before.element_states:
                before_patch_states[sel] = before.element_states[sel]
            elif sel in inspected:
                before_patch_states[sel] = inspected[sel]

    invalid_selectors: list[str] = []
    for sel in patch_selectors:
        st = before_patch_states.get(sel)
        if not st or st.get("invalid_selector") or int(st.get("match_count", 0)) < 1:
            invalid_selectors.append(sel)

    if not patch_list:
        anti_hack = check_anti_hack(
            before=before,
            after=before,
            patches=(),
            categories=target_categories,
            before_patch_states=before_patch_states,
            after_patch_states=before_patch_states,
        )
        non_css_count = sum(1 for d in before.defects if is_non_css_defect(d))
        remaining_count = len(before.defects)
        remaining_css_count = remaining_count - non_css_count
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VerificationResult(
            passed=False,
            full_page_fixed=False,
            fixed_count=0,
            total_before=remaining_count,
            fixed_fraction=0.0,
            remaining_defects=list(before.defects),
            new_regressions=[],
            anti_hack=anti_hack,
            invalid_selectors=[],
            partial_improvement=False,
            verify_ms=round(elapsed_ms, 2),
            verified_css="",
            force_important=bool(force_important),
            resolved_count=0,
            remaining_count=remaining_count,
            non_css_count=non_css_count,
            remaining_css_count=remaining_css_count,
            full_css_fixed=False,
        )

    all_tracked_selectors = list(
        dict.fromkeys(
            patch_selectors + [d.selector for d in before.defects if d.selector]
        )
    )
    verified_css = render_patches_css(patch_list, force_important=force_important)

    style_handle: ElementHandle | None = None
    try:
        style_handle = page.add_style_tag(content=verified_css)
        page.evaluate(
            """(el) => {
                if (el) el.setAttribute('data-pixelcritic-patch', '1');
                return new Promise(resolve => requestAnimationFrame(() => resolve()));
            }""",
            style_handle,
        )
        after = detect_defects(page, viewport=viewport, extra_selectors=all_tracked_selectors)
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

    after_patch_states: dict[str, dict[str, Any]] = {
        sel: after.element_states[sel]
        for sel in patch_selectors
        if sel in after.element_states
    }

    anti_hack = check_anti_hack(
        before=before,
        after=after,
        patches=patch_list,
        categories=target_categories,
        before_patch_states=before_patch_states,
        after_patch_states=after_patch_states,
    )

    fixed_count, remaining_defects, new_regressions, matched_pairs = _diff_defects(
        before.defects, after.defects
    )
    total_before = len(before.defects)
    fixed_fraction = (fixed_count / float(total_before)) if total_before > 0 else 0.0

    partial_improvement = bool(
        anti_hack.passed
        and len(invalid_selectors) == 0
        and len(new_regressions) == 0
        and _has_partial_improvement(matched_pairs)
    )

    remaining_count = len(remaining_defects)
    non_css_count = sum(1 for d in remaining_defects if is_non_css_defect(d))
    remaining_css_count = remaining_count - non_css_count

    passed = bool(
        anti_hack.passed
        and len(invalid_selectors) == 0
        and fixed_count >= 1
        and len(new_regressions) == 0
    )
    full_page_fixed = bool(passed and remaining_count == 0)
    full_css_fixed = bool(passed and remaining_css_count == 0)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return VerificationResult(
        passed=passed,
        full_page_fixed=full_page_fixed,
        fixed_count=fixed_count,
        total_before=total_before,
        fixed_fraction=round(fixed_fraction, 4),
        remaining_defects=remaining_defects,
        new_regressions=new_regressions,
        anti_hack=anti_hack,
        invalid_selectors=invalid_selectors,
        partial_improvement=partial_improvement,
        verify_ms=round(elapsed_ms, 2),
        verified_css=verified_css,
        force_important=bool(force_important),
        resolved_count=fixed_count,
        remaining_count=remaining_count,
        non_css_count=non_css_count,
        remaining_css_count=remaining_css_count,
        full_css_fixed=full_css_fixed,
    )


def verify_css_patches(
    pool: BrowserPool,
    html: str,
    patches: Sequence[CSSPatch],
    viewport: str = "desktop",
    target_categories: Sequence[str] | None = None,
    *,
    force_important: bool = True,
) -> VerificationResult:
    """Convenience wrapper that loads HTML on a BrowserPool worker and verifies patches."""

    def _run(page: Page) -> VerificationResult:
        pool.load_html(page, html, wait_ms=20)
        return verify_css_patches_on_page(
            page=page,
            patches=patches,
            viewport=viewport,
            before_snapshot=None,
            target_categories=target_categories,
            force_important=force_important,
        )

    return pool.run(_run, viewport=viewport)


__all__ = [
    "PARTIAL_IMPROVEMENT_FRACTION",
    "VerificationResult",
    "render_patches_css",
    "verify_css_patches",
    "verify_css_patches_on_page",
]
