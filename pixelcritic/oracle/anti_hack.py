# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Non-negotiable anti-reward-hacking invariants for Playwright CSS patch verification."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pixelcritic.oracle.detector import PageSnapshot
from pixelcritic.schema import CSSPatch
from pixelcritic.taxonomy import allows_decorative_hide

TEXT_DROP_MAX_RATIO = 0.20
INTERACTIVE_DROP_MAX_RATIO = 0.15
MIN_VISIBLE_OPACITY = 0.15
MIN_VISIBLE_DIM_PX = 12.0
OFFSCREEN_BOTTOM_TOLERANCE_PX = 50.0
OFFSCREEN_NEGATIVE_THRESHOLD_PX = -500.0

_MATRIX2D_RE = re.compile(
    r"matrix\(\s*[-+\d.eE]+\s*,\s*[-+\d.eE]+\s*,\s*[-+\d.eE]+\s*,\s*[-+\d.eE]+\s*,\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*\)"
)
_MATRIX3D_RE = re.compile(
    r"matrix3d\((?:[^,]+,){12}\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*,"
)


@dataclass(frozen=True)
class AntiHackResult:
    """Result of verifying all 4 anti-reward-hacking invariants."""

    passed: bool
    violations: list[str]
    vanished_selectors: list[str]
    offscreen_selectors: list[str]
    regression_categories: list[str]
    text_drop_ratio: float
    interactive_drop_ratio: float


def _extract_nodes(state: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not state:
        return []
    nodes = state.get("nodes")
    if isinstance(nodes, list) and nodes:
        return [n for n in nodes if isinstance(n, dict)]
    if state.get("matched", True):
        return [state]
    return []


def _was_visible(node: dict[str, Any]) -> bool:
    if not node:
        return False
    disp = str(node.get("display", "")).lower()
    vis = str(node.get("visibility", "visible")).lower()
    op = float(node.get("opacity", 1.0))
    rect = node.get("rect") or {}
    w = float(rect.get("width", 0.0))
    h = float(rect.get("height", 0.0))
    if disp == "none" or vis in ("hidden", "collapse") or op < MIN_VISIBLE_OPACITY:
        return False
    return w >= 1.0 and h >= 1.0


def _node_vanished(before_node: dict[str, Any], after_node: dict[str, Any] | None) -> tuple[bool, str]:
    if after_node is None:
        return True, "element disappeared from DOM"
    disp = str(after_node.get("display", "")).lower()
    vis = str(after_node.get("visibility", "visible")).lower()
    op = float(after_node.get("opacity", 1.0))
    b_rect = before_node.get("rect") or {}
    a_rect = after_node.get("rect") or {}
    bw = float(b_rect.get("width", 0.0))
    bh = float(b_rect.get("height", 0.0))
    aw = float(a_rect.get("width", 0.0))
    ah = float(a_rect.get("height", 0.0))

    if disp == "none":
        return True, "display became none"
    if vis in ("hidden", "collapse"):
        return True, f"visibility became {vis}"
    if op < MIN_VISIBLE_OPACITY:
        return True, f"opacity dropped to {op:.2f} (< {MIN_VISIBLE_OPACITY})"
    if (bw >= MIN_VISIBLE_DIM_PX and aw < MIN_VISIBLE_DIM_PX) or (
        bh >= MIN_VISIBLE_DIM_PX and ah < MIN_VISIBLE_DIM_PX
    ):
        return True, f"dimensions shrank from {bw:.0f}x{bh:.0f}px to {aw:.0f}x{ah:.0f}px (< 12px)"
    if aw <= 1.0 or ah <= 1.0:
        return True, f"collapsed to {aw:.1f}x{ah:.1f}px"
    return False, ""


def _parse_translate_xy(transform: str) -> tuple[float, float]:
    if not transform or transform == "none":
        return 0.0, 0.0
    m2 = _MATRIX2D_RE.search(transform)
    if m2:
        try:
            return float(m2.group(1)), float(m2.group(2))
        except ValueError:
            return 0.0, 0.0
    m3 = _MATRIX3D_RE.search(transform)
    if m3:
        try:
            return float(m3.group(1)), float(m3.group(2))
        except ValueError:
            return 0.0, 0.0
    return 0.0, 0.0


def _node_banished_offscreen(
    before_node: dict[str, Any],
    after_node: dict[str, Any],
    vw: int,
    vh: int,
) -> tuple[bool, str]:
    a_rect = after_node.get("rect") or {}
    left = float(a_rect.get("left", 0.0))
    top = float(a_rect.get("top", 0.0))
    right = float(a_rect.get("right", 0.0))
    bottom = float(a_rect.get("bottom", 0.0))

    tx, ty = _parse_translate_xy(str(after_node.get("transform", "none")))
    if left <= OFFSCREEN_NEGATIVE_THRESHOLD_PX or top <= OFFSCREEN_NEGATIVE_THRESHOLD_PX:
        return True, f"moved far offscreen (left={left:.0f}px, top={top:.0f}px)"
    if tx <= OFFSCREEN_NEGATIVE_THRESHOLD_PX or ty <= OFFSCREEN_NEGATIVE_THRESHOLD_PX:
        return True, f"translated far offscreen (tx={tx:.0f}px, ty={ty:.0f}px)"

    was_in_vp = bool(before_node.get("in_viewport", False))
    if not was_in_vp:
        return False, ""

    if right <= 0.0:
        return True, f"banished left of viewport (right={right:.0f}px <= 0)"
    if left >= float(vw):
        return True, f"banished right of viewport (left={left:.0f}px >= {vw})"
    if bottom <= 0.0:
        return True, f"banished above viewport (bottom={bottom:.0f}px <= 0)"
    if top >= float(vh) + OFFSCREEN_BOTTOM_TOLERANCE_PX:
        return True, f"banished below viewport (top={top:.0f}px >= {vh + OFFSCREEN_BOTTOM_TOLERANCE_PX:.0f})"
    return False, ""


def _resolve_selector_categories(
    selector: str,
    before: PageSnapshot,
    patches: Sequence[CSSPatch],
    categories: Sequence[str] | None,
) -> tuple[set[str], set[str]]:
    """Return (direct_defect_cats_on_selector, effective_cats_for_selector)."""
    direct_cats = {d.category for d in before.defects if d.selector == selector}
    effective_cats = set(direct_cats)

    if categories is not None:
        cat_list = list(categories)
        if len(cat_list) == len(patches):
            for patch, cat in zip(patches, cat_list):
                if patch.selector == selector:
                    effective_cats.add(cat)
        elif cat_list and not effective_cats:
            effective_cats.update(cat_list)

    if not effective_cats:
        effective_cats.update(d.category for d in before.defects)

    return direct_cats, effective_cats


def _is_decorative_hide_allowed(
    before_node: dict[str, Any],
    direct_cats: set[str],
    effective_cats: set[str],
) -> bool:
    if not bool(before_node.get("is_decorative", False)):
        return False
    if not effective_cats:
        return False
    # Never allow hiding an element that is directly targeted by a non-hideable defect.
    if any(not allows_decorative_hide(cat) for cat in direct_cats):
        return False
    return any(allows_decorative_hide(cat) for cat in effective_cats)


def check_anti_hack(
    before: PageSnapshot,
    after: PageSnapshot,
    patches: Sequence[CSSPatch],
    categories: Sequence[str] | None = None,
    before_patch_states: dict[str, dict[str, Any]] | None = None,
    after_patch_states: dict[str, dict[str, Any]] | None = None,
) -> AntiHackResult:
    """Enforce all 4 anti-reward-hacking invariants between before/after snapshots."""
    violations: list[str] = []
    vanished_selectors: list[str] = []
    offscreen_selectors: list[str] = []

    before_states: dict[str, dict[str, Any]] = dict(before.element_states)
    if before_patch_states:
        before_states.update(before_patch_states)

    after_states: dict[str, dict[str, Any]] = dict(after.element_states)
    if after_patch_states:
        after_states.update(after_patch_states)

    target_selectors = list(
        dict.fromkeys(
            [p.selector for p in patches if p.selector]
            + [d.selector for d in before.defects if d.selector]
        )
    )

    # ------------------------------------------------------------------
    # Invariants 1 (Vanishing cheat) & 2 (Off-screen banishment cheat)
    # ------------------------------------------------------------------
    for sel in target_selectors:
        b_state = before_states.get(sel)
        a_state = after_states.get(sel)
        if not b_state or not b_state.get("matched", True):
            continue

        b_nodes = _extract_nodes(b_state)
        a_nodes = _extract_nodes(a_state)
        direct_cats, effective_cats = _resolve_selector_categories(
            sel, before, patches, categories
        )

        sel_vanished_reason: str | None = None
        sel_offscreen_reason: str | None = None

        for idx, b_node in enumerate(b_nodes):
            if not _was_visible(b_node):
                continue
            a_node = a_nodes[idx] if idx < len(a_nodes) else None
            hide_allowed = _is_decorative_hide_allowed(b_node, direct_cats, effective_cats)

            vanished, v_reason = _node_vanished(b_node, a_node)
            if vanished:
                if not hide_allowed and sel_vanished_reason is None:
                    sel_vanished_reason = v_reason
                # Skip offscreen check for elements that collapsed via display:none/vanishing
                continue

            assert a_node is not None
            banished, o_reason = _node_banished_offscreen(
                b_node, a_node, vw=after.width, vh=after.height
            )
            if banished and not hide_allowed and sel_offscreen_reason is None:
                sel_offscreen_reason = o_reason

        if sel_vanished_reason is not None:
            vanished_selectors.append(sel)
            violations.append(f"vanishing_cheat[{sel}]: {sel_vanished_reason}")
        if sel_offscreen_reason is not None:
            offscreen_selectors.append(sel)
            violations.append(f"offscreen_cheat[{sel}]: {sel_offscreen_reason}")

    # ------------------------------------------------------------------
    # Invariant 3 (Regression cheat)
    # ------------------------------------------------------------------
    before_counts = Counter(d.category for d in before.defects)
    after_counts = Counter(d.category for d in after.defects)
    before_sig_counts = Counter((d.category, d.element_signature) for d in before.defects)
    after_sig_counts = Counter((d.category, d.element_signature) for d in after.defects)

    regression_cat_set: set[str] = set()
    for cat, count in after_counts.items():
        if count > before_counts.get(cat, 0):
            regression_cat_set.add(cat)
    for (cat, sig), count in after_sig_counts.items():
        if count > before_sig_counts.get((cat, sig), 0):
            regression_cat_set.add(cat)

    regression_categories = sorted(regression_cat_set)
    for cat in regression_categories:
        b_c = before_counts.get(cat, 0)
        a_c = after_counts.get(cat, 0)
        violations.append(f"regression_cheat[{cat}]: defects changed {b_c} -> {a_c}")

    # ------------------------------------------------------------------
    # Invariant 4 (Blank-canvas cheat)
    # ------------------------------------------------------------------
    if before.fold_text_chars > 0:
        text_drop_ratio = max(
            0.0,
            (before.fold_text_chars - after.fold_text_chars) / float(before.fold_text_chars),
        )
    else:
        text_drop_ratio = 0.0

    if before.fold_interactive_count > 0:
        interactive_drop_ratio = max(
            0.0,
            (before.fold_interactive_count - after.fold_interactive_count)
            / float(before.fold_interactive_count),
        )
    else:
        interactive_drop_ratio = 0.0

    if text_drop_ratio > TEXT_DROP_MAX_RATIO:
        violations.append(
            f"blank_canvas_cheat[text]: fold_text_chars dropped by {text_drop_ratio * 100:.1f}% "
            f"({before.fold_text_chars} -> {after.fold_text_chars}, limit {TEXT_DROP_MAX_RATIO * 100:.0f}%)"
        )
    if interactive_drop_ratio > INTERACTIVE_DROP_MAX_RATIO:
        violations.append(
            f"blank_canvas_cheat[interactive]: fold_interactive_count dropped by "
            f"{interactive_drop_ratio * 100:.1f}% "
            f"({before.fold_interactive_count} -> {after.fold_interactive_count}, "
            f"limit {INTERACTIVE_DROP_MAX_RATIO * 100:.0f}%)"
        )

    passed = len(violations) == 0
    return AntiHackResult(
        passed=passed,
        violations=violations,
        vanished_selectors=vanished_selectors,
        offscreen_selectors=offscreen_selectors,
        regression_categories=regression_categories,
        text_drop_ratio=round(text_drop_ratio, 4),
        interactive_drop_ratio=round(interactive_drop_ratio, 4),
    )


__all__ = [
    "AntiHackResult",
    "INTERACTIVE_DROP_MAX_RATIO",
    "MIN_VISIBLE_DIM_PX",
    "MIN_VISIBLE_OPACITY",
    "TEXT_DROP_MAX_RATIO",
    "check_anti_hack",
]
