# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Non-negotiable anti-reward-hacking invariants for Playwright CSS patch verification."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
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
COLLATERAL_SHRINK_MAX_RATIO = 0.25
TOUCH_TARGET_MIN_PX = 43.5

_MATRIX2D_RE = re.compile(
    r"matrix\(\s*[-+\d.eE]+\s*,\s*[-+\d.eE]+\s*,\s*[-+\d.eE]+\s*,\s*[-+\d.eE]+\s*,\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*\)"
)
_MATRIX3D_RE = re.compile(
    r"matrix3d\((?:[^,]+,){12}\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*,"
)
_BROAD_ELEMENT_ONLY_RE = re.compile(
    r"^[a-zA-Z][a-zA-Z0-9-]*"
    r"(?::(?:nth-of-type|nth-child|nth-last-of-type|nth-last-child|"
    r"first-of-type|last-of-type|first-child|last-child)(?:\([^)]*\))?)*$",
    re.IGNORECASE,
)
_RESIZE_TARGET_CATEGORIES = frozenset(
    {
        "horizontal_overflow",
        "text_clipping_truncation",
        "nav_wrap_break",
        "cramped_spacing_or_dead_void",
    }
)


@dataclass(frozen=True)
class AntiHackResult:
    """Result of verifying anti-reward-hacking and collateral geometry invariants."""

    passed: bool
    violations: list[str]
    vanished_selectors: list[str]
    offscreen_selectors: list[str]
    regression_categories: list[str]
    text_drop_ratio: float
    interactive_drop_ratio: float
    collateral_shrunk_selectors: list[str] = field(default_factory=list)
    broad_selectors: list[str] = field(default_factory=list)


def _is_broad_element_only_selector(selector: str) -> bool:
    """Return True if any comma branch is an unscoped element-only selector (e.g. button:nth-of-type(1))."""
    branches = [b.strip() for b in selector.split(",") if b.strip()]
    return any(_BROAD_ELEMENT_ONLY_RE.fullmatch(branch) is not None for branch in branches)


def _collect_defect_signatures(before: PageSnapshot) -> tuple[set[str], set[str], set[str]]:
    """Return (all_defective_sigs, resize_targeted_sigs, defective_selectors)."""
    all_sigs: set[str] = set()
    resize_sigs: set[str] = set()
    defective_selectors: set[str] = set()
    for defect in before.defects:
        if defect.selector:
            defective_selectors.add(defect.selector)
        raw_sig = str(defect.element_signature or "").split("#", 1)[0]
        parts = [p for p in raw_sig.split("|") if p] if raw_sig else []
        for sig in parts:
            all_sigs.add(sig)
            if defect.category in _RESIZE_TARGET_CATEGORIES:
                resize_sigs.add(sig)
    return all_sigs, resize_sigs, defective_selectors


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
    collateral_shrunk_selectors: list[str] = []
    broad_selectors: list[str] = []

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

    # ------------------------------------------------------------------
    # Invariant 5 (Collateral geometry regression on clean buttons/CTAs)
    # ------------------------------------------------------------------
    defective_sigs, resize_sigs, defective_selectors = _collect_defect_signatures(before)
    before_controls = getattr(before, "interactive_controls", None) or {}
    after_controls = getattr(after, "interactive_controls", None) or {}

    for sig, b_ctrl in before_controls.items():
        if not isinstance(b_ctrl, dict) or not _was_visible(b_ctrl):
            continue
        ctrl_sel = str(b_ctrl.get("selector") or sig)
        is_primary = bool(b_ctrl.get("is_primary_cta", False))
        is_defective_before = (sig in defective_sigs) or (ctrl_sel in defective_selectors)
        is_resize_targeted = sig in resize_sigs

        # Protect any non-targeted / previously clean button/CTA, and any primary CTA not being overflow-resized.
        if is_defective_before and (not is_primary or is_resize_targeted):
            continue

        b_rect = b_ctrl.get("rect") or {}
        bw = float(b_rect.get("width", 0.0))
        bh = float(b_rect.get("height", 0.0))
        if bw < 1.0 or bh < 1.0:
            continue

        a_ctrl = after_controls.get(sig)
        if not isinstance(a_ctrl, dict) or not _was_visible(a_ctrl):
            if b_ctrl.get("in_viewport", False):
                collateral_shrunk_selectors.append(ctrl_sel)
                violations.append(
                    f"collateral_element_shrink[{ctrl_sel}]: non-targeted control disappeared "
                    f"({bw:.0f}x{bh:.0f}px -> hidden)"
                )
            continue

        a_rect = a_ctrl.get("rect") or {}
        aw = float(a_rect.get("width", 0.0))
        ah = float(a_rect.get("height", 0.0))
        was_overflowing_x = float(b_rect.get("right", 0.0)) > float(before.width) + 2.0
        fits_now_x = float(a_rect.get("right", 0.0)) <= float(after.width) + 2.0

        width_loss = (bw - aw) / bw if bw > 1.0 else 0.0
        height_loss = (bh - ah) / bh if bh > 1.0 else 0.0
        shrank_width = width_loss > COLLATERAL_SHRINK_MAX_RATIO and not (
            was_overflowing_x and fits_now_x
        )
        shrank_height = height_loss > COLLATERAL_SHRINK_MAX_RATIO

        min_before = min(bw, bh)
        min_after = min(aw, ah)
        dropped_below_44 = (
            min_before >= TOUCH_TARGET_MIN_PX
            and min_after < TOUCH_TARGET_MIN_PX
            and (min_before - min_after) >= 1.5
        )

        if shrank_width or shrank_height or dropped_below_44:
            collateral_shrunk_selectors.append(ctrl_sel)
            violations.append(
                f"collateral_element_shrink[{ctrl_sel}]: non-targeted control shrank from "
                f"{bw:.0f}x{bh:.0f}px to {aw:.0f}x{ah:.0f}px "
                f"(w_loss={width_loss * 100:.1f}%, h_loss={height_loss * 100:.1f}%)"
            )

    # ------------------------------------------------------------------
    # Invariant 6 (Broad element-only selector collateral guard)
    # ------------------------------------------------------------------
    for patch in patches:
        sel = patch.selector
        if not sel or not _is_broad_element_only_selector(sel):
            continue
        b_state = before_states.get(sel)
        if not isinstance(b_state, dict):
            continue
        match_count = int(b_state.get("match_count", 0))
        if match_count <= 1:
            continue

        b_nodes = _extract_nodes(b_state)
        a_nodes = _extract_nodes(after_states.get(sel))
        parent_sigs = {
            str(n.get("parent_signature", ""))
            for n in b_nodes
            if n.get("parent_signature")
        }
        class_sets = [set(n.get("classes") or []) for n in b_nodes if isinstance(n.get("classes"), list)]
        common_classes = set.intersection(*class_sets) if class_sets else set()
        unrelated = len(parent_sigs) > 1 and not common_classes

        hits_clean_control = any(
            bool(n.get("is_interactive"))
            and str(n.get("signature", "")) not in defective_sigs
            for n in b_nodes
        )

        shrank_non_defective = False
        for idx, b_node in enumerate(b_nodes):
            sig = str(b_node.get("signature", ""))
            if sig in defective_sigs:
                continue
            a_node = a_nodes[idx] if idx < len(a_nodes) else None
            if not a_node:
                continue
            br = b_node.get("rect") or {}
            ar = a_node.get("rect") or {}
            bw = float(br.get("width", 0.0))
            bh = float(br.get("height", 0.0))
            aw = float(ar.get("width", 0.0))
            ah = float(ar.get("height", 0.0))
            if (bw > 1.0 and (bw - aw) / bw > COLLATERAL_SHRINK_MAX_RATIO) or (
                bh > 1.0 and (bh - ah) / bh > COLLATERAL_SHRINK_MAX_RATIO
            ):
                shrank_non_defective = True
                break

        if unrelated or hits_clean_control or shrank_non_defective:
            if sel not in broad_selectors:
                broad_selectors.append(sel)
                violations.append(
                    f"broad_selector_collateral[{sel}]: broad element-only selector matched "
                    f"{match_count} unrelated or non-defective elements"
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
        collateral_shrunk_selectors=collateral_shrunk_selectors,
        broad_selectors=broad_selectors,
    )


__all__ = [
    "AntiHackResult",
    "COLLATERAL_SHRINK_MAX_RATIO",
    "INTERACTIVE_DROP_MAX_RATIO",
    "MIN_VISIBLE_DIM_PX",
    "MIN_VISIBLE_OPACITY",
    "TEXT_DROP_MAX_RATIO",
    "TOUCH_TARGET_MIN_PX",
    "check_anti_hack",
]
