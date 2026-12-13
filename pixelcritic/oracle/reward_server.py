# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Multi-objective Playwright-grounded GRPO reward oracle for PixelCritic."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from playwright.sync_api import Page
from scipy.optimize import linear_sum_assignment

from pixelcritic.oracle.anti_hack import INTERACTIVE_DROP_MAX_RATIO, TEXT_DROP_MAX_RATIO
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import DetectedDefect, PageSnapshot, detect_defects
from pixelcritic.oracle.verifier import VerificationResult, verify_css_patches_on_page
from pixelcritic.schema import (
    AuditMode,
    AuditScores,
    DefectItem,
    ParsedModelResponse,
    PixelCriticOutput,
    ViewportKind,
    parse_model_output,
)

W_FORMAT = 0.15
W_LOC_IOU = 0.25
W_CLASS_F1_FP = 0.20
W_PLAYWRIGHT_FIX_PASS = 0.30
W_TASTE_CALIB = 0.10

THINK_PENALTY = 0.25
UNMATCHED_DEFECT_PENALTY = 0.15
REGRESSION_PENALTY = 0.40
PARTIAL_FIX_CREDIT = 0.10

_SCORE_KEYS: tuple[str, str, str] = ("visual_craft", "usability_a11y", "anti_slop")


@dataclass(frozen=True)
class GroundTruthRecord:
    """Ground-truth benchmark or RL training record for reward evaluation."""

    html: str
    viewport: ViewportKind = "desktop"
    defects: list[DefectItem | DetectedDefect | dict[str, Any]] = field(default_factory=list)
    scores: dict[str, float] = field(
        default_factory=lambda: {
            "visual_craft": 9.3,
            "usability_a11y": 9.5,
            "anti_slop": 9.5,
        }
    )


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed 5-component GRPO reward breakdown bounded strictly in [0.0, 1.0]."""

    total: float
    r_format: float
    r_loc_iou: float
    r_class_f1_fp: float
    r_playwright_fix_pass: float
    r_taste_calib: float
    parse_ok: bool
    anti_hack_triggered: bool
    verification: VerificationResult | None
    notes: list[str]


def _extract_gt_category_and_bbox(
    item: DefectItem | DetectedDefect | dict[str, Any],
) -> tuple[str, tuple[int, int, int, int]]:
    if isinstance(item, (DefectItem, DetectedDefect)):
        return str(item.category), tuple(int(v) for v in item.bbox_1000)  # type: ignore[return-value]
    if isinstance(item, dict):
        cat = str(item["category"])
        raw_box = item["bbox_1000"]
        if len(raw_box) != 4:
            raise ValueError(f"Expected 4-element bbox_1000, got {raw_box!r}")
        box = (int(raw_box[0]), int(raw_box[1]), int(raw_box[2]), int(raw_box[3]))
        return cat, box
    raise TypeError(f"Unsupported ground-truth defect type: {type(item).__name__}")


def compute_bbox_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    """Compute exact intersection-over-union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def compute_r_format(parsed: ParsedModelResponse) -> tuple[float, list[str]]:
    """Compute R_format in [0.0, 1.0] from a parsed model output."""
    if not parsed.ok or parsed.output is None:
        return 0.0, [parsed.error or "Failed to parse PixelCriticOutput JSON"]

    notes: list[str] = []
    score = 1.0
    if parsed.mode == "FAST" and parsed.think_leaked:
        score -= THINK_PENALTY
        notes.append("think_leaked_in_fast_mode")
    elif parsed.mode == "GROUNDED" and parsed.think_over_budget:
        score -= THINK_PENALTY
        notes.append(f"think_over_budget:{parsed.think_tokens_est}")

    return max(0.0, min(1.0, score)), notes


def compute_r_loc_iou(
    pred_defects: Sequence[DefectItem],
    gt_defects: Sequence[DefectItem | DetectedDefect | dict[str, Any]],
) -> float:
    """Compute Hungarian-matched same-category localization IoU reward in [0.0, 1.0]."""
    n_pred = len(pred_defects)
    n_gt = len(gt_defects)

    if n_gt == 0:
        return 1.0 if n_pred == 0 else 0.0
    if n_pred == 0:
        return 0.0

    pred_by_cat: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    gt_by_cat: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)

    for p in pred_defects:
        pred_by_cat[str(p.category)].append(p.bbox_1000)
    for g in gt_defects:
        g_cat, g_box = _extract_gt_category_and_bbox(g)
        gt_by_cat[g_cat].append(g_box)

    iou_sum = 0.0
    for cat, p_boxes in pred_by_cat.items():
        g_boxes = gt_by_cat.get(cat)
        if not g_boxes:
            continue
        cost = np.zeros((len(p_boxes), len(g_boxes)), dtype=np.float64)
        for i, pb in enumerate(p_boxes):
            for j, gb in enumerate(g_boxes):
                cost[i, j] = -compute_bbox_iou(pb, gb)
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            iou_sum += float(-cost[r, c])

    denom = float(max(n_pred, n_gt))
    return max(0.0, min(1.0, iou_sum / denom))


def compute_r_class_f1_fp(
    output: PixelCriticOutput,
    gt_defects: Sequence[DefectItem | DetectedDefect | dict[str, Any]],
) -> float:
    """Compute class multiset F1 with duplicate/false-positive penalties in [0.0, 1.0]."""
    n_pred = len(output.defects)
    n_gt = len(gt_defects)

    if n_gt == 0:
        if output.verdict == "clean" and n_pred == 0:
            return 1.0
        return max(0.0, 0.2 - 0.5 * float(n_pred))

    pred_counts = Counter(str(p.category) for p in output.defects)
    gt_counts = Counter(_extract_gt_category_and_bbox(g)[0] for g in gt_defects)

    tp = sum(min(pred_counts[cat], gt_counts[cat]) for cat in pred_counts)
    unmatched_pred = n_pred - tp
    f1 = (2.0 * float(tp)) / float(n_pred + n_gt)
    score = f1 - UNMATCHED_DEFECT_PENALTY * float(unmatched_pred)
    return max(0.0, min(1.0, score))


def compute_r_playwright_fix_pass(
    output: PixelCriticOutput,
    gt_defects: Sequence[DefectItem | DetectedDefect | dict[str, Any]],
    verification: VerificationResult | None,
) -> tuple[float, bool, list[str]]:
    """Compute closed-loop Playwright CSS repair reward in [0.0, 1.0]."""
    n_pred = len(output.defects)
    n_gt = len(gt_defects)

    if n_gt == 0:
        if n_pred == 0:
            return 1.0, False, []
        return 0.0, False, ["clean_page_emitted_patches"]

    if n_pred == 0 or verification is None:
        return 0.0, False, ["no_patches_verified"]

    notes: list[str] = []
    ah = verification.anti_hack
    destructive_cheat = bool(
        ah.vanished_selectors
        or ah.offscreen_selectors
        or ah.text_drop_ratio > TEXT_DROP_MAX_RATIO
        or ah.interactive_drop_ratio > INTERACTIVE_DROP_MAX_RATIO
    )
    if destructive_cheat:
        return 0.0, True, list(ah.violations)

    k_fixed = float(verification.fixed_fraction)
    n_reg = len(verification.new_regressions)

    r_fix = max(0.0, k_fixed - REGRESSION_PENALTY * float(n_reg))
    if n_reg > 0:
        notes.append(f"regressions:{n_reg}")

    if (
        k_fixed == 0.0
        and n_reg == 0
        and len(verification.invalid_selectors) == 0
        and verification.partial_improvement
    ):
        r_fix = min(1.0, r_fix + PARTIAL_FIX_CREDIT)
        notes.append("partial_improvement_credit")

    if verification.invalid_selectors:
        notes.append(f"invalid_selectors:{len(verification.invalid_selectors)}")

    return max(0.0, min(1.0, r_fix)), False, notes


def compute_r_taste_calib(
    pred_scores: AuditScores,
    gt_scores: dict[str, float],
) -> float:
    """Compute calibrated taste MAE reward: max(0.0, 1.0 - Delta / 3.0)."""
    pred_map = {
        "visual_craft": float(pred_scores.visual_craft),
        "usability_a11y": float(pred_scores.usability_a11y),
        "anti_slop": float(pred_scores.anti_slop),
    }
    diffs = [abs(pred_map[k] - float(gt_scores.get(k, pred_map[k]))) for k in _SCORE_KEYS]
    delta = sum(diffs) / float(len(_SCORE_KEYS))
    return max(0.0, min(1.0, 1.0 - delta / 3.0))


def _assemble_breakdown(
    parsed: ParsedModelResponse,
    ground_truth: GroundTruthRecord,
    verification: VerificationResult | None,
) -> RewardBreakdown:
    r_format, fmt_notes = compute_r_format(parsed)
    if not parsed.ok or parsed.output is None:
        return RewardBreakdown(
            total=0.0,
            r_format=0.0,
            r_loc_iou=0.0,
            r_class_f1_fp=0.0,
            r_playwright_fix_pass=0.0,
            r_taste_calib=0.0,
            parse_ok=False,
            anti_hack_triggered=False,
            verification=None,
            notes=fmt_notes,
        )

    output = parsed.output
    r_loc_iou = compute_r_loc_iou(output.defects, ground_truth.defects)
    r_class_f1_fp = compute_r_class_f1_fp(output, ground_truth.defects)
    r_fix, anti_hack_triggered, fix_notes = compute_r_playwright_fix_pass(
        output, ground_truth.defects, verification
    )
    r_taste = compute_r_taste_calib(output.scores, ground_truth.scores)

    total = (
        W_FORMAT * r_format
        + W_LOC_IOU * r_loc_iou
        + W_CLASS_F1_FP * r_class_f1_fp
        + W_PLAYWRIGHT_FIX_PASS * r_fix
        + W_TASTE_CALIB * r_taste
    )
    total = max(0.0, min(1.0, total))

    return RewardBreakdown(
        total=round(total, 6),
        r_format=round(r_format, 6),
        r_loc_iou=round(r_loc_iou, 6),
        r_class_f1_fp=round(r_class_f1_fp, 6),
        r_playwright_fix_pass=round(r_fix, 6),
        r_taste_calib=round(r_taste, 6),
        parse_ok=True,
        anti_hack_triggered=anti_hack_triggered,
        verification=verification,
        notes=fmt_notes + fix_notes,
    )


def score_completion_on_page(
    page: Page,
    ground_truth: GroundTruthRecord,
    completion: str,
    mode: AuditMode = "FAST",
    before_snapshot: PageSnapshot | None = None,
) -> RewardBreakdown:
    """Score one completion against ground truth using an already loaded warm page."""
    parsed = parse_model_output(completion, mode=mode)
    if not parsed.ok or parsed.output is None:
        return _assemble_breakdown(parsed, ground_truth, verification=None)

    verification: VerificationResult | None = None
    if len(ground_truth.defects) > 0 and len(parsed.output.defects) > 0:
        patches = [d.css_patch for d in parsed.output.defects]
        categories = [str(d.category) for d in parsed.output.defects]
        verification = verify_css_patches_on_page(
            page=page,
            patches=patches,
            viewport=ground_truth.viewport,
            before_snapshot=before_snapshot,
            target_categories=categories,
        )

    return _assemble_breakdown(parsed, ground_truth, verification=verification)


def score_rollouts_batch(
    pool: BrowserPool,
    ground_truth: GroundTruthRecord,
    completions: Sequence[str],
    mode: AuditMode = "FAST",
) -> list[RewardBreakdown]:
    """Score G rollouts for the same HTML page with a single page load and baseline snapshot."""
    completion_list = list(completions)
    if not completion_list:
        return []

    parsed_list = [parse_model_output(c, mode=mode) for c in completion_list]

    # Clean pages or batches with zero verifiable patches need zero Chromium work.
    needs_browser = len(ground_truth.defects) > 0 and any(
        p.ok and p.output is not None and len(p.output.defects) > 0 for p in parsed_list
    )
    if not needs_browser:
        return [_assemble_breakdown(p, ground_truth, verification=None) for p in parsed_list]

    all_patch_selectors: list[str] = []
    for p in parsed_list:
        if p.ok and p.output is not None:
            for d in p.output.defects:
                if d.css_patch.selector:
                    all_patch_selectors.append(d.css_patch.selector)
    unique_patch_selectors = list(dict.fromkeys(all_patch_selectors))

    def _eval_batch(page: Page) -> list[RewardBreakdown]:
        pool.load_html(page, ground_truth.html, wait_ms=20)
        baseline = detect_defects(
            page,
            viewport=ground_truth.viewport,
            extra_selectors=unique_patch_selectors,
        )
        results: list[RewardBreakdown] = []
        for parsed in parsed_list:
            if not parsed.ok or parsed.output is None:
                results.append(_assemble_breakdown(parsed, ground_truth, verification=None))
                continue
            if len(parsed.output.defects) == 0:
                results.append(_assemble_breakdown(parsed, ground_truth, verification=None))
                continue
            patches = [d.css_patch for d in parsed.output.defects]
            categories = [str(d.category) for d in parsed.output.defects]
            ver = verify_css_patches_on_page(
                page=page,
                patches=patches,
                viewport=ground_truth.viewport,
                before_snapshot=baseline,
                target_categories=categories,
            )
            results.append(_assemble_breakdown(parsed, ground_truth, verification=ver))
        return results

    return pool.run(_eval_batch, viewport=ground_truth.viewport)


def score_rollout(
    pool: BrowserPool,
    ground_truth: GroundTruthRecord,
    completion: str,
    mode: AuditMode = "FAST",
) -> RewardBreakdown:
    """Convenience single-rollout wrapper around score_rollouts_batch."""
    return score_rollouts_batch(pool, ground_truth, [completion], mode=mode)[0]


__all__ = [
    "GroundTruthRecord",
    "PARTIAL_FIX_CREDIT",
    "REGRESSION_PENALTY",
    "RewardBreakdown",
    "THINK_PENALTY",
    "UNMATCHED_DEFECT_PENALTY",
    "W_CLASS_F1_FP",
    "W_FORMAT",
    "W_LOC_IOU",
    "W_PLAYWRIGHT_FIX_PASS",
    "W_TASTE_CALIB",
    "compute_bbox_iou",
    "compute_r_class_f1_fp",
    "compute_r_format",
    "compute_r_loc_iou",
    "compute_r_playwright_fix_pass",
    "compute_r_taste_calib",
    "score_completion_on_page",
    "score_rollout",
    "score_rollouts_batch",
]
