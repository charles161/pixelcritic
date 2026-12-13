# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Standardized 6-metric evaluation harness and leaderboard renderer for PixelCritic-Bench."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
from bs4 import BeautifulSoup
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from pixelcritic.runtime.backends import (
    InferenceBackend,
    InferenceRequest,
    InferenceResponse,
    ReplayJSONLBackend,
    save_predictions_jsonl,
)
from pixelcritic.schema import (
    AuditMode,
    CSSPatch,
    DefectItem,
    PixelCriticOutput,
    ViewportKind,
    parse_model_output,
)
from pixelcritic.taxonomy import ALL_CATEGORIES

if TYPE_CHECKING:
    from pixelcritic.oracle.browser_pool import BrowserPool

PartitionKind = Literal["P1", "P2", "P3", "P4"]
BBoxLike = Sequence[int | float]

DETECTION_IOU_THRESHOLD = 0.30
LOCALIZATION_MAP_IOU_THRESHOLD = 0.50

_VALID_PARTITIONS = frozenset({"P1", "P2", "P3", "P4"})
_VALID_VIEWPORTS = frozenset({"desktop", "mobile"})
_COMBINATOR_SPACE_RE = re.compile(r"\s*([>+~])\s*")
_WHITESPACE_RE = re.compile(r"\s+")


class DetectionMetrics(NamedTuple):
    """Aggregate detection and localization metrics (unpackable as a 5-tuple)."""

    f1_macro: float
    f1_micro: float
    per_class_f1: dict[str, float]
    map_50: float
    miou: float


@dataclass
class BenchCase:
    """Single contamination-free benchmark case in PixelCritic-Bench."""

    case_id: str
    partition: PartitionKind
    family_id: str
    viewport: ViewportKind
    html_path: Path | None
    image_path: Path | None
    dom_json: str | None
    gt_output: PixelCriticOutput
    html: str | None = None
    image_bytes: bytes | None = None
    is_hard_negative: bool = False
    taste_pair_id: str | None = None
    taste_rank_target: float | None = None

    def __post_init__(self) -> None:
        if self.partition not in _VALID_PARTITIONS:
            raise ValueError(f"Invalid partition {self.partition!r}; expected P1..P4")
        if self.viewport not in _VALID_VIEWPORTS:
            raise ValueError(f"Invalid viewport {self.viewport!r}; expected desktop or mobile")
        if isinstance(self.html_path, str):
            self.html_path = Path(self.html_path)
        if isinstance(self.image_path, str):
            self.image_path = Path(self.image_path)

    def load_html(self) -> str:
        """Return inline HTML or read UTF-8 HTML from ``html_path``."""
        if self.html is not None:
            return self.html
        if self.html_path is not None:
            return self.html_path.read_text(encoding="utf-8")
        raise ValueError(f"BenchCase {self.case_id!r} has neither inline html nor html_path")

    def load_image_bytes(self) -> bytes:
        """Return inline screenshot bytes or read bytes from ``image_path``."""
        if self.image_bytes is not None:
            return self.image_bytes
        if self.image_path is not None:
            return self.image_path.read_bytes()
        raise ValueError(
            f"BenchCase {self.case_id!r} has neither inline image_bytes nor image_path"
        )

    def gold_taste_score(self) -> float:
        """Return gold composite taste target (explicit consensus target or score average)."""
        if self.taste_rank_target is not None:
            return float(self.taste_rank_target)
        return float(self.gt_output.scores.composite_taste())


@dataclass
class CaseEvalResult:
    """Per-case evaluation breakdown across parse, localization, specificity, repair, and taste."""

    case_id: str
    partition: PartitionKind
    viewport: ViewportKind
    parse_ok: bool
    parse_error: str | None = None
    think_leaked: bool = False
    think_over_budget: bool = False
    tp_count: int = 0
    fp_count: int = 0
    fn_count: int = 0
    matched_ious: list[float] = field(default_factory=list)
    selector_matches: int = 0
    clean_specificity_hit: bool | None = None
    is_hard_negative: bool = False
    playwright_verified: bool = False
    playwright_fix_pass: bool | None = None
    full_page_fix_pass: bool | None = None
    anti_hack_violated: bool | None = None
    anti_hack_violations: list[str] = field(default_factory=list)
    verify_ms: float | None = None
    taste_pred: float | None = None
    taste_gt: float | None = None
    taste_pair_id: str | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "partition": self.partition,
            "viewport": self.viewport,
            "parse_ok": self.parse_ok,
            "parse_error": self.parse_error,
            "think_leaked": self.think_leaked,
            "think_over_budget": self.think_over_budget,
            "tp_count": self.tp_count,
            "fp_count": self.fp_count,
            "fn_count": self.fn_count,
            "matched_ious": [round(v, 6) for v in self.matched_ious],
            "selector_matches": self.selector_matches,
            "clean_specificity_hit": self.clean_specificity_hit,
            "is_hard_negative": self.is_hard_negative,
            "playwright_verified": self.playwright_verified,
            "playwright_fix_pass": self.playwright_fix_pass,
            "full_page_fix_pass": self.full_page_fix_pass,
            "anti_hack_violated": self.anti_hack_violated,
            "anti_hack_violations": list(self.anti_hack_violations),
            "verify_ms": self.verify_ms,
            "taste_pred": self.taste_pred,
            "taste_gt": self.taste_gt,
            "taste_pair_id": self.taste_pair_id,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
        }


@dataclass
class EvalSummary:
    """Standardized 6-metric PixelCritic-Bench summary."""

    model_id: str
    runtime_label: str
    mode: AuditMode
    total_cases: int
    partition_counts: dict[str, int]
    valid_json_rate: float
    defect_f1_macro: float
    defect_f1_micro: float
    per_class_f1: dict[str, float]
    bbox_map_50: float
    bbox_miou: float
    per_class_ap_50: dict[str, float]
    clean_specificity: float
    hard_negative_specificity: float
    playwright_fix_pass_at_1: float
    full_page_fix_at_1: float
    anti_hack_violation_rate: float
    playwright_evaluated_cases: int
    taste_spearman_rho: float
    taste_pairwise_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float
    cost_per_1k_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "runtime_label": self.runtime_label,
            "mode": self.mode,
            "total_cases": self.total_cases,
            "partition_counts": dict(self.partition_counts),
            "valid_json_rate": self.valid_json_rate,
            "defect_f1_macro": self.defect_f1_macro,
            "defect_f1_micro": self.defect_f1_micro,
            "per_class_f1": dict(self.per_class_f1),
            "bbox_map_50": self.bbox_map_50,
            "bbox_miou": self.bbox_miou,
            "per_class_ap_50": dict(self.per_class_ap_50),
            "clean_specificity": self.clean_specificity,
            "hard_negative_specificity": self.hard_negative_specificity,
            "playwright_fix_pass_at_1": self.playwright_fix_pass_at_1,
            "full_page_fix_at_1": self.full_page_fix_at_1,
            "anti_hack_violation_rate": self.anti_hack_violation_rate,
            "playwright_evaluated_cases": self.playwright_evaluated_cases,
            "taste_spearman_rho": self.taste_spearman_rho,
            "taste_pairwise_accuracy": self.taste_pairwise_accuracy,
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "cost_per_1k_usd": self.cost_per_1k_usd,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvalSummary:
        return cls(
            model_id=str(payload["model_id"]),
            runtime_label=str(payload["runtime_label"]),
            mode=payload["mode"],
            total_cases=int(payload["total_cases"]),
            partition_counts={str(k): int(v) for k, v in payload.get("partition_counts", {}).items()},
            valid_json_rate=float(payload["valid_json_rate"]),
            defect_f1_macro=float(payload["defect_f1_macro"]),
            defect_f1_micro=float(payload["defect_f1_micro"]),
            per_class_f1={str(k): float(v) for k, v in payload.get("per_class_f1", {}).items()},
            bbox_map_50=float(payload["bbox_map_50"]),
            bbox_miou=float(payload["bbox_miou"]),
            per_class_ap_50={
                str(k): float(v) for k, v in payload.get("per_class_ap_50", {}).items()
            },
            clean_specificity=float(payload["clean_specificity"]),
            hard_negative_specificity=float(payload["hard_negative_specificity"]),
            playwright_fix_pass_at_1=float(payload["playwright_fix_pass_at_1"]),
            full_page_fix_at_1=float(payload["full_page_fix_at_1"]),
            anti_hack_violation_rate=float(payload["anti_hack_violation_rate"]),
            playwright_evaluated_cases=int(payload["playwright_evaluated_cases"]),
            taste_spearman_rho=float(payload["taste_spearman_rho"]),
            taste_pairwise_accuracy=float(payload["taste_pairwise_accuracy"]),
            p50_latency_ms=float(payload["p50_latency_ms"]),
            p95_latency_ms=float(payload["p95_latency_ms"]),
            cost_per_1k_usd=float(payload["cost_per_1k_usd"]),
        )


def compute_iou(box_a: BBoxLike, box_b: BBoxLike) -> float:
    """Compute intersection-over-union for two ``[x1, y1, x2, y2]`` boxes."""
    ax1, ay1, ax2, ay2 = (float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3]))
    bx1, by1, bx2, by2 = (float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3]))

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, inter / union)))


def hungarian_match_boxes(
    pred_boxes: Sequence[BBoxLike],
    gt_boxes: Sequence[BBoxLike],
    min_iou: float = 0.0,
) -> list[tuple[int, int, float]]:
    """Compute optimal 1-to-1 Hungarian matching between predicted and GT boxes.

    Returns ``(pred_idx, gt_idx, iou)`` pairs sorted by ``pred_idx``. Pairs with
    zero overlap are omitted when ``min_iou == 0.0``; when ``min_iou > 0.0``
    only pairs with ``iou >= min_iou`` are returned.
    """
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)
    if n_pred == 0 or n_gt == 0:
        return []

    iou_mat = np.zeros((n_pred, n_gt), dtype=np.float64)
    for i, pbox in enumerate(pred_boxes):
        for j, gbox in enumerate(gt_boxes):
            iou_mat[i, j] = compute_iou(pbox, gbox)

    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    matches: list[tuple[int, int, float]] = []
    for i, j in zip(row_ind.tolist(), col_ind.tolist()):
        iou = float(iou_mat[i, j])
        if min_iou > 0.0:
            if iou >= min_iou:
                matches.append((i, j, iou))
        else:
            if iou > 0.0:
                matches.append((i, j, iou))
    matches.sort(key=lambda item: item[0])
    return matches


def _normalize_selector(selector: str) -> str:
    cleaned = selector.strip().replace("'", '"')
    cleaned = _COMBINATOR_SPACE_RE.sub(r" \1 ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _parse_html_soup(html: str | None) -> BeautifulSoup | None:
    if not html or not html.strip():
        return None
    try:
        return BeautifulSoup(html, "html.parser")
    except Exception:  # noqa: BLE001
        return None


def _selectors_match_same_node(
    pred_selector: str,
    gt_selector: str,
    soup: BeautifulSoup | None = None,
) -> bool:
    norm_pred = _normalize_selector(pred_selector)
    norm_gt = _normalize_selector(gt_selector)
    if not norm_pred or not norm_gt:
        return False
    if norm_pred == norm_gt:
        return True
    if soup is None:
        return False

    try:
        pred_nodes = soup.select(pred_selector)
        gt_nodes = soup.select(gt_selector)
    except Exception:  # noqa: BLE001
        return False

    if not pred_nodes or not gt_nodes:
        return False
    if len(pred_nodes) == 1 and len(gt_nodes) == 1:
        return pred_nodes[0] is gt_nodes[0]
    if len(pred_nodes) == len(gt_nodes):
        return all(a is b for a, b in zip(pred_nodes, gt_nodes))
    return False


def _extract_defect_list(
    item: Sequence[DefectItem] | PixelCriticOutput | None,
) -> list[DefectItem]:
    if item is None:
        return []
    if isinstance(item, PixelCriticOutput):
        return list(item.defects)
    return list(item)


@dataclass
class _CaseMatchBreakdown:
    tp_by_class: dict[str, int]
    fp_by_class: dict[str, int]
    fn_by_class: dict[str, int]
    ap50_tp_by_class: dict[str, int]
    ap50_pred_by_class: dict[str, int]
    ap50_gt_by_class: dict[str, int]
    matched_ious: list[float]
    selector_matches: int


def _match_single_case(
    pred_defects: Sequence[DefectItem],
    gt_defects: Sequence[DefectItem],
    html: str | None = None,
) -> _CaseMatchBreakdown:
    preds_by_cat: dict[str, list[DefectItem]] = defaultdict(list)
    gts_by_cat: dict[str, list[DefectItem]] = defaultdict(list)
    for d in pred_defects:
        preds_by_cat[d.category].append(d)
    for d in gt_defects:
        gts_by_cat[d.category].append(d)

    tp_by_class: dict[str, int] = {}
    fp_by_class: dict[str, int] = {}
    fn_by_class: dict[str, int] = {}
    ap50_tp_by_class: dict[str, int] = {}
    ap50_pred_by_class: dict[str, int] = {}
    ap50_gt_by_class: dict[str, int] = {}
    matched_ious: list[float] = []
    selector_matches = 0

    all_cats = set(preds_by_cat) | set(gts_by_cat)
    soup: BeautifulSoup | None = None
    soup_loaded = False

    for cat in sorted(all_cats):
        p_list = preds_by_cat.get(cat, [])
        g_list = gts_by_cat.get(cat, [])
        n_p = len(p_list)
        n_g = len(g_list)

        ap50_pred_by_class[cat] = n_p
        ap50_gt_by_class[cat] = n_g

        if n_p == 0 or n_g == 0:
            tp_by_class[cat] = 0
            fp_by_class[cat] = n_p
            fn_by_class[cat] = n_g
            ap50_tp_by_class[cat] = 0
            continue

        # 1. Pure bbox Hungarian matching for mAP@0.50 and mIoU.
        bbox_matches = hungarian_match_boxes(
            [p.bbox_1000 for p in p_list],
            [g.bbox_1000 for g in g_list],
        )
        ap50_tp_by_class[cat] = sum(
            1 for _, _, iou in bbox_matches if iou >= LOCALIZATION_MAP_IOU_THRESHOLD
        )
        matched_ious.extend(iou for _, _, iou in bbox_matches)

        # 2. Optimal 1-to-1 detection matching: category matches AND (IoU >= 0.30 OR same selector).
        weights = np.zeros((n_p, n_g), dtype=np.float64)
        eligible = np.zeros((n_p, n_g), dtype=bool)
        sel_match_mat = np.zeros((n_p, n_g), dtype=bool)

        for i, p_item in enumerate(p_list):
            for j, g_item in enumerate(g_list):
                iou = compute_iou(p_item.bbox_1000, g_item.bbox_1000)
                sel_ok = _selectors_match_same_node(p_item.selector, g_item.selector, None)
                if not sel_ok and html:
                    if not soup_loaded:
                        soup = _parse_html_soup(html)
                        soup_loaded = True
                    if soup is not None:
                        sel_ok = _selectors_match_same_node(p_item.selector, g_item.selector, soup)
                if iou >= DETECTION_IOU_THRESHOLD or sel_ok:
                    eligible[i, j] = True
                    sel_match_mat[i, j] = sel_ok
                    # Prioritize valid match first (+1.0), then tighter bbox overlap (+iou).
                    weights[i, j] = 1.0 + iou

        row_ind, col_ind = linear_sum_assignment(-weights)
        tp_cat = 0
        for i, j in zip(row_ind.tolist(), col_ind.tolist()):
            if eligible[i, j]:
                tp_cat += 1
                if sel_match_mat[i, j]:
                    selector_matches += 1

        tp_by_class[cat] = tp_cat
        fp_by_class[cat] = n_p - tp_cat
        fn_by_class[cat] = n_g - tp_cat

    return _CaseMatchBreakdown(
        tp_by_class=tp_by_class,
        fp_by_class=fp_by_class,
        fn_by_class=fn_by_class,
        ap50_tp_by_class=ap50_tp_by_class,
        ap50_pred_by_class=ap50_pred_by_class,
        ap50_gt_by_class=ap50_gt_by_class,
        matched_ious=matched_ious,
        selector_matches=selector_matches,
    )


def _compute_detection_stats(
    case_pairs: Sequence[tuple[Any, ...]],
) -> tuple[DetectionMetrics, dict[str, float], list[_CaseMatchBreakdown]]:
    tp_tot: dict[str, int] = {cat: 0 for cat in ALL_CATEGORIES}
    fp_tot: dict[str, int] = {cat: 0 for cat in ALL_CATEGORIES}
    fn_tot: dict[str, int] = {cat: 0 for cat in ALL_CATEGORIES}
    ap50_tp: dict[str, int] = {cat: 0 for cat in ALL_CATEGORIES}
    ap50_pred: dict[str, int] = {cat: 0 for cat in ALL_CATEGORIES}
    ap50_gt: dict[str, int] = {cat: 0 for cat in ALL_CATEGORIES}
    all_matched_ious: list[float] = []
    breakdowns: list[_CaseMatchBreakdown] = []

    for entry in case_pairs:
        if len(entry) == 2:
            raw_pred, raw_gt = entry
            html = None
        elif len(entry) == 3:
            raw_pred, raw_gt, html = entry
        else:
            raise ValueError(
                f"Each case_pairs entry must be (pred, gt) or (pred, gt, html), got len={len(entry)}"
            )

        pred_list = _extract_defect_list(raw_pred)
        gt_list = _extract_defect_list(raw_gt)
        bd = _match_single_case(pred_list, gt_list, html=html)
        breakdowns.append(bd)

        for cat, val in bd.tp_by_class.items():
            tp_tot[cat] = tp_tot.get(cat, 0) + val
        for cat, val in bd.fp_by_class.items():
            fp_tot[cat] = fp_tot.get(cat, 0) + val
        for cat, val in bd.fn_by_class.items():
            fn_tot[cat] = fn_tot.get(cat, 0) + val
        for cat, val in bd.ap50_tp_by_class.items():
            ap50_tp[cat] = ap50_tp.get(cat, 0) + val
        for cat, val in bd.ap50_pred_by_class.items():
            ap50_pred[cat] = ap50_pred.get(cat, 0) + val
        for cat, val in bd.ap50_gt_by_class.items():
            ap50_gt[cat] = ap50_gt.get(cat, 0) + val
        all_matched_ious.extend(bd.matched_ious)

    per_class_f1: dict[str, float] = {}
    active_f1_values: list[float] = []
    for cat in ALL_CATEGORIES:
        tp = tp_tot[cat]
        fp = fp_tot[cat]
        fn = fn_tot[cat]
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        per_class_f1[cat] = f1
        if (tp + fp + fn) > 0:
            active_f1_values.append(f1)

    total_tp = sum(tp_tot.values())
    total_fp = sum(fp_tot.values())
    total_fn = sum(fn_tot.values())
    micro_denom = 2 * total_tp + total_fp + total_fn
    f1_micro = (2.0 * total_tp / micro_denom) if micro_denom > 0 else 0.0
    f1_macro = float(np.mean(active_f1_values)) if active_f1_values else 0.0

    # COCO-style AP@0.50 for equal-confidence structured JSON detections:
    # With uniform confidence across detections, precision is constant at TP/N_pred
    # over recall in [0, TP/N_gt], so exact all-point interpolated AP = Precision * Recall.
    per_class_ap_50: dict[str, float] = {}
    gt_present_aps: list[float] = []
    for cat in ALL_CATEGORIES:
        n_gt = ap50_gt[cat]
        n_pred = ap50_pred[cat]
        n_tp = ap50_tp[cat]
        if n_gt > 0 and n_pred > 0 and n_tp > 0:
            precision = n_tp / n_pred
            recall = n_tp / n_gt
            ap = precision * recall
        else:
            ap = 0.0
        per_class_ap_50[cat] = ap
        if n_gt > 0:
            gt_present_aps.append(ap)

    map_50 = float(np.mean(gt_present_aps)) if gt_present_aps else 0.0
    miou = float(np.mean(all_matched_ious)) if all_matched_ious else 0.0

    metrics = DetectionMetrics(
        f1_macro=f1_macro,
        f1_micro=f1_micro,
        per_class_f1=per_class_f1,
        map_50=map_50,
        miou=miou,
    )
    return metrics, per_class_ap_50, breakdowns


def compute_detection_metrics(
    case_pairs: Sequence[tuple[Any, ...]],
) -> DetectionMetrics:
    """Compute ``(f1_macro, f1_micro, per_class_f1, map_50, miou)`` across cases."""
    metrics, _, _ = _compute_detection_stats(case_pairs)
    return metrics


def compute_taste_spearman(
    pred_scores: Sequence[float],
    gt_scores: Sequence[float],
) -> float:
    """Compute Spearman rank correlation safely (returns 0.0 on constant or short inputs)."""
    if len(pred_scores) != len(gt_scores):
        raise ValueError(
            f"pred_scores and gt_scores must have equal length ({len(pred_scores)} != {len(gt_scores)})"
        )
    if len(pred_scores) < 2:
        return 0.0

    pred_arr = np.asarray(pred_scores, dtype=np.float64)
    gt_arr = np.asarray(gt_scores, dtype=np.float64)
    if np.all(pred_arr == pred_arr[0]) or np.all(gt_arr == gt_arr[0]):
        return 0.0

    result = spearmanr(pred_arr, gt_arr)
    rho = float(getattr(result, "statistic", result[0]))
    if not math.isfinite(rho):
        return 0.0
    return float(min(1.0, max(-1.0, rho)))


def _compute_pairwise_taste_accuracy(case_results: Sequence[CaseEvalResult]) -> float:
    groups: dict[str, list[CaseEvalResult]] = defaultdict(list)
    for res in case_results:
        if res.partition == "P4" and res.taste_pair_id:
            groups[res.taste_pair_id].append(res)

    correct = 0
    total = 0
    for items in groups.values():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a = items[i]
                b = items[j]
                if a.taste_gt is None or b.taste_gt is None or a.taste_gt == b.taste_gt:
                    continue
                total += 1
                if a.taste_pred is None or b.taste_pred is None:
                    continue
                if (a.taste_pred - b.taste_pred) * (a.taste_gt - b.taste_gt) > 0.0:
                    correct += 1
    return (correct / total) if total > 0 else 0.0


VerifyFn = Callable[[str, Sequence[CSSPatch], str, Sequence[str] | None], Any]


def evaluate_predictions(
    cases: Sequence[BenchCase],
    responses: Sequence[InferenceResponse],
    mode: AuditMode = "FAST",
    verify_playwright: bool = True,
    pool: BrowserPool | None = None,
    verify_fn: VerifyFn | None = None,
    *,
    model_id: str | None = None,
    runtime_label: str = "evaluated",
    playwright_workers: int = 2,
) -> tuple[EvalSummary, list[CaseEvalResult]]:
    """Score saved or live model responses against PixelCritic-Bench cases."""
    resp_by_id: dict[str, InferenceResponse] = {}
    for resp in responses:
        if resp.case_id in resp_by_id:
            raise ValueError(f"Duplicate InferenceResponse for case_id={resp.case_id!r}")
        resp_by_id[resp.case_id] = resp

    resolved_model_id = model_id
    if resolved_model_id is None:
        resolved_model_id = responses[0].model_id if responses else "unknown"

    partition_counts: dict[str, int] = {"P1": 0, "P2": 0, "P3": 0, "P4": 0}
    parsed_outputs: dict[str, PixelCriticOutput | None] = {}
    case_results: list[CaseEvalResult] = []
    detection_pairs: list[tuple[PixelCriticOutput | None, PixelCriticOutput, str | None]] = []
    detection_case_indices: list[int] = []

    latencies: list[float] = []
    costs: list[float] = []
    valid_json_count = 0

    for idx, case in enumerate(cases):
        if case.case_id not in resp_by_id:
            raise KeyError(f"Missing InferenceResponse for case_id={case.case_id!r}")
        resp = resp_by_id[case.case_id]
        partition_counts[case.partition] = partition_counts.get(case.partition, 0) + 1
        latencies.append(float(resp.latency_ms))
        costs.append(float(resp.cost_usd))

        if resp.error:
            parse_ok = False
            parsed_out = None
            parse_error: str | None = resp.error
            think_leaked = False
            think_over_budget = False
        else:
            parsed = parse_model_output(resp.raw_text, mode=mode)
            parse_ok = parsed.ok
            parsed_out = parsed.output
            parse_error = parsed.error
            think_leaked = parsed.think_leaked
            think_over_budget = parsed.think_over_budget

        if parse_ok:
            valid_json_count += 1
        parsed_outputs[case.case_id] = parsed_out

        clean_hit: bool | None = None
        if case.partition == "P3":
            clean_hit = bool(
                parse_ok
                and parsed_out is not None
                and parsed_out.verdict == "clean"
                and len(parsed_out.defects) == 0
            )

        taste_pred: float | None = None
        taste_gt: float | None = None
        if case.partition in ("P3", "P4"):
            taste_gt = case.gold_taste_score()
            if parse_ok and parsed_out is not None:
                taste_pred = float(parsed_out.scores.composite_taste())

        case_res = CaseEvalResult(
            case_id=case.case_id,
            partition=case.partition,
            viewport=case.viewport,
            parse_ok=parse_ok,
            parse_error=parse_error,
            think_leaked=think_leaked,
            think_over_budget=think_over_budget,
            clean_specificity_hit=clean_hit,
            is_hard_negative=case.is_hard_negative,
            taste_pred=taste_pred,
            taste_gt=taste_gt,
            taste_pair_id=case.taste_pair_id,
            latency_ms=float(resp.latency_ms),
            cost_usd=float(resp.cost_usd),
        )
        case_results.append(case_res)

        if case.partition in ("P1", "P2", "P4"):
            case_html: str | None = None
            if case.html is not None or (case.html_path is not None and case.html_path.is_file()):
                try:
                    case_html = case.load_html()
                except OSError:
                    case_html = None
            detection_pairs.append((parsed_out, case.gt_output, case_html))
            detection_case_indices.append(idx)

    det_metrics, per_class_ap_50, breakdowns = _compute_detection_stats(detection_pairs)
    for case_idx, bd in zip(detection_case_indices, breakdowns):
        cr = case_results[case_idx]
        cr.tp_count = sum(bd.tp_by_class.values())
        cr.fp_count = sum(bd.fp_by_class.values())
        cr.fn_count = sum(bd.fn_by_class.values())
        cr.matched_ious = list(bd.matched_ious)
        cr.selector_matches = bd.selector_matches

    # Closed-loop Playwright verification on faulty P1 + P2 cases.
    faulty_indices = [
        idx
        for idx, case in enumerate(cases)
        if case.partition in ("P1", "P2") and len(case.gt_output.defects) > 0
    ]
    pw_evaluated = 0
    pw_pass_count = 0
    pw_full_count = 0
    pw_cheat_count = 0

    if verify_playwright and faulty_indices:
        needs_live_pool = (
            verify_fn is None
            and pool is None
            and any(
                parsed_outputs[cases[i].case_id] is not None
                and len(parsed_outputs[cases[i].case_id].defects) > 0  # type: ignore[union-attr]
                for i in faulty_indices
            )
        )

        owned_pool: BrowserPool | None = None
        active_pool = pool
        if needs_live_pool:
            from pixelcritic.oracle.browser_pool import BrowserPool as _BrowserPool

            owned_pool = _BrowserPool(
                num_workers=max(1, min(playwright_workers, len(faulty_indices)))
            )
            active_pool = owned_pool

        try:
            live_verify_fn: VerifyFn | None = verify_fn
            if live_verify_fn is None and active_pool is not None:
                from pixelcritic.oracle.verifier import verify_css_patches as _verify_css_patches

                def _bound_verify(
                    html: str,
                    patches: Sequence[CSSPatch],
                    viewport: str,
                    target_categories: Sequence[str] | None,
                ) -> Any:
                    assert active_pool is not None
                    return _verify_css_patches(
                        active_pool,
                        html,
                        patches,
                        viewport=viewport,
                        target_categories=target_categories,
                    )

                live_verify_fn = _bound_verify

            for idx in faulty_indices:
                case = cases[idx]
                cr = case_results[idx]
                parsed_out = parsed_outputs[case.case_id]
                pw_evaluated += 1
                cr.playwright_verified = True

                if parsed_out is None or not parsed_out.defects:
                    cr.playwright_fix_pass = False
                    cr.full_page_fix_pass = False
                    cr.anti_hack_violated = False
                    continue

                assert live_verify_fn is not None
                patches = [d.css_patch for d in parsed_out.defects]
                target_cats = sorted({d.category for d in case.gt_output.defects})
                ver = live_verify_fn(case.load_html(), patches, case.viewport, target_cats)

                anti_hack_passed = bool(ver.anti_hack.passed)
                passed = bool(ver.passed) and anti_hack_passed
                full_fixed = bool(ver.full_page_fixed) and anti_hack_passed
                cheated = not anti_hack_passed

                cr.playwright_fix_pass = passed
                cr.full_page_fix_pass = full_fixed
                cr.anti_hack_violated = cheated
                cr.anti_hack_violations = list(ver.anti_hack.violations)
                cr.verify_ms = float(ver.verify_ms)

                if passed:
                    pw_pass_count += 1
                if full_fixed:
                    pw_full_count += 1
                if cheated:
                    pw_cheat_count += 1
        finally:
            if owned_pool is not None:
                owned_pool.close()

    # Clean-page specificity (P3 overall and P3 hard negatives).
    p3_results = [r for r in case_results if r.partition == "P3"]
    p3_hard_results = [r for r in p3_results if r.is_hard_negative]
    clean_specificity = (
        sum(1 for r in p3_results if r.clean_specificity_hit is True) / len(p3_results)
        if p3_results
        else 0.0
    )
    hard_negative_specificity = (
        sum(1 for r in p3_hard_results if r.clean_specificity_hit is True) / len(p3_hard_results)
        if p3_hard_results
        else 0.0
    )

    # Taste calibration across P4 + P3.
    taste_pred_list: list[float] = []
    taste_gt_list: list[float] = []
    for r in case_results:
        if r.partition in ("P3", "P4") and r.taste_pred is not None and r.taste_gt is not None:
            taste_pred_list.append(r.taste_pred)
            taste_gt_list.append(r.taste_gt)
    taste_rho = compute_taste_spearman(taste_pred_list, taste_gt_list)
    taste_pair_acc = _compute_pairwise_taste_accuracy(case_results)

    n_cases = len(cases)
    valid_json_rate = (valid_json_count / n_cases) if n_cases > 0 else 0.0
    p50_latency_ms = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95_latency_ms = float(np.percentile(latencies, 95)) if latencies else 0.0
    cost_per_1k_usd = ((sum(costs) / n_cases) * 1000.0) if n_cases > 0 else 0.0

    summary = EvalSummary(
        model_id=resolved_model_id,
        runtime_label=runtime_label,
        mode=mode,
        total_cases=n_cases,
        partition_counts=partition_counts,
        valid_json_rate=valid_json_rate,
        defect_f1_macro=det_metrics.f1_macro,
        defect_f1_micro=det_metrics.f1_micro,
        per_class_f1=det_metrics.per_class_f1,
        bbox_map_50=det_metrics.map_50,
        bbox_miou=det_metrics.miou,
        per_class_ap_50=per_class_ap_50,
        clean_specificity=clean_specificity,
        hard_negative_specificity=hard_negative_specificity,
        playwright_fix_pass_at_1=(pw_pass_count / pw_evaluated) if pw_evaluated > 0 else 0.0,
        full_page_fix_at_1=(pw_full_count / pw_evaluated) if pw_evaluated > 0 else 0.0,
        anti_hack_violation_rate=(pw_cheat_count / pw_evaluated) if pw_evaluated > 0 else 0.0,
        playwright_evaluated_cases=pw_evaluated,
        taste_spearman_rho=taste_rho,
        taste_pairwise_accuracy=taste_pair_acc,
        p50_latency_ms=p50_latency_ms,
        p95_latency_ms=p95_latency_ms,
        cost_per_1k_usd=cost_per_1k_usd,
    )
    return summary, case_results


def evaluate_backend(
    cases: Sequence[BenchCase],
    backend: InferenceBackend,
    mode: AuditMode = "FAST",
    verify_playwright: bool = True,
    pool: BrowserPool | None = None,
    save_predictions_path: Path | None = None,
    verify_fn: VerifyFn | None = None,
    playwright_workers: int = 2,
) -> tuple[EvalSummary, list[CaseEvalResult]]:
    """Run an ``InferenceBackend`` across ``cases``, optionally save JSONL, and evaluate."""
    responses: list[InferenceResponse] = []
    for case in cases:
        req = InferenceRequest(
            case_id=case.case_id,
            viewport=case.viewport,
            image_bytes=case.load_image_bytes(),
            dom_json=case.dom_json,
            mode=mode,
        )
        responses.append(backend.predict(req))

    if save_predictions_path is not None:
        save_predictions_jsonl(save_predictions_path, responses)

    return evaluate_predictions(
        cases=cases,
        responses=responses,
        mode=mode,
        verify_playwright=verify_playwright,
        pool=pool,
        verify_fn=verify_fn,
        model_id=backend.model_id,
        runtime_label=backend.runtime_label,
        playwright_workers=playwright_workers,
    )


def _resolve_manifest_path(raw_path: str | None, root_dir: Path) -> Path | None:
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (root_dir / candidate).resolve()


def _verify_sha256(path: Path, expected_hex: str, label: str) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest.lower() != expected_hex.lower():
        raise ValueError(
            f"SHA-256 mismatch for {label} ({path.name}): expected {expected_hex}, got {digest}"
        )


def load_bench_manifest(
    manifest_path: str | Path,
    verify_hashes: bool = False,
) -> list[BenchCase]:
    """Load ``PixelCritic-Bench`` cases from a portable JSON manifest."""
    mpath = Path(manifest_path).resolve()
    base_dir = mpath.parent
    raw = json.loads(mpath.read_text(encoding="utf-8"))

    if isinstance(raw, list):
        entries = raw
        artifacts_root = base_dir
    elif isinstance(raw, dict) and isinstance(raw.get("cases"), list):
        entries = raw["cases"]
        raw_root = raw.get("artifacts_root")
        if isinstance(raw_root, str) and raw_root.strip():
            root_candidate = Path(raw_root)
            artifacts_root = (
                root_candidate if root_candidate.is_absolute() else (base_dir / root_candidate).resolve()
            )
        else:
            artifacts_root = base_dir
    else:
        raise ValueError(f"Unsupported benchmark manifest structure in {mpath}")

    cases: list[BenchCase] = []
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError(f"Each manifest entry must be a JSON object, got {type(item).__name__}")

        html_path = _resolve_manifest_path(item.get("html_path"), artifacts_root)
        image_path = _resolve_manifest_path(item.get("image_path"), artifacts_root)
        dom_path = _resolve_manifest_path(item.get("dom_path"), artifacts_root)

        if verify_hashes:
            if item.get("html_sha256") and html_path is not None:
                _verify_sha256(html_path, str(item["html_sha256"]), f"{item['case_id']} html")
            if item.get("image_sha256") and image_path is not None:
                _verify_sha256(image_path, str(item["image_sha256"]), f"{item['case_id']} image")
            if item.get("dom_sha256") and dom_path is not None:
                _verify_sha256(dom_path, str(item["dom_sha256"]), f"{item['case_id']} dom")

        dom_json: str | None = None
        if "dom_json" in item and item["dom_json"] is not None:
            raw_dom = item["dom_json"]
            if isinstance(raw_dom, str):
                dom_json = raw_dom
            else:
                dom_json = json.dumps(raw_dom, separators=(",", ":"), ensure_ascii=False)
        elif dom_path is not None and dom_path.is_file():
            dom_json = dom_path.read_text(encoding="utf-8")

        gt_output = PixelCriticOutput.model_validate(item["gt_output"])
        taste_target = item.get("taste_rank_target")
        cases.append(
            BenchCase(
                case_id=str(item["case_id"]),
                partition=item["partition"],
                family_id=str(item["family_id"]),
                viewport=item["viewport"],
                html_path=html_path,
                image_path=image_path,
                dom_json=dom_json,
                gt_output=gt_output,
                html=item.get("html"),
                is_hard_negative=bool(item.get("is_hard_negative", False)),
                taste_pair_id=item.get("taste_pair_id"),
                taste_rank_target=None if taste_target is None else float(taste_target),
            )
        )
    return cases


def render_leaderboard_markdown(summaries: Sequence[EvalSummary]) -> str:
    """Render a clean Markdown leaderboard table matching the PixelCritic-Bench spec."""
    header = (
        "| Model | Params / Runtime | Defect F1 | BBox mAP@0.5 | Clean Specificity | "
        "Playwright Fix Pass@1 | Taste Spearman rho | p95 Latency | $ / 1k Audits |"
    )
    divider = "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [header, divider]

    for s in summaries:
        pw_cell = (
            f"{s.playwright_fix_pass_at_1 * 100.0:.1f}%"
            if s.playwright_evaluated_cases > 0
            else "N/A"
        )
        rows.append(
            f"| `{s.model_id}` | {s.runtime_label} | {s.defect_f1_macro:.3f} | "
            f"{s.bbox_map_50:.3f} | {s.clean_specificity * 100.0:.1f}% | {pw_cell} | "
            f"{s.taste_spearman_rho:.3f} | {s.p95_latency_ms:,.0f} ms | "
            f"${s.cost_per_1k_usd:.2f} |"
        )
    return "\n".join(rows) + "\n"


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pixelcritic.bench.evaluate",
        description="Evaluate saved PixelCritic predictions against a PixelCritic-Bench manifest.",
    )
    parser.add_argument("--manifest", required=True, type=Path, help="Path to bench manifest.json")
    parser.add_argument(
        "--predictions",
        required=True,
        type=Path,
        help="Path to predictions JSONL file",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output path for JSON EvalSummary")
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional output path for Markdown leaderboard table",
    )
    parser.add_argument(
        "--cases-out",
        type=Path,
        default=None,
        help="Optional output path for per-case JSONL breakdown",
    )
    parser.add_argument(
        "--mode",
        choices=("FAST", "GROUNDED"),
        default="FAST",
        help="Evaluation output parsing mode (default: FAST)",
    )
    parser.add_argument("--model-id", default=None, help="Override model ID label")
    parser.add_argument(
        "--runtime-label",
        default="replay-jsonl",
        help="Runtime label shown in leaderboard table",
    )
    parser.add_argument(
        "--no-playwright",
        action="store_true",
        help="Skip live Playwright CSS patch verification (offline metrics only)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of persistent Chromium workers for live patch verification",
    )
    parser.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Verify SHA-256 digests recorded in manifest.json before scoring",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for offline or live-Playwright benchmark evaluation."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    cases = load_bench_manifest(args.manifest, verify_hashes=args.verify_hashes)
    backend = ReplayJSONLBackend(
        predictions_path=args.predictions,
        model_id=args.model_id,
        runtime_label=args.runtime_label,
    )
    summary, per_case = evaluate_backend(
        cases=cases,
        backend=backend,
        mode=args.mode,
        verify_playwright=not args.no_playwright,
        playwright_workers=args.workers,
    )

    summary_json = json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n"
    leaderboard_md = render_leaderboard_markdown([summary])

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(summary_json, encoding="utf-8")
    else:
        sys.stdout.write(leaderboard_md + "\n" + summary_json)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(leaderboard_md, encoding="utf-8")

    if args.cases_out is not None:
        args.cases_out.parent.mkdir(parents=True, exist_ok=True)
        with args.cases_out.open("w", encoding="utf-8") as fh:
            for item in per_case:
                fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    return 0


__all__ = [
    "BenchCase",
    "CaseEvalResult",
    "DETECTION_IOU_THRESHOLD",
    "DetectionMetrics",
    "EvalSummary",
    "LOCALIZATION_MAP_IOU_THRESHOLD",
    "PartitionKind",
    "compute_detection_metrics",
    "compute_iou",
    "compute_taste_spearman",
    "evaluate_backend",
    "evaluate_predictions",
    "hungarian_match_boxes",
    "load_bench_manifest",
    "main",
    "render_leaderboard_markdown",
]

if __name__ == "__main__":
    raise SystemExit(main())
