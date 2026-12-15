#!/usr/bin/env python3
# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Blind 500-case deterministic oracle + rule-repair attribution ablation on PixelCritic-Bench v1.0.

Measures how much of PixelCritic v1.0's benchmark score is achievable by the deterministic
Playwright engine alone (``detect_defects`` + ``synthesize_wild_fix_patches``) with ZERO VLM
weights, ZERO LLM calls, and ZERO access to ground-truth labels or ``manifest.json`` answers.

Protocol:
1. Loads ONLY ``(case_id, viewport, html)`` into a stripped blind input struct for inference.
2. Warms up a 4-worker local CPU Chromium ``BrowserPool`` (1 desktop + 1 mobile).
3. Runs an uncontended single-request (``concurrency=1``) warm latency probe across the exact
   20 viewport-balanced probe indices (12 desktop, 8 mobile) used by ``eval_openai_bench.py``.
4. Fans out the remaining 480 cases across the 4-worker ``BrowserPool``, running single-pass
   blind ``detect_defects()`` + ``synthesize_wild_fix_patches()`` (no verification retries) and
   formatting a strict ``PixelCriticOutput`` JSON payload.
5. Saves predictions to JSONL and scores them with the locked
   ``pixelcritic.bench.evaluate.evaluate_predictions(..., verify_playwright=True)`` harness.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import platform
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from playwright.sync_api import Page

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pixelcritic.bench.evaluate import (
    BenchCase,
    CaseEvalResult,
    EvalSummary,
    compute_taste_spearman,
    evaluate_predictions,
    load_bench_manifest,
)
from pixelcritic.data_factory.mutators import synthesize_wild_fix_patches
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import DetectedDefect, PageSnapshot, detect_defects
from pixelcritic.runtime.backends import (
    InferenceResponse,
    save_predictions_jsonl,
)
from pixelcritic.schema import (
    MAX_DEFECTS,
    MAX_EXPLANATION_CHARS,
    AuditScores,
    CSSPatch,
    DefectItem,
    PixelCriticOutput,
    ViewportKind,
)

ScoreMode = Literal["oracle_rule", "constant_neutral"]

MODEL_ID_BY_SCORE_MODE: dict[ScoreMode, str] = {
    "oracle_rule": "Deterministic Oracle + Rule Repair (v1.0, oracle_rule scores)",
    "constant_neutral": "Deterministic Oracle + Rule Repair (v1.0, constant 8.0 scores)",
}

RUNTIME_LABEL = "Deterministic CPU Chromium (0 MB weights, Playwright oracle + mutators.py)"


@dataclass(frozen=True)
class _BlindCaseInput:
    """Strictly stripped input visible to the deterministic engine (zero GT fields)."""

    case_id: str
    viewport: ViewportKind
    html: str


@dataclass(frozen=True)
class _CaseTiming:
    """Per-case phase latency breakdown in milliseconds."""

    case_id: str
    viewport: ViewportKind
    verdict: str
    defect_count: int
    load_ms: float
    detect_ms: float
    synth_ms: float
    format_ms: float
    audit_only_ms: float
    total_wall_ms: float


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy.percentile defaults."""
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def select_probe_indices(items: Sequence[_BlindCaseInput], probe_n: int) -> list[int]:
    """Deterministically pick viewport-balanced indices (12 desktop / 8 mobile for n=20)."""
    total = len(items)
    if total == 0 or probe_n <= 0:
        return []
    n = min(int(probe_n), total)
    desktop_idxs = [i for i, item in enumerate(items) if item.viewport == "desktop"]
    mobile_idxs = [i for i, item in enumerate(items) if item.viewport == "mobile"]

    def _even_pick(idxs: Sequence[int], k: int) -> list[int]:
        if k <= 0 or not idxs:
            return []
        if k >= len(idxs):
            return list(idxs)
        step = len(idxs) / k
        return [idxs[int(i * step)] for i in range(k)]

    if desktop_idxs and mobile_idxs:
        k_desktop = round(n * len(desktop_idxs) / total)
        k_desktop = max(1, min(len(desktop_idxs), k_desktop))
        k_mobile = min(len(mobile_idxs), n - k_desktop)
        picked = _even_pick(desktop_idxs, k_desktop) + _even_pick(mobile_idxs, k_mobile)
        if len(picked) < n:
            picked_set = set(picked)
            for idx in range(total):
                if idx not in picked_set:
                    picked.append(idx)
                    picked_set.add(idx)
                    if len(picked) >= n:
                        break
        return sorted(picked[:n])

    return sorted(_even_pick(desktop_idxs or mobile_idxs or list(range(total)), n))


def _clamp_score(val: float) -> float:
    return round(max(0.0, min(10.0, float(val))), 1)


def _match_patch_for_defect(
    defect: DetectedDefect,
    patches: Sequence[CSSPatch],
    used_indices: set[int],
) -> CSSPatch | None:
    """Match a detected defect to its synthesized CSSPatch (identical to runtime/loop.py)."""
    if not patches:
        return None
    for idx, patch in enumerate(patches):
        if patch.selector == defect.selector and idx not in used_indices:
            used_indices.add(idx)
            return patch
    for patch in patches:
        if patch.selector == defect.selector:
            return patch
    for idx, patch in enumerate(patches):
        if idx not in used_indices and (
            defect.selector.startswith(patch.selector) or patch.selector.startswith(defect.selector)
        ):
            used_indices.add(idx)
            return patch
    for idx, patch in enumerate(patches):
        if idx not in used_indices:
            used_indices.add(idx)
            return patch
    return patches[0]


def _build_scores(snap: PageSnapshot, score_mode: ScoreMode) -> AuditScores:
    """Construct AuditScores transparently according to ``score_mode``.

    - ``oracle_rule``: Uses the deterministic penalty formula already implemented in
      ``pixelcritic.oracle.detector._compute_scores`` (clean 0-defect pages receive constant
      ``9.3 / 9.5 / 9.5`` -> ``composite_taste = 9.40``; faulty pages subtract per-category
      rule penalties).
    - ``constant_neutral``: Assigns constant ``8.0 / 8.0 / 8.0`` (``composite_taste = 8.0``)
      across every page. Note: ``8.0`` is the neutral constant >= ``7.5`` required by
      ``PixelCriticOutput.infer_verdict`` so 0-defect pages remain valid ``"clean"`` verdicts
      while carrying zero taste discrimination (Pairwise = 0.0%, Spearman rho = 0.000).
    """
    if score_mode == "constant_neutral":
        return AuditScores(visual_craft=8.0, usability_a11y=8.0, anti_slop=8.0)
    return AuditScores(
        visual_craft=_clamp_score(snap.scores.get("visual_craft", 9.3)),
        usability_a11y=_clamp_score(snap.scores.get("usability_a11y", 9.5)),
        anti_slop=_clamp_score(snap.scores.get("anti_slop", 9.5)),
    )


def _format_blind_oracle_output(
    page: Page,
    viewport: ViewportKind,
    snap: PageSnapshot,
    score_mode: ScoreMode,
) -> tuple[PixelCriticOutput, float, float]:
    """Synthesize deterministic CSS patches and serialize a strict PixelCriticOutput."""
    scores = _build_scores(snap, score_mode)
    if not snap.defects:
        t_fmt = time.perf_counter()
        out = PixelCriticOutput.from_unsorted(scores=scores, defects=[])
        fmt_ms = (time.perf_counter() - t_fmt) * 1000.0
        return out, 0.0, fmt_ms

    top_defects = snap.defects[:MAX_DEFECTS]
    t_synth = time.perf_counter()
    synthesized = synthesize_wild_fix_patches(page, viewport, top_defects)
    synth_ms = (time.perf_counter() - t_synth) * 1000.0

    t_fmt = time.perf_counter()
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

    out = PixelCriticOutput.from_unsorted(scores=scores, defects=items)
    fmt_ms = (time.perf_counter() - t_fmt) * 1000.0
    return out, synth_ms, fmt_ms


def _run_blind_case_on_page(
    pool: BrowserPool,
    page: Page,
    item: _BlindCaseInput,
    *,
    score_mode: ScoreMode,
    model_id: str,
    wait_ms: int,
) -> tuple[InferenceResponse, _CaseTiming]:
    """Run one 100% blind deterministic audit + patch synthesis on a warm Playwright page."""
    t_total_0 = time.perf_counter()
    try:
        t_load_0 = time.perf_counter()
        pool.load_html(page, item.html, wait_ms=wait_ms)
        load_ms = (time.perf_counter() - t_load_0) * 1000.0

        t_det_0 = time.perf_counter()
        snap = detect_defects(page, viewport=item.viewport)
        detect_ms = (time.perf_counter() - t_det_0) * 1000.0

        output, synth_ms, fmt_ms = _format_blind_oracle_output(
            page,
            item.viewport,
            snap,
            score_mode=score_mode,
        )
        raw_text = output.model_dump_json()
        total_wall_ms = (time.perf_counter() - t_total_0) * 1000.0
        audit_only_ms = detect_ms + synth_ms + fmt_ms

        resp = InferenceResponse(
            case_id=item.case_id,
            raw_text=raw_text,
            latency_ms=round(total_wall_ms, 3),
            cost_usd=0.0,
            model_id=model_id,
            error=None,
        )
        timing = _CaseTiming(
            case_id=item.case_id,
            viewport=item.viewport,
            verdict=output.verdict,
            defect_count=len(output.defects),
            load_ms=round(load_ms, 3),
            detect_ms=round(detect_ms, 3),
            synth_ms=round(synth_ms, 3),
            format_ms=round(fmt_ms, 3),
            audit_only_ms=round(audit_only_ms, 3),
            total_wall_ms=round(total_wall_ms, 3),
        )
        return resp, timing
    except Exception as exc:  # noqa: BLE001
        total_wall_ms = (time.perf_counter() - t_total_0) * 1000.0
        resp = InferenceResponse(
            case_id=item.case_id,
            raw_text="",
            latency_ms=round(total_wall_ms, 3),
            cost_usd=0.0,
            model_id=model_id,
            error=f"{type(exc).__name__}: {exc}",
        )
        timing = _CaseTiming(
            case_id=item.case_id,
            viewport=item.viewport,
            verdict="error",
            defect_count=0,
            load_ms=0.0,
            detect_ms=0.0,
            synth_ms=0.0,
            format_ms=0.0,
            audit_only_ms=0.0,
            total_wall_ms=round(total_wall_ms, 3),
        )
        return resp, timing


def _summarize_latencies(timings: Sequence[_CaseTiming]) -> dict[str, Any]:
    total_vals = [t.total_wall_ms for t in timings]
    audit_vals = [t.audit_only_ms for t in timings]
    load_vals = [t.load_ms for t in timings]
    det_vals = [t.detect_ms for t in timings]
    synth_vals = [t.synth_ms for t in timings]
    clean_total = [t.total_wall_ms for t in timings if t.verdict == "clean"]
    faulty_total = [t.total_wall_ms for t in timings if t.verdict != "clean"]
    clean_audit = [t.audit_only_ms for t in timings if t.verdict == "clean"]
    faulty_audit = [t.audit_only_ms for t in timings if t.verdict != "clean"]

    def _stats(vals: Sequence[float]) -> dict[str, float]:
        if not vals:
            return {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
        return {
            "n": len(vals),
            "p50_ms": round(percentile(vals, 50), 2),
            "p95_ms": round(percentile(vals, 95), 2),
            "mean_ms": round(sum(vals) / len(vals), 2),
            "max_ms": round(max(vals), 2),
        }

    return {
        "total_wall": _stats(total_vals),
        "audit_only": _stats(audit_vals),
        "load_html": _stats(load_vals),
        "detect_defects": _stats(det_vals),
        "synthesize_patches": _stats(synth_vals),
        "clean_total_wall": _stats(clean_total),
        "faulty_total_wall": _stats(faulty_total),
        "clean_audit_only": _stats(clean_audit),
        "faulty_audit_only": _stats(faulty_audit),
    }


def compute_partition_and_taste_breakdowns(
    cases: Sequence[BenchCase],
    responses: Sequence[InferenceResponse],
    per_case: Sequence[CaseEvalResult],
    source_types_by_id: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute exact P1/P2/P3/P4 partition metrics and granular taste correlations."""
    resp_map = {r.case_id: r for r in responses}
    case_map = {c.case_id: c for c in cases}
    pc_map = {r.case_id: r for r in per_case}

    partitions: dict[str, Any] = {}
    for part in ("P1", "P2", "P4"):
        sub_cases = [c for c in cases if c.partition == part]
        if not sub_cases:
            continue
        sub_resps = [resp_map[c.case_id] for c in sub_cases]
        sub_sum, _ = evaluate_predictions(
            sub_cases,
            sub_resps,
            mode="FAST",
            verify_playwright=False,
        )
        # Also compute GT-present-only macro F1 (excludes classes with 0 GT in this partition)
        gt_cats_present = {
            d.category for c in sub_cases for d in c.gt_output.defects
        }
        gt_present_f1s = [sub_sum.per_class_f1[cat] for cat in sorted(gt_cats_present)]
        gt_present_macro_f1 = (
            sum(gt_present_f1s) / len(gt_present_f1s) if gt_present_f1s else 0.0
        )

        # Playwright fix stats from the already-scored per_case results
        pw_rows = [pc_map[c.case_id] for c in sub_cases if pc_map[c.case_id].playwright_verified]
        pw_n = len(pw_rows)
        pw_pass = sum(1 for r in pw_rows if r.playwright_fix_pass is True)
        pw_full = sum(1 for r in pw_rows if r.full_page_fix_pass is True)
        pw_hack = sum(1 for r in pw_rows if r.anti_hack_violated is True)

        partitions[part] = {
            "count": len(sub_cases),
            "valid_json_rate": sub_sum.valid_json_rate,
            "defect_f1_macro": sub_sum.defect_f1_macro,
            "defect_f1_macro_gt_classes_only": gt_present_macro_f1,
            "defect_f1_micro": sub_sum.defect_f1_micro,
            "bbox_map_50": sub_sum.bbox_map_50,
            "bbox_miou": sub_sum.bbox_miou,
            "playwright_evaluated": pw_n,
            "playwright_fix_pass_at_1": (pw_pass / pw_n) if pw_n > 0 else None,
            "full_page_fix_at_1": (pw_full / pw_n) if pw_n > 0 else None,
            "anti_hack_violation_rate": (pw_hack / pw_n) if pw_n > 0 else None,
        }

    # P2 sub-split by wild_oss vs wild_external if available
    if source_types_by_id:
        for stype in ("wild_oss", "wild_external"):
            sub_cases = [
                c
                for c in cases
                if c.partition == "P2" and source_types_by_id.get(c.case_id) == stype
            ]
            if not sub_cases:
                continue
            sub_resps = [resp_map[c.case_id] for c in sub_cases]
            sub_sum, _ = evaluate_predictions(
                sub_cases,
                sub_resps,
                mode="FAST",
                verify_playwright=False,
            )
            pw_rows = [pc_map[c.case_id] for c in sub_cases if pc_map[c.case_id].playwright_verified]
            pw_n = len(pw_rows)
            partitions[f"P2_{stype}"] = {
                "count": len(sub_cases),
                "defect_f1_macro": sub_sum.defect_f1_macro,
                "defect_f1_micro": sub_sum.defect_f1_micro,
                "bbox_map_50": sub_sum.bbox_map_50,
                "playwright_evaluated": pw_n,
                "playwright_fix_pass_at_1": (
                    sum(1 for r in pw_rows if r.playwright_fix_pass is True) / pw_n
                    if pw_n > 0
                    else None
                ),
                "full_page_fix_at_1": (
                    sum(1 for r in pw_rows if r.full_page_fix_pass is True) / pw_n
                    if pw_n > 0
                    else None
                ),
                "anti_hack_violation_rate": (
                    sum(1 for r in pw_rows if r.anti_hack_violated is True) / pw_n
                    if pw_n > 0
                    else None
                ),
            }

    # P3 breakdown
    p3_rows = [r for r in per_case if r.partition == "P3"]
    p3_std = [r for r in p3_rows if not r.is_hard_negative]
    p3_hard = [r for r in p3_rows if r.is_hard_negative]
    partitions["P3"] = {
        "count": len(p3_rows),
        "clean_specificity": (
            sum(1 for r in p3_rows if r.clean_specificity_hit is True) / len(p3_rows)
            if p3_rows
            else 0.0
        ),
        "standard_clean_specificity": (
            sum(1 for r in p3_std if r.clean_specificity_hit is True) / len(p3_std)
            if p3_std
            else 0.0
        ),
        "hard_negative_specificity": (
            sum(1 for r in p3_hard if r.clean_specificity_hit is True) / len(p3_hard)
            if p3_hard
            else 0.0
        ),
    }

    # Granular taste attribution across P3 and P4
    p3_t = [r for r in per_case if r.partition == "P3" and r.taste_pred is not None and r.taste_gt is not None]
    p4_t = [r for r in per_case if r.partition == "P4" and r.taste_pred is not None and r.taste_gt is not None]
    p4_clean = [r for r in p4_t if len(case_map[r.case_id].gt_output.defects) == 0]
    p4_deg = [r for r in p4_t if len(case_map[r.case_id].gt_output.defects) > 0]
    p3_p4_t = p3_t + p4_t

    def _rho(rows: Sequence[CaseEvalResult]) -> float:
        return compute_taste_spearman(
            [float(r.taste_pred) for r in rows if r.taste_pred is not None],
            [float(r.taste_gt) for r in rows if r.taste_gt is not None],
        )

    taste_breakdown = {
        "p3_p4_combined_n": len(p3_p4_t),
        "p3_p4_spearman_rho": _rho(p3_p4_t),
        "p4_only_n": len(p4_t),
        "p4_only_spearman_rho": _rho(p4_t),
        "p3_clean_only_n": len(p3_t),
        "p3_clean_only_spearman_rho": _rho(p3_t),
        "p3_unique_predicted_taste_scores": len({r.taste_pred for r in p3_t}),
        "p4_clean_anchors_n": len(p4_clean),
        "p4_clean_anchors_spearman_rho": _rho(p4_clean),
        "p4_degraded_twins_n": len(p4_deg),
        "p4_degraded_twins_spearman_rho": _rho(p4_deg),
    }

    return {
        "partitions": partitions,
        "taste_breakdown": taste_breakdown,
    }


def _build_neutral_score_control(
    cases: Sequence[BenchCase],
    responses: Sequence[InferenceResponse],
    neutral_val: float = 8.0,
) -> dict[str, Any]:
    """Re-score identical deterministic defect detections with constant neutral taste scores."""
    rewritten: list[InferenceResponse] = []
    for resp in responses:
        if resp.error or not resp.raw_text:
            rewritten.append(resp)
            continue
        obj = json.loads(resp.raw_text)
        defects = [DefectItem.model_validate(d) for d in obj.get("defects", [])]
        neutral_scores = AuditScores(
            visual_craft=neutral_val,
            usability_a11y=neutral_val,
            anti_slop=neutral_val,
        )
        out = PixelCriticOutput.from_unsorted(scores=neutral_scores, defects=defects)
        rewritten.append(
            InferenceResponse(
                case_id=resp.case_id,
                raw_text=out.model_dump_json(),
                latency_ms=resp.latency_ms,
                cost_usd=0.0,
                model_id=f"{resp.model_id} [constant_{neutral_val}]",
                error=None,
            )
        )

    neutral_sum, neutral_pc = evaluate_predictions(
        cases,
        rewritten,
        mode="FAST",
        verify_playwright=False,
    )
    breakdown = compute_partition_and_taste_breakdowns(cases, rewritten, neutral_pc)
    return {
        "neutral_score_value": neutral_val,
        "note": (
            f"All three AuditScores fixed to {neutral_val:.1f} on every page. "
            "Value >= 7.5 preserves valid schema verdict='clean' on 0-defect pages "
            "(whereas fixing to 5.0 forces verdict='needs_polish' via schema invariant, "
            "collapsing clean_specificity to 0.0% without changing defect detections)."
        ),
        "clean_specificity": neutral_sum.clean_specificity,
        "hard_negative_specificity": neutral_sum.hard_negative_specificity,
        "taste_pairwise_accuracy": neutral_sum.taste_pairwise_accuracy,
        "taste_spearman_rho": neutral_sum.taste_spearman_rho,
        "taste_breakdown": breakdown["taste_breakdown"],
    }


def _collect_failure_diagnostics(
    cases: Sequence[BenchCase],
    per_case: Sequence[CaseEvalResult],
    source_types_by_id: dict[str, str],
) -> dict[str, Any]:
    """Summarize exact failure modes across Playwright verification and detection."""
    case_map = {c.case_id: c for c in cases}
    fix_fail_cases: list[dict[str, Any]] = []
    partial_only_cases: list[dict[str, Any]] = []
    anti_hack_cases: list[dict[str, Any]] = []
    clean_fp_cases: list[str] = []
    fn_by_partition: Counter[str] = Counter()
    fp_by_partition: Counter[str] = Counter()

    for res in per_case:
        case = case_map[res.case_id]
        if res.fn_count > 0:
            fn_by_partition[res.partition] += res.fn_count
        if res.fp_count > 0:
            fp_by_partition[res.partition] += res.fp_count
        if res.partition == "P3" and res.clean_specificity_hit is False:
            clean_fp_cases.append(res.case_id)
        if res.playwright_verified:
            gt_cats = sorted({d.category for d in case.gt_output.defects})
            info = {
                "case_id": res.case_id,
                "partition": res.partition,
                "source_type": source_types_by_id.get(res.case_id, "unknown"),
                "viewport": res.viewport,
                "gt_categories": gt_cats,
                "anti_hack_violated": res.anti_hack_violated,
                "anti_hack_violations": res.anti_hack_violations,
            }
            if res.playwright_fix_pass is False:
                fix_fail_cases.append(info)
            elif res.full_page_fix_pass is False:
                partial_only_cases.append(info)
            if res.anti_hack_violated:
                anti_hack_cases.append(info)

    fail_cat_counts = Counter(
        cat for item in fix_fail_cases for cat in item["gt_categories"]
    )
    partial_cat_counts = Counter(
        cat for item in partial_only_cases for cat in item["gt_categories"]
    )

    return {
        "fix_pass_failures_count": len(fix_fail_cases),
        "partial_only_not_full_count": len(partial_only_cases),
        "anti_hack_violations_count": len(anti_hack_cases),
        "clean_fp_count": len(clean_fp_cases),
        "clean_fp_case_ids": clean_fp_cases,
        "fn_count_by_partition": dict(fn_by_partition),
        "fp_count_by_partition": dict(fp_by_partition),
        "fix_pass_failure_categories": dict(fail_cat_counts.most_common()),
        "partial_only_categories": dict(partial_cat_counts.most_common()),
        "fix_pass_failures_sample": fix_fail_cases[:25],
        "partial_only_sample": partial_only_cases[:25],
        "anti_hack_cases": anti_hack_cases[:25],
    }


def run_deterministic_ablation(
    *,
    manifest_path: Path,
    out_json: Path,
    out_preds: Path,
    score_mode: ScoreMode = "oracle_rule",
    workers: int = 4,
    latency_probe_n: int = 20,
    wait_ms: int = 20,
    verify_hashes: bool = True,
    limit: int = 0,
    progress_every: int = 50,
) -> dict[str, Any]:
    """Execute the full blind deterministic ablation and live Playwright evaluation."""
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_types_by_id: dict[str, str] = {
        str(entry["case_id"]): str(entry.get("source_type", "unknown"))
        for entry in raw_manifest.get("cases", [])
    }

    cases = load_bench_manifest(manifest_path, verify_hashes=verify_hashes)
    if limit > 0:
        cases = cases[:limit]

    # Strip all ground-truth metadata BEFORE creating inference inputs.
    blind_inputs: list[_BlindCaseInput] = [
        _BlindCaseInput(
            case_id=c.case_id,
            viewport=c.viewport,
            html=c.load_html(),
        )
        for c in cases
    ]

    model_id = MODEL_ID_BY_SCORE_MODE[score_mode]
    responses_by_idx: dict[int, InferenceResponse] = {}
    timings_by_idx: dict[int, _CaseTiming] = {}

    t_overall_0 = time.perf_counter()
    with BrowserPool(num_workers=max(1, workers), timeout_ms=10000) as pool:
        # 1. Warmup (1 desktop + 1 mobile)
        warm_idxs: list[int] = []
        for vp in ("desktop", "mobile"):
            for idx, item in enumerate(blind_inputs):
                if item.viewport == vp:
                    warm_idxs.append(idx)
                    break
        for widx in warm_idxs:
            item = blind_inputs[widx]
            wresp, wtime = pool.run(
                lambda page, _it=item: _run_blind_case_on_page(
                    pool,
                    page,
                    _it,
                    score_mode=score_mode,
                    model_id=model_id,
                    wait_ms=wait_ms,
                ),
                viewport=item.viewport,
            )
            print(
                f"[det_ablation] warmup {item.case_id} ({item.viewport}): "
                f"total={wtime.total_wall_ms:.1f}ms audit={wtime.audit_only_ms:.1f}ms "
                f"defects={wtime.defect_count} err={wresp.error}",
                flush=True,
            )

        # 2. Honest uncontended single-request latency probe (concurrency=1)
        probe_idxs = select_probe_indices(blind_inputs, latency_probe_n)
        probe_set = set(probe_idxs)
        probe_timings: list[_CaseTiming] = []
        t_probe_0 = time.perf_counter()
        for pos, idx in enumerate(probe_idxs, start=1):
            item = blind_inputs[idx]
            resp, timing = pool.run(
                lambda page, _it=item: _run_blind_case_on_page(
                    pool,
                    page,
                    _it,
                    score_mode=score_mode,
                    model_id=model_id,
                    wait_ms=wait_ms,
                ),
                viewport=item.viewport,
            )
            responses_by_idx[idx] = resp
            timings_by_idx[idx] = timing
            probe_timings.append(timing)
            if pos % 5 == 0 or pos == len(probe_idxs):
                p50 = percentile([t.total_wall_ms for t in probe_timings], 50)
                p95 = percentile([t.total_wall_ms for t in probe_timings], 95)
                print(
                    f"[det_ablation] probe {pos}/{len(probe_idxs)} "
                    f"last={timing.total_wall_ms:.1f}ms (audit={timing.audit_only_ms:.1f}ms) "
                    f"p50={p50:.1f}ms p95={p95:.1f}ms",
                    flush=True,
                )
        probe_wall_s = time.perf_counter() - t_probe_0

        # 3. Remaining cases fanned out across the 4-worker BrowserPool
        rem_idxs = [idx for idx in range(len(blind_inputs)) if idx not in probe_set]
        t_rem_0 = time.perf_counter()
        done = len(probe_idxs)
        total = len(blind_inputs)

        future_to_idx: dict[concurrent.futures.Future[tuple[InferenceResponse, _CaseTiming]], int] = {}
        for idx in rem_idxs:
            item = blind_inputs[idx]
            fut = pool.submit(
                lambda page, _it=item: _run_blind_case_on_page(
                    pool,
                    page,
                    _it,
                    score_mode=score_mode,
                    model_id=model_id,
                    wait_ms=wait_ms,
                ),
                viewport=item.viewport,
            )
            future_to_idx[fut] = idx

        for fut in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[fut]
            resp, timing = fut.result()
            responses_by_idx[idx] = resp
            timings_by_idx[idx] = timing
            done += 1
            if done % progress_every == 0 or done == total:
                elapsed = max(1e-6, time.perf_counter() - t_rem_0)
                rate = (done - len(probe_idxs)) / elapsed
                print(
                    f"[det_ablation] infer {done}/{total} ({rate:.2f} pages/s) "
                    f"last={timing.total_wall_ms:.1f}ms err={resp.error}",
                    flush=True,
                )
        rem_wall_s = time.perf_counter() - t_rem_0

        ordered_responses = [responses_by_idx[i] for i in range(len(blind_inputs))]
        ordered_timings = [timings_by_idx[i] for i in range(len(blind_inputs))]

        # Save blind predictions JSONL before evaluation
        save_predictions_jsonl(out_preds, ordered_responses)
        print(f"[det_ablation] saved predictions -> {out_preds}", flush=True)

        # 4. Score using the EXACT locked evaluate_predictions(..., verify_playwright=True)
        print(
            "[det_ablation] scoring with locked pixelcritic.bench.evaluate.evaluate_predictions "
            "(verify_playwright=True)...",
            flush=True,
        )
        t_eval_0 = time.perf_counter()
        summary, per_case = evaluate_predictions(
            cases=cases,
            responses=ordered_responses,
            mode="FAST",
            verify_playwright=True,
            pool=pool,
            model_id=model_id,
            runtime_label=RUNTIME_LABEL,
        )
        eval_wall_s = time.perf_counter() - t_eval_0
        print(
            f"[det_ablation] evaluation finished in {eval_wall_s:.1f}s | "
            f"Fix@1={summary.playwright_fix_pass_at_1 * 100:.2f}% "
            f"Full@1={summary.full_page_fix_at_1 * 100:.2f}% "
            f"MacroF1={summary.defect_f1_macro:.4f} "
            f"MicroF1={summary.defect_f1_micro:.4f} "
            f"CleanSpec={summary.clean_specificity * 100:.1f}%",
            flush=True,
        )

    total_wall_s = time.perf_counter() - t_overall_0
    part_and_taste = compute_partition_and_taste_breakdowns(
        cases,
        ordered_responses,
        per_case,
        source_types_by_id=source_types_by_id,
    )
    neutral_control = _build_neutral_score_control(cases, ordered_responses, neutral_val=8.0)
    diagnostics = _collect_failure_diagnostics(cases, per_case, source_types_by_id)

    latency_telemetry: dict[str, Any] = {
        "hardware": f"Local CPU Chromium ({platform.machine()}, headless Playwright, {workers} workers)",
        "wait_ms": wait_ms,
        "concurrency_for_bulk": workers,
        "probe_n": len(probe_timings),
        "probe_wall_s": round(probe_wall_s, 3),
        "rem_wall_s": round(rem_wall_s, 3),
        "infer_total_wall_s": round(probe_wall_s + rem_wall_s, 3),
        "eval_verify_wall_s": round(eval_wall_s, 3),
        "script_total_wall_s": round(total_wall_s, 3),
        "throughput_pages_per_s": round(
            len(ordered_responses) / max(probe_wall_s + rem_wall_s, 1e-6), 3
        ),
        "single_request_probe": _summarize_latencies(probe_timings),
        "all_cases": _summarize_latencies(ordered_timings),
    }

    payload: dict[str, Any] = summary.to_dict()
    payload["ablation_metadata"] = {
        "protocol": "blind_single_pass_deterministic_oracle_and_mutators",
        "vlm_weights_mb": 0,
        "llm_calls": 0,
        "gt_access_during_inference": False,
        "score_mode": score_mode,
        "score_policy_doc": (
            "oracle_rule uses pixelcritic.oracle.detector._compute_scores() purely from "
            "detected defects (0 defects -> 9.3/9.5/9.5, composite_taste=9.40; defects "
            "subtract fixed per-category penalties). constant_neutral_taste_control also "
            "reports re-scoring the exact same detections with constant 8.0/8.0/8.0."
        ),
        "latency_telemetry": latency_telemetry,
        "partition_breakdown": part_and_taste["partitions"],
        "taste_breakdown": part_and_taste["taste_breakdown"],
        "constant_neutral_taste_control": neutral_control,
        "failure_diagnostics": diagnostics,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[det_ablation] saved full metrics -> {out_json}", flush=True)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run blind 500-case deterministic oracle + rule-repair attribution ablation "
            "on PixelCritic-Bench v1.0."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("bench/v1/manifest.json"),
        help="Path to frozen PixelCritic-Bench manifest.json",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("artifacts/phase6/ablation_500_v1_oracle_only.json"),
        help="Output path for full attribution metrics JSON",
    )
    parser.add_argument(
        "--out-preds",
        type=Path,
        default=Path("artifacts/phase6/ablation_500_v1_oracle_only_preds.jsonl"),
        help="Output path for saved blind predictions JSONL",
    )
    parser.add_argument(
        "--score-mode",
        choices=("oracle_rule", "constant_neutral"),
        default="oracle_rule",
        help="Deterministic AuditScores strategy (default: oracle_rule)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Local Chromium BrowserPool worker count (default: 4)",
    )
    parser.add_argument(
        "--latency-probe-n",
        type=int,
        default=20,
        help="Uncontended single-request latency probe size (default: 20)",
    )
    parser.add_argument(
        "--wait-ms",
        type=int,
        default=20,
        help="Post-settle wait in ms for pool.load_html (default: 20, matches verifier.py)",
    )
    parser.add_argument(
        "--no-verify-hashes",
        action="store_true",
        help="Skip SHA-256 verification on manifest assets",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional case limit for smoke testing (0 = all 500 cases)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="Log progress every N cases",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    run_deterministic_ablation(
        manifest_path=args.manifest,
        out_json=args.out_json,
        out_preds=args.out_preds,
        score_mode=args.score_mode,
        workers=args.workers,
        latency_probe_n=args.latency_probe_n,
        wait_ms=args.wait_ms,
        verify_hashes=not args.no_verify_hashes,
        limit=args.limit,
        progress_every=args.progress_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
