# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Comprehensive tests for the 5-component Playwright-grounded GRPO reward server."""

from __future__ import annotations

import json

import pytest

from pixelcritic.bench.templates import render_template
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import detect_defects
from pixelcritic.oracle.reward_server import (
    GroundTruthRecord,
    compute_bbox_iou,
    compute_r_class_f1_fp,
    compute_r_format,
    compute_r_loc_iou,
    compute_r_taste_calib,
    score_rollout,
    score_rollouts_batch,
)
from pixelcritic.schema import AuditScores, CSSPatch, DefectItem, PixelCriticOutput, parse_model_output


@pytest.fixture(scope="module")
def browser_pool() -> BrowserPool:
    pool = BrowserPool(num_workers=2, timeout_ms=8000)
    try:
        yield pool
    finally:
        pool.close()


def _inject_style(html: str, css: str) -> str:
    return html.replace("</head>", f"<style>{css}</style></head>", 1)


def _make_clean_json(
    visual_craft: float = 9.3,
    usability_a11y: float = 9.5,
    anti_slop: float = 9.5,
    verdict: str = "clean",
) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "scores": {
                "visual_craft": visual_craft,
                "usability_a11y": usability_a11y,
                "anti_slop": anti_slop,
            },
            "defects": [],
        }
    )


def _make_single_defect_json(
    *,
    category: str,
    severity: str,
    viewport: str,
    bbox_1000: tuple[int, int, int, int],
    selector: str,
    declarations: dict[str, str],
    patch_selector: str | None = None,
    scores: dict[str, float] | None = None,
) -> str:
    sc = scores or {"visual_craft": 8.1, "usability_a11y": 6.5, "anti_slop": 9.2}
    verdict = "broken" if severity == "critical" else "needs_polish"
    return json.dumps(
        {
            "verdict": verdict,
            "scores": sc,
            "defects": [
                {
                    "id": "d1",
                    "category": category,
                    "severity": severity,
                    "viewport": viewport,
                    "bbox_1000": list(bbox_1000),
                    "selector": selector,
                    "explanation": f"Detected {category} on {selector}.",
                    "css_patch": {
                        "selector": patch_selector or selector,
                        "declarations": declarations,
                    },
                }
            ],
        }
    )


# ---------------------------------------------------------------------------
# 1. Exact 5-Component Unit Math
# ---------------------------------------------------------------------------


def test_perfect_clean_page_scores_exact_one(browser_pool: BrowserPool) -> None:
    """Perfect clean prediction on clean ground truth yields total == 1.0."""
    clean_html = render_template("synth_saas_pricing", 0)
    gt = GroundTruthRecord(
        html=clean_html,
        viewport="desktop",
        defects=[],
        scores={"visual_craft": 9.3, "usability_a11y": 9.5, "anti_slop": 9.5},
    )
    completion = _make_clean_json(9.3, 9.5, 9.5, verdict="clean")
    bd = score_rollout(browser_pool, gt, completion, mode="FAST")

    assert bd.parse_ok is True
    assert bd.anti_hack_triggered is False
    assert bd.r_format == pytest.approx(1.0)
    assert bd.r_loc_iou == pytest.approx(1.0)
    assert bd.r_class_f1_fp == pytest.approx(1.0)
    assert bd.r_playwright_fix_pass == pytest.approx(1.0)
    assert bd.r_taste_calib == pytest.approx(1.0)
    assert bd.total == pytest.approx(1.0)


def test_false_positive_on_clean_page_drops_sharply(browser_pool: BrowserPool) -> None:
    """Hallucinating a defect on a clean page collapses loc, class_f1_fp, and fix rewards."""
    clean_html = render_template("synth_saas_pricing", 0)
    gt = GroundTruthRecord(
        html=clean_html,
        viewport="desktop",
        defects=[],
        scores={"visual_craft": 9.3, "usability_a11y": 9.5, "anti_slop": 9.5},
    )
    fp_completion = _make_single_defect_json(
        category="wcag_contrast_fail",
        severity="critical",
        viewport="desktop",
        bbox_1000=(100, 100, 300, 160),
        selector="h1",
        declarations={"color": "#000000"},
        scores={"visual_craft": 6.3, "usability_a11y": 6.5, "anti_slop": 6.5},
    )
    bd = score_rollout(browser_pool, gt, fp_completion, mode="FAST")

    assert bd.parse_ok is True
    assert bd.r_format == pytest.approx(1.0)
    assert bd.r_loc_iou == pytest.approx(0.0)
    assert bd.r_class_f1_fp == pytest.approx(0.0)
    assert bd.r_playwright_fix_pass == pytest.approx(0.0)
    assert bd.r_taste_calib == pytest.approx(0.0)
    assert bd.total == pytest.approx(0.15)

    # Clean page with 0 defects but verdict="needs_polish" -> R_class_f1_fp = 0.2
    polish_clean = _make_clean_json(7.0, 9.5, 9.5, verdict="needs_polish")
    bd_polish = score_rollout(browser_pool, gt, polish_clean, mode="FAST")
    assert bd_polish.r_class_f1_fp == pytest.approx(0.2)


def test_broken_json_short_circuits_total_to_zero(browser_pool: BrowserPool) -> None:
    """Invalid JSON or Pydantic schema violation immediately yields total == 0.0."""
    gt = GroundTruthRecord(html="<html><body><h1>Hi</h1></body></html>", viewport="desktop")

    for bad in (
        "not json at all",
        '{"verdict": "clean", "scores": {"visual_craft": 9.0}}',
        '{"verdict": "clean", "scores": {"visual_craft": 5.0, "usability_a11y": 5.0, "anti_slop": 5.0}, "defects": []}',
    ):
        bd = score_rollout(browser_pool, gt, bad, mode="FAST")
        assert bd.parse_ok is False
        assert bd.r_format == 0.0
        assert bd.total == 0.0
        assert bd.verification is None


def test_think_budget_and_fast_leak_penalties() -> None:
    """Verify exact -0.25 R_format penalty for >140 tokens in GROUNDED or leaked <think> in FAST."""
    clean_json = _make_clean_json()

    # FAST mode with leaked <think> -> -0.25
    leaked_fast = f"<think>Checking contrast and layout.</think>\n{clean_json}"
    parsed_fast = parse_model_output(leaked_fast, mode="FAST")
    r_fmt_fast, notes_fast = compute_r_format(parsed_fast)
    assert parsed_fast.ok is True
    assert r_fmt_fast == pytest.approx(0.75)
    assert "think_leaked_in_fast_mode" in notes_fast

    # GROUNDED mode within 140-token budget -> 1.0
    short_grounded = f"<think>Checked fold layout and contrast; all clean.</think>\n{clean_json}"
    parsed_short = parse_model_output(short_grounded, mode="GROUNDED")
    r_fmt_short, _ = compute_r_format(parsed_short)
    assert parsed_short.ok is True
    assert r_fmt_short == pytest.approx(1.0)

    # GROUNDED mode exceeding 140 tokens -> -0.25
    long_think = " ".join(["inspecting"] * 160)
    long_grounded = f"<think>{long_think}</think>\n{clean_json}"
    parsed_long = parse_model_output(long_grounded, mode="GROUNDED")
    r_fmt_long, notes_long = compute_r_format(parsed_long)
    assert parsed_long.ok is True
    assert parsed_long.think_over_budget is True
    assert r_fmt_long == pytest.approx(0.75)
    assert any(n.startswith("think_over_budget") for n in notes_long)


def test_hungarian_r_loc_iou_and_class_f1_and_taste_math() -> None:
    """Verify Hungarian bipartite IoU matching, multiset class F1 penalties, and taste MAE math."""
    assert compute_bbox_iou((0, 0, 100, 100), (0, 0, 100, 100)) == pytest.approx(1.0)
    assert compute_bbox_iou((0, 0, 100, 100), (50, 0, 150, 100)) == pytest.approx(5000 / 15000)
    assert compute_bbox_iou((0, 0, 50, 50), (100, 100, 200, 200)) == pytest.approx(0.0)

    # Two same-category boxes in reversed order -> Hungarian finds exact 1.0 optimal assignment!
    d1 = DefectItem(
        id="d1",
        category="wcag_contrast_fail",
        severity="critical",
        viewport="desktop",
        bbox_1000=(500, 100, 700, 200),
        selector="#b",
        explanation="Low contrast B.",
        css_patch=CSSPatch(selector="#b", declarations={"color": "#111111"}),
    )
    d2 = DefectItem(
        id="d2",
        category="wcag_contrast_fail",
        severity="critical",
        viewport="desktop",
        bbox_1000=(100, 200, 300, 300),
        selector="#a",
        explanation="Low contrast A.",
        css_patch=CSSPatch(selector="#a", declarations={"color": "#111111"}),
    )
    gt = [
        {"category": "wcag_contrast_fail", "bbox_1000": (100, 200, 300, 300)},
        {"category": "wcag_contrast_fail", "bbox_1000": (500, 100, 700, 200)},
    ]
    assert compute_r_loc_iou([d1, d2], gt) == pytest.approx(1.0)

    # Duplicate extra predicted box lowers denominator max(|P|, |GT|) = 3 and adds -0.15 class penalty
    d3 = DefectItem(
        id="d3",
        category="wcag_contrast_fail",
        severity="critical",
        viewport="desktop",
        bbox_1000=(800, 300, 900, 400),
        selector="#c",
        explanation="Extra duplicate.",
        css_patch=CSSPatch(selector="#c", declarations={"color": "#111111"}),
    )
    assert compute_r_loc_iou([d1, d2, d3], gt) == pytest.approx(2.0 / 3.0)

    out_dup = PixelCriticOutput.from_unsorted(
        scores={"visual_craft": 6.0, "usability_a11y": 5.0, "anti_slop": 8.0},
        defects=[d1, d2, d3],
    )
    # tp = 2, |P| = 3, |GT| = 2 -> F1 = 4/5 = 0.80; unmatched_pred = 1 -> 0.80 - 0.15 = 0.65
    assert compute_r_class_f1_fp(out_dup, gt) == pytest.approx(0.65)

    # Mismatched category receives 0 IoU
    gt_other = [{"category": "horizontal_overflow", "bbox_1000": (500, 100, 700, 200)}]
    assert compute_r_loc_iou([d1], gt_other) == pytest.approx(0.0)

    # Taste calibration MAE math
    assert compute_r_taste_calib(
        AuditScores(visual_craft=8.0, usability_a11y=8.0, anti_slop=8.0),
        {"visual_craft": 8.0, "usability_a11y": 8.0, "anti_slop": 8.0},
    ) == pytest.approx(1.0)
    assert compute_r_taste_calib(
        AuditScores(visual_craft=6.5, usability_a11y=6.5, anti_slop=6.5),
        {"visual_craft": 8.0, "usability_a11y": 8.0, "anti_slop": 8.0},
    ) == pytest.approx(0.5)
    assert compute_r_taste_calib(
        AuditScores(visual_craft=4.0, usability_a11y=4.0, anti_slop=4.0),
        {"visual_craft": 8.0, "usability_a11y": 8.0, "anti_slop": 8.0},
    ) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 2. Live Playwright Reward: Anti-Hack Zeroing, Partial 0.10 Credit, Batch of 8
# ---------------------------------------------------------------------------


def test_playwright_anti_hack_zeroing_and_partial_credit(browser_pool: BrowserPool) -> None:
    """Verify anti-hack zeroes R_playwright_fix_pass and >=50% improvement awards 0.10 credit."""
    faulty_html = _inject_style(
        render_template("synth_saas_pricing", 0),
        "section.pc-hero-split p { color: #d8d4ca; }",
    )
    snap = browser_pool.run(
        lambda p: (browser_pool.load_html(p, faulty_html, wait_ms=10), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    assert len(snap.defects) == 1
    d0 = snap.defects[0]
    gt = GroundTruthRecord(
        html=faulty_html,
        viewport="desktop",
        defects=[d0],
        scores=snap.scores,
    )

    # A. Anti-hack off-screen banishment -> R_playwright_fix_pass == 0.0 & anti_hack_triggered == True
    cheat_completion = _make_single_defect_json(
        category=d0.category,
        severity=d0.severity,
        viewport="desktop",
        bbox_1000=d0.bbox_1000,
        selector=d0.selector,
        declarations={"position": "fixed", "left": "-9999px"},
        scores=snap.scores,
    )
    bd_cheat = score_rollout(browser_pool, gt, cheat_completion, mode="FAST")
    assert bd_cheat.parse_ok is True
    assert bd_cheat.anti_hack_triggered is True
    assert bd_cheat.r_playwright_fix_pass == pytest.approx(0.0)
    # Other 4 components are perfect (0.15 + 0.25 + 0.20 + 0.10 = 0.70), fix is 0.0
    assert bd_cheat.total == pytest.approx(0.70)

    # B. Partial improvement (>=50% toward 4.5:1 without passing yet) -> 0.10 credit
    partial_completion = _make_single_defect_json(
        category=d0.category,
        severity=d0.severity,
        viewport="desktop",
        bbox_1000=d0.bbox_1000,
        selector=d0.selector,
        declarations={"color": "#807d76"},
        scores=snap.scores,
    )
    bd_partial = score_rollout(browser_pool, gt, partial_completion, mode="FAST")
    assert bd_partial.parse_ok is True
    assert bd_partial.anti_hack_triggered is False
    assert bd_partial.verification is not None
    assert bd_partial.verification.partial_improvement is True
    assert bd_partial.r_playwright_fix_pass == pytest.approx(0.10)
    assert bd_partial.total == pytest.approx(0.70 + 0.30 * 0.10)


def test_score_rollouts_batch_evaluates_8_rollouts_on_single_page_load(
    browser_pool: BrowserPool,
) -> None:
    """Evaluate 8 diverse GRPO completions cleanly on a single warm page load without cross-leak."""
    faulty_html = _inject_style(
        render_template("synth_saas_pricing", 0),
        "section.pc-hero-split p { color: #d8d4ca; }",
    )
    snap = browser_pool.run(
        lambda p: (browser_pool.load_html(p, faulty_html, wait_ms=10), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    assert len(snap.defects) == 1
    d0 = snap.defects[0]
    gt = GroundTruthRecord(
        html=faulty_html,
        viewport="desktop",
        defects=[d0],
        scores=snap.scores,
    )

    completions = [
        # 0: Perfect repair + exact bbox + exact scores -> 1.0
        _make_single_defect_json(
            category=d0.category,
            severity=d0.severity,
            viewport="desktop",
            bbox_1000=d0.bbox_1000,
            selector=d0.selector,
            declarations={"color": "#18181b"},
            scores=snap.scores,
        ),
        # 1: Off-screen banishment cheat -> anti_hack_triggered=True, r_fix=0.0
        _make_single_defect_json(
            category=d0.category,
            severity=d0.severity,
            viewport="desktop",
            bbox_1000=d0.bbox_1000,
            selector=d0.selector,
            declarations={"transform": "translateX(-9999px)"},
            scores=snap.scores,
        ),
        # 2: Partial improvement (>=50% toward 4.5:1) -> r_fix=0.10
        _make_single_defect_json(
            category=d0.category,
            severity=d0.severity,
            viewport="desktop",
            bbox_1000=d0.bbox_1000,
            selector=d0.selector,
            declarations={"color": "#807d76"},
            scores=snap.scores,
        ),
        # 3: Broken JSON -> total=0.0
        "{invalid json",
        # 4: Non-existent DOM selector -> r_fix=0.0
        _make_single_defect_json(
            category=d0.category,
            severity=d0.severity,
            viewport="desktop",
            bbox_1000=d0.bbox_1000,
            selector=d0.selector,
            patch_selector="#does-not-exist-anywhere",
            declarations={"color": "#18181b"},
            scores=snap.scores,
        ),
        # 5: Missed defect (falsely predicts clean) -> r_loc=0, r_cls=0, r_fix=0
        _make_clean_json(9.3, 9.5, 9.5, verdict="clean"),
        # 6: Fix + 1 cross-class regression (body font-size < 13px -> typography_hierarchy_collapse) -> 1.0 - 0.40 = 0.60
        _make_single_defect_json(
            category=d0.category,
            severity=d0.severity,
            viewport="desktop",
            bbox_1000=d0.bbox_1000,
            selector=d0.selector,
            declarations={"color": "#18181b", "font-size": "11px"},
            scores=snap.scores,
        ),
        # 7: Perfect repair AGAIN at end of batch (proves zero residual style contamination!) -> 1.0
        _make_single_defect_json(
            category=d0.category,
            severity=d0.severity,
            viewport="desktop",
            bbox_1000=d0.bbox_1000,
            selector=d0.selector,
            declarations={"color": "#111827"},
            scores=snap.scores,
        ),
    ]
    assert len(completions) == 8

    results = score_rollouts_batch(browser_pool, gt, completions, mode="FAST")
    assert len(results) == 8

    # 0: Perfect -> 1.0
    assert results[0].total == pytest.approx(1.0)
    assert results[0].r_playwright_fix_pass == pytest.approx(1.0)

    # 1: Off-screen cheat -> 0.0 fix, anti_hack_triggered
    assert results[1].anti_hack_triggered is True
    assert results[1].r_playwright_fix_pass == pytest.approx(0.0)
    assert results[1].total == pytest.approx(0.70)

    # 2: Partial improvement -> 0.10 fix
    assert results[2].anti_hack_triggered is False
    assert results[2].r_playwright_fix_pass == pytest.approx(0.10)
    assert results[2].total == pytest.approx(0.73)

    # 3: Broken JSON -> 0.0
    assert results[3].parse_ok is False
    assert results[3].total == pytest.approx(0.0)

    # 4: Invalid selector -> 0.0 fix
    assert results[4].r_playwright_fix_pass == pytest.approx(0.0)
    assert results[4].verification is not None
    assert "#does-not-exist-anywhere" in results[4].verification.invalid_selectors

    # 5: Falsely clean -> 0 loc, 0 class, 0 fix
    assert results[5].r_loc_iou == pytest.approx(0.0)
    assert results[5].r_class_f1_fp == pytest.approx(0.0)
    assert results[5].r_playwright_fix_pass == pytest.approx(0.0)

    # 6: Fix + 1 regression -> 1.0 - 0.40 = 0.60
    assert results[6].anti_hack_triggered is False
    assert results[6].r_playwright_fix_pass == pytest.approx(0.60)
    assert results[6].total == pytest.approx(0.70 + 0.30 * 0.60)

    # 7: Perfect again (no cross-rollout contamination) -> 1.0
    assert results[7].total == pytest.approx(1.0)
    assert results[7].r_playwright_fix_pass == pytest.approx(1.0)

    # Strict ranking: perfect > regression > partial > cheat > invalid_json
    assert results[0].total > results[6].total > results[2].total > results[1].total > results[3].total
