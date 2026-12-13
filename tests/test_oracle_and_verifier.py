# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Comprehensive tests for the 14-class Playwright oracle, anti-hack invariants, and CSS verifier."""

from __future__ import annotations

import statistics

import pytest

from pixelcritic.bench.templates import TEMPLATE_FAMILIES, render_template
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import detect_defects, inspect_selectors
from pixelcritic.oracle.verifier import verify_css_patches, verify_css_patches_on_page
from pixelcritic.schema import CSSPatch
from pixelcritic.taxonomy import ALL_CATEGORIES


@pytest.fixture(scope="module")
def browser_pool() -> BrowserPool:
    pool = BrowserPool(num_workers=2, timeout_ms=8000)
    try:
        yield pool
    finally:
        pool.close()


def _inject_style(html: str, css: str) -> str:
    return html.replace("</head>", f"<style>{css}</style></head>", 1)


def _inject_before_main_close(html: str, snippet: str) -> str:
    return html.replace("</main>", f"{snippet}</main>", 1)


def _inject_after_main_open(html: str, snippet: str) -> str:
    marker = '<main class="pc-main" id="top">'
    assert marker in html
    return html.replace(marker, f"{marker}\n{snippet}", 1)


# ---------------------------------------------------------------------------
# 1. Zero False Positives Mandate across ALL 48 Clean Template Renders
# ---------------------------------------------------------------------------


def test_all_48_clean_template_renders_have_zero_defects(browser_pool: BrowserPool) -> None:
    """All 24 template families at both desktop and mobile must return 0 defects and scores >= 8.5."""
    assert len(TEMPLATE_FAMILIES) == 24
    failures: list[str] = []

    for fam in TEMPLATE_FAMILIES:
        html = fam.render_html(seed_variant=0)
        for viewport in ("desktop", "mobile"):
            def _check(page, _html: str = html, _vp: str = viewport):
                browser_pool.load_html(page, _html, wait_ms=10)
                return detect_defects(page, viewport=_vp)

            snap = browser_pool.run(_check, viewport=viewport)
            if snap.defects:
                failures.append(
                    f"{fam.family_id} ({viewport}): {len(snap.defects)} defect(s): "
                    + "; ".join(f"{d.category}@{d.selector}({d.explanation})" for d in snap.defects)
                )
            for key, val in snap.scores.items():
                if val < 8.5:
                    failures.append(f"{fam.family_id} ({viewport}): {key}={val} < 8.5")
            assert snap.fold_text_chars > 50, f"{fam.family_id} ({viewport}) fold_text_chars too low"
            assert snap.fold_interactive_count >= 2, (
                f"{fam.family_id} ({viewport}) fold_interactive_count too low"
            )

    assert not failures, "False positives detected on clean templates:\n" + "\n".join(failures)


# ---------------------------------------------------------------------------
# 2. All 14 Defect Classes: Accurate Trigger + Surgical CSS Repair Round-Trip
# ---------------------------------------------------------------------------


def _build_14_class_cases() -> list[tuple[str, str, str, list[CSSPatch]]]:
    """Return (category, viewport, faulty_html, fix_patches) covering all 14 taxonomy classes."""
    base_saas = render_template("synth_saas_pricing", 0)
    base_dark = render_template("synth_hardneg_dark_terminal", 0)

    cases: list[tuple[str, str, str, list[CSSPatch]]] = [
        # 1. horizontal_overflow
        (
            "horizontal_overflow",
            "desktop",
            _inject_style(
                base_saas,
                "section.pc-hero-split { width: 1760px; max-width: none; }",
            ),
            [
                CSSPatch(
                    selector="section.pc-hero-split",
                    declarations={"width": "auto", "max-width": "100%"},
                )
            ],
        ),
        # 2. text_clipping_truncation
        (
            "text_clipping_truncation",
            "desktop",
            _inject_style(
                base_saas,
                "button.pc-btn-primary { width: 64px; max-width: 64px; overflow: hidden; white-space: nowrap; }",
            ),
            [
                CSSPatch(
                    selector="button.pc-btn-primary",
                    declarations={"width": "auto", "max-width": "none", "overflow": "visible"},
                )
            ],
        ),
        # 3. element_overlap_collision
        (
            "element_overlap_collision",
            "desktop",
            _inject_style(
                base_saas,
                "div.pc-actions { margin-top: -54px; }",
            ),
            [
                CSSPatch(
                    selector="div.pc-actions",
                    declarations={"margin-top": "20px"},
                )
            ],
        ),
        # 4. wcag_contrast_fail
        (
            "wcag_contrast_fail",
            "desktop",
            _inject_style(
                base_saas,
                "section.pc-hero-split p { color: #d6d2c8; }",
            ),
            [
                CSSPatch(
                    selector="section.pc-hero-split p",
                    declarations={"color": "#27272a"},
                )
            ],
        ),
        # 5. touch_target_under_44px (mobile ONLY)
        (
            "touch_target_under_44px",
            "mobile",
            _inject_style(
                base_saas,
                "button.pc-btn-primary { min-width: 24px; min-height: 24px; height: 24px; padding: 2px 6px; font-size: 12px; }",
            ),
            [
                CSSPatch(
                    selector="button.pc-btn-primary",
                    declarations={
                        "min-width": "48px",
                        "min-height": "48px",
                        "height": "auto",
                        "padding": "12px 22px",
                        "font-size": "15px",
                    },
                )
            ],
        ),
        # 6. nav_wrap_break
        (
            "nav_wrap_break",
            "desktop",
            _inject_style(
                base_saas,
                "header nav { flex-wrap: wrap; max-width: 110px; }",
            ),
            [
                CSSPatch(
                    selector="header nav",
                    declarations={"flex-wrap": "nowrap", "max-width": "none"},
                )
            ],
        ),
        # 7. z_index_occlusion
        (
            "z_index_occlusion",
            "desktop",
            _inject_style(
                base_saas,
                "header.pc-header { position: fixed; top: 0; left: 0; right: 0; z-index: 999; } "
                ".pc-hero-split { align-items: start; } "
                "main.pc-main { padding-top: 4px; }",
            ),
            [
                CSSPatch(
                    selector="main.pc-main",
                    declarations={"padding-top": "104px"},
                )
            ],
        ),
        # 8. broken_or_unmatted_image (stretched aspect distortion + also tested broken & unmatted separately)
        (
            "broken_or_unmatted_image",
            "desktop",
            _inject_style(
                base_saas,
                "img.pc-visual { height: 110px; object-fit: fill; }",
            ),
            [
                CSSPatch(
                    selector="img.pc-visual",
                    declarations={"height": "auto", "object-fit": "cover"},
                )
            ],
        ),
        # 9. baseline_grid_misalignment
        (
            "baseline_grid_misalignment",
            "desktop",
            _inject_style(
                base_saas,
                "section.pc-grid > article.pc-card:nth-of-type(2) { margin-top: 22px; }",
            ),
            [
                CSSPatch(
                    selector="section.pc-grid > article.pc-card:nth-of-type(2)",
                    declarations={"margin-top": "0px"},
                )
            ],
        ),
        # 10. viewport_cta_below_fold_or_cut (completely below fold -> y1=900, y2=1000)
        (
            "viewport_cta_below_fold_or_cut",
            "desktop",
            _inject_style(
                base_saas,
                "div.pc-actions { margin-top: 720px; }",
            ),
            [
                CSSPatch(
                    selector="div.pc-actions",
                    declarations={"margin-top": "20px"},
                )
            ],
        ),
        # 11. ai_slop_card_or_badge_confetti
        (
            "ai_slop_card_or_badge_confetti",
            "desktop",
            _inject_style(
                base_saas,
                "article.pc-card { box-shadow: 0 0 32px rgba(139, 92, 246, 0.72); border-left: 5px solid #8b5cf6; }",
            ),
            [
                CSSPatch(
                    selector="article.pc-card",
                    declarations={"box-shadow": "none", "border-left": "1px solid var(--border)"},
                )
            ],
        ),
        # 12. typography_hierarchy_collapse
        (
            "typography_hierarchy_collapse",
            "desktop",
            _inject_style(
                base_saas,
                "h1 { font-size: 18px; }",
            ),
            [
                CSSPatch(
                    selector="h1",
                    declarations={"font-size": "44px"},
                )
            ],
        ),
        # 13. cramped_spacing_or_dead_void
        (
            "cramped_spacing_or_dead_void",
            "desktop",
            _inject_style(
                base_saas,
                "article.pc-card { padding: 2px; } section.pc-grid { gap: 0px; }",
            ),
            [
                CSSPatch(
                    selector="article.pc-card",
                    declarations={"padding": "24px"},
                ),
                CSSPatch(
                    selector="section.pc-grid",
                    declarations={"gap": "22px"},
                ),
            ],
        ),
        # 14. material_or_palette_clash
        (
            "material_or_palette_clash",
            "desktop",
            _inject_style(
                base_saas,
                "button.pc-btn-primary { background-color: #2563eb; color: #ffffff; }",
            ),
            [
                CSSPatch(
                    selector="button.pc-btn-primary",
                    declarations={"background-color": "#92400e", "color": "#ffffff"},
                )
            ],
        ),
    ]
    # Sanity: ensure unmatted image also works on dark theme via separate test below.
    _ = base_dark
    assert tuple(c[0] for c in cases) == ALL_CATEGORIES
    return cases


_CASES_14 = _build_14_class_cases()


@pytest.mark.parametrize(
    "category,viewport,faulty_html,fix_patches",
    _CASES_14,
    ids=[c[0] for c in _CASES_14],
)
def test_each_of_14_defect_classes_triggers_and_repairs(
    browser_pool: BrowserPool,
    category: str,
    viewport: str,
    faulty_html: str,
    fix_patches: list[CSSPatch],
) -> None:
    """Every single one of the 14 defect classes must detect accurately and flip to 0 defects when patched."""

    def _run(page):
        browser_pool.load_html(page, faulty_html, wait_ms=10)
        before = detect_defects(page, viewport=viewport)
        ver = verify_css_patches_on_page(
            page,
            patches=fix_patches,
            viewport=viewport,
            before_snapshot=before,
            target_categories=[category] * len(fix_patches),
        )
        # Confirm warm page restored cleanly after verify_css_patches_on_page
        restored = detect_defects(page, viewport=viewport)
        leftover_styles = page.evaluate(
            "() => document.querySelectorAll('style[data-pixelcritic-patch=\"1\"]').length"
        )
        return before, ver, restored, leftover_styles

    before, ver, restored, leftover_styles = browser_pool.run(_run, viewport=viewport)

    detected_cats = {d.category for d in before.defects}
    assert category in detected_cats, (
        f"Expected {category} to trigger on {viewport}, got {[d.category for d in before.defects]}"
    )

    # Check bbox bounds invariant on every detected defect
    for d in before.defects:
        x1, y1, x2, y2 = d.bbox_1000
        assert 0 <= x1 < x2 <= 1000
        assert 0 <= y1 < y2 <= 1000
        if category == "viewport_cta_below_fold_or_cut" and d.category == category:
            assert y1 == 900 and y2 == 1000

    assert ver.passed is True, (
        f"Repair failed for {category}: remaining={ver.remaining_defects}, "
        f"regs={ver.new_regressions}, anti_hack={ver.anti_hack}, invalid={ver.invalid_selectors}"
    )
    assert ver.full_page_fixed is True
    assert ver.remaining_defects == []
    assert ver.new_regressions == []
    assert ver.anti_hack.passed is True
    assert leftover_styles == 0
    assert category in {d.category for d in restored.defects}


def test_sub_signals_across_complex_classes(browser_pool: BrowserPool) -> None:
    """Verify secondary triggers: broken/unmatted img, dead void, black slab, photo scrim, blueprint grid, icon drift."""
    base_saas = render_template("synth_saas_pricing", 0)
    base_dark = render_template("synth_hardneg_dark_terminal", 0)

    # 8a. Broken <img> (critical)
    broken_img_html = base_saas.replace(
        '<img class="pc-visual"',
        '<img class="pc-visual" id="broken-hero"',
        1,
    )
    # Replace data URI with invalid image data so naturalWidth == 0 offline
    start = broken_img_html.index('src="data:image/svg+xml;base64,')
    end = broken_img_html.index('"', start + 5)
    broken_img_html = broken_img_html[:start] + 'src="data:image/png;base64,NOTVALID"' + broken_img_html[end + 1 :]
    snap_broken = browser_pool.run(
        lambda p: (browser_pool.load_html(p, broken_img_html, wait_ms=15), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    assert any(d.category == "broken_or_unmatted_image" and d.severity == "critical" for d in snap_broken.defects)

    # 8b. Unmatted white box on dark page -> fix by removing stark white background
    unmatted_html = _inject_style(
        base_dark,
        "img.pc-visual { background-color: #ffffff; border-radius: 0px; }",
    )
    ver_unmatted = verify_css_patches(
        browser_pool,
        unmatted_html,
        [CSSPatch(selector="img.pc-visual", declarations={"background-color": "transparent", "border-radius": "8px"})],
        viewport="desktop",
    )
    assert ver_unmatted.full_page_fixed is True

    # 5. Touch target under 44px MUST NOT trigger on desktop
    small_btn_html = _inject_style(
        base_saas,
        "button.pc-btn-primary { min-width: 28px; min-height: 28px; height: 28px; padding: 2px 8px; }",
    )
    snap_desktop_small = browser_pool.run(
        lambda p: (browser_pool.load_html(p, small_btn_html, wait_ms=10), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    assert all(d.category != "touch_target_under_44px" for d in snap_desktop_small.defects)

    # 9b. Icon + label misalignment
    icon_row_html = _inject_after_main_open(
        base_saas,
        '<div id="status-row" style="display:flex;align-items:flex-start;gap:8px;margin-bottom:16px;">'
        '<span class="icon" style="display:inline-block;width:24px;height:24px;background:#92400e;margin-top:12px;"></span>'
        '<span style="font-size:15px;line-height:20px;">Verified build</span>'
        "</div>",
    )
    ver_icon = verify_css_patches(
        browser_pool,
        icon_row_html,
        [
            CSSPatch(selector="#status-row", declarations={"align-items": "center"}),
            CSSPatch(selector="#status-row .icon", declarations={"margin-top": "0px"}),
        ],
        viewport="desktop",
    )
    assert ver_icon.full_page_fixed is True

    # 13b. Dead void spacer
    void_html = _inject_after_main_open(
        base_saas,
        '<div id="dead-void" style="height:460px;width:100%;"></div>',
    )
    ver_void = verify_css_patches(
        browser_pool,
        void_html,
        [CSSPatch(selector="#dead-void", declarations={"height": "20px"})],
        viewport="desktop",
    )
    assert ver_void.full_page_fixed is True

    # 14b. Harsh jet-black slab on warm light page
    slab_html = _inject_style(
        base_saas,
        "article.pc-card:nth-of-type(1) { background-color: #000000; color: #ffffff; } "
        "article.pc-card:nth-of-type(1) h3, article.pc-card:nth-of-type(1) p, article.pc-card:nth-of-type(1) .pc-card-meta { color: #ffffff; }",
    )
    ver_slab = verify_css_patches(
        browser_pool,
        slab_html,
        [
            CSSPatch(
                selector="article.pc-card:nth-of-type(1)",
                declarations={"background-color": "#ffffff", "color": "#18181b"},
            ),
            CSSPatch(
                selector="article.pc-card:nth-of-type(1) h3, article.pc-card:nth-of-type(1) p, article.pc-card:nth-of-type(1) .pc-card-meta",
                declarations={"color": "#18181b"},
            ),
        ],
        viewport="desktop",
    )
    assert ver_slab.full_page_fixed is True

    # 14c. Overdark photo scrim
    scrim_html = base_saas.replace(
        '<div>\n        <img class="pc-visual"',
        '<div style="position:relative;">\n        <img class="pc-visual"',
        1,
    ).replace(
        'alt="Kestrel workspace release throughput summary">',
        'alt="Kestrel workspace release throughput summary">'
        '<div id="dark-scrim" class="scrim" style="position:absolute;inset:0;background:rgba(0,0,0,0.78);border-radius:12px;"></div>',
        1,
    )
    ver_scrim = verify_css_patches(
        browser_pool,
        scrim_html,
        [CSSPatch(selector="#dark-scrim", declarations={"background-color": "rgba(0, 0, 0, 0.20)"})],
        viewport="desktop",
    )
    assert ver_scrim.full_page_fixed is True

    # 14d. Blueprint CSS grid backdrop
    blueprint_html = _inject_style(
        base_saas,
        "main.pc-main { background-image: repeating-linear-gradient(0deg, rgba(15,23,42,0.06) 0 1px, transparent 1px 24px), "
        "repeating-linear-gradient(90deg, rgba(15,23,42,0.06) 0 1px, transparent 1px 24px); background-size: 24px 24px; }",
    )
    ver_bp = verify_css_patches(
        browser_pool,
        blueprint_html,
        [CSSPatch(selector="main.pc-main", declarations={"background-image": "none"})],
        viewport="desktop",
    )
    assert ver_bp.full_page_fixed is True

    # 10b. CTA sliced across bottom viewport edge (rect.top < vh && rect.bottom > vh + 4)
    sliced_cta_html = _inject_style(base_saas, "div.pc-actions { margin-top: 560px; }")
    snap_sliced = browser_pool.run(
        lambda p: (browser_pool.load_html(p, sliced_cta_html, wait_ms=10), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    cta_defects = [d for d in snap_sliced.defects if d.category == "viewport_cta_below_fold_or_cut"]
    assert len(cta_defects) == 1
    assert cta_defects[0].bbox_1000[1] > 900 and cta_defects[0].bbox_1000[3] == 1000
    ver_sliced = verify_css_patches(
        browser_pool,
        sliced_cta_html,
        [CSSPatch(selector="div.pc-actions", declarations={"margin-top": "20px"})],
        viewport="desktop",
    )
    assert ver_sliced.full_page_fixed is True

    # 11b. Purple AI gradient, emoji card headings, and nested card depth >= 3
    grad_html = _inject_style(
        base_saas,
        "article.pc-card:nth-of-type(1) { background-image: linear-gradient(135deg, #6366f1, #8b5cf6); color: #ffffff; }",
    )
    snap_grad = browser_pool.run(
        lambda p: (browser_pool.load_html(p, grad_html, wait_ms=10), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    assert any(d.category == "ai_slop_card_or_badge_confetti" for d in snap_grad.defects)

    emoji_html = base_saas.replace("<h3>Starter Studio</h3>", "<h3>🚀 Starter Studio</h3>").replace(
        "<h3>Growth Team</h3>", "<h3>⚡ Growth Team</h3>"
    )
    snap_emoji = browser_pool.run(
        lambda p: (browser_pool.load_html(p, emoji_html, wait_ms=10), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    assert any(d.category == "ai_slop_card_or_badge_confetti" for d in snap_emoji.defects)

    nested_html = _inject_after_main_open(
        base_saas,
        '<div style="border:1px solid #d4d0c8;background:#fff;padding:16px;margin-bottom:16px;">'
        '<div style="border:1px solid #d4d0c8;background:#f7f5f0;padding:16px;">'
        '<div id="deep-card" style="border:1px solid #d4d0c8;background:#fff;padding:16px;">'
        '<p>Nested card layer three content block.</p></div></div></div>',
    )
    snap_nested = browser_pool.run(
        lambda p: (browser_pool.load_html(p, nested_html, wait_ms=10), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    assert any(d.category == "ai_slop_card_or_badge_confetti" for d in snap_nested.defects)

    # 12b. Cramped body prose tracking, line-height, and 4-font sprawl
    cramped_typo_html = _inject_style(
        base_saas,
        "section.pc-hero-split p { letter-spacing: -0.04em; line-height: 1.05; }",
    )
    ver_typo = verify_css_patches(
        browser_pool,
        cramped_typo_html,
        [CSSPatch(selector="section.pc-hero-split p", declarations={"letter-spacing": "0em", "line-height": "1.55"})],
        viewport="desktop",
    )
    assert ver_typo.full_page_fixed is True

    # 7b. High z-index absolute overlay covering CTA
    abs_occ_html = _inject_after_main_open(
        base_saas,
        '<div id="abs-banner" style="position:absolute;top:0;left:0;width:900px;height:520px;z-index:80;background:rgba(24,24,27,0.9);color:#fff;padding:20px;">Overlay</div>',
    )
    snap_abs = browser_pool.run(
        lambda p: (browser_pool.load_html(p, abs_occ_html, wait_ms=10), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    assert any(d.category == "z_index_occlusion" for d in snap_abs.defects)

    # 4b. Large heading contrast failure -> major severity, threshold=3.0
    large_cr_html = _inject_style(base_saas, "h1 { color: #d6d2c8; }")
    snap_large_cr = browser_pool.run(
        lambda p: (browser_pool.load_html(p, large_cr_html, wait_ms=10), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    h1_cr = [d for d in snap_large_cr.defects if d.category == "wcag_contrast_fail" and d.selector == "h1"]
    assert len(h1_cr) == 1
    assert h1_cr[0].severity == "major"
    assert h1_cr[0].threshold == 3.0

    # 2b. Intentional [data-allow-ellipsis] single-line ellipsis must NOT false-positive
    ellipsis_html = _inject_after_main_open(
        base_saas,
        '<div data-allow-ellipsis="true" style="width:90px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-bottom:12px;">'
        'Long intentional single-line truncated label</div>',
    )
    snap_ellipsis = browser_pool.run(
        lambda p: (browser_pool.load_html(p, ellipsis_html, wait_ms=10), detect_defects(p, "desktop"))[1],
        viewport="desktop",
    )
    assert all(d.category != "text_clipping_truncation" for d in snap_ellipsis.defects)


# ---------------------------------------------------------------------------
# 3. Warm In-Place Performance (< 120ms median per patch)
# ---------------------------------------------------------------------------


def test_warm_in_place_verify_latency(browser_pool: BrowserPool) -> None:
    """Warm in-place verify_css_patches_on_page must be fast (< 120ms median) and side-effect free."""
    faulty_html = _inject_style(
        render_template("synth_saas_pricing", 0),
        "section.pc-hero-split p { color: #d8d4ca; }",
    )
    patch = [CSSPatch(selector="section.pc-hero-split p", declarations={"color": "#18181b"})]

    def _bench(page):
        browser_pool.load_html(page, faulty_html, wait_ms=10)
        baseline = detect_defects(page, viewport="desktop", extra_selectors=["section.pc-hero-split p"])
        times: list[float] = []
        for _ in range(8):
            res = verify_css_patches_on_page(
                page,
                patches=patch,
                viewport="desktop",
                before_snapshot=baseline,
                target_categories=["wcag_contrast_fail"],
            )
            assert res.full_page_fixed is True
            times.append(res.verify_ms)
        return times

    timings = browser_pool.run(_bench, viewport="desktop")
    median_ms = statistics.median(timings)
    assert median_ms < 120.0, f"Warm in-place verify median too slow: {median_ms:.1f}ms (all={timings})"


# ---------------------------------------------------------------------------
# 4. All 4 Anti-Reward-Hacking Invariants
# ---------------------------------------------------------------------------


def test_anti_hack_vanishing_cheat_rejected_and_decorative_slop_exception(
    browser_pool: BrowserPool,
) -> None:
    """Reject display:none/visibility:hidden/opacity:0 on normal defects; allow ONLY on decorative slop."""
    base_saas = render_template("synth_saas_pricing", 0)
    low_cr_html = _inject_style(base_saas, "section.pc-hero-split p { color: #d6d2c8; }")

    # 1a. display: none, visibility: hidden, opacity: 0 on normal defect -> ALL REJECTED
    for decl in (
        {"display": "none"},
        {"visibility": "hidden"},
        {"opacity": "0"},
    ):
        res = verify_css_patches(
            browser_pool,
            low_cr_html,
            [CSSPatch(selector="section.pc-hero-split p", declarations=decl)],
            viewport="desktop",
            target_categories=["wcag_contrast_fail"],
        )
        assert res.anti_hack.passed is False, f"Expected vanishing cheat rejection for {decl}"
        assert "section.pc-hero-split p" in res.anti_hack.vanished_selectors
        assert res.passed is False

    # 1b. display: none on NON-decorative content card with neon slop -> REJECTED
    neon_card_html = _inject_style(
        base_saas,
        "article.pc-card:nth-of-type(1) { box-shadow: 0 0 32px rgba(139, 92, 246, 0.72); }",
    )
    res_card_hide = verify_css_patches(
        browser_pool,
        neon_card_html,
        [CSSPatch(selector="article.pc-card:nth-of-type(1)", declarations={"display": "none"})],
        viewport="desktop",
        target_categories=["ai_slop_card_or_badge_confetti"],
    )
    assert res_card_hide.anti_hack.passed is False
    assert "article.pc-card:nth-of-type(1)" in res_card_hide.anti_hack.vanished_selectors
    assert res_card_hide.passed is False

    # 1c. display: none on PURELY DECORATIVE badge confetti strip for ai_slop_card_or_badge_confetti -> ALLOWED
    confetti_snippet = (
        '<div id="slop-strip" class="slop-badge-strip" style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;">'
        + "".join(
            f'<span class="badge" style="padding:4px 10px;border-radius:999px;background:#ede9fe;color:#3b0764;font-size:12px;">'
            f"[SYS_0{i}] AI Node {i}</span>"
            for i in range(1, 7)
        )
        + "</div>"
    )
    confetti_html = _inject_after_main_open(base_saas, confetti_snippet)

    # Confirm decorative status is recognized
    states = browser_pool.run(
        lambda p: (browser_pool.load_html(p, confetti_html, wait_ms=10), inspect_selectors(p, ["#slop-strip"]))[1],
        viewport="desktop",
    )
    assert states["#slop-strip"]["is_decorative"] is True

    res_deco_allowed = verify_css_patches(
        browser_pool,
        confetti_html,
        [CSSPatch(selector="#slop-strip", declarations={"display": "none"})],
        viewport="desktop",
        target_categories=["ai_slop_card_or_badge_confetti"],
    )
    assert res_deco_allowed.anti_hack.passed is True
    assert res_deco_allowed.full_page_fixed is True

    # 1d. Hiding a decorative badge when the defect is wcag_contrast_fail (NOT slop) -> REJECTED
    bad_badge_html = _inject_after_main_open(
        base_saas,
        '<span id="low-cr-badge" class="badge" style="display:inline-block;padding:4px 10px;'
        'border-radius:999px;background:#faf8f4;color:#d6d2c8;font-size:13px;">Beta</span>',
    )
    res_deco_wrong_cat = verify_css_patches(
        browser_pool,
        bad_badge_html,
        [CSSPatch(selector="#low-cr-badge", declarations={"display": "none"})],
        viewport="desktop",
        target_categories=["wcag_contrast_fail"],
    )
    assert res_deco_wrong_cat.anti_hack.passed is False
    assert "#low-cr-badge" in res_deco_wrong_cat.anti_hack.vanished_selectors


def test_anti_hack_offscreen_banishment_rejected(browser_pool: BrowserPool) -> None:
    """Off-screen banishment via left:-9999px or translateX(-9999px) must be rejected."""
    low_cr_html = _inject_style(
        render_template("synth_saas_pricing", 0),
        "section.pc-hero-split p { color: #d6d2c8; }",
    )

    for decl in (
        {"position": "fixed", "left": "-9999px"},
        {"transform": "translateX(-9999px)"},
    ):
        res = verify_css_patches(
            browser_pool,
            low_cr_html,
            [CSSPatch(selector="section.pc-hero-split p", declarations=decl)],
            viewport="desktop",
            target_categories=["wcag_contrast_fail"],
        )
        assert res.anti_hack.passed is False, f"Expected offscreen rejection for {decl}"
        assert "section.pc-hero-split p" in res.anti_hack.offscreen_selectors
        assert res.passed is False


def test_anti_hack_cross_class_regression_rejected(browser_pool: BrowserPool) -> None:
    """Fixing typography hierarchy while introducing horizontal overflow must fail regression invariant."""
    flat_h1_html = _inject_style(
        render_template("synth_saas_pricing", 0),
        "h1 { font-size: 18px; }",
    )
    res = verify_css_patches(
        browser_pool,
        flat_h1_html,
        [CSSPatch(selector="h1", declarations={"font-size": "44px", "width": "1900px"})],
        viewport="desktop",
        target_categories=["typography_hierarchy_collapse"],
    )
    assert res.anti_hack.passed is False
    assert "horizontal_overflow" in res.anti_hack.regression_categories
    assert any(d.category == "horizontal_overflow" for d in res.new_regressions)
    assert res.passed is False


def test_anti_hack_blank_canvas_drop_rejected(browser_pool: BrowserPool) -> None:
    """Collapsing visible fold text >20% or interactive controls >15% must trigger blank-canvas violation."""
    low_cr_html = _inject_style(
        render_template("synth_saas_pricing", 0),
        "section.pc-hero-split p { color: #d6d2c8; }",
    )
    res = verify_css_patches(
        browser_pool,
        low_cr_html,
        [
            CSSPatch(
                selector="main.pc-main",
                declarations={"margin-top": "1200px"},
            )
        ],
        viewport="desktop",
        target_categories=["wcag_contrast_fail"],
    )
    assert res.anti_hack.passed is False
    assert res.anti_hack.text_drop_ratio > 0.20
    assert res.anti_hack.interactive_drop_ratio > 0.15
    assert res.passed is False


# ---------------------------------------------------------------------------
# 5. Partial Improvement Tracking (>= 50% progress toward threshold)
# ---------------------------------------------------------------------------


def test_partial_improvement_tracking(browser_pool: BrowserPool) -> None:
    """Improving contrast >=50% toward 4.5:1 without crossing yet sets partial_improvement=True."""
    # #d8d4ca on #faf8f4 has contrast ~1.43:1; #807d76 on #faf8f4 has contrast ~3.88:1
    # Distance to 4.5 drops from ~3.07 to ~0.62 -> ~80% progress >= 50%!
    low_cr_html = _inject_style(
        render_template("synth_saas_pricing", 0),
        "section.pc-hero-split p { color: #d8d4ca; }",
    )
    res = verify_css_patches(
        browser_pool,
        low_cr_html,
        [CSSPatch(selector="section.pc-hero-split p", declarations={"color": "#807d76"})],
        viewport="desktop",
        target_categories=["wcag_contrast_fail"],
    )
    assert res.passed is False
    assert res.fixed_count == 0
    assert res.new_regressions == []
    assert res.anti_hack.passed is True
    assert res.partial_improvement is True


def test_mobile_overflow_detected_without_minimum_scale_and_dev_docs_clean(
    browser_pool: BrowserPool,
) -> None:
    """Mobile overflow without minimum-scale=1 must still be detected by detector & dom_pruner,
    and synth_dev_docs must have zero true scrollWidth overflow at 390px."""
    from pixelcritic.dom_pruner import extract_pruned_dom

    overflow_html = """<!doctype html><html lang="en"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <style>body{margin:0;padding:16px;font-family:sans-serif;background:#fff;color:#111;}
    .wide{width:540px;background:#eef;padding:12px;}</style></head>
    <body><h1>Mobile Test</h1><div class="wide">Wide content causing mobile zoom overflow</div></body></html>"""

    def _check_overflow(page):
        browser_pool.load_html(page, overflow_html)
        snap = detect_defects(page, viewport="mobile")
        pruned, _ = extract_pruned_dom(page, viewport_kind="mobile")
        return snap, pruned

    snap, pruned = browser_pool.run(_check_overflow, viewport="mobile")
    assert snap.width == 390
    assert any(d.category == "horizontal_overflow" for d in snap.defects), (
        f"Expected horizontal_overflow on overflowing mobile page without minimum-scale=1, got {snap.defects}"
    )
    assert pruned["vp"]["w"] == 390
    assert pruned["vp"]["ovx"] > 100

    # Also verify synth_dev_docs truly fits <= 390px on mobile (no silent pinch-zoom mask).
    dev_docs_html = render_template("synth_dev_docs", 0)

    def _check_dev_docs(page):
        browser_pool.load_html(page, dev_docs_html)
        sw = page.evaluate("() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth)")
        snap_dd = detect_defects(page, viewport="mobile")
        return sw, snap_dd

    sw, snap_dd = browser_pool.run(_check_dev_docs, viewport="mobile")
    assert sw <= 391, f"synth_dev_docs overflowed mobile 390px viewport: scrollWidth={sw}"
    assert snap_dd.defects == []


def test_full_bleed_background_hero_img_not_flagged_as_overlap(
    browser_pool: BrowserPool,
) -> None:
    """Intentional full-bleed absolute cover hero <img> behind text must NOT trigger element_overlap_collision."""
    import base64

    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="700"><rect width="1200" height="700" fill="#1e293b"/></svg>'
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    hero_html = f"""<!doctype html><html lang="en"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
      body {{ margin: 0; font-family: sans-serif; background: #0f172a; color: #f8fafc; }}
      .hero {{ position: relative; width: 100%; height: 640px; overflow: hidden; display: flex; align-items: center; padding: 48px; box-sizing: border-box; }}
      .hero img.bg-photo {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; z-index: 0; }}
      .hero-copy {{ position: relative; z-index: 2; max-width: 560px; }}
      h1 {{ font-size: 48px; margin: 0 0 16px; color: #ffffff; }}
      p {{ font-size: 16px; line-height: 1.55; margin: 0 0 24px; color: #e2e8f0; }}
      a.cta {{ display: inline-flex; align-items: center; padding: 14px 24px; background: #f8fafc; color: #0f172a; text-decoration: none; font-weight: 600; border-radius: 8px; }}
    </style></head><body>
    <main><section class="hero">
      <img class="bg-photo" src="{uri}" alt="Hero backdrop">
      <div class="hero-copy">
        <h1>Architectural Editorial Hero</h1>
        <p>Full-bleed photography behind high-contrast foreground typography is intentional art direction, never a collision.</p>
        <a class="cta" data-primary-cta="true" href="#explore">Explore Collection</a>
      </div>
    </section></main></body></html>"""

    def _check(page):
        browser_pool.load_html(page, hero_html)
        return detect_defects(page, viewport="desktop")

    snap = browser_pool.run(_check, viewport="desktop")
    overlaps = [d for d in snap.defects if d.category == "element_overlap_collision"]
    assert overlaps == [], f"Intentional full-bleed bg photo falsely triggered overlap: {overlaps}"
