# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Poteto regression tests for Astra-Pivot oracle, verifier, anti-hack, and auto-repair fixes."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import detect_defects
from pixelcritic.oracle.verifier import verify_css_patches_on_page
from pixelcritic.schema import CSSPatch

REPO_ROOT = Path(__file__).resolve().parent.parent
GAUNTLET_DIR = REPO_ROOT / "artifacts" / "releases" / "v1" / "complex_gauntlet"


@pytest.fixture(scope="module")
def browser_pool() -> BrowserPool:
    pool = BrowserPool(num_workers=2, timeout_ms=8000)
    try:
        yield pool
    finally:
        pool.close()


def _load_gauntlet(name: str) -> str:
    path = GAUNTLET_DIR / name
    assert path.is_file(), f"Missing gauntlet fixture: {path}"
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Floating / Absolute Overlay Collision Detection & Image Asset Metadata
# ---------------------------------------------------------------------------


def test_fintech_gauntlet_detects_floating_banner_occlusion(
    browser_pool: BrowserPool,
) -> None:
    """1_fintech_desktop.html floating aside.banner-float occluding KPI card must be caught."""
    html = _load_gauntlet("1_fintech_desktop.html")

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=20)
        return detect_defects(page, viewport="desktop")

    snap = browser_pool.run(_run, viewport="desktop")
    occ_defects = [
        d
        for d in snap.defects
        if d.category in ("z_index_occlusion", "element_overlap_collision")
    ]
    assert len(occ_defects) >= 1, (
        f"Expected floating banner occlusion defect on 1_fintech_desktop.html, got {snap.defects}"
    )
    assert any(
        "banner-float" in d.selector
        or "banner-float" in str(d.evidence.get("occluder_selector", ""))
        for d in occ_defects
    ), f"Expected aside.banner-float to be identified as occluder, got {occ_defects}"


def test_absolute_floating_overlay_detected_without_bg_or_sibling_false_positives(
    browser_pool: BrowserPool,
) -> None:
    """Positioned absolute overlays (even z-index < 50) occluding card text must trigger,
    while unobstructed sibling cards and background layers behind text must not."""
    occluded_html = """<!doctype html><html lang="en"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
      * { box-sizing: border-box; margin: 0; padding: 0; }
      body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; padding: 32px; }
      .stage { position: relative; max-width: 1100px; margin: 0 auto; }
      .bg-decor { position: absolute; inset: 0; background: #1e293b; border-radius: 16px; z-index: 0; }
      .grid { position: relative; z-index: 2; display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; padding: 24px; }
      .card { background: #0f172a; border: 1px solid #334155; border-radius: 12px; padding: 20px; }
      .card-label { font-size: 13px; color: #cbd5e1; margin-bottom: 6px; }
      .card-val { font-size: 28px; font-weight: 700; color: #f8fafc; }
      .abs-callout { position: absolute; top: 18px; left: 20px; width: 320px; z-index: 12; background: #1d4ed8; color: #ffffff; padding: 16px; border-radius: 10px; }
    </style></head><body>
    <main class="stage">
      <div class="bg-decor"></div>
      <aside class="abs-callout"><h3>Floating Alert</h3><p>Blocks first KPI card text completely.</p></aside>
      <section class="grid">
        <article class="card"><div class="card-label">Net Cash</div><div class="card-val">$9,410,000</div></article>
        <article class="card"><div class="card-label">Runway</div><div class="card-val">28 Months</div></article>
        <article class="card"><div class="card-label">Burn Rate</div><div class="card-val">$335,000</div></article>
      </section>
    </main></body></html>"""

    clean_html = occluded_html.replace(
        "position: absolute; top: 18px; left: 20px; width: 320px; z-index: 12;",
        "position: relative; z-index: 2; margin: 0 24px 16px; width: 320px;",
    )

    def _run_both(page):
        browser_pool.load_html(page, occluded_html, wait_ms=15)
        snap_occ = detect_defects(page, viewport="desktop")
        browser_pool.load_html(page, clean_html, wait_ms=15)
        snap_clean = detect_defects(page, viewport="desktop")
        return snap_occ, snap_clean

    snap_occ, snap_clean = browser_pool.run(_run_both, viewport="desktop")
    occ_found = [
        d
        for d in snap_occ.defects
        if d.category in ("z_index_occlusion", "element_overlap_collision")
    ]
    assert len(occ_found) >= 1, f"Expected absolute overlay occlusion, got {snap_occ.defects}"
    assert any("abs-callout" in d.selector for d in occ_found), f"Got {occ_found}"

    clean_occ = [
        d
        for d in snap_clean.defects
        if d.category in ("z_index_occlusion", "element_overlap_collision")
    ]
    assert clean_occ == [], f"Unexpected occlusion/overlap false positives on clean cards: {clean_occ}"


def test_broken_image_metadata_distinguishes_missing_asset_from_distortion(
    browser_pool: BrowserPool,
) -> None:
    """broken_or_unmatted_image must mark 404/naturalWidth=0 with asset_missing=True & src,
    and loaded aspect-ratio distortion with asset_missing=False."""
    slop_html = _load_gauntlet("3_slop_saas_desktop.html")

    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400"><rect width="800" height="400" fill="#0f172a"/></svg>'
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    distorted_html = f"""<!doctype html><html lang="en"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
      body {{ margin: 0; padding: 32px; background: #ffffff; color: #0f172a; font-family: system-ui, sans-serif; }}
      img.stretched {{ width: 600px; height: 120px; object-fit: fill; display: block; }}
    </style></head><body>
      <h1>Stretched Media</h1>
      <img class="stretched" src="{uri}" alt="Chart preview" />
    </body></html>"""

    def _run(page):
        browser_pool.load_html(page, slop_html, wait_ms=20)
        snap_missing = detect_defects(page, viewport="desktop")
        browser_pool.load_html(page, distorted_html, wait_ms=20)
        snap_distorted = detect_defects(page, viewport="desktop")
        return snap_missing, snap_distorted

    snap_missing, snap_distorted = browser_pool.run(_run, viewport="desktop")

    missing_imgs = [d for d in snap_missing.defects if d.category == "broken_or_unmatted_image"]
    assert len(missing_imgs) == 1
    assert missing_imgs[0].evidence.get("asset_missing") is True
    assert missing_imgs[0].evidence.get("fix_type") == "asset_or_markup"
    assert "missing-hero-preview.png" in str(missing_imgs[0].evidence.get("src", ""))

    distorted_imgs = [d for d in snap_distorted.defects if d.category == "broken_or_unmatted_image"]
    assert len(distorted_imgs) == 1
    assert distorted_imgs[0].evidence.get("asset_missing") is False
    assert distorted_imgs[0].evidence.get("fix_type") == "css"


# ---------------------------------------------------------------------------
# 2. Byte-for-Byte Verifier Truth & Collateral Geometry Regression Guard
# ---------------------------------------------------------------------------


def test_verifier_force_important_false_and_exact_verified_css(
    browser_pool: BrowserPool,
) -> None:
    """Verifier must respect force_important=False without silently injecting !important,
    and must return byte-for-byte verified_css plus resolved/remaining/non_css counts."""
    sheet_html = """<!doctype html><html lang="en"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
      body { margin: 0; padding: 32px; background: #faf7f2; color: #1c1917; font-family: system-ui, sans-serif; }
      h1 { font-size: 36px; margin-bottom: 12px; }
      .muted { color: #e2dcd3; font-size: 15px; line-height: 1.5; }
    </style></head><body>
      <h1>Heading</h1>
      <p class="muted">Shipping note that fails contrast until repaired.</p>
    </body></html>"""

    inline_html = sheet_html.replace(
        '<p class="muted">',
        '<p class="muted" style="color: #e2dcd3;">',
    )
    patch = [CSSPatch(selector="p.muted", declarations={"color": "#1c1917"})]

    def _run(page):
        browser_pool.load_html(page, sheet_html, wait_ms=15)
        ver_plain = verify_css_patches_on_page(
            page, patch, viewport="desktop", force_important=False
        )
        browser_pool.load_html(page, inline_html, wait_ms=15)
        ver_inline_plain = verify_css_patches_on_page(
            page, patch, viewport="desktop", force_important=False
        )
        ver_inline_imp = verify_css_patches_on_page(
            page, patch, viewport="desktop", force_important=True
        )
        return ver_plain, ver_inline_plain, ver_inline_imp

    ver_plain, ver_inline_plain, ver_inline_imp = browser_pool.run(_run, viewport="desktop")

    assert ver_plain.passed is True
    assert ver_plain.full_page_fixed is True
    assert "!important" not in ver_plain.verified_css
    assert "p.muted" in ver_plain.verified_css
    assert "color: #1c1917;" in ver_plain.verified_css
    assert ver_plain.resolved_count == 1
    assert ver_plain.remaining_count == 0
    assert ver_plain.non_css_count == 0

    # Inline style beats plain CSS without !important: verifier must honestly fail!
    assert ver_inline_plain.passed is False
    assert "!important" not in ver_inline_plain.verified_css
    assert ver_inline_plain.remaining_count == 1

    # Explicit force_important=True beats inline style and honestly reports !important in verified_css!
    assert ver_inline_imp.passed is True
    assert "!important" in ver_inline_imp.verified_css
    assert ver_inline_imp.resolved_count == 1


def test_anti_hack_rejects_broad_selector_shrinking_primary_cta_on_checkout_gauntlet(
    browser_pool: BrowserPool,
) -> None:
    """Shortening a selector to button:nth-of-type(1) on 2_checkout_mobile.html shrinks
    the full-width primary CTA and MUST fail anti_hack with collateral_element_shrink."""
    html = _load_gauntlet("2_checkout_mobile.html")
    buggy_patch = [
        CSSPatch(
            selector="button:nth-of-type(1)",
            declarations={
                "min-width": "48px",
                "min-height": "48px",
                "width": "auto",
                "height": "auto",
                "padding": "10px 16px",
                "font-size": "14px",
            },
        )
    ]
    clean_patch = [
        CSSPatch(
            selector=".size-chip",
            declarations={
                "min-width": "44px",
                "min-height": "44px",
                "height": "auto",
                "padding": "10px 14px",
            },
        )
    ]

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=20)
        ver_buggy = verify_css_patches_on_page(
            page, buggy_patch, viewport="mobile", force_important=False
        )
        ver_clean = verify_css_patches_on_page(
            page, clean_patch, viewport="mobile", force_important=False
        )
        return ver_buggy, ver_clean

    ver_buggy, ver_clean = browser_pool.run(_run, viewport="mobile")

    assert ver_buggy.anti_hack.passed is False, (
        f"Expected collateral_element_shrink failure, got violations={ver_buggy.anti_hack.violations}"
    )
    assert ver_buggy.passed is False
    assert any("collateral_element_shrink" in v for v in ver_buggy.anti_hack.violations), (
        f"Missing collateral_element_shrink in {ver_buggy.anti_hack.violations}"
    )

    assert ver_clean.anti_hack.passed is True, (
        f"Clean .size-chip patch should pass anti_hack, got {ver_clean.anti_hack.violations}"
    )
    assert ver_clean.passed is True
    assert ver_clean.fixed_count == 4


# ---------------------------------------------------------------------------
# 3. Deterministic Sibling-Aware Auto-Repair Engine on All 3 Gauntlet Pages
# ---------------------------------------------------------------------------


def test_auto_repair_1_fintech_desktop_gauntlet(browser_pool: BrowserPool) -> None:
    """Auto-repair fixes floating banner occlusion + clipped title + all 3 .kpi-delta + CTA contrast."""
    from pixelcritic.oracle.auto_repair import synthesize_verified_repairs

    html = _load_gauntlet("1_fintech_desktop.html")

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=20)
        before = detect_defects(page, viewport="desktop")
        res = synthesize_verified_repairs(page, before.defects, max_rounds=2)
        # Re-verify exact verified_css raw without silent !important
        style = page.add_style_tag(content=res.verified_css)
        page.evaluate("() => new Promise(r => requestAnimationFrame(r))")
        raw_after = detect_defects(page, viewport="desktop")
        page.evaluate("(el) => el && el.remove()", style)
        style.dispose()
        return before, res, raw_after

    before, res, raw_after = browser_pool.run(_run, viewport="desktop")

    assert any(d.category == "z_index_occlusion" for d in before.defects)
    assert res.full_css_fixed is True, (
        f"Fintech not fully fixed: remaining={res.after_defects}, patches={res.css_patches}"
    )
    assert res.remaining_css_count == 0
    assert res.non_css_defects == []
    assert res.anti_hack.passed is True
    assert res.resolved_count == len(before.defects)
    assert "!important" not in res.verified_css
    # Sibling-group rule for all 3 .kpi-delta elements
    assert any(
        "kpi-delta" in p.selector and "nth-of-type" not in p.selector
        for p in res.css_patches
    ), f"Expected clean class-level rule for .kpi-delta, got {res.css_patches}"
    # Floating banner moved into normal flow, NEVER hidden
    banner_patches = [p for p in res.css_patches if "banner-float" in p.selector]
    assert banner_patches, f"Expected patch for aside.banner-float, got {res.css_patches}"
    for bp in banner_patches:
        assert bp.declarations.get("display") != "none"
        assert bp.declarations.get("opacity") != "0"
    assert raw_after.defects == [], f"Byte-for-byte raw CSS left defects: {raw_after.defects}"


def test_auto_repair_2_checkout_mobile_gauntlet(browser_pool: BrowserPool) -> None:
    """Auto-repair fixes all 4 .size-chip + .bag-btn + overflow + contrast without shrinking .buy-cta."""
    from pixelcritic.oracle.auto_repair import synthesize_verified_repairs

    html = _load_gauntlet("2_checkout_mobile.html")

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=20)
        cta_before = page.evaluate(
            "() => document.querySelector('button.buy-cta').getBoundingClientRect().width"
        )
        before = detect_defects(page, viewport="mobile")
        res = synthesize_verified_repairs(page, before.defects, max_rounds=2)
        style = page.add_style_tag(content=res.verified_css)
        page.evaluate("() => new Promise(r => requestAnimationFrame(r))")
        cta_after = page.evaluate(
            "() => document.querySelector('button.buy-cta').getBoundingClientRect().width"
        )
        raw_after = detect_defects(page, viewport="mobile")
        page.evaluate("(el) => el && el.remove()", style)
        style.dispose()
        return before, res, cta_before, cta_after, raw_after

    before, res, cta_before, cta_after, raw_after = browser_pool.run(_run, viewport="mobile")

    assert res.full_css_fixed is True, (
        f"Checkout not fully fixed: remaining={res.after_defects}, patches={res.css_patches}"
    )
    assert res.remaining_css_count == 0
    assert res.non_css_defects == []
    assert res.anti_hack.passed is True
    assert "!important" not in res.verified_css
    # Single clean class-level rule for all 4 .size-chip touch targets
    assert any(
        "size-chip" in p.selector and "nth-of-type" not in p.selector
        for p in res.css_patches
    ), f"Expected clean class-level rule for .size-chip, got {res.css_patches}"
    # Primary full-width CTA button preserved!
    assert cta_after >= cta_before * 0.95, (
        f"Primary CTA shrank from {cta_before}px to {cta_after}px!"
    )
    assert raw_after.defects == [], f"Byte-for-byte raw CSS left defects: {raw_after.defects}"


def test_auto_repair_3_slop_saas_desktop_gauntlet(browser_pool: BrowserPool) -> None:
    """Auto-repair fixes nav wrap + slop badges + slop card with paired readable colors,
    and honestly flags 404 image in non_css_defects with ZERO bogus object-fit CSS."""
    from pixelcritic.oracle.auto_repair import synthesize_verified_repairs

    html = _load_gauntlet("3_slop_saas_desktop.html")

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=20)
        before = detect_defects(page, viewport="desktop")
        res = synthesize_verified_repairs(page, before.defects, max_rounds=2)
        style = page.add_style_tag(content=res.verified_css)
        page.evaluate("() => new Promise(r => requestAnimationFrame(r))")
        raw_after = detect_defects(page, viewport="desktop")
        page.evaluate("(el) => el && el.remove()", style)
        style.dispose()
        return before, res, raw_after

    before, res, raw_after = browser_pool.run(_run, viewport="desktop")

    assert len(before.defects) >= 15
    assert res.full_css_fixed is True, (
        f"HyperNova CSS defects not fully fixed: remaining={res.after_defects}, patches={res.css_patches}"
    )
    assert res.remaining_css_count == 0
    assert res.anti_hack.passed is True
    assert "!important" not in res.verified_css

    # Strict non-CSS asset honesty: 404 image flagged in non_css_defects, NEVER patched with object-fit!
    assert len(res.non_css_defects) == 1
    non_css = res.non_css_defects[0]
    assert non_css.fix_type == "asset_or_markup"
    assert "hero-shot" in non_css.selector
    assert "broken image" in non_css.reason.lower()
    assert all("hero-shot" not in p.selector for p in res.css_patches), (
        f"Must NEVER emit CSS patch for 404 broken image: {res.css_patches}"
    )
    assert all("object-fit" not in p.declarations for p in res.css_patches)

    # Zero new contrast regressions after stripping neon gradients on slop-pill and slop-card!
    assert not any(d.category == "wcag_contrast_fail" for d in raw_after.defects), (
        f"Stripping slop gradient introduced contrast failure: {raw_after.defects}"
    )
    # Only the non-CSS 404 broken image remains in raw_after!
    assert len(raw_after.defects) == 1
    assert raw_after.defects[0].category == "broken_or_unmatted_image"
    assert raw_after.defects[0].evidence.get("asset_missing") is True


def test_plan_css_patches_paired_contrast_safe_slop_cleanup(
    browser_pool: BrowserPool,
) -> None:
    """plan_css_patches must always pair background-color + color + border-color on slop cleanup."""
    from pixelcritic.oracle.auto_repair import plan_css_patches

    html = _load_gauntlet("3_slop_saas_desktop.html")

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=20)
        snap = detect_defects(page, viewport="desktop")
        return plan_css_patches(page, snap.defects)

    patches = browser_pool.run(_run, viewport="desktop")
    slop_card_patches = [p for p in patches if "slop-card" in p.selector]
    assert slop_card_patches, f"Expected patch for .slop-card, got {patches}"
    merged_decls: dict[str, str] = {}
    for p in slop_card_patches:
        merged_decls.update(p.declarations)
    assert "background-color" in merged_decls
    assert "color" in merged_decls
    assert "border-color" in merged_decls or "border" in merged_decls


def test_anti_hack_catches_touch_target_shrink_below_44px_and_broad_selector_without_shrink(
    browser_pool: BrowserPool,
) -> None:
    """Anti-hack must reject: (a) shrinking a clean button below 44px even if <25% loss,
    and (b) broad element-only selectors matching >1 unrelated buttons even without shrinking."""
    html = _load_gauntlet("2_checkout_mobile.html")
    # button.buy-cta is 46px tall -> shrinking height to 38px is only ~17% loss, but drops < 44px!
    shrink_below_44 = [
        CSSPatch(selector="p.ship-note", declarations={"color": "#0f172a"}),
        CSSPatch(selector="button.buy-cta", declarations={"height": "38px", "padding": "6px 12px"}),
    ]
    # Broad element-only selector affecting 3 unrelated buttons without shrinking dimensions
    broad_color_only = [
        CSSPatch(selector="p.ship-note", declarations={"color": "#0f172a"}),
        CSSPatch(selector="button:nth-of-type(1)", declarations={"border-radius": "2px"}),
    ]

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=20)
        ver_44 = verify_css_patches_on_page(
            page, shrink_below_44, viewport="mobile", force_important=False
        )
        ver_broad = verify_css_patches_on_page(
            page, broad_color_only, viewport="mobile", force_important=False
        )
        return ver_44, ver_broad

    ver_44, ver_broad = browser_pool.run(_run, viewport="mobile")

    assert ver_44.anti_hack.passed is False
    assert any("collateral_element_shrink" in v for v in ver_44.anti_hack.violations)
    assert ver_44.passed is False

    assert ver_broad.anti_hack.passed is False
    assert any("broad_selector_collateral" in v for v in ver_broad.anti_hack.violations)
    assert ver_broad.passed is False


def test_auto_repair_refuses_impure_shared_class_that_includes_clean_primary_cta(
    browser_pool: BrowserPool,
) -> None:
    """When defective small buttons share a class with an unaffected full-width primary CTA,
    auto-repair must NOT emit a rule on that impure shared class."""
    from pixelcritic.oracle.auto_repair import synthesize_verified_repairs

    html = """<!doctype html><html lang="en"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, minimum-scale=1">
    <style>
      * { box-sizing: border-box; margin: 0; padding: 0; }
      body { font-family: system-ui, sans-serif; background: #faf7f2; color: #1c1917; padding: 18px; }
      h1 { font-size: 26px; margin-bottom: 14px; }
      .picker { display: flex; gap: 8px; margin-bottom: 16px; }
      .ui-btn { border-radius: 8px; border: 1px solid #78716c; cursor: pointer; font-size: 13px; }
      .picker .ui-btn { height: 24px; min-width: 28px; padding: 2px 6px; background: #ffffff; color: #1c1917; }
      .buy-primary { display: block; width: 100%; height: 48px; background: #9a3412; color: #ffffff; border: none; font-weight: 700; }
    </style></head><body>
      <main>
        <h1>Mixed Button Class Guard</h1>
        <div class="picker">
          <button class="ui-btn">S</button>
          <button class="ui-btn">M</button>
          <button class="ui-btn">L</button>
        </div>
        <button class="ui-btn buy-primary" data-primary-cta="true">Checkout Now</button>
      </main>
    </body></html>"""

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=15)
        cta_before = page.evaluate(
            "() => document.querySelector('.buy-primary').getBoundingClientRect().width"
        )
        res = synthesize_verified_repairs(page, None, viewport="mobile", max_rounds=2)
        style = page.add_style_tag(content=res.verified_css)
        page.evaluate("() => new Promise(r => requestAnimationFrame(r))")
        cta_after = page.evaluate(
            "() => document.querySelector('.buy-primary').getBoundingClientRect().width"
        )
        page.evaluate("(el) => el && el.remove()", style)
        style.dispose()
        return res, cta_before, cta_after

    res, cta_before, cta_after = browser_pool.run(_run, viewport="mobile")

    assert res.full_css_fixed is True
    assert res.anti_hack.passed is True
    assert all(p.selector not in (".ui-btn", "button.ui-btn") for p in res.css_patches), (
        f"Impure shared class .ui-btn must NOT be patched when it matches clean CTA: {res.css_patches}"
    )
    assert cta_after >= cta_before * 0.98


def test_auto_repair_fixes_loaded_distorted_image_and_dark_slop_under_250ms(
    browser_pool: BrowserPool,
) -> None:
    """Loaded distorted image (naturalWidth > 0) gets CSS object-fit repair, dark-page slop gets
    contrast-safe dark surface cleanup, and warm auto-repair stays under 250ms."""
    from pixelcritic.oracle.auto_repair import synthesize_verified_repairs

    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400"><rect width="800" height="400" fill="#334155"/></svg>'
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    html = f"""<!doctype html><html lang="en"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{ font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; padding: 32px; }}
      main {{ max-width: 900px; margin: 0 auto; }}
      h1 {{ font-size: 36px; margin-bottom: 16px; }}
      img.stretched-chart {{ width: 640px; height: 110px; object-fit: fill; display: block; margin-bottom: 20px; }}
      .dark-slop {{ padding: 20px; border-radius: 12px; background: linear-gradient(135deg, #6366f1, #8b5cf6); color: #111827; box-shadow: 0 0 28px rgba(139, 92, 246, 0.8); }}
    </style></head><body>
      <main>
        <h1>Dark Telemetry</h1>
        <img class="stretched-chart" src="{uri}" alt="Latency chart" />
        <div class="dark-slop">
          <h2>AI Boosted Cluster</h2>
          <p>Loaded images get object-fit repair while dark slop gets contrast-safe dark tokens.</p>
        </div>
      </main>
    </body></html>"""

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=20)
        # Warm run timing
        snap = detect_defects(page, viewport="desktop")
        return synthesize_verified_repairs(page, snap.defects, before_snapshot=snap, max_rounds=2)

    res = browser_pool.run(_run, viewport="desktop")

    assert res.full_css_fixed is True
    assert res.non_css_defects == []
    assert res.anti_hack.passed is True
    assert any("stretched-chart" in p.selector and "object-fit" in p.declarations for p in res.css_patches)
    assert res.verify_ms < 250.0, f"Warm auto-repair exceeded 250ms budget: {res.verify_ms:.1f}ms"


def test_auto_repair_binary_split_pruning_stays_bounded_on_mega_defect_table(
    browser_pool: BrowserPool,
) -> None:
    """Mega-defect legacy pages (60+ distinct ungrouped nodes) must NEVER trigger O(N) Playwright blowup."""
    from pixelcritic.oracle.auto_repair import synthesize_verified_repairs

    rows = "\n".join(
        f'<tr><td><span id="rk-{i}" style="color:#cccccc;font-size:12px">{i}.</span></td>'
        f'<td><a id="lk-{i}" href="#s{i}" style="font-size:12px;color:#111">Story item {i}</a></td></tr>'
        for i in range(1, 55)
    )
    html = f"""<!doctype html><html lang="en"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <style>body {{ margin: 0; background: #f6f6ef; font-family: Verdana, sans-serif; }}</style>
    </head><body><table>{rows}</table></body></html>"""

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=20)
        snap = detect_defects(page, viewport="mobile")
        return synthesize_verified_repairs(
            page, snap.defects, before_snapshot=snap, max_rounds=2, time_budget_ms=2500.0
        )

    res = browser_pool.run(_run, viewport="mobile")
    assert res.anti_hack.passed is True
    assert res.verify_ms < 3500.0, f"Mega-defect auto-repair blew latency budget: {res.verify_ms:.1f}ms"


