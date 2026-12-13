# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Comprehensive round-trip Playwright tests for the 14-class mutator engine and wild fix synthesizer."""

from __future__ import annotations

import base64
from dataclasses import FrozenInstanceError

import pytest

from pixelcritic.bench.templates import render_template
from pixelcritic.data_factory.mutators import (
    MUTATOR_REGISTRY,
    ORTHOGONAL_GROUPS,
    MutationResult,
    MutationSpec,
    apply_and_verify_mutation,
    are_categories_compatible,
    compose_mutations,
    sample_compatible_combinations,
    synthesize_wild_fix_patches,
)
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import detect_defects
from pixelcritic.oracle.verifier import verify_css_patches_on_page
from pixelcritic.taxonomy import ALL_CATEGORIES


@pytest.fixture(scope="module")
def browser_pool() -> BrowserPool:
    pool = BrowserPool(num_workers=2, timeout_ms=8000)
    try:
        yield pool
    finally:
        pool.close()


def _sample_svg_data_uri() -> str:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="400" viewBox="0 0 640 400">'
        '<rect width="640" height="400" fill="#ede9e0"/>'
        '<rect x="48" y="48" width="544" height="304" rx="16" fill="#ffffff" stroke="#d6cfc2" stroke-width="2"/>'
        '<circle cx="200" cy="200" r="72" fill="#92400e" opacity="0.85"/>'
        '<rect x="316" y="140" width="210" height="24" rx="8" fill="#1c1917" opacity="0.75"/>'
        '<rect x="316" y="186" width="160" height="18" rx="6" fill="#57534e" opacity="0.55"/>'
        "</svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


# ---------------------------------------------------------------------------
# 1. Registry, Taxonomy Coverage, and Dataclass Contracts
# ---------------------------------------------------------------------------


def test_mutator_registry_and_orthogonal_groups_cover_all_14_categories() -> None:
    assert set(MUTATOR_REGISTRY.keys()) == set(ALL_CATEGORIES)
    assert len(MUTATOR_REGISTRY) == 14

    grouped = [cat for cats in ORTHOGONAL_GROUPS.values() for cat in cats]
    assert len(grouped) == len(set(grouped)), "Duplicate category in ORTHOGONAL_GROUPS"
    assert set(grouped) == set(ALL_CATEGORIES)

    assert are_categories_compatible(["horizontal_overflow", "wcag_contrast_fail"], viewport="desktop")
    assert not are_categories_compatible(["touch_target_under_44px"], viewport="desktop")
    assert are_categories_compatible(["touch_target_under_44px", "wcag_contrast_fail"], viewport="mobile")

    combos_2 = sample_compatible_combinations(count=6, num_defects=2, viewport="desktop", seed=42)
    assert len(combos_2) == 6
    for combo in combos_2:
        assert len(combo) == 2
        assert are_categories_compatible(combo, viewport="desktop")

    combos_3 = sample_compatible_combinations(count=5, num_defects=3, viewport="mobile", seed=7)
    assert len(combos_3) == 5
    for combo in combos_3:
        assert len(combo) == 3
        assert are_categories_compatible(combo, viewport="mobile")


def test_compose_mutations_validation_and_frozen_dataclasses() -> None:
    clean_html = render_template("synth_saas_pricing", 0)

    with pytest.raises(ValueError):
        compose_mutations(clean_html, [], viewport="desktop")
    with pytest.raises(ValueError):
        compose_mutations(
            clean_html,
            [
                "horizontal_overflow",
                "wcag_contrast_fail",
                "nav_wrap_break",
                "ai_slop_card_or_badge_confetti",
            ],
            viewport="desktop",
        )
    with pytest.raises(ValueError):
        compose_mutations(clean_html, ["nonexistent_category"], viewport="desktop")
    with pytest.raises(ValueError):
        compose_mutations(clean_html, ["wcag_contrast_fail", "wcag_contrast_fail"], viewport="desktop")

    spec = compose_mutations(clean_html, ["wcag_contrast_fail"], viewport="desktop", variant=0)
    assert isinstance(spec, MutationSpec)
    assert spec.categories == ("wcag_contrast_fail",)
    assert spec.viewport == "desktop"
    assert len(spec.inverse_patches) >= 1
    assert len(spec.target_selectors) >= 1
    with pytest.raises(FrozenInstanceError):
        spec.viewport = "mobile"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 2. All 14 Individual Mutators: Round-Trip Playwright Verification + Pixel MAE
# ---------------------------------------------------------------------------

_DESKTOP_13_CATEGORIES = [cat for cat in ALL_CATEGORIES if cat != "touch_target_under_44px"]


@pytest.mark.parametrize("category", _DESKTOP_13_CATEGORIES)
def test_all_13_desktop_mutators_round_trip_verified(
    browser_pool: BrowserPool,
    category: str,
) -> None:
    """Every desktop-applicable category triggers cleanly, shifts pixels > 3.5 MAE, and repairs cleanly."""
    clean_html = render_template("synth_saas_pricing", 0)
    result = apply_and_verify_mutation(
        pool=browser_pool,
        clean_html=clean_html,
        categories=[category],
        viewport="desktop",
        variant=0,
        min_mae=3.5,
    )
    assert isinstance(result, MutationResult)
    assert result.verified is True, (
        f"[{category}] desktop v0 failed: reason={result.failure_reason}, "
        f"detected={[d.category for d in result.detected_defects]}, "
        f"maes={result.bbox_maes}, "
        f"ver={result.verification}"
    )
    detected_cats = {d.category for d in result.detected_defects}
    assert detected_cats == {category}, (
        f"[{category}] unexpected collateral defects: {detected_cats}"
    )
    assert result.bbox_maes[category] > 3.5
    assert result.verification is not None
    assert result.verification.full_page_fixed is True
    assert result.verification.anti_hack.passed is True
    assert len(result.verification.new_regressions) == 0
    assert len(result.verification.invalid_selectors) == 0


def test_touch_target_under_44px_mobile_round_trip_verified(browser_pool: BrowserPool) -> None:
    """Mobile touch_target_under_44px triggers cleanly on 390x844, shifts pixels > 3.5 MAE, and repairs."""
    clean_html = render_template("synth_saas_pricing", 0)
    for variant in (0, 1):
        result = apply_and_verify_mutation(
            pool=browser_pool,
            clean_html=clean_html,
            categories=["touch_target_under_44px"],
            viewport="mobile",
            variant=variant,
            min_mae=3.5,
        )
        assert result.verified is True, (
            f"[touch_target_under_44px] mobile v{variant} failed: reason={result.failure_reason}, "
            f"detected={[d.category for d in result.detected_defects]}, maes={result.bbox_maes}"
        )
        assert {d.category for d in result.detected_defects} == {"touch_target_under_44px"}
        assert result.bbox_maes["touch_target_under_44px"] > 3.5
        assert result.verification is not None
        assert result.verification.full_page_fixed is True
        assert result.verification.anti_hack.passed is True
        assert len(result.verification.new_regressions) == 0


@pytest.mark.parametrize(
    ("category", "variant", "template_id", "viewport"),
    [
        ("horizontal_overflow", 1, "synth_hardware_showcase", "desktop"),
        ("horizontal_overflow", 0, "synth_ecom_pdp", "mobile"),
        ("text_clipping_truncation", 1, "synth_saas_pricing", "desktop"),
        ("text_clipping_truncation", 0, "synth_bakery_preorder", "mobile"),
        ("element_overlap_collision", 1, "synth_fintech_ledger", "desktop"),
        ("element_overlap_collision", 0, "synth_saas_pricing", "mobile"),
        ("wcag_contrast_fail", 1, "synth_hardneg_dark_terminal", "desktop"),
        ("wcag_contrast_fail", 2, "synth_hardneg_vivid_luxury", "desktop"),
        ("wcag_contrast_fail", 0, "synth_clinical_portal", "mobile"),
        ("nav_wrap_break", 1, "synth_saas_pricing", "desktop"),
        ("nav_wrap_break", 0, "synth_bakery_preorder", "mobile"),
        ("z_index_occlusion", 1, "synth_saas_pricing", "desktop"),
        ("z_index_occlusion", 0, "synth_clinical_portal", "mobile"),
        ("broken_or_unmatted_image", 1, "synth_hardneg_dark_terminal", "desktop"),
        ("broken_or_unmatted_image", 1, "synth_saas_pricing", "desktop"),
        ("broken_or_unmatted_image", 0, "synth_podcast_studio", "mobile"),
        ("baseline_grid_misalignment", 1, "synth_fintech_ledger", "desktop"),
        ("baseline_grid_misalignment", 0, "synth_saas_pricing", "mobile"),
        ("viewport_cta_below_fold_or_cut", 0, "synth_bakery_preorder", "mobile"),
        ("ai_slop_card_or_badge_confetti", 1, "synth_saas_pricing", "desktop"),
        ("ai_slop_card_or_badge_confetti", 2, "synth_saas_pricing", "desktop"),
        ("ai_slop_card_or_badge_confetti", 2, "synth_hardneg_dark_terminal", "mobile"),
        ("typography_hierarchy_collapse", 1, "synth_saas_pricing", "desktop"),
        ("typography_hierarchy_collapse", 0, "synth_editorial_newsletter", "mobile"),
        ("cramped_spacing_or_dead_void", 1, "synth_saas_pricing", "desktop"),
        ("cramped_spacing_or_dead_void", 1, "synth_bakery_preorder", "mobile"),
        ("material_or_palette_clash", 1, "synth_hardneg_dark_terminal", "desktop"),
        ("material_or_palette_clash", 2, "synth_saas_pricing", "desktop"),
        ("material_or_palette_clash", 0, "synth_hardneg_vivid_luxury", "desktop"),
        ("material_or_palette_clash", 0, "synth_hardneg_compact_mobile_finance", "mobile"),
        # Regression cases for fixed bottom-nav & fold-edge layouts
        ("viewport_cta_below_fold_or_cut", 0, "synth_mobile_consumer", "desktop"),
        ("viewport_cta_below_fold_or_cut", 0, "synth_mobile_consumer", "mobile"),
        ("cramped_spacing_or_dead_void", 0, "synth_mobile_consumer", "desktop"),
        ("cramped_spacing_or_dead_void", 0, "synth_hardneg_dense_fin_grid", "mobile"),
        ("element_overlap_collision", 0, "synth_mobile_consumer", "desktop"),
        ("z_index_occlusion", 0, "synth_mobile_consumer", "desktop"),
    ],
)
def test_diverse_mutator_variants_across_templates_and_viewports(
    browser_pool: BrowserPool,
    category: str,
    variant: int,
    template_id: str,
    viewport: str,
) -> None:
    """Alternative fault styles work cleanly across light, dark, vivid, desktop, and mobile templates."""
    clean_html = render_template(template_id, 0)
    result = apply_and_verify_mutation(
        pool=browser_pool,
        clean_html=clean_html,
        categories=[category],
        viewport=viewport,  # type: ignore[arg-type]
        variant=variant,
        min_mae=3.5,
    )
    assert result.verified is True, (
        f"[{category}] v{variant} on {template_id} ({viewport}) failed: "
        f"reason={result.failure_reason}, detected={[d.category for d in result.detected_defects]}, "
        f"maes={result.bbox_maes}, ver={result.verification}"
    )
    assert {d.category for d in result.detected_defects} == {category}
    assert result.bbox_maes[category] > 3.5
    assert result.verification is not None
    assert result.verification.full_page_fixed is True
    assert result.verification.anti_hack.passed is True
    assert len(result.verification.new_regressions) == 0


# ---------------------------------------------------------------------------
# 3. Orthogonal Multi-Fault Composition (2-Defect and 3-Defect Combinations)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("categories", "template_id", "viewport"),
    [
        # 2-defect desktop combinations
        (("horizontal_overflow", "wcag_contrast_fail"), "synth_saas_pricing", "desktop"),
        (("nav_wrap_break", "broken_or_unmatted_image"), "synth_hardware_showcase", "desktop"),
        (("ai_slop_card_or_badge_confetti", "typography_hierarchy_collapse"), "synth_bakery_preorder", "desktop"),
        (("material_or_palette_clash", "baseline_grid_misalignment"), "synth_saas_pricing", "desktop"),
        (("z_index_occlusion", "cramped_spacing_or_dead_void"), "synth_clinical_portal", "desktop"),
        # 2-defect mobile combination
        (("touch_target_under_44px", "wcag_contrast_fail"), "synth_saas_pricing", "mobile"),
        # 3-defect desktop combinations
        (
            ("horizontal_overflow", "wcag_contrast_fail", "ai_slop_card_or_badge_confetti"),
            "synth_saas_pricing",
            "desktop",
        ),
        (
            ("nav_wrap_break", "broken_or_unmatted_image", "typography_hierarchy_collapse"),
            "synth_bakery_preorder",
            "desktop",
        ),
        (
            ("z_index_occlusion", "material_or_palette_clash", "baseline_grid_misalignment"),
            "synth_saas_pricing",
            "desktop",
        ),
        # 3-defect mobile combination
        (
            ("touch_target_under_44px", "wcag_contrast_fail", "broken_or_unmatted_image"),
            "synth_clinical_portal",
            "mobile",
        ),
    ],
)
def test_multi_fault_composition_round_trip_verified(
    browser_pool: BrowserPool,
    categories: tuple[str, ...],
    template_id: str,
    viewport: str,
) -> None:
    """2-defect and 3-defect combinations trigger ALL injected categories and fix ALL in one shot."""
    clean_html = render_template(template_id, 0)
    result = apply_and_verify_mutation(
        pool=browser_pool,
        clean_html=clean_html,
        categories=categories,
        viewport=viewport,  # type: ignore[arg-type]
        variant=0,
        min_mae=3.5,
    )
    assert result.verified is True, (
        f"Multi-fault {categories} on {template_id} ({viewport}) failed: "
        f"reason={result.failure_reason}, detected={[d.category for d in result.detected_defects]}, "
        f"maes={result.bbox_maes}, ver={result.verification}"
    )
    detected_cats = {d.category for d in result.detected_defects}
    assert set(categories).issubset(detected_cats)
    assert detected_cats == set(categories)
    for cat in categories:
        assert result.bbox_maes[cat] > 3.5
    assert result.verification is not None
    assert result.verification.full_page_fixed is True
    assert result.verification.anti_hack.passed is True
    assert len(result.verification.new_regressions) == 0


def test_apply_and_verify_mutation_rejects_dirty_baseline_and_desktop_touch_target(
    browser_pool: BrowserPool,
) -> None:
    """Guardrails: dirty baseline HTML or desktop touch_target_under_44px returns verified=False."""
    dirty_html = render_template("synth_saas_pricing", 0).replace(
        "</head>",
        "<style>section.pc-hero-split p { color: #edeae2; }</style></head>",
        1,
    )
    res_dirty = apply_and_verify_mutation(
        pool=browser_pool,
        clean_html=dirty_html,
        categories=["nav_wrap_break"],
        viewport="desktop",
    )
    assert res_dirty.verified is False
    assert res_dirty.baseline_defect_count >= 1

    clean_html = render_template("synth_saas_pricing", 0)
    res_touch_desktop = apply_and_verify_mutation(
        pool=browser_pool,
        clean_html=clean_html,
        categories=["touch_target_under_44px"],
        viewport="desktop",
    )
    assert res_touch_desktop.verified is False


# ---------------------------------------------------------------------------
# 4. Wild Bug CSS Repair Synthesizer (`synthesize_wild_fix_patches`)
# ---------------------------------------------------------------------------


def _wild_mobile_flawed_html() -> str:
    """Naturally flawed standalone page on mobile: overflow, tiny touch target, wrapped nav."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, minimum-scale=1">
  <title>Wild Mobile Draft</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #faf8f5; color: #1f2937; font-size: 16px; line-height: 1.5; }
    header { background: #ffffff; border-bottom: 1px solid #e5e7eb; padding: 10px 14px; display: flex; align-items: center; justify-content: space-between; }
    .logo { font-weight: 700; font-size: 18px; color: #111827; text-decoration: none; min-height: 44px; min-width: 44px; display: inline-flex; align-items: center; }
    header nav { display: flex; flex-wrap: wrap; max-width: 110px; gap: 6px; }
    header nav a { color: #111827; text-decoration: none; font-size: 13px; font-weight: 600; min-height: 44px; min-width: 44px; display: inline-flex; align-items: center; justify-content: center; padding: 0 8px; }
    main { padding: 20px 16px; }
    h1 { font-size: 30px; line-height: 1.15; margin: 0 0 12px; color: #111827; }
    p { margin: 0 0 14px; color: #4b5563; }
    .wide-banner { width: 520px; background: #ffffff; border: 1px solid #d1d5db; border-radius: 10px; padding: 20px; margin-bottom: 18px; }
    .tiny-btn { display: inline-flex; align-items: center; justify-content: center; width: 28px; height: 28px; padding: 2px; font-size: 11px; background: #111827; color: #ffffff; border: none; border-radius: 6px; }
  </style>
</head>
<body>
  <header>
    <a class="logo" href="#top">Relay</a>
    <nav>
      <a href="#a">Docs</a>
      <a href="#b">Pricing</a>
      <a href="#c">Blog</a>
    </nav>
  </header>
  <main id="top">
    <h1>Release checklist for field teams</h1>
    <p>Keep mobile deployment status crisp and readable across compact handheld viewports.</p>
    <div class="wide-banner">
      <h2>Deployment queue summary</h2>
      <p>Three regional build artifacts are queued for automated validation checks today.</p>
    </div>
    <button type="button" class="tiny-btn" data-primary-cta="true">Go</button>
  </main>
</body>
</html>
"""


def _wild_desktop_contrast_clip_img_html() -> str:
    """Naturally flawed standalone desktop page: low contrast, clipped CTA, distorted image."""
    img_uri = _sample_svg_data_uri()
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Wild Desktop Craft Draft</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #f8f7f3; color: #18181b; font-size: 16px; line-height: 1.55; }}
    header {{ background: #f8f7f3; border-bottom: 1px solid #e4e0d8; padding: 14px 32px; display: flex; align-items: center; justify-content: space-between; }}
    header nav {{ display: flex; gap: 16px; }}
    header nav a {{ color: #18181b; text-decoration: none; font-size: 14px; font-weight: 600; white-space: nowrap; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 36px 32px; display: grid; grid-template-columns: 1fr 1fr; gap: 36px; align-items: center; }}
    h1 {{ font-size: 42px; line-height: 1.12; margin: 0 0 14px; color: #18181b; }}
    .lead-copy {{ color: #c7c4bc; font-size: 16px; line-height: 1.55; margin: 0 0 20px; }}
    .cta-btn {{ display: inline-block; width: 78px; max-width: 78px; overflow: hidden; white-space: nowrap; text-overflow: clip; padding: 12px 16px; background: #18181b; color: #ffffff; border: none; border-radius: 8px; font-size: 15px; font-weight: 600; }}
    img.hero-art {{ display: block; width: 100%; height: 82px; object-fit: fill; border-radius: 10px; }}
  </style>
</head>
<body>
  <header>
    <a href="#top" style="font-weight:700;color:#18181b;text-decoration:none;">Atelier</a>
    <nav>
      <a href="#work">Work</a>
      <a href="#notes">Notes</a>
      <a href="#contact">Contact</a>
    </nav>
  </header>
  <main id="top">
    <div>
      <h1>Precision layouts verified automatically</h1>
      <p class="lead-copy">Audit responsive spacing, contrast floors, and visual hierarchy before every production pull request merges.</p>
      <button type="button" class="cta-btn" data-primary-cta="true">Launch Interactive Audit</button>
    </div>
    <div>
      <img class="hero-art" src="{img_uri}" width="640" height="400" alt="Atelier sample composition">
    </div>
  </main>
</body>
</html>
"""


def _wild_desktop_slop_occlusion_type_html() -> str:
    """Naturally flawed standalone desktop page: fixed header occlusion, flat h1, neon glow, Tailwind blue CTA."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Wild AI Slop Draft</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #faf6ee; color: #231a14; font-size: 16px; line-height: 1.55; }
    header.site-bar { position: fixed; top: 0; left: 0; right: 0; z-index: 999; background: #f3ede0; border-bottom: 1px solid #dfd1bc; padding: 16px 32px; display: flex; align-items: center; justify-content: space-between; }
    header nav { display: flex; gap: 16px; }
    header nav a { color: #231a14; text-decoration: none; font-weight: 600; white-space: nowrap; }
    main { max-width: 1040px; margin: 0 auto; padding: 12px 32px 48px; }
    h1 { font-size: 16px; font-weight: 400; margin: 0 0 12px; color: #231a14; }
    p { margin: 0 0 18px; color: #4a4037; }
    .primary-cta { display: inline-flex; align-items: center; padding: 12px 22px; background: #2563eb; color: #ffffff; border: none; border-radius: 10px; font-size: 15px; font-weight: 700; }
    .cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-top: 28px; }
    .card { background: #ffffff; border: 1px solid #dfd1bc; border-radius: 12px; padding: 22px; }
    .card.glowing { box-shadow: 0 0 36px rgba(139, 92, 246, 0.72); }
    .card h2 { font-size: 20px; margin: 0 0 8px; }
  </style>
</head>
<body>
  <header class="site-bar">
    <a href="#top" style="font-weight:700;color:#231a14;text-decoration:none;">Hearth</a>
    <nav>
      <a href="#menu">Menu</a>
      <a href="#hours">Hours</a>
      <a href="#visit">Visit</a>
    </nav>
  </header>
  <main id="top">
    <h1>Seasonal hearth baking with stone-milled grain</h1>
    <p>Naturally fermented country loaves, pastry trays, and weekend preorders baked every morning.</p>
    <button type="button" class="primary-cta" data-primary-cta="true">Reserve Weekend Loaf</button>
    <section class="cards">
      <article class="card glowing">
        <h2>Country Boule</h2>
        <p>Thirty-hour cold proof on raw cedar boards with blistered mahogany crust.</p>
      </article>
      <article class="card">
        <h2>Seeded Rye</h2>
        <p>Dense Nordic pan loaf layered with toasted sunflower, flax, and fennel.</p>
      </article>
      <article class="card">
        <h2>Morning Buns</h2>
        <p>Laminated cultured butter dough finished with cardamom sugar and orange zest.</p>
      </article>
    </section>
  </main>
</body>
</html>
"""


def _wild_desktop_layout_rhythm_html() -> str:
    """Naturally flawed desktop page: sibling overlap, baseline drift, cramped padding/gap."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Wild Layout Rhythm Draft</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #f8fafc; color: #0f172a; font-size: 16px; line-height: 1.55; }
    header { background: #ffffff; border-bottom: 1px solid #e2e8f0; padding: 14px 32px; display: flex; align-items: center; justify-content: space-between; }
    header nav { display: flex; gap: 16px; }
    header nav a { color: #0f172a; text-decoration: none; font-weight: 600; white-space: nowrap; }
    main { max-width: 1080px; margin: 0 auto; padding: 32px; }
    h1 { font-size: 40px; line-height: 1.15; margin: 0 0 12px; color: #0f172a; }
    .hero-copy { margin: 0 0 16px; color: #475569; }
    .hero-actions { margin-top: -52px; display: flex; gap: 12px; }
    .hero-cta { display: inline-flex; align-items: center; padding: 12px 20px; background: #0f4c5c; color: #ffffff; border: none; border-radius: 8px; font-size: 15px; font-weight: 700; }
    .feature-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0px; margin-top: 32px; }
    .feature-card { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 2px; }
    .feature-card.shifted { margin-top: 22px; }
    .feature-card h2 { font-size: 20px; margin: 0 0 8px; }
  </style>
</head>
<body>
  <header>
    <a href="#top" style="font-weight:700;color:#0f172a;text-decoration:none;">Metric</a>
    <nav>
      <a href="#overview">Overview</a>
      <a href="#plans">Plans</a>
      <a href="#docs">Docs</a>
    </nav>
  </header>
  <main id="top">
    <h1>Deterministic layout inspection for web teams</h1>
    <p class="hero-copy">Catch sibling collisions, broken baselines, and cramped container spacing before code review.</p>
    <div class="hero-actions">
      <button type="button" class="hero-cta" data-primary-cta="true">Run Audit</button>
    </div>
    <section class="feature-grid">
      <article class="feature-card">
        <h2>Zero Drift</h2>
        <p>Align sibling grid tracks cleanly across desktop and handheld breakpoints.</p>
      </article>
      <article class="feature-card shifted">
        <h2>Fast Verify</h2>
        <p>Inject proposed style patches on warm browser pages in milliseconds.</p>
      </article>
      <article class="feature-card">
        <h2>Clean Diffs</h2>
        <p>Emit minimal selector-grounded CSS rules without destructive overrides.</p>
      </article>
    </section>
  </main>
</body>
</html>
"""


@pytest.mark.parametrize(
    ("html_factory", "viewport", "expected_categories"),
    [
        (
            _wild_mobile_flawed_html,
            "mobile",
            {"horizontal_overflow", "touch_target_under_44px", "nav_wrap_break"},
        ),
        (
            _wild_desktop_contrast_clip_img_html,
            "desktop",
            {"wcag_contrast_fail", "text_clipping_truncation", "broken_or_unmatted_image"},
        ),
        (
            _wild_desktop_slop_occlusion_type_html,
            "desktop",
            {
                "z_index_occlusion",
                "typography_hierarchy_collapse",
                "ai_slop_card_or_badge_confetti",
                "material_or_palette_clash",
            },
        ),
        (
            _wild_desktop_layout_rhythm_html,
            "desktop",
            {
                "element_overlap_collision",
                "baseline_grid_misalignment",
                "cramped_spacing_or_dead_void",
            },
        ),
    ],
)
def test_synthesize_wild_fix_patches_round_trip_verified(
    browser_pool: BrowserPool,
    html_factory,
    viewport: str,
    expected_categories: set[str],
) -> None:
    """Wild bug synthesizer deterministically generates Playwright-verified fixes on arbitrary flawed HTML."""
    html = html_factory()

    def _run(page):
        browser_pool.load_html(page, html, wait_ms=20)
        snap = detect_defects(page, viewport=viewport)
        patches = synthesize_wild_fix_patches(page, viewport=viewport, detected_defects=snap.defects)  # type: ignore[arg-type]
        ver = verify_css_patches_on_page(
            page=page,
            patches=patches,
            viewport=viewport,
            before_snapshot=snap,
        )
        return snap, patches, ver

    snap, patches, ver = browser_pool.run(_run, viewport=viewport)
    found_cats = {d.category for d in snap.defects}
    assert expected_categories.issubset(found_cats), (
        f"Expected {expected_categories} in wild page, got {found_cats}"
    )
    assert len(patches) >= 1
    assert ver.full_page_fixed is True, (
        f"Wild fix failed on {viewport}: patches={patches}, "
        f"remaining={ver.remaining_defects}, regressions={ver.new_regressions}, "
        f"anti_hack={ver.anti_hack}, invalid={ver.invalid_selectors}"
    )
    assert ver.anti_hack.passed is True
    assert len(ver.new_regressions) == 0
    assert len(ver.invalid_selectors) == 0
