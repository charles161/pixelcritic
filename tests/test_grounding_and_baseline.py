# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Poteto verification tests for category-diverse DOM pruner, telemetry grounding,
source-file selector mapping, and baseline-aware PR regression diffing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import sync_playwright

from pixelcritic.dom_pruner import (
    MAX_DOM_BYTES,
    PageGroundingFacts,
    PrunedDOM,
    extract_grounding_facts,
    extract_pruned_dom,
    prune_dom_payload,
    prune_dom_structured,
    serialize_dom_context,
)
from pixelcritic.runtime.baseline import (
    BASELINE_SCHEMA_VERSION,
    BaselineDiff,
    BaselineSnapshot,
    diff_against_baseline,
    load_baseline,
    make_defect_fingerprint,
    save_baseline,
)
from pixelcritic.runtime.grounding import (
    GroundingResult,
    SourceLocation,
    filter_grounded_output,
    map_selectors_to_source,
)


HN_MOBILE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, minimum-scale=1.0" />
  <title>Hacker News</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: Verdana, sans-serif; background: #ffffff; color: #000000; }
    table#hnmain { width: 100%; border-collapse: collapse; background: #f6f6ef; }
    tr.topbar td { background: #ff6600; padding: 2px 4px; font-size: 12px; }
    .pagetop a { color: #000000; text-decoration: none; font-size: 12px; display: inline-block; padding: 1px 2px; }
    .hnname a { font-weight: 700; font-size: 14px; color: #000000; text-decoration: none; }
    .rank { color: #828282; font-size: 14px; }
    .story-clip { width: 140px; overflow: hidden; white-space: nowrap; font-size: 13px; color: #000000; }
    .wide-banner { width: 520px; background: #f6f6ef; color: #111111; font-size: 13px; padding: 4px; }
    .thumb-broken { width: 48px; height: 48px; display: block; }
  </style>
</head>
<body>
  <table id="hnmain">
    <tr class="topbar">
      <td><a href="#logo" class="logo-link">Y</a></td>
      <td>
        <span class="pagetop">
          <b class="hnname"><a href="#news">Hacker News</a></b>
          <a href="#newest">new</a> |
          <a href="#front">past</a> |
          <a href="#comments">comments</a> |
          <a href="#ask">ask</a> |
          <a href="#show">show</a> |
          <a href="#jobs">jobs</a> |
          <a href="#submit">submit</a> |
          <a href="#lists">lists</a> |
          <a href="#threads">threads</a>
        </span>
      </td>
      <td><span class="pagetop"><a href="#login">login</a></span></td>
    </tr>
    <tr>
      <td><span class="rank">1.</span></td>
      <td>
        <div class="story-clip">A remarkably detailed systems postmortem on distributed lock-free queues</div>
        <img class="thumb-broken" src="https://invalid.example.test/hn-missing-icon.png" alt="icon" />
      </td>
      <td></td>
    </tr>
  </table>
  <div class="wide-banner">Wide legacy promo banner forcing horizontal scroll overflow past 390px viewport</div>
</body>
</html>
"""


CHECKOUT_MOBILE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, minimum-scale=1.0" />
  <title>Veloce Espresso</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: Georgia, serif; background: #faf7f2; color: #1c1917; }
    .shop-bar { display: flex; justify-content: space-between; align-items: center; padding: 14px 18px; background: #ffffff; }
    .bag-btn { font-size: 13px; padding: 6px 10px; background: #1c1917; color: #fff; border: none; }
    .product-wrap { padding: 20px 18px; }
    h1 { font-size: 28px; margin: 6px 0 10px; }
    .ship-note { font-size: 14px; color: #e2dcd3; margin-bottom: 16px; }
    .size-picker { display: flex; gap: 8px; overflow: hidden; margin-bottom: 18px; }
    .size-chip { font-size: 11px; padding: 2px 6px; height: 24px; min-width: 26px; border: 1px solid #78716c; background: #fff; color: #1c1917; }
    .spec-strip { width: 680px; display: flex; gap: 12px; background: #ffffff; padding: 14px; font-size: 13px; }
  </style>
</head>
<body>
  <header class="shop-bar">
    <div class="logo">VELOCE</div>
    <button class="bag-btn" type="button">Bag (1)</button>
  </header>
  <main class="product-wrap">
    <h1>Linea Micra Dual Boiler</h1>
    <p class="ship-note">Free insured white-glove delivery in 3 business days with 2-year warranty.</p>
    <div class="size-picker">
      <button class="size-chip" type="button">110V</button>
      <button class="size-chip" type="button">220V</button>
      <button class="size-chip" type="button">Plumb</button>
      <button class="size-chip" type="button">Tank</button>
    </div>
    <section class="spec-strip">
      <div>Boiler: Dual Stainless 1.6L</div>
      <div>Pump: Rotary Commercial</div>
    </section>
  </main>
</body>
</html>
"""


HYPERNOVA_DESKTOP_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>HyperNova Studio</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; }
    .nav-wrap { display: flex; justify-content: space-between; align-items: center; padding: 16px 48px; background: #ffffff; }
    .nav-links { display: flex; flex-wrap: wrap; gap: 18px; width: 170px; }
    .nav-links a { color: #334155; text-decoration: none; font-size: 14px; font-weight: 600; }
    .hero { max-width: 1180px; margin: 36px auto; padding: 0 36px; display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 36px; }
    h1 { font-size: 46px; margin: 14px 0; color: #0f172a; }
    .hero-shot { width: 100%; height: 340px; object-fit: cover; border-radius: 14px; background: #e2e8f0; }
  </style>
</head>
<body>
  <header class="nav-wrap">
    <div class="nav-brand">HyperNova</div>
    <nav class="nav-links">
      <a href="#features">Features</a>
      <a href="#enterprise">Enterprise</a>
      <a href="#pricing">Pricing</a>
      <a href="#changelog">Changelog</a>
    </nav>
  </header>
  <main class="hero">
    <div>
      <h1>Ship production interfaces without manual QA.</h1>
      <p>Automated layout verification built into pull requests.</p>
    </div>
    <div>
      <img class="hero-shot" src="https://invalid.example.test/missing-hero-preview.png" alt="Workspace preview" />
    </div>
  </main>
</body>
</html>
"""


FINTECH_DESKTOP_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Meridian Treasury</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: sans-serif; background: #0f172a; color: #f8fafc; line-height: 1.5; }
    .shell { max-width: 1240px; margin: 32px auto; padding: 0 32px; }
    .banner-float { position: fixed; top: 40px; left: 60px; width: 360px; z-index: 999; background: #1d4ed8; color: #ffffff; padding: 16px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-bottom: 24px; }
    .kpi-box { background: #1e293b; padding: 20px; }
    .kpi-delta { font-size: 14px; color: #334155; }
    .alert-title-clip { width: 200px; height: 24px; overflow: hidden; white-space: nowrap; font-size: 18px; color: #f8fafc; }
  </style>
</head>
<body>
  <aside class="banner-float">
    <h3>Q4 Treasury Sweep Live</h3>
    <p>Move idle operating balances into overnight T-Bills automatically.</p>
  </aside>
  <main class="shell">
    <section class="kpi-grid">
      <article class="kpi-box">
        <div class="kpi-val">$14,820,400</div>
        <p class="kpi-delta">+4.2% vs last 30 days</p>
      </article>
      <article class="kpi-box">
        <div class="kpi-val">$63,912</div>
        <p class="kpi-delta">Settling daily at 08:00 EST</p>
      </article>
      <article class="kpi-box">
        <div class="kpi-val">3 Wires</div>
        <p class="kpi-delta">Requires dual-signature signoff</p>
      </article>
    </section>
    <h2 class="alert-title-clip">Automated Multi-Currency Settlement &amp; FX Exposure Monitor</h2>
  </main>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 1. DOM Pruner: Sibling Collapse, Category-Diverse Round-Robin & data-pc-id
# ---------------------------------------------------------------------------


def test_pruner_hn_table_collapses_nav_siblings_and_includes_all_categories() -> None:
    """HN-style table HTML with 12 top-bar small links + low_cr + clip_x + ovx + broken_img
    must pack ALL distinct defect categories within <=2KB instead of starving on nav links.
    """
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True)
            page.route("https://**/*", lambda route: route.abort())
            page.set_content(HN_MOBILE_HTML, wait_until="domcontentloaded")

            pruned, serialized = extract_pruned_dom(page, viewport_kind="mobile")
            assert len(serialized.encode("utf-8")) <= MAX_DOM_BYTES

            # Every emitted selector must remain uniquely resolvable to 1 live DOM node.
            for el in pruned["els"]:
                count = page.evaluate("(sel) => document.querySelectorAll(sel).length", el["s"])
                assert count == 1, f"Selector {el['s']!r} matched {count} elements"
                assert "id" in el and el["id"].startswith("pc-")
                pc_count = page.evaluate(
                    "(pid) => document.querySelectorAll(`[data-pc-id=\"${pid}\"]`).length",
                    el["id"],
                )
                assert pc_count == 1, f"data-pc-id={el['id']!r} did not resolve uniquely"

            # All 5 defect categories on the HN page must survive inside <=2KB.
            all_flags = {flag for el in pruned["els"] for flag in el.get("f", [])}
            assert {"small_tap", "low_cr", "clip_x", "ovx", "broken_img"}.issubset(all_flags), (
                f"Expected all defect categories in <=2KB pruned DOM, got {all_flags}"
            )

            # Top-bar sibling links inside span.pagetop must be collapsed with xN count.
            structured: PrunedDOM = prune_dom_structured(page, viewport_kind="mobile")
            pagetop_groups = [
                n for n in structured.nodes if n.tag == "a" and n.sibling_count >= 7
            ]
            assert len(pagetop_groups) >= 1, (
                f"Expected collapsed span.pagetop>a sibling group (x9), got {structured.nodes}"
            )
            grp = pagetop_groups[0]
            assert grp.sibling_count == 9
            assert grp.group_label is not None
            assert "(x9)" in grp.group_label
            assert "[small_tap]" in grp.group_label
        finally:
            browser.close()


def test_pruner_structured_exposes_node_ids_shared_class_and_parent_layout() -> None:
    """Checkout .size-chip sibling buttons must collapse into 1 node exposing shared_class,
    sibling_count=4, parent_display='flex', parent_overflow='hidden', and data-pc-id handles.
    """
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True)
            page.set_content(CHECKOUT_MOBILE_HTML, wait_until="domcontentloaded")

            structured = prune_dom_structured(page, viewport_kind="mobile")
            assert len(structured.compact_json.encode("utf-8")) <= MAX_DOM_BYTES

            chip_nodes = [n for n in structured.nodes if n.shared_class == "size-chip"]
            assert len(chip_nodes) == 1, f"Expected 1 collapsed .size-chip group, got {chip_nodes}"
            chip = chip_nodes[0]
            assert chip.sibling_count == 4
            assert chip.node_id.startswith("pc-")
            assert len(chip.sibling_node_ids) == 4
            assert chip.parent_display == "flex"
            assert chip.parent_overflow == "hidden"
            assert chip.group_selector is not None and "size-chip" in chip.group_selector
            assert chip.group_label is not None and "(x4)" in chip.group_label

            # Confirm live DOM received data-pc-id stamps for all 4 sibling chips.
            for pid in chip.sibling_node_ids:
                cnt = page.evaluate(
                    "(pid) => document.querySelectorAll(`[data-pc-id=\"${pid}\"]`).length",
                    pid,
                )
                assert cnt == 1

            # Confirm low_cr and ovx are also represented alongside small_tap.
            all_flags = {f for n in structured.nodes for f in n.flags}
            assert {"small_tap", "low_cr", "ovx"}.issubset(all_flags)

            # drop_flags=True must not leak flag annotations in JSON or group_label.
            dropped = prune_dom_structured(page, viewport_kind="mobile", drop_flags=True)
            for el in dropped.payload["els"]:
                assert "f" not in el
            for node in dropped.nodes:
                assert node.flags == ()
                if node.group_label:
                    assert "[small_tap]" not in node.group_label
        finally:
            browser.close()


def test_prune_dom_payload_round_robin_flag_diversity_under_tight_budget() -> None:
    """Round-robin packing across distinct defect flags must select 1 per category before
    adding duplicate small_tap nodes even in pure payload pruning without Playwright.
    """
    els: list[dict[str, Any]] = []
    # 10 top-of-page small_tap entries in distinct parents (so they don't sibling-collapse).
    for i in range(10):
        els.append(
            {
                "s": f"nav > div.slot-{i} > a.tiny-link",
                "t": "a",
                "b": [i * 30, 5, i * 30 + 25, 22],
                "txt": f"NavLink {i}",
                "st": {"fs": 12, "fw": 400, "lh": 1.2, "c": "#000", "bg": "#fff", "cr": 21.0},
                "f": ["small_tap"],
                "_tier": 1,
            }
        )
    # One entry each for diverse defect types lower down on the page.
    diverse_flags = [
        ("overlap", "aside.banner-float", 200),
        ("clip_x", "h2.alert-title-clip", 300),
        ("overflow_x", "section.spec-strip", 400),
        ("broken_img", "img.hero-shot", 500),
        ("low_cr", "span.rank", 600),
        ("nav_wrap", "nav.nav-links", 700),
        ("slop_glow", "div.slop-card", 800),
    ]
    for flag, sel, y in diverse_flags:
        els.append(
            {
                "s": sel,
                "t": sel.split(".")[0],
                "b": [10, y, 300, y + 40],
                "txt": f"Node for {flag}",
                "st": {"fs": 14, "fw": 400, "lh": 1.3, "c": "#333", "bg": "#fff", "cr": 3.1},
                "f": [flag],
                "_tier": 1,
            }
        )

    raw = {
        "vp": {"k": "mobile", "w": 390, "h": 844, "sw": 680, "sh": 1200, "ovx": 290},
        "meta": {"lang": "en", "h1": 0, "fonts": ["Verdana"], "bg": "#fff", "tokens": 0},
        "els": els,
    }

    pruned = prune_dom_payload(raw, max_bytes=1800)
    assert len(serialize_dom_context(pruned).encode("utf-8")) <= 1800

    kept_flags = {fl for el in pruned["els"] for fl in el.get("f", [])}
    expected = {"overlap", "clip_x", "overflow_x", "broken_img", "low_cr", "nav_wrap", "small_tap", "slop_glow"}
    assert expected.issubset(kept_flags), f"Missing categories under round-robin: {expected - kept_flags}"


def test_extract_grounding_facts_captures_exact_dom_counts_and_broken_imgs() -> None:
    """extract_grounding_facts must return exact h1_count, selectors_present, broken_img_srcs,
    viewport, and scroll_width from live Chromium.
    """
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True)
            page.route("https://**/*", lambda route: route.abort())
            page.set_content(HN_MOBILE_HTML, wait_until="domcontentloaded")

            facts: PageGroundingFacts = extract_grounding_facts(page, viewport_kind="mobile")
            assert facts.h1_count == 0
            assert facts.viewport["k"] == "mobile"
            assert facts.viewport["w"] == 390
            assert facts.viewport["h"] == 844
            assert facts.scroll_width > 390
            assert any("hn-missing-icon.png" in src for src in facts.broken_img_srcs)
            assert facts.selectors_present.get("h1", 0) == 0
            assert facts.selectors_present.get("table#hnmain", 0) == 1 or facts.selectors_present.get("#hnmain", 0) == 1
        finally:
            browser.close()


# ---------------------------------------------------------------------------
# 2. Strict Telemetry Grounding Filter
# ---------------------------------------------------------------------------


def test_grounding_rejects_hn_header_pc_header_h1_and_92pct_occlusion() -> None:
    """Reproduces the exact Hacker News mobile VLM hallucination from gauntlet #4:
    selector='h1' (h1_count=0), css_patch.selector='header.pc-header' (0 matches),
    and fabricated '92%' elementFromPoint occlusion.
    """
    hn_hallucinated_report: dict[str, Any] = {
        "verdict": "broken",
        "scores": {"visual_craft": 6.8, "usability_a11y": 6.0, "anti_slop": 9.1},
        "defects": [
            {
                "id": "d1",
                "category": "z_index_occlusion",
                "severity": "critical",
                "viewport": "mobile",
                "bbox_1000": [41, 7, 959, 100],
                "selector": "h1",
                "explanation": "Fixed/overlay element occludes 92% of target content (verified by elementFromPoint).",
                "css_patch": {
                    "selector": "header.pc-header",
                    "declarations": {
                        "position": "sticky",
                        "top": "0px",
                        "background-color": "#ff6600",
                        "box-shadow": "none",
                    },
                },
            }
        ],
    }

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True)
            page.route("https://**/*", lambda route: route.abort())
            page.set_content(HN_MOBILE_HTML, wait_until="domcontentloaded")

            # Live Playwright page grounding
            live_result: GroundingResult = filter_grounded_output(hn_hallucinated_report, page)
            assert len(live_result.defects) == 0
            assert len(live_result.css_patches) == 0
            assert len(live_result.rejected_defects) == 1
            assert live_result.verdict != "broken"

            reasons = {h.reason_code for h in live_result.rejected_hallucinations}
            assert "fabricated_element_claim" in reasons
            assert "patch_selector_zero_matches" in reasons
            assert "unsupported_numeric_telemetry" in reasons
            assert any(
                "header.pc-header" in (h.selector or "") or "header.pc-header" in h.message
                for h in live_result.rejected_hallucinations
            )

            # Offline grounding using extracted facts dict (no live_page) must ALSO reject it!
            facts = extract_grounding_facts(page, viewport_kind="mobile")
            offline_result = filter_grounded_output(hn_hallucinated_report, facts.to_dict())
            assert len(offline_result.defects) == 0
            assert len(offline_result.css_patches) == 0
            assert len(offline_result.rejected_hallucinations) >= 2
        finally:
            browser.close()


def test_grounding_strips_hypernova_404_image_object_fit_patch_and_flags_139pct_distortion() -> None:
    """Reproduces the exact HyperNova gauntlet #3 failure:
    broken <img> with naturalWidth===0 gets its bogus CSS object-fit patch stripped,
    reclassified to fix_type='asset_or_markup', and fabricated '139%' distortion logged.
    Meanwhile valid nav_wrap_break defect + CSS patch survives intact.
    """
    hypernova_report: dict[str, Any] = {
        "verdict": "broken",
        "scores": {"visual_craft": 4.0, "usability_a11y": 4.2, "anti_slop": 6.0},
        "defects": [
            {
                "id": "d1",
                "category": "nav_wrap_break",
                "severity": "major",
                "viewport": "desktop",
                "bbox_1000": [849, 18, 967, 73],
                "selector": "nav.nav-links",
                "explanation": "Navigation bar wraps onto multiple rows.",
                "css_patch": {
                    "selector": "nav.nav-links",
                    "declarations": {"flex-wrap": "nowrap", "width": "auto"},
                },
            },
            {
                "id": "d2",
                "category": "broken_or_unmatted_image",
                "severity": "critical",
                "viewport": "desktop",
                "bbox_1000": [550, 120, 950, 500],
                "selector": "img.hero-shot",
                "explanation": "Image aspect ratio is distorted by 139% under object-fit: fill.",
                "css_patch": {
                    "selector": "img.hero-shot",
                    "declarations": {"object-fit": "cover", "width": "100%", "height": "auto"},
                },
            },
        ],
    }

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.route("https://**/*", lambda route: route.abort())
            page.set_content(HYPERNOVA_DESKTOP_HTML, wait_until="domcontentloaded")

            result = filter_grounded_output(hypernova_report, page)
            assert len(result.defects) == 2

            nav_def = next(d for d in result.defects if d.category == "nav_wrap_break")
            assert nav_def.fix_type == "css"
            assert nav_def.css_patch is not None
            assert nav_def.css_patch["selector"] == "nav.nav-links"

            img_def = next(d for d in result.defects if d.category == "broken_or_unmatted_image")
            assert img_def.fix_type == "asset_or_markup"
            assert img_def.css_patch is None
            assert img_def.repair_hint is not None
            assert "naturalWidth" in img_def.repair_hint or "missing" in img_def.repair_hint.lower()

            # Only the valid CSS patch (nav.nav-links) should remain in css_patches.
            assert len(result.css_patches) == 1
            assert result.css_patches[0]["selector"] == "nav.nav-links"
            assert len(result.non_css_repairs) == 1
            assert result.non_css_repairs[0]["selector"] == "img.hero-shot"

            reason_codes = {h.reason_code for h in result.rejected_hallucinations}
            assert "missing_asset_css_patch_stripped" in reason_codes
            assert "unsupported_numeric_telemetry" in reason_codes
            assert any("139%" in (h.claimed_value or h.message) for h in result.rejected_hallucinations)
        finally:
            browser.close()


def test_grounding_rejects_fintech_fabricated_overlap_while_preserving_real_defects() -> None:
    """Fintech gauntlet #1 fabricated '1182x139px' overlap on non-overlapping card 2 must be
    rejected while genuine low_cr and clip_x defects survive.
    """
    fintech_report: dict[str, Any] = {
        "verdict": "broken",
        "scores": {"visual_craft": 3.0, "usability_a11y": 2.0, "anti_slop": 7.0},
        "defects": [
            {
                "id": "d1",
                "category": "element_overlap_collision",
                "severity": "critical",
                "viewport": "desktop",
                "bbox_1000": [379, 50, 621, 200],
                "selector": "article:nth-of-type(2)",
                "explanation": "Foreground elements collide by 100% (1182x139px overlap).",
                "css_patch": {
                    "selector": "article:nth-of-type(2)",
                    "declarations": {"margin-left": "0px", "position": "static"},
                },
            },
            {
                "id": "d2",
                "category": "wcag_contrast_fail",
                "severity": "critical",
                "viewport": "desktop",
                "bbox_1000": [100, 120, 320, 150],
                "selector": "article:nth-of-type(2) > p.kpi-delta",
                "explanation": "Text contrast ratio 1.41:1 falls below WCAG AA 4.5:1 threshold.",
                "css_patch": {
                    "selector": "article:nth-of-type(2) > p.kpi-delta",
                    "declarations": {"color": "#cbd5e1"},
                },
            },
            {
                "id": "d3",
                "category": "text_clipping_truncation",
                "severity": "major",
                "viewport": "desktop",
                "bbox_1000": [100, 240, 260, 270],
                "selector": "h2.alert-title-clip",
                "explanation": "Heading is horizontally clipped by overflow: hidden.",
                "css_patch": {
                    "selector": "h2.alert-title-clip",
                    "declarations": {"width": "auto", "overflow": "visible"},
                },
            },
        ],
    }

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.set_content(FINTECH_DESKTOP_HTML, wait_until="domcontentloaded")

            result = filter_grounded_output(fintech_report, page)
            kept_cats = {d.category for d in result.defects}
            assert kept_cats == {"wcag_contrast_fail", "text_clipping_truncation"}
            assert len(result.rejected_defects) == 1
            assert any(
                h.reason_code == "unsupported_numeric_telemetry"
                for h in result.rejected_hallucinations
            )
        finally:
            browser.close()


def test_grounding_does_not_flag_touch_target_dimensions_as_overlap_hallucination() -> None:
    """Poteto regression test: '32x24px' inside a touch_target_under_44px explanation is a
    target dimension, NOT an overlap measurement, and must produce zero hallucinations.
    """
    checkout_report: dict[str, Any] = {
        "verdict": "broken",
        "scores": {"visual_craft": 5.0, "usability_a11y": 3.0, "anti_slop": 8.0},
        "defects": [
            {
                "id": "d1",
                "category": "touch_target_under_44px",
                "severity": "major",
                "viewport": "mobile",
                "bbox_1000": [46, 200, 155, 240],
                "selector": "button.size-chip",
                "explanation": "Mobile touch target is 32x24px, below the 44x44px floor.",
                "css_patch": {
                    "selector": "button.size-chip",
                    "declarations": {"min-width": "44px", "min-height": "44px"},
                },
            }
        ],
    }

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True)
            page.set_content(CHECKOUT_MOBILE_HTML, wait_until="domcontentloaded")

            result = filter_grounded_output(checkout_report, page)
            assert len(result.defects) == 1
            assert result.defects[0].css_patch is not None
            assert len(result.rejected_defects) == 0
            assert len(result.rejected_hallucinations) == 0, (
                f"Unexpected false-positive hallucination on touch target dimensions: "
                f"{result.rejected_hallucinations}"
            )
        finally:
            browser.close()


# ---------------------------------------------------------------------------
# 3. Source-File Selector Mapper
# ---------------------------------------------------------------------------


def test_map_selectors_to_source_locates_exact_lines_and_skips_ignored_dirs(
    tmp_path: Path,
) -> None:
    """map_selectors_to_source must pinpoint .size-chip, #hero-cta, and aside.banner-float
    across HTML, CSS, and TSX files with exact 1-based line numbers while skipping ignored dirs.
    """
    (tmp_path / "styles").mkdir()
    (tmp_path / "components").mkdir()
    (tmp_path / "pages").mkdir()
    (tmp_path / "node_modules" / "fake").mkdir(parents=True)
    (tmp_path / ".git").mkdir()
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "dist").mkdir()
    (tmp_path / ".venv").mkdir()

    # Exact lines: .size-chip on line 4
    (tmp_path / "styles" / "checkout.css").write_text(
        "body {\n  margin: 0;\n}\n.size-chip {\n  height: 24px;\n}\n",
        encoding="utf-8",
    )
    # Exact lines: className="size-chip ..." on line 5, id="hero-cta" on line 8
    (tmp_path / "components" / "SizePicker.tsx").write_text(
        "export function SizePicker() {\n"
        "  return (\n"
        "    <div className=\"size-picker\">\n"
        "      <button\n"
        "        className=\"size-chip active\"\n"
        "      >110V</button>\n"
        "      <button\n"
        "        id=\"hero-cta\"\n"
        "      >Buy</button>\n"
        "    </div>\n"
        "  );\n"
        "}\n",
        encoding="utf-8",
    )
    # Exact lines: .banner-float on line 3, <aside class="banner-float"> on line 6
    (tmp_path / "pages" / "treasury.html").write_text(
        "<html><head><style>\n"
        "body { color: #fff; }\n"
        ".banner-float { position: fixed; top: 96px; }\n"
        "</style></head>\n"
        "<body>\n"
        "  <aside class=\"banner-float\">Sweep</aside>\n"
        "</body></html>\n",
        encoding="utf-8",
    )

    # Decoys inside skipped directories and binary file — MUST NOT appear in results.
    (tmp_path / "node_modules" / "fake" / "index.css").write_text(".size-chip { color: red; }\n", encoding="utf-8")
    (tmp_path / ".git" / "config.css").write_text(".size-chip { color: blue; }\n", encoding="utf-8")
    (tmp_path / "artifacts" / "old.html").write_text('<div class="size-chip"></div>\n', encoding="utf-8")
    (tmp_path / "dist" / "bundle.css").write_text(".size-chip{height:10px}\n", encoding="utf-8")
    (tmp_path / ".venv" / "lib.js").write_text('const c = "size-chip";\n', encoding="utf-8")
    (tmp_path / "styles" / "binary.css").write_bytes(b"\x00\x01.size-chip\x00\x02")

    selectors = [
        ".size-chip",
        "#hero-cta",
        "aside.banner-float",
        "div.size-picker > button.size-chip:nth-of-type(1)",
    ]
    mapping = map_selectors_to_source(selectors, tmp_path, max_matches_per_selector=5)

    assert set(mapping.keys()) == set(selectors)

    # Verify .size-chip hits styles/checkout.css:4 and components/SizePicker.tsx:5 only.
    chip_hits = mapping[".size-chip"]
    assert all(isinstance(h, SourceLocation) for h in chip_hits)
    chip_pairs = {(h.file, h.line) for h in chip_hits}
    assert ("styles/checkout.css", 4) in chip_pairs
    assert ("components/SizePicker.tsx", 5) in chip_pairs
    for h in chip_hits:
        assert not h.file.startswith(("node_modules/", ".git/", "artifacts/", "dist/", ".venv/"))
        assert h.file != "styles/binary.css"
        # Dict-style access and to_dict() contract
        d = h.to_dict()
        assert set(d.keys()) == {"file", "line", "snippet", "token"}
        assert h["file"] == h.file and h["line"] == h.line

    # Verify #hero-cta hits components/SizePicker.tsx:8
    cta_hits = mapping["#hero-cta"]
    assert any(h.file == "components/SizePicker.tsx" and h.line == 8 for h in cta_hits)

    # Verify aside.banner-float hits pages/treasury.html:6 (exact element) and :3 (CSS rule)
    banner_hits = mapping["aside.banner-float"]
    banner_pairs = {(h.file, h.line) for h in banner_hits}
    assert ("pages/treasury.html", 6) in banner_pairs
    assert ("pages/treasury.html", 3) in banner_pairs

    # Verify complex nth-of-type selector still maps to .size-chip source lines.
    nested_hits = mapping["div.size-picker > button.size-chip:nth-of-type(1)"]
    assert any(h.file == "styles/checkout.css" and h.line == 4 for h in nested_hits)

    # Verify max_matches_per_selector cap and additional frontend extensions (.scss, .vue, .svelte, .js).
    (tmp_path / "styles" / "extra.scss").write_text(".size-chip { border-radius: 6px; }\n", encoding="utf-8")
    (tmp_path / "components" / "Picker.vue").write_text(
        '<template><button class="size-chip">M</button></template>\n', encoding="utf-8"
    )
    (tmp_path / "components" / "Picker.svelte").write_text(
        '<button class="size-chip">L</button>\n', encoding="utf-8"
    )
    capped = map_selectors_to_source([".size-chip"], tmp_path, max_matches_per_selector=2)
    assert len(capped[".size-chip"]) == 2
    uncapped = map_selectors_to_source([".size-chip"], tmp_path, max_matches_per_selector=10)
    matched_files = {h.file for h in uncapped[".size-chip"]}
    assert {"styles/checkout.css", "styles/extra.scss", "components/SizePicker.tsx", "components/Picker.vue", "components/Picker.svelte"}.issubset(matched_files)


# ---------------------------------------------------------------------------
# 4. Baseline-Aware PR Regression Diff Engine
# ---------------------------------------------------------------------------


def _make_legacy_hn_defects(count: int = 227) -> list[dict[str, Any]]:
    defects: list[dict[str, Any]] = []
    for idx in range(count):
        if idx < 115:
            cat = "wcag_contrast_fail"
            sel = f"tr#item-{idx} > td:nth-of-type(1) > span.rank"
            txt = f"{idx + 1}."
            sev = "critical"
        elif idx < 223:
            cat = "touch_target_under_44px"
            sel = f"tr#item-{idx} > td.subtext > a.age"
            txt = f"{idx} hours ago"
            sev = "major"
        else:
            cat = "element_overlap_collision"
            sel = f"tr#item-{idx} > td.votelinks"
            txt = "vote"
            sev = "critical"
        defects.append(
            {
                "id": f"d{(idx % 6) + 1}",
                "category": cat,
                "severity": sev,
                "viewport": "mobile",
                "bbox_1000": [20, min(950, 40 + (idx % 90) * 10), 120, min(990, 60 + (idx % 90) * 10)],
                "selector": sel,
                "text": txt,
                "explanation": f"Pre-existing legacy defect #{idx}",
            }
        )
    return defects


def test_fingerprint_resilient_to_small_bbox_jitter_and_sensitive_to_semantics() -> None:
    base = {
        "category": "wcag_contrast_fail",
        "selector": "div.card > p.kpi-delta",
        "viewport": "desktop",
        "text": "+4.2% vs last 30 days",
        "bbox_1000": [108, 228, 339, 252],
    }
    shifted = {
        **base,
        "bbox_1000": [112, 224, 343, 256],  # +/-4px coordinate shift
        "selector": "div.card>p.kpi-delta",  # combinator whitespace difference
        "text": "  +4.2%   vs last 30 days ",  # whitespace difference
    }
    different_cat = {**base, "category": "text_clipping_truncation"}
    different_vp = {**base, "viewport": "mobile"}
    different_sel = {**base, "selector": "div.card > p.other"}

    fp_base = make_defect_fingerprint(base)
    assert fp_base == make_defect_fingerprint(shifted)
    assert fp_base != make_defect_fingerprint(different_cat)
    assert fp_base != make_defect_fingerprint(different_vp)
    assert fp_base != make_defect_fingerprint(different_sel)


def test_baseline_pr_diff_handles_227_legacy_defects_and_catches_new_regression(
    tmp_path: Path,
) -> None:
    """On an unchanged legacy page with 227 defects (even with +/-4px shifts), PR diff must
    report 0 new regressions (exit_code=0). Introducing 1 new contrast/overflow bug must yield
    1 new regression (exit_code=1). Fixing pre-existing defects celebrates improvements.
    """
    legacy_defects = _make_legacy_hn_defects(227)
    baseline_path = tmp_path / ".pixelcritic" / "baseline.json"

    saved: BaselineSnapshot = save_baseline(
        baseline_path,
        legacy_defects,
        url="https://news.ycombinator.com",
        viewport="mobile",
    )
    assert baseline_path.is_file()
    raw_json = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert raw_json["schema_version"] == BASELINE_SCHEMA_VERSION
    assert raw_json["url"] == "https://news.ycombinator.com"
    assert raw_json["viewport"] == "mobile"
    assert saved.defect_count == 227

    loaded = load_baseline(baseline_path)
    assert loaded.defect_count == 227

    # 1. Unchanged legacy page with +/-4px coordinate jitter -> 0 new regressions, exit_code 0!
    jittered_current = []
    for d in legacy_defects:
        x1, y1, x2, y2 = d["bbox_1000"]
        jittered_current.append(
            {
                **d,
                "bbox_1000": [
                    max(0, x1 + 3),
                    max(0, y1 - 4),
                    min(1000, x2 + 3),
                    min(1000, y2 - 4),
                ],
            }
        )
    unchanged_diff: BaselineDiff = diff_against_baseline(jittered_current, loaded)
    assert len(unchanged_diff.new_defects) == 0
    assert len(unchanged_diff.existing_defects) == 227
    assert len(unchanged_diff.fixed_defects) == 0
    assert unchanged_diff.exit_code == 0

    # 2. PR introduces 1 new horizontal_overflow bug -> 1 new regression, exit_code 1!
    new_pr_bug = {
        "id": "d1",
        "category": "horizontal_overflow",
        "severity": "critical",
        "viewport": "mobile",
        "bbox_1000": [0, 300, 1000, 420],
        "selector": "section.new-pr-banner",
        "text": "Spring Release",
        "explanation": "New PR banner overflows 390px viewport by 140px.",
    }
    regressed_diff = diff_against_baseline(jittered_current + [new_pr_bug], loaded)
    assert len(regressed_diff.new_defects) == 1
    assert regressed_diff.new_defects[0]["selector"] == "section.new-pr-banner"
    assert len(regressed_diff.existing_defects) == 227
    assert regressed_diff.exit_code == 1

    # 3. PR fixes 3 legacy bugs with 0 regressions -> celebrate improvements, exit_code 0!
    improved_diff = diff_against_baseline(jittered_current[3:], loaded)
    assert len(improved_diff.new_defects) == 0
    assert len(improved_diff.fixed_defects) == 3
    assert len(improved_diff.existing_defects) == 224
    assert improved_diff.exit_code == 0

    # 4. Subjective taste categories are non-blocking by default, blocking when include_taste=True.
    taste_defects = [
        {
            "id": "d1",
            "category": "ai_slop_card_or_badge_confetti",
            "severity": "major",
            "viewport": "mobile",
            "bbox_1000": [20, 120, 360, 220],
            "selector": "div.promo-glow",
            "text": "AI Turbo",
            "explanation": "Neon glow box-shadow.",
        },
        {
            "id": "d2",
            "category": "weak_visual_hierarchy",
            "severity": "minor",
            "viewport": "mobile",
            "bbox_1000": [20, 240, 360, 300],
            "selector": "h2.subhead",
            "text": "Details",
            "explanation": "Subtle hierarchy drift.",
        },
    ]
    strict_ci_diff = diff_against_baseline(jittered_current + taste_defects, loaded)
    assert len(strict_ci_diff.new_defects) == 0
    assert len(strict_ci_diff.ignored_defects) == 2
    assert strict_ci_diff.exit_code == 0

    with_taste_diff = diff_against_baseline(
        jittered_current + taste_defects,
        loaded,
        include_taste=True,
    )
    assert len(with_taste_diff.new_defects) == 2
    assert len(with_taste_diff.ignored_defects) == 0
    assert with_taste_diff.exit_code == 1

    # Custom ignore_categories override
    custom_ignored_diff = diff_against_baseline(
        jittered_current + [new_pr_bug],
        loaded,
        ignore_categories={"horizontal_overflow"},
    )
    assert len(custom_ignored_diff.new_defects) == 0
    assert len(custom_ignored_diff.ignored_defects) == 1
    assert custom_ignored_diff.exit_code == 0


def test_baseline_supports_pydantic_and_oracle_defects_and_rejects_bad_schema(
    tmp_path: Path,
) -> None:
    """Baseline fingerprinting and diffing must seamlessly accept DefectItem (Pydantic)
    and DetectedDefect (oracle dataclass), and reject unsupported schema versions.
    """
    from pixelcritic.oracle.detector import DetectedDefect
    from pixelcritic.schema import CSSPatch, DefectItem

    oracle_defect = DetectedDefect(
        category="wcag_contrast_fail",
        severity="critical",
        viewport="mobile",
        bbox_1000=(20, 40, 200, 70),
        selector="p.ship-note",
        metric_value=1.28,
        threshold=4.5,
        higher_is_better=True,
        explanation="Contrast ratio 1.28:1 below 4.5:1.",
        element_signature="main>p.ship-note",
    )
    schema_defect = DefectItem(
        id="d1",
        category="wcag_contrast_fail",
        severity="critical",
        viewport="mobile",
        bbox_1000=(22, 42, 202, 72),
        selector="p.ship-note",
        explanation="Low contrast shipping note.",
        css_patch=CSSPatch(selector="p.ship-note", declarations={"color": "#111827"}),
    )

    assert make_defect_fingerprint(oracle_defect) == make_defect_fingerprint(schema_defect)

    bpath = tmp_path / "baseline.json"
    save_baseline(bpath, [oracle_defect], url="https://example.test", viewport="mobile")
    loaded = load_baseline(bpath)
    diff = diff_against_baseline([schema_defect], loaded)
    assert diff.exit_code == 0
    assert len(diff.new_defects) == 0
    assert len(diff.existing_defects) == 1
    assert "PASS" in diff.summary()

    bad_path = tmp_path / "bad_baseline.json"
    bad_path.write_text(json.dumps({"schema_version": "99.0", "entries": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported baseline schema_version"):
        load_baseline(bad_path)

