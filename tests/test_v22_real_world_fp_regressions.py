# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Poteto regression tests locking in real-world false-positive & repro-parity fixes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from pixelcritic.fuzzer.oracle import (
    capture_click_probe_state,
    detect_differential_visual_exploits,
    evaluate_click_effect,
    read_click_probe_state,
)
from pixelcritic.fuzzer.repro import export_repros
from pixelcritic.fuzzer.runner import _new_context_and_page
from pixelcritic.fuzzer.types import ActionStep, ExploitFinding
from pixelcritic.oracle.detector import detect_defects


def test_real_world_oracle_false_positive_guards(tmp_path: Path) -> None:
    """Verify closed <details>, .sr-only, wrapped inline <a>, nested nav dropdown, sticky scroll, align-items:end, and transparent flyout wrapper produce 0 FPs."""
    html_path = tmp_path / "modern_patterns.html"
    html_path.write_text(
        """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Modern Web Patterns</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, sans-serif; color: #111827; background: #ffffff; }
    header.topbar {
      position: sticky; top: 0; z-index: 50; height: 64px;
      background: #ffffff; border-bottom: 1px solid #cbd5e1;
      display: flex; align-items: center; justify-content: space-between; padding: 0 20px;
    }
    header.topbar nav { display: flex; align-items: center; gap: 16px; position: relative; }
    details.dropdown { position: relative; }
    details.dropdown > ul {
      position: absolute; top: 100%; right: 0; z-index: 99;
      margin: 0; padding: 8px; list-style: none; width: 140px;
      background: #ffffff; border: 1px solid #cbd5e1; box-shadow: 0 6px 18px rgba(0,0,0,0.12);
    }
    details.dropdown > ul li a { display: block; padding: 12px 10px; color: #111827; text-decoration: none; }
    .sr-only {
      position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
      overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
    }
    main { max-width: 960px; margin: 0 auto; padding: 24px 20px 800px; }
    .sec-head {
      display: grid; grid-template-columns: 1fr 1fr; gap: 24px; align-items: end; margin-bottom: 24px;
    }
    .sec-head h1 { margin: 0; font-size: 32px; line-height: 1.15; }
    .sec-head p { margin: 0; font-size: 16px; }
    .cards { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 24px; }
    .card { border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; background: #f8fafc; }
    .inline-wrap { max-width: 190px; line-height: 1.5; margin-bottom: 24px; }
    .inline-wrap a { display: inline; color: #1d4ed8; }
    .flyout-host { position: relative; margin-bottom: 24px; }
    .flyout-wrap { position: absolute; left: 0; top: 0; z-index: 1; background: transparent; }
    .collapse-inner {
      background: #ffffff; color: #111827; padding: 12px 16px; width: 180px;
      border-radius: 8px; box-shadow: 0 8px 24px rgba(0,0,0,0.18);
    }
    .kpi-under { padding: 16px; background: #ffffff; border: 1px solid #cbd5e1; width: 220px; }
  </style>
</head>
<body>
  <header class="topbar">
    <a href="#top" style="font-weight:700;color:#111827;text-decoration:none;padding:12px 0;">Brand</a>
    <nav aria-label="Primary">
      <a href="#docs" style="padding:12px 8px;color:#111827;text-decoration:none;">Docs</a>
      <details class="dropdown" open>
        <summary style="padding:12px 8px;cursor:pointer;">Theme</summary>
        <ul>
          <li><a href="#auto">Auto</a></li>
          <li><a href="#light">Light</a></li>
          <li><a href="#dark">Dark</a></li>
        </ul>
      </details>
    </nav>
  </header>
  <main id="top">
    <span class="sr-only">Skip directly to application main workspace content</span>
    <div class="sec-head">
      <h1>Architectural Overview<br>Two-Line Heading</h1>
      <p>Short right-aligned caption aligned to bottom edge.</p>
    </div>
    <div class="cards">
      <div class="card">
        <h3>Card One</h3>
        <details>
          <summary style="padding:10px 0;cursor:pointer;">Technical details</summary>
          <p style="height:260px;margin:12px 0;">Hidden closed details body that must not project phantom overlap geometry onto lower cards in Chromium 131+.</p>
        </details>
      </div>
      <div class="card">
        <h3>Card Two</h3>
        <p>Clean neighboring card with zero visual overlap.</p>
      </div>
    </div>
    <div class="inline-wrap">
      <a href="#demo">Demo (Extended Configuration Label)</a>,
      <a href="#source">Source (Extended Configuration Label)</a>
    </div>
    <div class="flyout-host">
      <div class="kpi-under">KPI Value $40,000</div>
      <div class="flyout-wrap">
        <div class="collapse-inner">
          <div>Colors</div>
          <div>Borders</div>
        </div>
      </div>
    </div>
    <div role="group" aria-label="View mode" style="display:flex;gap:8px;margin-bottom:16px;">
      <button id="active-seg" type="button" aria-pressed="true" style="padding:12px 16px;">Selected Mode</button>
      <button id="inactive-seg" type="button" aria-pressed="false" style="padding:12px 16px;">Alternate Mode</button>
    </div>
    <p id="lower-para" style="margin-top:120px;">Normal flow paragraph below fold.</p>
  </main>
</body>
</html>
""",
        encoding="utf-8",
    )
    uri = html_path.resolve().as_uri()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            page = ctx.new_page()
            page.goto(uri, wait_until="load")

            # 1. Closed <details>, .sr-only, wrapped inline <a>, nested nav dropdown, align-items:end, transparent flyout
            snap = detect_defects(page, viewport="desktop")
            cats = [(d.category, d.selector) for d in snap.defects]
            assert not any(c == "element_overlap_collision" for c, _ in cats), f"Unexpected overlap FPs: {cats}"
            assert not any(c == "nav_wrap_break" for c, _ in cats), f"Unexpected nav_wrap_break FP: {cats}"
            assert not any(c == "text_clipping_truncation" for c, _ in cats), f"Unexpected sr-only clip FP: {cats}"
            assert not any(c == "baseline_grid_misalignment" for c, _ in cats), f"Unexpected align-items:end FP: {cats}"

            # 2. Differential visual exploit filter must exempt open details.dropdown > ul from z_index_occlusion
            diff_findings = detect_differential_visual_exploits(
                page, viewport="desktop", baseline_snapshot=None, url=uri
            )
            occ_findings = [f for f in diff_findings if f.visual_category == "z_index_occlusion"]
            assert not occ_findings, f"Expected open dropdown/flyout exempted from z_index_occlusion, got: {[(f.selector, f.summary) for f in occ_findings]}"

            # 3. Scrolling normal-flow content past sticky top header must not raise z_index_occlusion FP
            page.evaluate("window.scrollTo(0, 220)")
            page.wait_for_timeout(40)
            snap_scrolled = detect_defects(page, viewport="desktop")
            scrolled_occ = [
                (d.selector, d.explanation)
                for d in snap_scrolled.defects
                if d.category == "z_index_occlusion" and "topbar" in (d.explanation or "").lower()
            ]
            assert not scrolled_occ, f"Sticky topbar scroll-past should not trigger z_index_occlusion: {scrolled_occ}"

            # 4. Already-active grouped aria-pressed="true" segmented control must be ineligible for dead_click_no_effect
            page.evaluate("window.scrollTo(0, 0)")
            before = capture_click_probe_state(page, "#active-seg")
            page.locator("#active-seg").click()
            after = read_click_probe_state(page, "#active-seg")
            click_eval = evaluate_click_effect(before, after, selector="#active-seg")
            assert click_eval["eligible"] is False
            assert click_eval["is_dead_click"] is False
            ctx.close()
        finally:
            browser.close()


def test_real_world_oracle_paired_positive_control_recall(tmp_path: Path) -> None:
    """Paired positive-control (broken) tests proving FP guards preserve recall on genuine bugs."""
    broken_html = tmp_path / "paired_positive_controls.html"
    broken_html.write_text(
        """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Paired Positive Controls</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, sans-serif; color: #111827; background: #ffffff; }
    header.topbar {
      position: sticky; top: 0; z-index: 100; height: 64px; width: 100%;
      background: #ffffff; border-bottom: 1px solid #cbd5e1;
      display: flex; align-items: center; justify-content: space-between; padding: 0 20px;
    }
    nav#broken-nav {
      display: flex; flex-wrap: wrap; width: 220px; gap: 10px;
      background: #f8fafc; padding: 6px 8px;
    }
    nav#broken-nav a {
      color: #111827; text-decoration: none; padding: 6px 8px; white-space: nowrap;
    }
    main { max-width: 960px; margin: 0 auto; padding: 24px 20px 1200px; }
    details#expanded-broken { margin-bottom: 24px; padding: 12px; border: 1px solid #cbd5e1; }
    #overlap-a { margin: 8px 0 0; line-height: 24px; background: #f8fafc; }
    #overlap-b { margin: -22px 0 0; line-height: 24px; }
    #clipped-cta {
      width: 92px; overflow: hidden; white-space: nowrap;
      padding: 10px 8px; background: #0f172a; color: #ffffff; border: 0; border-radius: 6px;
      margin-bottom: 16px; display: block;
    }
    #occluded-fixed-modal {
      position: fixed; top: 20px; left: 160px; width: 340px; height: 180px; z-index: 10;
      background: #ffffff; border: 1px solid #94a3b8; padding: 16px;
      box-shadow: 0 10px 24px rgba(0, 0, 0, 0.16);
    }
    #occluded-fixed-modal h2 { margin: 0 0 10px; font-size: 20px; }
  </style>
</head>
<body>
  <header class="topbar">
    <a href="#top" style="font-weight:700;color:#111827;text-decoration:none;">Brand</a>
    <nav id="broken-nav" aria-label="Broken Horizontal Nav">
      <a href="#home">Home</a>
      <a href="#products">Products</a>
      <a href="#pricing">Pricing</a>
      <a href="#docs">Docs</a>
      <a href="#support">Support</a>
    </nav>
  </header>
  <main id="top">
    <details id="expanded-broken" open>
      <summary>Expanded section</summary>
      <p id="overlap-a">Expanded details line colliding with sibling below.</p>
      <p id="overlap-b">Genuinely overlapping sibling inside open details.</p>
    </details>

    <button id="clipped-cta" type="button">Start Enterprise Free Trial Now</button>

    <div class="plain-segmented" style="display:flex;gap:8px;margin-bottom:16px;">
      <button id="plain-seg-active" type="button" aria-pressed="true" style="padding:10px 14px;">Day</button>
      <button id="plain-seg-inactive" type="button" aria-pressed="false" style="padding:10px 14px;">Week</button>
    </div>

    <button id="broken-mute" type="button" aria-pressed="true" style="padding:12px 16px;">Mute</button>
  </main>

  <div id="occluded-fixed-modal" role="dialog" aria-modal="true" aria-label="Status">
    <h2 id="modal-heading">Fixed Modal Under Sticky Header</h2>
    <p>Top heading sits behind the 64px sticky topbar.</p>
  </div>
</body>
</html>
""",
        encoding="utf-8",
    )
    uri = broken_html.resolve().as_uri()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            page = ctx.new_page()
            page.goto(uri, wait_until="load")

            snap = detect_defects(page, viewport="desktop")
            cats = {d.category for d in snap.defects}

            # 1. Expanded <details open> with genuine overlapping siblings -> element_overlap_collision DETECTED
            assert "element_overlap_collision" in cats, (
                f"Expected element_overlap_collision inside <details open>, got: {[(d.category, d.selector) for d in snap.defects]}"
            )

            # 2. Genuinely wrapped horizontal <nav> -> nav_wrap_break DETECTED
            assert "nav_wrap_break" in cats, (
                f"Expected nav_wrap_break on wrapped <nav>, got: {[(d.category, d.selector) for d in snap.defects]}"
            )

            # 3. Genuinely clipped visible primary button (without .sr-only) -> text_clipping_truncation DETECTED
            clip_sels = [d.selector for d in snap.defects if d.category == "text_clipping_truncation"]
            assert any("clipped-cta" in s for s in clip_sels), (
                f"Expected text_clipping_truncation on #clipped-cta, got: {clip_sels}"
            )

            # 4. Fixed modal (top: 20px) occluded under 64px sticky header EVEN AT scrollY = 200 -> z_index_occlusion DETECTED
            page.evaluate("window.scrollTo(0, 200)")
            page.wait_for_timeout(40)
            assert page.evaluate("window.scrollY") >= 180
            snap_scrolled = detect_defects(page, viewport="desktop")
            occ_scrolled = [d for d in snap_scrolled.defects if d.category == "z_index_occlusion"]
            assert occ_scrolled, (
                f"Expected z_index_occlusion on fixed modal behind sticky header at scrollY=200, "
                f"got: {[(d.category, d.selector) for d in snap_scrolled.defects]}"
            )
            diff_scrolled = detect_differential_visual_exploits(
                page, viewport="desktop", baseline_snapshot=None, url=uri
            )
            assert any(f.visual_category == "z_index_occlusion" for f in diff_scrolled), (
                "Differential visual detector must also preserve fixed-modal sticky-header z_index_occlusion!"
            )

            # 5. Standalone broken <button aria-pressed="true">Mute</button> -> eligible=True & is_dead_click=True!
            page.evaluate("window.scrollTo(0, 0)")
            before_mute = capture_click_probe_state(page, "#broken-mute")
            page.locator("#broken-mute").click()
            after_mute = read_click_probe_state(page, "#broken-mute")
            mute_eval = evaluate_click_effect(before_mute, after_mute, selector="#broken-mute")
            assert mute_eval["eligible"] is True, f"Standalone toggle must remain eligible, got: {mute_eval}"
            assert mute_eval["is_dead_click"] is True, f"Broken standalone Mute toggle must report dead click, got: {mute_eval}"

            # Confirm sibling-grouped segmented button without role="group" is still exempted cleanly
            before_seg = capture_click_probe_state(page, "#plain-seg-active")
            page.locator("#plain-seg-active").click()
            after_seg = read_click_probe_state(page, "#plain-seg-active")
            seg_eval = evaluate_click_effect(before_seg, after_seg, selector="#plain-seg-active")
            assert seg_eval["eligible"] is False
            assert seg_eval["is_dead_click"] is False
            ctx.close()

            # 6. Runner DPR parity: mobile=2, desktop=1 (matching exported repros 1:1)
            d_ctx, d_page = _new_context_and_page(
                browser, viewport_key="desktop", timeout_ms=5000, allow_network=False
            )
            m_ctx, m_page = _new_context_and_page(
                browser, viewport_key="mobile", timeout_ms=5000, allow_network=False
            )
            try:
                assert d_page.evaluate("window.devicePixelRatio") == 1
                assert m_page.evaluate("window.devicePixelRatio") == 2
            finally:
                d_ctx.close()
                m_ctx.close()
        finally:
            browser.close()


def test_repro_mobile_and_reduced_motion_context_parity(tmp_path: Path) -> None:
    """Exported repros must include reduced_motion='reduce' and mobile is_mobile/has_touch so real bugs reproduce standalone."""
    # 1) Reduced-motion-only ReferenceError bug (like a real OS Reduce Motion crash)
    rm_html = tmp_path / "reduced_motion_bug.html"
    rm_html.write_text(
        """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body>
  <canvas id="hero"></canvas>
  <script>
    'use strict';
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      undeclaredRatio = window.devicePixelRatio || 1;
    }
  </script>
</body>
</html>
""",
        encoding="utf-8",
    )
    rm_uri = rm_html.resolve().as_uri()
    rm_finding = ExploitFinding(
        finding_id="PC-RM-001",
        fingerprint="rm_fp_001",
        category="uncaught_js_exception",
        severity="critical",
        title="Reduced-motion startup crash",
        summary="ReferenceError: undeclaredRatio is not defined",
        vector="states",
        viewport="desktop",
        url=rm_uri,
        selector="",
        minimal_steps=(ActionStep(kind="goto", value=rm_uri),),
    )
    exported_rm = export_repros([rm_finding], rm_uri, tmp_path / "repros_rm")
    py_path = Path(exported_rm[0].repro_py_path or "")
    ts_path = Path(exported_rm[0].repro_ts_path or "")
    assert '"reduced_motion": "reduce"' in py_path.read_text(encoding="utf-8")
    assert "reducedMotion: 'reduce'" in ts_path.read_text(encoding="utf-8")
    proc_rm = subprocess.run([sys.executable, str(py_path)], capture_output=True, text=True, timeout=30)
    assert proc_rm.returncode != 0, "Exported repro must catch reduced-motion-only ReferenceError!"
    assert "undeclaredRatio" in (proc_rm.stdout + proc_rm.stderr)

    # 2) Missing <meta name="viewport"> mobile overflow bug (reproduces ONLY with is_mobile=True)
    mv_html = tmp_path / "missing_viewport.html"
    mv_html.write_text(
        """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><style>body{margin:0;padding:16px;font-family:sans-serif;}</style></head>
<body><main><h1>Missing viewport meta tag</h1><p>Falls back to 980px desktop layout on real phones.</p></main></body>
</html>
""",
        encoding="utf-8",
    )
    mv_uri = mv_html.resolve().as_uri()
    mv_finding = ExploitFinding(
        finding_id="PC-MV-001",
        fingerprint="mv_fp_001",
        category="visual_regression",
        severity="critical",
        title="Missing viewport meta causes 980px mobile layout",
        summary="Document scrollWidth (980px) exceeds viewport (390px) by 590px.",
        vector="viewports",
        viewport="mobile",
        url=mv_uri,
        selector="main",
        visual_category="horizontal_overflow",
        minimal_steps=(
            ActionStep(kind="set_viewport", value="mobile", meta={"width": 390, "height": 844}),
            ActionStep(kind="goto", value=mv_uri),
        ),
    )
    exported_mv = export_repros([mv_finding], mv_uri, tmp_path / "repros_mv")
    mv_py = Path(exported_mv[0].repro_py_path or "")
    mv_ts = Path(exported_mv[0].repro_ts_path or "")
    assert '"is_mobile": True' in mv_py.read_text(encoding="utf-8")
    assert "isMobile: true" in mv_ts.read_text(encoding="utf-8")
    proc_mv = subprocess.run([sys.executable, str(mv_py)], capture_output=True, text=True, timeout=30)
    assert proc_mv.returncode != 0, "Exported mobile repro must reproduce missing-viewport-meta 980px overflow!"
