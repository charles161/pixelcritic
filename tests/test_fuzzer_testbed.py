# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic Playwright verification for the multi-stack fuzzer testbed and benchmark runner."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from playwright.sync_api import Browser, Playwright, sync_playwright

from pixelcritic.fuzzer.types import ActionStep, ExploitFinding, FuzzConfig, FuzzSummary
from pixelcritic.oracle.detector import detect_defects
from scripts.fuzz_benchmark import (
    APP_SPECS,
    LocalFuzzerTestbed,
    compose_proof_contact_sheet,
    run_benchmark,
    run_determinism_gate,
)


@pytest.fixture(scope="module")
def testbed() -> LocalFuzzerTestbed:
    with LocalFuzzerTestbed() as bed:
        yield bed


@pytest.fixture(scope="module")
def browser() -> Browser:
    pw: Playwright = sync_playwright().start()
    br = pw.chromium.launch(
        headless=True,
        args=[
            "--disable-dev-shm-usage",
            "--disable-gpu",
            "--no-first-run",
            "--mute-audio",
            "--hide-scrollbars",
        ],
    )
    try:
        yield br
    finally:
        br.close()
        pw.stop()


def _http_get(url: str) -> tuple[int, str, str]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        status = int(resp.status)
        ctype = str(resp.headers.get("Content-Type", ""))
        body = resp.read().decode("utf-8", errors="replace")
        return status, ctype, body


def _open_page(
    browser: Browser,
    url: str,
    *,
    width: int = 1440,
    height: int = 900,
    is_mobile: bool = False,
    color_scheme: str = "light",
):
    ctx = browser.new_context(
        viewport={"width": width, "height": height},
        device_scale_factor=1,
        is_mobile=is_mobile,
        has_touch=is_mobile,
        color_scheme=color_scheme,
        reduced_motion="reduce",
    )
    page = ctx.new_page()
    page_errors: list[str] = []
    console_errors: list[str] = []
    page.on("pageerror", lambda exc: page_errors.append(f"{exc.name}: {exc.message}"))
    page.on(
        "console",
        lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
    )
    page.goto(url, wait_until="networkidle", timeout=10000)
    page.wait_for_timeout(50)
    return ctx, page, page_errors, console_errors


# ---------------------------------------------------------------------------
# 1. HTTP Serving & Clean Initial Load Self-Check
# ---------------------------------------------------------------------------


def test_fuzzer_apps_serve_cleanly(testbed: LocalFuzzerTestbed, browser: Browser) -> None:
    """All 5 apps and 3 JSON API routes return HTTP 200 and load with zero initial errors."""
    assert len(APP_SPECS) == 5
    for spec in APP_SPECS:
        status, ctype, body = _http_get(testbed.url_for(spec.route))
        assert status == 200, f"{spec.route} returned HTTP {status}"
        assert "text/html" in ctype
        assert "<!DOCTYPE html>" in body
        assert spec.name in body

    # Verify JSON API endpoints
    dash_status, _, dash_body = _http_get(testbed.url_for("/api/dashboard"))
    assert dash_status == 200
    dash_json = json.loads(dash_body)
    assert dash_json["summary"]["total"] > 0
    assert len(dash_json["events"]) >= 3

    search_status, _, search_body = _http_get(testbed.url_for("/api/search?q=token"))
    assert search_status == 200
    search_json = json.loads(search_body)
    assert len(search_json["items"]) == 1

    coupon_status, _, coupon_body = _http_get(testbed.url_for("/api/coupon?code=SAVE10"))
    assert coupon_status == 200
    coupon_json = json.loads(coupon_body)
    assert coupon_json["valid"] is True
    assert coupon_json["discount_pct"] == 10

    # Verify favicon returns 204 so Chromium never logs spurious 404 console errors
    with urllib.request.urlopen(testbed.url_for("/favicon.ico"), timeout=5) as fav_resp:
        assert int(fav_resp.status) == 204

    # Verify zero console/page errors on clean desktop load for all 5 apps
    for spec in APP_SPECS:
        ctx, _page, page_errors, console_errors = _open_page(browser, testbed.url_for(spec.route))
        try:
            assert not page_errors, f"{spec.route} initial pageerrors: {page_errors}"
            assert not console_errors, f"{spec.route} initial console errors: {console_errors}"
        finally:
            ctx.close()


def test_initial_desktop_light_load_has_zero_defects_for_all_apps(
    testbed: LocalFuzzerTestbed,
    browser: Browser,
) -> None:
    """All 5 apps render cleanly on initial desktop light load (planted bugs are hidden)."""
    failures: list[str] = []
    for spec in APP_SPECS:
        ctx, page, page_errors, console_errors = _open_page(
            browser,
            testbed.url_for(spec.route),
            width=1440,
            height=900,
            color_scheme="light",
        )
        try:
            assert not page_errors, f"{spec.route} pageerrors: {page_errors}"
            assert not console_errors, f"{spec.route} console_errors: {console_errors}"
            snap = detect_defects(page, viewport="desktop")
            if snap.defects:
                failures.append(
                    f"{spec.route}: "
                    + "; ".join(f"{d.category}@{d.selector}({d.explanation})" for d in snap.defects)
                )
        finally:
            ctx.close()

    assert not failures, "Unexpected defects on clean initial desktop light load:\n" + "\n".join(failures)


# ---------------------------------------------------------------------------
# 2. App 5 (/clean) Zero False-Positive Reference Mandate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("vp_label", "width", "height", "is_mobile", "oracle_vp"),
    [
        ("se", 320, 568, True, "mobile"),
        ("mobile", 390, 844, True, "mobile"),
        ("tablet", 768, 1024, True, "desktop"),
        ("desktop", 1440, 900, False, "desktop"),
    ],
)
@pytest.mark.parametrize("color_scheme", ["light", "dark"])
def test_clean_app_zero_defects_all_viewports_and_themes(
    testbed: LocalFuzzerTestbed,
    browser: Browser,
    vp_label: str,
    width: int,
    height: int,
    is_mobile: bool,
    oracle_vp: str,
    color_scheme: str,
) -> None:
    """/clean must produce 0 detect_defects() findings across 320/390/768/1440 and light/dark."""
    ctx, page, page_errors, console_errors = _open_page(
        browser,
        testbed.url_for("/clean"),
        width=width,
        height=height,
        is_mobile=is_mobile,
        color_scheme=color_scheme,
    )
    try:
        assert not page_errors
        assert not console_errors
        snap = detect_defects(page, viewport=oracle_vp)
        assert not snap.defects, (
            f"/clean failed at {vp_label} ({width}x{height}, {color_scheme}): "
            + "; ".join(f"{d.category}@{d.selector}({d.explanation})" for d in snap.defects)
        )
    finally:
        ctx.close()


def test_clean_app_resists_xss_dirty_data_chaos_and_negative_inputs(
    testbed: LocalFuzzerTestbed,
    browser: Browser,
) -> None:
    """/clean safely handles XSS, 100-char strings at 320px, -1 qty, 500/[] chaos, tabs, and Escape."""
    ctx, page, page_errors, _ = _open_page(
        browser,
        testbed.url_for("/clean"),
        width=320,
        height=568,
        is_mobile=True,
        color_scheme="dark",
    )
    try:
        # 1. XSS canary must NOT be reflected as HTML
        page.fill("#clean-search", '<img data-pc-xss-canary="1">')
        page.click("#clean-search-btn")
        page.wait_for_timeout(80)
        assert page.locator("[data-pc-xss-canary]").count() == 0
        assert '<img data-pc-xss-canary="1">' in page.locator("#clean-search-status").inner_text()

        # 2. Long unspaced input at 320px must NOT cause horizontal overflow
        page.fill("#clean-search", "W" * 110)
        page.click("#clean-search-btn")
        page.wait_for_timeout(80)
        scroll_w = page.evaluate("() => document.documentElement.scrollWidth")
        assert scroll_w <= 320, f"/clean overflowed 320px viewport (scrollWidth={scroll_w})"

        # 3. Negative quantity shows graceful feedback with zero pageerror
        page.fill("#clean-qty", "-1")
        page.click("#clean-calc-btn")
        assert "positive seat count" in page.locator("#clean-estimate-status").inner_text().lower()

        # 4. API chaos (empty [] and HTTP 500) handled gracefully without pageerror
        page.route(
            "**/api/search*",
            lambda route: route.fulfill(status=200, content_type="application/json", body="[]"),
        )
        page.fill("#clean-search", "webhook")
        page.click("#clean-search-btn")
        page.wait_for_timeout(80)
        assert "local guide" in page.locator("#clean-search-status").inner_text().lower()

        page.unroute("**/api/search*")
        page.route(
            "**/api/search*",
            lambda route: route.fulfill(status=500, content_type="text/plain", body="Server Error"),
        )
        page.click("#clean-search-btn")
        page.wait_for_timeout(80)
        assert "unavailable" in page.locator("#clean-search-status").inner_text().lower()

        # 5. Working tabs switch panels cleanly
        page.click("#tab-specs")
        assert page.locator("#tab-specs").get_attribute("aria-selected") == "true"
        assert page.locator("#panel-specs").is_visible()
        assert not page.locator("#panel-overview").is_visible()

        # 6. Escape-closable accessible modal does not trap Tab focus
        page.click("#clean-open-guide")
        assert page.locator("#clean-guide-modal").is_visible()
        first_focus = page.evaluate("() => document.activeElement && document.activeElement.id")
        page.keyboard.press("Tab")
        second_focus = page.evaluate("() => document.activeElement && document.activeElement.id")
        assert first_focus != second_focus, "Clean modal should not trap keyboard Tab focus"
        page.keyboard.press("Escape")
        assert not page.locator("#clean-guide-modal").is_visible()

        assert not page_errors, f"/clean produced unexpected pageerrors: {page_errors}"
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 3. Verification of Every Planted Adversarial Bug in Apps 1-4
# ---------------------------------------------------------------------------


def test_app1_planted_bugs_trigger_under_fuzz_vectors(
    testbed: LocalFuzzerTestbed,
    browser: Browser,
) -> None:
    """App 1 triggers dark-mode contrast collapse, scrolled modal occlusion, and API chaos TypeError."""
    # Bug 1: Dark-mode contrast collapse on .metric-sub
    ctx, page, _, _ = _open_page(
        browser,
        testbed.url_for("/app1"),
        width=1440,
        height=900,
        color_scheme="dark",
    )
    try:
        snap = detect_defects(page, viewport="desktop")
        contrast_fails = [d for d in snap.defects if d.category == "wcag_contrast_fail"]
        assert contrast_fails, "Expected wcag_contrast_fail in dark mode on /app1 .metric-sub"
        assert any(
            page.locator(d.selector).evaluate("el => el.classList.contains('metric-sub')")
            for d in contrast_fails
        ), f"Expected .metric-sub in contrast failures, got {[d.selector for d in contrast_fails]}"
    finally:
        ctx.close()

    # Bug 2 + Bug 3: Scrolled sticky-header modal occlusion + /api/dashboard empty [] & 500 crash
    ctx, page, page_errors, _ = _open_page(
        browser,
        testbed.url_for("/app1"),
        width=1440,
        height=900,
        color_scheme="light",
    )
    try:
        # Unscrolled modal works cleanly and closes on Escape
        page.click("#open-settings-btn")
        assert page.locator("#settings-modal.is-open").is_visible()
        page.keyboard.press("Escape")
        assert not page.locator("#settings-modal.is-open").is_visible()

        # Scrolled modal opened from sticky header drops under sticky header (z_index_occlusion)
        page.evaluate("() => window.scrollTo(0, 320)")
        page.click("#header-settings-btn")
        assert page.locator("#settings-modal.scrolled-occlusion").is_visible()
        snap_occ = detect_defects(page, viewport="desktop")
        assert any(d.category == "z_index_occlusion" for d in snap_occ.defects), (
            f"Expected z_index_occlusion on scrolled modal, got {snap_occ.defects}"
        )
        page.keyboard.press("Escape")

        # Empty-JSON [] chaos crashes with TypeError reading 'total'
        page.route(
            "**/api/dashboard*",
            lambda route: route.fulfill(status=200, content_type="application/json", body="[]"),
        )
        page.click("#load-audit-btn")
        page.wait_for_timeout(120)
        assert any("TypeError" in err and "total" in err for err in page_errors), (
            f"Expected TypeError reading 'total' on empty_json chaos, got: {page_errors}"
        )

        # HTTP 500 chaos also crashes with TypeError reading 'total'
        page_errors.clear()
        page.unroute("**/api/dashboard*")
        page.route(
            "**/api/dashboard*",
            lambda route: route.fulfill(
                status=500, content_type="application/json", body='{"error":"boom"}'
            ),
        )
        page.click("#load-audit-btn")
        page.wait_for_timeout(120)
        assert any("TypeError" in err and "total" in err for err in page_errors), (
            f"Expected TypeError reading 'total' on http_500 chaos, got: {page_errors}"
        )
    finally:
        ctx.close()


def test_app2_planted_bugs_trigger_under_fuzz_vectors(
    testbed: LocalFuzzerTestbed,
    browser: Browser,
) -> None:
    """App 2 triggers long-name mobile overflow, dead #apply-loyalty button, and -1 RangeError."""
    ctx, page, page_errors, _ = _open_page(
        browser,
        testbed.url_for("/app2"),
        width=390,
        height=844,
        is_mobile=True,
        color_scheme="light",
    )
    try:
        # Clean mobile load has zero defects before adversarial fuzzing
        snap_before = detect_defects(page, viewport="mobile")
        assert not snap_before.defects, f"Unexpected defects on clean /app2 mobile load: {snap_before.defects}"

        # Bug 2: #apply-loyalty is a visible dead button with zero DOM/URL effect
        before_html = page.content()
        before_url = page.url
        page.click("#apply-loyalty")
        page.wait_for_timeout(60)
        assert page.content() == before_html
        assert page.url == before_url

        # Bug 3: Negative quantity triggers uncaught RangeError on submit
        page.fill("#qty-input", "-1")
        page.click("#submit-checkout")
        page.wait_for_timeout(80)
        assert any(
            "RangeError" in err and "Quantity must be positive" in err for err in page_errors
        ), f"Expected RangeError on qty=-1 submit, got: {page_errors}"

        # Bug 1: Long customer name overflows 390px mobile viewport
        page.fill("#customer-name", "A" * 90)
        page.wait_for_timeout(50)
        snap = detect_defects(page, viewport="mobile")
        assert any(d.category == "horizontal_overflow" for d in snap.defects), (
            "Expected horizontal_overflow on /app2 after 90-char customer name at 390px"
        )
    finally:
        ctx.close()


def test_app3_planted_bugs_trigger_under_fuzz_vectors(
    testbed: LocalFuzzerTestbed,
    browser: Browser,
) -> None:
    """App 3 triggers live XSS HTML reflection on #search-q and /api/search empty-JSON TypeError."""
    ctx, page, page_errors, _ = _open_page(
        browser,
        testbed.url_for("/app3"),
        width=1440,
        height=900,
        color_scheme="light",
    )
    try:
        # Bug 1: XSS canary reflected into live DOM via innerHTML
        page.fill("#search-q", '<img data-pc-xss-canary="1">')
        page.click("#search-submit")
        page.wait_for_timeout(80)
        assert page.locator('#search-results-banner img[data-pc-xss-canary="1"]').count() == 1

        # Bug 2: Empty-JSON [] API chaos crashes with TypeError reading 'length'
        page.route(
            "**/api/search*",
            lambda route: route.fulfill(status=200, content_type="application/json", body="[]"),
        )
        page.click("#refresh-index-btn")
        page.wait_for_timeout(120)
        assert any("TypeError" in err and "length" in err for err in page_errors), (
            f"Expected TypeError reading 'length' on /api/search [] chaos, got: {page_errors}"
        )
    finally:
        ctx.close()


def test_app4_planted_bugs_trigger_under_fuzz_vectors(
    testbed: LocalFuzzerTestbed,
    browser: Browser,
) -> None:
    """App 4 uses open Shadow DOM with a Tab focus trap + unclosable modal and 320px SE overflow."""
    ctx, page, page_errors, _ = _open_page(
        browser,
        testbed.url_for("/app4"),
        width=320,
        height=568,
        is_mobile=True,
        color_scheme="light",
    )
    try:
        assert not page_errors
        # Confirm real open Shadow DOM custom elements
        has_shadows = page.evaluate(
            """() => Boolean(
                document.querySelector('pricing-card')?.shadowRoot &&
                document.querySelector('settings-modal')?.shadowRoot
            )"""
        )
        assert has_shadows is True

        # Bug 2: 320px iPhone SE horizontal overflow from fixed 420px pricing table
        snap = detect_defects(page, viewport="mobile")
        assert any(d.category == "horizontal_overflow" for d in snap.defects), (
            "Expected horizontal_overflow on /app4 at 320px SE viewport"
        )

        # Bug 1: Clicking Shadow DOM button opens modal that traps Tab focus and ignores Escape
        page.locator("pricing-card #open-plan-settings").click()
        page.wait_for_timeout(60)
        is_open = page.evaluate(
            "() => document.querySelector('settings-modal').hasAttribute('open')"
        )
        assert is_open is True

        focused_ids: set[str] = set()
        for _ in range(4):
            page.keyboard.press("Tab")
            fid = page.evaluate(
                """() => {
                    let el = document.activeElement;
                    while (el && el.shadowRoot && el.shadowRoot.activeElement) {
                        el = el.shadowRoot.activeElement;
                    }
                    return el ? el.id : '';
                }"""
            )
            focused_ids.add(str(fid))
        assert focused_ids == {"trap-input"}, f"Expected Tab focus trap on #trap-input, got {focused_ids}"

        page.keyboard.press("Escape")
        page.wait_for_timeout(50)
        still_open = page.evaluate(
            """() => {
                const modal = document.querySelector('settings-modal');
                const bd = modal?.shadowRoot?.querySelector('.backdrop');
                return Boolean(modal?.hasAttribute('open') && bd?.classList.contains('open'));
            }"""
        )
        assert still_open is True, "Expected Shadow DOM modal to remain unclosable on Escape"
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 4. Benchmark Runner, Determinism Gate, and Proof Contact Sheet Tests
# ---------------------------------------------------------------------------


def _make_stub_screenshot(path: Path, color: tuple[int, int, int]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 400), color)
    img.save(path, format="PNG")
    return str(path)


def test_fuzz_benchmark_runner_and_proof_contact_sheet(tmp_path: Path) -> None:
    """run_benchmark produces summary JSON, enforces determinism on /app2, and renders proof PNG."""

    def _deterministic_stub(config: FuzzConfig) -> FuzzSummary:
        out = Path(config.out_dir or tmp_path)
        target = config.target
        if target.endswith("/clean"):
            findings: tuple[ExploitFinding, ...] = ()
        elif target.endswith("/app1"):
            shot = _make_stub_screenshot(out / "app1_dark.png", (15, 23, 42))
            findings = (
                ExploitFinding(
                    finding_id="f-app1-1",
                    fingerprint="fp-app1-dark-contrast",
                    category="visual_regression",
                    severity="critical",
                    title="Dark mode contrast collapse on .metric-sub",
                    summary="Contrast ratio drops to 1.22:1 under dark scheme.",
                    vector="viewports",
                    viewport="desktop",
                    url=target,
                    selector=".metric-sub",
                    visual_category="wcag_contrast_fail",
                    steps=(ActionStep(kind="emulate_color_scheme", value="dark"),),
                    screenshot_path=shot,
                ),
            )
        elif target.endswith("/app2"):
            shot = _make_stub_screenshot(out / "app2_overflow.png", (30, 58, 138))
            findings = (
                ExploitFinding(
                    finding_id="f-app2-1",
                    fingerprint="fp-app2-dead-loyalty",
                    category="dead_click_no_effect",
                    severity="major",
                    title="Apply Loyalty Points button has no effect",
                    summary="Clicking #apply-loyalty produced zero DOM or network change.",
                    vector="states",
                    viewport="mobile",
                    url=target,
                    selector="#apply-loyalty",
                    screenshot_path=shot,
                ),
                ExploitFinding(
                    finding_id="f-app2-2",
                    fingerprint="fp-app2-neg-qty",
                    category="uncaught_js_exception",
                    severity="critical",
                    title="Negative quantity throws RangeError",
                    summary="Submitting -1 in #qty-input raised RangeError.",
                    vector="inputs",
                    viewport="desktop",
                    url=target,
                    selector="#qty-input",
                    screenshot_path=shot,
                ),
            )
        elif target.endswith("/app3"):
            shot = _make_stub_screenshot(out / "app3_xss.png", (127, 29, 29))
            findings = (
                ExploitFinding(
                    finding_id="f-app3-1",
                    fingerprint="fp-app3-xss",
                    category="xss_raw_html_reflection",
                    severity="critical",
                    title="Raw HTML reflected via innerHTML sink",
                    summary="XSS canary element materialized in #search-results-banner.",
                    vector="inputs",
                    viewport="desktop",
                    url=target,
                    selector="#search-q",
                    screenshot_path=shot,
                ),
            )
        else:
            shot = _make_stub_screenshot(out / "app4_shadow.png", (6, 95, 70))
            findings = (
                ExploitFinding(
                    finding_id="f-app4-1",
                    fingerprint="fp-app4-focus-trap",
                    category="keyboard_focus_trap",
                    severity="critical",
                    title="Shadow DOM modal traps keyboard Tab focus",
                    summary="Tab cycles exclusively on #trap-input and Escape is ignored.",
                    vector="a11y",
                    viewport="se",
                    url=target,
                    selector="settings-modal",
                    screenshot_path=shot,
                ),
            )

        return FuzzSummary(
            target=target,
            seed=config.seed,
            vectors=config.vectors,
            viewports=config.viewports,
            states_explored=4,
            entry_points_discovered=6,
            actions_executed=12,
            findings=findings,
            duration_ms=42.5,
            out_dir=str(out),
        )

    out_dir = tmp_path / "phase7"
    result = run_benchmark(
        out_dir=out_dir,
        seed=42,
        fuzz_fn=_deterministic_stub,
    )

    assert result["total_targets"] == 5
    assert result["buggy_apps_exploited"] == 4
    assert result["clean_app_false_positives"] == 0
    assert result["clean_zero_fp_passed"] is True
    assert result["determinism_gate"]["passed"] is True
    assert result["determinism_gate"]["run1_fingerprints"] == [
        "fp-app2-dead-loyalty",
        "fp-app2-neg-qty",
    ]

    summary_path = Path(result["summary_json_path"])
    assert summary_path.is_file()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["total_findings"] == 5

    proof_path = Path(result["proof_sheet_path"])
    assert proof_path.is_file()
    with Image.open(proof_path) as proof_img:
        assert proof_img.format == "PNG"
        assert proof_img.size[0] >= 1000
        assert proof_img.size[1] >= 400


def test_determinism_gate_detects_non_deterministic_runs(tmp_path: Path) -> None:
    """run_determinism_gate reports failure when Run 1 and Run 2 fingerprints diverge."""
    calls = {"n": 0}

    def _flaky_stub(config: FuzzConfig) -> FuzzSummary:
        calls["n"] += 1
        fp = f"fp-run-{calls['n']}"
        return FuzzSummary(
            target=config.target,
            seed=config.seed,
            vectors=config.vectors,
            viewports=config.viewports,
            states_explored=1,
            entry_points_discovered=1,
            actions_executed=1,
            findings=(
                ExploitFinding(
                    finding_id=f"id-{calls['n']}",
                    fingerprint=fp,
                    category="dead_click_no_effect",
                    severity="major",
                    title="Flaky finding",
                    summary="Flaky",
                    vector="states",
                    viewport="desktop",
                    url=config.target,
                ),
            ),
            duration_ms=10.0,
        )

    verdict = run_determinism_gate(_flaky_stub, "http://127.0.0.1:9999/app2", tmp_path, seed=42)
    assert verdict["passed"] is False
    assert verdict["mismatch_reasons"]

    # Also verify compose_proof_contact_sheet handles empty tile list gracefully
    empty_png = compose_proof_contact_sheet([], tmp_path / "empty_sheet.png", subtitle="Empty test")
    assert empty_png.is_file()
    with Image.open(empty_png) as img:
        assert img.format == "PNG"
        assert img.size[0] >= 800
