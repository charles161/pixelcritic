# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic tests for trace minimization, runnable Playwright repros, and HTML bug reels."""

from __future__ import annotations

import ast
import base64
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from pixelcritic.fuzzer.repro import (
    export_repros,
    generate_python_repro,
    generate_typescript_repro,
    minimize_exploit_steps,
    render_html_bug_reel,
    render_summary_markdown,
    write_fuzz_artifacts,
)
from pixelcritic.fuzzer.types import (
    ActionStep,
    BugCategory,
    ExploitFinding,
    FuzzSummary,
    NetworkChaosProfile,
)

# Valid 1x1 dark-slate PNG for offline screenshot embedding/linking checks.
_TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _make_finding(
    *,
    finding_id: str = "PC-FUZZ-001",
    category: BugCategory = "uncaught_js_exception",
    severity: str = "critical",
    title: str = "Unhandled TypeError on coupon submit",
    summary: str = "Submitting CRASH triggers an unhandled TypeError.",
    vector: str = "inputs",
    viewport: str = "desktop",
    url: str = "http://127.0.0.1:4173/",
    selector: str = "#apply-btn",
    visual_category: str = "",
    steps: tuple[ActionStep, ...] = (),
    minimal_steps: tuple[ActionStep, ...] = (),
    chaos_profile: NetworkChaosProfile | None = None,
    screenshot_path: str | None = None,
    source_locations: list[dict[str, object]] | None = None,
    evidence: dict[str, object] | None = None,
) -> ExploitFinding:
    return ExploitFinding(
        finding_id=finding_id,
        fingerprint=f"fp-{finding_id.lower()}",
        category=category,
        severity=severity,  # type: ignore[arg-type]
        title=title,
        summary=summary,
        vector=vector,
        viewport=viewport,
        url=url,
        selector=selector,
        visual_category=visual_category,
        evidence=dict(evidence or {}),
        steps=steps,
        minimal_steps=minimal_steps,
        chaos_profile=chaos_profile or NetworkChaosProfile(),
        screenshot_path=screenshot_path,
        source_locations=list(source_locations or []),
        occurrence_count=2,
    )


# ---------------------------------------------------------------------------
# 1. Deterministic Delta-Debugging Trace Minimizer
# ---------------------------------------------------------------------------


def test_minimize_six_step_trace_to_exact_three_steps_deterministically() -> None:
    s1 = ActionStep(kind="goto", value="http://127.0.0.1:4173/", meta={"step": 1})
    s2 = ActionStep(kind="click", selector="#tab-about", meta={"noise": True})
    s3 = ActionStep(kind="click", selector="#tab-pricing", meta={"noise": True})
    s4 = ActionStep(kind="fill", selector="#coupon", value="CRASH", payload_id="js_crash")
    s5 = ActionStep(kind="click", selector="#faq-toggle", meta={"noise": True})
    s6 = ActionStep(kind="click", selector="#apply-btn", meta={"trigger": True})
    trace = (s1, s2, s3, s4, s5, s6)

    calls = 0

    def reproduces(candidate: tuple[ActionStep, ...] | list[ActionStep]) -> bool:
        nonlocal calls
        calls += 1
        kinds_and_selectors = [(st.kind, st.selector, st.value) for st in candidate]
        return (
            ("goto", "", "http://127.0.0.1:4173/") in kinds_and_selectors
            and ("fill", "#coupon", "CRASH") in kinds_and_selectors
            and ("click", "#apply-btn", "") in kinds_and_selectors
        )

    minimized_a = minimize_exploit_steps(trace, reproduces, max_trials=16)
    first_calls = calls
    calls = 0
    minimized_b = minimize_exploit_steps(trace, reproduces, max_trials=16)

    assert minimized_a == (s1, s4, s6)
    assert minimized_b == minimized_a
    assert first_calls <= 16
    assert calls == first_calls


def test_minimize_six_step_trace_with_four_noise_clicks_to_two_steps() -> None:
    s1 = ActionStep(kind="goto", value="http://127.0.0.1:4173/")
    noise = tuple(ActionStep(kind="click", selector=f"#noise-{i}") for i in range(4))
    trigger = ActionStep(kind="click", selector="#boom")
    trace = (s1, *noise, trigger)

    calls = 0

    def reproduces(candidate: tuple[ActionStep, ...] | list[ActionStep]) -> bool:
        nonlocal calls
        calls += 1
        return s1 in candidate and trigger in candidate

    minimized = minimize_exploit_steps(trace, reproduces, max_trials=16)
    assert minimized == (s1, trigger)
    assert calls <= 4


def test_minimize_preserves_required_setup_and_drops_redundant_setup() -> None:
    s_goto = ActionStep(kind="goto", value="http://127.0.0.1:4173/")
    s_vp = ActionStep(kind="set_viewport", value="mobile", meta={"width": 390, "height": 844})
    s_dark = ActionStep(kind="emulate_color_scheme", value="dark")
    s_chaos = ActionStep(kind="network_chaos", value="http_500", selector="**/api/*")
    s_noise = ActionStep(kind="scroll", value="400")
    s_click = ActionStep(kind="click", selector="#open-menu")
    trace = (s_goto, s_vp, s_dark, s_chaos, s_noise, s_click)

    def reproduces(candidate: tuple[ActionStep, ...] | list[ActionStep]) -> bool:
        return s_goto in candidate and s_vp in candidate and s_click in candidate

    minimized = minimize_exploit_steps(trace, reproduces, max_trials=16)
    assert minimized == (s_goto, s_vp, s_click)


def test_minimize_edge_cases_and_max_trials_strict_bound() -> None:
    assert minimize_exploit_steps([], lambda _c: True) == ()

    single = (ActionStep(kind="goto", value="http://127.0.0.1:4173/"),)
    single_calls = 0

    def fail_if_called(_c: tuple[ActionStep, ...] | list[ActionStep]) -> bool:
        nonlocal single_calls
        single_calls += 1
        return True

    assert minimize_exploit_steps(single, fail_if_called) == single
    assert single_calls == 0

    many = tuple(ActionStep(kind="click", selector=f"#btn-{i}", meta={"i": i}) for i in range(8))
    never_calls = 0

    def never_reproduces(_c: tuple[ActionStep, ...] | list[ActionStep]) -> bool:
        nonlocal never_calls
        never_calls += 1
        return False

    assert minimize_exploit_steps(many, never_reproduces, max_trials=5) == many
    assert never_calls <= 5

    zero_calls = 0

    def count_zero(_c: tuple[ActionStep, ...] | list[ActionStep]) -> bool:
        nonlocal zero_calls
        zero_calls += 1
        return True

    assert minimize_exploit_steps(many, count_zero, max_trials=0) == many
    assert zero_calls == 0


def test_minimize_setup_only_crash_and_twelve_step_ddmin() -> None:
    s_goto = ActionStep(kind="goto", value="http://127.0.0.1:4173/")
    s_extra = ActionStep(kind="click", selector="#extra")
    assert minimize_exploit_steps((s_goto, s_extra), lambda cand: s_goto in cand) == (s_goto,)

    steps_12 = (
        s_goto,
        *(ActionStep(kind="click", selector=f"#noise-{i}") for i in range(4)),
        ActionStep(kind="fill", selector="#secret", value="boom"),
        *(ActionStep(kind="click", selector=f"#noise-after-{i}") for i in range(5)),
        ActionStep(kind="click", selector="#trigger"),
    )
    key_fill = steps_12[5]
    key_click = steps_12[11]
    minimized = minimize_exploit_steps(
        steps_12,
        lambda cand: s_goto in cand and key_fill in cand and key_click in cand,
        max_trials=16,
    )
    assert minimized == (s_goto, key_fill, key_click)


# ---------------------------------------------------------------------------
# 2. Standalone Python & TypeScript Repro Generation
# ---------------------------------------------------------------------------


def _all_action_steps() -> tuple[ActionStep, ...]:
    return (
        ActionStep(kind="set_viewport", value="mobile", meta={"width": 390, "height": 844}),
        ActionStep(kind="emulate_color_scheme", value="dark"),
        ActionStep(kind="network_chaos", value="http_500", selector="**/api/**"),
        ActionStep(kind="goto", value="http://127.0.0.1:4173/checkout"),
        ActionStep(kind="set_zoom", value="1.5"),
        ActionStep(kind="set_rtl", value="rtl"),
        ActionStep(kind="fill", selector='input[name="q"]', value='O\'Brien "quote"\n<script>1</script>'),
        ActionStep(kind="select", selector="#country", value="US"),
        ActionStep(kind="inject_dirty_data", selector=".card-title", value="A" * 80),
        ActionStep(kind="click", selector="#primary-cta"),
        ActionStep(kind="double_click", selector="#qty-plus"),
        ActionStep(kind="submit", selector="#checkout-form"),
        ActionStep(kind="press", selector="#search", value="Enter"),
        ActionStep(kind="scroll", value="bottom"),
        ActionStep(kind="keyboard_tab_probe", value="6"),
    )


ALL_CATEGORIES: tuple[BugCategory, ...] = (
    "uncaught_js_exception",
    "console_error",
    "http_5xx_crash",
    "unhandled_network_failure",
    "dead_click_no_effect",
    "keyboard_focus_trap",
    "modal_unclosable",
    "xss_raw_html_reflection",
    "broken_asset_404",
    "visual_regression",
)


@pytest.mark.parametrize("category", ALL_CATEGORIES)
def test_python_and_typescript_repros_valid_for_every_category_and_action_kind(
    category: BugCategory,
) -> None:
    steps = _all_action_steps()
    finding = _make_finding(
        finding_id=f"PC-{category}",
        category=category,
        title=f"Bug in {category}\nwith malicious # comment & 'quotes' <script>x</script>",
        summary="Line 1\nLine 2 with </script>",
        selector="#hero-img" if category == "broken_asset_404" else "#target-el",
        visual_category="horizontal_overflow" if category == "visual_regression" else "",
        steps=(ActionStep(kind="click", selector="#should-not-be-used-when-minimal-present"),),
        minimal_steps=steps,
        chaos_profile=NetworkChaosProfile(kind="http_500", url_pattern="**/api/**", label="api-500"),
    )

    py_code = generate_python_repro(finding, "http://127.0.0.1:4173/checkout")
    ts_code = generate_typescript_repro(finding, "http://127.0.0.1:4173/checkout")

    # Python code MUST parse as completely valid Python AST.
    ast.parse(py_code)
    assert "from playwright.sync_api import sync_playwright" in py_code
    assert "#should-not-be-used-when-minimal-present" not in py_code
    assert 'if __name__ == "__main__":' in py_code

    # TypeScript code MUST have exact Playwright test markers & no Python imports.
    assert "import { test, expect } from '@playwright/test';" in ts_code
    assert "test(" in ts_code
    assert "#should-not-be-used-when-minimal-present" not in ts_code
    assert "from playwright.sync_api" not in ts_code
    assert "pixelcritic.oracle" not in ts_code

    # Every action kind must appear in both outputs.
    for py_marker in (
        "set_viewport_size",
        "emulate_media",
        "page.route(",
        "page.goto(",
        ".fill(",
        ".select_option(",
        ".click(",
        ".dblclick(",
        ".press(",
        'keyboard.press("Tab")',
    ):
        assert py_marker in py_code, f"Missing {py_marker!r} in Python repro for {category}"

    for ts_marker in (
        "setViewportSize",
        "emulateMedia",
        "page.route(",
        "page.goto(",
        ".fill(",
        ".selectOption(",
        ".click(",
        ".dblclick(",
        ".press(",
        "keyboard.press('Tab')",
    ):
        assert ts_marker in ts_code, f"Missing {ts_marker!r} in TS repro for {category}"

    # Category-specific assertion contracts.
    if category == "uncaught_js_exception":
        assert 'page.on("pageerror"' in py_code
        assert "assert not page_errors" in py_code
        assert "page.on('pageerror'" in ts_code
    elif category == "console_error":
        assert 'page.on("console"' in py_code
        assert "assert not console_errors" in py_code
        assert "page.on('console'" in ts_code
    elif category == "http_5xx_crash":
        assert 'page.on("response"' in py_code
        assert "assert not server_5xx" in py_code
        assert "page.on('response'" in ts_code
    elif category == "xss_raw_html_reflection":
        assert 'data-pc-xss-canary="1"' in py_code
        assert "__pc_xss_fired" in py_code
        assert 'data-pc-xss-canary="1"' in ts_code
        assert "__pc_xss_fired" in ts_code
    elif category == "broken_asset_404":
        assert "naturalWidth" in py_code
        assert "naturalWidth > 0" in py_code
        assert "naturalWidth > 0" in ts_code
    elif category == "visual_regression":
        assert "pixelcritic.oracle.detector" in py_code
        assert "detect_defects" in py_code
        assert "scrollWidth" in ts_code
    elif category == "dead_click_no_effect":
        assert "before_state" in py_code and "after_state" in py_code
        assert "beforeState" in ts_code and "afterState" in ts_code
    elif category == "keyboard_focus_trap":
        assert "_tab_trace" in py_code
        assert "tabTrace" in ts_code
    elif category == "modal_unclosable":
        assert "is_visible()" in py_code
        assert "toBeHidden()" in ts_code


def test_export_repros_writes_files_and_populates_paths(tmp_path: Path) -> None:
    finding = _make_finding(
        finding_id="PC-001",
        category="console_error",
        title="Checkout API error",
        steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/"),),
    )
    repros_dir = tmp_path / "repros"
    updated = export_repros([finding], "http://127.0.0.1:4173/", repros_dir)

    assert len(updated) == 1
    out = updated[0]
    assert out.repro_py_path is not None
    assert out.repro_ts_path is not None

    py_path = Path(out.repro_py_path)
    ts_path = Path(out.repro_ts_path)
    assert py_path.is_file()
    assert ts_path.is_file()
    assert py_path.name.startswith("test_repro_01_") and py_path.suffix == ".py"
    assert ts_path.name.startswith("repro_01_") and ts_path.name.endswith(".spec.ts")
    ast.parse(py_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 3. LIVE EXECUTION CHECK: Run Exported Python Repro Against Buggy & Fixed HTML
# ---------------------------------------------------------------------------


def test_live_python_repro_fails_on_buggy_html_and_passes_when_fixed(tmp_path: Path) -> None:
    html_file = tmp_path / "coupon_app.html"
    buggy_html = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Coupon Demo</title></head>
<body>
  <main>
    <input id="coupon" type="text" placeholder="Enter coupon" />
    <button id="apply-btn" type="button">Apply</button>
    <p id="status"></p>
  </main>
  <script>
    document.getElementById("apply-btn").addEventListener("click", () => {
      const code = document.getElementById("coupon").value;
      if (code === "CRASH") {
        const broken = null;
        broken.applyDiscount();
      }
      document.getElementById("status").textContent = "Applied: " + code;
    });
  </script>
</body>
</html>
"""
    fixed_html = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Coupon Demo</title></head>
<body>
  <main>
    <input id="coupon" type="text" placeholder="Enter coupon" />
    <button id="apply-btn" type="button">Apply</button>
    <p id="status"></p>
  </main>
  <script>
    document.getElementById("apply-btn").addEventListener("click", () => {
      const code = document.getElementById("coupon").value;
      document.getElementById("status").textContent = "Applied: " + code;
    });
  </script>
</body>
</html>
"""
    html_file.write_text(buggy_html, encoding="utf-8")
    target_uri = html_file.resolve().as_uri()

    finding = _make_finding(
        finding_id="PC-LIVE-001",
        category="uncaught_js_exception",
        severity="critical",
        title="Coupon CRASH triggers uncaught TypeError",
        url=target_uri,
        selector="#apply-btn",
        steps=(
            ActionStep(kind="goto", value=target_uri),
            ActionStep(kind="click", selector="#status"),
            ActionStep(kind="fill", selector="#coupon", value="CRASH"),
            ActionStep(kind="click", selector="#apply-btn"),
        ),
        minimal_steps=(
            ActionStep(kind="goto", value=target_uri),
            ActionStep(kind="fill", selector="#coupon", value="CRASH"),
            ActionStep(kind="click", selector="#apply-btn"),
        ),
    )

    exported = export_repros([finding], target_uri, tmp_path / "repros")
    repro_py = Path(exported[0].repro_py_path or "")
    assert repro_py.is_file()
    ast.parse(repro_py.read_text(encoding="utf-8"))

    # Run against BUGGY HTML -> MUST fail with AssertionError!
    buggy_run = subprocess.run(
        [sys.executable, str(repro_py)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert buggy_run.returncode != 0, f"Expected failure on buggy HTML, stdout={buggy_run.stdout}"
    assert "AssertionError" in buggy_run.stderr, f"Expected AssertionError, got:\n{buggy_run.stderr}"

    # Fix the bug in-place -> re-running the exact same repro MUST pass (exit 0)!
    html_file.write_text(fixed_html, encoding="utf-8")
    fixed_run = subprocess.run(
        [sys.executable, str(repro_py)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert fixed_run.returncode == 0, (
        f"Expected exit 0 after fix, got {fixed_run.returncode}\n"
        f"STDOUT:\n{fixed_run.stdout}\nSTDERR:\n{fixed_run.stderr}"
    )


def test_live_python_repro_xss_fails_then_passes(tmp_path: Path) -> None:
    html_file = tmp_path / "search_xss.html"
    payload = '<img data-pc-xss-canary="1" src="x" onerror="window.__pc_xss_fired=1">'

    vuln_html = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Search</title></head>
<body>
  <input id="q" type="text" />
  <button id="go" type="button">Go</button>
  <div id="out"></div>
  <script>
    document.getElementById("go").addEventListener("click", () => {
      document.getElementById("out").innerHTML = document.getElementById("q").value;
    });
  </script>
</body>
</html>
"""
    safe_html = vuln_html.replace(".innerHTML =", ".textContent =")
    html_file.write_text(vuln_html, encoding="utf-8")
    target_uri = html_file.resolve().as_uri()

    finding = _make_finding(
        finding_id="PC-LIVE-XSS",
        category="xss_raw_html_reflection",
        severity="critical",
        title="Reflected HTML injection in search output",
        url=target_uri,
        selector="#out",
        minimal_steps=(
            ActionStep(kind="goto", value=target_uri),
            ActionStep(kind="fill", selector="#q", value=payload, payload_id="xss_img_canary"),
            ActionStep(kind="click", selector="#go"),
        ),
    )

    exported = export_repros([finding], target_uri, tmp_path / "repros_xss")
    repro_py = Path(exported[0].repro_py_path or "")

    vuln_run = subprocess.run(
        [sys.executable, str(repro_py)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert vuln_run.returncode != 0
    assert "AssertionError" in vuln_run.stderr

    html_file.write_text(safe_html, encoding="utf-8")
    safe_run = subprocess.run(
        [sys.executable, str(repro_py)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert safe_run.returncode == 0, safe_run.stderr


def test_live_python_repro_broken_image_and_visual_regression_fail_then_pass(
    tmp_path: Path,
) -> None:
    # 1) broken_asset_404 live check
    img_html = tmp_path / "broken_img.html"
    broken_markup = """<!doctype html>
<html lang="en"><body><img id="hero-img" src="missing_asset_404.png" alt="Hero" /></body></html>
"""
    valid_data_uri = "data:image/png;base64," + base64.b64encode(_TINY_PNG_BYTES).decode("ascii")
    fixed_markup = (
        f'<!doctype html><html lang="en"><body>'
        f'<img id="hero-img" src="{valid_data_uri}" alt="Hero" /></body></html>'
    )
    img_html.write_text(broken_markup, encoding="utf-8")
    img_uri = img_html.resolve().as_uri()

    img_finding = _make_finding(
        finding_id="PC-LIVE-IMG",
        category="broken_asset_404",
        severity="major",
        title="Hero image returns 404",
        url=img_uri,
        selector="#hero-img",
        minimal_steps=(ActionStep(kind="goto", value=img_uri),),
    )
    img_repro = Path(export_repros([img_finding], img_uri, tmp_path / "repros_img")[0].repro_py_path or "")

    r_broken = subprocess.run([sys.executable, str(img_repro)], capture_output=True, text=True, timeout=60, check=False)
    assert r_broken.returncode != 0 and "AssertionError" in r_broken.stderr

    img_html.write_text(fixed_markup, encoding="utf-8")
    r_fixed = subprocess.run([sys.executable, str(img_repro)], capture_output=True, text=True, timeout=60, check=False)
    assert r_fixed.returncode == 0, r_fixed.stderr

    # 2) visual_regression live check via pixelcritic.oracle.detector
    vis_html = tmp_path / "overflow.html"
    overflow_markup = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><style>body{margin:0} .wide{width:900px;height:120px;background:#111;color:#fff;}</style></head>
<body><main><div class="wide">Way too wide for mobile viewport</div></main></body>
</html>
"""
    clean_markup = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><style>body{margin:0} .wide{max-width:100%;height:120px;background:#111;color:#fff;}</style></head>
<body><main><div class="wide">Clean responsive block</div></main></body>
</html>
"""
    vis_html.write_text(overflow_markup, encoding="utf-8")
    vis_uri = vis_html.resolve().as_uri()

    vis_finding = _make_finding(
        finding_id="PC-LIVE-VIS",
        category="visual_regression",
        severity="major",
        title="Mobile horizontal overflow",
        viewport="mobile",
        url=vis_uri,
        selector=".wide",
        visual_category="horizontal_overflow",
        minimal_steps=(
            ActionStep(kind="set_viewport", value="mobile", meta={"width": 390, "height": 844}),
            ActionStep(kind="goto", value=vis_uri),
        ),
    )
    vis_repro = Path(export_repros([vis_finding], vis_uri, tmp_path / "repros_vis")[0].repro_py_path or "")

    r_vis_fail = subprocess.run([sys.executable, str(vis_repro)], capture_output=True, text=True, timeout=60, check=False)
    assert r_vis_fail.returncode != 0 and "AssertionError" in r_vis_fail.stderr

    vis_html.write_text(clean_markup, encoding="utf-8")
    r_vis_pass = subprocess.run([sys.executable, str(vis_repro)], capture_output=True, text=True, timeout=60, check=False)
    assert r_vis_pass.returncode == 0, r_vis_pass.stderr


# ---------------------------------------------------------------------------
# 4. Repair Brief (SUMMARY.md), Offline XSS-Safe HTML Bug Reel & Artifacts
# ---------------------------------------------------------------------------


def test_write_fuzz_artifacts_and_offline_xss_safe_bug_reel(tmp_path: Path) -> None:
    out_dir = tmp_path / "fuzz_out"
    shots_dir = out_dir / "screenshots"
    shots_dir.mkdir(parents=True)
    shot_file = shots_dir / "bug_02.png"
    shot_file.write_bytes(_TINY_PNG_BYTES)

    xss_title = 'XSS via <script>window.__xss_pwn=1</script> & <img src=x onerror="window.__xss_pwn=2">'
    xss_payload = '<img data-pc-xss-canary="1" src=x onerror="window.__xss_pwn=3"></script><svg onload=window.__xss_pwn=4>'

    f1 = _make_finding(
        finding_id="PC-001",
        category="xss_raw_html_reflection",
        severity="critical",
        title=xss_title,
        summary="Raw HTML reflected: </script><svg onload=alert(1)>",
        vector="inputs",
        viewport="desktop",
        url="http://127.0.0.1:4173/search",
        selector='input[name="q"]',
        steps=(
            ActionStep(kind="goto", value="http://127.0.0.1:4173/search"),
            ActionStep(kind="click", selector="#noise"),
            ActionStep(kind="fill", selector='input[name="q"]', value=xss_payload, payload_id="xss_canary"),
            ActionStep(kind="click", selector="#submit"),
        ),
        minimal_steps=(
            ActionStep(kind="goto", value="http://127.0.0.1:4173/search"),
            ActionStep(kind="fill", selector='input[name="q"]', value=xss_payload, payload_id="xss_canary"),
            ActionStep(kind="click", selector="#submit"),
        ),
        source_locations=[
            {"file": "src/components/SearchBar.tsx", "line": 42, "snippet": "el.innerHTML = query;", "token": "q"}
        ],
        evidence={"payload": xss_payload, "canary_count": 1},
    )
    f2 = _make_finding(
        finding_id="PC-002",
        category="visual_regression",
        severity="major",
        title="Horizontal overflow on 390px mobile viewport",
        summary="Pricing card overflows viewport by 48px.",
        vector="viewports",
        viewport="mobile",
        url="http://127.0.0.1:4173/pricing",
        selector=".pricing-grid",
        visual_category="horizontal_overflow",
        screenshot_path=str(shot_file),
        minimal_steps=(
            ActionStep(kind="set_viewport", value="mobile", meta={"width": 390, "height": 844}),
            ActionStep(kind="goto", value="http://127.0.0.1:4173/pricing"),
        ),
        source_locations=[
            {"file": "src/styles/pricing.css", "line": 18, "snippet": ".pricing-grid { width: 438px; }", "token": ".pricing-grid"}
        ],
    )
    f3 = _make_finding(
        finding_id="PC-003",
        category="dead_click_no_effect",
        severity="minor",
        title="Footer export button produces no state change",
        summary="Clicking #export-csv caused zero DOM, URL, or network change.",
        vector="states",
        viewport="desktop",
        url="http://127.0.0.1:4173/pricing",
        selector="#export-csv",
        minimal_steps=(
            ActionStep(kind="goto", value="http://127.0.0.1:4173/pricing"),
            ActionStep(kind="click", selector="#export-csv"),
        ),
    )

    summary = FuzzSummary(
        target="http://127.0.0.1:4173/",
        seed=1337,
        vectors=("states", "inputs", "viewports"),
        viewports=("desktop", "mobile"),
        states_explored=12,
        entry_points_discovered=29,
        actions_executed=54,
        findings=(f1, f2, f3),
        duration_ms=4285.5,
    )

    written = write_fuzz_artifacts(summary, out_dir)

    assert written.out_dir == str(out_dir)
    assert written.report_json_path is not None and Path(written.report_json_path).is_file()
    assert written.summary_md_path is not None and Path(written.summary_md_path).is_file()
    assert written.report_html_path is not None and Path(written.report_html_path).is_file()
    assert len(written.findings) == 3
    for f in written.findings:
        assert f.repro_py_path and Path(f.repro_py_path).is_file()
        assert f.repro_ts_path and Path(f.repro_ts_path).is_file()

    # Validate report.json
    report_data = json.loads(Path(written.report_json_path).read_text(encoding="utf-8"))
    assert report_data["seed"] == 1337
    assert report_data["total_findings"] == 3
    assert report_data["counts_by_severity"] == {"critical": 1, "major": 1, "minor": 1}

    # Validate SUMMARY.md
    md = Path(written.summary_md_path).read_text(encoding="utf-8")
    assert "pixelcritic fuzz" in md
    assert "--seed 1337" in md
    assert "src/components/SearchBar.tsx:42" in md
    assert "src/styles/pricing.css:18" in md
    assert "test_repro_01_" in md
    assert "repro_01_" in md

    # Validate report.html: 100% offline & strictly XSS-escaped!
    html = Path(written.report_html_path).read_text(encoding="utf-8")
    assert not re.search(r"<script[^>]+src\s*=\s*['\"]https?://", html, re.IGNORECASE)
    assert not re.search(r"<link[^>]+href\s*=\s*['\"]https?://", html, re.IGNORECASE)
    assert not re.search(r"@import\s+url\(['\"]?https?://", html, re.IGNORECASE)

    # Raw XSS tags MUST NEVER appear unescaped!
    assert "<script>window.__xss_pwn=1</script>" not in html
    assert '<img src=x onerror="window.__xss_pwn=2">' not in html
    assert "<svg onload=" not in html
    # Escaped payload text MUST be safely visible!
    assert "&lt;script&gt;window.__xss_pwn=1&lt;/script&gt;" in html

    # Check key editorial bug reel elements
    assert "screenshots/bug_02.png" in html
    assert "src/components/SearchBar.tsx:42" in html
    assert "1337" in html
    assert "States Explored" in html
    assert "Entry Points" in html

    # LIVE Chromium verification of report.html: 0 JS errors, 0 XSS execution, working filters & tabs!
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            reel_errors: list[str] = []
            page.on("pageerror", lambda e: reel_errors.append(str(e)))
            page.goto(Path(written.report_html_path).resolve().as_uri(), wait_until="domcontentloaded")

            assert not reel_errors, f"Bug reel JS error(s): {reel_errors}"
            assert page.evaluate("() => window.__xss_pwn || 0") == 0
            assert page.locator(".bug-card").count() == 3

            # Filter to Critical only
            page.locator('[data-filter-severity="critical"]').click()
            visible_after_critical = page.evaluate(
                "() => Array.from(document.querySelectorAll('.bug-card')).filter(el => !el.hidden).length"
            )
            assert visible_after_critical == 1

            # Reset to All
            page.locator('[data-filter-severity="all"]').click()
            visible_all = page.evaluate(
                "() => Array.from(document.querySelectorAll('.bug-card')).filter(el => !el.hidden).length"
            )
            assert visible_all == 3

            # Switch first card code tab to TypeScript
            first_card = page.locator(".bug-card").first
            first_card.locator('[data-code-tab="ts"]').click()
            ts_panel_visible = first_card.locator('[data-code-panel="ts"]').is_visible()
            py_panel_visible = first_card.locator('[data-code-panel="py"]').is_visible()
            assert ts_panel_visible is True
            assert py_panel_visible is False
        finally:
            browser.close()


def test_write_fuzz_artifacts_zero_findings_clean_state(tmp_path: Path) -> None:
    summary = FuzzSummary(
        target="http://127.0.0.1:4173/",
        seed=42,
        vectors=("states", "inputs"),
        viewports=("desktop",),
        states_explored=8,
        entry_points_discovered=14,
        actions_executed=32,
        findings=(),
        duration_ms=980.0,
    )
    out_dir = tmp_path / "clean_run"
    written = write_fuzz_artifacts(summary, out_dir)

    md = render_summary_markdown(written)
    assert "0" in md
    html_path = render_html_bug_reel(written, out_dir / "custom_report.html")
    assert html_path.is_file()
    html = html_path.read_text(encoding="utf-8")
    assert "All Clear" in html or "0 Exploits" in html


def test_html_bug_reel_embeds_external_screenshot_and_blocks_remote_image_urls(
    tmp_path: Path,
) -> None:
    external_png = tmp_path / "outside_shot.png"
    external_png.write_bytes(_TINY_PNG_BYTES)

    f_ext = _make_finding(
        finding_id="PC-EXT",
        category="visual_regression",
        severity="major",
        title="External screenshot check",
        screenshot_path=str(external_png),
        minimal_steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/"),),
    )
    f_remote = _make_finding(
        finding_id="PC-REM",
        category="console_error",
        severity="minor",
        title="Remote screenshot URL must be blocked",
        screenshot_path="https://evil.example/pixel.png",
        minimal_steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/"),),
    )
    summary = FuzzSummary(
        target="http://127.0.0.1:4173/",
        seed=7,
        vectors=("viewports", "states"),
        viewports=("desktop",),
        states_explored=3,
        entry_points_discovered=5,
        actions_executed=9,
        findings=(f_ext, f_remote),
        duration_ms=410.0,
    )

    out_dir = tmp_path / "isolated_report_dir"
    written = write_fuzz_artifacts(summary, out_dir)
    html = Path(written.report_html_path or "").read_text(encoding="utf-8")

    assert "data:image/png;base64," in html
    assert "https://evil.example/pixel.png" not in html
