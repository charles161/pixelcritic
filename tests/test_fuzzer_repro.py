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
    EvidenceLevel,
    ExploitFinding,
    FindingClassification,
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
    occurrence_count: int = 2,
    evidence_level: EvidenceLevel = "observed",
    classification: FindingClassification = "newly_discovered_state",
    component_group: str = "",
    sample_selectors: tuple[str, ...] = (),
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
        occurrence_count=occurrence_count,
        evidence_level=evidence_level,
        classification=classification,
        component_group=component_group,
        sample_selectors=sample_selectors,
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
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>body{margin:0} .wide{width:900px;height:120px;background:#111;color:#fff;}</style></head>
<body><main><div class="wide">Way too wide for mobile viewport</div></main></body>
</html>
"""
    clean_markup = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>body{margin:0} .wide{max-width:100%;height:120px;background:#111;color:#fff;}</style></head>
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


# ---------------------------------------------------------------------------
# 5. Discovery-vs-Export Parity & Verified Evidence Contracts (Astra P0 Checks)
# ---------------------------------------------------------------------------


def test_repro_target_url_env_override_and_storage_state_support(tmp_path: Path) -> None:
    """Exported Py & TS repros must honor PIXELCRITIC_TARGET_URL and optional storage_state."""
    app_a = tmp_path / "app_a.html"
    app_b = tmp_path / "app_b.html"
    app_a.write_text(
        "<!doctype html><html><body><p>Original</p><script>throw new Error('BUG_A');</script></body></html>",
        encoding="utf-8",
    )
    app_b.write_text(
        "<!doctype html><html><body><p id='auth'></p>"
        "<script>"
        "const tok = localStorage.getItem('pc_auth_token') || '';"
        "document.getElementById('auth').textContent = tok;"
        "if (tok !== 'verified-session') { throw new Error('AUTH_MISSING'); }"
        "</script></body></html>",
        encoding="utf-8",
    )
    storage_file = tmp_path / "auth_state.json"
    storage_file.write_text(
        json.dumps(
            {
                "cookies": [],
                "origins": [
                    {
                        "origin": "null",
                        "localStorage": [{"name": "pc_auth_token", "value": "verified-session"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    finding = _make_finding(
        finding_id="PC-ENV-001",
        category="uncaught_js_exception",
        title="Target URL override & storage state check",
        url=app_a.resolve().as_uri(),
        minimal_steps=(ActionStep(kind="goto", value=app_a.resolve().as_uri()),),
        evidence={
            "error": "Error: BUG_A",
            "storage_state_path": str(storage_file),
        },
    )

    py_code = generate_python_repro(finding, app_a.resolve().as_uri())
    ts_code = generate_typescript_repro(finding, app_a.resolve().as_uri())
    ast.parse(py_code)

    assert 'os.environ.get("PIXELCRITIC_TARGET_URL"' in py_code
    assert "process.env.PIXELCRITIC_TARGET_URL" in ts_code
    assert "PIXELCRITIC_STORAGE_STATE" in py_code
    assert "PIXELCRITIC_STORAGE_STATE" in ts_code
    assert "storage_state" in py_code
    assert "storageState" in ts_code

    # Live check: override PIXELCRITIC_TARGET_URL to app_b with an HTTP server so storage_state origin works!
    import http.server
    import os
    import threading

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = app_b.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        http_url = f"http://127.0.0.1:{port}/"
        http_storage = tmp_path / "http_auth_state.json"
        http_storage.write_text(
            json.dumps(
                {
                    "cookies": [],
                    "origins": [
                        {
                            "origin": f"http://127.0.0.1:{port}",
                            "localStorage": [{"name": "pc_auth_token", "value": "verified-session"}],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        repro_py = Path(export_repros([finding], app_a.resolve().as_uri(), tmp_path / "repros_env")[0].repro_py_path or "")

        env = dict(os.environ)
        env["PIXELCRITIC_TARGET_URL"] = http_url
        env["PIXELCRITIC_STORAGE_STATE"] = str(http_storage)
        res = subprocess.run(
            [sys.executable, str(repro_py)],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
            check=False,
        )
        assert res.returncode == 0, f"Override + storage_state failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    finally:
        server.shutdown()
        server.server_close()


def test_dirty_data_repro_executes_real_dom_stress_not_literal_mode_string(tmp_path: Path) -> None:
    """inject_dirty_data('long_copy'|'extreme_numbers'|'rtl_flip') must emit real DOM mutators, never literal mode names."""
    for mode in ("long_copy", "extreme_numbers", "rtl_flip"):
        finding = _make_finding(
            finding_id=f"PC-DIRTY-{mode}",
            category="visual_regression",
            visual_category="horizontal_overflow",
            title=f"Layout breaks under {mode}",
            viewport="mobile",
            url="http://127.0.0.1:4173/",
            selector=".badge",
            minimal_steps=(
                ActionStep(kind="set_viewport", value="mobile", meta={"width": 390, "height": 844}),
                ActionStep(kind="goto", value="http://127.0.0.1:4173/"),
                ActionStep(kind="inject_dirty_data", value=mode, vector="dirty_data"),
            ),
        )
        py_code = generate_python_repro(finding, "http://127.0.0.1:4173/")
        ts_code = generate_typescript_repro(finding, "http://127.0.0.1:4173/")
        ast.parse(py_code)

        # NEVER write literal "long_copy" / "extreme_numbers" / "rtl_flip" as textContent!
        assert "el.textContent = val" not in py_code
        assert "el.textContent = val" not in ts_code
        assert "Erweiterte Konfigurationsbeschreibung" in py_code
        assert "Erweiterte Konfigurationsbeschreibung" in ts_code
        assert "$9,999,999.99" in py_code
        assert "$9,999,999.99" in ts_code
        assert "rtl" in py_code and "rtl" in ts_code

    # Live execution: long_copy must expand a button's text so fixed-width mobile layout overflows!
    html_file = tmp_path / "dirty_overflow.html"
    buggy_html = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>
  body { margin: 0; font-family: sans-serif; }
  .pill-btn { font-size: 18px; white-space: nowrap; display: inline-block; padding: 14px 20px; }
</style></head>
<body><main><button class="pill-btn" type="button">Save workspace billing settings</button></main></body>
</html>
"""
    fixed_html = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>
  body { margin: 0; font-family: sans-serif; }
  .pill-btn { font-size: 18px; max-width: 100%; overflow-wrap: anywhere; white-space: normal; padding: 14px 20px; }
</style></head>
<body><main><button class="pill-btn" type="button">Save workspace billing settings</button></main></body>
</html>
"""
    html_file.write_text(buggy_html, encoding="utf-8")
    target_uri = html_file.resolve().as_uri()
    live_finding = _make_finding(
        finding_id="PC-DIRTY-LIVE",
        category="visual_regression",
        visual_category="horizontal_overflow",
        title="Button overflows mobile viewport under long_copy",
        viewport="mobile",
        url=target_uri,
        selector=".pill-btn",
        minimal_steps=(
            ActionStep(kind="set_viewport", value="mobile", meta={"width": 390, "height": 844}),
            ActionStep(kind="goto", value=target_uri),
            ActionStep(kind="inject_dirty_data", value="long_copy", vector="dirty_data"),
        ),
    )
    repro_py = Path(export_repros([live_finding], target_uri, tmp_path / "repros_dirty")[0].repro_py_path or "")

    r_fail = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_fail.returncode != 0 and "AssertionError" in r_fail.stderr

    html_file.write_text(fixed_html, encoding="utf-8")
    r_pass = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_pass.returncode == 0, r_pass.stderr


def test_modal_unclosable_repro_asserts_visible_precondition_before_escape(tmp_path: Path) -> None:
    """modal_unclosable Py & TS repros must assert modal visibility BEFORE Escape so tests never pass vacuously."""
    finding = _make_finding(
        finding_id="PC-MODAL-001",
        category="modal_unclosable",
        severity="critical",
        title="Settings modal ignores Escape",
        url="http://127.0.0.1:4173/",
        selector="#settings-modal",
        minimal_steps=(
            ActionStep(kind="goto", value="http://127.0.0.1:4173/"),
            ActionStep(kind="click", selector="#open-modal"),
        ),
    )
    py_code = generate_python_repro(finding, "http://127.0.0.1:4173/")
    ts_code = generate_typescript_repro(finding, "http://127.0.0.1:4173/")
    ast.parse(py_code)

    # Visibility assertion MUST appear strictly BEFORE pressing Escape in BOTH Python and TypeScript!
    assert "to_be_visible" in py_code
    assert py_code.index("to_be_visible") < py_code.index('keyboard.press("Escape")')
    assert "toBeVisible" in ts_code
    assert ts_code.index("toBeVisible") < ts_code.index("keyboard.press('Escape')")

    # Live verification:
    # 1) Vacuous failure test: if modal NEVER opens, exported Python repro MUST FAIL (not pass vacuously!)
    modal_html = tmp_path / "modal.html"
    never_opens_html = """<!doctype html>
<html lang="en"><body>
  <button id="open-modal" type="button">Open</button>
  <div id="settings-modal" role="dialog" style="display:none">Modal body</div>
</body></html>
"""
    unclosable_html = """<!doctype html>
<html lang="en"><body>
  <button id="open-modal" type="button">Open</button>
  <div id="settings-modal" role="dialog" style="display:none">Modal body</div>
  <script>
    document.getElementById("open-modal").addEventListener("click", () => {
      document.getElementById("settings-modal").style.display = "block";
    });
  </script>
</body></html>
"""
    closable_html = """<!doctype html>
<html lang="en"><body>
  <button id="open-modal" type="button">Open</button>
  <div id="settings-modal" role="dialog" style="display:none">Modal body</div>
  <script>
    const m = document.getElementById("settings-modal");
    document.getElementById("open-modal").addEventListener("click", () => { m.style.display = "block"; });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") m.style.display = "none"; });
  </script>
</body></html>
"""
    modal_uri = modal_html.resolve().as_uri()
    live_finding = _make_finding(
        finding_id="PC-MODAL-LIVE",
        category="modal_unclosable",
        severity="critical",
        title="Settings modal ignores Escape",
        url=modal_uri,
        selector="#settings-modal",
        minimal_steps=(
            ActionStep(kind="goto", value=modal_uri),
            ActionStep(kind="click", selector="#open-modal"),
        ),
    )
    repro_py = Path(export_repros([live_finding], modal_uri, tmp_path / "repros_modal")[0].repro_py_path or "")

    modal_html.write_text(never_opens_html, encoding="utf-8")
    r_vacuous = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_vacuous.returncode != 0, "Modal repro MUST fail if modal never opened!"
    assert "AssertionError" in r_vacuous.stderr

    modal_html.write_text(unclosable_html, encoding="utf-8")
    r_unclosable = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_unclosable.returncode != 0 and "AssertionError" in r_unclosable.stderr

    modal_html.write_text(closable_html, encoding="utf-8")
    r_fixed = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_fixed.returncode == 0, r_fixed.stderr


def test_select_first_last_uses_index_selection_not_literal_strings(tmp_path: Path) -> None:
    """select with 'first'/'last' must use index selection, never literal 'first'/'last'; concrete values stay direct."""
    finding = _make_finding(
        finding_id="PC-SEL-001",
        category="uncaught_js_exception",
        title="Select strategy parity",
        url="http://127.0.0.1:4173/",
        minimal_steps=(
            ActionStep(kind="goto", value="http://127.0.0.1:4173/"),
            ActionStep(kind="select", selector="#plan", value="first", meta={"select_strategy": "first"}),
            ActionStep(kind="select", selector="#plan", value="last", meta={"select_strategy": "last"}),
            ActionStep(kind="select", selector="#region", value="eu-west"),
        ),
    )
    py_code = generate_python_repro(finding, "http://127.0.0.1:4173/")
    ts_code = generate_typescript_repro(finding, "http://127.0.0.1:4173/")
    ast.parse(py_code)

    assert "select_option('first'" not in py_code
    assert 'select_option("first"' not in py_code
    assert "select_option('last'" not in py_code
    assert 'select_option("last"' not in py_code
    assert "select_option(index=" in py_code
    assert "select_option('eu-west'" in py_code

    assert 'selectOption("first"' not in ts_code
    assert 'selectOption("last"' not in ts_code
    assert "selectOption({ index:" in ts_code
    assert 'selectOption("eu-west"' in ts_code

    # Live execution check: disabled placeholder + first/last enabled options
    sel_html = tmp_path / "select_app.html"
    sel_html.write_text(
        """<!doctype html>
<html lang="en"><body>
  <select id="plan">
    <option value="" disabled>Choose plan</option>
    <option value="starter">Starter</option>
    <option value="enterprise">Enterprise</option>
  </select>
  <select id="region">
    <option value="us-east">US</option>
    <option value="eu-west">EU</option>
  </select>
  <script>
    document.getElementById("plan").addEventListener("change", (e) => {
      if (e.target.value === "enterprise") { throw new Error("ENTERPRISE_BUG"); }
    });
  </script>
</body></html>
""",
        encoding="utf-8",
    )
    sel_uri = sel_html.resolve().as_uri()
    live_f = _make_finding(
        finding_id="PC-SEL-LIVE",
        category="uncaught_js_exception",
        title="Enterprise select crash",
        url=sel_uri,
        evidence={"error": "Error: ENTERPRISE_BUG"},
        minimal_steps=(
            ActionStep(kind="goto", value=sel_uri),
            ActionStep(kind="select", selector="#plan", value="first", meta={"select_strategy": "first"}),
            ActionStep(kind="select", selector="#plan", value="last", meta={"select_strategy": "last"}),
            ActionStep(kind="select", selector="#region", value="eu-west"),
        ),
    )
    repro_py = Path(export_repros([live_f], sel_uri, tmp_path / "repros_sel")[0].repro_py_path or "")
    r_fail = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_fail.returncode != 0 and "ENTERPRISE_BUG" in r_fail.stderr


def test_empty_json_chaos_parity_origin_and_plural_vs_singular(tmp_path: Path) -> None:
    """empty_json chaos repros must enforce target_origin, X-PixelCritic-Chaos header, and [] vs {}."""
    finding = _make_finding(
        finding_id="PC-CHAOS-001",
        category="uncaught_js_exception",
        title="Empty API response crashes dashboard",
        url="http://127.0.0.1:4173/",
        chaos_profile=NetworkChaosProfile(kind="empty_json", url_pattern="**/*", label="empty_json"),
        minimal_steps=(
            ActionStep(kind="network_chaos", value="empty_json", selector="**/*", vector="chaos"),
            ActionStep(kind="goto", value="http://127.0.0.1:4173/"),
        ),
        evidence={"error": "TypeError: Cannot read properties of undefined"},
    )
    py_code = generate_python_repro(finding, "http://127.0.0.1:4173/")
    ts_code = generate_typescript_repro(finding, "http://127.0.0.1:4173/")
    ast.parse(py_code)

    for code in (py_code, ts_code):
        assert "X-PixelCritic-Chaos" in code
        assert "[]" in code and "{}" in code
        assert "profile" in code and "coupon" in code and "settings" in code and "session" in code
        assert "origin" in code.lower()

    # Live HTTP verification of plural -> [], singular & numeric ID -> {}, header X-PixelCritic-Chaos: 1,
    # AND cross-origin requests are NOT intercepted by chaos.
    import http.server
    import threading

    class _CrossOriginHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = b'{"ok":"external"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    ext_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CrossOriginHandler)
    ext_port = ext_server.server_address[1]
    ext_thread = threading.Thread(target=ext_server.serve_forever, daemon=True)
    ext_thread.start()

    page_markup = f"""<!doctype html>
<html lang="en"><body><p id="out">loading</p>
<script>
  (async () => {{
    const rItems = await fetch('/api/items');
    const items = await rItems.json();
    const rProfile = await fetch('/api/profile');
    const profile = await rProfile.json();
    const rOne = await fetch('/api/items/42');
    const one = await rOne.json();
    const rCoupon = await fetch('/api/coupon');
    const coupon = await rCoupon.json();
    const rExt = await fetch('http://127.0.0.1:{ext_port}/api/items');
    const ext = await rExt.json();
    const h = rItems.headers.get('X-PixelCritic-Chaos');
    if (h !== '1') throw new Error('MISSING_CHAOS_HEADER');
    if (!Array.isArray(items) || items.length !== 0) throw new Error('EXPECTED_EMPTY_ARRAY_FOR_PLURAL');
    if (Array.isArray(profile) || typeof profile !== 'object') throw new Error('EXPECTED_EMPTY_OBJECT_FOR_PROFILE');
    if (Array.isArray(one) || typeof one !== 'object') throw new Error('EXPECTED_EMPTY_OBJECT_FOR_ID');
    if (Array.isArray(coupon) || typeof coupon !== 'object') throw new Error('EXPECTED_EMPTY_OBJECT_FOR_COUPON');
    if (ext.ok !== 'external') throw new Error('CROSS_ORIGIN_MUST_NOT_BE_INTERCEPTED');
    document.getElementById('out').textContent = 'verified';
  }})();
</script>
</body></html>
""".encode("utf-8")

    class _ChaosHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page_markup)))
            self.end_headers()
            self.wfile.write(page_markup)

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ChaosHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/"
        live_f = _make_finding(
            finding_id="PC-CHAOS-LIVE",
            category="uncaught_js_exception",
            title="Chaos shape verification",
            url=url,
            chaos_profile=NetworkChaosProfile(kind="empty_json", url_pattern="**/*", label="empty_json"),
            minimal_steps=(
                ActionStep(kind="network_chaos", value="empty_json", selector="**/*", vector="chaos"),
                ActionStep(kind="goto", value=url),
            ),
        )
        repro_py = Path(export_repros([live_f], url, tmp_path / "repros_chaos")[0].repro_py_path or "")
        res = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
        assert res.returncode == 0, f"Chaos parity failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    finally:
        server.shutdown()
        server.server_close()
        ext_server.shutdown()
        ext_server.server_close()


def test_specific_error_signature_load_readiness_and_tab_count_16() -> None:
    """Repros must assert specific error signatures, use load + fonts.ready + 2x RAF settle, and default to 16 Tabs."""
    js_finding = _make_finding(
        finding_id="PC-ERR-001",
        category="uncaught_js_exception",
        title="Zero quantity RangeError",
        url="http://127.0.0.1:4173/",
        evidence={"error": "RangeError: Invalid quantity: 0\n    at updateCart (app.js:12:5)"},
        minimal_steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/"),),
    )
    py_js = generate_python_repro(js_finding, "http://127.0.0.1:4173/")
    ts_js = generate_typescript_repro(js_finding, "http://127.0.0.1:4173/")
    ast.parse(py_js)

    assert "RangeError: Invalid quantity: 0" in py_js
    assert "expected_sig" in py_js
    assert "RangeError: Invalid quantity: 0" in ts_js
    assert "expectedSig" in ts_js

    # Load readiness: wait_until="load" + document.fonts.ready + 2x requestAnimationFrame
    assert 'wait_until="load"' in py_js
    assert "document.fonts.ready" in py_js
    assert "requestAnimationFrame" in py_js
    assert "waitUntil: 'load'" in ts_js
    assert "document.fonts.ready" in ts_js
    assert "requestAnimationFrame" in ts_js

    # Console error specific signature
    con_finding = _make_finding(
        finding_id="PC-CON-001",
        category="console_error",
        title="Checkout schema validation console error",
        url="http://127.0.0.1:4173/",
        evidence={"text": "Invalid checkout payload schema"},
        minimal_steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/"),),
    )
    py_con = generate_python_repro(con_finding, "http://127.0.0.1:4173/")
    ts_con = generate_typescript_repro(con_finding, "http://127.0.0.1:4173/")
    ast.parse(py_con)
    assert "Invalid checkout payload schema" in py_con and "expected_sig" in py_con
    assert "Invalid checkout payload schema" in ts_con and "expectedSig" in ts_con

    # Keyboard tab probe default count MUST be 16 (matching discovery!)
    a11y_finding = _make_finding(
        finding_id="PC-A11Y-001",
        category="keyboard_focus_trap",
        title="Focus trapped in drawer",
        url="http://127.0.0.1:4173/",
        minimal_steps=(
            ActionStep(kind="goto", value="http://127.0.0.1:4173/"),
            ActionStep(kind="keyboard_tab_probe", vector="a11y"),
        ),
    )
    py_a11y = generate_python_repro(a11y_finding, "http://127.0.0.1:4173/")
    ts_a11y = generate_typescript_repro(a11y_finding, "http://127.0.0.1:4173/")
    ast.parse(py_a11y)
    assert "range(16)" in py_a11y
    assert "range(12)" not in py_a11y
    assert "i < 16" in ts_a11y
    assert "i < 12" not in ts_a11y


def test_summary_and_html_show_evidence_levels_classification_grouping_and_honest_incomplete_warning(
    tmp_path: Path,
) -> None:
    """SUMMARY.md & report.html must show evidence_level, classification, grouping, and NEVER say All Clear when incomplete."""
    f_verified = _make_finding(
        finding_id="PC-GRP-001",
        category="visual_regression",
        severity="major",
        title="Low contrast on story score labels",
        summary="30 score nodes fall below 4.5:1 contrast.",
        viewport="desktop",
        url="http://127.0.0.1:4173/news",
        selector="#score_1001",
        visual_category="low_contrast",
        occurrence_count=30,
        evidence_level="regression_test_verified",
        classification="pr_regression",
        component_group="span.score",
        sample_selectors=("#score_1001", "#score_1002", "#score_1003"),
        minimal_steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/news"),),
    )
    f_repro = _make_finding(
        finding_id="PC-GRP-002",
        category="uncaught_js_exception",
        severity="critical",
        title="Empty API response crashes list",
        viewport="desktop",
        url="http://127.0.0.1:4173/news",
        occurrence_count=1,
        evidence_level="reproduced",
        classification="stress_induced",
        minimal_steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/news"),),
    )
    f_debt = _make_finding(
        finding_id="PC-GRP-003",
        category="console_error",
        severity="minor",
        title="Legacy analytics warning",
        viewport="desktop",
        url="http://127.0.0.1:4173/news",
        occurrence_count=1,
        evidence_level="observed",
        classification="existing_debt",
        minimal_steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/news"),),
    )
    f_new = _make_finding(
        finding_id="PC-GRP-004",
        category="dead_click_no_effect",
        severity="minor",
        title="Secondary filter button has no observable effect",
        viewport="desktop",
        url="http://127.0.0.1:4173/news",
        occurrence_count=1,
        evidence_level="observed",
        classification="newly_discovered_state",
        minimal_steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/news"),),
    )

    rich_summary = FuzzSummary(
        target="http://127.0.0.1:4173/news",
        seed=42,
        vectors=("states", "chaos"),
        viewports=("desktop",),
        states_explored=5,
        entry_points_discovered=20,
        actions_executed=18,
        findings=(f_verified, f_repro, f_debt, f_new),
        duration_ms=1200.0,
        execution_status="complete",
        actions_failed=0,
    )
    written = write_fuzz_artifacts(rich_summary, tmp_path / "rich_report")
    md = Path(written.summary_md_path or "").read_text(encoding="utf-8")
    html = Path(written.report_html_path or "").read_text(encoding="utf-8")

    for doc in (md, html):
        assert "REGRESSION TEST VERIFIED" in doc
        assert "REPRODUCED" in doc
        assert "OBSERVED" in doc
        assert "PR Regression" in doc
        assert "Stress-Induced" in doc
        assert "Newly Discovered" in doc
        assert "Existing Debt" in doc
        assert "Browser Findings" in doc
        assert "Reproducible Browser Findings" not in doc
        assert "2 reproduced, 2 observed" in doc
        assert "span.score" in doc
        assert "#score_1001" in doc and "#score_1002" in doc and "#score_1003" in doc
        assert "30" in doc
        # Honest framing (no AFL or Exploited Bugs hype)
        assert "Exploited Bugs" not in doc
        assert "Critical Exploits" not in doc
        assert "AFL" not in doc

    assert "PixelCritic Regression Report" in html
    assert "PixelCritic Regression Report" in md

    # Incomplete Run cases: MUST NEVER say "All Clear" when budget_reached OR actions_failed > 0!
    for label, status, failed in (
        ("budget_reached", "budget_reached", 0),
        ("actions_failed", "complete", 4),
        ("error_status", "error", 2),
    ):
        incomplete = FuzzSummary(
            target="http://127.0.0.1:4173/",
            seed=42,
            vectors=("states",),
            viewports=("desktop",),
            states_explored=2,
            entry_points_discovered=10,
            actions_executed=5,
            findings=(),
            duration_ms=15000.0,
            execution_status=status,  # type: ignore[arg-type]
            actions_failed=failed,
        )
        inc_written = write_fuzz_artifacts(incomplete, tmp_path / f"incomplete_{label}")
        inc_md = Path(inc_written.summary_md_path or "").read_text(encoding="utf-8")
        inc_html = Path(inc_written.report_html_path or "").read_text(encoding="utf-8")

        for doc in (inc_md, inc_html):
            assert "All Clear" not in doc, f"Must NEVER say 'All Clear' for {label}"
            assert "Incomplete Run" in doc, f"Missing 'Incomplete Run' warning for {label}"
            assert "coverage incomplete" in doc.lower()


# ---------------------------------------------------------------------------
# 6. Exact Py/TS Parity, Read-Only Guard, Report Honesty & Live TS Execution
# ---------------------------------------------------------------------------


def _discover_playwright_node_modules() -> Path | None:
    """Locate an installed node_modules/@playwright/test directory without hardcoded paths."""
    import os
    import shutil

    if shutil.which("node") is None:
        return None

    env_nm = os.environ.get("PIXELCRITIC_PLAYWRIGHT_NODE_MODULES", "").strip()
    if env_nm:
        cand = Path(env_nm)
        if (cand / "@playwright" / "test" / "cli.js").is_file():
            return cand

    repo_root = Path(__file__).resolve().parent.parent
    candidates: list[Path] = [repo_root / "node_modules"]
    parent = repo_root.parent
    if parent.is_dir():
        candidates.append(parent / "node_modules")
        for child in sorted(parent.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            candidates.append(child / "node_modules")
            try:
                for sub in sorted(child.iterdir()):
                    if sub.is_dir() and not sub.name.startswith(".") and sub.name != "node_modules":
                        candidates.append(sub / "node_modules")
            except OSError:
                continue

    npm_bin = shutil.which("npm")
    if npm_bin:
        try:
            npm_root = subprocess.run(
                [npm_bin, "root", "-g"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if npm_root.returncode == 0 and npm_root.stdout.strip():
                candidates.append(Path(npm_root.stdout.strip()))
        except OSError:
            pass

    for cand in candidates:
        if (cand / "@playwright" / "test" / "cli.js").is_file():
            return cand
    return None


def _run_live_ts_repro(
    spec_path: Path,
    *,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a generated TypeScript .spec.ts repro LIVE via @playwright/test."""
    import os

    node_modules = _discover_playwright_node_modules()
    if node_modules is None:
        pytest.skip("@playwright/test is not installed in this environment")

    cli_js = node_modules / "@playwright" / "test" / "cli.js"
    with sync_playwright() as pw:
        chrome_exe = pw.chromium.executable_path

    work_dir = spec_path.parent
    cfg_path = work_dir / "playwright.config.mjs"
    cfg_payload = {
        "testDir": ".",
        "retries": 0,
        "workers": 1,
        "reporter": "line",
        "use": {
            "headless": True,
            "browserName": "chromium",
            "launchOptions": {"executablePath": chrome_exe},
        },
    }
    cfg_path.write_text(
        "export default " + json.dumps(cfg_payload) + ";\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    existing_node_path = env.get("NODE_PATH", "")
    env["NODE_PATH"] = (
        f"{node_modules}{os.pathsep}{existing_node_path}"
        if existing_node_path
        else str(node_modules)
    )
    if extra_env:
        env.update(extra_env)

    return subprocess.run(
        ["node", str(cli_js), "test", "--config", str(cfg_path), spec_path.name],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


def test_fill_resilient_uses_native_prototype_setter_in_py_and_ts(tmp_path: Path) -> None:
    """Fallback fill must invoke HTMLInputElement/HTMLTextAreaElement prototype setters for React/Vue."""
    finding = _make_finding(
        finding_id="PC-FILL-PROTO",
        category="uncaught_js_exception",
        title="React-controlled numeric input crashes on invalid value",
        url="http://127.0.0.1:4173/",
        minimal_steps=(
            ActionStep(kind="goto", value="http://127.0.0.1:4173/"),
            ActionStep(kind="fill", selector="#qty", value="not-a-number"),
        ),
    )
    py_code = generate_python_repro(finding, "http://127.0.0.1:4173/")
    ts_code = generate_typescript_repro(finding, "http://127.0.0.1:4173/")
    ast.parse(py_code)

    for code in (py_code, ts_code):
        assert "HTMLInputElement" in code
        assert "HTMLTextAreaElement" in code
        assert "getOwnPropertyDescriptor" in code
        assert "desc.set.call(el, val)" in code

    # Live React _valueTracker check:
    # React overrides instance `value` setter so naive `el.value = val` updates tracker and swallows `input`.
    # Only calling HTMLInputElement.prototype's native setter leaves tracker stale so React fires onChange!
    html_file = tmp_path / "react_controlled.html"
    buggy_html = """<!doctype html>
<html lang="en"><body>
  <input id="qty" type="number" value="5" />
  <script>
    const el = document.getElementById("qty");
    const nativeDesc = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value");
    let reactTracker = "5";
    Object.defineProperty(el, "value", {
      configurable: true,
      get() { return nativeDesc.get.call(this); },
      set(v) {
        nativeDesc.set.call(this, v);
        reactTracker = nativeDesc.get.call(this);
      },
    });
    el.addEventListener("input", () => {
      const current = nativeDesc.get.call(el);
      if (current !== reactTracker) {
        reactTracker = current;
        throw new Error("REACT_CONTROLLED_CHANGE_CRASH");
      }
    });
  </script>
</body></html>
"""
    fixed_html = buggy_html.replace(
        'throw new Error("REACT_CONTROLLED_CHANGE_CRASH");',
        'el.dataset.handled = "ok";',
    )
    html_file.write_text(buggy_html, encoding="utf-8")
    target_uri = html_file.resolve().as_uri()

    live_finding = _make_finding(
        finding_id="PC-FILL-PROTO-LIVE",
        category="uncaught_js_exception",
        title="React-controlled numeric input crashes on invalid value",
        url=target_uri,
        evidence={"error": "Error: REACT_CONTROLLED_CHANGE_CRASH"},
        minimal_steps=(
            ActionStep(kind="goto", value=target_uri),
            ActionStep(kind="fill", selector="#qty", value="not-a-number"),
        ),
    )
    repro_py = Path(export_repros([live_finding], target_uri, tmp_path / "repros_proto")[0].repro_py_path or "")

    r_fail = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_fail.returncode != 0, f"Expected React native-setter crash, stdout={r_fail.stdout}"
    assert "REACT_CONTROLLED_CHANGE_CRASH" in r_fail.stderr

    html_file.write_text(fixed_html, encoding="utf-8")
    r_pass = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_pass.returncode == 0, r_pass.stderr


def test_python_dirty_data_repro_skips_nowrap_nav_links_parity(tmp_path: Path) -> None:
    """Python _APPLY_DIRTY_DATA_REPRO_JS must skip white-space:nowrap nav links matching adversary.py & TS."""
    finding = _make_finding(
        finding_id="PC-DIRTY-NAV",
        category="visual_regression",
        visual_category="horizontal_overflow",
        title="Dirty data skips nowrap nav links",
        viewport="mobile",
        url="http://127.0.0.1:4173/",
        minimal_steps=(
            ActionStep(kind="set_viewport", value="mobile", meta={"width": 390, "height": 844}),
            ActionStep(kind="goto", value="http://127.0.0.1:4173/"),
            ActionStep(kind="inject_dirty_data", value="long_copy", vector="dirty_data"),
        ),
    )
    py_code = generate_python_repro(finding, "http://127.0.0.1:4173/")
    ts_code = generate_typescript_repro(finding, "http://127.0.0.1:4173/")
    ast.parse(py_code)

    for code in (py_code, ts_code):
        assert "closest('header, nav')" in code
        assert "whiteSpace === 'nowrap'" in code

    # Live mobile 390px page: nowrap nav links stay short (no overflow!) while body links wrap cleanly.
    html_file = tmp_path / "nowrap_nav.html"
    html_file.write_text(
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: sans-serif; }
    header nav { display: flex; gap: 12px; padding: 12px; background: #111; }
    header nav a { color: #fff; text-decoration: none; white-space: nowrap; font-size: 16px; }
    main { padding: 16px; }
    main a { overflow-wrap: anywhere; }
  </style>
</head>
<body>
  <header>
    <nav>
      <a href="#home">Home</a>
      <a href="#docs">Docs</a>
      <a href="#pricing">Pricing</a>
      <a href="#login">Sign in</a>
    </nav>
  </header>
  <main>
    <p><a id="body-link" href="#details">Details</a></p>
  </main>
</body>
</html>
""",
        encoding="utf-8",
    )
    target_uri = html_file.resolve().as_uri()
    live_f = _make_finding(
        finding_id="PC-DIRTY-NAV-LIVE",
        category="visual_regression",
        visual_category="horizontal_overflow",
        title="Nowrap nav link parity check",
        viewport="mobile",
        url=target_uri,
        minimal_steps=(
            ActionStep(kind="set_viewport", value="mobile", meta={"width": 390, "height": 844}),
            ActionStep(kind="goto", value=target_uri),
            ActionStep(kind="inject_dirty_data", value="long_copy", vector="dirty_data"),
        ),
    )
    repro_py = Path(export_repros([live_f], target_uri, tmp_path / "repros_nav")[0].repro_py_path or "")
    res = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert res.returncode == 0, f"Nowrap nav links should not be expanded into overflow:\n{res.stderr}"


def test_select_fallback_excludes_disabled_optgroup_in_py_and_ts(tmp_path: Path) -> None:
    """Both Py & TS select fallback helpers must exclude options inside <optgroup disabled>."""
    finding = _make_finding(
        finding_id="PC-OPTGROUP-001",
        category="uncaught_js_exception",
        title="Select strategy skips disabled optgroups",
        url="http://127.0.0.1:4173/",
        minimal_steps=(
            ActionStep(kind="goto", value="http://127.0.0.1:4173/"),
            ActionStep(kind="select", selector="#tier", value="first", meta={"select_strategy": "first"}),
            ActionStep(kind="select", selector="#tier", value="last", meta={"select_strategy": "last"}),
        ),
    )
    py_code = generate_python_repro(finding, "http://127.0.0.1:4173/")
    ts_code = generate_typescript_repro(finding, "http://127.0.0.1:4173/")
    ast.parse(py_code)

    for code in (py_code, ts_code):
        assert "optgroup[disabled]" in code

    html_file = tmp_path / "optgroup_select.html"
    buggy_html = """<!doctype html>
<html lang="en"><body>
  <select id="tier">
    <optgroup label="Legacy" disabled>
      <option value="legacy-first">Legacy First</option>
    </optgroup>
    <option value="active-first">Active First</option>
    <option value="active-last">Active Last</option>
    <optgroup label="Deprecated" disabled>
      <option value="deprecated-last">Deprecated Last</option>
    </optgroup>
  </select>
  <script>
    const seen = [];
    document.getElementById("tier").addEventListener("change", (e) => {
      seen.push(e.target.value);
      if (e.target.value === "active-last") {
        throw new Error("ACTIVE_LAST_SELECTED_BUG");
      }
    });
  </script>
</body></html>
"""
    fixed_html = buggy_html.replace('throw new Error("ACTIVE_LAST_SELECTED_BUG");', "")
    html_file.write_text(buggy_html, encoding="utf-8")
    target_uri = html_file.resolve().as_uri()

    live_f = _make_finding(
        finding_id="PC-OPTGROUP-LIVE",
        category="uncaught_js_exception",
        title="Disabled optgroup skip selects active-last",
        url=target_uri,
        evidence={"error": "Error: ACTIVE_LAST_SELECTED_BUG"},
        minimal_steps=(
            ActionStep(kind="goto", value=target_uri),
            ActionStep(kind="select", selector="#tier", value="first", meta={"select_strategy": "first"}),
            ActionStep(kind="select", selector="#tier", value="last", meta={"select_strategy": "last"}),
        ),
    )
    repro_py = Path(export_repros([live_f], target_uri, tmp_path / "repros_optgroup")[0].repro_py_path or "")

    r_fail = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_fail.returncode != 0 and "ACTIVE_LAST_SELECTED_BUG" in r_fail.stderr

    html_file.write_text(fixed_html, encoding="utf-8")
    r_pass = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_pass.returncode == 0, r_pass.stderr


def test_modal_unclosable_verifies_close_button_after_escape_in_py_and_ts(tmp_path: Path) -> None:
    """If Escape leaves modal open, both Py & TS repros must also attempt visible close buttons."""
    finding = _make_finding(
        finding_id="PC-MODAL-CLOSE",
        category="modal_unclosable",
        severity="critical",
        title="Modal close button verification",
        url="http://127.0.0.1:4173/",
        selector="#dlg",
        minimal_steps=(
            ActionStep(kind="goto", value="http://127.0.0.1:4173/"),
            ActionStep(kind="click", selector="#open-dlg"),
        ),
    )
    py_code = generate_python_repro(finding, "http://127.0.0.1:4173/")
    ts_code = generate_typescript_repro(finding, "http://127.0.0.1:4173/")
    ast.parse(py_code)

    for code in (py_code, ts_code):
        normalized = code.replace('\\"', '"')
        assert 'button[aria-label*="close" i]' in normalized
        assert 'button[title*="close" i]' in normalized
        assert '[data-dismiss="modal"]' in normalized
        assert '[data-bs-dismiss="modal"]' in normalized
        assert ".modal-close" in normalized

    html_file = tmp_path / "modal_close_btn.html"
    # Ignores Escape AND close button is broken -> MUST FAIL
    broken_close_html = """<!doctype html>
<html lang="en"><body>
  <button id="open-dlg" type="button">Open</button>
  <div id="dlg" role="dialog" style="display:none">
    <p>Dialog body</p>
    <button id="broken-x" type="button" aria-label="Close dialog">×</button>
  </div>
  <script>
    document.getElementById("open-dlg").addEventListener("click", () => {
      document.getElementById("dlg").style.display = "block";
    });
  </script>
</body></html>
"""
    # Ignores Escape BUT working aria-label close button dismisses modal -> MUST PASS (parity with adversary.py)
    working_close_aria_html = """<!doctype html>
<html lang="en"><body>
  <button id="open-dlg" type="button">Open</button>
  <div id="dlg" role="dialog" style="display:none">
    <p>Dialog body</p>
    <button id="ok-x" type="button" aria-label="Close dialog">×</button>
  </div>
  <script>
    const dlg = document.getElementById("dlg");
    document.getElementById("open-dlg").addEventListener("click", () => { dlg.style.display = "block"; });
    document.getElementById("ok-x").addEventListener("click", () => { dlg.style.display = "none"; });
  </script>
</body></html>
"""
    # Ignores Escape BUT working text "Cancel" button dismisses modal -> MUST PASS
    working_close_text_html = """<!doctype html>
<html lang="en"><body>
  <button id="open-dlg" type="button">Open</button>
  <div id="dlg" role="dialog" style="display:none">
    <p>Dialog body</p>
    <button id="cancel-btn" type="button">Cancel</button>
  </div>
  <script>
    const dlg = document.getElementById("dlg");
    document.getElementById("open-dlg").addEventListener("click", () => { dlg.style.display = "block"; });
    document.getElementById("cancel-btn").addEventListener("click", () => { dlg.style.display = "none"; });
  </script>
</body></html>
"""
    target_uri = html_file.resolve().as_uri()
    live_f = _make_finding(
        finding_id="PC-MODAL-CLOSE-LIVE",
        category="modal_unclosable",
        severity="critical",
        title="Modal close button verification",
        url=target_uri,
        selector="#dlg",
        minimal_steps=(
            ActionStep(kind="goto", value=target_uri),
            ActionStep(kind="click", selector="#open-dlg"),
        ),
    )
    exported_modal = export_repros([live_f], target_uri, tmp_path / "repros_modal_close")
    repro_py = Path(exported_modal[0].repro_py_path or "")
    repro_ts = Path(exported_modal[0].repro_ts_path or "")

    html_file.write_text(broken_close_html, encoding="utf-8")
    r_broken = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_broken.returncode != 0 and "AssertionError" in r_broken.stderr
    r_ts_broken = _run_live_ts_repro(repro_ts)
    assert r_ts_broken.returncode != 0, f"TS modal repro should fail when close button is broken:\n{r_ts_broken.stdout}"

    html_file.write_text(working_close_aria_html, encoding="utf-8")
    r_aria = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_aria.returncode == 0, f"Working aria-label Close button should dismiss modal:\n{r_aria.stderr}"
    r_ts_aria = _run_live_ts_repro(repro_ts)
    assert r_ts_aria.returncode == 0, f"TS modal repro should pass when close button dismisses modal:\n{r_ts_aria.stdout}\n{r_ts_aria.stderr}"

    html_file.write_text(working_close_text_html, encoding="utf-8")
    r_text = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_text.returncode == 0, f"Working Cancel button should dismiss modal:\n{r_text.stderr}"


def test_keyboard_focus_trap_ab_cycle_detection_in_py_and_live_ts(tmp_path: Path) -> None:
    """2-element cycle A B A B A B A B on a 4-control page MUST fail in BOTH Py & live TS repros, then pass when fixed."""
    html_file = tmp_path / "focus_cycle.html"
    trapped_html = """<!doctype html>
<html lang="en"><body>
  <main>
    <button id="btn-a" type="button">Button A</button>
    <button id="btn-b" type="button">Button B</button>
    <button id="btn-c" type="button">Button C</button>
    <button id="btn-d" type="button">Button D</button>
  </main>
  <script>
    const a = document.getElementById("btn-a");
    const b = document.getElementById("btn-b");
    b.addEventListener("keydown", (e) => {
      if (e.key === "Tab" && !e.shiftKey) {
        e.preventDefault();
        a.focus();
      }
    });
  </script>
</body></html>
"""
    fixed_html = """<!doctype html>
<html lang="en"><body>
  <main>
    <button id="btn-a" type="button">Button A</button>
    <button id="btn-b" type="button">Button B</button>
    <button id="btn-c" type="button">Button C</button>
    <button id="btn-d" type="button">Button D</button>
  </main>
</body></html>
"""
    html_file.write_text(trapped_html, encoding="utf-8")
    target_uri = html_file.resolve().as_uri()

    finding = _make_finding(
        finding_id="PC-CYCLE-AB",
        category="keyboard_focus_trap",
        severity="critical",
        title="Keyboard focus cycles A B A B ignoring C and D",
        url=target_uri,
        minimal_steps=(
            ActionStep(kind="goto", value=target_uri),
            ActionStep(kind="keyboard_tab_probe", value="12", vector="a11y"),
        ),
    )

    exported = export_repros([finding], target_uri, tmp_path / "repros_cycle")
    repro_py = Path(exported[0].repro_py_path or "")
    repro_ts = Path(exported[0].repro_ts_path or "")
    ast.parse(repro_py.read_text(encoding="utf-8"))

    # 1) Live Python check on A B A B A B A B cycle
    r_py_trap = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_py_trap.returncode != 0, f"Py repro missed A B A B focus trap:\n{r_py_trap.stdout}"
    assert "focus_cycle_2_elements" in r_py_trap.stderr

    # 2) Live TypeScript execution check on A B A B A B A B cycle!
    r_ts_trap = _run_live_ts_repro(repro_ts)
    ts_trap_out = r_ts_trap.stdout + "\n" + r_ts_trap.stderr
    assert r_ts_trap.returncode != 0, f"TS repro missed A B A B focus trap:\n{ts_trap_out}"
    assert "focus_cycle_2_elements" in ts_trap_out, f"Expected focus_cycle_2_elements in TS output:\n{ts_trap_out}"

    # 3) Fix the trap -> BOTH Py and TS repros MUST pass (exit 0)!
    html_file.write_text(fixed_html, encoding="utf-8")

    r_py_ok = subprocess.run([sys.executable, str(repro_py)], capture_output=True, text=True, timeout=60, check=False)
    assert r_py_ok.returncode == 0, f"Fixed page failed Py focus check:\n{r_py_ok.stderr}"

    r_ts_ok = _run_live_ts_repro(repro_ts)
    assert r_ts_ok.returncode == 0, f"Fixed page failed TS focus check:\n{r_ts_ok.stdout}\n{r_ts_ok.stderr}"


def test_read_only_http_mutation_guard_blocks_post_in_safe_mode_and_storage_state(
    tmp_path: Path,
) -> None:
    """Generated Py & TS repros must block POST/PUT/PATCH/DELETE when SAFE_MODE or STORAGE_STATE is active."""
    import http.server
    import os
    import threading

    sample = _make_finding(
        finding_id="PC-GUARD-001",
        category="uncaught_js_exception",
        title="Checkout mutation guard check",
        url="http://127.0.0.1:4173/",
        minimal_steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/"),),
    )
    py_code = generate_python_repro(sample, "http://127.0.0.1:4173/")
    ts_code = generate_typescript_repro(sample, "http://127.0.0.1:4173/")
    ast.parse(py_code)

    for code in (py_code, ts_code):
        assert "PIXELCRITIC_ALLOW_MUTATIONS" in code
        assert "PIXELCRITIC_SAFE_MODE" in code
        assert "ALLOW_MUTATIONS" in code
        assert "X-PixelCritic-SafeMode-Blocked" in code
        assert "POST" in code and "DELETE" in code

    post_hits: list[str] = []
    page_bytes = b"""<!doctype html>
<html lang="en"><body>
  <button id="checkout" type="button">Checkout</button>
  <p id="res"></p>
  <script>
    document.getElementById("checkout").addEventListener("click", async () => {
      const resp = await fetch("/api/checkout", { method: "POST", body: "{}" });
      document.getElementById("res").textContent = String(resp.status);
    });
  </script>
</body></html>
"""

    class _MutationHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page_bytes)))
            self.end_headers()
            self.wfile.write(page_bytes)

        def do_POST(self) -> None:  # noqa: N802
            post_hits.append(self.path)
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MutationHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/"
        live_f = _make_finding(
            finding_id="PC-GUARD-LIVE",
            category="uncaught_js_exception",
            title="Checkout POST guard verification",
            url=url,
            minimal_steps=(
                ActionStep(kind="goto", value=url),
                ActionStep(kind="click", selector="#checkout"),
            ),
        )
        exported_guard = export_repros([live_f], url, tmp_path / "repros_guard")
        repro_py = Path(exported_guard[0].repro_py_path or "")
        repro_ts = Path(exported_guard[0].repro_ts_path or "")

        base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PIXELCRITIC_SAFE_MODE", "PIXELCRITIC_ALLOW_MUTATIONS", "PIXELCRITIC_STORAGE_STATE")
        }

        # 1) Default local repro (no SAFE_MODE, no STORAGE_STATE) -> POST reaches local fixture
        post_hits.clear()
        r_default = subprocess.run([sys.executable, str(repro_py)], env=base_env, capture_output=True, text=True, timeout=60, check=False)
        assert r_default.returncode == 0, r_default.stderr
        assert len(post_hits) == 1, f"Default local repro should allow local POST, got {post_hits}"

        # 2) PIXELCRITIC_SAFE_MODE=1 -> POST MUST be blocked!
        post_hits.clear()
        safe_env = dict(base_env, PIXELCRITIC_SAFE_MODE="1")
        r_safe = subprocess.run([sys.executable, str(repro_py)], env=safe_env, capture_output=True, text=True, timeout=60, check=False)
        assert r_safe.returncode == 0, r_safe.stderr
        assert len(post_hits) == 0, f"PIXELCRITIC_SAFE_MODE=1 MUST block POST, got {post_hits}"

        # 3) STORAGE_STATE set (authenticated run) -> POST MUST be blocked unless ALLOW_MUTATIONS=1!
        storage_file = tmp_path / "auth.json"
        storage_file.write_text(json.dumps({"cookies": [], "origins": []}), encoding="utf-8")
        post_hits.clear()
        auth_env = dict(base_env, PIXELCRITIC_STORAGE_STATE=str(storage_file))
        r_auth = subprocess.run([sys.executable, str(repro_py)], env=auth_env, capture_output=True, text=True, timeout=60, check=False)
        assert r_auth.returncode == 0, r_auth.stderr
        assert len(post_hits) == 0, f"STORAGE_STATE run MUST block POST by default, got {post_hits}"

        # 4) Explicit opt-in PIXELCRITIC_ALLOW_MUTATIONS=1 overrides SAFE_MODE / STORAGE_STATE
        post_hits.clear()
        allow_env = dict(base_env, PIXELCRITIC_SAFE_MODE="1", PIXELCRITIC_ALLOW_MUTATIONS="1")
        r_allow = subprocess.run([sys.executable, str(repro_py)], env=allow_env, capture_output=True, text=True, timeout=60, check=False)
        assert r_allow.returncode == 0, r_allow.stderr
        assert len(post_hits) == 1, f"PIXELCRITIC_ALLOW_MUTATIONS=1 should allow POST, got {post_hits}"

        # 5) Live TypeScript repro MUST ALSO block POST under PIXELCRITIC_SAFE_MODE=1!
        post_hits.clear()
        r_ts_safe = _run_live_ts_repro(
            repro_ts,
            extra_env={"PIXELCRITIC_SAFE_MODE": "1", "PIXELCRITIC_ALLOW_MUTATIONS": ""},
        )
        assert r_ts_safe.returncode == 0, f"TS safe-mode repro failed:\n{r_ts_safe.stdout}\n{r_ts_safe.stderr}"
        assert len(post_hits) == 0, f"TS PIXELCRITIC_SAFE_MODE=1 MUST block POST, got {post_hits}"
    finally:
        server.shutdown()
        server.server_close()


def test_honest_report_counts_and_benchmark_contact_sheet_title(tmp_path: Path) -> None:
    """Reports must say Browser Findings with exact reproduced/observed counts, and benchmark sheet must use honest title."""
    import inspect
    from scripts.fuzz_benchmark import compose_proof_contact_sheet

    sig = inspect.signature(compose_proof_contact_sheet)
    assert sig.parameters["title"].default == "PixelCritic Fuzz — Benchmark Verification Contact Sheet"

    obs_only = FuzzSummary(
        target="http://127.0.0.1:4173/",
        seed=99,
        vectors=("states",),
        viewports=("desktop",),
        states_explored=3,
        entry_points_discovered=5,
        actions_executed=8,
        findings=(
            _make_finding(
                finding_id="PC-OBS-1",
                category="console_error",
                severity="minor",
                title="Observed warning only",
                evidence_level="observed",
                minimal_steps=(ActionStep(kind="goto", value="http://127.0.0.1:4173/"),),
            ),
        ),
        duration_ms=250.0,
    )
    written = write_fuzz_artifacts(obs_only, tmp_path / "obs_only")
    md = Path(written.summary_md_path or "").read_text(encoding="utf-8")
    html = Path(written.report_html_path or "").read_text(encoding="utf-8")

    for doc in (md, html):
        assert "Browser Findings" in doc
        assert "Reproducible Browser Findings" not in doc
        assert "0 reproduced, 1 observed" in doc


def test_live_typescript_repro_fails_on_buggy_html_and_passes_when_fixed(tmp_path: Path) -> None:
    """Execute a generated TypeScript .spec.ts repro LIVE via @playwright/test on buggy (fail) and fixed (pass) HTML."""
    html_file = tmp_path / "ts_coupon_app.html"
    buggy_html = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>TS Coupon Demo</title></head>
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
<head><meta charset="utf-8"><title>TS Coupon Demo</title></head>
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
        finding_id="PC-LIVE-TS-001",
        category="uncaught_js_exception",
        severity="critical",
        title="Coupon CRASH triggers uncaught TypeError in TS repro",
        url=target_uri,
        selector="#apply-btn",
        evidence={"error": "TypeError: Cannot read properties of null (reading 'applyDiscount')"},
        minimal_steps=(
            ActionStep(kind="goto", value=target_uri),
            ActionStep(kind="fill", selector="#coupon", value="CRASH"),
            ActionStep(kind="click", selector="#apply-btn"),
        ),
    )

    exported = export_repros([finding], target_uri, tmp_path / "repros_ts_live")
    repro_ts = Path(exported[0].repro_ts_path or "")
    assert repro_ts.is_file()

    # 1) Buggy HTML -> MUST fail with non-zero exit code AND expected failure message!
    buggy_run = _run_live_ts_repro(repro_ts)
    buggy_out = buggy_run.stdout + "\n" + buggy_run.stderr
    assert buggy_run.returncode != 0, f"Expected TS repro to FAIL on buggy HTML:\n{buggy_out}"
    assert "Reproduced expected uncaught JS exception" in buggy_out, (
        f"Expected failure message missing in TS output:\n{buggy_out}"
    )
    assert "applyDiscount" in buggy_out

    # 2) Fixed HTML -> re-running the exact same .spec.ts MUST pass (exit 0)!
    html_file.write_text(fixed_html, encoding="utf-8")
    fixed_run = _run_live_ts_repro(repro_ts)
    assert fixed_run.returncode == 0, (
        f"Expected TS repro to PASS on fixed HTML (rc={fixed_run.returncode}):\n"
        f"STDOUT:\n{fixed_run.stdout}\nSTDERR:\n{fixed_run.stderr}"
    )
