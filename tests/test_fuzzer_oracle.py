# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic tests for the PixelCritic fuzzer exploit oracle and evidence capture."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from playwright.sync_api import Browser, sync_playwright

from pixelcritic.fuzzer.oracle import (
    CHAOS_HEADER_NAME,
    SAFE_MODE_BLOCKED_HEADER_NAME,
    ActionTelemetry,
    ExploitRegistry,
    PageTelemetryRecorder,
    capture_component_baseline_keys,
    capture_exploit_screenshot,
    capture_visual_baseline,
    classify_finding_vector,
    detect_broken_assets,
    detect_differential_visual_exploits,
    detect_xss_canary,
    evaluate_action_exploits,
    evaluate_keyboard_a11y_probe,
    filter_baseline_component_debt,
    make_exploit_fingerprint,
    normalize_component_group,
    probe_dead_click,
)
from pixelcritic.fuzzer.types import ActionStep, ExploitFinding, NetworkChaosProfile
from pixelcritic.runtime.baseline import BaselineEntry, BaselineSnapshot

# ---------------------------------------------------------------------------
# Hermetic local HTTP server fixture for real browser telemetry & asset tests
# ---------------------------------------------------------------------------

_VALID_SVG_BYTES = (
    b'<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80" viewBox="0 0 120 80">'
    b'<rect width="120" height="80" fill="#1e293b"/>'
    b'<circle cx="60" cy="40" r="22" fill="#38bdf8"/>'
    b"</svg>"
)

_CLEAN_APP_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Clean Interactive App</title>
  <link rel="icon" href="/favicon.ico">
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px 32px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #ffffff;
      color: #0f172a;
      line-height: 1.5;
    }
    header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 24px; }
    h1 { margin: 0; font-size: 32px; color: #0f172a; }
    .tabs { display: flex; gap: 12px; margin-bottom: 16px; }
    button, summary {
      padding: 10px 16px;
      font-size: 15px;
      font-weight: 600;
      border-radius: 8px;
      border: 1px solid #334155;
      background: #0f172a;
      color: #ffffff;
      cursor: pointer;
    }
    button[aria-selected="true"] { background: #1d4ed8; border-color: #1d4ed8; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .panel { padding: 16px; border: 1px solid #cbd5e1; border-radius: 8px; margin-bottom: 16px; }
    .hidden { display: none; }
    .modal-backdrop {
      position: fixed; inset: 0; background: rgba(15, 23, 42, 0.65);
      display: flex; align-items: center; justify-content: center;
    }
    .modal-backdrop.hidden { display: none; }
    .modal {
      background: #ffffff; color: #0f172a; padding: 24px; border-radius: 12px;
      width: 360px; max-width: 90vw;
    }
    input[type="text"], input[type="email"] {
      padding: 10px 12px; font-size: 15px; border: 1px solid #475569; border-radius: 6px;
      color: #0f172a; background: #ffffff;
    }
    .spacer { height: 6000px; }
  </style>
</head>
<body>
  <header>
    <h1>PixelCritic Clean Studio</h1>
    <button id="open-modal-btn" type="button">Open Details</button>
  </header>

  <main>
    <img id="hero-ok" src="/assets/logo.svg" alt="Studio mark" width="120" height="80">

    <div class="tabs" role="tablist">
      <button id="tab-overview" role="tab" aria-selected="true" type="button">Overview</button>
      <button id="tab-settings" role="tab" aria-selected="false" type="button">Settings</button>
    </div>

    <section id="panel-overview" class="panel" role="tabpanel">
      <p id="status-line">All systems nominal.</p>
      <button id="toggle-btn" type="button" aria-pressed="false">Toggle Mode</button>
      <button id="ping-btn" type="button">Background Ping</button>
      <button id="disabled-btn" type="button" disabled>Disabled Action</button>
    </section>

    <section id="panel-settings" class="panel hidden" role="tabpanel">
      <p>Settings configuration panel.</p>
    </section>

    <details id="faq-details" class="panel">
      <summary id="faq-summary">Release notes</summary>
      <p>Zero known visual regressions.</p>
    </details>

    <form id="contact-form" class="panel">
      <label for="email-input">Work Email</label>
      <input id="email-input" name="email" type="email" required placeholder="you@example.com">
      <button id="submit-btn" type="submit">Subscribe</button>
      <p id="form-result"></p>
    </form>

    <section class="panel">
      <label for="search-input">Safe Escaped Search</label>
      <input id="search-input" type="text" placeholder="Search items">
      <button id="search-btn" type="button">Render Safe</button>
      <div id="search-output"></div>
    </section>

    <div class="spacer"></div>
    <img id="lazy-offscreen" loading="lazy" src="/assets/logo.svg" alt="Lazy offscreen" width="200" height="120">
  </main>

  <div id="modal-backdrop" class="modal-backdrop hidden">
    <div id="demo-modal" class="modal" role="dialog" aria-modal="true" aria-label="Details">
      <h2>Session Details</h2>
      <p>Press Escape or click Close to dismiss.</p>
      <button id="close-modal-btn" type="button">Close</button>
    </div>
  </div>

  <script>
    const tabOverview = document.getElementById("tab-overview");
    const tabSettings = document.getElementById("tab-settings");
    const panelOverview = document.getElementById("panel-overview");
    const panelSettings = document.getElementById("panel-settings");

    tabOverview.addEventListener("click", () => {
      tabOverview.setAttribute("aria-selected", "true");
      tabSettings.setAttribute("aria-selected", "false");
      panelOverview.classList.remove("hidden");
      panelSettings.classList.add("hidden");
    });
    tabSettings.addEventListener("click", () => {
      tabOverview.setAttribute("aria-selected", "false");
      tabSettings.setAttribute("aria-selected", "true");
      panelOverview.classList.add("hidden");
      panelSettings.classList.remove("hidden");
    });

    const toggleBtn = document.getElementById("toggle-btn");
    toggleBtn.addEventListener("click", () => {
      const next = toggleBtn.getAttribute("aria-pressed") !== "true";
      toggleBtn.setAttribute("aria-pressed", String(next));
      document.getElementById("status-line").textContent = next ? "Mode active." : "All systems nominal.";
    });

    document.getElementById("ping-btn").addEventListener("click", () => {
      fetch("/api/ok").catch(() => {});
    });

    document.getElementById("contact-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      document.getElementById("form-result").textContent = "Subscribed!";
    });

    document.getElementById("search-btn").addEventListener("click", () => {
      const val = document.getElementById("search-input").value;
      document.getElementById("search-output").textContent = "Query: " + val;
    });

    const backdrop = document.getElementById("modal-backdrop");
    document.getElementById("open-modal-btn").addEventListener("click", () => {
      backdrop.classList.remove("hidden");
      document.getElementById("close-modal-btn").focus();
    });
    const closeModal = () => {
      backdrop.classList.add("hidden");
      document.getElementById("open-modal-btn").focus();
    };
    document.getElementById("close-modal-btn").addEventListener("click", closeModal);
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !backdrop.classList.contains("hidden")) {
        closeModal();
      }
    });
  </script>
</body>
</html>
"""

_BUGGY_APP_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Buggy Target App</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; padding: 24px; font-family: sans-serif; background: #ffffff; color: #0f172a; }
    button { padding: 10px 16px; margin: 6px; font-size: 15px; background: #0f172a; color: #ffffff; border: 0; border-radius: 6px; }
    #xss-sink { margin-top: 12px; padding: 12px; min-height: 36px; border: 1px solid #cbd5e1; }
    .hidden-broken { display: none; }
    .lazy-spacer { height: 3200px; }
  </style>
</head>
<body>
  <h1>Buggy Playground</h1>
  <button id="crash-btn" type="button">Trigger TypeError</button>
  <button id="console-err-btn" type="button">Log Console Error</button>
  <button id="http-500-btn" type="button">Call Real 500</button>
  <button id="chaos-500-btn" type="button">Call Chaos 500 Safely</button>
  <button id="chaos-crash-btn" type="button">Call Chaos API Unhandled</button>
  <button id="chaos-abort-safe-btn" type="button">Call Aborted API Safely</button>
  <button id="chaos-abort-crash-btn" type="button">Call Aborted API Unhandled</button>
  <button id="dead-btn" type="button">Wired To Nothing</button>
  <button id="working-toggle" type="button" aria-expanded="false">Working Toggle</button>
  <button id="disabled-btn" type="button" disabled>Disabled Button</button>
  <p id="passive-text">Passive paragraph text</p>
  <label id="passive-label" for="xss-input">Payload</label>
  <input id="xss-input" type="text" placeholder="Enter HTML">
  <button id="xss-render-btn" type="button">Unsafe Render</button>
  <div id="xss-sink"></div>

  <img id="broken-visible-img" src="/assets/does-not-exist.png" alt="Broken hero" width="160" height="90">
  <img id="broken-hidden-img" class="hidden-broken" src="/assets/does-not-exist-hidden.png" alt="Hidden" width="100" height="60">
  <div class="lazy-spacer"></div>
  <img id="broken-lazy-offscreen" loading="lazy" src="/assets/does-not-exist-lazy.png" alt="Lazy offscreen" width="180" height="100">

  <script>
    document.getElementById("crash-btn").addEventListener("click", () => {
      const obj = null;
      return obj.nonExistentProperty.boom;
    });

    document.getElementById("console-err-btn").addEventListener("click", () => {
      console.error("Uncaught React boundary failure: widget state corrupted");
    });

    document.getElementById("http-500-btn").addEventListener("click", () => {
      fetch("/api/real-500").catch(() => {});
    });

    document.getElementById("chaos-500-btn").addEventListener("click", async () => {
      try {
        const res = await fetch("/api/chaos-500");
        if (!res.ok) {
          document.getElementById("passive-text").textContent = "Graceful fallback shown";
        }
      } catch (_err) {
        document.getElementById("passive-text").textContent = "Offline fallback shown";
      }
    });

    document.getElementById("chaos-crash-btn").addEventListener("click", async () => {
      const res = await fetch("/api/chaos-crash");
      const data = await res.json();
      document.getElementById("passive-text").textContent = data.items.map((x) => x.name).join(",");
    });

    document.getElementById("chaos-abort-safe-btn").addEventListener("click", async () => {
      try {
        await fetch("/api/chaos-abort");
      } catch (_err) {
        document.getElementById("passive-text").textContent = "Network retry banner shown";
      }
    });

    document.getElementById("chaos-abort-crash-btn").addEventListener("click", async () => {
      const res = await fetch("/api/chaos-abort");
      document.getElementById("passive-text").textContent = await res.text();
    });

    document.getElementById("working-toggle").addEventListener("click", (ev) => {
      const btn = ev.currentTarget;
      const cur = btn.getAttribute("aria-expanded") === "true";
      btn.setAttribute("aria-expanded", String(!cur));
    });

    document.getElementById("xss-render-btn").addEventListener("click", () => {
      const val = document.getElementById("xss-input").value;
      document.getElementById("xss-sink").innerHTML = val;
    });
  </script>
</body>
</html>
"""

_VISUAL_DIFF_APP_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Visual Diff Target</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 32px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #ffffff;
      color: #0f172a;
    }
    body.dark {
      background: #0f172a;
    }
    /* Intentional bug in dark mode: hero-copy stays near-black on dark slate! */
    #hero-copy {
      font-size: 16px;
      color: #1e293b;
      margin: 16px 0;
      max-width: 640px;
    }
    /* Pre-existing legacy contrast debt present in initial baseline! */
    #legacy-low-contrast {
      font-size: 14px;
      color: #cbd5e1;
      background: #ffffff;
      padding: 6px 10px;
      display: inline-block;
      margin-top: 12px;
    }
    .toolbar { display: flex; gap: 12px; margin-bottom: 16px; }
    button {
      padding: 12px 18px;
      min-height: 46px;
      font-size: 15px;
      font-weight: 600;
      border-radius: 8px;
      border: 1px solid #334155;
      background: #1e293b;
      color: #f8fafc;
      cursor: pointer;
    }
    #overflow-card {
      margin-top: 20px;
      padding: 16px;
      border: 1px solid #94a3b8;
      border-radius: 8px;
      background: #f8fafc;
      color: #0f172a;
    }
    #overflow-card.wide-break {
      width: 2200px;
      white-space: nowrap;
    }
  </style>
</head>
<body>
  <main>
    <h1>Visual Regression Harness</h1>
    <div class="toolbar">
      <button id="dark-mode-toggle" type="button">Toggle Dark Mode</button>
      <button id="overflow-trigger" type="button">Inject Long Unbroken Token</button>
    </div>
    <p id="hero-copy">Production telemetry and real-time differential visual verification.</p>
    <div id="overflow-card">Short clean summary inside card.</div>
    <span id="legacy-low-contrast">Legacy pre-existing muted footnote</span>
  </main>
  <script>
    document.getElementById("dark-mode-toggle").addEventListener("click", () => {
      document.body.classList.toggle("dark");
    });
    document.getElementById("overflow-trigger").addEventListener("click", () => {
      const card = document.getElementById("overflow-card");
      card.classList.add("wide-break");
      card.textContent = "UNBROKEN_TOKEN_".repeat(120);
    });
  </script>
</body>
</html>
"""


class _TestFixtureHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/clean":
            self._send(200, _CLEAN_APP_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/buggy":
            self._send(200, _BUGGY_APP_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/visual":
            self._send(200, _VISUAL_DIFF_APP_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/assets/logo.svg":
            self._send(200, _VALID_SVG_BYTES, "image/svg+xml")
        elif path == "/api/ok":
            self._send(200, b'{"ok":true}', "application/json")
        elif path == "/api/real-500":
            self._send(500, b'{"error":"internal server failure"}', "application/json")
        elif path == "/api/chaos-500":
            self._send(
                500,
                b'{"error":"injected chaos"}',
                "application/json",
                extra_headers={CHAOS_HEADER_NAME: "1"},
            )
        elif path == "/api/chaos-crash":
            self._send(
                500,
                b"<html>500 chaos</html>",
                "text/html; charset=utf-8",
                extra_headers={CHAOS_HEADER_NAME: "1"},
            )
        elif path == "/favicon.ico":
            self._send(404, b"not found", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")


@pytest.fixture(scope="module")
def fixture_server() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _TestFixtureHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def browser() -> Browser:
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        try:
            yield b
        finally:
            b.close()


# ---------------------------------------------------------------------------
# 1. Pure Deterministic Unit Tests: Fingerprinting, Registry, A11y Probe Dicts
# ---------------------------------------------------------------------------


def test_make_exploit_fingerprint_strips_volatile_noise() -> None:
    fp1 = make_exploit_fingerprint(
        category="uncaught_js_exception",
        selector="#crash-btn",
        error_signature=(
            "TypeError: Cannot read properties of null (reading 'boom')\n"
            "    at HTMLButtonElement.<anonymous> (http://127.0.0.1:41234/app.js:42:17)"
        ),
        viewport="desktop",
    )
    fp2 = make_exploit_fingerprint(
        category="uncaught_js_exception",
        selector="#crash-btn",
        error_signature=(
            "TypeError: Cannot read properties of null (reading 'boom')\n"
            "    at HTMLButtonElement.<anonymous> (http://127.0.0.1:59999/app.js:108:3)"
        ),
        viewport="desktop",
    )
    fp_mem1 = make_exploit_fingerprint(
        category="console_error",
        selector="#widget",
        error_signature="Render failed for object 0x7ffe8123ab00 at line 19, col 8",
        viewport="desktop",
    )
    fp_mem2 = make_exploit_fingerprint(
        category="console_error",
        selector="#widget",
        error_signature="Render failed for object 0xdeadbeef0042 at line 99, col 2",
        viewport="desktop",
    )
    fp_diff_vp = make_exploit_fingerprint(
        category="uncaught_js_exception",
        selector="#crash-btn",
        error_signature="TypeError: Cannot read properties of null (reading 'boom')",
        viewport="mobile",
    )
    fp_vis_a = make_exploit_fingerprint(
        category="visual_regression",
        selector="#hero-copy",
        error_signature="wcag_contrast_fail",
        viewport="desktop",
        visual_category="wcag_contrast_fail",
    )
    fp_vis_b = make_exploit_fingerprint(
        category="visual_regression",
        selector="#hero-copy",
        error_signature="horizontal_overflow",
        viewport="desktop",
        visual_category="horizontal_overflow",
    )

    assert len(fp1) == 40
    assert fp1 == fp2
    assert fp_mem1 == fp_mem2
    assert fp1 != fp_diff_vp
    assert fp_vis_a != fp_vis_b


def test_exploit_registry_deduplicates_counts_and_keeps_shortest_trace() -> None:
    registry = ExploitRegistry()
    fp = make_exploit_fingerprint(
        category="uncaught_js_exception",
        selector="#crash-btn",
        error_signature="TypeError: Cannot read properties of null (reading 'boom')",
        viewport="desktop",
    )

    long_steps = tuple(
        ActionStep(kind="click", selector=f"#step-{i}") for i in range(5)
    )
    short_steps = (
        ActionStep(kind="goto", value="http://127.0.0.1/buggy"),
        ActionStep(kind="click", selector="#crash-btn"),
    )
    medium_steps = tuple(
        ActionStep(kind="click", selector=f"#mid-{i}") for i in range(4)
    )

    for idx, trace in enumerate((long_steps, short_steps, medium_steps), start=1):
        finding = ExploitFinding(
            finding_id=f"f-{idx}",
            fingerprint=fp,
            category="uncaught_js_exception",
            severity="critical",
            title="Uncaught TypeError",
            summary="TypeError on click",
            vector="states",
            viewport="desktop",
            url="http://127.0.0.1/buggy",
            selector="#crash-btn",
            steps=trace,
        )
        registry.add(finding)

    assert len(registry) == 1
    deduped = registry.all_findings()[0]
    assert deduped.occurrence_count == 3
    assert deduped.steps == short_steps


def test_keyboard_a11y_probe_dict_contract_zero_fp_and_catches_trap_and_unclosable_modal() -> None:
    # Clean closable modal -> 0 findings
    clean_findings = evaluate_keyboard_a11y_probe(
        {
            "focus_trap": False,
            "modal_open": True,
            "escape_closed": True,
            "modal_unclosable": False,
            "modal_selector": "#demo-modal",
        },
        viewport="desktop",
        url="http://127.0.0.1/clean",
    )
    assert clean_findings == []

    # Focus trap + unclosable modal -> emits both with exact severities
    broken_findings = evaluate_keyboard_a11y_probe(
        {
            "focus_trap": True,
            "trap_selector": "#trapped-widget",
            "modal_open": True,
            "escape_closed": False,
            "modal_unclosable": True,
            "modal_selector": "#sticky-modal",
            "bbox_1000": [200, 150, 800, 750],
        },
        viewport="desktop",
        url="http://127.0.0.1/buggy",
    )
    cats = {f.category: f for f in broken_findings}
    assert set(cats.keys()) == {"keyboard_focus_trap", "modal_unclosable"}
    assert cats["keyboard_focus_trap"].severity in ("major", "critical")
    assert cats["keyboard_focus_trap"].selector == "#trapped-widget"
    assert cats["modal_unclosable"].severity == "critical"
    assert cats["modal_unclosable"].selector == "#sticky-modal"
    assert cats["modal_unclosable"].evidence.get("bbox_1000") == [200, 150, 800, 750]

    # Exact schema produced by adversary.run_keyboard_a11y_probe()
    adversary_shape_findings = evaluate_keyboard_a11y_probe(
        {
            "tabs_pressed": 20,
            "total_focusable_count": 6,
            "focus_trap_detected": True,
            "trap_reason": "focus_cycle_two_elements",
            "trap_elements": ["#loop-a", "#loop-b"],
            "open_modals_before": 1,
            "open_modals_after_escape": 1,
            "modal_has_visible_close": False,
            "modal_closed_on_escape": False,
            "modal_unclosable": True,
            "unclosable_modal_selectors": ["#blocking-dialog"],
        },
        viewport="desktop",
        url="http://127.0.0.1/buggy",
    )
    adv_cats = {f.category: f for f in adversary_shape_findings}
    assert set(adv_cats.keys()) == {"keyboard_focus_trap", "modal_unclosable"}
    assert adv_cats["keyboard_focus_trap"].selector == "#loop-a"
    assert adv_cats["modal_unclosable"].selector == "#blocking-dialog"
    assert adv_cats["modal_unclosable"].severity == "critical"

    # Closable modal in adversary schema -> 0 findings
    assert (
        evaluate_keyboard_a11y_probe(
            {
                "focus_trap_detected": False,
                "open_modals_before": 1,
                "open_modals_after_escape": 0,
                "modal_has_visible_close": True,
                "modal_closed_on_escape": True,
                "modal_unclosable": False,
                "unclosable_modal_selectors": [],
            },
            viewport="desktop",
            url="http://127.0.0.1/clean",
        )
        == []
    )


# ---------------------------------------------------------------------------
# 2. Live Playwright Tests: Zero False Positives on Clean Interactive App
# ---------------------------------------------------------------------------


def test_clean_interactive_app_produces_zero_false_positives(
    browser: Browser, fixture_server: str
) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    recorder = PageTelemetryRecorder(page)
    recorder.start()
    try:
        page.goto(f"{fixture_server}/clean", wait_until="networkidle")
        baseline = capture_visual_baseline(page, viewport="desktop")

        # Initial load (even with /favicon.ico returning 404) must have 0 findings
        load_tel = recorder.drain()
        assert load_tel.console_errors == []
        initial_findings = evaluate_action_exploits(
            page,
            telemetry=load_tel,
            viewport="desktop",
            check_xss_canary=True,
            check_broken_assets=True,
            check_visual_regression=True,
            baseline_snapshot=baseline,
        )
        assert initial_findings == []

        # Working interactive controls must produce 0 dead-click findings:
        # 1) Already-selected tab, 2) Switching tab, 3) Toggle button, 4) Background fetch button,
        # 5) <summary>, 6) Disabled button, 7) Submit button blocked by HTML5 required validation
        for sel in (
            "#tab-overview",
            "#tab-settings",
            "#tab-overview",
            "#toggle-btn",
            "#ping-btn",
            "#faq-summary",
            "#disabled-btn",
            "#submit-btn",
        ):
            probe = probe_dead_click(page, sel, telemetry=recorder)
            tel = recorder.drain()
            findings = evaluate_action_exploits(
                page,
                telemetry=tel,
                viewport="desktop",
                selector=sel,
                click_probe=probe,
                check_broken_assets=True,
                check_visual_regression=True,
                baseline_snapshot=baseline,
            )
            assert findings == [], f"Unexpected false positive on {sel}: {findings}"

        # Working modal opens and closes cleanly on Escape
        open_probe = probe_dead_click(page, "#open-modal-btn", telemetry=recorder)
        assert open_probe["is_dead_click"] is False
        page.keyboard.press("Escape")
        page.wait_for_timeout(50)
        assert page.locator("#modal-backdrop").evaluate("el => el.classList.contains('hidden')")
        modal_findings = evaluate_action_exploits(
            page,
            telemetry=recorder.drain(),
            viewport="desktop",
            a11y_probe={"focus_trap": False, "modal_open": True, "escape_closed": True},
        )
        assert modal_findings == []

        # Escaped search rendering of XSS payload must produce 0 XSS findings
        xss_payload = '<img src=x onerror="window.__pc_xss_fired=1" data-pc-xss-canary="1">'
        page.fill("#search-input", xss_payload)
        page.click("#search-btn")
        page.wait_for_timeout(50)
        assert detect_xss_canary(page)["detected"] is False
        search_findings = evaluate_action_exploits(
            page,
            telemetry=recorder.drain(),
            viewport="desktop",
            check_xss_canary=True,
            check_broken_assets=True,
        )
        assert search_findings == []
    finally:
        recorder.stop()
        context.close()


# ---------------------------------------------------------------------------
# 3. Live Playwright Tests: JS Crash, Console Error, HTTP 5xx, Chaos & Detach
# ---------------------------------------------------------------------------


def test_live_js_exception_deduplication_and_recorder_stop(
    browser: Browser, fixture_server: str
) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    recorder = PageTelemetryRecorder(page).start()
    registry = ExploitRegistry()
    try:
        page.goto(f"{fixture_server}/buggy", wait_until="networkidle")
        recorder.drain()

        # Trigger identical TypeError 3 times with varying step lengths
        step_variants = [
            (
                ActionStep(kind="goto", value=f"{fixture_server}/buggy"),
                ActionStep(kind="click", selector="#working-toggle"),
                ActionStep(kind="click", selector="#working-toggle"),
                ActionStep(kind="click", selector="#crash-btn"),
            ),
            (
                ActionStep(kind="goto", value=f"{fixture_server}/buggy"),
                ActionStep(kind="click", selector="#crash-btn"),
            ),
            (
                ActionStep(kind="goto", value=f"{fixture_server}/buggy"),
                ActionStep(kind="click", selector="#working-toggle"),
                ActionStep(kind="click", selector="#crash-btn"),
            ),
        ]
        for trace in step_variants:
            probe = probe_dead_click(page, "#crash-btn", telemetry=recorder, verify_twice=False)
            tel = recorder.drain()
            assert len(tel.page_errors) == 1
            findings = evaluate_action_exploits(
                page,
                telemetry=tel,
                viewport="desktop",
                selector="#crash-btn",
                steps=trace,
                click_probe=probe,
            )
            # Root-cause TypeError caught, NOT double-reported as dead_click_no_effect
            assert [f.category for f in findings] == ["uncaught_js_exception"]
            assert findings[0].severity == "critical"
            registry.add_many(findings)

        assert len(registry) == 1
        final_finding = registry.all_findings()[0]
        assert final_finding.occurrence_count == 3
        assert len(final_finding.steps) == 2

        # App console.error caught as major
        page.click("#console-err-btn")
        page.wait_for_timeout(40)
        console_findings = evaluate_action_exploits(
            page,
            telemetry=recorder.drain(),
            viewport="desktop",
            selector="#console-err-btn",
        )
        assert [f.category for f in console_findings] == ["console_error"]
        assert console_findings[0].severity == "major"

        # Stop recorder -> subsequent clicks must not accumulate telemetry
        recorder.stop()
        page.click("#crash-btn")
        page.wait_for_timeout(40)
        after_stop = recorder.drain()
        assert after_stop.page_errors == []
        assert after_stop.console_errors == []
    finally:
        recorder.stop()
        context.close()


def test_http_5xx_vs_chaos_injected_network_errors(
    browser: Browser, fixture_server: str
) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    recorder = PageTelemetryRecorder(page).start()
    try:
        page.goto(f"{fixture_server}/buggy", wait_until="networkidle")
        recorder.drain()

        # 1. Live non-chaos HTTP 500 -> critical http_5xx_crash
        page.click("#http-500-btn")
        page.wait_for_timeout(120)
        tel_real = recorder.drain()
        assert tel_real.requests_started >= 1
        assert len(tel_real.http_5xx) == 1
        real_findings = evaluate_action_exploits(
            page,
            telemetry=tel_real,
            viewport="desktop",
            selector="#http-500-btn",
        )
        assert [f.category for f in real_findings] == ["http_5xx_crash"]
        assert real_findings[0].severity == "critical"

        # 2. Chaos-tagged HTTP 500 handled gracefully by app -> 0 findings!
        page.click("#chaos-500-btn")
        page.wait_for_timeout(120)
        tel_chaos_ok = recorder.drain()
        assert len(tel_chaos_ok.http_5xx) == 1
        assert tel_chaos_ok.http_5xx[0]["injected_chaos"] is True
        chaos_ok_findings = evaluate_action_exploits(
            page,
            telemetry=tel_chaos_ok,
            viewport="desktop",
            selector="#chaos-500-btn",
            chaos_profile=NetworkChaosProfile(kind="http_500"),
        )
        assert chaos_ok_findings == []

        # 3. Chaos-tagged HTTP 500 where app fails to handle non-JSON -> catches uncaught JS crash ONLY!
        page.click("#chaos-crash-btn")
        page.wait_for_timeout(150)
        tel_chaos_crash = recorder.drain()
        chaos_crash_findings = evaluate_action_exploits(
            page,
            telemetry=tel_chaos_crash,
            viewport="desktop",
            selector="#chaos-crash-btn",
            chaos_profile=NetworkChaosProfile(kind="http_500"),
        )
        assert len(chaos_crash_findings) >= 1
        assert all(f.category != "http_5xx_crash" for f in chaos_crash_findings)
        assert any(
            f.category == "uncaught_js_exception" and f.severity == "critical"
            for f in chaos_crash_findings
        )

        # 4. Chaos-aborted fetch via page.route: handled gracefully -> 0 findings; unhandled -> critical crash
        page.route("**/api/chaos-abort", lambda route: route.abort())
        page.click("#chaos-abort-safe-btn")
        page.wait_for_timeout(120)
        tel_abort_safe = recorder.drain()
        assert len(tel_abort_safe.network_failures) >= 1
        abort_safe_findings = evaluate_action_exploits(
            page,
            telemetry=tel_abort_safe,
            viewport="desktop",
            selector="#chaos-abort-safe-btn",
            chaos_profile=NetworkChaosProfile(kind="network_abort"),
            ignore_injected_network_errors=True,
            report_network_failures=True,
        )
        assert abort_safe_findings == []

        page.click("#chaos-abort-crash-btn")
        page.wait_for_timeout(120)
        tel_abort_crash = recorder.drain()
        abort_crash_findings = evaluate_action_exploits(
            page,
            telemetry=tel_abort_crash,
            viewport="desktop",
            selector="#chaos-abort-crash-btn",
            chaos_profile=NetworkChaosProfile(kind="network_abort"),
            ignore_injected_network_errors=True,
            report_network_failures=True,
        )
        assert [f.category for f in abort_crash_findings] == ["uncaught_js_exception"]
        assert abort_crash_findings[0].severity == "critical"
    finally:
        recorder.stop()
        context.close()


def test_strict_console_mode_captures_favicon_404_while_default_ignores_it(
    browser: Browser, fixture_server: str
) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    strict_rec = PageTelemetryRecorder(page, strict_console=True).start()
    default_rec = PageTelemetryRecorder(page, strict_console=False).start()
    try:
        page.goto(f"{fixture_server}/clean", wait_until="networkidle")
        # Headless Chromium skips automatic favicon fetches, so trigger the exact 404 resource request.
        page.evaluate("() => fetch('/favicon.ico').catch(() => {})")
        page.wait_for_timeout(120)
        strict_tel = strict_rec.drain()
        default_tel = default_rec.drain()
        assert default_tel.console_errors == []
        assert len(strict_tel.console_errors) >= 1
        assert evaluate_action_exploits(page, telemetry=default_tel, viewport="desktop") == []
        strict_findings = evaluate_action_exploits(
            page, telemetry=strict_tel, viewport="desktop", strict_console=True
        )
        assert [f.category for f in strict_findings] == ["console_error"]
    finally:
        strict_rec.stop()
        default_rec.stop()
        context.close()


# ---------------------------------------------------------------------------
# 4. Live Playwright Tests: XSS Reflection, Dead Click, Broken Assets
# ---------------------------------------------------------------------------


def test_xss_raw_html_reflection_and_no_spurious_broken_canary_asset(
    browser: Browser, fixture_server: str
) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    recorder = PageTelemetryRecorder(page).start()
    try:
        page.goto(f"{fixture_server}/buggy", wait_until="networkidle")
        recorder.drain()

        assert detect_xss_canary(page)["detected"] is False

        payload = '<img src=x onerror="window.__pc_xss_fired=1" data-pc-xss-canary="1">'
        page.fill("#xss-input", payload)
        page.click("#xss-render-btn")
        page.wait_for_timeout(100)

        xss_info = detect_xss_canary(page)
        assert xss_info["detected"] is True
        assert xss_info["script_executed"] is True
        assert xss_info["canary_count"] == 1
        assert xss_info["bbox_1000"] is not None

        findings = evaluate_action_exploits(
            page,
            telemetry=recorder.drain(),
            viewport="desktop",
            vector="inputs",
            selector="#xss-input",
            check_xss_canary=True,
        )
        xss_findings = [f for f in findings if f.category == "xss_raw_html_reflection"]
        assert len(xss_findings) == 1
        assert xss_findings[0].severity == "critical"

        # Broken asset scan must ignore the injected XSS canary img (only report real #broken-visible-img)
        broken = detect_broken_assets(page)
        assert [item["selector"] for item in broken] == ["#broken-visible-img"]
    finally:
        recorder.stop()
        context.close()


def test_dead_click_detector_precision_and_broken_assets_lazy_exclusion(
    browser: Browser, fixture_server: str
) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    recorder = PageTelemetryRecorder(page).start()
    try:
        page.goto(f"{fixture_server}/buggy", wait_until="networkidle")
        recorder.drain()

        # 1. Truly dead button -> advisory minor dead_click_no_effect (verified twice)
        dead_probe = probe_dead_click(page, "#dead-btn", telemetry=recorder, verify_twice=True)
        assert dead_probe["eligible"] is True
        assert dead_probe["verified_twice"] is True
        assert dead_probe["is_dead_click"] is True

        dead_findings = evaluate_action_exploits(
            page,
            telemetry=recorder.drain(),
            viewport="desktop",
            selector="#dead-btn",
            click_probe=dead_probe,
        )
        assert [f.category for f in dead_findings] == ["dead_click_no_effect"]
        assert dead_findings[0].severity == "minor"
        assert "Suspected ineffective control (no observable effect): #dead-btn" == dead_findings[0].title
        assert dead_findings[0].classification == "newly_discovered_state"
        assert dead_findings[0].evidence.get("bbox_1000") is not None

        # 2. Working toggle, disabled button, passive text, label, and input -> 0 dead clicks
        for safe_sel in (
            "#working-toggle",
            "#disabled-btn",
            "#passive-text",
            "#passive-label",
            "#xss-input",
        ):
            probe = probe_dead_click(page, safe_sel, telemetry=recorder, verify_twice=True)
            assert probe["is_dead_click"] is False, f"False dead-click on {safe_sel}: {probe}"
            safe_findings = evaluate_action_exploits(
                page,
                telemetry=recorder.drain(),
                viewport="desktop",
                selector=safe_sel,
                click_probe=probe,
            )
            assert [f for f in safe_findings if f.category == "dead_click_no_effect"] == []

        # 3. Broken assets: catches visible broken img, skips hidden broken img
        broken = detect_broken_assets(page)
        assert len(broken) == 1
        assert broken[0]["selector"] == "#broken-visible-img"
        assert broken[0]["natural_width"] == 0
        assert len(broken[0]["bbox_1000"]) == 4

        asset_findings = evaluate_action_exploits(
            page,
            telemetry=ActionTelemetry(),
            viewport="desktop",
            check_broken_assets=True,
        )
        assert [f.category for f in asset_findings] == ["broken_asset_404"]
        assert asset_findings[0].severity == "major"
        assert asset_findings[0].title.startswith("Unavailable image (naturalWidth=0): ")
        assert "/assets/does-not-exist.png" in asset_findings[0].title
        assert asset_findings[0].component_group == "#broken-visible-img"
    finally:
        recorder.stop()
        context.close()


# ---------------------------------------------------------------------------
# 5. Live Playwright Tests: Differential Visual Regression & Annotated PNG
# ---------------------------------------------------------------------------


def test_differential_visual_oracle_catches_only_new_regressions_and_annotates_png(
    browser: Browser, fixture_server: str, tmp_path: Path
) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    try:
        page.goto(f"{fixture_server}/visual", wait_until="networkidle")

        # Initial page has pre-existing #legacy-low-contrast defect in baseline
        baseline = capture_visual_baseline(page, viewport="desktop")
        assert any(e.selector == "#legacy-low-contrast" for e in baseline.entries)

        # Before mutation -> differential oracle reports ZERO new visual regressions
        clean_diff = detect_differential_visual_exploits(
            page,
            viewport="desktop",
            baseline_snapshot=baseline,
            include_taste=False,
        )
        assert clean_diff == []

        # Toggle dark mode -> #hero-copy contrast breaks while #legacy-low-contrast already existed
        page.click("#dark-mode-toggle")
        page.wait_for_timeout(60)
        dark_findings = detect_differential_visual_exploits(
            page,
            viewport="desktop",
            baseline_snapshot=baseline,
            include_taste=False,
            vector="viewports",
        )
        assert len(dark_findings) >= 1
        assert all(f.category == "visual_regression" for f in dark_findings)
        assert not any(f.selector == "#legacy-low-contrast" for f in dark_findings)
        hero_findings = [
            f
            for f in dark_findings
            if f.visual_category == "wcag_contrast_fail" and f.selector == "#hero-copy"
        ]
        assert len(hero_findings) == 1
        hero_finding = hero_findings[0]
        assert hero_finding.evidence.get("bbox_1000") is not None

        # Capture annotated PNG screenshot with red highlight box + title badge
        shot_path_str = capture_exploit_screenshot(page, hero_finding, tmp_path)
        assert shot_path_str is not None
        shot_path = Path(shot_path_str)
        assert shot_path == tmp_path / "screenshots" / f"{hero_finding.finding_id}.png"
        assert shot_path.is_file()

        img = Image.open(shot_path).convert("RGB")
        assert img.size == (1440, 900)
        arr = np.asarray(img)
        # Verify crisp red highlight pixels (#dc2626 -> high R, low G, low B) were drawn
        red_mask = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
        assert int(red_mask.sum()) > 150

        # Toggle back to light, then inject long unbroken token -> catches horizontal_overflow
        page.click("#dark-mode-toggle")
        page.click("#overflow-trigger")
        page.wait_for_timeout(60)
        overflow_findings = detect_differential_visual_exploits(
            page,
            viewport="desktop",
            baseline_snapshot=baseline,
            include_taste=False,
            vector="dirty_data",
        )
        assert any(f.visual_category == "horizontal_overflow" for f in overflow_findings)
        assert not any(f.selector == "#legacy-low-contrast" for f in overflow_findings)

        # Capture clean PNG when evidence has no bbox_1000
        no_box_finding = ExploitFinding(
            finding_id="no-box-example",
            fingerprint="0" * 40,
            category="uncaught_js_exception",
            severity="critical",
            title="Page Crash",
            summary="Uncaught error",
            vector="states",
            viewport="desktop",
            url=page.url,
            evidence={},
        )
        plain_shot = capture_exploit_screenshot(page, no_box_finding, tmp_path)
        assert plain_shot is not None
        assert Image.open(plain_shot).size == (1440, 900)
    finally:
        context.close()


def test_differential_visual_oracle_supports_se_viewport_preset(
    browser: Browser, fixture_server: str
) -> None:
    context = browser.new_context(viewport={"width": 320, "height": 568}, is_mobile=True)
    page = context.new_page()
    try:
        page.goto(f"{fixture_server}/visual", wait_until="networkidle")
        baseline = capture_visual_baseline(page, viewport="se")
        assert (
            detect_differential_visual_exploits(
                page,
                viewport="se",
                baseline_snapshot=baseline,
                include_taste=False,
            )
            == []
        )
        page.click("#overflow-trigger")
        page.wait_for_timeout(50)
        findings = detect_differential_visual_exploits(
            page,
            viewport="se",
            baseline_snapshot=baseline,
            include_taste=False,
        )
        assert any(f.visual_category == "horizontal_overflow" and f.viewport == "se" for f in findings)
    finally:
        context.close()


def test_annotate_exploit_box_truncates_long_label_on_narrow_mobile_without_hanging() -> None:
    """Poteto regression: long badge titles on 320px/390px mobile PNGs must terminate cleanly."""
    import io
    import time

    from pixelcritic.fuzzer.oracle import _annotate_exploit_box

    buf = io.BytesIO()
    Image.new("RGB", (320, 568), (248, 250, 252)).save(buf, format="PNG")
    t0 = time.perf_counter()
    out = _annotate_exploit_box(
        buf.getvalue(),
        bbox_1000=(20, 40, 960, 260),
        badge_title="Visual regression: horizontal_overflow (section.very-long-selector > div:nth-of-type(3) > button#primary-cta-overflow)",
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Badge truncation hung: {elapsed:.2f}s"
    assert Image.open(io.BytesIO(out)).size == (320, 568)


# ---------------------------------------------------------------------------
# 6. Poteto P0 Checks: Component-Family Grouping, Stack Frames, Honest Oracle
# ---------------------------------------------------------------------------


def test_normalize_component_group_strips_dynamic_ids_and_nth_indices() -> None:
    assert normalize_component_group("#score_50903153") == '*[id^="score_"]'
    assert (
        normalize_component_group(r"#\35 0903220 > td:nth-of-type(1) > span.rank")
        == "td > span.rank"
    )
    assert normalize_component_group("article:nth-of-type(3) > p:nth-of-type(3)") == "article > p"
    assert (
        normalize_component_group("ul.filters > li:nth-of-type(3) > a")
        == "ul.filters > li > a"
    )
    assert (
        normalize_component_group("#item-a1b2c3d4-e5f6 > span.badge")
        == '*[id^="item-"] > span.badge'
    )
    assert (
        normalize_component_group("#item-a1b2c3d4-e5f6-4789-abcd-ef0123456789 > span.badge")
        == '*[id^="item-"] > span.badge'
    )
    assert normalize_component_group("div.metrics > div:nth-child(2) > span.metric-sub") == (
        "div.metrics > div > span.metric-sub"
    )
    assert normalize_component_group(r"#\35 0903220") == "*[id]"
    assert (
        normalize_component_group(r"tr#\35 0903220.athing > td:nth-of-type(3) > span.sitebit")
        == "tr.athing > td > span.sitebit"
    )
    assert normalize_component_group("span#score_50903153.score") == 'span[id^="score_"].score'
    assert normalize_component_group(r"#\3a r1\3a  > div.card") == "div.card"
    assert (
        normalize_component_group("settings-modal >> #plan-settings-modal > div:nth-of-type(2) > button")
        == "settings-modal >> #plan-settings-modal > div > button"
    )
    # Static semantic IDs and attribute selectors containing # must stay untouched
    assert normalize_component_group("#hero-copy") == "#hero-copy"
    assert normalize_component_group("#legacy-low-contrast") == "#legacy-low-contrast"
    assert normalize_component_group("#http-500-btn") == "#http-500-btn"
    assert normalize_component_group("#card-facade") == "#card-facade"
    assert normalize_component_group("a[href='#12345']") == "a[href='#12345']"
    assert normalize_component_group("") == ""


def test_hn_30_score_rows_and_pulseboard_cards_collapse_into_component_groups() -> None:
    registry = ExploitRegistry()

    # 30 simulated HN #score_509031XX contrast defects -> 1 single grouped finding!
    for i in range(30):
        sel = f"#score_509031{i:02d}"
        fp = make_exploit_fingerprint(
            category="visual_regression",
            selector=sel,
            error_signature="wcag_contrast_fail",
            viewport="desktop",
            visual_category="wcag_contrast_fail",
        )
        registry.add(
            ExploitFinding(
                finding_id=f"vis-{i}",
                fingerprint=fp,
                category="visual_regression",
                severity="major",
                title=f"Visual regression: wcag_contrast_fail ({sel})",
                summary="Low contrast score label",
                vector="states",
                viewport="desktop",
                url="https://news.ycombinator.com/news?p=2",
                selector=sel,
                visual_category="wcag_contrast_fail",
            )
        )

    assert len(registry) == 1
    score_finding = registry.all_findings()[0]
    assert score_finding.occurrence_count == 30
    assert score_finding.component_group == '*[id^="score_"]'
    assert len(score_finding.sample_selectors) == 5
    assert score_finding.sample_selectors == (
        "#score_50903100",
        "#score_50903101",
        "#score_50903102",
        "#score_50903103",
        "#score_50903104",
    )

    # 30 HN rank rows (#\35 09032XX > td:nth-of-type(1) > span.rank) -> 1 additional finding!
    for i in range(30):
        sel = rf"#\35 09032{i:02d} > td:nth-of-type(1) > span.rank"
        fp = make_exploit_fingerprint(
            category="visual_regression",
            selector=sel,
            error_signature="wcag_contrast_fail",
            viewport="desktop",
            visual_category="wcag_contrast_fail",
        )
        registry.add(
            ExploitFinding(
                finding_id=f"rank-{i}",
                fingerprint=fp,
                category="visual_regression",
                severity="major",
                title="Visual regression: wcag_contrast_fail",
                summary="Low contrast rank",
                vector="states",
                viewport="desktop",
                url="https://news.ycombinator.com/news?p=2",
                selector=sel,
                visual_category="wcag_contrast_fail",
            )
        )

    assert len(registry) == 2
    by_group = {f.component_group: f for f in registry.all_findings()}
    assert by_group["td > span.rank"].occurrence_count == 30
    assert len(by_group["td > span.rank"].sample_selectors) == 5

    # 3 identical PulseBoard .metric-sub dark-mode cards -> 1 grouped finding
    pb_registry = ExploitRegistry()
    for i in range(1, 4):
        sel = f"div.metrics > div:nth-of-type({i}) > span.metric-sub"
        fp = make_exploit_fingerprint(
            category="visual_regression",
            selector=sel,
            error_signature="wcag_contrast_fail",
            viewport="desktop",
            visual_category="wcag_contrast_fail",
        )
        pb_registry.add(
            ExploitFinding(
                finding_id=f"pb-{i}",
                fingerprint=fp,
                category="visual_regression",
                severity="major",
                title="Visual regression: wcag_contrast_fail",
                summary="Dark-mode contrast collapse",
                vector="viewports",
                viewport="desktop",
                url="http://127.0.0.1/app1",
                selector=sel,
                visual_category="wcag_contrast_fail",
            )
        )
    assert len(pb_registry) == 1
    pb_f = pb_registry.all_findings()[0]
    assert pb_f.occurrence_count == 3
    assert pb_f.component_group == "div.metrics > div > span.metric-sub"
    assert len(pb_f.sample_selectors) == 3

    # 10 broken thumbnails in the same repeating list -> 1 grouped broken_asset_404 finding
    img_registry = ExploitRegistry()
    for i in range(1, 11):
        sel = f"ul.gallery > li:nth-of-type({i}) > img.thumb"
        fp = make_exploit_fingerprint(
            category="broken_asset_404",
            selector=sel,
            error_signature=f"http://127.0.0.1/img/{i}.png",
            viewport="desktop",
        )
        img_registry.add(
            ExploitFinding(
                finding_id=f"img-{i}",
                fingerprint=fp,
                category="broken_asset_404",
                severity="major",
                title=f"Unavailable image (naturalWidth=0): http://127.0.0.1/img/{i}.png",
                summary="Unavailable image",
                vector="states",
                viewport="desktop",
                url="http://127.0.0.1/gallery",
                selector=sel,
            )
        )
    assert len(img_registry) == 1
    img_f = img_registry.all_findings()[0]
    assert img_f.occurrence_count == 10
    assert img_f.component_group == "ul.gallery > li > img.thumb"
    assert len(img_f.sample_selectors) == 5


def test_exploit_registry_shorter_trace_synchronizes_evidence_and_clears_stale_screenshot() -> None:
    registry = ExploitRegistry()
    fp = make_exploit_fingerprint(
        category="visual_regression",
        selector="#score_101",
        error_signature="wcag_contrast_fail",
        viewport="desktop",
        visual_category="wcag_contrast_fail",
    )

    long_steps = (
        ActionStep(kind="goto", value="http://127.0.0.1/p1"),
        ActionStep(kind="click", selector="#next-1"),
        ActionStep(kind="click", selector="#next-2"),
        ActionStep(kind="click", selector="#next-3"),
    )
    short_steps = (
        ActionStep(kind="goto", value="http://127.0.0.1/p1"),
        ActionStep(kind="click", selector="#next-fast"),
    )
    longer_steps = long_steps + (ActionStep(kind="click", selector="#next-4"),)

    f_long = ExploitFinding(
        finding_id="f-long",
        fingerprint=fp,
        category="visual_regression",
        severity="major",
        title="Visual regression: wcag_contrast_fail (*[id^=\"score_\"])",
        summary="Long-trace occurrence",
        vector="states",
        viewport="desktop",
        url="http://127.0.0.1/p4",
        selector="#score_101",
        visual_category="wcag_contrast_fail",
        evidence={"bbox_1000": [10, 10, 80, 40], "source": "long"},
        steps=long_steps,
    )
    stored1, updated1 = registry.add_with_status(f_long)
    assert updated1 is True
    assert registry.last_trace_updated is True
    registry.update_artifacts(fp, screenshot_path="/tmp/stale-long.png", repro_py_path="/tmp/stale.py")

    # Adopting a shorter trace MUST replace evidence, url, selector, and invalidate stale screenshot!
    f_short = ExploitFinding(
        finding_id="f-short",
        fingerprint=fp,
        category="visual_regression",
        severity="major",
        title="Visual regression: wcag_contrast_fail (*[id^=\"score_\"])",
        summary="Short-trace occurrence",
        vector="states",
        viewport="desktop",
        url="http://127.0.0.1/p2",
        selector="#score_202",
        visual_category="wcag_contrast_fail",
        evidence={"bbox_1000": [300, 400, 600, 460], "source": "short"},
        steps=short_steps,
    )
    stored2, updated2 = registry.add_with_status(f_short)
    assert updated2 is True
    assert registry.last_trace_updated is True
    assert stored2.occurrence_count == 2
    assert stored2.steps == short_steps
    assert stored2.url == "http://127.0.0.1/p2"
    assert stored2.selector == "#score_202"
    assert stored2.evidence == {"bbox_1000": [300, 400, 600, 460], "source": "short"}
    assert stored2.screenshot_path is None
    assert stored2.repro_py_path is None
    assert "#score_101" in stored2.sample_selectors and "#score_202" in stored2.sample_selectors

    # Re-attach synchronized screenshot for the short trace, then add a longer trace
    registry.update_artifacts(fp, screenshot_path="/tmp/fresh-short.png")
    f_longer = ExploitFinding(
        finding_id="f-longer",
        fingerprint=fp,
        category="visual_regression",
        severity="major",
        title="Visual regression: wcag_contrast_fail (*[id^=\"score_\"])",
        summary="Even longer occurrence",
        vector="states",
        viewport="desktop",
        url="http://127.0.0.1/p5",
        selector="#score_303",
        visual_category="wcag_contrast_fail",
        evidence={"bbox_1000": [1, 1, 2, 2], "source": "longer"},
        steps=longer_steps,
    )
    stored3, updated3 = registry.add_with_status(f_longer)
    assert updated3 is False
    assert registry.last_trace_updated is False
    assert stored3.occurrence_count == 3
    assert stored3.steps == short_steps
    assert stored3.evidence == {"bbox_1000": [300, 400, 600, 460], "source": "short"}
    assert stored3.screenshot_path == "/tmp/fresh-short.png"
    assert stored3.sample_selectors == ("#score_101", "#score_202", "#score_303")


def test_js_exception_fingerprint_preserves_stack_frame_location() -> None:
    # Same error in same script/function across different ports, lines, and triggering buttons -> SAME
    fp_cart_a = make_exploit_fingerprint(
        category="uncaught_js_exception",
        selector="#btn-a",
        error_signature=(
            "TypeError: Cannot read properties of undefined (reading 'length')\n"
            "    at applyDiscount (http://127.0.0.1:41234/static/cart.js?v=1:42:17)"
        ),
        viewport="desktop",
    )
    fp_cart_b = make_exploit_fingerprint(
        category="uncaught_js_exception",
        selector="#btn-b",
        error_signature=(
            "TypeError: Cannot read properties of undefined (reading 'length')\n"
            "    at applyDiscount (http://localhost:59999/static/cart.js?v=2:108:3)"
        ),
        viewport="desktop",
    )
    assert fp_cart_a == fp_cart_b

    # Same generic TypeError message in a DIFFERENT script file -> MUST STAY SEPARATE!
    fp_nav = make_exploit_fingerprint(
        category="uncaught_js_exception",
        selector="#btn-b",
        error_signature=(
            "TypeError: Cannot read properties of undefined (reading 'length')\n"
            "    at renderHeader (http://127.0.0.1:41234/static/nav.js:15:9)"
        ),
        viewport="desktop",
    )
    assert fp_cart_a != fp_nav

    # Same generic TypeError in two different functions inside the same bundle -> SEPARATE!
    fp_bundle_a = make_exploit_fingerprint(
        category="uncaught_js_exception",
        selector="#btn-a",
        error_signature=(
            "TypeError: Cannot read properties of null (reading 'value')\n"
            "    at formatCart (http://127.0.0.1:41234/bundle.js:12:5)"
        ),
        viewport="desktop",
    )
    fp_bundle_b = make_exploit_fingerprint(
        category="uncaught_js_exception",
        selector="#btn-b",
        error_signature=(
            "TypeError: Cannot read properties of null (reading 'value')\n"
            "    at renderSidebar (http://127.0.0.1:41234/bundle.js:99:3)"
        ),
        viewport="desktop",
    )
    assert fp_bundle_a != fp_bundle_b

    # Skips builtin Array.map (<anonymous>) to anchor on the first meaningful app script frame
    fp_builtin_wrapped = make_exploit_fingerprint(
        category="uncaught_js_exception",
        selector="#btn-a",
        error_signature=(
            "TypeError: Cannot read properties of undefined (reading 'length')\n"
            "    at Array.map (<anonymous>)\n"
            "    at applyDiscount (http://127.0.0.1:41234/static/cart.js:44:9)"
        ),
        viewport="desktop",
    )
    assert fp_builtin_wrapped == fp_cart_a


def test_filter_baseline_component_debt_suppresses_hn_page2_and_keeps_new_regressions() -> None:
    page1_baseline = BaselineSnapshot(
        schema_version="1.0",
        created_at="2026-12-15T00:00:00Z",
        url="https://news.ycombinator.com/",
        viewport="desktop",
        entries=(
            BaselineEntry(
                fingerprint="wcag_contrast_fail:desktop:aaa",
                category="wcag_contrast_fail",
                severity="major",
                viewport="desktop",
                selector="#score_11111111",
            ),
            BaselineEntry(
                fingerprint="wcag_contrast_fail:desktop:bbb",
                category="wcag_contrast_fail",
                severity="major",
                viewport="desktop",
                selector=r"#\31 1111111 > td:nth-of-type(1) > span.rank",
            ),
            BaselineEntry(
                fingerprint="wcag_contrast_fail:desktop:ccc",
                category="wcag_contrast_fail",
                severity="major",
                viewport="desktop",
                selector=r"#\31 1111111 > td:nth-of-type(3) > span.sitebit",
            ),
        ),
    )

    keys = capture_component_baseline_keys(page1_baseline)
    assert keys == frozenset(
        {
            ("wcag_contrast_fail", '*[id^="score_"]'),
            ("wcag_contrast_fail", "td > span.rank"),
            ("wcag_contrast_fail", "td > span.sitebit"),
        }
    )

    def _vis(sel: str, vis_cat: str) -> ExploitFinding:
        fp = make_exploit_fingerprint(
            "visual_regression", sel, vis_cat, "desktop", visual_category=vis_cat
        )
        return ExploitFinding(
            finding_id=f"v-{vis_cat}-{sel}",
            fingerprint=fp,
            category="visual_regression",
            severity="major",
            title=f"Visual regression: {vis_cat}",
            summary=vis_cat,
            vector="states",
            viewport="desktop",
            url="https://news.ycombinator.com/news?p=2",
            selector=sel,
            visual_category=vis_cat,
            component_group=normalize_component_group(sel),
        )

    page2_findings = [
        _vis("#score_99999999", "wcag_contrast_fail"),  # pre-existing debt -> SUPPRESS
        _vis(r"#\39 9999999 > td:nth-of-type(1) > span.rank", "wcag_contrast_fail"),  # SUPPRESS
        _vis(r"#\39 9999999 > td:nth-of-type(3) > span.sitebit", "wcag_contrast_fail"),  # SUPPRESS
        _vis("#score_99999999", "horizontal_overflow"),  # NEW visual category -> KEEP
        _vis("#new-promo-banner", "wcag_contrast_fail"),  # NEW component family -> KEEP
        ExploitFinding(
            finding_id="js-1",
            fingerprint="f" * 40,
            category="uncaught_js_exception",
            severity="critical",
            title="Uncaught JS exception",
            summary="Real crash",
            vector="states",
            viewport="desktop",
            url="https://news.ycombinator.com/news?p=2",
            selector="#more-link",
        ),  # Functional crash -> ALWAYS KEEP
    ]

    filtered = filter_baseline_component_debt(page2_findings, page1_baseline)
    assert [(f.category, f.visual_category, f.selector) for f in filtered] == [
        ("visual_regression", "horizontal_overflow", "#score_99999999"),
        ("visual_regression", "wcag_contrast_fail", "#new-promo-banner"),
        ("uncaught_js_exception", "", "#more-link"),
    ]


def test_four_way_finding_classification_and_override() -> None:
    for vec in ("viewports", "dirty_data", "chaos"):
        assert classify_finding_vector(vec) == "stress_induced"
    for vec in ("states", "inputs", "a11y"):
        assert classify_finding_vector(vec) == "newly_discovered_state"
    assert classify_finding_vector("states", classification="pr_regression") == "pr_regression"
    assert classify_finding_vector("viewports", classification="existing_debt") == "existing_debt"

    with pytest.raises(ValueError, match="Unsupported finding classification"):
        classify_finding_vector("states", classification="bogus")  # type: ignore[arg-type]

    # Propagates through evaluate_action_exploits and evaluate_keyboard_a11y_probe
    stress_findings = evaluate_action_exploits(
        telemetry=ActionTelemetry(page_errors=["TypeError: boom"]),
        viewport="desktop",
        vector="chaos",
    )
    assert len(stress_findings) == 1
    assert stress_findings[0].classification == "stress_induced"

    pr_findings = evaluate_action_exploits(
        telemetry=ActionTelemetry(page_errors=["TypeError: boom"]),
        viewport="desktop",
        vector="states",
        classification="pr_regression",
    )
    assert len(pr_findings) == 1
    assert pr_findings[0].classification == "pr_regression"

    a11y_findings = evaluate_keyboard_a11y_probe(
        {"focus_trap": True, "trap_selector": "#trap"},
        viewport="desktop",
        url="http://127.0.0.1/app",
        vector="a11y",
    )
    assert a11y_findings[0].classification == "newly_discovered_state"
    a11y_pr = evaluate_keyboard_a11y_probe(
        {"focus_trap": True, "trap_selector": "#trap"},
        viewport="desktop",
        url="http://127.0.0.1/app",
        vector="a11y",
        classification="pr_regression",
    )
    assert a11y_pr[0].classification == "pr_regression"


def test_xss_reflection_distinguishes_script_execution_vs_html_reflection_only(
    browser: Browser, fixture_server: str
) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    recorder = PageTelemetryRecorder(page).start()
    try:
        page.goto(f"{fixture_server}/buggy", wait_until="networkidle")
        recorder.drain()

        # Case 1: Unescaped HTML reflection ONLY (no script execution observed) -> major
        html_only_payload = '<span data-pc-xss-canary="1">reflected-markup</span>'
        page.fill("#xss-input", html_only_payload)
        page.click("#xss-render-btn")
        page.wait_for_timeout(80)

        findings_reflected = evaluate_action_exploits(
            page,
            telemetry=recorder.drain(),
            viewport="desktop",
            vector="inputs",
            selector="#xss-input",
            check_xss_canary=True,
        )
        xss_reflected = [f for f in findings_reflected if f.category == "xss_raw_html_reflection"]
        assert len(xss_reflected) == 1
        assert xss_reflected[0].severity == "major"
        assert xss_reflected[0].evidence.get("script_executed") is False
        assert "Unescaped HTML reflection (no script execution observed) in " in xss_reflected[0].title

        # Case 2: Observed script execution (window.__pc_xss_fired === 1) -> critical
        exec_payload = '<img src=x onerror="window.__pc_xss_fired=1" data-pc-xss-canary="1">'
        page.fill("#xss-input", exec_payload)
        page.click("#xss-render-btn")
        page.wait_for_timeout(100)

        findings_exec = evaluate_action_exploits(
            page,
            telemetry=recorder.drain(),
            viewport="desktop",
            vector="inputs",
            selector="#xss-input",
            check_xss_canary=True,
        )
        xss_exec = [f for f in findings_exec if f.category == "xss_raw_html_reflection"]
        assert len(xss_exec) == 1
        assert xss_exec[0].severity == "critical"
        assert xss_exec[0].evidence.get("script_executed") is True
        assert "XSS script execution via raw HTML injection in " in xss_exec[0].title
    finally:
        recorder.stop()
        context.close()


def test_safe_mode_blocked_403_produces_zero_spurious_findings(
    browser: Browser, fixture_server: str
) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    recorder = PageTelemetryRecorder(page, strict_console=True).start()
    try:
        page.route(
            "**/api/safe-mode-mutate",
            lambda route: route.fulfill(
                status=403,
                headers={
                    SAFE_MODE_BLOCKED_HEADER_NAME: "1",
                    "Content-Type": "application/json",
                },
                body='{"blocked":true,"reason":"safe_mode"}',
            ),
        )
        page.goto(f"{fixture_server}/clean", wait_until="networkidle")
        recorder.drain()

        # Trigger a blocked POST mutation -> Chromium logs 403 console noise, recorder MUST ignore it!
        page.evaluate(
            "() => fetch('/api/safe-mode-mutate', { method: 'POST', body: '{}' }).catch(() => {})"
        )
        page.wait_for_timeout(150)
        tel = recorder.drain()

        assert tel.console_errors == []
        assert tel.console_error_entries == []
        assert tel.http_5xx == []
        assert tel.network_failures == []
        assert len(tel.safe_mode_blocked_urls) == 1
        assert tel.safe_mode_blocked_urls[0].endswith("/api/safe-mode-mutate")

        findings = evaluate_action_exploits(
            page,
            telemetry=tel,
            viewport="desktop",
            strict_console=True,
            report_network_failures=True,
        )
        assert findings == []
    finally:
        recorder.stop()
        context.close()


def test_live_js_exceptions_in_distinct_functions_keep_distinct_fingerprints(
    browser: Browser,
) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    recorder = PageTelemetryRecorder(page).start()
    registry = ExploitRegistry()
    try:
        page.set_content(
            """<!doctype html>
            <html><body>
              <button id="b1">Cart Crash</button>
              <button id="b2">Sidebar Crash</button>
              <script>
                function cartCalculateTotal() { const x = null; return x.length; }
                function sidebarRenderBadges() { const y = null; return y.length; }
                document.getElementById("b1").addEventListener("click", cartCalculateTotal);
                document.getElementById("b2").addEventListener("click", sidebarRenderBadges);
              </script>
            </body></html>"""
        )
        recorder.drain()

        page.click("#b1")
        page.wait_for_timeout(40)
        f1 = evaluate_action_exploits(
            page, telemetry=recorder.drain(), viewport="desktop", selector="#b1"
        )
        assert len(f1) == 1

        page.click("#b2")
        page.wait_for_timeout(40)
        f2 = evaluate_action_exploits(
            page, telemetry=recorder.drain(), viewport="desktop", selector="#b2"
        )
        assert len(f2) == 1

        registry.add_many(f1)
        registry.add_many(f2)
        assert len(registry) == 2
        assert f1[0].fingerprint != f2[0].fingerprint
    finally:
        recorder.stop()
        context.close()


def test_live_hn_page2_suppresses_preexisting_component_debt_and_groups_new_family(
    browser: Browser,
) -> None:
    """Live browser check: HN page 1 -> page 2 suppresses pre-existing #score_* & .rank contrast
    debt while still catching & grouping genuinely new component-family regressions."""
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    try:
        rows_p1 = "\n".join(
            f'<tr id="{50903100 + i}"><td><span class="rank">{i + 1}.</span></td>'
            f'<td><span id="score_{50903100 + i}" class="score">{10 + i} points</span></td></tr>'
            for i in range(10)
        )
        page.set_content(
            f"""<!doctype html>
            <html lang="en"><head><meta charset="utf-8"><style>
              body {{ margin: 0; padding: 16px; background: #f6f6ef; color: #000000; font-family: sans-serif; }}
              .rank, .score {{ color: #c4c4b8; font-size: 13px; }}
              .new-alert {{ color: #d6d6ca; font-size: 13px; }}
            </style></head><body>
              <table id="hn-list"><tbody>{rows_p1}</tbody></table>
            </body></html>"""
        )

        baseline_p1 = capture_visual_baseline(page, viewport="desktop")
        keys_p1 = capture_component_baseline_keys(baseline_p1)
        assert ("wcag_contrast_fail", '*[id^="score_"]') in keys_p1
        assert ("wcag_contrast_fail", "td > span.rank") in keys_p1

        # Navigate to simulated "page 2" with completely new story IDs AND 4 newly introduced .new-alert items
        page.evaluate(
            """() => {
                const tbody = document.querySelector('#hn-list tbody');
                let html = '';
                for (let i = 0; i < 10; i++) {
                    const id = 99999100 + i;
                    html += `<tr id="${id}"><td><span class="rank">${31 + i}.</span></td>`
                          + `<td><span id="score_${id}" class="score">${20 + i} points</span></td></tr>`;
                }
                tbody.innerHTML = html;
                const box = document.createElement('div');
                box.className = 'alerts';
                for (let j = 1; j <= 4; j++) {
                    const p = document.createElement('p');
                    p.className = 'new-alert';
                    p.textContent = 'New page-2 warning banner item ' + j;
                    box.appendChild(p);
                }
                document.body.appendChild(box);
            }"""
        )
        page.wait_for_timeout(40)

        p2_findings = detect_differential_visual_exploits(
            page,
            viewport="desktop",
            baseline_snapshot=baseline_p1,
            include_taste=False,
            vector="states",
        )
        # Pre-existing #score_999991XX and td > span.rank debt on page 2 MUST be suppressed!
        assert not any(f.component_group == '*[id^="score_"]' for f in p2_findings)
        assert not any(f.component_group == "td > span.rank" for f in p2_findings)
        # The 4 genuinely new <p class="new-alert"> elements collapse into 1 grouped finding!
        assert len(p2_findings) == 1
        alert_finding = p2_findings[0]
        assert alert_finding.visual_category == "wcag_contrast_fail"
        assert alert_finding.component_group == "p"
        assert alert_finding.occurrence_count == 4
        assert len(alert_finding.sample_selectors) == 4
        assert alert_finding.classification == "newly_discovered_state"
    finally:
        context.close()



