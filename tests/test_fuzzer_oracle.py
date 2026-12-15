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
    ActionTelemetry,
    ExploitRegistry,
    PageTelemetryRecorder,
    capture_exploit_screenshot,
    capture_visual_baseline,
    detect_broken_assets,
    detect_differential_visual_exploits,
    detect_xss_canary,
    evaluate_action_exploits,
    evaluate_keyboard_a11y_probe,
    make_exploit_fingerprint,
    probe_dead_click,
)
from pixelcritic.fuzzer.types import ActionStep, ExploitFinding, NetworkChaosProfile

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

        # 1. Truly dead button -> major dead_click_no_effect (verified twice)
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
        assert dead_findings[0].severity == "major"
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

