# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic tests for PixelCritic fuzzer explorer and 5-vector adversary."""

from __future__ import annotations

import base64
import http.server
import json
import socketserver
import threading
from collections.abc import Iterator
from typing import Any

import pytest
from playwright.sync_api import Browser, Page, sync_playwright

from pixelcritic.fuzzer.adversary import (
    DIRTY_DATA_JS_SNIPPET,
    LONG_COPY_SUFFIX,
    SINGULAR_API_SEGMENTS,
    TYPED_INPUT_CORPUS,
    apply_dirty_data_stress,
    build_env_stress_steps,
    clear_network_chaos,
    generate_input_steps,
    install_network_chaos,
    is_singular_endpoint,
    revert_dirty_data_stress,
    run_keyboard_a11y_probe,
)
from pixelcritic.fuzzer.explorer import (
    clear_mutation_guard,
    compute_state_hash,
    discover_entry_points,
    execute_action_step,
    install_mutation_guard,
    is_localhost_url,
    resolve_select_options,
)
from pixelcritic.fuzzer.types import ActionStep, EntryPoint, NetworkChaosProfile

# Valid 1x1 transparent PNG
_ONE_BY_ONE_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        try:
            yield b
        finally:
            b.close()


@pytest.fixture()
def page(browser: Browser) -> Iterator[Page]:
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    pg = ctx.new_page()
    try:
        yield pg
    finally:
        ctx.close()


class _ChaosTestHandler(http.server.BaseHTTPRequestHandler):
    """Hermetic local 127.0.0.1 HTTP server for network chaos and origin tests."""

    mutations_received: list[tuple[str, str]] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _handle_mutation(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > 0:
            self.rfile.read(length)
        type(self).mutations_received.append((method, self.path))
        body = json.dumps({"ok": True, "method": method, "path": self.path}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        self._handle_mutation("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._handle_mutation("PUT")

    def do_PATCH(self) -> None:  # noqa: N802
        self._handle_mutation("PATCH")

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle_mutation("DELETE")

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/":
            html = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Chaos Test App</title></head>
<body>
  <h1>Chaos Test App</h1>
  <img id="hero-logo" src="/logo.png" alt="Logo" width="32" height="32" />
  <a id="same-link" href="/about">About</a>
  <a id="ext-link" href="https://external.example.invalid/escape">External</a>
  <div id="status">ready</div>
</body>
</html>"""
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/about":
            body = b"<!doctype html><html><head><title>About</title></head><body><h1>About</h1></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/items":
            body = json.dumps([{"id": 1, "name": "Alpha"}, {"id": 2, "name": "Beta"}]).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path in ("/api/profile", "/api/users/42"):
            body = json.dumps({"id": 42, "name": "Ada"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/logo.png":
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(_ONE_BY_ONE_PNG)))
            self.end_headers()
            self.wfile.write(_ONE_BY_ONE_PNG)
            return

        self.send_response(404)
        self.end_headers()


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


@pytest.fixture(scope="module")
def local_server_url() -> Iterator[str]:
    server = _ThreadingHTTPServer(("127.0.0.1", 0), _ChaosTestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 1. State Hash Determinism & Sensitivity
# ---------------------------------------------------------------------------


def test_compute_state_hash_ignores_volatile_clocks_uuids_and_query_values(
    page: Page,
    local_server_url: str,
) -> None:
    def _render_with_volatile(clock: str, iso_ts: str, uid: str, count: int) -> str:
        return f"""<!doctype html>
<html>
<head><title>Dashboard - {clock} ({uid})</title></head>
<body>
  <header aria-label="Primary Header">
    <span id="clock">{clock}</span>
    <span id="iso">{iso_ts}</span>
  </header>
  <main>
    <h1>Metrics Snapshot {iso_ts} ({count} active)</h1>
    <button id="refresh">Refresh {clock}</button>
    <a href="/about">About</a>
  </main>
  <dialog id="modal"><h2>Confirm Action</h2><button id="close-m">Close</button></dialog>
</body>
</html>"""

    page.goto(f"{local_server_url}/?cursor=550e8400-e29b-41d4-a716-446655440000&page=1")
    page.set_content(
        _render_with_volatile(
            "10:15:01",
            "2026-12-15T10:15:01Z",
            "550e8400-e29b-41d4-a716-446655440000",
            14820,
        )
    )
    h1 = compute_state_hash(page)
    h1_repeat = compute_state_hash(page)
    assert h1 == h1_repeat
    assert len(h1) >= 16

    # Mutate dynamic clock, timestamp, UUID, and large volatile counter in-place
    page.set_content(
        _render_with_volatile(
            "23:59:59",
            "2026-12-15T23:59:59Z",
            "11111111-2222-3333-4444-555555555555",
            98765,
        )
    )
    h2 = compute_state_hash(page)
    assert h1 == h2, "Volatile clock/timestamp/UUID/large-number drift must NOT alter state hash"

    # Opening a dialog MUST change the state hash
    page.evaluate("document.getElementById('modal').showModal()")
    h_modal = compute_state_hash(page)
    assert h_modal != h1, "Opening a modal dialog MUST produce a new state hash"

    # Closing the dialog returns to original state hash
    page.evaluate("document.getElementById('modal').close()")
    assert compute_state_hash(page) == h1


def test_compute_state_hash_query_keys_vs_values(page: Page, local_server_url: str) -> None:
    # Same query params in different order with different UUID values hash equally
    page.goto(f"{local_server_url}/?req=550e8400-e29b-41d4-a716-446655440000&sort=asc&page=1")
    h_a = compute_state_hash(page)

    page.goto(f"{local_server_url}/?page=1&sort=asc&req=11111111-2222-3333-4444-555555555555")
    h_b = compute_state_hash(page)
    assert h_a == h_b, "Same query params with reordered keys or UUID value drift must hash equally"

    # Non-UUID semantic query values (sort/page) distinguish states
    page.goto(f"{local_server_url}/?page=2&sort=asc&req=550e8400-e29b-41d4-a716-446655440000")
    h_page2 = compute_state_hash(page)
    assert h_page2 != h_a, "Different pagination query value must produce a different state hash"

    page.goto(f"{local_server_url}/?page=1&sort=desc&req=550e8400-e29b-41d4-a716-446655440000")
    h_desc = compute_state_hash(page)
    assert h_desc != h_a, "Different sort query value must produce a different state hash"

    page.goto(f"{local_server_url}/?page=1&sort=asc&filter=open")
    h_c = compute_state_hash(page)
    assert h_c != h_a, "Adding a new query key must produce a different state hash"


# ---------------------------------------------------------------------------
# 2. Entry-Point Discovery (Standard DOM + Open Shadow DOM + Origin Filtering)
# ---------------------------------------------------------------------------


def test_discover_entry_points_standard_and_open_shadow_dom_and_click(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<body>
  <nav>
    <a id="nav-home" href="/home">Home</a>
    <a id="nav-ext" href="https://thirdparty.example.invalid/out">External</a>
  </nav>
  <main>
    <button id="open-btn">Open Panel</button>
    <button id="disabled-btn" disabled>Disabled Action</button>
    <button id="hidden-btn" style="display:none">Hidden Action</button>
    <div id="role-tab" role="tab" aria-selected="false" tabindex="0">Overview</div>
    <div id="editable" contenteditable="true" style="width:120px;height:24px;">Notes</div>
    <details>
      <summary id="faq-summary">Show FAQ</summary>
      <button id="inside-closed-details">Inside Closed Details</button>
    </details>
    <form id="contact-form">
      <label for="email-in">Email</label>
      <input id="email-in" name="email" type="email" />
      <select id="plan-sel" name="plan">
        <option value="free">Free</option>
        <option value="pro">Pro</option>
      </select>
      <button id="submit-contact" type="submit">Send</button>
    </form>
    <shadow-card id="card-host"></shadow-card>
  </main>
  <script>
    const host = document.getElementById('card-host');
    const sr = host.attachShadow({ mode: 'open' });
    sr.innerHTML = `
      <div class="box">
        <button id="shadow-trigger" type="button">Shadow Action</button>
        <span id="shadow-out">idle</span>
        <nested-widget id="nested-host"></nested-widget>
      </div>
    `;
    sr.getElementById('shadow-trigger').addEventListener('click', () => {
      sr.getElementById('shadow-out').textContent = 'clicked';
    });
    const nested = sr.getElementById('nested-host');
    const nsr = nested.attachShadow({ mode: 'open' });
    nsr.innerHTML = `<button id="deep-btn" type="button">Deep Shadow Button</button>`;
    nsr.getElementById('deep-btn').addEventListener('click', () => {
      nsr.getElementById('deep-btn').setAttribute('aria-pressed', 'true');
    });
  </script>
</body>
</html>"""
    )

    eps1 = discover_entry_points(page, same_origin="http://127.0.0.1:8000")
    eps2 = discover_entry_points(page, same_origin="http://127.0.0.1:8000")

    # 100% deterministic discovery order and exact equality across runs
    assert eps1 == eps2
    assert eps1 == sorted(eps1, key=lambda e: (e.dom_order, e.role, e.selector))

    selectors = {ep.selector for ep in eps1}
    labels = {ep.label for ep in eps1}

    # Cross-origin link filtered out; same-origin link preserved
    assert "#nav-home" in selectors
    assert "#nav-ext" not in selectors

    # Disabled, hidden, and inside-closed-details controls excluded
    assert "#disabled-btn" not in selectors
    assert "#hidden-btn" not in selectors
    assert "#inside-closed-details" not in selectors

    # Standard interactive controls present
    assert "#open-btn" in selectors
    assert "#role-tab" in selectors
    assert "#editable" in selectors
    assert "#faq-summary" in selectors
    assert "#email-in" in selectors
    assert "#plan-sel" in selectors
    assert "#contact-form" in selectors

    # Form association captured
    email_ep = next(ep for ep in eps1 if ep.selector == "#email-in")
    assert email_ep.form_selector == "#contact-form"
    assert email_ep.input_type == "email"

    # Open Shadow DOM & nested Shadow DOM discovered with piercing selectors
    shadow_eps = [ep for ep in eps1 if ep.in_shadow_dom]
    assert len(shadow_eps) >= 2
    assert "Shadow Action" in labels
    assert "Deep Shadow Button" in labels

    shadow_btn = next(ep for ep in shadow_eps if ep.label == "Shadow Action")
    assert shadow_btn.in_shadow_dom is True
    assert len(shadow_btn.shadow_host_chain) == 1
    assert ">>" in shadow_btn.selector

    deep_btn = next(ep for ep in shadow_eps if ep.label == "Deep Shadow Button")
    assert deep_btn.in_shadow_dom is True
    assert len(deep_btn.shadow_host_chain) == 2

    # Clicking discovered Shadow DOM selectors works directly via execute_action_step
    res = execute_action_step(page, ActionStep(kind="click", selector=shadow_btn.selector))
    assert res["error"] == ""
    assert res["dom_mutated"] is True
    assert (
        page.evaluate("document.getElementById('card-host').shadowRoot.getElementById('shadow-out').textContent")
        == "clicked"
    )

    deep_res = execute_action_step(page, ActionStep(kind="click", selector=deep_btn.selector))
    assert deep_res["error"] == ""
    assert deep_res["aria_changed"] is True


# ---------------------------------------------------------------------------
# 3. Destructive-Action Classification (Zero False Positives on Dropdown/Backdrop)
# ---------------------------------------------------------------------------


def test_discover_entry_points_destructive_classification(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<body>
  <button id="btn-delete">Delete Account</button>
  <button id="btn-pay">Pay Now</button>
  <a id="lnk-logout" href="/logout">Sign Out</a>
  <button id="btn-cancel-sub" aria-label="Cancel Subscription">Manage</button>
  <button id="btn-reset-pw" name="reset_password">Reset Password</button>
  <button id="btn-checkout" class="cta-checkout">Proceed</button>
  <button id="btn-hx-del" hx-delete="/api/item/1">Archive</button>

  <button id="btn-safe-open">Open Settings</button>
  <button id="btn-dropdown" class="dropdown-toggle" aria-expanded="false">Options</button>
  <button id="btn-backdrop" class="backdrop-blur">Preview Theme</button>
  <a id="lnk-docs" href="/docs">Documentation</a>
</body>
</html>"""
    )

    eps = discover_entry_points(page, safe_mode=True, allow_mutations=False)
    by_sel = {ep.selector: ep for ep in eps}

    for destructive_sel in (
        "#btn-delete",
        "#btn-pay",
        "#lnk-logout",
        "#btn-cancel-sub",
        "#btn-reset-pw",
        "#btn-checkout",
        "#btn-hx-del",
    ):
        assert destructive_sel in by_sel, f"Expected {destructive_sel} to be discovered"
        assert by_sel[destructive_sel].is_destructive is True
        assert by_sel[destructive_sel].destructive_reason != ""

    for safe_sel in ("#btn-safe-open", "#btn-dropdown", "#btn-backdrop", "#lnk-docs"):
        assert safe_sel in by_sel, f"Expected {safe_sel} to be discovered"
        assert by_sel[safe_sel].is_destructive is False, (
            f"Safe control {safe_sel} falsely flagged: {by_sel[safe_sel].destructive_reason}"
        )
        assert by_sel[safe_sel].destructive_reason == ""


# ---------------------------------------------------------------------------
# 4. Action Execution & Dead-Click Delta Telemetry
# ---------------------------------------------------------------------------


def test_execute_action_step_click_delta_telemetry_distinguishes_dead_vs_live(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<body>
  <button id="dead-btn" type="button">Dead Button</button>
  <button id="dialog-btn" type="button">Open Dialog</button>
  <button id="focus-btn" type="button">Focus Search</button>
  <input id="search-box" type="text" />
  <input id="agree-cb" type="checkbox" />
  <dialog id="dlg"><h2>Modal</h2><button id="close-dlg">Close</button></dialog>
  <script>
    document.getElementById('dialog-btn').addEventListener('click', () => {
      document.getElementById('dlg').showModal();
    });
    document.getElementById('focus-btn').addEventListener('click', () => {
      document.getElementById('search-box').focus();
    });
  </script>
</body>
</html>"""
    )

    # Dead click produces zero effect across all delta flags
    dead_res = execute_action_step(page, ActionStep(kind="click", selector="#dead-btn"))
    assert dead_res["error"] == ""
    assert dead_res["dom_mutated"] is False
    assert dead_res["url_changed"] is False
    assert dead_res["focus_changed"] is False
    assert dead_res["aria_changed"] is False
    assert dead_res["dialog_opened"] is False
    assert dead_res["elapsed_ms"] >= 0

    # Clicking button that moves focus to search input triggers focus_changed=True
    focus_res = execute_action_step(page, ActionStep(kind="click", selector="#focus-btn"))
    assert focus_res["error"] == ""
    assert focus_res["focus_changed"] is True

    # Clicking checkbox toggles checked state -> aria_changed=True (no false dead-click!)
    cb_res = execute_action_step(page, ActionStep(kind="click", selector="#agree-cb"))
    assert cb_res["error"] == ""
    assert cb_res["aria_changed"] is True

    # Clicking button that opens dialog -> dialog_opened=True and dom_mutated=True
    dlg_res = execute_action_step(page, ActionStep(kind="click", selector="#dialog-btn"))
    assert dlg_res["error"] == ""
    assert dlg_res["dialog_opened"] is True
    assert dlg_res["dom_mutated"] is True


# ---------------------------------------------------------------------------
# 5. Vector 1 — Typed Input & Boundary Corpus
# ---------------------------------------------------------------------------


def test_generate_input_steps_deterministic_typed_and_skips_destructive() -> None:
    entry_points = [
        EntryPoint(selector="#signup-form", tag="form", role="form", dom_order=0),
        EntryPoint(
            selector="#name-in",
            tag="input",
            role="textbox",
            input_type="text",
            label="Full Name",
            form_selector="#signup-form",
            dom_order=1,
        ),
        EntryPoint(
            selector="#age-in",
            tag="input",
            role="spinbutton",
            input_type="number",
            label="Age",
            form_selector="#signup-form",
            dom_order=2,
        ),
        EntryPoint(
            selector="#email-in",
            tag="input",
            role="textbox",
            input_type="email",
            label="Email",
            form_selector="#signup-form",
            dom_order=3,
        ),
        EntryPoint(
            selector="#site-in",
            tag="input",
            role="textbox",
            input_type="url",
            label="Website",
            form_selector="#signup-form",
            dom_order=4,
        ),
        EntryPoint(
            selector="#dob-in",
            tag="input",
            role="textbox",
            input_type="date",
            label="Date",
            form_selector="#signup-form",
            dom_order=5,
        ),
        EntryPoint(
            selector="#role-sel",
            tag="select",
            role="combobox",
            label="Role",
            form_selector="#signup-form",
            dom_order=6,
        ),
        EntryPoint(
            selector="#signup-submit",
            tag="button",
            role="button",
            input_type="submit",
            label="Create Profile",
            form_selector="#signup-form",
            dom_order=7,
        ),
        EntryPoint(
            selector="#danger-in",
            tag="input",
            role="textbox",
            input_type="text",
            label="Type DELETE to confirm",
            form_selector="#delete-form",
            is_destructive=True,
            destructive_reason="destructive_keyword:delete",
            dom_order=8,
        ),
    ]

    steps_a = generate_input_steps(entry_points, seed=42, max_inputs_per_field=6)
    steps_b = generate_input_steps(entry_points, seed=42, max_inputs_per_field=6)
    assert steps_a == steps_b, "Same seed must produce identical ActionSteps"

    assert all(s.vector == "inputs" for s in steps_a)
    assert all(s.selector != "#danger-in" for s in steps_a)

    name_fills = [s for s in steps_a if s.kind == "fill" and s.selector == "#name-in"]
    name_ids = {s.payload_id for s in name_fills}
    assert {
        "empty_str",
        "long_unbroken_160",
        "rtl_arabic_long",
        "xss_probe_img",
        "special_chars_quotes",
        "emoji_flood",
    }.issubset(name_ids)
    xss_step = next(s for s in name_fills if s.payload_id == "xss_probe_img")
    assert "data-pc-xss-canary" in xss_step.value
    assert "__pc_xss_fired" in xss_step.value

    age_ids = {s.payload_id for s in steps_a if s.kind == "fill" and s.selector == "#age-in"}
    assert {"zero", "negative", "huge_float"}.issubset(age_ids)

    email_ids = {s.payload_id for s in steps_a if s.kind == "fill" and s.selector == "#email-in"}
    assert {"malformed_email", "ultra_long_email"}.issubset(email_ids)

    url_ids = {s.payload_id for s in steps_a if s.kind == "fill" and s.selector == "#site-in"}
    assert "invalid_url" in url_ids

    date_ids = {s.payload_id for s in steps_a if s.kind == "fill" and s.selector == "#dob-in"}
    assert "far_future_date" in date_ids

    select_steps = [s for s in steps_a if s.kind == "select" and s.selector == "#role-sel"]
    assert len(select_steps) >= 2

    # Paired submit and double_click stress steps synthesized
    assert any(s.kind == "submit" and s.selector == "#signup-form" for s in steps_a)
    assert any(s.kind == "double_click" and s.selector == "#signup-submit" for s in steps_a)

    # Respects max_inputs_per_field cap
    capped = generate_input_steps(entry_points, seed=42, max_inputs_per_field=2)
    capped_name_fills = [s for s in capped if s.kind == "fill" and s.selector == "#name-in"]
    assert len(capped_name_fills) == 2
    assert "text" in TYPED_INPUT_CORPUS


# ---------------------------------------------------------------------------
# 6. Vector 2 — Reversible Dirty-Data & Pseudo-L10n Stress
# ---------------------------------------------------------------------------


def test_dirty_data_stress_and_full_revert(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html lang="en">
<body>
  <h1 id="title">Pricing</h1>
  <button id="cta"><span class="icon">*</span>Upgrade</button>
  <span class="badge" id="plan-badge">Popular</span>
  <table>
    <tr><th>Plan</th><td id="price-cell">$49</td><td id="growth-cell">12%</td></tr>
  </table>
  <shadow-kpi id="kpi-host"></shadow-kpi>
  <script>
    const host = document.getElementById('kpi-host');
    const sr = host.attachShadow({ mode: 'open' });
    sr.innerHTML = `<h2 id="s-head">Revenue</h2><button id="s-btn">$120</button>`;
  </script>
</body>
</html>"""
    )

    def _snapshot() -> dict[str, Any]:
        return page.evaluate(
            """() => {
              const sr = document.getElementById('kpi-host').shadowRoot;
              return {
                dir: document.documentElement.getAttribute('dir'),
                title: document.getElementById('title').textContent,
                cta: document.getElementById('cta').textContent,
                ctaHasIcon: !!document.querySelector('#cta .icon'),
                badge: document.getElementById('plan-badge').textContent,
                price: document.getElementById('price-cell').textContent,
                growth: document.getElementById('growth-cell').textContent,
                shadowHead: sr.getElementById('s-head').textContent,
                shadowBtn: sr.getElementById('s-btn').textContent,
              };
            }"""
        )

    original = _snapshot()

    # long_copy expands headings, buttons, badges, cells, and shadow DOM while preserving child icons
    res_long = apply_dirty_data_stress(page, "long_copy")
    assert res_long["mutated_count"] >= 4
    after_long = _snapshot()
    assert "Erweiterte Konfigurationsbeschreibung" in after_long["title"]
    assert "Erweiterte Konfigurationsbeschreibung" in after_long["cta"]
    assert after_long["ctaHasIcon"] is True
    assert "Erweiterte Konfigurationsbeschreibung" in after_long["badge"]
    assert "Erweiterte Konfigurationsbeschreibung" in after_long["shadowHead"]

    # extreme_numbers expands currency/numeric text
    res_num = apply_dirty_data_stress(page, "extreme_numbers")
    assert res_num["mutated_count"] >= 2
    after_num = _snapshot()
    assert "$9,999,999.99" in after_num["price"]
    assert "$9,999,999.99" in after_num["shadowBtn"]

    # rtl_flip sets document dir="rtl"
    res_rtl = apply_dirty_data_stress(page, "rtl_flip")
    assert res_rtl["dir"] == "rtl"
    assert _snapshot()["dir"] == "rtl"

    # Single revert restores 100% of pristine original DOM text AND removes added dir attr
    rev = revert_dirty_data_stress(page)
    assert rev["reverted"] is True
    assert rev["text_nodes_restored"] >= 4
    assert rev["dir_restored"] is True
    assert _snapshot() == original

    with pytest.raises(ValueError):
        apply_dirty_data_stress(page, "invalid_mode")


# ---------------------------------------------------------------------------
# 7. Vector 3 — Viewport, 200% Zoom, Dark Mode & Scroll Matrix
# ---------------------------------------------------------------------------


def test_build_env_stress_steps_and_execution(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<head>
  <style>
    body { height: 2400px; margin: 0; background: #fff; color: #111; }
    @media (prefers-color-scheme: dark) {
      body { background: #111; color: #eee; }
    }
  </style>
</head>
<body><h1 id="h">Env Stress</h1></body>
</html>"""
    )

    steps = build_env_stress_steps()
    assert steps == build_env_stress_steps(), "Env stress matrix must be 100% deterministic"
    assert all(s.vector == "viewports" for s in steps)

    vp_values = [s.value for s in steps if s.kind == "set_viewport"]
    assert vp_values == ["se", "mobile", "tablet", "desktop"]
    assert any(s.kind == "emulate_color_scheme" and s.value == "dark" for s in steps)
    assert any(s.kind == "emulate_color_scheme" and s.value == "light" for s in steps)
    assert any(s.kind == "set_zoom" and "200" in s.value for s in steps)
    assert any(s.kind == "scroll" and int(s.meta.get("y", 0)) == 480 for s in steps)

    # Execute representative steps live
    vp_res = execute_action_step(page, ActionStep(kind="set_viewport", value="se"))
    assert vp_res["error"] == ""
    assert page.viewport_size == {"width": 320, "height": 568}

    scroll_res = execute_action_step(page, ActionStep(kind="scroll", value="480", meta={"y": 480}))
    assert scroll_res["error"] == ""
    assert page.evaluate("window.scrollY") >= 400

    dark_res = execute_action_step(page, ActionStep(kind="emulate_color_scheme", value="dark"))
    assert dark_res["error"] == ""
    assert page.evaluate("window.matchMedia('(prefers-color-scheme: dark)').matches") is True

    zoom_res = execute_action_step(page, ActionStep(kind="set_zoom", value="200%"))
    assert zoom_res["error"] == ""
    zoom_val = page.evaluate("document.documentElement.dataset.pcZoom")
    assert zoom_val == "200"

    reset_zoom = execute_action_step(page, ActionStep(kind="set_zoom", value="100%"))
    assert reset_zoom["error"] == ""
    assert page.evaluate("document.documentElement.dataset.pcZoom || ''") == ""

    with pytest.raises(ValueError):
        build_env_stress_steps(["unknown_viewport"])


# ---------------------------------------------------------------------------
# 8. Vector 4 — Live Network & API Chaos Intercepts (127.0.0.1)
# ---------------------------------------------------------------------------


def test_network_chaos_profiles_live_server(page: Page, local_server_url: str) -> None:
    # 1. empty_json: HTML document loads normally; plural -> [], singular -> {}
    install_network_chaos(
        page,
        NetworkChaosProfile(kind="empty_json", label="empty"),
        target_origin=local_server_url,
    )
    resp = page.goto(f"{local_server_url}/")
    assert resp is not None and resp.status == 200

    plural = page.evaluate("async () => (await fetch('/api/items')).json()")
    singular_named = page.evaluate("async () => (await fetch('/api/profile')).json()")
    singular_id = page.evaluate("async () => (await fetch('/api/users/42')).json()")
    assert plural == []
    assert singular_named == {}
    assert singular_id == {}

    # 2. http_500: API endpoints return 500 JSON error; document still loads
    install_network_chaos(
        page,
        NetworkChaosProfile(kind="http_500", label="500"),
        target_origin=local_server_url,
    )
    resp500_doc = page.goto(f"{local_server_url}/")
    assert resp500_doc is not None and resp500_doc.status == 200
    api_500 = page.evaluate(
        "async () => { const r = await fetch('/api/items'); return { status: r.status, body: await r.json() }; }"
    )
    assert api_500["status"] == 500
    assert "Injected 500 chaos" in api_500["body"]["error"]

    # 3. broken_images: image requests return 404; HTML document still loads
    install_network_chaos(
        page,
        NetworkChaosProfile(kind="broken_images", label="broken_img"),
        target_origin=local_server_url,
    )
    resp_img_doc = page.goto(f"{local_server_url}/", wait_until="load")
    assert resp_img_doc is not None and resp_img_doc.status == 200
    img_natural_width = page.evaluate("document.getElementById('hero-logo').naturalWidth")
    assert img_natural_width == 0

    # 4. network_abort: XHR/fetch aborts cleanly
    install_network_chaos(
        page,
        NetworkChaosProfile(kind="network_abort", label="abort"),
        target_origin=local_server_url,
    )
    aborted = page.evaluate(
        "async () => { try { await fetch('/api/items'); return false; } catch (e) { return true; } }"
    )
    assert aborted is True

    # 5. clear_network_chaos restores normal server responses
    clear_network_chaos(page)
    page.goto(f"{local_server_url}/", wait_until="load")
    live_items = page.evaluate("async () => (await fetch('/api/items')).json()")
    assert len(live_items) == 2
    assert page.evaluate("document.getElementById('hero-logo').naturalWidth") == 1


# ---------------------------------------------------------------------------
# 9. Vector 5 — Keyboard Focus-Trap, Modal-Escape & Focus-Ring Probe
# ---------------------------------------------------------------------------


def test_keyboard_a11y_probe_clean_accessible_page(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<head>
  <style>
    button:focus, a:focus, input:focus { outline: 2px solid #005fcc; }
  </style>
</head>
<body>
  <a id="a1" href="#main">Skip</a>
  <button id="b1">First</button>
  <input id="i1" type="text" aria-label="Query" />
  <button id="b2">Second</button>
  <shadow-a11y id="sa"></shadow-a11y>
  <script>
    const sr = document.getElementById('sa').attachShadow({ mode: 'open' });
    sr.innerHTML = `<style>button:focus { outline: 2px solid #005fcc; }</style><button id="sb1">Shadow Btn</button>`;
  </script>
</body>
</html>"""
    )

    result = run_keyboard_a11y_probe(page, max_tabs=12)
    assert result["focus_trap_detected"] is False
    assert result["modal_unclosable"] is False
    assert result["missing_focus_ring_count"] == 0
    assert result["total_focusable_count"] >= 5
    assert any("sb1" in sig for sig in result["visited_sequence"])


def test_keyboard_a11y_probe_catches_two_element_focus_trap_and_missing_ring(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<head>
  <style>
    #trap-a:focus, #trap-b:focus { outline: none; box-shadow: none; }
  </style>
</head>
<body>
  <button id="trap-a">Trap A</button>
  <button id="trap-b">Trap B</button>
  <button id="unreachable-1">Unreachable 1</button>
  <button id="unreachable-2">Unreachable 2</button>
  <script>
    const a = document.getElementById('trap-a');
    const b = document.getElementById('trap-b');
    a.addEventListener('keydown', (e) => {
      if (e.key === 'Tab') { e.preventDefault(); b.focus(); }
    });
    b.addEventListener('keydown', (e) => {
      if (e.key === 'Tab') { e.preventDefault(); a.focus(); }
    });
  </script>
</body>
</html>"""
    )

    result = run_keyboard_a11y_probe(page, max_tabs=16)
    assert result["focus_trap_detected"] is True
    assert len(result["trap_elements"]) <= 2
    assert result["missing_focus_ring_count"] >= 1


def test_keyboard_a11y_probe_catches_single_element_stuck_trap(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<body>
  <button id="sticky-btn">Stuck Here</button>
  <button id="after-btn">Never Reached</button>
  <script>
    document.getElementById('sticky-btn').addEventListener('keydown', (e) => {
      if (e.key === 'Tab') { e.preventDefault(); }
    });
  </script>
</body>
</html>"""
    )

    result = run_keyboard_a11y_probe(page, max_tabs=10)
    assert result["focus_trap_detected"] is True
    assert "#sticky-btn" in result["trap_elements"]


def test_keyboard_a11y_probe_modal_unclosable_vs_closable(page: Page) -> None:
    # Unclosable modal: role="dialog" visible, ignores Escape, no close button
    page.set_content(
        """<!doctype html>
<html>
<body>
  <main><button id="bg-btn">Background</button></main>
  <div id="stuck-modal" role="dialog" aria-modal="true" style="position:fixed;inset:40px;background:#fff;">
    <h2>Required Notice</h2>
    <button id="learn-more">Learn More</button>
  </div>
</body>
</html>"""
    )
    bad = run_keyboard_a11y_probe(page, max_tabs=6)
    assert bad["open_modals_before"] == 1
    assert bad["modal_closed_on_escape"] is False
    assert bad["modal_has_visible_close"] is False
    assert bad["modal_unclosable"] is True

    # Closable modal: closes when Escape is pressed
    page.set_content(
        """<!doctype html>
<html>
<body>
  <dialog id="ok-dialog" open>
    <h2>Good Modal</h2>
    <button id="ok-close">Close</button>
  </dialog>
  <script>
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { document.getElementById('ok-dialog').removeAttribute('open'); }
    });
  </script>
</body>
</html>"""
    )
    good = run_keyboard_a11y_probe(page, max_tabs=6)
    assert good["open_modals_before"] == 1
    assert good["modal_closed_on_escape"] is True
    assert good["modal_unclosable"] is False


# ---------------------------------------------------------------------------
# 10. Deep Edge Cases (Un-ID'd Shadow DOM, Details Toggle, All Action Kinds,
#     Accessible Modal Containment, Live Origin Guard, allow_mutations)
# ---------------------------------------------------------------------------


def test_unidentified_shadow_dom_controls_and_details_toggle_state_hash(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<body>
  <details id="faq">
    <summary id="faq-sum">Toggle Details</summary>
    <div><button id="nested-in-details" type="button">Revealed Button</button></div>
  </details>
  <wc-toolbar></wc-toolbar>
  <script>
    const host = document.querySelector('wc-toolbar');
    const sr = host.attachShadow({ mode: 'open' });
    sr.innerHTML = `
      <div>
        <button type="button">First Unidentified</button>
        <button type="button">Second Unidentified</button>
        <output>0</output>
      </div>
    `;
    const btns = sr.querySelectorAll('button');
    btns[1].addEventListener('click', () => {
      sr.querySelector('output').textContent = '2';
    });
  </script>
</body>
</html>"""
    )

    h_before = compute_state_hash(page)
    eps_before = discover_entry_points(page)
    sels_before = {ep.selector for ep in eps_before}
    assert "#nested-in-details" not in sels_before

    # Un-ID'd Shadow DOM buttons get unique deterministic piercing selectors and click cleanly
    second_btn = next(ep for ep in eps_before if ep.label == "Second Unidentified")
    assert second_btn.in_shadow_dom is True
    assert ">>" in second_btn.selector
    click_res = execute_action_step(page, ActionStep(kind="click", selector=second_btn.selector))
    assert click_res["error"] == ""
    assert click_res["dom_mutated"] is True
    assert (
        page.evaluate("document.querySelector('wc-toolbar').shadowRoot.querySelector('output').textContent")
        == "2"
    )

    # Clicking summary opens <details>, reveals #nested-in-details, and changes state hash
    sum_res = execute_action_step(page, ActionStep(kind="click", selector="#faq-sum"))
    assert sum_res["error"] == ""
    assert sum_res["dom_mutated"] is True
    h_after = compute_state_hash(page)
    assert h_after != h_before
    sels_after = {ep.selector for ep in discover_entry_points(page)}
    assert "#nested-in-details" in sels_after


def test_live_http_origin_filtering_and_allow_mutations(
    page: Page,
    local_server_url: str,
) -> None:
    page.goto(f"{local_server_url}/")
    # With same_origin=None on an HTTP page, origin is inferred from page.url
    eps = discover_entry_points(page)
    sels = {ep.selector for ep in eps}
    assert "#same-link" in sels
    assert "#ext-link" not in sels

    # allow_mutations=False flags hx-put; allow_mutations=True allows hx-put while keeping hx-delete destructive
    page.set_content(
        """<!doctype html>
<html><body>
  <button id="put-btn" hx-put="/api/item/1">Update Draft</button>
  <button id="del-btn" hx-delete="/api/item/1">Erase Entry</button>
</body></html>"""
    )
    eps_strict = {ep.selector: ep for ep in discover_entry_points(page, safe_mode=True, allow_mutations=False)}
    assert eps_strict["#put-btn"].is_destructive is True
    assert eps_strict["#del-btn"].is_destructive is True

    eps_mut = {ep.selector: ep for ep in discover_entry_points(page, safe_mode=True, allow_mutations=True)}
    assert eps_mut["#put-btn"].is_destructive is False
    assert eps_mut["#del-btn"].is_destructive is True


def test_execute_action_step_all_kinds_and_graceful_errors(
    page: Page,
    local_server_url: str,
) -> None:
    goto_res = execute_action_step(page, ActionStep(kind="goto", value=f"{local_server_url}/"))
    assert goto_res["ok"] is True
    assert goto_res["url_changed"] is True

    page.set_content(
        """<!doctype html>
<html>
<body>
  <h1 id="hdr">Form Demo</h1>
  <form id="demo-form">
    <input id="txt" type="text" />
    <select id="sel">
      <option value="disabled_opt" disabled>Disabled</option>
      <option value="alpha">Alpha</option>
      <option value="omega">Omega</option>
    </select>
    <button id="go" type="submit">Go</button>
  </form>
  <div id="out">none</div>
  <script>
    let submits = 0;
    document.getElementById('demo-form').addEventListener('submit', (e) => {
      e.preventDefault();
      submits += 1;
      document.getElementById('out').textContent =
        submits + ':' + document.getElementById('txt').value + ':' + document.getElementById('sel').value;
    });
  </script>
</body>
</html>"""
    )

    assert execute_action_step(page, ActionStep(kind="fill", selector="#txt", value="hello"))["ok"] is True
    sel_first = execute_action_step(
        page, ActionStep(kind="select", selector="#sel", value="first", meta={"select_strategy": "first"})
    )
    assert sel_first["ok"] is True
    assert page.evaluate("document.getElementById('sel').value") == "alpha"

    sel_last = execute_action_step(
        page, ActionStep(kind="select", selector="#sel", value="last", meta={"select_strategy": "last"})
    )
    assert sel_last["ok"] is True
    assert page.evaluate("document.getElementById('sel').value") == "omega"

    sub_res = execute_action_step(page, ActionStep(kind="submit", selector="#demo-form"))
    assert sub_res["ok"] is True
    assert sub_res["dom_mutated"] is True
    assert page.evaluate("document.getElementById('out').textContent") == "1:hello:omega"

    dbl_res = execute_action_step(page, ActionStep(kind="double_click", selector="#go"))
    assert dbl_res["ok"] is True
    assert dbl_res["dom_mutated"] is True

    dirty_res = execute_action_step(page, ActionStep(kind="inject_dirty_data", value="long_copy"))
    assert dirty_res["ok"] is True
    assert "Erweiterte Konfigurationsbeschreibung" in page.evaluate("document.getElementById('hdr').textContent")

    revert_res = execute_action_step(page, ActionStep(kind="inject_dirty_data", value="revert"))
    assert revert_res["ok"] is True
    assert page.evaluate("document.getElementById('hdr').textContent") == "Form Demo"

    rtl_res = execute_action_step(page, ActionStep(kind="set_rtl", value="rtl"))
    assert rtl_res["ok"] is True
    assert page.evaluate("document.documentElement.getAttribute('dir')") == "rtl"
    assert execute_action_step(page, ActionStep(kind="set_rtl", value="ltr"))["ok"] is True
    assert page.evaluate("document.documentElement.getAttribute('dir')") is None

    a11y_res = execute_action_step(page, ActionStep(kind="keyboard_tab_probe", value="6"))
    assert a11y_res["ok"] is True
    assert "a11y_probe" in a11y_res

    # Missing selector fails gracefully with ok=False and non-empty error string
    err_res = execute_action_step(
        page, ActionStep(kind="click", selector="#does-not-exist-anywhere"), timeout_ms=250
    )
    assert err_res["ok"] is False
    assert err_res["error"] != ""


def test_accessible_modal_intentional_focus_containment_is_not_false_positive(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<body>
  <main>
    <button id="bg1">Background 1</button>
    <button id="bg2">Background 2</button>
    <button id="bg3">Background 3</button>
  </main>
  <div id="good-modal" role="dialog" aria-modal="true" style="position:fixed;inset:20px;background:#fff;">
    <button id="m-ok">Confirm</button>
    <button id="m-cancel">Cancel</button>
  </div>
  <script>
    const mOk = document.getElementById('m-ok');
    const mCancel = document.getElementById('m-cancel');
    mOk.focus();
    mOk.addEventListener('keydown', (e) => {
      if (e.key === 'Tab') { e.preventDefault(); mCancel.focus(); }
    });
    mCancel.addEventListener('keydown', (e) => {
      if (e.key === 'Tab') { e.preventDefault(); mOk.focus(); }
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { document.getElementById('good-modal').style.display = 'none'; }
    });
  </script>
</body>
</html>"""
    )

    res = run_keyboard_a11y_probe(page, max_tabs=12)
    assert res["modal_closed_on_escape"] is True
    assert res["modal_unclosable"] is False
    assert res["focus_trap_detected"] is False


def test_generate_input_steps_standalone_and_destructive_form_filtering() -> None:
    eps = [
        EntryPoint(
            selector="#standalone-search",
            tag="input",
            role="searchbox",
            input_type="search",
            label="Search",
            dom_order=0,
        ),
        EntryPoint(
            selector="#delete-account-form",
            tag="form",
            role="form",
            label="Delete Account",
            is_destructive=True,
            destructive_reason="destructive_keyword:label:delete",
            dom_order=1,
        ),
        EntryPoint(
            selector="#reason-in",
            tag="input",
            role="textbox",
            input_type="text",
            label="Reason",
            form_selector="#delete-account-form",
            dom_order=2,
        ),
    ]
    steps = generate_input_steps(eps, seed=7, max_inputs_per_field=3)
    assert any(s.kind == "press" and s.selector == "#standalone-search" and s.value == "Enter" for s in steps)
    assert all(s.selector != "#reason-in" for s in steps)
    assert all(s.selector != "#delete-account-form" for s in steps)
    assert generate_input_steps(eps, seed=7, max_inputs_per_field=0) == []


# ---------------------------------------------------------------------------
# 11. Astra P0 Safety Boundary, SPA Interaction & Export Parity Checks
# ---------------------------------------------------------------------------


def test_is_localhost_url_and_mutation_guard_blocks_http_mutations(
    page: Page,
    local_server_url: str,
) -> None:
    assert is_localhost_url("http://localhost:3000/app") is True
    assert is_localhost_url("http://127.0.0.1:8080/dashboard") is True
    assert is_localhost_url("http://[::1]:5173/") is True
    assert is_localhost_url("file:///tmp/demo.html") is True
    assert is_localhost_url("https://staging.example.com/app") is False
    assert is_localhost_url("https://localhost.evil.example/app") is False
    assert is_localhost_url("") is False

    _ChaosTestHandler.mutations_received.clear()
    page.goto(f"{local_server_url}/")

    guard = install_mutation_guard(
        page,
        target_origin=local_server_url,
        allow_mutations=False,
    )
    assert guard["installed"] is True
    assert guard["stats"]["blocked"] == 0

    # Safe GET request passes through normally
    get_res = page.evaluate(
        "async () => { const r = await fetch('/api/items'); return { status: r.status, body: await r.json() }; }"
    )
    assert get_res["status"] == 200
    assert len(get_res["body"]) == 2
    assert guard["stats"]["blocked"] == 0

    # Mutating HTTP methods (POST, PUT, PATCH, DELETE) are intercepted with 403 + safe-mode header
    for expected_count, method in enumerate(("POST", "PUT", "PATCH", "DELETE"), start=1):
        res = page.evaluate(
            """async (m) => {
              const r = await fetch('/api/mutate', { method: m, body: JSON.stringify({ x: 1 }) });
              return {
                status: r.status,
                blockedHeader: r.headers.get('X-PixelCritic-SafeMode-Blocked'),
                body: await r.json(),
              };
            }""",
            method,
        )
        assert res["status"] == 403
        assert res["blockedHeader"] == "1"
        assert res["body"] == {"blocked_by": "pixelcritic_safe_mode"}
        assert guard["stats"]["blocked"] == expected_count

    # Zero mutating requests reached the backend server
    assert _ChaosTestHandler.mutations_received == []

    # block_http_mutations=False explicitly permits local form/API mutations
    local_guard = install_mutation_guard(
        page,
        target_origin=local_server_url,
        allow_mutations=False,
        block_http_mutations=False,
    )
    assert local_guard["installed"] is False
    post_local = page.evaluate(
        "async () => { const r = await fetch('/api/local-ok', { method: 'POST' }); return r.status; }"
    )
    assert post_local == 200
    assert len(_ChaosTestHandler.mutations_received) == 1

    # Re-install strict guard then clear_mutation_guard restores live mutations
    install_mutation_guard(page, target_origin=local_server_url, allow_mutations=False)
    clear_mutation_guard(page)
    post_after_clear = page.evaluate(
        "async () => { const r = await fetch('/api/cleared-ok', { method: 'DELETE' }); return r.status; }"
    )
    assert post_after_clear == 200
    assert len(_ChaosTestHandler.mutations_received) == 2

    # allow_mutations=True does not install blocking route
    open_guard = install_mutation_guard(page, target_origin=local_server_url, allow_mutations=True)
    assert open_guard["installed"] is False


def test_mutation_guard_blocks_cross_origin_http_mutations(
    page: Page,
    local_server_url: str,
) -> None:
    """Safe-mode mutation guard must block POST/PUT/PATCH/DELETE across BOTH same-origin AND cross-origin hosts."""
    cross_mutations: list[tuple[str, str]] = []

    class _CrossOriginHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _cors(self) -> None:
            origin = self.headers.get("Origin", "*")
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._cors()
            self.end_headers()

        def _mut(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 0:
                self.rfile.read(length)
            cross_mutations.append((method, self.path))
            body = json.dumps({"ok": True, "method": method}).encode("utf-8")
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            self._mut("POST")

        def do_PUT(self) -> None:  # noqa: N802
            self._mut("PUT")

        def do_PATCH(self) -> None:  # noqa: N802
            self._mut("PATCH")

        def do_DELETE(self) -> None:  # noqa: N802
            self._mut("DELETE")

        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps({"read": True}).encode("utf-8")
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    other_server = _ThreadingHTTPServer(("127.0.0.1", 0), _CrossOriginHandler)
    other_port = other_server.server_address[1]
    other_origin = f"http://127.0.0.1:{other_port}"
    t = threading.Thread(target=other_server.serve_forever, daemon=True)
    t.start()
    try:
        page.goto(f"{local_server_url}/")
        guard = install_mutation_guard(
            page,
            target_origin=local_server_url,
            allow_mutations=False,
            block_http_mutations=True,
        )
        assert guard["installed"] is True

        # Cross-origin GET still passes through normally
        get_status = page.evaluate(
            "async (u) => { const r = await fetch(u + '/read'); return r.status; }",
            other_origin,
        )
        assert get_status == 200
        assert guard["stats"]["blocked"] == 0

        # Cross-origin POST, PUT, PATCH, DELETE are ALL blocked with 403 + safe-mode header
        for idx, method in enumerate(("POST", "PUT", "PATCH", "DELETE"), start=1):
            res = page.evaluate(
                """async ([u, m]) => {
                  const r = await fetch(u + '/ext/mutate', { method: m, body: 'payload' });
                  return {
                    status: r.status,
                    blockedHeader: r.headers.get('X-PixelCritic-SafeMode-Blocked'),
                    body: await r.json(),
                  };
                }""",
                [other_origin, method],
            )
            assert res["status"] == 403
            assert res["blockedHeader"] == "1"
            assert res["body"] == {"blocked_by": "pixelcritic_safe_mode"}
            assert guard["stats"]["blocked"] == idx

        assert cross_mutations == [], f"Cross-origin mutations must never reach remote server: {cross_mutations}"
    finally:
        clear_mutation_guard(page)
        other_server.shutdown()
        other_server.server_close()


def test_discover_entry_points_propagates_destructive_form_to_children(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<body>
  <form id="delete-account-form">
    <legend>Delete Account</legend>
    <input id="confirm-reason" name="reason" type="text" />
    <textarea id="confirm-notes" name="notes"></textarea>
    <select id="confirm-cat" name="cat">
      <option value="other">Other</option>
    </select>
    <button id="confirm-go" type="submit">Continue</button>
  </form>

  <form id="action-destroy-form" action="/account/destroy">
    <input id="action-child" name="token" type="text" />
    <button id="action-submit" type="submit">Proceed</button>
  </form>

  <form id="safe-profile-form">
    <input id="profile-name" name="displayName" type="text" />
    <button id="profile-save" type="submit">Save</button>
  </form>
</body>
</html>"""
    )

    eps = discover_entry_points(page, safe_mode=True, allow_mutations=False)
    by_sel = {ep.selector: ep for ep in eps}

    for sel in (
        "#delete-account-form",
        "#confirm-reason",
        "#confirm-notes",
        "#confirm-cat",
        "#confirm-go",
        "#action-destroy-form",
        "#action-child",
        "#action-submit",
    ):
        assert sel in by_sel, f"Expected {sel} to be discovered"
        assert by_sel[sel].is_destructive is True, f"Expected destructive form propagation onto {sel}"
        assert by_sel[sel].destructive_reason != ""

    for safe_sel in ("#safe-profile-form", "#profile-name", "#profile-save"):
        assert safe_sel in by_sel
        assert by_sel[safe_sel].is_destructive is False

    # Simulate runner.py filtering out destructive entries BEFORE calling generate_input_steps
    safe_entries = [ep for ep in eps if not ep.is_destructive]
    steps = generate_input_steps(safe_entries, seed=42, max_inputs_per_field=3)
    touched_selectors = {s.selector for s in steps}
    assert "#confirm-reason" not in touched_selectors
    assert "#confirm-notes" not in touched_selectors
    assert "#confirm-cat" not in touched_selectors
    assert "#confirm-go" not in touched_selectors
    assert "#action-child" not in touched_selectors
    assert "#delete-account-form" not in touched_selectors
    assert "#action-destroy-form" not in touched_selectors
    assert "#profile-name" in touched_selectors


def test_checkbox_and_radio_discovery_toggle_and_input_steps(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<body>
  <form id="prefs-form">
    <label for="opt-news">Newsletter</label>
    <input id="opt-news" name="news" type="checkbox" />
    <fieldset>
      <legend>Billing</legend>
      <label><input type="radio" name="billing" value="monthly" checked /> Monthly</label>
      <label><input type="radio" name="billing" value="annual" /> Annual</label>
    </fieldset>
    <div id="custom-cb" role="checkbox" aria-checked="false" tabindex="0">Custom Toggle</div>
  </form>
  <script>
    const cb = document.getElementById('custom-cb');
    cb.addEventListener('click', () => {
      const next = cb.getAttribute('aria-checked') !== 'true';
      cb.setAttribute('aria-checked', String(next));
    });
  </script>
</body>
</html>"""
    )

    eps = discover_entry_points(page)
    by_sel = {ep.selector: ep for ep in eps}

    assert "#opt-news" in by_sel
    assert by_sel["#opt-news"].role == "checkbox"
    assert by_sel["#opt-news"].input_type == "checkbox"

    radios = [ep for ep in eps if ep.role == "radio"]
    assert len(radios) == 2
    annual_radio = next(ep for ep in radios if "annual" in ep.selector or "Annual" in ep.label)
    assert annual_radio.input_type == "radio"

    assert "#custom-cb" in by_sel
    assert by_sel["#custom-cb"].role == "checkbox"

    # Toggle checkbox on and off cleanly via execute_action_step
    r1 = execute_action_step(page, ActionStep(kind="click", selector="#opt-news"))
    assert r1["ok"] is True
    assert r1["aria_changed"] is True
    assert page.evaluate("document.getElementById('opt-news').checked") is True

    r2 = execute_action_step(page, ActionStep(kind="click", selector="#opt-news"))
    assert r2["ok"] is True
    assert r2["aria_changed"] is True
    assert page.evaluate("document.getElementById('opt-news').checked") is False

    # Select unchecked radio option cleanly
    r_rad = execute_action_step(page, ActionStep(kind="click", selector=annual_radio.selector))
    assert r_rad["ok"] is True
    assert r_rad["aria_changed"] is True
    assert page.evaluate("document.querySelector('input[name=\"billing\"][value=\"annual\"]').checked") is True

    # Toggle custom ARIA checkbox cleanly
    r_custom = execute_action_step(page, ActionStep(kind="click", selector="#custom-cb"))
    assert r_custom["ok"] is True
    assert r_custom["aria_changed"] is True
    assert page.evaluate("document.getElementById('custom-cb').getAttribute('aria-checked')") == "true"

    # generate_input_steps exercises safe checkboxes and radio buttons
    steps = generate_input_steps(eps, seed=42, max_inputs_per_field=2)
    assert any(s.kind == "click" and s.selector == "#opt-news" for s in steps)
    assert any(s.kind == "click" and s.selector == annual_radio.selector for s in steps)


def test_standalone_input_pairs_enter_and_submits_spa_todo(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<body>
  <main>
    <h1>todos</h1>
    <input id="new-todo" class="new-todo" type="text" placeholder="What needs to be done?" />
    <ul id="todo-list"></ul>
    <footer class="footer"><span class="todo-count">0 items left</span></footer>
  </main>
  <script>
    const inp = document.getElementById('new-todo');
    const list = document.getElementById('todo-list');
    const count = document.querySelector('.todo-count');
    inp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && inp.value.trim()) {
        const li = document.createElement('li');
        li.textContent = inp.value.trim();
        list.appendChild(li);
        inp.value = '';
        const n = list.children.length;
        count.textContent = n === 1 ? '1 item left' : `${n} items left`;
      }
    });
  </script>
</body>
</html>"""
    )

    eps = discover_entry_points(page)
    todo_ep = next(ep for ep in eps if ep.selector == "#new-todo")
    assert todo_ep.form_selector == ""

    steps = generate_input_steps(eps, seed=42, max_inputs_per_field=3)
    fill_indices = [i for i, s in enumerate(steps) if s.kind == "fill" and s.selector == "#new-todo"]
    assert len(fill_indices) == 3
    for idx in fill_indices:
        assert idx + 1 < len(steps)
        paired = steps[idx + 1]
        assert paired.kind == "press"
        assert paired.selector == "#new-todo"
        assert paired.value == "Enter"

    # Execute a non-empty fill + Enter pair live and verify the SPA creates a todo item
    non_empty_idx = next(i for i in fill_indices if steps[i].value.strip())
    res_fill = execute_action_step(page, steps[non_empty_idx])
    res_enter = execute_action_step(page, steps[non_empty_idx + 1])
    assert res_fill["ok"] is True
    assert res_enter["ok"] is True
    assert page.evaluate("document.querySelectorAll('#todo-list li').length") == 1
    assert page.evaluate("document.querySelector('.todo-count').textContent") == "1 item left"


def test_resolve_select_options_and_concrete_select_values(page: Page) -> None:
    page.set_content(
        """<!doctype html>
<html>
<body>
  <form id="plan-form">
    <select id="tier-sel" name="tier">
      <option value="placeholder" disabled>Choose a plan</option>
      <option value="starter">Starter</option>
      <option value="pro">Pro</option>
      <optgroup label="Legacy" disabled>
        <option value="legacy">Legacy</option>
      </optgroup>
      <option value="enterprise">Enterprise</option>
    </select>
  </form>
</body>
</html>"""
    )

    opts = resolve_select_options(page, "#tier-sel")
    assert opts == ["starter", "pro", "enterprise"]

    first_res = execute_action_step(
        page,
        ActionStep(kind="select", selector="#tier-sel", value="first", meta={"select_strategy": "first"}),
    )
    assert first_res["ok"] is True
    assert first_res["resolved_value"] == "starter"
    assert page.evaluate("document.getElementById('tier-sel').value") == "starter"

    last_res = execute_action_step(
        page,
        ActionStep(kind="select", selector="#tier-sel", value="last", meta={"select_strategy": "last"}),
    )
    assert last_res["ok"] is True
    assert last_res["resolved_value"] == "enterprise"
    assert page.evaluate("document.getElementById('tier-sel').value") == "enterprise"

    # Concrete option values populated in generate_input_steps when provided (never literal "first"/"last")
    eps = discover_entry_points(page)
    steps = generate_input_steps(
        eps,
        seed=42,
        max_inputs_per_field=4,
        select_options_by_selector={"#tier-sel": opts},
    )
    sel_steps = [s for s in steps if s.kind == "select" and s.selector == "#tier-sel"]
    assert [s.value for s in sel_steps] == ["starter", "enterprise"]


def test_compute_state_hash_distinguishes_counters_and_doc_order_while_ignoring_clock(page: Page) -> None:
    def _todo_html(clock: str, counter_text: str, buttons_order: tuple[str, str]) -> str:
        return f"""<!doctype html>
<html>
<head><title>Todo App {clock}</title></head>
<body>
  <header><span id="clock">{clock}</span></header>
  <main>
    <h1>Todos</h1>
    <span class="todo-count">{counter_text}</span>
    <button id="{buttons_order[0]}">{buttons_order[0]}</button>
    <button id="{buttons_order[1]}">{buttons_order[1]}</button>
  </main>
</body>
</html>"""

    page.set_content(_todo_html("12:34:56", "1 item left", ("alpha", "beta")))
    h_1_a = compute_state_hash(page)

    # Live clock tick MUST NOT change state hash
    page.set_content(_todo_html("23:59:59", "1 item left", ("alpha", "beta")))
    h_1_b = compute_state_hash(page)
    assert h_1_a == h_1_b, "Live clock drift must NOT alter state hash"

    # Small numeric counter change ("1 item left" -> "2 items left") MUST change state hash
    page.set_content(_todo_html("12:34:56", "2 items left", ("alpha", "beta")))
    h_2 = compute_state_hash(page)
    assert h_2 != h_1_a, "Small counter change '1 item left' vs '2 items left' MUST change state hash"

    # Reordering visible controls MUST change state hash (document order preserved)
    page.set_content(_todo_html("12:34:56", "1 item left", ("beta", "alpha")))
    h_reordered = compute_state_hash(page)
    assert h_reordered != h_1_a, "Changing document order of visible controls MUST change state hash"


def test_keyboard_a11y_probe_multi_element_cycle_and_live_close_button_verification(page: Page) -> None:
    # 1. 3-element focus trap cycle while other focusables exist outside a modal
    page.set_content(
        """<!doctype html>
<html>
<body>
  <button id="t1">T1</button>
  <button id="t2">T2</button>
  <button id="t3">T3</button>
  <button id="unreachable-a">Unreachable A</button>
  <button id="unreachable-b">Unreachable B</button>
  <script>
    (() => {
      const nodes = ['t1', 't2', 't3'].map((id) => document.getElementById(id));
      nodes.forEach((el, idx) => {
        el.addEventListener('keydown', (e) => {
          if (e.key === 'Tab') {
            e.preventDefault();
            nodes[(idx + 1) % nodes.length].focus();
          }
        });
      });
    })();
  </script>
</body>
</html>"""
    )
    res3 = run_keyboard_a11y_probe(page, max_tabs=16)
    assert res3["focus_trap_detected"] is True
    assert len(res3["trap_elements"]) == 3

    # 2. 4-element focus trap cycle while other focusables exist
    page.set_content(
        """<!doctype html>
<html>
<body>
  <button id="f1">F1</button>
  <button id="f2">F2</button>
  <button id="f3">F3</button>
  <button id="f4">F4</button>
  <button id="unreachable-x">Unreachable X</button>
  <button id="unreachable-y">Unreachable Y</button>
  <script>
    (() => {
      const nodes = ['f1', 'f2', 'f3', 'f4'].map((id) => document.getElementById(id));
      nodes.forEach((el, idx) => {
        el.addEventListener('keydown', (e) => {
          if (e.key === 'Tab') {
            e.preventDefault();
            nodes[(idx + 1) % nodes.length].focus();
          }
        });
      });
    })();
  </script>
</body>
</html>"""
    )
    res4 = run_keyboard_a11y_probe(page, max_tabs=18)
    assert res4["focus_trap_detected"] is True
    assert len(res4["trap_elements"]) == 4

    # 3. Modal ignores Escape AND has a visible but BROKEN Close button (no focus trap) -> modal_unclosable=True!
    page.set_content(
        """<!doctype html>
<html>
<body>
  <main><button id="bg-btn">Background</button></main>
  <div id="broken-modal" role="dialog" aria-modal="true" style="position:fixed;inset:40px;background:#fff;">
    <h2>Notice</h2>
    <button id="fake-close" type="button">Close</button>
  </div>
</body>
</html>"""
    )
    broken_res = run_keyboard_a11y_probe(page, max_tabs=6)
    assert broken_res["open_modals_before"] == 1
    assert broken_res["modal_closed_on_escape"] is False
    assert broken_res["modal_has_visible_close"] is True
    assert broken_res["close_button_attempted"] is True
    assert broken_res["modal_closed_on_close_button"] is False
    assert broken_res["modal_unclosable"] is True

    # 4. Modal ignores Escape, HAS a visible WORKING Close button -> verified dismissible (modal_unclosable=False!)
    page.set_content(
        """<!doctype html>
<html>
<body>
  <main><button id="bg-btn">Background</button></main>
  <div id="working-modal" role="dialog" aria-modal="true" style="position:fixed;inset:40px;background:#fff;">
    <h2>Notice</h2>
    <button id="real-close" type="button">Close</button>
  </div>
  <script>
    document.getElementById('real-close').addEventListener('click', () => {
      document.getElementById('working-modal').style.display = 'none';
    });
  </script>
</body>
</html>"""
    )
    working_res = run_keyboard_a11y_probe(page, max_tabs=6)
    assert working_res["open_modals_before"] == 1
    assert working_res["modal_closed_on_escape"] is False
    assert working_res["modal_has_visible_close"] is True
    assert working_res["close_button_attempted"] is True
    assert working_res["modal_closed_on_close_button"] is True
    assert working_res["modal_unclosable"] is False


def test_canonical_chaos_and_dirty_data_exports(page: Page) -> None:
    assert "profile" in SINGULAR_API_SEGMENTS
    assert is_singular_endpoint("/api/items") is False
    assert is_singular_endpoint("/api/v2/orders") is False
    assert is_singular_endpoint("/api/profile") is True
    assert is_singular_endpoint("/api/users/42") is True
    assert is_singular_endpoint("/api/items/550e8400-e29b-41d4-a716-446655440000") is True

    page.set_content("<!doctype html><html><body><h1 id='h'>Settings</h1></body></html>")
    res = page.evaluate(DIRTY_DATA_JS_SNIPPET, {"mode": "long_copy", "suffix": LONG_COPY_SUFFIX})
    assert res["mutated_count"] >= 1
    assert LONG_COPY_SUFFIX in page.evaluate("document.getElementById('h').textContent")


