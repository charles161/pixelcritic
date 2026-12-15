# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Realistic multi-stack local HTTP adversarial web-app testbed for PixelCritic fuzzing.

Serves 5 self-contained, zero-external-dependency apps over 127.0.0.1:<ephemeral_port>
alongside real JSON API routes (/api/dashboard, /api/search, /api/coupon):

- /app1  (PulseBoard)     : React-like SPA dashboard; clean on light desktop, planted dark-mode
                            contrast collapse (.metric-sub), scrolled sticky-header modal
                            z-index occlusion, and unhandled /api/dashboard chaos TypeError.
- /app2  (CartFlow)       : E-commerce checkout; clean on initial load, planted long-input
                            horizontal overflow in live preview, dead #apply-loyalty button,
                            and negative-quantity RangeError on submit.
- /app3  (DocSearch)      : Search & table app; clean on initial load, planted innerHTML XSS
                            reflection sink on #search-q submit and unhandled /api/search
                            empty-JSON/500 TypeError.
- /app4  (ShadowKit)      : Open Shadow DOM web-component app (<pricing-card>, <settings-modal>);
                            planted Shadow DOM modal keyboard focus trap + Escape-ignore bug,
                            and 320px/mobile horizontal overflow from a 420px fixed pricing table.
- /clean (EditorialClean) : Rock-solid accessible reference app with proper light & dark contrast,
                            responsive 320px..1440px layout, safe textContent escaping, graceful
                            API/negative-number handling, working tabs, Escape-closable modal,
                            and zero dead buttons (0% false-positive baseline).
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse


@dataclass(frozen=True)
class AppSpec:
    """Metadata and planted-bug contract for a single testbed application."""

    app_id: str
    name: str
    route: str
    stack_style: str
    planted_bugs: tuple[str, ...]
    expect_clean: bool = False


APP_SPECS: tuple[AppSpec, ...] = (
    AppSpec(
        app_id="app1",
        name="PulseBoard",
        route="/app1",
        stack_style="spa-dashboard",
        planted_bugs=(
            "dark_mode_contrast_collapse:.metric-sub",
            "scrolled_sticky_header_modal_occlusion:#settings-modal",
            "api_chaos_typeerror:/api/dashboard",
        ),
        expect_clean=False,
    ),
    AppSpec(
        app_id="app2",
        name="CartFlow",
        route="/app2",
        stack_style="ecommerce-checkout",
        planted_bugs=(
            "long_name_mobile_horizontal_overflow:#shipping-preview-name",
            "dead_click_no_effect:#apply-loyalty",
            "negative_quantity_rangeerror:#qty-input",
        ),
        expect_clean=False,
    ),
    AppSpec(
        app_id="app3",
        name="DocSearch",
        route="/app3",
        stack_style="search-table-app",
        planted_bugs=(
            "xss_raw_html_reflection:#search-q",
            "empty_json_api_crash:/api/search",
        ),
        expect_clean=False,
    ),
    AppSpec(
        app_id="app4",
        name="ShadowKit",
        route="/app4",
        stack_style="shadow-dom-web-components",
        planted_bugs=(
            "shadow_dom_keyboard_focus_trap:<settings-modal>",
            "shadow_dom_modal_unclosable:<settings-modal>",
            "mobile_se_horizontal_overflow:<pricing-card>",
        ),
        expect_clean=False,
    ),
    AppSpec(
        app_id="clean",
        name="EditorialClean",
        route="/clean",
        stack_style="accessible-reference",
        planted_bugs=(),
        expect_clean=True,
    ),
)

APP_SPECS_BY_ID: dict[str, AppSpec] = {spec.app_id: spec for spec in APP_SPECS}
APP_SPECS_BY_ROUTE: dict[str, AppSpec] = {spec.route: spec for spec in APP_SPECS}

_DASHBOARD_PAYLOAD: dict[str, Any] = {
    "summary": {
        "total": 14820,
        "active": 942,
        "uptime": "99.98%",
    },
    "events": [
        {
            "id": "evt-101",
            "actor": "release-bot",
            "action": "Deployed worker build v2.14.0",
            "status": "ok",
        },
        {
            "id": "evt-102",
            "actor": "scheduler",
            "action": "Completed nightly index compaction",
            "status": "ok",
        },
        {
            "id": "evt-103",
            "actor": "probe-west",
            "action": "Verified p95 response latency at 41ms",
            "status": "ok",
        },
    ],
}

_SEARCH_DOCS: tuple[dict[str, str], ...] = (
    {
        "id": "doc-1",
        "title": "Authentication Tokens",
        "section": "Security",
        "updated": "2026-11-18",
    },
    {
        "id": "doc-2",
        "title": "Webhook Retries",
        "section": "Events",
        "updated": "2026-11-29",
    },
    {
        "id": "doc-3",
        "title": "Rate Limit Headers",
        "section": "HTTP API",
        "updated": "2026-12-04",
    },
    {
        "id": "doc-4",
        "title": "Pagination Cursors",
        "section": "HTTP API",
        "updated": "2026-12-10",
    },
)

_COUPONS: dict[str, int] = {
    "SAVE10": 10,
    "WELCOME15": 15,
    "TEAM20": 20,
}


_APP1_HTML: str = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PulseBoard — Operations Dashboard</title>
  <link rel="icon" href="data:,">
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background-color: #f8fafc;
      color: #0f172a;
      line-height: 1.55;
      font-size: 16px;
    }
    .topbar {
      position: sticky;
      top: 0;
      z-index: 60;
      height: 64px;
      background-color: #ffffff;
      border-bottom: 1px solid #cbd5e1;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 20px;
      gap: 16px;
    }
    .brand {
      font-size: 18px;
      font-weight: 700;
      color: #0f172a;
      text-decoration: none;
      white-space: nowrap;
      display: inline-flex;
      align-items: center;
      min-height: 44px;
    }
    .topbar nav {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: nowrap;
    }
    .topbar nav a {
      color: #1e293b;
      text-decoration: none;
      font-size: 15px;
      font-weight: 600;
      padding: 10px 12px;
      min-height: 44px;
      min-width: 44px;
      display: inline-flex;
      align-items: center;
      border-radius: 6px;
      white-space: nowrap;
    }
    .topbar nav a:hover {
      background-color: #f1f5f9;
    }
    .topbar-btn {
      font-family: inherit;
      font-size: 14px;
      font-weight: 600;
      min-height: 44px;
      min-width: 44px;
      padding: 8px 12px;
      border-radius: 6px;
      background-color: #f1f5f9;
      color: #0f172a;
      border: 1px solid #94a3b8;
      cursor: pointer;
      white-space: nowrap;
    }
    main {
      max-width: 1080px;
      margin: 0 auto;
      padding: 28px 20px 64px;
    }
    .hero-head {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 24px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 32px;
      line-height: 1.2;
      color: #0f172a;
    }
    .lead {
      margin: 0;
      font-size: 16px;
      line-height: 1.55;
      color: #334155;
      max-width: 600px;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
    }
    .btn-primary, .btn-secondary {
      font-family: inherit;
      font-size: 15px;
      font-weight: 600;
      min-height: 44px;
      min-width: 44px;
      padding: 10px 18px;
      border-radius: 8px;
      cursor: pointer;
      white-space: nowrap;
    }
    .btn-primary {
      background-color: #0f172a;
      color: #ffffff;
      border: 1px solid #0f172a;
    }
    .btn-secondary {
      background-color: #ffffff;
      color: #0f172a;
      border: 1px solid #475569;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-bottom: 28px;
    }
    .metric-card {
      background-color: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      padding: 20px;
    }
    .metric-label {
      font-size: 14px;
      font-weight: 600;
      color: #334155;
      margin: 0 0 6px;
    }
    .metric-val {
      font-size: 28px;
      font-weight: 700;
      color: #0f172a;
      margin: 0 0 6px;
      line-height: 1.2;
    }
    /* Planted bug #1: hardcoded dark slate works on white light cards (14.7:1)
       but collapses to ~1.2:1 contrast on #0f172a dark-mode surfaces. */
    .metric-sub {
      font-size: 14px;
      color: #1e293b;
      margin: 0;
    }
    .panel {
      background-color: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      padding: 20px;
      margin-bottom: 24px;
    }
    .panel h2 {
      margin: 0 0 10px;
      font-size: 20px;
      color: #0f172a;
    }
    .status-line {
      margin: 0 0 14px;
      font-size: 15px;
      color: #334155;
    }
    .audit-list {
      list-style: none;
      margin: 0;
      padding: 0;
      display: grid;
      gap: 12px;
    }
    .audit-item {
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 14px 16px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
      background-color: #f8fafc;
    }
    .audit-actor {
      font-weight: 700;
      color: #0f172a;
    }
    .audit-action {
      color: #334155;
    }
    .ops-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 16px;
    }
    .ops-card {
      background-color: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      padding: 20px;
      min-height: 180px;
    }
    .ops-card h3 {
      margin: 0 0 8px;
      font-size: 18px;
      color: #0f172a;
    }
    .ops-card p {
      margin: 0;
      font-size: 15px;
      color: #334155;
    }
    .settings-modal {
      display: none;
      position: fixed;
      inset: 0;
      z-index: 80;
      background-color: rgba(15, 23, 42, 0.35);
      align-items: flex-start;
      justify-content: center;
      padding: 88px 16px 24px;
    }
    .settings-modal.is-open {
      display: flex;
    }
    /* Planted bug #2: when opened after scrolling, modal drops below sticky header z-index */
    .settings-modal.is-open.scrolled-occlusion {
      z-index: 20;
      padding-top: 10px;
    }
    .settings-dialog {
      background-color: #ffffff;
      border: 1px solid #94a3b8;
      border-radius: 12px;
      padding: 20px;
      width: 100%;
      max-width: 440px;
      color: #0f172a;
    }
    .settings-dialog h2 {
      margin: 0 0 10px;
      font-size: 20px;
    }
    .settings-dialog p {
      margin: 0 0 16px;
      font-size: 15px;
      color: #334155;
    }
    .dialog-actions {
      display: flex;
      gap: 12px;
      justify-content: flex-end;
    }
    @media (max-width: 640px) {
      .topbar { padding: 0 12px; gap: 8px; }
      h1 { font-size: 26px; }
      main { padding: 20px 14px 48px; }
    }
    @media (prefers-color-scheme: dark) {
      body {
        background-color: #0f172a;
        color: #f1f5f9;
      }
      .topbar {
        background-color: #1e293b;
        border-bottom-color: #334155;
      }
      .brand, .topbar nav a, h1, .metric-val, .panel h2, .ops-card h3, .audit-actor {
        color: #f1f5f9;
      }
      .topbar nav a:hover {
        background-color: #334155;
      }
      .topbar-btn {
        background-color: #334155;
        color: #f1f5f9;
        border-color: #64748b;
      }
      .lead, .metric-label, .status-line, .ops-card p, .audit-action {
        color: #cbd5e1;
      }
      .metric-card, .panel, .ops-card {
        background-color: #0f172a;
        border-color: #334155;
      }
      .audit-item {
        background-color: #1e293b;
        border-color: #334155;
      }
      .btn-primary {
        background-color: #f1f5f9;
        color: #0f172a;
        border-color: #f1f5f9;
      }
      .btn-secondary {
        background-color: #1e293b;
        color: #f1f5f9;
        border-color: #64748b;
      }
      .settings-dialog {
        background-color: #1e293b;
        border-color: #475569;
        color: #f1f5f9;
      }
      .settings-dialog p {
        color: #cbd5e1;
      }
      /* Intentionally forgot to override .metric-sub color in dark mode (#1e293b on #0f172a) */
    }
  </style>
</head>
<body>
  <header class="topbar">
    <a class="brand" href="#metrics">PulseBoard</a>
    <nav aria-label="Primary navigation">
      <a href="#metrics">Metrics</a>
      <a href="#audit-section">Audit</a>
      <button id="header-settings-btn" class="topbar-btn" type="button">Settings</button>
    </nav>
  </header>

  <main>
    <section class="hero-head" id="metrics">
      <div>
        <h1>PulseBoard Operations</h1>
        <p class="lead">Live fleet throughput, worker uptime, and deployment audit telemetry across regional clusters.</p>
      </div>
      <div class="actions">
        <button id="open-settings-btn" class="btn-primary" type="button" data-primary-cta="true">Open Settings</button>
        <button id="load-audit-btn" class="btn-secondary" type="button">Load Audit Log</button>
      </div>
    </section>

    <section class="kpi-grid" aria-label="Key metrics">
      <article class="metric-card">
        <p class="metric-label">Processed Jobs</p>
        <p class="metric-val" id="metric-total">14,820</p>
        <p class="metric-sub">Updated 2 minutes ago across 4 regions</p>
      </article>
      <article class="metric-card">
        <p class="metric-label">Active Workers</p>
        <p class="metric-val" id="metric-active">942</p>
        <p class="metric-sub">Steady utilization within normal quota</p>
      </article>
      <article class="metric-card">
        <p class="metric-label">Cluster Uptime</p>
        <p class="metric-val" id="metric-uptime">99.98%</p>
        <p class="metric-sub">Zero Sev-1 incidents in trailing 30 days</p>
      </article>
    </section>

    <section class="panel" id="audit-section">
      <h2>Recent Audit Events</h2>
      <p class="status-line" id="audit-status">Showing initial cluster snapshot (14,820 total jobs).</p>
      <ul class="audit-list" id="audit-list">
        <li class="audit-item">
          <span class="audit-actor">release-bot</span>
          <span class="audit-action">Deployed worker build v2.14.0</span>
        </li>
      </ul>
    </section>

    <section class="ops-grid" aria-label="Regional cluster health">
      <article class="ops-card">
        <h3>US-West Primary</h3>
        <p>Queue depth remains below 40ms with autoscaling headroom available for peak traffic spikes.</p>
      </article>
      <article class="ops-card">
        <h3>EU-Central Replica</h3>
        <p>Read replicas remain synchronized within 12ms WAL lag and pass scheduled checksum checks.</p>
      </article>
      <article class="ops-card">
        <h3>AP-East Edge</h3>
        <p>Edge cache hit ratio holds at 96.4% with zero TLS handshake anomalies reported overnight.</p>
      </article>
      <article class="ops-card">
        <h3>Storage Compaction</h3>
        <p>Automated cold-tier archival reclaimed 180 GB of parquet blocks without impacting live reads.</p>
      </article>
      <article class="ops-card">
        <h3>Alert Routing</h3>
        <p>Escalation channels and on-call rotations are synced with incident response schedules.</p>
      </article>
      <article class="ops-card">
        <h3>Backup Verification</h3>
        <p>Point-in-time restore drills verified clean snapshots across primary and standby shards.</p>
      </article>
    </section>
  </main>

  <div id="settings-modal" class="settings-modal" role="dialog" aria-modal="true" aria-labelledby="settings-title">
    <div class="settings-dialog">
      <h2 id="settings-title">Cluster Alert Settings</h2>
      <p id="settings-note">Configure refresh cadence and alert severity thresholds for PulseBoard.</p>
      <div class="dialog-actions">
        <button id="toggle-digest-btn" class="btn-secondary" type="button">Toggle Digest</button>
        <button id="close-settings-btn" class="btn-primary" type="button">Close Settings</button>
      </div>
    </div>
  </div>

  <script>
    (function () {
      const modal = document.getElementById("settings-modal");
      const openBtn = document.getElementById("open-settings-btn");
      const headerOpenBtn = document.getElementById("header-settings-btn");
      const closeBtn = document.getElementById("close-settings-btn");
      const digestBtn = document.getElementById("toggle-digest-btn");
      const loadAuditBtn = document.getElementById("load-audit-btn");
      const auditList = document.getElementById("audit-list");
      const auditStatus = document.getElementById("audit-status");
      const metricTotal = document.getElementById("metric-total");
      const metricActive = document.getElementById("metric-active");
      const metricUptime = document.getElementById("metric-uptime");
      let digestEnabled = true;

      function syncModalPosition() {
        if (!modal.classList.contains("is-open")) return;
        if (window.scrollY > 80) {
          modal.classList.add("scrolled-occlusion");
        } else {
          modal.classList.remove("scrolled-occlusion");
        }
      }

      function openModal() {
        modal.classList.add("is-open");
        syncModalPosition();
        closeBtn.focus();
      }

      function closeModal() {
        modal.classList.remove("is-open", "scrolled-occlusion");
        openBtn.focus();
      }

      openBtn.addEventListener("click", openModal);
      headerOpenBtn.addEventListener("click", openModal);
      window.addEventListener("scroll", syncModalPosition, { passive: true });

      closeBtn.addEventListener("click", closeModal);

      digestBtn.addEventListener("click", function () {
        digestEnabled = !digestEnabled;
        document.getElementById("settings-note").textContent = digestEnabled
          ? "Hourly digest alerts are enabled for PulseBoard."
          : "Hourly digest alerts are paused for PulseBoard.";
      });

      document.addEventListener("keydown", function (event) {
        if (event.key === "Escape" && modal.classList.contains("is-open")) {
          closeModal();
        }
      });

      async function loadAuditLog() {
        const response = await fetch("/api/dashboard");
        const raw = await response.text();
        let data;
        try {
          data = JSON.parse(raw);
        } catch (_err) {
          data = {};
        }
        // Planted bug #3: unguarded property access throws TypeError on [] or HTTP 500 chaos.
        const total = data.summary.total;
        metricTotal.textContent = Number(total).toLocaleString("en-US");
        metricActive.textContent = String(data.summary.active);
        metricUptime.textContent = String(data.summary.uptime);
        auditList.textContent = "";
        for (const item of data.events) {
          const li = document.createElement("li");
          li.className = "audit-item";
          const actor = document.createElement("span");
          actor.className = "audit-actor";
          actor.textContent = String(item.actor);
          const action = document.createElement("span");
          action.className = "audit-action";
          action.textContent = String(item.action);
          li.appendChild(actor);
          li.appendChild(action);
          auditList.appendChild(li);
        }
        auditStatus.textContent = "Loaded " + data.events.length + " events (" + total + " total jobs).";
      }

      loadAuditBtn.addEventListener("click", function () {
        loadAuditLog();
      });

      if (window.location.protocol === "http:" || window.location.protocol === "https:") {
        loadAuditLog();
      }
    })();
  </script>
</body>
</html>
"""


_APP2_HTML: str = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CartFlow — Express Checkout</title>
  <link rel="icon" href="data:,">
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background-color: #f8fafc;
      color: #0f172a;
      line-height: 1.55;
      font-size: 16px;
    }
    header {
      height: 64px;
      background-color: #ffffff;
      border-bottom: 1px solid #cbd5e1;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 20px;
      gap: 12px;
    }
    .brand {
      font-size: 18px;
      font-weight: 700;
      color: #0f172a;
      text-decoration: none;
      min-height: 44px;
      display: inline-flex;
      align-items: center;
      white-space: nowrap;
    }
    header nav {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: nowrap;
    }
    header nav a {
      color: #1e293b;
      text-decoration: none;
      font-size: 15px;
      font-weight: 600;
      min-height: 44px;
      min-width: 44px;
      padding: 10px 12px;
      display: inline-flex;
      align-items: center;
      border-radius: 6px;
      white-space: nowrap;
    }
    main {
      max-width: 1040px;
      margin: 0 auto;
      padding: 28px 20px 56px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 32px;
      line-height: 1.2;
      color: #0f172a;
    }
    .lead {
      margin: 0 0 24px;
      font-size: 16px;
      color: #334155;
      max-width: 620px;
    }
    .checkout-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr);
      gap: 20px;
      align-items: start;
    }
    .card {
      background-color: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      padding: 20px;
    }
    .card h2 {
      margin: 0 0 14px;
      font-size: 20px;
      color: #0f172a;
    }
    .field {
      margin-bottom: 16px;
    }
    .field label {
      display: block;
      font-size: 14px;
      font-weight: 600;
      color: #1e293b;
      margin-bottom: 6px;
    }
    .field input {
      width: 100%;
      min-height: 44px;
      padding: 10px 12px;
      font-family: inherit;
      font-size: 15px;
      color: #0f172a;
      background-color: #ffffff;
      border: 1px solid #64748b;
      border-radius: 8px;
    }
    .btn-row {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-top: 8px;
    }
    .btn-primary, .btn-secondary {
      font-family: inherit;
      font-size: 15px;
      font-weight: 600;
      min-height: 44px;
      min-width: 44px;
      padding: 10px 16px;
      border-radius: 8px;
      cursor: pointer;
    }
    .btn-primary {
      background-color: #065f46;
      color: #ffffff;
      border: 1px solid #065f46;
    }
    .btn-secondary {
      background-color: #ffffff;
      color: #0f172a;
      border: 1px solid #475569;
    }
    .preview-card {
      background-color: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      padding: 20px;
      overflow: visible;
    }
    .preview-row {
      margin: 0 0 12px;
      font-size: 15px;
      color: #334155;
    }
    /* Planted bug #1: nowrap + overflow visible blows past 390px mobile viewport on long names */
    .shipping-badge {
      display: inline-block;
      white-space: nowrap;
      overflow: visible;
      font-size: 16px;
      font-weight: 700;
      color: #0f172a;
      background-color: #f1f5f9;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 8px 12px;
      margin: 4px 0 14px;
    }
    .summary-total {
      margin: 14px 0 0;
      padding-top: 14px;
      border-top: 1px solid #e2e8f0;
      font-size: 17px;
      font-weight: 700;
      color: #0f172a;
    }
    .coupon-status {
      margin: 10px 0 0;
      font-size: 14px;
      color: #334155;
    }
    @media (max-width: 780px) {
      .checkout-grid {
        grid-template-columns: 1fr;
      }
      header { padding: 0 12px; }
      h1 { font-size: 26px; }
      main { padding: 20px 14px 48px; }
    }
  </style>
</head>
<body>
  <header>
    <a class="brand" href="#checkout-section">CartFlow</a>
    <nav aria-label="Checkout navigation">
      <a href="#checkout-section">Details</a>
      <a href="#preview-section">Summary</a>
    </nav>
  </header>

  <main>
    <h1>CartFlow Checkout</h1>
    <p class="lead">Review recipient details, verify promotional discounts, and update quantities before dispatch.</p>

    <div class="checkout-grid">
      <section class="card" id="checkout-section">
        <h2>Shipping &amp; Items</h2>
        <form id="checkout-form" novalidate>
          <div class="field">
            <label for="customer-name">Customer Name</label>
            <input id="customer-name" name="customerName" type="text" value="Alex Morgan" autocomplete="name">
          </div>
          <div class="field">
            <label for="promo-code">Promo Code</label>
            <input id="promo-code" name="promoCode" type="text" placeholder="SAVE10">
          </div>
          <div class="field">
            <label for="qty-input">Quantity (Ceramic Desk Lamp — $48.00)</label>
            <input id="qty-input" name="quantity" type="number" value="1">
          </div>
          <div class="btn-row">
            <button id="submit-checkout" class="btn-primary" type="submit" data-primary-cta="true">Update Order</button>
            <button id="check-coupon" class="btn-secondary" type="button">Check Promo</button>
            <button id="apply-loyalty" class="btn-secondary" type="button">Apply Loyalty Points</button>
          </div>
        </form>
        <p class="coupon-status" id="coupon-status">No promo code applied yet.</p>
      </section>

      <aside class="preview-card" id="preview-section">
        <h2>Live Shipping Label</h2>
        <p class="preview-row">Recipient:</p>
        <div class="shipping-badge" id="shipping-preview-name">Alex Morgan</div>
        <p class="preview-row">Promo tag:</p>
        <div class="shipping-badge" id="promo-preview-tag">Standard pricing</div>
        <p class="summary-total" id="order-summary-status">1 item x $48.00 = $48.00</p>
      </aside>
    </div>
  </main>

  <script>
    (function () {
      const form = document.getElementById("checkout-form");
      const nameInput = document.getElementById("customer-name");
      const promoInput = document.getElementById("promo-code");
      const qtyInput = document.getElementById("qty-input");
      const namePreview = document.getElementById("shipping-preview-name");
      const promoPreview = document.getElementById("promo-preview-tag");
      const summaryEl = document.getElementById("order-summary-status");
      const couponStatus = document.getElementById("coupon-status");
      const checkCouponBtn = document.getElementById("check-coupon");
      const applyLoyaltyBtn = document.getElementById("apply-loyalty");
      let activeDiscountPct = 0;

      function syncPreview() {
        const cleanName = nameInput.value.trim() || "Guest";
        namePreview.textContent = cleanName;
        const rawPromo = promoInput.value.trim();
        promoPreview.textContent = rawPromo ? "Code: " + rawPromo : "Standard pricing";
      }

      nameInput.addEventListener("input", syncPreview);
      nameInput.addEventListener("change", syncPreview);
      promoInput.addEventListener("input", syncPreview);
      promoInput.addEventListener("change", syncPreview);

      // Planted bug #2: visible dead button with broken no-op handler.
      applyLoyaltyBtn.addEventListener("click", function () {
        /* deliberately does nothing */
      });

      checkCouponBtn.addEventListener("click", async function () {
        const code = promoInput.value.trim();
        syncPreview();
        try {
          const res = await fetch("/api/coupon?code=" + encodeURIComponent(code));
          if (!res.ok) {
            couponStatus.textContent = "Promo service returned status " + res.status + ".";
            return;
          }
          const payload = await res.json();
          if (payload && payload.valid) {
            activeDiscountPct = Number(payload.discount_pct) || 0;
            couponStatus.textContent = "Applied " + payload.code + " (" + activeDiscountPct + "% off).";
          } else {
            activeDiscountPct = 0;
            couponStatus.textContent = "Promo code not recognized; standard pricing active.";
          }
        } catch (_err) {
          couponStatus.textContent = "Unable to validate promo code right now.";
        }
      });

      form.addEventListener("submit", function (event) {
        event.preventDefault();
        syncPreview();
        const qty = Number(qtyInput.value);
        // Planted bug #3: negative or zero quantity throws uncaught RangeError.
        if (!Number.isFinite(qty) || qty <= 0) {
          throw new RangeError("Quantity must be positive");
        }
        const subtotal = qty * 48;
        const finalTotal = subtotal * (1 - activeDiscountPct / 100);
        summaryEl.textContent = qty + " item(s) x $48.00 = $" + finalTotal.toFixed(2);
      });
    })();
  </script>
</body>
</html>
"""


_APP3_HTML: str = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DocSearch — API Documentation Index</title>
  <link rel="icon" href="data:,">
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background-color: #f8fafc;
      color: #0f172a;
      line-height: 1.55;
      font-size: 16px;
    }
    header {
      height: 64px;
      background-color: #ffffff;
      border-bottom: 1px solid #cbd5e1;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 20px;
      gap: 12px;
    }
    .brand {
      font-size: 18px;
      font-weight: 700;
      color: #0f172a;
      text-decoration: none;
      min-height: 44px;
      display: inline-flex;
      align-items: center;
      white-space: nowrap;
    }
    header nav {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: nowrap;
    }
    header nav a {
      color: #1e293b;
      text-decoration: none;
      font-size: 15px;
      font-weight: 600;
      min-height: 44px;
      min-width: 44px;
      padding: 10px 12px;
      display: inline-flex;
      align-items: center;
      white-space: nowrap;
    }
    main {
      max-width: 980px;
      margin: 0 auto;
      padding: 28px 20px 56px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 32px;
      line-height: 1.2;
      color: #0f172a;
    }
    .lead {
      margin: 0 0 22px;
      font-size: 16px;
      color: #334155;
      max-width: 620px;
    }
    .search-panel {
      background-color: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      padding: 20px;
      margin-bottom: 20px;
    }
    .search-form {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
    }
    .search-form input {
      flex: 1 1 240px;
      min-width: 0;
      min-height: 44px;
      padding: 10px 14px;
      font-family: inherit;
      font-size: 15px;
      color: #0f172a;
      background-color: #ffffff;
      border: 1px solid #64748b;
      border-radius: 8px;
    }
    .btn-primary, .btn-secondary {
      font-family: inherit;
      font-size: 15px;
      font-weight: 600;
      min-height: 44px;
      min-width: 44px;
      padding: 10px 16px;
      border-radius: 8px;
      cursor: pointer;
      white-space: nowrap;
    }
    .btn-primary {
      background-color: #1e293b;
      color: #ffffff;
      border: 1px solid #1e293b;
    }
    .btn-secondary {
      background-color: #ffffff;
      color: #0f172a;
      border: 1px solid #475569;
    }
    .results-banner {
      margin: 14px 0 0;
      font-size: 15px;
      color: #1e293b;
      overflow-wrap: anywhere;
    }
    .table-card {
      background-color: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      padding: 16px 20px;
      overflow-x: auto;
    }
    table {
      width: 100%;
      border-collapse: collapse;
    }
    th, td {
      text-align: left;
      padding: 12px 10px;
      border-bottom: 1px solid #e2e8f0;
      font-size: 15px;
    }
    th {
      font-weight: 700;
      color: #0f172a;
    }
    td {
      color: #334155;
    }
    @media (max-width: 640px) {
      header { padding: 0 12px; }
      h1 { font-size: 26px; }
      main { padding: 20px 14px 48px; }
    }
  </style>
</head>
<body>
  <header>
    <a class="brand" href="#search-section">DocSearch</a>
    <nav aria-label="Docs navigation">
      <a href="#search-section">Search</a>
      <a href="#index-section">Index</a>
    </nav>
  </header>

  <main>
    <h1>DocSearch Reference</h1>
    <p class="lead">Filter REST API guides, authentication notes, and webhook specifications by keyword.</p>

    <section class="search-panel" id="search-section">
      <form id="search-form" class="search-form" novalidate>
        <input id="search-q" name="q" type="search" placeholder="Search documentation..." aria-label="Search documentation">
        <button id="search-submit" class="btn-primary" type="submit" data-primary-cta="true">Search Docs</button>
        <button id="refresh-index-btn" class="btn-secondary" type="button">Refresh Index</button>
      </form>
      <div id="search-results-banner" class="results-banner">Showing 4 documentation entries.</div>
    </section>

    <section class="table-card" id="index-section">
      <table id="docs-table" aria-label="Documentation index">
        <thead>
          <tr>
            <th>Guide</th>
            <th>Section</th>
            <th>Updated</th>
          </tr>
        </thead>
        <tbody id="docs-tbody">
          <tr>
            <td>Authentication Tokens</td>
            <td>Security</td>
            <td>2026-11-18</td>
          </tr>
        </tbody>
      </table>
    </section>
  </main>

  <script>
    (function () {
      const form = document.getElementById("search-form");
      const queryInput = document.getElementById("search-q");
      const resultsBanner = document.getElementById("search-results-banner");
      const tbody = document.getElementById("docs-tbody");
      const refreshBtn = document.getElementById("refresh-index-btn");

      async function fetchIndex(query) {
        const res = await fetch("/api/search?q=" + encodeURIComponent(query));
        const raw = await res.text();
        let data;
        try {
          data = JSON.parse(raw);
        } catch (_err) {
          data = {};
        }
        // Planted bug #2: unguarded data.items.length crashes with TypeError when chaos returns []
        const total = data.items.length;
        tbody.textContent = "";
        for (const row of data.items) {
          const tr = document.createElement("tr");
          const tdTitle = document.createElement("td");
          tdTitle.textContent = String(row.title);
          const tdSection = document.createElement("td");
          tdSection.textContent = String(row.section);
          const tdUpdated = document.createElement("td");
          tdUpdated.textContent = String(row.updated);
          tr.appendChild(tdTitle);
          tr.appendChild(tdSection);
          tr.appendChild(tdUpdated);
          tbody.appendChild(tr);
        }
        if (!query) {
          resultsBanner.textContent = "Showing " + total + " documentation entries.";
        }
      }

      form.addEventListener("submit", function (event) {
        event.preventDefault();
        const q = queryInput.value;
        // Planted bug #1: unsanitized innerHTML sink enables raw-HTML XSS reflection.
        resultsBanner.innerHTML = "Showing results for: " + q;
        fetchIndex(q);
      });

      refreshBtn.addEventListener("click", function () {
        fetchIndex(queryInput.value);
      });

      if (window.location.protocol === "http:" || window.location.protocol === "https:") {
        fetchIndex("");
      }
    })();
  </script>
</body>
</html>
"""


_APP4_HTML: str = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ShadowKit — Web Component Pricing</title>
  <link rel="icon" href="data:,">
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background-color: #f8fafc;
      color: #0f172a;
      line-height: 1.55;
      font-size: 16px;
    }
    header {
      height: 64px;
      background-color: #ffffff;
      border-bottom: 1px solid #cbd5e1;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 20px;
      gap: 12px;
    }
    .brand {
      font-size: 18px;
      font-weight: 700;
      color: #0f172a;
      text-decoration: none;
      min-height: 44px;
      display: inline-flex;
      align-items: center;
      white-space: nowrap;
    }
    header nav {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: nowrap;
    }
    header nav a {
      color: #1e293b;
      text-decoration: none;
      font-size: 15px;
      font-weight: 600;
      min-height: 44px;
      min-width: 44px;
      padding: 10px 12px;
      display: inline-flex;
      align-items: center;
      white-space: nowrap;
    }
    main {
      max-width: 960px;
      margin: 0 auto;
      padding: 28px 20px 56px;
    }
    .top-row {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 24px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 32px;
      line-height: 1.2;
      color: #0f172a;
    }
    .lead {
      margin: 0;
      font-size: 16px;
      color: #334155;
      max-width: 560px;
    }
    .btn-cycle {
      font-family: inherit;
      font-size: 15px;
      font-weight: 600;
      min-height: 44px;
      min-width: 44px;
      padding: 10px 16px;
      border-radius: 8px;
      background-color: #0f172a;
      color: #ffffff;
      border: 1px solid #0f172a;
      cursor: pointer;
      white-space: nowrap;
    }
    .pricing-stage {
      display: block;
      width: 100%;
    }
    /* Planted bug #2: fixed 420px minimum width overflows 320px SE and 390px mobile viewports */
    pricing-card {
      display: block;
      min-width: 420px;
      width: 100%;
    }
    @media (max-width: 640px) {
      header { padding: 0 12px; }
      h1 { font-size: 26px; }
      main { padding: 20px 14px 48px; }
    }
  </style>
</head>
<body>
  <header>
    <a class="brand" href="#plans">ShadowKit</a>
    <nav aria-label="Component navigation">
      <a href="#plans">Plans</a>
      <a href="#billing-note">Billing</a>
    </nav>
  </header>

  <main>
    <section class="top-row" id="plans">
      <div>
        <h1>ShadowKit Workspace Plans</h1>
        <p class="lead">Encapsulated Shadow DOM pricing cards with configurable seat quotas and custom controls.</p>
      </div>
      <button id="toggle-billing-cycle" class="btn-cycle" type="button" data-primary-cta="true">Switch to Annual</button>
    </section>

    <section class="pricing-stage" aria-label="Plan comparison">
      <pricing-card id="pro-pricing-card" billing="monthly"></pricing-card>
    </section>

    <p id="billing-note" style="margin-top: 20px; color: #334155;">Billing cycle: Monthly invoicing.</p>
    <settings-modal id="plan-settings-modal"></settings-modal>
  </main>

  <script>
    class PricingCard extends HTMLElement {
      constructor() {
        super();
        this.attachShadow({ mode: "open" });
      }

      connectedCallback() {
        this.render();
      }

      static get observedAttributes() {
        return ["billing"];
      }

      attributeChangedCallback() {
        this.render();
      }

      render() {
        const annual = this.getAttribute("billing") === "annual";
        const price = annual ? "$39 / seat / mo" : "$49 / seat / mo";
        this.shadowRoot.innerHTML = `
          <style>
            :host {
              display: block;
              min-width: 420px;
            }
            .card {
              background-color: #ffffff;
              border: 1px solid #cbd5e1;
              border-radius: 10px;
              padding: 20px;
              color: #0f172a;
              font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            }
            .card-head {
              display: flex;
              justify-content: space-between;
              align-items: center;
              gap: 12px;
              margin-bottom: 16px;
            }
            h2 {
              margin: 0;
              font-size: 20px;
              color: #0f172a;
            }
            .price {
              font-size: 18px;
              font-weight: 700;
              color: #065f46;
            }
            /* Planted bug #2: fixed 420px pricing table forces overflow on 320px/390px viewports */
            .pricing-matrix {
              width: 420px;
              min-width: 420px;
              border-collapse: collapse;
              margin-bottom: 16px;
            }
            .pricing-matrix th, .pricing-matrix td {
              text-align: left;
              padding: 10px 8px;
              border-bottom: 1px solid #e2e8f0;
              font-size: 14px;
              color: #1e293b;
            }
            .shadow-cta {
              font-family: inherit;
              font-size: 15px;
              font-weight: 600;
              min-height: 44px;
              min-width: 44px;
              padding: 10px 18px;
              border-radius: 8px;
              background-color: #065f46;
              color: #ffffff;
              border: 1px solid #065f46;
              cursor: pointer;
            }
          </style>
          <div class="card">
            <div class="card-head">
              <h2>Team Cluster</h2>
              <span class="price">${price}</span>
            </div>
            <table class="pricing-matrix" aria-label="Included quotas">
              <thead>
                <tr>
                  <th>Capability</th>
                  <th>Starter</th>
                  <th>Team</th>
                  <th>Enterprise</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Concurrent Runners</td>
                  <td>4</td>
                  <td>16</td>
                  <td>64</td>
                </tr>
                <tr>
                  <td>Audit Retention</td>
                  <td>14 days</td>
                  <td>90 days</td>
                  <td>365 days</td>
                </tr>
              </tbody>
            </table>
            <button id="open-plan-settings" class="shadow-cta" type="button">Configure Plan</button>
          </div>
        `;
        const openBtn = this.shadowRoot.getElementById("open-plan-settings");
        if (openBtn) {
          openBtn.addEventListener("click", () => {
            this.dispatchEvent(new CustomEvent("open-settings", { bubbles: true, composed: true }));
          });
        }
      }
    }

    class SettingsModal extends HTMLElement {
      constructor() {
        super();
        this.attachShadow({ mode: "open" });
        this._isOpen = false;
        this._onKeyDown = this._handleKeyDown.bind(this);
      }

      connectedCallback() {
        this.shadowRoot.innerHTML = `
          <style>
            .backdrop {
              display: none;
              position: fixed;
              inset: 0;
              z-index: 90;
              background-color: rgba(15, 23, 42, 0.45);
              align-items: center;
              justify-content: center;
              padding: 16px;
            }
            .backdrop.open {
              display: flex;
            }
            .dialog {
              background-color: #ffffff;
              border: 1px solid #94a3b8;
              border-radius: 12px;
              padding: 20px;
              width: 100%;
              max-width: 400px;
              color: #0f172a;
              font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            }
            h2 { margin: 0 0 10px; font-size: 20px; }
            p { margin: 0 0 14px; font-size: 15px; color: #334155; }
            input {
              width: 100%;
              min-height: 44px;
              padding: 10px 12px;
              font-size: 15px;
              border: 1px solid #64748b;
              border-radius: 8px;
              margin-bottom: 14px;
            }
            .btn-row { display: flex; gap: 10px; justify-content: flex-end; }
            button {
              min-height: 44px;
              min-width: 44px;
              padding: 10px 14px;
              border-radius: 8px;
              font-size: 15px;
              font-weight: 600;
              cursor: pointer;
              border: 1px solid #475569;
              background-color: #ffffff;
              color: #0f172a;
            }
          </style>
          <div class="backdrop" role="dialog" aria-modal="true" aria-label="Configure Plan Settings">
            <div class="dialog">
              <h2>Configure Plan Settings</h2>
              <p>Adjust workspace seat limit for your team deployment.</p>
              <input id="trap-input" type="text" value="16 seats" aria-label="Seat allocation">
              <div class="btn-row">
                <button id="modal-dismiss-broken" type="button">Close</button>
              </div>
            </div>
          </div>
        `;
        // Planted bug #1b: broken close button does nothing and Escape is ignored.
        const brokenClose = this.shadowRoot.getElementById("modal-dismiss-broken");
        if (brokenClose) {
          brokenClose.addEventListener("click", () => {
            /* deliberately broken */
          });
        }
      }

      open() {
        this._isOpen = true;
        this.setAttribute("open", "");
        this.setAttribute("aria-modal", "true");
        const backdrop = this.shadowRoot.querySelector(".backdrop");
        if (backdrop) backdrop.classList.add("open");
        const trapInput = this.shadowRoot.getElementById("trap-input");
        if (trapInput) trapInput.focus();
        document.addEventListener("keydown", this._onKeyDown, true);
        this.shadowRoot.addEventListener("keydown", this._onKeyDown, true);
      }

      _handleKeyDown(event) {
        if (!this._isOpen) return;
        // Planted bug #1a: keyboard Tab focus trap locked on #trap-input.
        if (event.key === "Tab") {
          event.preventDefault();
          event.stopPropagation();
          const trapInput = this.shadowRoot.getElementById("trap-input");
          if (trapInput) trapInput.focus();
          return;
        }
        // Planted bug #1b: Escape is swallowed and never closes the modal.
        if (event.key === "Escape") {
          event.preventDefault();
          event.stopPropagation();
        }
      }
    }

    customElements.define("pricing-card", PricingCard);
    customElements.define("settings-modal", SettingsModal);

    (function () {
      const card = document.getElementById("pro-pricing-card");
      const modal = document.getElementById("plan-settings-modal");
      const cycleBtn = document.getElementById("toggle-billing-cycle");
      const billingNote = document.getElementById("billing-note");

      document.addEventListener("open-settings", function () {
        modal.open();
      });

      cycleBtn.addEventListener("click", function () {
        const nextAnnual = card.getAttribute("billing") !== "annual";
        card.setAttribute("billing", nextAnnual ? "annual" : "monthly");
        cycleBtn.textContent = nextAnnual ? "Switch to Monthly" : "Switch to Annual";
        billingNote.textContent = nextAnnual
          ? "Billing cycle: Annual invoicing (20% discount applied)."
          : "Billing cycle: Monthly invoicing.";
      });
    })();
  </script>
</body>
</html>
"""


_CLEAN_HTML: str = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>EditorialClean — Accessible Reference App</title>
  <link rel="icon" href="data:,">
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-alt: #f1f5f9;
      --ink: #0f172a;
      --muted: #334155;
      --border: #cbd5e1;
      --accent: #065f46;
      --accent-ink: #ffffff;
      --input-bg: #ffffff;
      --input-border: #64748b;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0f172a;
        --surface: #1e293b;
        --surface-alt: #0f172a;
        --ink: #f8fafc;
        --muted: #cbd5e1;
        --border: #475569;
        --accent: #047857;
        --accent-ink: #ffffff;
        --input-bg: #0f172a;
        --input-border: #94a3b8;
      }
    }
    *, *::before, *::after { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      max-width: 100%;
      overflow-x: clip;
    }
    body {
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background-color: var(--bg);
      color: var(--ink);
      line-height: 1.55;
      font-size: 16px;
    }
    header {
      height: 64px;
      background-color: var(--surface);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding-inline: 16px;
      gap: 8px;
    }
    .brand {
      font-size: 17px;
      font-weight: 700;
      color: var(--ink);
      text-decoration: none;
      min-height: 44px;
      min-width: 44px;
      display: inline-flex;
      align-items: center;
      white-space: nowrap;
      flex-shrink: 0;
    }
    header nav {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: nowrap;
      flex-shrink: 0;
    }
    header nav a {
      color: var(--ink);
      text-decoration: none;
      font-size: 14px;
      font-weight: 600;
      min-height: 44px;
      min-width: 44px;
      padding: 10px 10px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border-radius: 6px;
      white-space: nowrap;
    }
    main {
      max-width: 960px;
      margin-inline: auto;
      padding: 24px 16px 56px;
    }
    .hero {
      margin-bottom: 24px;
    }
    h1 {
      margin: 0 0 10px;
      font-size: 30px;
      line-height: 1.2;
      color: var(--ink);
      overflow-wrap: anywhere;
    }
    .lead {
      margin: 0 0 18px;
      font-size: 16px;
      line-height: 1.55;
      color: var(--muted);
      max-width: 640px;
      overflow-wrap: anywhere;
    }
    .hero-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
    }
    .btn-primary, .btn-secondary, .tab-btn {
      font-family: inherit;
      font-size: 15px;
      font-weight: 600;
      min-height: 44px;
      min-width: 44px;
      padding: 10px 14px;
      border-radius: 8px;
      cursor: pointer;
      max-width: 100%;
    }
    .btn-primary {
      background-color: var(--accent);
      color: var(--accent-ink);
      border: 1px solid var(--accent);
    }
    .btn-secondary {
      background-color: var(--surface);
      color: var(--ink);
      border: 1px solid var(--input-border);
    }
    .card {
      background-color: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px;
      margin-bottom: 20px;
      min-width: 0;
      max-width: 100%;
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 20px;
      color: var(--ink);
    }
    .card p {
      margin: 0 0 12px;
      font-size: 16px;
      line-height: 1.55;
      color: var(--muted);
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    .tab-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
    }
    .tab-btn {
      background-color: var(--surface-alt);
      color: var(--ink);
      border: 1px solid var(--border);
      padding: 10px 12px;
      font-size: 14px;
    }
    .tab-btn[aria-selected="true"] {
      background-color: var(--accent);
      color: var(--accent-ink);
      border-color: var(--accent);
    }
    .inline-form {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 12px;
    }
    .inline-form input {
      flex: 1 1 180px;
      min-width: 0;
      max-width: 100%;
      min-height: 44px;
      padding: 10px 12px;
      font-family: inherit;
      font-size: 15px;
      color: var(--ink);
      background-color: var(--input-bg);
      border: 1px solid var(--input-border);
      border-radius: 8px;
    }
    .status-box {
      margin: 0;
      padding: 12px 14px;
      background-color: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 15px;
      color: var(--ink);
      overflow-wrap: anywhere;
      word-break: break-word;
      max-width: 100%;
    }
    .article-list {
      list-style: none;
      margin: 14px 0 0;
      padding: 0;
      display: grid;
      gap: 10px;
    }
    .article-row {
      padding: 12px 14px;
      background-color: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
      min-width: 0;
    }
    .article-title {
      font-weight: 700;
      color: var(--ink);
      overflow-wrap: anywhere;
    }
    .article-meta {
      color: var(--muted);
      font-size: 14px;
    }
    .modal-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      z-index: 90;
      background-color: rgba(15, 23, 42, 0.5);
      align-items: center;
      justify-content: center;
      padding: 16px;
    }
    .modal-backdrop.is-open {
      display: flex;
    }
    .modal-dialog {
      background-color: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      width: 100%;
      max-width: 420px;
      color: var(--ink);
    }
    .modal-dialog h2 {
      margin: 0 0 10px;
      font-size: 20px;
      color: var(--ink);
    }
    .modal-dialog p {
      margin: 0 0 16px;
      font-size: 15px;
      color: var(--muted);
      overflow-wrap: anywhere;
    }
    .modal-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      justify-content: flex-end;
    }
    @media (max-width: 480px) {
      header { padding-inline: 12px; }
      main { padding: 18px 12px 44px; }
      h1 { font-size: 26px; }
    }
  </style>
</head>
<body>
  <header>
    <a class="brand" href="#section-overview">Editorial</a>
    <nav aria-label="Main navigation">
      <a href="#section-articles" id="nav-articles">Guide</a>
      <a href="#section-estimator" id="nav-estimator">Estimate</a>
    </nav>
  </header>

  <main>
    <section class="hero" id="section-overview">
      <h1>Editorial Reference Guide</h1>
      <p class="lead">Accessible documentation workspace designed for crisp contrast in light and dark themes across every viewport.</p>
      <div class="hero-actions">
        <button id="clean-open-guide" class="btn-primary" type="button" data-primary-cta="true">Open Guide</button>
      </div>
    </section>

    <section class="card" aria-label="Reference overview tabs">
      <div class="tab-bar" role="tablist" aria-label="Guide sections">
        <button id="tab-overview" class="tab-btn" type="button" role="tab" aria-selected="true" aria-controls="panel-overview">Overview</button>
        <button id="tab-specs" class="tab-btn" type="button" role="tab" aria-selected="false" aria-controls="panel-specs">Specs</button>
        <button id="tab-notes" class="tab-btn" type="button" role="tab" aria-selected="false" aria-controls="panel-notes">Notes</button>
      </div>
      <div id="panel-overview" role="tabpanel" aria-labelledby="tab-overview">
        <p>Every interactive control maintains 44px touch clearance, safe text escaping, and resilient keyboard navigation.</p>
      </div>
      <div id="panel-specs" role="tabpanel" aria-labelledby="tab-specs" hidden>
        <p>Layouts reflow smoothly across 320px, 390px, 768px, and 1440px screens without horizontal scroll overflow.</p>
      </div>
      <div id="panel-notes" role="tabpanel" aria-labelledby="tab-notes" hidden>
        <p>Network outages, empty responses, and negative numbers always surface clear inline feedback without crashing.</p>
      </div>
    </section>

    <section class="card" id="section-articles">
      <h2>Search Reference Articles</h2>
      <form id="clean-search-form" class="inline-form" novalidate>
        <input id="clean-search" name="q" type="search" placeholder="Filter articles..." aria-label="Filter reference articles">
        <button id="clean-search-btn" class="btn-primary" type="submit">Search</button>
      </form>
      <p id="clean-search-status" class="status-box" role="status" aria-live="polite">Showing 4 reference articles.</p>
      <ul id="clean-article-list" class="article-list">
        <li class="article-row">
          <span class="article-title">Authentication Tokens</span>
          <span class="article-meta">Security</span>
        </li>
        <li class="article-row">
          <span class="article-title">Webhook Retries</span>
          <span class="article-meta">Events</span>
        </li>
        <li class="article-row">
          <span class="article-title">Rate Limit Headers</span>
          <span class="article-meta">HTTP API</span>
        </li>
        <li class="article-row">
          <span class="article-title">Pagination Cursors</span>
          <span class="article-meta">HTTP API</span>
        </li>
      </ul>
    </section>

    <section class="card" id="section-estimator">
      <h2>Seat Cost Estimator</h2>
      <form id="clean-estimate-form" class="inline-form" novalidate>
        <input id="clean-qty" name="seats" type="number" value="2" aria-label="Seat count">
        <button id="clean-calc-btn" class="btn-secondary" type="submit">Estimate</button>
      </form>
      <p id="clean-estimate-status" class="status-box" role="status" aria-live="polite">Estimated monthly total: $48 for 2 seats.</p>
    </section>
  </main>

  <div id="clean-guide-modal" class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="clean-modal-title" hidden>
    <div class="modal-dialog">
      <h2 id="clean-modal-title">Quick Keyboard Guide</h2>
      <p id="clean-modal-note">Press Tab to move between actions, or press Escape at any time to dismiss this dialog cleanly.</p>
      <div class="modal-actions">
        <button id="clean-modal-ack" class="btn-secondary" type="button">Acknowledge</button>
        <button id="clean-modal-close" class="btn-primary" type="button">Close Guide</button>
      </div>
    </div>
  </div>

  <script>
    (function () {
      const FALLBACK_ARTICLES = [
        { title: "Authentication Tokens", section: "Security" },
        { title: "Webhook Retries", section: "Events" },
        { title: "Rate Limit Headers", section: "HTTP API" },
        { title: "Pagination Cursors", section: "HTTP API" }
      ];

      // Accessible navigation feedback so anchor clicks produce clear DOM state updates.
      const searchStatus = document.getElementById("clean-search-status");
      const estimateStatus = document.getElementById("clean-estimate-status");
      const navArticles = document.getElementById("nav-articles");
      const navEstimator = document.getElementById("nav-estimator");
      navArticles.addEventListener("click", function () {
        document.body.setAttribute("data-section", "articles");
      });
      navEstimator.addEventListener("click", function () {
        document.body.setAttribute("data-section", "estimator");
      });

      // Accessible tablist switching.
      const tabButtons = Array.from(document.querySelectorAll('[role="tab"]'));
      tabButtons.forEach(function (btn) {
        btn.addEventListener("click", function () {
          tabButtons.forEach(function (other) {
            const active = other === btn;
            other.setAttribute("aria-selected", active ? "true" : "false");
            const panelId = other.getAttribute("aria-controls");
            const panel = panelId ? document.getElementById(panelId) : null;
            if (panel) panel.hidden = !active;
          });
        });
      });

      // Accessible Escape-closable dialog with no keyboard focus trap.
      const openGuideBtn = document.getElementById("clean-open-guide");
      const modal = document.getElementById("clean-guide-modal");
      const ackBtn = document.getElementById("clean-modal-ack");
      const closeBtn = document.getElementById("clean-modal-close");
      const modalNote = document.getElementById("clean-modal-note");

      function openModal() {
        modal.hidden = false;
        modal.classList.add("is-open");
        closeBtn.focus();
      }

      function closeModal() {
        modal.classList.remove("is-open");
        modal.hidden = true;
        openGuideBtn.focus();
      }

      openGuideBtn.addEventListener("click", openModal);
      closeBtn.addEventListener("click", closeModal);
      ackBtn.addEventListener("click", function () {
        modalNote.textContent = "Checklist acknowledged. Press Escape or Close Guide to return.";
      });
      modal.addEventListener("click", function (event) {
        if (event.target === modal) closeModal();
      });
      document.addEventListener("keydown", function (event) {
        if (event.key === "Escape" && !modal.hidden) {
          closeModal();
        }
      });

      // Safe textContent-only rendering and resilient API fallback.
      const articleList = document.getElementById("clean-article-list");
      const searchForm = document.getElementById("clean-search-form");
      const searchInput = document.getElementById("clean-search");

      function renderArticles(items) {
        articleList.textContent = "";
        if (!items.length) {
          const emptyRow = document.createElement("li");
          emptyRow.className = "article-row";
          const emptyText = document.createElement("span");
          emptyText.className = "article-meta";
          emptyText.textContent = "No matching reference articles found.";
          emptyRow.appendChild(emptyText);
          articleList.appendChild(emptyRow);
          return;
        }
        items.forEach(function (item) {
          const li = document.createElement("li");
          li.className = "article-row";
          const title = document.createElement("span");
          title.className = "article-title";
          title.textContent = String(item.title || "Untitled");
          const meta = document.createElement("span");
          meta.className = "article-meta";
          meta.textContent = String(item.section || "Reference");
          li.appendChild(title);
          li.appendChild(meta);
          articleList.appendChild(li);
        });
      }

      function filterLocal(query) {
        const needle = query.trim().toLowerCase();
        if (!needle) return FALLBACK_ARTICLES;
        return FALLBACK_ARTICLES.filter(function (entry) {
          return (
            entry.title.toLowerCase().includes(needle) ||
            entry.section.toLowerCase().includes(needle)
          );
        });
      }

      searchForm.addEventListener("submit", async function (event) {
        event.preventDefault();
        const query = searchInput.value;
        const safeLabel = query.trim() ? 'Filtered results for "' + query.trim() + '".' : "Showing all reference articles.";
        const localMatches = filterLocal(query);
        renderArticles(localMatches);
        searchStatus.textContent = safeLabel;

        if (window.location.protocol !== "http:" && window.location.protocol !== "https:") {
          return;
        }
        try {
          const res = await fetch("/api/search?q=" + encodeURIComponent(query));
          if (!res.ok) {
            searchStatus.textContent = safeLabel + " Live index unavailable; showing local guide entries.";
            return;
          }
          const raw = await res.text();
          const parsed = raw ? JSON.parse(raw) : null;
          if (!parsed || !Array.isArray(parsed.items)) {
            searchStatus.textContent = safeLabel + " Live index returned empty data; showing local guide entries.";
            return;
          }
          renderArticles(parsed.items);
          searchStatus.textContent = safeLabel + " (" + parsed.items.length + " matched)";
        } catch (_err) {
          searchStatus.textContent = safeLabel + " Offline fallback active.";
        }
      });

      // Graceful numeric validation (handles negative, zero, empty, and huge numbers cleanly).
      const estimateForm = document.getElementById("clean-estimate-form");
      const qtyInput = document.getElementById("clean-qty");
      estimateForm.addEventListener("submit", function (event) {
        event.preventDefault();
        const rawVal = qtyInput.value.trim();
        const seats = Number(rawVal);
        if (!rawVal || !Number.isFinite(seats) || seats <= 0 || seats > 10000) {
          estimateStatus.textContent = "Please enter a positive seat count between 1 and 10,000.";
          return;
        }
        const rounded = Math.round(seats);
        const total = rounded * 24;
        estimateStatus.textContent = "Estimated monthly total: $" + total.toLocaleString("en-US") + " for " + rounded + " seat(s).";
      });
    })();
  </script>
</body>
</html>
"""


_HTML_BY_APP_ID: dict[str, str] = {
    "app1": _APP1_HTML,
    "app2": _APP2_HTML,
    "app3": _APP3_HTML,
    "app4": _APP4_HTML,
    "clean": _CLEAN_HTML,
}


def render_app_html(app_id: str) -> str:
    """Return the complete standalone HTML document for a testbed application."""
    key = app_id.lstrip("/")
    if key not in _HTML_BY_APP_ID:
        valid = ", ".join(sorted(_HTML_BY_APP_ID))
        raise KeyError(f"Unknown fuzzer testbed app {app_id!r}; expected one of: {valid}")
    return _HTML_BY_APP_ID[key]


def _render_index_html() -> str:
    items = "\n".join(
        f'<li><a href="{spec.route}">{spec.name} ({spec.route})</a> — {spec.stack_style}</li>'
        for spec in APP_SPECS
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>PixelCritic Local Fuzzer Testbed</title><link rel='icon' href='data:,'>"
        "</head><body><h1>PixelCritic Local Fuzzer Testbed</h1>"
        f"<ul>{items}</ul></body></html>"
    )


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class LocalFuzzerTestbed:
    """Zero-dependency local HTTP testbed serving 5 realistic web apps and JSON APIs.

    Usage:
        with LocalFuzzerTestbed() as bed:
            url = bed.url_for("/app1")
            ...
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._host = host
        self._requested_port = port
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._request_log: list[dict[str, Any]] = []

    def _record_request(self, method: str, path: str, status: int) -> None:
        with self._lock:
            self._request_log.append({"method": method, "path": path, "status": status})

    @property
    def request_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._request_log)

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("LocalFuzzerTestbed is not running; call start() or use a context manager.")
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self.port}"

    def url_for(self, route_or_app_id: str) -> str:
        """Build full http://127.0.0.1:<port>/... URL for an app ID or route path."""
        cleaned = route_or_app_id.strip()
        if not cleaned.startswith("/"):
            cleaned = "/" + cleaned
        return f"{self.base_url}{cleaned}"

    def app_urls(self) -> dict[str, str]:
        """Return mapping of app_id -> live local URL for all 5 testbed applications."""
        return {spec.app_id: self.url_for(spec.route) for spec in APP_SPECS}

    def start(self) -> LocalFuzzerTestbed:
        """Start the local HTTP server in a background daemon thread."""
        if self._server is not None:
            return self

        testbed = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_bytes(
                self,
                status: int,
                body: bytes,
                content_type: str,
                head_only: bool = False,
            ) -> None:
                testbed._record_request(self.command, self.path, status)
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head_only and body:
                    self.wfile.write(body)

            def _send_json(self, status: int, payload: Any, head_only: bool = False) -> None:
                raw = json.dumps(payload, sort_keys=True).encode("utf-8")
                self._send_bytes(status, raw, "application/json; charset=utf-8", head_only=head_only)

            def _dispatch(self, head_only: bool = False) -> None:
                parsed = urlparse(self.path)
                route = parsed.path
                query = parse_qs(parsed.query)

                if route == "/favicon.ico":
                    self._send_bytes(HTTPStatus.NO_CONTENT, b"", "image/x-icon", head_only=True)
                    return

                if route == "/":
                    self._send_bytes(
                        HTTPStatus.OK,
                        _render_index_html().encode("utf-8"),
                        "text/html; charset=utf-8",
                        head_only=head_only,
                    )
                    return

                if route in APP_SPECS_BY_ROUTE:
                    spec = APP_SPECS_BY_ROUTE[route]
                    html = _HTML_BY_APP_ID[spec.app_id].encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        html,
                        "text/html; charset=utf-8",
                        head_only=head_only,
                    )
                    return

                if route == "/api/dashboard":
                    self._send_json(HTTPStatus.OK, _DASHBOARD_PAYLOAD, head_only=head_only)
                    return

                if route == "/api/search":
                    q_val = (query.get("q") or [""])[0].strip()
                    needle = q_val.lower()
                    if needle:
                        items = [
                            doc
                            for doc in _SEARCH_DOCS
                            if needle in doc["title"].lower() or needle in doc["section"].lower()
                        ]
                    else:
                        items = list(_SEARCH_DOCS)
                    self._send_json(
                        HTTPStatus.OK,
                        {"query": q_val, "items": items},
                        head_only=head_only,
                    )
                    return

                if route == "/api/coupon":
                    code = (query.get("code") or [""])[0].strip().upper()
                    if not code and self.command == "POST":
                        length = int(self.headers.get("Content-Length") or "0")
                        if length > 0:
                            raw_body = self.rfile.read(min(length, 16384))
                            try:
                                body_json = json.loads(raw_body.decode("utf-8"))
                                if isinstance(body_json, dict):
                                    code = str(body_json.get("code", "")).strip().upper()
                            except (ValueError, UnicodeDecodeError):
                                code = ""
                    pct = _COUPONS.get(code, 0)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "code": code,
                            "valid": pct > 0,
                            "discount_pct": pct,
                        },
                        head_only=head_only,
                    )
                    return

                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "path": route},
                    head_only=head_only,
                )

            def do_GET(self) -> None:
                self._dispatch(head_only=False)

            def do_HEAD(self) -> None:
                self._dispatch(head_only=True)

            def do_POST(self) -> None:
                self._dispatch(head_only=False)

            def do_OPTIONS(self) -> None:
                testbed._record_request("OPTIONS", self.path, HTTPStatus.NO_CONTENT)
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Allow", "GET, HEAD, POST, OPTIONS")
                self.send_header("Content-Length", "0")
                self.end_headers()

        self._server = _ReusableThreadingHTTPServer((self._host, self._requested_port), _Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="pixelcritic-fuzzer-testbed",
            daemon=True,
        )
        self._thread.start()
        return self

    def close(self) -> None:
        """Stop the local HTTP server and join its background thread cleanly."""
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        if server is not None:
            try:
                server.shutdown()
            finally:
                server.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def __enter__(self) -> LocalFuzzerTestbed:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "APP_SPECS",
    "APP_SPECS_BY_ID",
    "APP_SPECS_BY_ROUTE",
    "AppSpec",
    "LocalFuzzerTestbed",
    "render_app_html",
]
