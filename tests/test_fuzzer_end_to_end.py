# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""End-to-end integration tests for pixelcritic fuzz runner, determinism, CLI, and MCP tool."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pixelcritic.cli import main as cli_main
from pixelcritic.fuzzer.runner import fuzz_target
from pixelcritic.fuzzer.types import FuzzConfig
from pixelcritic.mcp_server import pixelcritic_fuzz_app
from scripts.fuzz_benchmark import _load_fuzzer_apps_module


@pytest.fixture(scope="module")
def local_testbed():
    mod = _load_fuzzer_apps_module()
    with mod.LocalFuzzerTestbed() as tb:
        yield tb


def test_fuzz_target_clean_app_zero_false_positives(local_testbed, tmp_path: Path) -> None:
    """Clean accessible reference app must yield 0 false positives across states, inputs, viewports, chaos, and a11y."""
    res = fuzz_target(
        FuzzConfig(
            target=local_testbed.url_for("clean"),
            seed=42,
            viewports=("desktop", "mobile"),
            vectors=("states", "inputs", "viewports", "chaos", "a11y"),
            time_budget_s=20.0,
            out_dir=str(tmp_path / "clean_out"),
        )
    )
    assert res.states_explored >= 4
    assert res.actions_executed >= 20
    assert res.findings == (), f"Expected 0 FPs on /clean, got: {[f.title for f in res.findings]}"
    assert (tmp_path / "clean_out" / "report.html").is_file()
    assert (tmp_path / "clean_out" / "report.json").is_file()


def test_fuzz_target_is_100pct_deterministic_and_exploits_cartflow_and_shadowkit(
    local_testbed,
    tmp_path: Path,
) -> None:
    """Same seed must yield identical fingerprints across repeated runs and export runnable Python repros."""
    # Safe mode default must skip checkout-form mutations on /app2
    r_safe = fuzz_target(
        FuzzConfig(
            target=local_testbed.url_for("app2"),
            seed=42,
            viewports=("desktop",),
            vectors=("states", "inputs"),
            time_budget_s=10.0,
            out_dir=str(tmp_path / "app2_safe"),
        )
    )
    assert r_safe.findings == ()

    # Explicitly opting into local mutations on disposable localhost /app2 unlocks checkout bugs
    r1 = fuzz_target(
        FuzzConfig(
            target=local_testbed.url_for("app2"),
            seed=42,
            viewports=("desktop",),
            vectors=("states", "inputs"),
            safe_mode=False,
            allow_mutations=True,
            time_budget_s=20.0,
            out_dir=str(tmp_path / "app2_run1"),
        )
    )
    r2 = fuzz_target(
        FuzzConfig(
            target=local_testbed.url_for("app2"),
            seed=42,
            viewports=("desktop",),
            vectors=("states", "inputs"),
            safe_mode=False,
            allow_mutations=True,
            time_budget_s=20.0,
            out_dir=str(tmp_path / "app2_run2"),
        )
    )
    fps1 = sorted(f.fingerprint for f in r1.findings)
    fps2 = sorted(f.fingerprint for f in r2.findings)
    assert fps1 == fps2 and len(fps1) >= 3
    cats = {f.category for f in r1.findings}
    assert "uncaught_js_exception" in cats
    assert "dead_click_no_effect" in cats
    assert "visual_regression" in cats

    # Execute an exported Python repro test live against the running testbed and confirm it reproduces (fails)!
    js_finding = next(f for f in r1.findings if f.category == "uncaught_js_exception")
    assert js_finding.evidence_level == "reproduced"
    assert js_finding.repro_py_path and Path(js_finding.repro_py_path).is_file()
    proc = subprocess.run(
        [sys.executable, js_finding.repro_py_path],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0, "Generated repro test must fail against the unpatched buggy app!"
    assert "RangeError" in (proc.stdout + proc.stderr) or "AssertionError" in (proc.stdout + proc.stderr)

    # Shadow DOM app4: must pierce open Shadow DOM and exploit trapped/unclosable modal + mobile overflow
    r4 = fuzz_target(
        FuzzConfig(
            target=local_testbed.url_for("app4"),
            seed=42,
            viewports=("desktop", "mobile"),
            vectors=("states", "viewports", "a11y"),
            time_budget_s=15.0,
            out_dir=str(tmp_path / "app4_out"),
        )
    )
    cats4 = {f.category for f in r4.findings}
    assert "keyboard_focus_trap" in cats4
    assert "modal_unclosable" in cats4
    assert "visual_regression" in cats4


def test_cli_fuzz_and_mcp_fuzz_app_end_to_end(
    local_testbed,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI `pixelcritic fuzz` and MCP `pixelcritic_fuzz_app` must exploit DocSearch XSS + chaos cleanly."""
    out_dir = tmp_path / "cli_app3"
    rc = cli_main(
        [
            "fuzz",
            local_testbed.url_for("app3"),
            "--seed",
            "42",
            "--viewports",
            "desktop",
            "--vectors",
            "inputs,chaos",
            "--time-budget",
            "15",
            "--out",
            str(out_dir),
            "--fail-on",
            "critical",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 2
    assert payload["counts_by_severity"]["critical"] >= 2
    cats = {f["category"] for f in payload["findings"]}
    assert "xss_raw_html_reflection" in cats
    assert "uncaught_js_exception" in cats
    assert (out_dir / "report.html").is_file()
    assert (out_dir / "SUMMARY.md").is_file()

    # MCP tool invocation
    mcp_res = pixelcritic_fuzz_app(
        target=local_testbed.url_for("clean"),
        viewports=("desktop",),
        vectors=("states", "inputs", "a11y"),
        seed=42,
        time_budget_s=12.0,
    )
    assert mcp_res["total_findings"] == 0


def test_v22_multistep_bfs_reaches_depth2_hidden_bug(tmp_path: Path) -> None:
    """True stateful BFS (max_depth>=2) must unlock bugs only reachable after 2 sequential clicks."""
    html_file = tmp_path / "depth2.html"
    html_file.write_text(
        """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Depth 2 Flow</title></head>
<body style="font-family:sans-serif;padding:24px;">
  <h1>Wizard</h1>
  <button id="step1-btn" type="button">Open Step 2</button>
  <div id="step2-panel" hidden>
    <p>Step 2 Ready</p>
    <button id="step2-crash" type="button">Trigger Deep Bug</button>
  </div>
  <script>
    document.getElementById('step1-btn').addEventListener('click', () => {
      document.getElementById('step2-panel').hidden = false;
    });
    document.getElementById('step2-crash').addEventListener('click', () => {
      throw new Error('Depth2WizardCrash: unreachable at depth 1');
    });
  </script>
</body>
</html>
""",
        encoding="utf-8",
    )
    res = fuzz_target(
        FuzzConfig(
            target=str(html_file),
            seed=42,
            viewports=("desktop",),
            vectors=("states",),
            max_depth=3,
            time_budget_s=15.0,
            out_dir=str(tmp_path / "depth2_out"),
        )
    )
    assert res.max_depth_reached >= 2
    js_findings = [f for f in res.findings if f.category == "uncaught_js_exception"]
    assert js_findings, f"Expected depth-2 JS exception, got: {[f.title for f in res.findings]}"
    f = js_findings[0]
    assert "Depth2WizardCrash" in f.summary
    assert len(f.steps) >= 2
    assert f.evidence_level == "reproduced"
    assert f.repro_py_path and Path(f.repro_py_path).is_file()
    proc = subprocess.run(
        [sys.executable, f.repro_py_path],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0, "Exported depth-2 Python repro must fail against unpatched page!"


def test_v22_external_host_safety_refusal(tmp_path: Path) -> None:
    """Mutating mode on a non-localhost URL must be refused unless allow_external_host=True."""
    with pytest.raises(ValueError, match="--allow-external-host"):
        fuzz_target(
            FuzzConfig(
                target="https://example.com",
                safe_mode=False,
                allow_mutations=True,
                allow_external_host=False,
                out_dir=str(tmp_path / "refused"),
            )
        )


def test_v22_storage_state_authenticated_session(tmp_path: Path) -> None:
    """storage_state_path must inject auth cookies so logged-in-only bugs are discovered."""
    import http.server
    import socketserver
    import threading

    class _AuthHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            cookie = self.headers.get("Cookie", "")
            if "pc_session=gold_token" in cookie:
                body = (
                    "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Member Area</title></head>"
                    "<body style='font-family:sans-serif;padding:24px;'>"
                    "<h1>Authenticated Member Console</h1>"
                    "<button id='member-crash' type='button'>Inspect Billing Ledger</button>"
                    "<script>document.getElementById('member-crash').addEventListener('click',()=>{"
                    "throw new Error('AuthOnlyLedgerCrash: requires valid cookie');});</script>"
                    "</body></html>"
                )
            else:
                body = (
                    "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Login</title></head>"
                    "<body style='font-family:sans-serif;padding:24px;'><h1>Please Sign In</h1></body></html>"
                )
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with socketserver.TCPServer(("127.0.0.1", 0), _AuthHandler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/"
            unauth = fuzz_target(
                FuzzConfig(
                    target=url,
                    seed=42,
                    viewports=("desktop",),
                    vectors=("states",),
                    time_budget_s=10.0,
                    out_dir=str(tmp_path / "unauth_out"),
                )
            )
            assert unauth.findings == ()

            storage_path = tmp_path / "storage_state.json"
            storage_path.write_text(
                json.dumps(
                    {
                        "cookies": [
                            {
                                "name": "pc_session",
                                "value": "gold_token",
                                "domain": "127.0.0.1",
                                "path": "/",
                                "expires": -1,
                                "httpOnly": False,
                                "secure": False,
                                "sameSite": "Lax",
                            }
                        ],
                        "origins": [],
                    }
                ),
                encoding="utf-8",
            )
            authed = fuzz_target(
                FuzzConfig(
                    target=url,
                    seed=42,
                    viewports=("desktop",),
                    vectors=("states",),
                    storage_state_path=str(storage_path),
                    time_budget_s=15.0,
                    out_dir=str(tmp_path / "authed_out"),
                )
            )
            js_findings = [f for f in authed.findings if f.category == "uncaught_js_exception"]
            assert js_findings, "Authenticated session must reach AuthOnlyLedgerCrash"
            assert "AuthOnlyLedgerCrash" in js_findings[0].summary
            assert js_findings[0].evidence_level == "reproduced"
        finally:
            httpd.shutdown()


def test_v22_safe_mode_blocks_localhost_http_mutations_by_default(tmp_path: Path) -> None:
    """Default safe_mode=True must block POST mutations on localhost too; explicit opt-in allows them."""
    import http.server
    import socketserver
    import threading

    mutations_received: list[tuple[str, str]] = []

    class _LocalMutateHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            body = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Localhost Mutation Safety Test</title>
  <style>
    body { font-family: system-ui, sans-serif; padding: 24px; background: #ffffff; color: #111827; }
    button { padding: 10px 16px; font-size: 15px; cursor: pointer; }
    input { padding: 8px 10px; font-size: 15px; }
  </style>
</head>
<body>
  <h1>Preferences Workspace</h1>
  <form id="note-form" method="post" action="/api/mutate">
    <label for="note-title">Note Title</label>
    <input id="note-title" name="title" type="text" value="Hello" />
    <button id="note-save" type="submit">Save Note</button>
  </form>
  <button id="sync-btn" type="button">Sync Preferences</button>
  <div id="sync-status">idle</div>
  <script>
    document.getElementById('sync-btn').addEventListener('click', async () => {
      try {
        const r = await fetch('/api/mutate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: 'sync' }),
        });
        document.getElementById('sync-status').textContent = 'status:' + r.status;
      } catch (_e) {
        document.getElementById('sync-status').textContent = 'err';
      }
    });
  </script>
</body>
</html>""".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 0:
                self.rfile.read(length)
            mutations_received.append(("POST", self.path))
            resp = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    class _ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    with _ThreadingServer(("127.0.0.1", 0), _LocalMutateHandler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/"

            # 1. Default safe_mode=True must enforce network-level mutation blocking on localhost
            mutations_received.clear()
            res_safe = fuzz_target(
                FuzzConfig(
                    target=url,
                    seed=42,
                    viewports=("desktop",),
                    vectors=("states", "inputs"),
                    max_inputs_per_field=2,
                    time_budget_s=15.0,
                    out_dir=str(tmp_path / "localhost_safe_out"),
                )
            )
            assert len(mutations_received) == 0, (
                f"Default safe_mode=True leaked localhost mutations: {mutations_received}"
            )
            assert res_safe.blocked_mutations >= 1, (
                f"Expected blocked_mutations >= 1 under safe_mode=True, got {res_safe.blocked_mutations}"
            )
            assert not any(
                f.category in ("console_error", "http_5xx_crash") for f in res_safe.findings
            ), f"Safe-mode 403 must be suppressed cleanly, got: {[f.title for f in res_safe.findings]}"

            # 2. Explicit safe_mode=False, allow_mutations=True permits localhost POST mutations
            mutations_received.clear()
            res_mut = fuzz_target(
                FuzzConfig(
                    target=url,
                    seed=42,
                    viewports=("desktop",),
                    vectors=("states", "inputs"),
                    safe_mode=False,
                    allow_mutations=True,
                    max_inputs_per_field=2,
                    time_budget_s=15.0,
                    out_dir=str(tmp_path / "localhost_mut_out"),
                )
            )
            assert len(mutations_received) >= 1, (
                "Explicit safe_mode=False, allow_mutations=True must permit localhost POST mutations"
            )
            assert res_mut.blocked_mutations == 0
        finally:
            httpd.shutdown()


def test_v22_bfs_explores_inside_accessible_closable_modal(tmp_path: Path) -> None:
    """BFS must inspect & enqueue controls inside a working accessible <dialog> BEFORE a11y probe closes it."""
    html_file = tmp_path / "accessible_modal.html"
    html_file.write_text(
        """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Accessible Modal BFS Test</title>
  <style>
    body { font-family: system-ui, sans-serif; padding: 24px; background: #ffffff; color: #111827; }
    button { padding: 10px 16px; font-size: 15px; cursor: pointer; }
    dialog { padding: 24px; border: 1px solid #cbd5e1; border-radius: 8px; }
  </style>
</head>
<body>
  <h1>Workspace</h1>
  <button id="open-modal-btn" type="button">Open Preferences</button>
  <dialog id="prefs-dialog" aria-label="Preferences">
    <h2>Preferences</h2>
    <p>Press Escape or Close to dismiss.</p>
    <button id="modal-deep-crash" type="button">Run Diagnostics</button>
    <button id="close-modal-btn" type="button">Close</button>
  </dialog>
  <script>
    const dlg = document.getElementById('prefs-dialog');
    document.getElementById('open-modal-btn').addEventListener('click', () => {
      dlg.showModal();
    });
    document.getElementById('close-modal-btn').addEventListener('click', () => {
      dlg.close();
    });
    document.getElementById('modal-deep-crash').addEventListener('click', () => {
      throw new Error('InsideAccessibleModalCrash: depth-2 modal trigger failed');
    });
  </script>
</body>
</html>
""",
        encoding="utf-8",
    )
    res = fuzz_target(
        FuzzConfig(
            target=str(html_file),
            seed=42,
            viewports=("desktop",),
            vectors=("states", "a11y"),
            max_depth=3,
            time_budget_s=15.0,
            out_dir=str(tmp_path / "accessible_modal_out"),
        )
    )
    assert res.max_depth_reached >= 2, (
        f"Expected BFS to descend inside accessible modal (depth >= 2), reached {res.max_depth_reached}"
    )
    js_findings = [f for f in res.findings if f.category == "uncaught_js_exception"]
    assert js_findings, (
        f"Expected InsideAccessibleModalCrash inside accessible <dialog>, got: {[f.title for f in res.findings]}"
    )
    crash = next((f for f in js_findings if "InsideAccessibleModalCrash" in f.summary), None)
    assert crash is not None, f"Missing InsideAccessibleModalCrash in {[f.summary for f in js_findings]}"
    assert len(crash.steps) >= 2
    assert crash.evidence_level == "reproduced"
    assert not any(
        f.category in ("modal_unclosable", "keyboard_focus_trap") for f in res.findings
    ), f"Accessible closable <dialog> must not raise a11y FPs: {[f.title for f in res.findings]}"

