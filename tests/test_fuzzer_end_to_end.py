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
    r1 = fuzz_target(
        FuzzConfig(
            target=local_testbed.url_for("app2"),
            seed=42,
            viewports=("desktop",),
            vectors=("states", "inputs"),
            time_budget_s=15.0,
            out_dir=str(tmp_path / "app2_run1"),
        )
    )
    r2 = fuzz_target(
        FuzzConfig(
            target=local_testbed.url_for("app2"),
            seed=42,
            viewports=("desktop",),
            vectors=("states", "inputs"),
            time_budget_s=15.0,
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
