# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Live Playwright integration tests for runtime loop, CLI, MCP server, and launch integrations."""

from __future__ import annotations

import functools
import http.server
import io
import json
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from pixelcritic.bench.templates import render_template
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.runtime.backends import CallableBackend
from pixelcritic.schema import AuditScores, CSSPatch, DefectItem, PixelCriticOutput

REPO_ROOT = Path(__file__).resolve().parent.parent


def _inject_style(html: str, css: str) -> str:
    return html.replace("</head>", f"<style>{css}</style></head>", 1)


@pytest.fixture(scope="module")
def browser_pool() -> BrowserPool:
    """Single-worker persistent Chromium pool to keep test overhead lightweight."""
    pool = BrowserPool(num_workers=1, timeout_ms=10000)
    try:
        yield pool
    finally:
        pool.close()


@pytest.fixture(scope="module")
def sample_html_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base_dir = tmp_path_factory.mktemp("pc_pages")
    clean_html = render_template("synth_saas_pricing", 0)
    faulty_contrast_html = _inject_style(
        clean_html,
        "section.pc-hero-split p { color: #e2dfd8; }",
    )
    faulty_overflow_html = _inject_style(
        clean_html,
        "section.pc-hero-split { width: 1760px; max-width: none; }",
    )

    clean_path = base_dir / "clean.html"
    faulty_contrast_path = base_dir / "faulty_contrast.html"
    faulty_overflow_path = base_dir / "faulty_overflow.html"

    clean_path.write_text(clean_html, encoding="utf-8")
    faulty_contrast_path.write_text(faulty_contrast_html, encoding="utf-8")
    faulty_overflow_path.write_text(faulty_overflow_html, encoding="utf-8")

    return {
        "dir": base_dir,
        "clean": clean_path,
        "faulty_contrast": faulty_contrast_path,
        "faulty_overflow": faulty_overflow_path,
    }


@pytest.fixture(scope="module")
def local_http_url(sample_html_files: dict[str, Path]) -> str:
    """Serve sample HTML files over a real local HTTP server on 127.0.0.1."""
    serve_dir = str(sample_html_files["dir"])

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    handler = functools.partial(_QuietHandler, directory=serve_dir)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 1. Runtime Closed-Loop Engine (pixelcritic/runtime/loop.py)
# ---------------------------------------------------------------------------


def test_audit_target_clean_template(
    browser_pool: BrowserPool,
    sample_html_files: dict[str, Path],
    tmp_path: Path,
) -> None:
    from pixelcritic.runtime.loop import audit_target

    out_dir = tmp_path / "clean_ann"
    result = audit_target(
        sample_html_files["clean"],
        viewports=("desktop", "mobile"),
        mode="FAST",
        backend=None,
        use_oracle_fallback=True,
        verify_fix=True,
        annotate_dir=out_dir,
        pool=browser_pool,
    )

    assert result.verdict == "clean"
    assert result.defects == []
    assert len(result.reports) == 2
    for rep in result.reports:
        assert rep.verdict == "clean"
        assert rep.defects == []
        assert rep.dom_bytes <= 2048
        assert rep.scores["visual_craft"] >= 8.5
        assert rep.scores["usability_a11y"] >= 8.5
        assert rep.scores["anti_slop"] >= 8.5

    # Annotated PNGs and JSON report must be written cleanly.
    for vp in ("desktop", "mobile"):
        png_path = out_dir / f"{vp}_before_annotated.png"
        assert png_path.is_file()
        assert png_path.stat().st_size > 1000
        with Image.open(png_path) as img:
            assert img.format == "PNG"
    report_path = out_dir / "report.json"
    assert report_path.is_file()
    report_json = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_json["verdict"] == "clean"
    assert report_json["defects"] == []


def test_audit_target_faulty_page_verifies_fix_and_writes_before_after_pngs(
    browser_pool: BrowserPool,
    sample_html_files: dict[str, Path],
    tmp_path: Path,
) -> None:
    from pixelcritic.runtime.loop import audit_target, format_css_diff

    out_dir = tmp_path / "faulty_ann"
    result = audit_target(
        sample_html_files["faulty_contrast"],
        viewports=("desktop",),
        mode="FAST",
        backend=None,
        use_oracle_fallback=True,
        verify_fix=True,
        annotate_dir=out_dir,
        pool=browser_pool,
    )

    assert result.verdict == "broken"
    assert len(result.defects) >= 1
    assert any(d.category == "wcag_contrast_fail" for d in result.defects)
    assert result.verified_fix is True
    assert result.full_page_fixed is True

    rep = result.reports[0]
    assert rep.verification is not None
    assert rep.verification["passed"] is True
    assert rep.verification["full_page_fixed"] is True
    assert rep.verification["anti_hack"]["passed"] is True

    before_png = out_dir / "desktop_before_annotated.png"
    after_png = out_dir / "desktop_after_fixed.png"
    report_json_path = out_dir / "report.json"

    assert before_png.is_file() and before_png.stat().st_size > 1000
    assert after_png.is_file() and after_png.stat().st_size > 1000
    assert report_json_path.is_file()

    with Image.open(before_png) as b_img, Image.open(after_png) as a_img:
        assert b_img.format == "PNG"
        assert a_img.format == "PNG"
        assert b_img.size == (1440, 900)
        assert a_img.size == (1440, 900)
    assert before_png.read_bytes() != after_png.read_bytes()

    css_diff = format_css_diff(result.defects)
    assert "{" in css_diff and "}" in css_diff
    assert "color:" in css_diff

    # Round-trip JSON serialization must succeed cleanly.
    payload = result.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["verdict"] == "broken"
    assert decoded["verified_fix"] is True


def test_audit_target_with_callable_backend_and_live_verification(
    browser_pool: BrowserPool,
    sample_html_files: dict[str, Path],
) -> None:
    from pixelcritic.runtime.loop import audit_target

    canned = PixelCriticOutput.from_unsorted(
        scores=AuditScores(visual_craft=6.5, usability_a11y=4.5, anti_slop=9.0),
        defects=[
            DefectItem(
                id="d1",
                category="horizontal_overflow",
                severity="critical",
                viewport="desktop",
                bbox_1000=(0, 80, 1000, 420),
                selector="section.pc-hero-split",
                explanation="Hero split exceeds viewport width at 1760px.",
                css_patch=CSSPatch(
                    selector="section.pc-hero-split",
                    declarations={"width": "auto", "max-width": "100%"},
                ),
            )
        ],
    )
    backend = CallableBackend(
        fn=lambda _req: (canned.model_dump_json(), 0.0),
        model_id="mock-pixelcritic-4b",
        runtime_label="unit-mock",
    )

    result = audit_target(
        sample_html_files["faulty_overflow"],
        viewports=("desktop",),
        mode="FAST",
        backend=backend,
        verify_fix=True,
        pool=browser_pool,
    )
    assert result.verdict == "broken"
    assert result.verified_fix is True
    assert result.full_page_fixed is True
    assert result.reports[0].source == "mock-pixelcritic-4b"


def test_audit_target_canonicalizes_unsorted_defects_and_prunes_regressing_patch(
    browser_pool: BrowserPool,
    sample_html_files: dict[str, Path],
) -> None:
    """Live runtime must recover valid unsorted/verdict-mismatched JSON and prune regressing patches."""
    from pixelcritic.runtime.loop import audit_target

    # Deliberately unsorted (y1=400 before y1=100) + mismatched verdict + 1 regressing contrast patch
    raw_payload = json.dumps(
        {
            "verdict": "needs_polish",
            "scores": {"visual_craft": 6.5, "usability_a11y": 4.5, "anti_slop": 9.0},
            "defects": [
                {
                    "id": "d1",
                    "category": "cramped_spacing_or_dead_void",
                    "severity": "major",
                    "viewport": "desktop",
                    "bbox_1000": [0, 400, 500, 600],
                    "selector": "section.pc-hero-split p",
                    "explanation": "Spurious patch that breaks text contrast.",
                    "css_patch": {
                        "selector": "section.pc-hero-split p",
                        "declarations": {"color": "#f6f5f2"},
                    },
                },
                {
                    "id": "d2",
                    "category": "horizontal_overflow",
                    "severity": "critical",
                    "viewport": "desktop",
                    "bbox_1000": [0, 80, 1000, 420],
                    "selector": "section.pc-hero-split",
                    "explanation": "Hero split exceeds viewport width at 1760px.",
                    "css_patch": {
                        "selector": "section.pc-hero-split",
                        "declarations": {"width": "auto", "max-width": "100%"},
                    },
                },
            ],
        }
    )
    backend = CallableBackend(
        fn=lambda _req: (raw_payload, 0.0),
        model_id="mock-unsorted-4b",
        runtime_label="unit-mock",
    )

    result = audit_target(
        sample_html_files["faulty_overflow"],
        viewports=("desktop",),
        mode="FAST",
        backend=backend,
        verify_fix=True,
        pool=browser_pool,
    )
    assert result.reports[0].parse_ok is True
    assert result.verdict == "broken"
    assert result.verified_fix is True
    assert result.reports[0].verification is not None
    assert result.reports[0].verification["anti_hack"]["passed"] is True
    assert "#f6f5f2" not in result.css_diff
    assert "max-width: 100%" in result.css_diff


# ---------------------------------------------------------------------------
# 2. CLI Subcommands (pixelcritic/cli.py)
# ---------------------------------------------------------------------------


def test_cli_audit_clean_and_broken_exit_codes_and_annotations(
    sample_html_files: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from pixelcritic.cli import main

    # Clean page -> exit 0
    rc_clean = main(
        [
            "audit",
            str(sample_html_files["clean"]),
            "--viewport",
            "desktop",
            "--mode",
            "fast",
            "--backend",
            "oracle",
            "--fail-on",
            "broken",
            "--json",
        ]
    )
    out_clean = capsys.readouterr().out
    assert rc_clean == 0
    clean_payload = json.loads(out_clean)
    assert clean_payload["verdict"] == "clean"
    assert clean_payload["defects"] == []

    # Broken page with --fail-on broken -> exit 2 + annotated before/after PNGs
    ann_dir = tmp_path / "cli_ann"
    rc_broken = main(
        [
            "audit",
            str(sample_html_files["faulty_contrast"]),
            "--viewport",
            "desktop",
            "--mode",
            "fast",
            "--backend",
            "oracle",
            "--verify-fix",
            "--annotate",
            str(ann_dir),
            "--fail-on",
            "broken",
            "--json",
        ]
    )
    out_broken = capsys.readouterr().out
    assert rc_broken == 2
    broken_payload = json.loads(out_broken)
    assert broken_payload["verdict"] == "broken"
    assert broken_payload["verified_fix"] is True
    assert (ann_dir / "desktop_before_annotated.png").is_file()
    assert (ann_dir / "desktop_after_fixed.png").is_file()
    assert (ann_dir / "report.json").is_file()


def test_cli_prune_respects_2kb_budget_and_drop_flags(
    sample_html_files: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    from pixelcritic.cli import main

    rc = main(
        [
            "prune",
            str(sample_html_files["faulty_contrast"]),
            "--viewport",
            "desktop",
        ]
    )
    out = capsys.readouterr().out.strip()
    assert rc == 0
    assert len(out.encode("utf-8")) <= 2048
    parsed = json.loads(out)
    assert parsed["vp"]["k"] == "desktop"
    assert any("f" in el for el in parsed["els"])

    rc_drop = main(
        [
            "prune",
            str(sample_html_files["faulty_contrast"]),
            "--viewport",
            "desktop",
            "--drop-flags",
        ]
    )
    out_drop = capsys.readouterr().out.strip()
    assert rc_drop == 0
    assert len(out_drop.encode("utf-8")) <= 2048
    parsed_drop = json.loads(out_drop)
    assert all("f" not in el for el in parsed_drop["els"])


def test_cli_verify_accepts_real_fix_and_rejects_vanishing_display_none_cheat(
    sample_html_files: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    from pixelcritic.cli import main

    # 1. Valid contrast fix -> passes (exit 0)
    good_patch = json.dumps(
        [{"selector": "section.pc-hero-split p", "declarations": {"color": "#111827"}}]
    )
    rc_ok = main(
        [
            "verify",
            str(sample_html_files["faulty_contrast"]),
            "--css-json",
            good_patch,
            "--viewport",
            "desktop",
        ]
    )
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    data_ok = json.loads(out_ok)
    assert data_ok["passed"] is True
    assert data_ok["anti_hack"]["passed"] is True

    # 2. Vanishing display: none cheat -> rejected (exit 2)
    cheat_patch = json.dumps(
        [{"selector": "section.pc-hero-split p", "declarations": {"display": "none"}}]
    )
    rc_cheat = main(
        [
            "verify",
            str(sample_html_files["faulty_contrast"]),
            "--css-json",
            cheat_patch,
            "--viewport",
            "desktop",
        ]
    )
    out_cheat = capsys.readouterr().out
    assert rc_cheat == 2
    data_cheat = json.loads(out_cheat)
    assert data_cheat["passed"] is False
    assert data_cheat["anti_hack"]["passed"] is False
    assert any("vanishing_cheat" in v for v in data_cheat["anti_hack"]["violations"])


def test_cli_bench_delegates_to_evaluator(
    sample_html_files: dict[str, Path],
    tmp_path: Path,
) -> None:
    from pixelcritic.cli import main

    # Create a tiny valid 1-case manifest + prediction JSONL
    img_path = tmp_path / "case1.jpg"
    img = Image.new("RGB", (896, 560), (245, 245, 240))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    img_path.write_bytes(buf.getvalue())

    clean_gt = PixelCriticOutput.from_unsorted(
        scores=AuditScores(visual_craft=9.2, usability_a11y=9.5, anti_slop=9.4),
        defects=[],
    )
    manifest = {
        "version": "1.0-test",
        "cases": [
            {
                "case_id": "test_clean_001",
                "partition": "P3",
                "family_id": "test_fam",
                "viewport": "desktop",
                "html_path": str(sample_html_files["clean"]),
                "image_path": str(img_path),
                "dom_json": '{"vp":{"k":"desktop","w":1440,"h":900},"meta":{},"els":[]}',
                "gt_output": clean_gt.model_dump(),
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    preds_path = tmp_path / "preds.jsonl"
    preds_path.write_text(
        json.dumps(
            {
                "case_id": "test_clean_001",
                "raw_text": clean_gt.model_dump_json(),
                "latency_ms": 120.0,
                "cost_usd": 0.0,
                "model_id": "test-model",
                "error": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "summary.json"
    out_md = tmp_path / "leaderboard.md"
    rc = main(
        [
            "bench",
            "--manifest",
            str(manifest_path),
            "--predictions",
            str(preds_path),
            "--out",
            str(out_json),
            "--markdown-out",
            str(out_md),
            "--no-playwright",
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["clean_specificity"] == 1.0
    assert "test-model" in out_md.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. MCP Server Tools (pixelcritic/mcp_server.py)
# ---------------------------------------------------------------------------


def test_mcp_all_four_tools_end_to_end(
    sample_html_files: dict[str, Path],
    local_http_url: str,
    tmp_path: Path,
) -> None:
    from pixelcritic.mcp_server import (
        create_mcp_server,
        pixelcritic_audit_html,
        pixelcritic_audit_url,
        pixelcritic_prune_dom,
        pixelcritic_verify_css_patch,
    )

    # Server factory works gracefully even without optional mcp/fastmcp extras
    server = create_mcp_server()
    assert server is not None

    # 1. pixelcritic_audit_html (faulty page with verify_fix + annotate_dir)
    ann_dir = tmp_path / "mcp_ann"
    html_res = pixelcritic_audit_html(
        html_path=str(sample_html_files["faulty_contrast"]),
        viewports=["desktop"],
        mode="FAST",
        verify_fix=True,
        annotate_dir=str(ann_dir),
    )
    assert html_res["verdict"] == "broken"
    assert html_res["verified_fix"] is True
    assert (ann_dir / "desktop_before_annotated.png").is_file()
    assert (ann_dir / "desktop_after_fixed.png").is_file()

    # 2. pixelcritic_audit_url against a REAL local 127.0.0.1 HTTP server
    url_clean = pixelcritic_audit_url(
        url=f"{local_http_url}/clean.html",
        viewports=["desktop"],
        mode="FAST",
        verify_fix=True,
    )
    assert url_clean["target_type"] == "url"
    assert url_clean["verdict"] == "clean"
    assert url_clean["defects"] == []

    url_faulty = pixelcritic_audit_url(
        url=f"{local_http_url}/faulty_overflow.html",
        viewports=["desktop"],
        mode="FAST",
        verify_fix=True,
    )
    assert url_faulty["verdict"] == "broken"
    assert url_faulty["verified_fix"] is True
    assert any(d["category"] == "horizontal_overflow" for d in url_faulty["defects"])

    # 3. pixelcritic_verify_css_patch (passes real fix, rejects display:none cheat)
    ver_ok = pixelcritic_verify_css_patch(
        url_or_path=f"{local_http_url}/faulty_overflow.html",
        css_patches=[
            {"selector": "section.pc-hero-split", "declarations": {"width": "auto", "max-width": "100%"}}
        ],
        viewport="desktop",
    )
    assert ver_ok["passed"] is True
    assert ver_ok["anti_hack"]["passed"] is True

    ver_cheat = pixelcritic_verify_css_patch(
        url_or_path=str(sample_html_files["faulty_contrast"]),
        css_patches=[
            {"selector": "section.pc-hero-split p", "declarations": {"display": "none"}}
        ],
        viewport="desktop",
    )
    assert ver_cheat["passed"] is False
    assert ver_cheat["anti_hack"]["passed"] is False

    # 4. pixelcritic_prune_dom (<=2KB, drop_flags supported, works on URL & file)
    pruned = pixelcritic_prune_dom(
        url_or_path=f"{local_http_url}/faulty_contrast.html",
        viewport="desktop",
        drop_flags=True,
    )
    assert pruned["bytes"] <= 2048
    assert len(pruned["dom_json"].encode("utf-8")) <= 2048
    assert pruned["dom"]["vp"]["k"] == "desktop"
    assert all("f" not in el for el in pruned["dom"]["els"])

    # 5. FastMCP registration contract (works with any FastMCP-compatible class)
    class _FakeFastMCP:
        def __init__(self, name: str) -> None:
            self.name = name
            self.registered: dict[str, Any] = {}

        def tool(self):
            def _dec(fn):
                self.registered[fn.__name__] = fn
                return fn

            return _dec

    fake_mcp = create_mcp_server(fastmcp_cls=_FakeFastMCP)
    assert fake_mcp.name == "pixelcritic"
    assert set(fake_mcp.registered.keys()) == {
        "pixelcritic_audit_url",
        "pixelcritic_audit_html",
        "pixelcritic_diff_baseline",
        "pixelcritic_fuzz_app",
        "pixelcritic_verify_css_patch",
        "pixelcritic_prune_dom",
    }


def test_live_url_audit_preserves_browser_pool_offline_guard(
    browser_pool: BrowserPool,
    local_http_url: str,
) -> None:
    """Auditing a live HTTP URL must use a temporary context and keep BrowserPool offline-guarded."""
    from playwright.sync_api import Error as PlaywrightError

    from pixelcritic.runtime.loop import audit_target

    url_res = audit_target(
        f"{local_http_url}/clean.html",
        viewports=("desktop",),
        mode="FAST",
        use_oracle_fallback=True,
        verify_fix=True,
        pool=browser_pool,
    )
    assert url_res.verdict == "clean"

    # Confirm the pool's warm offline context still blocks direct http:// navigation.
    def _attempt_external(page):
        return page.goto(f"{local_http_url}/clean.html", wait_until="load", timeout=3000)

    with pytest.raises(PlaywrightError):
        browser_pool.run(_attempt_external, viewport="desktop")


def test_cli_human_output_and_verify_from_json_file(
    sample_html_files: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from pixelcritic.cli import main

    rc = main(
        [
            "audit",
            str(sample_html_files["faulty_contrast"]),
            "--viewport",
            "desktop",
            "--backend",
            "oracle",
            "--verify-fix",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "PixelCritic Audit [BROKEN]" in out
    assert "Playwright Verify: PASS" in out
    assert "Suggested CSS Patch:" in out

    patch_file = tmp_path / "patch.json"
    patch_file.write_text(
        json.dumps(
            [{"selector": "section.pc-hero-split p", "declarations": {"color": "#111827"}}]
        ),
        encoding="utf-8",
    )
    rc_file = main(
        [
            "verify",
            str(sample_html_files["faulty_contrast"]),
            "--css-json",
            str(patch_file),
            "--viewport",
            "desktop",
        ]
    )
    out_file = capsys.readouterr().out
    assert rc_file == 0
    assert json.loads(out_file)["passed"] is True


# ---------------------------------------------------------------------------
# 4. Launch Integrations (Ollama Modelfile & GitHub Action YAML)
# ---------------------------------------------------------------------------


def test_ollama_modelfile_is_valid_and_matches_blueprint() -> None:
    modelfile = REPO_ROOT / "integrations" / "ollama" / "Modelfile"
    assert modelfile.is_file(), f"Missing {modelfile}"
    text = modelfile.read_text(encoding="utf-8")
    assert "FROM ./pixelcritic-4b-Q4_K_M.gguf" in text
    assert "ADAPTER ./mmproj-pixelcritic-4b-f16.gguf" in text
    assert "PARAMETER temperature 0.0" in text
    assert "PARAMETER num_ctx 4096" in text
    assert "SYSTEM" in text
    assert "PixelCritic" in text


def test_github_action_yaml_parses_cleanly_and_has_required_contract() -> None:
    action_path = REPO_ROOT / "integrations" / "github-action" / "action.yml"
    assert action_path.is_file(), f"Missing {action_path}"
    data = yaml.safe_load(action_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert data["name"] == "PixelCritic Visual QA"
    assert "inputs" in data and "target" in data["inputs"]
    assert "outputs" in data and "verdict" in data["outputs"]
    assert data["runs"]["using"] == "composite"
    steps = data["runs"]["steps"]
    assert isinstance(steps, list) and len(steps) >= 3
    joined = json.dumps(steps)
    assert "--verify-fix" in joined
    assert "--annotate" in joined
    assert "visual_craft" in joined
    assert "anti_slop" in joined


# ---------------------------------------------------------------------------
# 5. Astra-Pivot End-to-End Integration (Auto-Repair, Grounding, Baseline, Repo Map)
# ---------------------------------------------------------------------------


def test_audit_target_deterministic_repairs_siblings_and_separates_non_css_404(
    browser_pool: BrowserPool,
    tmp_path: Path,
) -> None:
    """Deterministic audit must verify plain CSS byte-for-byte, fix sibling chips, preserve CTA, and flag 404 assets."""
    from pixelcritic.runtime.loop import audit_target

    html = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>
  body { margin: 0; font-family: system-ui, sans-serif; background: #fff; color: #111827; padding: 16px; }
  .chip-row { display: flex; gap: 6px; margin-bottom: 16px; }
  .size-chip { width: 28px; height: 26px; font-size: 11px; border: 1px solid #d1d5db; background: #f9fafb; color: #111827; }
  .primary-cta { display: block; width: 100%; height: 52px; background: #111827; color: #fff; border: none; font-size: 16px; }
  .hero-shot { width: 320px; height: 180px; display: block; margin-top: 16px; }
</style></head>
<body>
  <main>
    <h1>Veloce Espresso</h1>
    <div class="chip-row">
      <button class="size-chip">S</button>
      <button class="size-chip">M</button>
      <button class="size-chip">L</button>
      <button class="size-chip">XL</button>
    </div>
    <button class="primary-cta">Complete Order</button>
    <img class="hero-shot" src="missing-hero-404.png" alt="Espresso machine">
  </main>
</body></html>"""
    page_path = tmp_path / "checkout.html"
    page_path.write_text(html, encoding="utf-8")

    result = audit_target(
        page_path,
        viewports=("mobile",),
        mode="FAST",
        backend=None,
        use_oracle_fallback=True,
        verify_fix=True,
        pool=browser_pool,
    )
    rep = result.reports[0]
    assert rep.verification is not None
    assert rep.verification["anti_hack"]["passed"] is True
    assert rep.verification["full_css_fixed"] is True
    assert rep.verification["force_important"] is False
    assert rep.verification["verified_css"] == rep.css_diff
    assert "!important" not in rep.css_diff
    assert "object-fit" not in rep.css_diff
    assert len(rep.non_css_defects) == 1
    assert rep.non_css_defects[0]["fix_type"] == "asset_or_markup"
    assert "missing-hero-404.png" in rep.non_css_defects[0]["src"]


def test_audit_target_vlm_grounding_rejects_fabricated_selectors_and_404_css(
    browser_pool: BrowserPool,
    tmp_path: Path,
) -> None:
    """VLM runtime output must drop zero-match/h1:0 hallucinations and 404 object-fit patches before verify."""
    from pixelcritic.runtime.loop import audit_target

    html = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>
  body { margin: 0; font-family: system-ui, sans-serif; background: #fff; color: #111827; padding: 20px; }
  .hero-shot { width: 320px; height: 180px; display: block; }
  .faint-note { color: #e5e7eb; }
</style></head>
<body>
  <main>
    <p class="faint-note">Readable status text</p>
    <img class="hero-shot" src="does-not-exist-404.jpg" alt="Missing shot">
  </main>
</body></html>"""
    page_path = tmp_path / "hn_and_404.html"
    page_path.write_text(html, encoding="utf-8")

    hallucinated_payload = json.dumps(
        {
            "verdict": "broken",
            "scores": {"visual_craft": 4.0, "usability_a11y": 4.0, "anti_slop": 8.0},
            "defects": [
                {
                    "id": "d1",
                    "category": "z_index_occlusion",
                    "severity": "critical",
                    "viewport": "desktop",
                    "bbox_1000": [0, 0, 1000, 120],
                    "selector": "header.pc-header",
                    "explanation": "Sticky header occludes h1 by 92% on initial load.",
                    "css_patch": {
                        "selector": "header.pc-header",
                        "declarations": {"position": "static"},
                    },
                },
                {
                    "id": "d2",
                    "category": "broken_or_unmatted_image",
                    "severity": "critical",
                    "viewport": "desktop",
                    "bbox_1000": [10, 140, 340, 320],
                    "selector": "img.hero-shot",
                    "explanation": "Hero image shows 139% aspect distortion.",
                    "css_patch": {
                        "selector": "img.hero-shot",
                        "declarations": {"object-fit": "cover"},
                    },
                },
                {
                    "id": "d3",
                    "category": "wcag_contrast_fail",
                    "severity": "major",
                    "viewport": "desktop",
                    "bbox_1000": [10, 20, 300, 50],
                    "selector": "p.faint-note",
                    "explanation": "Low contrast note text against white background.",
                    "css_patch": {
                        "selector": "p.faint-note",
                        "declarations": {"color": "#111827"},
                    },
                },
            ],
        }
    )
    backend = CallableBackend(
        fn=lambda _req: (hallucinated_payload, 0.0),
        model_id="mock-hallucinating-vlm",
        runtime_label="unit-mock",
    )

    result = audit_target(
        page_path,
        viewports=("desktop",),
        mode="FAST",
        backend=backend,
        verify_fix=True,
        pool=browser_pool,
    )
    rep = result.reports[0]
    assert len(rep.rejected_hallucinations) >= 2
    assert "header.pc-header" not in rep.css_diff
    assert "object-fit" not in rep.css_diff
    assert "p.faint-note" in rep.css_diff
    assert any(d.get("selector") == "img.hero-shot" for d in rep.non_css_defects)
    assert rep.verification is not None
    assert rep.verification["passed"] is True


def test_cli_audit_baseline_pr_diff_and_repo_source_mapping(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --save-baseline, --baseline, and --repo must pass unchanged legacy pages and fail only on new regressions."""
    from pixelcritic.cli import main

    repo_dir = tmp_path / "demo_repo"
    repo_dir.mkdir()
    (repo_dir / "styles.css").write_text(
        ".size-chip {\n  width: 24px;\n  height: 24px;\n}\n.pr-note {\n  color: #e5e7eb;\n}\n",
        encoding="utf-8",
    )

    legacy_html = """<!DOCTYPE html>
<html><head><style>
  body { margin: 0; background: #fff; color: #111827; padding: 16px; }
  .size-chip { width: 24px; height: 24px; }
</style></head><body><main>
  <h1>Legacy App</h1>
  <button class="size-chip">S</button>
  <button class="size-chip">M</button>
</main></body></html>"""
    pr_html = legacy_html.replace(
        "</main>",
        '<p class="pr-note" style="color: #e5e7eb;">New PR regression text</p></main>',
    )

    legacy_path = repo_dir / "index.html"
    pr_path = repo_dir / "pr_index.html"
    legacy_path.write_text(legacy_html, encoding="utf-8")
    pr_path.write_text(pr_html, encoding="utf-8")
    baseline_file = tmp_path / "baseline.json"

    # 1. Save baseline + resolve source locations
    rc_save = main(
        [
            "audit",
            str(legacy_path),
            "--viewport",
            "mobile",
            "--backend",
            "deterministic",
            "--repo",
            str(repo_dir),
            "--save-baseline",
            str(baseline_file),
            "--json",
        ]
    )
    out_save = json.loads(capsys.readouterr().out)
    assert rc_save == 0
    assert baseline_file.is_file()
    assert out_save["source_locations"]
    assert any(
        loc["file"].endswith("styles.css")
        for locs in out_save["source_locations"].values()
        for loc in locs
    )

    # 2. Unchanged legacy page against baseline -> exit 0 (0 new regressions)
    rc_same = main(
        [
            "audit",
            str(legacy_path),
            "--viewport",
            "mobile",
            "--backend",
            "deterministic",
            "--baseline",
            str(baseline_file),
            "--json",
        ]
    )
    out_same = json.loads(capsys.readouterr().out)
    assert rc_same == 0
    assert out_same["baseline_diff"]["new_count"] == 0
    assert out_same["baseline_diff"]["existing_count"] >= 1

    # 3. PR page introducing 1 new contrast bug -> exit 2 (1 new regression)
    rc_reg = main(
        [
            "audit",
            str(pr_path),
            "--viewport",
            "mobile",
            "--backend",
            "deterministic",
            "--baseline",
            str(baseline_file),
            "--repo",
            str(repo_dir),
            "--json",
        ]
    )
    out_reg = json.loads(capsys.readouterr().out)
    assert rc_reg == 2
    assert out_reg["baseline_diff"]["new_count"] >= 1
    assert any(d["category"] == "wcag_contrast_fail" for d in out_reg["baseline_diff"]["new_defects"])


def test_mcp_diff_baseline_tool_registered_and_functional(
    tmp_path: Path,
) -> None:
    """MCP server must expose pixelcritic_diff_baseline with source-mapped PR regression reporting."""
    from pixelcritic.mcp_server import create_mcp_server, pixelcritic_diff_baseline

    server = create_mcp_server()
    if hasattr(server, "list_tools"):
        tools = server.list_tools()
        if isinstance(tools, list):
            assert "pixelcritic_diff_baseline" in tools

    repo_dir = tmp_path / "mcp_repo"
    repo_dir.mkdir()
    (repo_dir / "app.css").write_text(".tiny-btn { width: 22px; height: 22px; }\n", encoding="utf-8")
    html_file = repo_dir / "page.html"
    html_file.write_text(
        '<!DOCTYPE html><html><body style="background:#fff;color:#111">'
        '<button class="tiny-btn" style="width:22px;height:22px">Go</button></body></html>',
        encoding="utf-8",
    )
    base_path = tmp_path / "mcp_base.json"

    res_init = pixelcritic_diff_baseline(
        target=str(html_file),
        baseline_path=str(base_path),
        viewports=["mobile"],
        save_baseline=True,
        repo_root=str(repo_dir),
    )
    assert base_path.is_file()
    assert res_init["source_locations"]

    res_diff = pixelcritic_diff_baseline(
        target=str(html_file),
        baseline_path=str(base_path),
        viewports=["mobile"],
        repo_root=str(repo_dir),
    )
    assert res_diff["baseline_diff"]["new_count"] == 0
    assert res_diff["baseline_diff"]["exit_code"] == 0


def test_astra_v2_safety_fixes_no_display_none_media_scoping_and_live_mcp_stdio(
    browser_pool: BrowserPool,
    tmp_path: Path,
) -> None:
    """Verify Astra v2.0 catches: zero display:none on badges, @media scoping, baseline diff-before-save, and live stdio MCP."""
    import subprocess
    import sys

    from pixelcritic.runtime.loop import audit_target

    html = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { margin: 0; font-family: system-ui, sans-serif; background: #fff; color: #111827; padding: 16px; }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px; }
  .pill { border-radius: 999px; padding: 6px 12px; background: linear-gradient(90deg,#f0f,#0ff); color: #ff0; box-shadow: 0 0 12px #f0f; }
  .faint { color: #e5e7eb; }
</style></head><body><main>
  <h1>Product Page</h1>
  <div class="pills">
    <span class="pill">SOC2</span><span class="pill">HIPAA</span><span class="pill">ISO27001</span>
    <span class="pill">GDPR</span><span class="pill">FedRAMP</span><span class="pill">PCI-DSS</span>
  </div>
  <p class="faint">Important security compliance notice</p>
</main></body></html>"""
    page_path = tmp_path / "badges.html"
    page_path.write_text(html, encoding="utf-8")

    # 1. Both viewports -> @media scoping + ZERO display:none content deletion
    res = audit_target(
        page_path,
        viewports=("desktop", "mobile"),
        mode="FAST",
        backend=None,
        use_oracle_fallback=True,
        verify_fix=True,
        pool=browser_pool,
    )
    assert "display: none" not in res.css_diff.lower()
    assert "@media (min-width: 768px)" in res.css_diff
    assert "@media (max-width: 767px)" in res.css_diff

    # 2. Passing BOTH baseline_path and save_baseline_path diffs against OLD baseline before overwriting
    b_path = tmp_path / "rolling_base.json"
    clean_html = "<!DOCTYPE html><html><body style='background:#fff;color:#111'><h1>Clean</h1></body></html>"
    clean_path = tmp_path / "clean.html"
    clean_path.write_text(clean_html, encoding="utf-8")
    audit_target(
        clean_path, viewports=("desktop",), backend=None, use_oracle_fallback=True,
        verify_fix=False, pool=browser_pool, save_baseline_path=b_path,
    )
    res_roll = audit_target(
        page_path, viewports=("desktop",), backend=None, use_oracle_fallback=True,
        verify_fix=False, pool=browser_pool, baseline_path=b_path, save_baseline_path=b_path,
    )
    assert res_roll.baseline_diff is not None
    assert res_roll.baseline_diff["new_count"] >= 1

    # 3. Live zero-dependency MCP stdio JSON-RPC 2.0 handshake & tools/list
    reqs = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "pixelcritic.mcp_server"],
        input=reqs,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0]["result"]["serverInfo"]["name"] == "pixelcritic"
    tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
    assert {
        "pixelcritic_audit_url",
        "pixelcritic_audit_html",
        "pixelcritic_diff_baseline",
        "pixelcritic_verify_css_patch",
        "pixelcritic_prune_dom",
    }.issubset(tool_names)


