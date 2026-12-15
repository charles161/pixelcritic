# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Verification suite for PixelCritic-Bench v2 frozen paired revisions and evaluator."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from pixelcritic.oracle.detector import detect_defects
from scripts.eval_bench_v2 import (
    DEFAULT_MANIFEST_PATH,
    ExpectedClause,
    ManifestIntegrityError,
    PairedRevisionServer,
    _output_matches_expected_failure,
    discover_playwright_node_modules,
    evaluate_bench_v2,
    main as eval_bench_v2_main,
    verify_bench_v2_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_V2_DIR = REPO_ROOT / "bench" / "v2"

_EXPECTED_CASE_IDS: tuple[str, ...] = (
    "case01_reduced_motion_canvas",
    "case02_missing_viewport_and_contrast",
    "case03_gallery_tab_focus_trap",
    "case04_accessible_modal_deep_crash",
    "case05_standalone_toggle_and_overflow",
    "case06_clean_modern_patterns",
)

_EXPECTED_APP_NAMES: frozenset[str] = frozenset(
    {
        "wellness-canvas",
        "api-explorer",
        "design-gallery",
        "billing-modal",
        "prefs-panel",
        "modern-clean-portal",
    }
)

_PERSONAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+"
)
_EXTERNAL_URL_RE = re.compile(r"https?://", re.IGNORECASE)


def test_bench_v2_manifest_sha256_integrity_and_tamper_detection(tmp_path: Path) -> None:
    """Verify frozen SHA-256 manifest passes intact and rejects any fixture or manifest tampering."""
    manifest = verify_bench_v2_manifest(DEFAULT_MANIFEST_PATH)
    assert manifest["schema_version"] == "2.0"
    assert manifest["total_cases"] == 6
    assert manifest["buggy_cases"] == 5
    assert manifest["clean_cases"] == 1

    case_ids = tuple(c["case_id"] for c in manifest["cases"])
    assert case_ids == _EXPECTED_CASE_IDS
    assert {c["app_name"] for c in manifest["cases"]} == _EXPECTED_APP_NAMES

    by_id = {c["case_id"]: c for c in manifest["cases"]}
    assert by_id["case06_clean_modern_patterns"]["expect_clean"] is True
    assert (
        by_id["case06_clean_modern_patterns"]["buggy_sha256"]
        == by_id["case06_clean_modern_patterns"]["fixed_sha256"]
    )
    assert by_id["case04_accessible_modal_deep_crash"]["min_depth"] == 2
    assert by_id["case01_reduced_motion_canvas"]["expected_signature"] == "ReferenceError"
    assert by_id["case02_missing_viewport_and_contrast"]["expected_visual_categories"] == [
        "horizontal_overflow",
        "wcag_contrast_fail",
    ]

    # CLI --verify-only smoke check
    assert eval_bench_v2_main(["--verify-only", "--manifest", str(DEFAULT_MANIFEST_PATH)]) == 0

    # Tamper check 1: mutate 1 byte of a frozen fixture HTML -> must fail SHA-256 verification
    copied_bench = tmp_path / "bench_v2_tampered"
    shutil.copytree(BENCH_V2_DIR, copied_bench)
    tampered_html = copied_bench / "cases" / "case01_reduced_motion_canvas" / "buggy.html"
    tampered_html.write_text(tampered_html.read_text(encoding="utf-8") + "\n<!-- drift -->", encoding="utf-8")
    with pytest.raises(ManifestIntegrityError, match="SHA-256 mismatch"):
        verify_bench_v2_manifest(copied_bench / "manifest.json")

    # Tamper check 2: mutate manifest metadata without updating manifest_cases_sha256
    copied_meta = tmp_path / "bench_v2_meta_tampered"
    shutil.copytree(BENCH_V2_DIR, copied_meta)
    meta_manifest = copied_meta / "manifest.json"
    raw = json.loads(meta_manifest.read_text(encoding="utf-8"))
    raw["cases"][0]["min_depth"] = 99
    meta_manifest.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    with pytest.raises(ManifestIntegrityError, match="cases SHA-256 mismatch"):
        verify_bench_v2_manifest(meta_manifest)


def test_bench_v2_offline_hygiene_and_all_six_pairs_load_cleanly() -> None:
    """Confirm offline hygiene across bench/v2 and verify live browser semantics of all 6 buggy/fixed pairs."""
    # Offline & path hygiene scan across bench/v2
    for path in sorted(BENCH_V2_DIR.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert not _PERSONAL_PATH_RE.search(text), f"Personal path leaked in {path}"
        if path.suffix.lower() == ".html":
            assert not _EXTERNAL_URL_RE.search(text), f"External URL found in offline fixture {path}"

    manifest = verify_bench_v2_manifest(DEFAULT_MANIFEST_PATH)
    cases = {c["case_id"]: c for c in manifest["cases"]}

    def _html(case_id: str, rev: str) -> str:
        rel = cases[case_id][f"{rev}_path"]
        return (BENCH_V2_DIR / rel).read_text(encoding="utf-8")

    with PairedRevisionServer() as server, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            # 1. Verify every single HTML file loads HTTP 200 with non-empty title & body
            for cid in _EXPECTED_CASE_IDS:
                for rev in ("buggy", "fixed"):
                    server.set_revision(_html(cid, rev), label=f"{cid}:{rev}")
                    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="no-preference")
                    page = ctx.new_page()
                    resp = page.goto(server.base_url, wait_until="load")
                    assert resp is not None and resp.status == 200
                    assert page.title().strip() != ""
                    assert len(page.locator("body").inner_text().strip()) > 20
                    ctx.close()

            # 2. Case 01: reduced-motion canvas ReferenceError on buggy -> painted canvas on fixed
            for rev, expect_err in (("buggy", True), ("fixed", False)):
                server.set_revision(_html("case01_reduced_motion_canvas", rev), label=rev)
                ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
                page = ctx.new_page()
                errs: list[str] = []
                page.on("pageerror", lambda exc: errs.append(str(exc)))
                page.goto(server.base_url, wait_until="load")
                rendered = page.locator("#breathing-canvas").get_attribute("data-rendered")
                if expect_err:
                    assert any("canvasPixelRatio" in e or "ReferenceError" in e for e in errs), f"Expected ReferenceError, got {errs}"
                    assert rendered is None
                else:
                    assert errs == []
                    assert rendered == "reduced"
                ctx.close()

            # 3. Case 02: missing viewport (980px overflow) + 2.03:1 badge on buggy -> clean on fixed
            for rev, expect_bug in (("buggy", True), ("fixed", False)):
                server.set_revision(_html("case02_missing_viewport_and_contrast", rev), label=rev)
                ctx = browser.new_context(
                    viewport={"width": 390, "height": 844},
                    is_mobile=True,
                    has_touch=True,
                    reduced_motion="reduce",
                )
                page = ctx.new_page()
                page.goto(server.base_url, wait_until="load")
                page.locator("#toggle-endpoint-btn").click()
                snap = detect_defects(page, viewport="mobile")
                vis_cats = {d.category for d in snap.defects}
                if expect_bug:
                    assert "horizontal_overflow" in vis_cats
                    assert "wcag_contrast_fail" in vis_cats
                else:
                    assert "horizontal_overflow" not in vis_cats
                    assert "wcag_contrast_fail" not in vis_cats
                ctx.close()

            # 4. Case 03: gallery modal Tab hijack on buggy -> natural focus cycling on fixed
            for rev, expect_trap in (("buggy", True), ("fixed", False)):
                server.set_revision(_html("case03_gallery_tab_focus_trap", rev), label=rev)
                ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
                page = ctx.new_page()
                page.goto(server.base_url, wait_until="load")
                page.locator("#open-gallery-btn").click()
                seen_ids: list[str] = []
                for _ in range(6):
                    page.keyboard.press("Tab")
                    seen_ids.append(page.evaluate("() => document.activeElement ? document.activeElement.id : ''"))
                if expect_trap:
                    assert set(seen_ids) == {"gallery-search"}
                else:
                    assert len(set(seen_ids)) >= 3
                ctx.close()

            # 5. Case 04: Escape-closable dialog with depth-2 TypeError on buggy -> safe estimate on fixed
            for rev, expect_crash in (("buggy", True), ("fixed", False)):
                server.set_revision(_html("case04_accessible_modal_deep_crash", rev), label=rev)
                ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
                page = ctx.new_page()
                errs = []
                page.on("pageerror", lambda exc: errs.append(str(exc)))
                page.goto(server.base_url, wait_until="load")
                page.locator("#open-settings-btn").click()
                assert page.locator("#settings-dialog").is_visible()
                # Confirm dialog closes cleanly via Escape
                page.keyboard.press("Escape")
                assert not page.locator("#settings-dialog").is_visible()
                # Re-open and click depth-2 inner button
                page.locator("#open-settings-btn").click()
                page.locator("#preview-tax-btn").click()
                if expect_crash:
                    assert any("taxRate" in e or "undefined" in e for e in errs)
                else:
                    assert errs == []
                    assert "8.25%" in page.locator("#tax-estimate-output").inner_text()
                ctx.close()

            # 6. Case 05: standalone aria-pressed="true" dead toggle + mobile overflow on buggy -> fixed
            for rev, expect_bug in (("buggy", True), ("fixed", False)):
                server.set_revision(_html("case05_standalone_toggle_and_overflow", rev), label=rev)
                ctx = browser.new_context(
                    viewport={"width": 390, "height": 844},
                    is_mobile=True,
                    has_touch=True,
                    reduced_motion="reduce",
                )
                page = ctx.new_page()
                page.goto(server.base_url, wait_until="load")
                btn = page.locator("#mute-alerts-btn")
                assert btn.get_attribute("aria-pressed") == "true"
                btn.click()
                scroll_w = page.evaluate("() => document.documentElement.scrollWidth")
                snap = detect_defects(page, viewport="mobile")
                vis_cats = {d.category for d in snap.defects}
                if expect_bug:
                    assert btn.get_attribute("aria-pressed") == "true"
                    assert scroll_w > 450
                    assert "horizontal_overflow" in vis_cats
                else:
                    assert btn.get_attribute("aria-pressed") == "false"
                    assert scroll_w <= 392
                    assert "horizontal_overflow" not in vis_cats
                ctx.close()

            # 7. Case 06: verify all 7 modern clean patterns are present with zero page errors
            server.set_revision(_html("case06_clean_modern_patterns", "buggy"), label="clean")
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            page = ctx.new_page()
            errs = []
            page.on("pageerror", lambda exc: errs.append(str(exc)))
            page.goto(server.base_url, wait_until="load")
            assert errs == []
            assert page.locator("details:not([open])").count() >= 1
            assert page.locator("details.dropdown[open]").count() >= 1
            assert page.locator("header.topbar").count() == 1
            assert page.locator(".sr-only").count() >= 1
            assert page.locator(".inline-wrap a").count() >= 2
            assert page.locator(".sec-head").count() == 1
            assert page.locator('[role="group"] [aria-pressed]').count() == 3
            ctx.close()
        finally:
            browser.close()


def test_bench_v2_signature_verifier_and_ts_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm evaluator rejects infra errors as bug repros and discovers @playwright/test via env."""
    js_clause = ExpectedClause(category="uncaught_js_exception", signature="ReferenceError")
    assert _output_matches_expected_failure(
        "AssertionError: Reproduced expected uncaught JS exception ('ReferenceError: x is not defined')",
        js_clause,
    )
    assert not _output_matches_expected_failure("ModuleNotFoundError: No module named 'playwright'", js_clause)
    assert not _output_matches_expected_failure("Timed out after 45s", js_clause)
    assert not _output_matches_expected_failure("AssertionError: Wrong failure without sig", js_clause)

    # Mock node_modules/@playwright/test discovery via PIXELCRITIC_PW_NODE_MODULES
    fake_nm = tmp_path / "custom_node_modules"
    fake_cli = fake_nm / "@playwright" / "test" / "cli.js"
    fake_cli.parent.mkdir(parents=True, exist_ok=True)
    fake_cli.write_text("// stub cli\n", encoding="utf-8")
    monkeypatch.setenv("PIXELCRITIC_PW_NODE_MODULES", str(fake_nm))
    found = discover_playwright_node_modules(search_roots=[tmp_path])
    assert found == (fake_nm.resolve(), fake_cli.resolve())


def test_bench_v2_end_to_end_paired_eval_case01_case04_and_case06(tmp_path: Path) -> None:
    """Run eval_bench_v2 end-to-end on case01 + case04 + case06 confirming fail->pass and 0 clean FPs."""
    out_dir = tmp_path / "bench_v2_e2e"
    report = evaluate_bench_v2(
        manifest_path=DEFAULT_MANIFEST_PATH,
        out_dir=out_dir,
        case_ids=(
            "case01_reduced_motion_canvas",
            "case04_accessible_modal_deep_crash",
            "case06_clean_modern_patterns",
        ),
        seed=42,
        time_budget_s=20.0,
        max_depth=3,
    )

    assert report["manifest_verified"] is True
    assert report["strict_passed"] is True

    m = report["metrics"]
    assert m["buggy_cases_total"] == 2
    assert m["buggy_cases_caught"] == 2
    assert m["root_cause_recall_cases_pct"] == 100.0
    assert m["clauses_total"] == 2
    assert m["clauses_caught"] == 2
    assert m["clauses_reproduced"] == 2
    assert m["internal_replay_reproduction_rate_pct"] == 100.0
    assert m["py_repros_evaluated"] == 2
    assert m["py_repros_buggy_failed"] == 2
    assert m["py_repros_fixed_passed"] == 2
    assert m["py_repros_paired_passed"] == 2
    assert m["live_py_repro_paired_rate_pct"] == 100.0
    assert m["clean_cases_total"] == 1
    assert m["clean_revision_false_alerts"] == 0

    by_id = {c["case_id"]: c for c in report["cases"]}
    assert by_id["case01_reduced_motion_canvas"]["case_passed"] is True
    assert by_id["case04_accessible_modal_deep_crash"]["case_passed"] is True
    assert by_id["case04_accessible_modal_deep_crash"]["max_depth_reached"] >= 2
    assert by_id["case06_clean_modern_patterns"]["case_passed"] is True
    assert by_id["case06_clean_modern_patterns"]["clean_false_alerts"] == 0

    json_path = Path(report["summary_json_path"])
    md_path = Path(report["scorecard_md_path"])
    assert json_path.is_file()
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "# PixelCritic-Bench v2 Scorecard" in md_text
    assert "`PASS`" in md_text
