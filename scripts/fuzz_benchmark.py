#!/usr/bin/env python3
# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Multi-stack adversarial UI fuzzing benchmark and Benchmark Verification Contact Sheet runner.

Evaluates ``pixelcritic.fuzzer.runner.fuzz_target`` across the 5 local multi-stack apps
in ``tests.fixtures.fuzzer_apps.LocalFuzzerTestbed`` (plus optional ``--url`` targets),
enforces a strict Determinism Gate on App 2 (seed=42 Run 1 vs Run 2), writes
``artifacts/phase7/fuzz_benchmark_summary.json``, and composes a crisp visual Benchmark
Verification Contact Sheet PNG at ``artifacts/phase7/fuzz_proof_sheet.png``.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Sequence

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pixelcritic.fuzzer.types import ALL_VECTORS, ExploitFinding, FuzzConfig, FuzzSummary


def _load_fuzzer_apps_module() -> ModuleType:
    """Load tests/fixtures/fuzzer_apps.py safely even if a site-package shadows 'tests'."""
    try:
        from tests.fixtures import fuzzer_apps as mod

        return mod
    except ModuleNotFoundError:
        mod_name = "pixelcritic_fuzzer_apps_fixture"
        existing = sys.modules.get(mod_name)
        if existing is not None:
            return existing
        fixture_path = REPO_ROOT / "tests" / "fixtures" / "fuzzer_apps.py"
        spec = importlib.util.spec_from_file_location(mod_name, fixture_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load fuzzer apps fixture from {fixture_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod


_FUZZER_APPS = _load_fuzzer_apps_module()
APP_SPECS = _FUZZER_APPS.APP_SPECS
AppSpec = _FUZZER_APPS.AppSpec
LocalFuzzerTestbed = _FUZZER_APPS.LocalFuzzerTestbed

DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "phase7"
DEFAULT_VIEWPORTS: tuple[str, ...] = ("desktop", "mobile", "se")

_SEVERITY_RANK: dict[str, int] = {
    "critical": 0,
    "major": 1,
    "minor": 2,
}

_SEVERITY_BADGE_COLORS: dict[str, tuple[int, int, int]] = {
    "critical": (220, 38, 38),
    "major": (234, 88, 12),
    "minor": (202, 138, 4),
    "clean": (5, 150, 105),
}

_CANDIDATE_FONTS_BOLD: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
)

_CANDIDATE_FONTS_REGULAR: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arial.ttf",
)

try:
    _LANCZOS = Image.Resampling.LANCZOS
except AttributeError:  # pragma: no cover - Pillow < 9.1 fallback
    _LANCZOS = Image.LANCZOS  # type: ignore[attr-defined]

FuzzTargetFn = Callable[..., FuzzSummary]


@dataclass(frozen=True)
class ProofTile:
    """Single tile rendered onto the Benchmark Verification Contact Sheet."""

    app_label: str
    category: str
    severity: str
    vector: str
    viewport: str
    selector: str
    title: str
    screenshot_path: str | None = None


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = _CANDIDATE_FONTS_BOLD if bold else _CANDIDATE_FONTS_REGULAR
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _truncate_text(text: str, max_chars: int) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 1)].rstrip() + "..."


def _fit_screenshot(image_path: Path, box_w: int, box_h: int) -> Image.Image:
    """Open and aspect-fit a screenshot inside a crisp dark matte canvas."""
    canvas = Image.new("RGB", (box_w, box_h), (15, 23, 42))
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
        src_w, src_h = img.size
        if src_w <= 0 or src_h <= 0:
            return canvas
        scale = min(box_w / src_w, box_h / src_h)
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        resized = img.resize((new_w, new_h), _LANCZOS)
        off_x = (box_w - new_w) // 2
        off_y = (box_h - new_h) // 2
        canvas.paste(resized, (off_x, off_y))
    return canvas


def _invoke_fuzz_target(fuzz_fn: FuzzTargetFn, config: FuzzConfig) -> FuzzSummary:
    """Invoke fuzz_target cleanly whether it accepts FuzzConfig or keyword arguments."""
    sig = inspect.signature(fuzz_fn)
    params = list(sig.parameters.values())
    if not params:
        return fuzz_fn()  # type: ignore[call-arg]

    first = params[0]
    if first.name == "config" or len(params) == 1:
        return fuzz_fn(config)

    if first.name == "target":
        kwargs: dict[str, Any] = {}
        cfg_dict = {
            "seed": config.seed,
            "viewports": config.viewports,
            "vectors": config.vectors,
            "max_states": config.max_states,
            "max_actions": config.max_actions,
            "max_inputs_per_field": config.max_inputs_per_field,
            "time_budget_s": config.time_budget_s,
            "timeout_ms": config.timeout_ms,
            "safe_mode": config.safe_mode,
            "allow_mutations": config.allow_mutations,
            "allow_network": config.allow_network,
            "minimize_repros": config.minimize_repros,
            "out_dir": config.out_dir,
            "repo_root": config.repo_root,
            "include_taste": config.include_taste,
        }
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        for p in params[1:]:
            if p.name == "config":
                return fuzz_fn(config.target, config=config)
            if p.name in cfg_dict:
                kwargs[p.name] = cfg_dict[p.name]
        if has_var_kw:
            kwargs.update(cfg_dict)
        return fuzz_fn(config.target, **kwargs)

    return fuzz_fn(config)


def _select_proof_tiles(
    target_results: Sequence[dict[str, Any]],
    max_tiles: int = 6,
) -> list[ProofTile]:
    """Select diverse, highest-severity exploited findings for the proof contact sheet."""
    per_app_buckets: list[list[ProofTile]] = []
    for entry in target_results:
        findings = entry.get("findings") or []
        app_label = f"{entry.get('name', entry.get('app_id', 'target'))} ({entry.get('route') or entry.get('target', '')})"
        sorted_findings = sorted(
            findings,
            key=lambda item: (
                0 if item.get("screenshot_path") and Path(str(item["screenshot_path"])).is_file() else 1,
                _SEVERITY_RANK.get(str(item.get("severity", "minor")), 3),
                str(item.get("category", "")),
                str(item.get("finding_id", "")),
            ),
        )
        seen_keys: set[tuple[str, str]] = set()
        bucket: list[ProofTile] = []
        for item in sorted_findings:
            key = (str(item.get("category", "")), str(item.get("selector", "")))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            bucket.append(
                ProofTile(
                    app_label=app_label,
                    category=str(item.get("category", "unknown")),
                    severity=str(item.get("severity", "major")),
                    vector=str(item.get("vector", "states")),
                    viewport=str(item.get("viewport", "desktop")),
                    selector=str(item.get("selector", "")),
                    title=str(item.get("title", item.get("summary", "Exploited UI defect"))),
                    screenshot_path=(
                        str(item["screenshot_path"]) if item.get("screenshot_path") else None
                    ),
                )
            )
        if bucket:
            per_app_buckets.append(bucket)

    # Round-robin across apps so every exploited app gets represented first.
    chosen: list[ProofTile] = []
    idx = 0
    while len(chosen) < max_tiles and per_app_buckets:
        added_this_round = False
        for bucket in per_app_buckets:
            if idx < len(bucket) and len(chosen) < max_tiles:
                chosen.append(bucket[idx])
                added_this_round = True
        if not added_this_round:
            break
        idx += 1
    return chosen


def compose_proof_contact_sheet(
    tiles: Sequence[ProofTile],
    output_path: Path,
    *,
    title: str = "PixelCritic Fuzz — Benchmark Verification Contact Sheet",
    subtitle: str = "",
    cols: int = 3,
) -> Path:
    """Compose a visual side-by-side PNG contact sheet of exploited bug screenshots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bg_color = (11, 17, 32)
    card_bg = (19, 28, 49)
    card_border = (38, 51, 77)
    ink_primary = (248, 250, 252)
    ink_muted = (148, 163, 184)
    ink_subtle = (100, 116, 139)

    font_h1 = _load_font(26, bold=True)
    font_sub = _load_font(15, bold=False)
    font_card_title = _load_font(16, bold=True)
    font_meta = _load_font(13, bold=False)
    font_badge = _load_font(12, bold=True)

    pad = 28
    gap = 20
    header_h = 86

    if not tiles:
        width, height = 1120, 260
        sheet = Image.new("RGB", (width, height), bg_color)
        draw = ImageDraw.Draw(sheet)
        draw.text((pad, 26), title, fill=ink_primary, font=font_h1)
        if subtitle:
            draw.text((pad, 62), subtitle, fill=ink_muted, font=font_sub)
        draw.rounded_rectangle(
            [pad, 106, width - pad, height - pad],
            radius=12,
            fill=card_bg,
            outline=card_border,
            width=2,
        )
        draw.text(
            (pad + 24, 154),
            "No exploited defect screenshots captured in this run.",
            fill=ink_muted,
            font=font_card_title,
        )
        sheet.save(output_path, format="PNG", optimize=True)
        return output_path

    actual_cols = max(1, min(cols, len(tiles)))
    rows = (len(tiles) + actual_cols - 1) // actual_cols

    tile_w = 500
    img_w = tile_w - 24
    img_h = 280
    meta_h = 118
    tile_h = img_h + meta_h + 24

    total_w = pad * 2 + actual_cols * tile_w + (actual_cols - 1) * gap
    total_h = header_h + pad + rows * tile_h + (rows - 1) * gap + pad

    sheet = Image.new("RGB", (total_w, total_h), bg_color)
    draw = ImageDraw.Draw(sheet)

    draw.text((pad, 22), title, fill=ink_primary, font=font_h1)
    if subtitle:
        draw.text((pad, 58), _truncate_text(subtitle, 140), fill=ink_muted, font=font_sub)

    for index, tile in enumerate(tiles):
        row = index // actual_cols
        col = index % actual_cols
        x0 = pad + col * (tile_w + gap)
        y0 = header_h + pad + row * (tile_h + gap)
        x1 = x0 + tile_w
        y1 = y0 + tile_h

        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=12,
            fill=card_bg,
            outline=card_border,
            width=2,
        )

        img_x = x0 + 12
        img_y = y0 + 12
        shot_path = Path(tile.screenshot_path) if tile.screenshot_path else None
        if shot_path is not None and shot_path.is_file():
            thumb = _fit_screenshot(shot_path, img_w, img_h)
            sheet.paste(thumb, (img_x, img_y))
            draw.rectangle(
                [img_x, img_y, img_x + img_w, img_y + img_h],
                outline=(51, 65, 85),
                width=1,
            )
        else:
            draw.rounded_rectangle(
                [img_x, img_y, img_x + img_w, img_y + img_h],
                radius=8,
                fill=(15, 23, 42),
                outline=(51, 65, 85),
                width=1,
            )
            draw.text(
                (img_x + 20, img_y + img_h // 2 - 12),
                f"[{tile.category}] screenshot unavailable",
                fill=ink_subtle,
                font=font_meta,
            )

        sev_key = tile.severity.lower()
        badge_rgb = _SEVERITY_BADGE_COLORS.get(sev_key, _SEVERITY_BADGE_COLORS["major"])
        badge_text = sev_key.upper()
        badge_y = img_y + img_h + 12
        badge_w = max(72, len(badge_text) * 9 + 18)
        draw.rounded_rectangle(
            [img_x, badge_y, img_x + badge_w, badge_y + 22],
            radius=6,
            fill=badge_rgb,
        )
        draw.text((img_x + 9, badge_y + 4), badge_text, fill=(255, 255, 255), font=font_badge)

        def _fit_text(text: str, font: Any, max_px: int) -> str:
            cleaned = " ".join(str(text).split())
            if draw.textbbox((0, 0), cleaned, font=font)[2] <= max_px:
                return cleaned
            base = cleaned
            while len(base) > 4:
                base = base[:-1]
                cand = base.rstrip() + "..."
                if draw.textbbox((0, 0), cand, font=font)[2] <= max_px:
                    return cand
            return base + "..."

        cat_label = _fit_text(
            f"{tile.category}  |  {tile.vector} / {tile.viewport}",
            font_meta,
            max(80, img_w - badge_w - 12),
        )
        draw.text((img_x + badge_w + 10, badge_y + 4), cat_label, fill=ink_muted, font=font_meta)

        draw.text(
            (img_x, badge_y + 30),
            _fit_text(tile.title, font_card_title, img_w),
            fill=ink_primary,
            font=font_card_title,
        )
        draw.text(
            (img_x, badge_y + 56),
            _fit_text(tile.app_label, font_meta, img_w),
            fill=ink_muted,
            font=font_meta,
        )
        selector_line = f"selector: {tile.selector}" if tile.selector else "selector: <page-level>"
        draw.text(
            (img_x, badge_y + 78),
            _fit_text(selector_line, font_meta, img_w),
            fill=ink_subtle,
            font=font_meta,
        )

    sheet.save(output_path, format="PNG", optimize=True)
    return output_path


def run_determinism_gate(
    fuzz_fn: FuzzTargetFn,
    target_url: str,
    out_dir: Path,
    *,
    seed: int = 42,
    viewports: tuple[str, ...] = DEFAULT_VIEWPORTS,
    vectors: tuple[str, ...] = ALL_VECTORS,
    max_states: int = 16,
    max_actions: int = 60,
    time_budget_s: float = 45.0,
) -> dict[str, Any]:
    """Run App 2 twice with identical seed and assert identical finding fingerprints & counts."""
    run1_dir = out_dir / "determinism_run1"
    run2_dir = out_dir / "determinism_run2"
    run1_dir.mkdir(parents=True, exist_ok=True)
    run2_dir.mkdir(parents=True, exist_ok=True)

    cfg1 = FuzzConfig(
        target=target_url,
        seed=seed,
        viewports=viewports,
        vectors=vectors,
        max_states=max_states,
        max_actions=max_actions,
        time_budget_s=time_budget_s,
        safe_mode=False,
        allow_mutations=True,
        out_dir=str(run1_dir),
    )
    cfg2 = FuzzConfig(
        target=target_url,
        seed=seed,
        viewports=viewports,
        vectors=vectors,
        max_states=max_states,
        max_actions=max_actions,
        time_budget_s=time_budget_s,
        safe_mode=False,
        allow_mutations=True,
        out_dir=str(run2_dir),
    )

    summary1 = _invoke_fuzz_target(fuzz_fn, cfg1)
    summary2 = _invoke_fuzz_target(fuzz_fn, cfg2)

    fp1 = sorted(f.fingerprint for f in summary1.findings)
    fp2 = sorted(f.fingerprint for f in summary2.findings)
    dict1 = summary1.to_dict()
    dict2 = summary2.to_dict()
    cats1 = dict1.get("counts_by_category", {})
    cats2 = dict2.get("counts_by_category", {})

    mismatch_reasons: list[str] = []
    if len(fp1) != len(fp2):
        mismatch_reasons.append(f"finding count mismatch: run1={len(fp1)} vs run2={len(fp2)}")
    if fp1 != fp2:
        mismatch_reasons.append(f"sorted fingerprints differ: run1={fp1!r} vs run2={fp2!r}")
    if cats1 != cats2:
        mismatch_reasons.append(f"category counts differ: run1={cats1!r} vs run2={cats2!r}")

    passed = len(mismatch_reasons) == 0
    return {
        "target": target_url,
        "seed": seed,
        "passed": passed,
        "run1_count": len(fp1),
        "run2_count": len(fp2),
        "run1_fingerprints": fp1,
        "run2_fingerprints": fp2,
        "run1_counts_by_category": cats1,
        "run2_counts_by_category": cats2,
        "mismatch_reasons": mismatch_reasons,
    }


def _summarize_target(
    app_id: str,
    name: str,
    route: str,
    stack_style: str,
    planted_bugs: Sequence[str],
    expect_clean: bool,
    summary: FuzzSummary,
) -> dict[str, Any]:
    raw = summary.to_dict()
    return {
        "app_id": app_id,
        "name": name,
        "route": route,
        "stack_style": stack_style,
        "expect_clean": expect_clean,
        "planted_bugs": list(planted_bugs),
        "target": raw["target"],
        "seed": raw["seed"],
        "viewports": raw["viewports"],
        "vectors": raw["vectors"],
        "states_explored": raw["states_explored"],
        "entry_points_discovered": raw["entry_points_discovered"],
        "actions_executed": raw["actions_executed"],
        "total_findings": raw["total_findings"],
        "counts_by_severity": raw["counts_by_severity"],
        "counts_by_category": raw["counts_by_category"],
        "counts_by_vector": raw["counts_by_vector"],
        "duration_ms": raw["duration_ms"],
        "out_dir": raw["out_dir"],
        "report_html_path": raw["report_html_path"],
        "report_json_path": raw["report_json_path"],
        "findings": raw["findings"],
    }


def run_benchmark(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = 42,
    viewports: tuple[str, ...] = DEFAULT_VIEWPORTS,
    vectors: tuple[str, ...] = ALL_VECTORS,
    max_states: int = 16,
    max_actions: int = 60,
    time_budget_s: float = 45.0,
    extra_urls: Sequence[str] = (),
    include_local: bool = True,
    fuzz_fn: FuzzTargetFn | None = None,
    enforce_determinism_assert: bool = True,
) -> dict[str, Any]:
    """Execute the multi-stack fuzzing benchmark, determinism gate, JSON report, and proof PNG."""
    if fuzz_fn is None:
        from pixelcritic.fuzzer.runner import fuzz_target as _default_fuzz_target

        fuzz_fn = _default_fuzz_target

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    determinism: dict[str, Any] | None = None

    if include_local:
        with LocalFuzzerTestbed() as bed:
            for spec in APP_SPECS:
                app_url = bed.url_for(spec.route)
                app_out = out_dir / spec.app_id
                app_out.mkdir(parents=True, exist_ok=True)
                cfg = FuzzConfig(
                    target=app_url,
                    seed=seed,
                    viewports=viewports,
                    vectors=vectors,
                    max_states=max_states,
                    max_actions=max_actions,
                    time_budget_s=time_budget_s,
                    safe_mode=False,
                    allow_mutations=True,
                    out_dir=str(app_out),
                )
                summary = _invoke_fuzz_target(fuzz_fn, cfg)
                results.append(
                    _summarize_target(
                        app_id=spec.app_id,
                        name=spec.name,
                        route=spec.route,
                        stack_style=spec.stack_style,
                        planted_bugs=spec.planted_bugs,
                        expect_clean=spec.expect_clean,
                        summary=summary,
                    )
                )

            # Determinism Gate on App 2 (CartFlow) with seed=42 (or configured seed).
            app2_url = bed.url_for("/app2")
            determinism = run_determinism_gate(
                fuzz_fn,
                app2_url,
                out_dir,
                seed=seed,
                viewports=viewports,
                vectors=vectors,
                max_states=max_states,
                max_actions=max_actions,
                time_budget_s=time_budget_s,
            )
            if enforce_determinism_assert and not determinism["passed"]:
                raise AssertionError(
                    "Determinism gate failed on /app2: "
                    + "; ".join(determinism["mismatch_reasons"])
                )

    for idx, live_url in enumerate(extra_urls, start=1):
        live_id = f"live_{idx}"
        live_out = out_dir / live_id
        live_out.mkdir(parents=True, exist_ok=True)
        cfg = FuzzConfig(
            target=live_url,
            seed=seed,
            viewports=viewports,
            vectors=vectors,
            max_states=max_states,
            max_actions=max_actions,
            time_budget_s=time_budget_s,
            allow_network=True,
            out_dir=str(live_out),
        )
        summary = _invoke_fuzz_target(fuzz_fn, cfg)
        results.append(
            _summarize_target(
                app_id=live_id,
                name=f"LiveTarget-{idx}",
                route=live_url,
                stack_style="external-live-url",
                planted_bugs=(),
                expect_clean=False,
                summary=summary,
            )
        )

    clean_entry = next((r for r in results if r["app_id"] == "clean"), None)
    clean_false_positives = int(clean_entry["total_findings"]) if clean_entry else 0
    buggy_apps = [r for r in results if r["app_id"] in {"app1", "app2", "app3", "app4"}]
    buggy_apps_exploited = sum(1 for r in buggy_apps if int(r["total_findings"]) > 0)
    total_findings = sum(int(r["total_findings"]) for r in results)

    proof_sheet_path = out_dir / "fuzz_proof_sheet.png"
    tiles = _select_proof_tiles(results, max_tiles=6)
    det_label = (
        "PASS"
        if determinism is not None and determinism["passed"]
        else ("SKIPPED" if determinism is None else "FAIL")
    )
    subtitle = (
        f"Seed {seed}  |  Targets: {len(results)}  |  Exploited Buggy Apps: {buggy_apps_exploited}/{len(buggy_apps)}  |  "
        f"Total Findings: {total_findings}  |  Clean App FPs: {clean_false_positives}  |  Determinism: {det_label}"
    )
    compose_proof_contact_sheet(
        tiles,
        proof_sheet_path,
        subtitle=subtitle,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload: dict[str, Any] = {
        "benchmark": "pixelcritic_phase7_multistack_fuzz",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "viewports": list(viewports),
        "vectors": list(vectors),
        "total_targets": len(results),
        "total_findings": total_findings,
        "buggy_apps_exploited": buggy_apps_exploited,
        "buggy_apps_total": len(buggy_apps),
        "clean_app_false_positives": clean_false_positives,
        "clean_zero_fp_passed": clean_false_positives == 0,
        "determinism_gate": determinism,
        "proof_sheet_path": str(proof_sheet_path),
        "duration_ms": elapsed_ms,
        "targets": results,
    }

    summary_json_path = out_dir / "fuzz_benchmark_summary.json"
    summary_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    payload["summary_json_path"] = str(summary_json_path)
    return payload


def _parse_csv_tuple(raw: str) -> tuple[str, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(dict.fromkeys(items))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run PixelCritic multi-stack UI fuzzing benchmark and generate proof sheet."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for JSON summary, per-app artifacts, and proof PNG.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument(
        "--url",
        action="append",
        default=[],
        help="Optional live target URL to fuzz alongside local testbed (repeatable).",
    )
    parser.add_argument(
        "--skip-local",
        action="store_true",
        help="Skip the 5 local testbed apps and run only --url targets.",
    )
    parser.add_argument(
        "--viewports",
        default=",".join(DEFAULT_VIEWPORTS),
        help="Comma-separated viewport presets (default: desktop,mobile,se).",
    )
    parser.add_argument(
        "--vectors",
        default=",".join(ALL_VECTORS),
        help="Comma-separated fuzzing vectors (default: all 6 vectors).",
    )
    parser.add_argument("--max-states", type=int, default=16)
    parser.add_argument("--max-actions", type=int, default=60)
    parser.add_argument("--time-budget", type=float, default=45.0)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 1 if determinism fails, /clean has FPs, or any buggy app yields 0 bugs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    include_local = not bool(args.skip_local)
    if not include_local and not args.url:
        parser.error("Provide at least one --url when using --skip-local.")

    summary = run_benchmark(
        out_dir=args.out_dir,
        seed=int(args.seed),
        viewports=_parse_csv_tuple(args.viewports),
        vectors=_parse_csv_tuple(args.vectors),
        max_states=int(args.max_states),
        max_actions=int(args.max_actions),
        time_budget_s=float(args.time_budget),
        extra_urls=tuple(args.url),
        include_local=include_local,
        enforce_determinism_assert=not bool(args.strict),
    )

    print(
        f"PixelCritic Fuzz Benchmark complete: {summary['total_findings']} findings across "
        f"{summary['total_targets']} target(s); clean_fp={summary['clean_app_false_positives']}; "
        f"summary={summary['summary_json_path']}; proof={summary['proof_sheet_path']}"
    )

    if args.strict:
        det = summary.get("determinism_gate")
        det_ok = True if det is None else bool(det.get("passed"))
        buggy_ok = summary["buggy_apps_exploited"] == summary["buggy_apps_total"]
        clean_ok = bool(summary["clean_zero_fp_passed"])
        if not (det_ok and buggy_ok and clean_ok):
            print(
                f"STRICT GATE FAILED: det_ok={det_ok}, buggy_ok={buggy_ok}, clean_ok={clean_ok}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
