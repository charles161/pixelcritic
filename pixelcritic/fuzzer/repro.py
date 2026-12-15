# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic delta-debug trace minimizer, runnable Playwright repro exporter, and HTML bug reel."""

from __future__ import annotations

import base64
import html
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from pixelcritic.fuzzer.types import (
    VIEWPORT_PRESETS,
    ActionStep,
    ExploitFinding,
    FuzzSummary,
    NetworkChaosKind,
)

SETUP_ACTION_KINDS: frozenset[str] = frozenset(
    {
        "goto",
        "set_viewport",
        "emulate_color_scheme",
        "network_chaos",
    }
)

_SEVERITY_ORDER: dict[str, int] = {
    "critical": 0,
    "major": 1,
    "minor": 2,
}

_IMAGE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_MAX_INLINE_SCREENSHOT_BYTES = 8 * 1024 * 1024


# ---------------------------------------------------------------------------
# 1. Deterministic Delta-Debugging Trace Minimizer
# ---------------------------------------------------------------------------


def _partition_indices(items: tuple[int, ...], n_chunks: int) -> list[tuple[int, ...]]:
    """Split a tuple of indices into n_chunks deterministic contiguous slices."""
    total = len(items)
    n_chunks = max(1, min(n_chunks, total))
    base, rem = divmod(total, n_chunks)
    chunks: list[tuple[int, ...]] = []
    start = 0
    for idx in range(n_chunks):
        size = base + (1 if idx < rem else 0)
        end = start + size
        if size > 0:
            chunks.append(items[start:end])
        start = end
    return chunks


def _split_leading_setup(
    indices: tuple[int, ...],
    steps: tuple[ActionStep, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Separate contiguous leading setup steps from interactive body steps."""
    setup_end = 0
    for idx in indices:
        if steps[idx].kind in SETUP_ACTION_KINDS:
            setup_end += 1
        else:
            break
    return indices[:setup_end], indices[setup_end:]


def minimize_exploit_steps(
    steps: Sequence[ActionStep],
    reproduces_fn: Callable[[Sequence[ActionStep]], bool],
    *,
    max_trials: int = 16,
) -> tuple[ActionStep, ...]:
    """Deterministically shrink an exploit trace via greedy-suffix + ddmin.

    Preserves leading setup actions (``goto``, ``set_viewport``,
    ``emulate_color_scheme``, ``network_chaos``) while shrinking intermediate
    interaction steps, then attempts to drop redundant setup steps only if
    removing them still reproduces the failure. Strictly bounded by ``max_trials``.
    """
    step_tuple = tuple(steps)
    if len(step_tuple) <= 1 or max_trials <= 0:
        return step_tuple

    current_idx: tuple[int, ...] = tuple(range(len(step_tuple)))
    tried: set[tuple[int, ...]] = {current_idx}
    trials = 0

    def _try(candidate_idx: tuple[int, ...]) -> bool:
        nonlocal trials
        if not candidate_idx or candidate_idx in tried or trials >= max_trials:
            return False
        tried.add(candidate_idx)
        trials += 1
        candidate = tuple(step_tuple[i] for i in candidate_idx)
        return bool(reproduces_fn(candidate))

    # Phase 1: fast greedy suffix shortcut ([leading setup + last body step]).
    setup_idx, body_idx = _split_leading_setup(current_idx, step_tuple)
    if len(body_idx) > 1 and trials < max_trials:
        suffix_candidate = setup_idx + (body_idx[-1],)
        if _try(suffix_candidate):
            current_idx = suffix_candidate

    # Phase 2: deterministic ddmin on non-setup body while keeping leading setup intact.
    setup_idx, body_idx = _split_leading_setup(current_idx, step_tuple)
    if len(body_idx) > 1 and trials < max_trials:
        granularity = 2
        while len(body_idx) > 1 and trials < max_trials:
            chunks = _partition_indices(body_idx, granularity)
            reduced = False

            # Try complements first (removes earliest irrelevant noise chunks first).
            for c_idx in range(len(chunks)):
                if trials >= max_trials:
                    break
                complement_body = tuple(
                    item
                    for j, chunk in enumerate(chunks)
                    if j != c_idx
                    for item in chunk
                )
                if not complement_body:
                    continue
                candidate = setup_idx + complement_body
                if _try(candidate):
                    body_idx = complement_body
                    current_idx = candidate
                    granularity = max(granularity - 1, 2)
                    reduced = True
                    break

            # When granularity > 2, also try single chunks (tail-first) for O(log n) jumps.
            if not reduced and granularity > 2 and trials < max_trials:
                for chunk in reversed(chunks):
                    if trials >= max_trials:
                        break
                    candidate = setup_idx + chunk
                    if _try(candidate):
                        body_idx = chunk
                        current_idx = candidate
                        granularity = 2
                        reduced = True
                        break

            if not reduced:
                if granularity >= len(body_idx):
                    break
                granularity = min(len(body_idx), granularity * 2)

    # Check if the single remaining body step itself is unnecessary (setup alone crashes).
    setup_idx, body_idx = _split_leading_setup(current_idx, step_tuple)
    if len(body_idx) == 1 and len(setup_idx) >= 1 and trials < max_trials:
        if _try(setup_idx):
            current_idx = setup_idx

    # Phase 3: drop redundant setup steps (auxiliary setup tested before initial navigation).
    setup_idx, body_idx = _split_leading_setup(current_idx, step_tuple)
    if len(setup_idx) >= 1 and len(current_idx) > 1 and trials < max_trials:
        for pos in range(len(setup_idx) - 1, -1, -1):
            if trials >= max_trials:
                break
            reduced_setup = setup_idx[:pos] + setup_idx[pos + 1 :]
            candidate = reduced_setup + body_idx
            if not candidate:
                continue
            if _try(candidate):
                setup_idx = reduced_setup
                current_idx = candidate

    return tuple(step_tuple[i] for i in current_idx)


# ---------------------------------------------------------------------------
# 2. Shared Formatting & Step Normalization Helpers
# ---------------------------------------------------------------------------


def _slugify(text: str, *, max_len: int = 38) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_")
    return cleaned or "bug"


def _single_line_comment(text: str, *, max_len: int = 160) -> str:
    collapsed = re.sub(r"[\r\n\t]+", " ", str(text))
    collapsed = re.sub(r"\s+", " ", collapsed).strip()
    if len(collapsed) > max_len:
        collapsed = collapsed[: max_len - 3].rstrip() + "..."
    return collapsed


def _ts_str(value: str) -> str:
    """Safely serialize a string as an ASCII-clean JS/TS string literal."""
    return json.dumps(str(value), ensure_ascii=True)


def _resolve_viewport_dimensions(
    viewport_spec: str,
    meta: dict[str, Any] | None = None,
) -> tuple[int, int]:
    info = meta or {}
    raw_w = info.get("width")
    raw_h = info.get("height")
    if isinstance(raw_w, (int, float)) and isinstance(raw_h, (int, float)):
        w, h = int(raw_w), int(raw_h)
        if w > 0 and h > 0:
            return (w, h)

    key = viewport_spec.strip().lower()
    if key in VIEWPORT_PRESETS:
        w, h, _ = VIEWPORT_PRESETS[key]
        return (w, h)

    match = re.match(r"^\s*(\d+)\s*[xX,]\s*(\d+)\s*$", viewport_spec or "")
    if match:
        w, h = int(match.group(1)), int(match.group(2))
        if w > 0 and h > 0:
            return (w, h)

    return VIEWPORT_PRESETS["desktop"][:2]


def _detector_viewport_name(viewport: str) -> str:
    return "mobile" if viewport.strip().lower() in ("se", "mobile", "tablet") else "desktop"


def _parse_tab_count(step: ActionStep) -> int:
    raw = step.meta.get("count")
    if isinstance(raw, int) and raw > 0:
        return min(raw, 50)
    if step.value.strip().isdigit():
        return max(1, min(int(step.value.strip()), 50))
    return 12


def _parse_zoom_value(step: ActionStep) -> str:
    raw = step.meta.get("zoom") or step.value or "2"
    val = str(raw).strip()
    return val or "2"


def _parse_scroll_target(step: ActionStep) -> tuple[str, int | str]:
    if step.selector.strip():
        return ("selector", step.selector)
    if isinstance(step.meta.get("y"), (int, float)):
        return ("y", int(step.meta["y"]))
    if isinstance(step.meta.get("delta_y"), (int, float)):
        return ("y", int(step.meta["delta_y"]))
    raw = step.value.strip().lower()
    if raw in ("bottom", "top"):
        return ("keyword", raw)
    try:
        return ("y", int(float(raw)))
    except ValueError:
        return ("y", 600)


def _normalize_chaos_params(
    step: ActionStep,
    finding: ExploitFinding,
) -> tuple[NetworkChaosKind, str]:
    raw_kind = str(step.value or step.meta.get("kind") or finding.chaos_profile.kind or "none").strip()
    valid_kinds: set[str] = {"none", "empty_json", "http_500", "broken_images", "network_abort"}
    kind: NetworkChaosKind = raw_kind if raw_kind in valid_kinds else "none"  # type: ignore[assignment]
    pattern = str(
        step.selector
        or step.meta.get("url_pattern")
        or finding.chaos_profile.url_pattern
        or "**/*"
    ).strip() or "**/*"
    return kind, pattern


def _effective_steps(finding: ExploitFinding, target: str) -> tuple[ActionStep, ...]:
    """Return replayable steps preferring minimal_steps and ensuring navigation & chaos setup."""
    base = list(finding.minimal_steps if finding.minimal_steps else finding.steps)

    has_chaos_step = any(s.kind == "network_chaos" for s in base)
    if not has_chaos_step and finding.chaos_profile.kind != "none":
        base.insert(
            0,
            ActionStep(
                kind="network_chaos",
                selector=finding.chaos_profile.url_pattern,
                value=finding.chaos_profile.kind,
                vector="chaos",
            ),
        )

    has_goto = any(s.kind == "goto" for s in base)
    if not has_goto:
        insert_at = 0
        while insert_at < len(base) and base[insert_at].kind in (
            "set_viewport",
            "emulate_color_scheme",
            "network_chaos",
        ):
            insert_at += 1
        base.insert(
            insert_at,
            ActionStep(
                kind="goto",
                value=finding.url or target,
                vector="states",
            ),
        )

    return tuple(base)


def _repro_filenames(index: int, finding: ExploitFinding) -> tuple[str, str, str]:
    """Return deterministic (py_filename, ts_filename, py_func_name) for a 1-based finding index."""
    slug = _slugify(f"{finding.category}_{finding.title}")
    prefix = f"{index:02d}"
    py_func = f"test_repro_{prefix}_{slug}"
    return (
        f"{py_func}.py",
        f"repro_{prefix}_{slug}.spec.ts",
        py_func,
    )


def _normalize_target_expr_py(step_url: str, finding: ExploitFinding, target: str) -> str:
    cleaned = step_url.strip()
    if not cleaned or cleaned == target or cleaned == finding.url:
        return "_resolve_url(TARGET_URL)"
    return f"_resolve_url({cleaned!r})"


def _normalize_target_expr_ts(step_url: str, finding: ExploitFinding, target: str) -> str:
    cleaned = step_url.strip()
    if not cleaned or cleaned == target or cleaned == finding.url:
        return "TARGET_URL"
    return _ts_str(cleaned)


# ---------------------------------------------------------------------------
# 3. Standalone Runnable Playwright Repro Generators (Python & TypeScript)
# ---------------------------------------------------------------------------


def _emit_python_chaos(kind: NetworkChaosKind, pattern: str, indent: str) -> list[str]:
    if kind == "none":
        return [f"{indent}# network_chaos: none"]

    lines: list[str] = []
    if kind == "empty_json":
        lines.append(
            f"{indent}page.route("
            f"{pattern!r}, "
            'lambda route: route.fulfill(status=200, content_type="application/json", body="{}") '
            'if route.request.resource_type in ("fetch", "xhr") else route.continue_())'
        )
    elif kind == "http_500":
        lines.append(
            f"{indent}page.route("
            f"{pattern!r}, "
            'lambda route: route.fulfill(status=500, content_type="application/json", body=\'{"error":"injected_500"}\') '
            'if route.request.resource_type in ("fetch", "xhr") else route.continue_())'
        )
    elif kind == "broken_images":
        lines.append(
            f"{indent}page.route("
            f"{pattern!r}, "
            'lambda route: route.fulfill(status=404, body="") '
            'if route.request.resource_type == "image" else route.continue_())'
        )
    elif kind == "network_abort":
        lines.append(
            f"{indent}page.route("
            f"{pattern!r}, "
            'lambda route: route.abort("failed") '
            'if route.request.resource_type in ("fetch", "xhr") else route.continue_())'
        )
    return lines


def _emit_python_step(
    step: ActionStep,
    finding: ExploitFinding,
    target: str,
    indent: str,
) -> list[str]:
    kind = step.kind
    if kind == "goto":
        url_expr = _normalize_target_expr_py(step.value, finding, target)
        return [
            f'{indent}page.goto({url_expr}, wait_until="domcontentloaded", timeout=15000)',
            f"{indent}page.wait_for_timeout(150)",
        ]
    if kind == "click":
        sel = step.selector or finding.selector or "body"
        return [
            f"{indent}page.locator({sel!r}).first.click(timeout=5000)",
            f"{indent}page.wait_for_timeout(120)",
        ]
    if kind == "double_click":
        sel = step.selector or finding.selector or "body"
        return [
            f"{indent}page.locator({sel!r}).first.dblclick(timeout=5000)",
            f"{indent}page.wait_for_timeout(120)",
        ]
    if kind == "fill":
        sel = step.selector or finding.selector or "input, textarea"
        return [f"{indent}page.locator({sel!r}).first.fill({step.value!r}, timeout=5000)"]
    if kind == "select":
        sel = step.selector or finding.selector or "select"
        return [f"{indent}page.locator({sel!r}).first.select_option({step.value!r}, timeout=5000)"]
    if kind == "submit":
        if step.selector.strip():
            return [
                f"{indent}page.locator({step.selector!r}).first.evaluate(",
                f'{indent}    "(el) => el.tagName === \'FORM\' ? (el.requestSubmit ? el.requestSubmit() : el.submit()) : (el.form && el.form.requestSubmit ? el.form.requestSubmit() : el.click())"',
                f"{indent})",
                f"{indent}page.wait_for_timeout(120)",
            ]
        return [
            f'{indent}page.evaluate("() => {{ const f = document.querySelector(\'form\'); if (f) {{ f.requestSubmit ? f.requestSubmit() : f.submit(); }} }}")',
            f"{indent}page.wait_for_timeout(120)",
        ]
    if kind == "press":
        key = step.value or "Enter"
        if step.selector.strip():
            return [
                f"{indent}page.locator({step.selector!r}).first.press({key!r}, timeout=5000)",
                f"{indent}page.wait_for_timeout(120)",
            ]
        return [
            f"{indent}page.keyboard.press({key!r})",
            f"{indent}page.wait_for_timeout(120)",
        ]
    if kind == "scroll":
        mode, val = _parse_scroll_target(step)
        if mode == "selector":
            return [f"{indent}page.locator({str(val)!r}).first.scroll_into_view_if_needed(timeout=5000)"]
        return [
            f"{indent}page.evaluate(",
            f'{indent}    "(target) => window.scrollTo(0, target === \'bottom\' ? document.body.scrollHeight : (target === \'top\' ? 0 : Number(target) || 0))",',
            f"{indent}    {val!r},",
            f"{indent})",
        ]
    if kind == "set_viewport":
        w, h = _resolve_viewport_dimensions(step.value or finding.viewport, step.meta)
        return [f'{indent}page.set_viewport_size({{"width": {w}, "height": {h}}})']
    if kind == "emulate_color_scheme":
        scheme = step.value if step.value in ("dark", "light", "no-preference") else "dark"
        return [f"{indent}page.emulate_media(color_scheme={scheme!r})"]
    if kind == "set_zoom":
        zoom_val = _parse_zoom_value(step)
        return [
            f'{indent}page.evaluate("(z) => {{ document.documentElement.style.zoom = String(z); }}", {zoom_val!r})'
        ]
    if kind == "inject_dirty_data":
        sel = step.selector or finding.selector
        return [
            f"{indent}page.evaluate(",
            f'{indent}    "([sel, val]) => {{ const el = sel ? document.querySelector(sel) : document.body; if (!el) return; if (\'value\' in el && (el.tagName === \'INPUT\' || el.tagName === \'TEXTAREA\')) {{ el.value = val; el.dispatchEvent(new Event(\'input\', {{ bubbles: true }})); el.dispatchEvent(new Event(\'change\', {{ bubbles: true }})); }} else {{ el.textContent = val; }} }}",',
            f"{indent}    [{sel!r}, {step.value!r}],",
            f"{indent})",
        ]
    if kind == "set_rtl":
        direction = "ltr" if step.value.strip().lower() == "ltr" else "rtl"
        return [
            f'{indent}page.evaluate("(d) => {{ document.documentElement.setAttribute(\'dir\', d); }}", {direction!r})'
        ]
    if kind == "network_chaos":
        chaos_kind, pattern = _normalize_chaos_params(step, finding)
        return _emit_python_chaos(chaos_kind, pattern, indent)
    if kind == "keyboard_tab_probe":
        count = _parse_tab_count(step)
        return [
            f"{indent}for _ in range({count}):",
            f'{indent}    page.keyboard.press("Tab")',
            f"{indent}    _tab_trace.append(",
            f'{indent}        page.evaluate("() => {{ const a = document.activeElement; return a ? (a.tagName + \'#\' + (a.id || \'\') + \'.\' + (typeof a.className === \'string\' ? a.className : \'\')) : \'NONE\'; }}")',
            f"{indent}    )",
        ]
    return [f"{indent}# Unrecognized action step: {kind!r}"]


def _emit_python_listeners(finding: ExploitFinding, indent: str) -> list[str]:
    cat = finding.category
    lines: list[str] = []
    if cat in ("uncaught_js_exception", "unhandled_network_failure"):
        lines.append(f"{indent}page_errors: list[str] = []")
        lines.append(f'{indent}page.on("pageerror", lambda exc: page_errors.append(str(exc)))')
    if cat == "console_error":
        lines.append(f"{indent}console_errors: list[str] = []")
        lines.append(
            f'{indent}page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)'
        )
    if cat == "http_5xx_crash":
        lines.append(f"{indent}server_5xx: list[str] = []")
        lines.append(
            f'{indent}page.on("response", lambda res: server_5xx.append(f"{{res.status}} {{res.url}}") if res.status >= 500 else None)'
        )
    if cat == "unhandled_network_failure":
        lines.append(f"{indent}request_failures: list[str] = []")
        lines.append(
            f'{indent}page.on("requestfailed", lambda req: request_failures.append(f"{{req.url}}: {{req.failure}}"))'
        )
    if cat == "dead_click_no_effect":
        lines.append(f"{indent}requests_after_click: list[str] = []")
        lines.append(f"{indent}_tracking_click_requests = False")
        lines.append(
            f'{indent}page.on("request", lambda req: requests_after_click.append(req.url) if _tracking_click_requests else None)'
        )
    return lines


def _emit_python_assertion(
    finding: ExploitFinding,
    steps: tuple[ActionStep, ...],
    indent: str,
) -> list[str]:
    cat = finding.category
    if cat == "uncaught_js_exception":
        return [f'{indent}assert not page_errors, f"Uncaught JS exception(s): {{page_errors}}"']
    if cat == "console_error":
        return [f'{indent}assert not console_errors, f"Console error(s): {{console_errors}}"']
    if cat == "http_5xx_crash":
        return [f'{indent}assert not server_5xx, f"HTTP 5xx server error(s): {{server_5xx}}"']
    if cat == "unhandled_network_failure":
        has_chaos = finding.chaos_profile.kind != "none" or any(
            s.kind == "network_chaos" for s in steps
        )
        if has_chaos:
            return [
                f'{indent}assert not page_errors, f"Unhandled JS crash during network chaos: {{page_errors}}"',
                f'{indent}body_text = page.evaluate("() => (document.body && document.body.innerText || \'\').trim()")',
                f'{indent}assert len(body_text) > 0, "Page rendered empty fallback under network failure"',
            ]
        return [
            f'{indent}assert not page_errors, f"Uncaught JS exception(s): {{page_errors}}"',
            f'{indent}assert not request_failures, f"Unhandled network failure(s): {{request_failures}}"',
        ]
    if cat == "xss_raw_html_reflection":
        return [
            f'{indent}assert page.locator(\'[data-pc-xss-canary="1"]\').count() == 0, "XSS canary element injected into DOM"',
            f'{indent}assert page.evaluate("() => window.__pc_xss_fired || 0") == 0, "XSS canary script executed"',
        ]
    if cat == "broken_asset_404":
        img_sel = finding.selector or "img"
        return [
            f"{indent}img_states = page.evaluate(",
            f'{indent}    "(sel) => Array.from(document.querySelectorAll(sel)).flatMap((el) => el.tagName === \'IMG\' ? [el] : Array.from(el.querySelectorAll(\'img\'))).map((el) => ({{ src: el.getAttribute(\'src\') || \'\', ok: el.complete && el.naturalWidth > 0, naturalWidth: el.naturalWidth }}))",',
            f"{indent}    {img_sel!r},",
            f"{indent})",
            f'{indent}assert all(img["ok"] and img["naturalWidth"] > 0 for img in img_states), f"Broken image asset(s) (naturalWidth == 0): {{img_states}}"',
        ]
    if cat == "visual_regression":
        vp_arg = _detector_viewport_name(finding.viewport)
        vis_cat = finding.visual_category.strip()
        return [
            f"{indent}from pixelcritic.oracle.detector import detect_defects",
            f"{indent}",
            f"{indent}snapshot = detect_defects(page, viewport={vp_arg!r})",
            f"{indent}target_visual_category = {vis_cat!r}",
            f"{indent}defects = [",
            f"{indent}    d for d in snapshot.defects",
            f"{indent}    if (not target_visual_category or d.category == target_visual_category)",
            f"{indent}]",
            f'{indent}assert not defects, f"Visual regression defect(s): {{[(d.category, d.selector, d.explanation) for d in defects]}}"',
        ]
    if cat == "dead_click_no_effect":
        return [
            f'{indent}assert (after_state != before_state) or len(requests_after_click) > 0, "Clicking control had zero DOM, URL, or network effect"',
        ]
    if cat == "keyboard_focus_trap":
        return [
            f"{indent}if not _tab_trace:",
            f"{indent}    for _ in range(12):",
            f'{indent}        page.keyboard.press("Tab")',
            f"{indent}        _tab_trace.append(",
            f'{indent}            page.evaluate("() => {{ const a = document.activeElement; return a ? (a.tagName + \'#\' + (a.id || \'\') + \'.\' + (typeof a.className === \'string\' ? a.className : \'\')) : \'NONE\'; }}")',
            f"{indent}        )",
            f"{indent}focusable_count = page.evaluate(",
            f'{indent}    "() => Array.from(document.querySelectorAll(\'a[href], button, input, select, textarea, [tabindex]:not([tabindex=\\"-1\\"])\')).filter((el) => el.offsetParent !== null).length"',
            f"{indent})",
            f"{indent}if focusable_count >= 2:",
            f'{indent}    assert len(set(_tab_trace)) >= 2, f"Keyboard focus trapped on single control: {{_tab_trace}}"',
            f"{indent}    max_streak = 1",
            f"{indent}    streak = 1",
            f"{indent}    for prev, curr in zip(_tab_trace, _tab_trace[1:]):",
            f"{indent}        streak = streak + 1 if curr == prev else 1",
            f"{indent}        max_streak = max(max_streak, streak)",
            f'{indent}    assert max_streak < 6, f"Keyboard focus stuck on repeated element: {{_tab_trace}}"',
        ]
    if cat == "modal_unclosable":
        modal_sel = finding.selector or "[role='dialog'], dialog[open], .modal"
        pressed_escape = any(
            s.kind == "press" and s.value.strip().lower() == "escape" for s in steps
        )
        lines: list[str] = []
        if not pressed_escape:
            lines.append(f'{indent}page.keyboard.press("Escape")')
            lines.append(f"{indent}page.wait_for_timeout(150)")
        lines.extend(
            [
                f"{indent}modal = page.locator({modal_sel!r}).first",
                f'{indent}assert modal.count() == 0 or not modal.is_visible(), f"Modal remained unclosable: {{{modal_sel!r}}}"',
            ]
        )
        return lines

    return [f"{indent}assert True  # fallback"]


def generate_python_repro(
    finding: ExploitFinding,
    target: str,
    *,
    func_name: str | None = None,
) -> str:
    """Generate a standalone, directly runnable Python Playwright regression test."""
    steps = _effective_steps(finding, target)
    test_fn = func_name or f"test_repro_{_slugify(f'{finding.category}_{finding.title}')}"
    init_w, init_h = _resolve_viewport_dimensions(finding.viewport)
    title_comment = _single_line_comment(finding.title)
    summary_comment = _single_line_comment(finding.summary)

    dead_click_idx: int | None = None
    if finding.category == "dead_click_no_effect":
        click_indices = [i for i, st in enumerate(steps) if st.kind == "click"]
        if click_indices:
            dead_click_idx = click_indices[-1]

    lines: list[str] = [
        "# Copyright 2026 PixelCritic Contributors",
        "# Licensed under the Apache License, Version 2.0",
        f"# PixelCritic Auto-Generated Repro [{finding.finding_id}] ({finding.severity.upper()} / {finding.category})",
        f"# Title: {title_comment}",
        f"# Summary: {summary_comment}",
        "",
        "from __future__ import annotations",
        "",
        "import os",
        "from pathlib import Path",
        "",
        "from playwright.sync_api import sync_playwright",
        "",
        f'TARGET_URL = os.environ.get("PIXELCRITIC_TARGET", {target!r})',
        "",
        "",
        "def _resolve_url(raw: str) -> str:",
        '    if raw.startswith(("http://", "https://", "file://", "data:", "about:")):',
        "        return raw",
        "    return Path(raw).resolve().as_uri()",
        "",
        "",
        f"def {test_fn}() -> None:",
        "    with sync_playwright() as p:",
        "        browser = p.chromium.launch(headless=True)",
        "        try:",
        f'            context = browser.new_context(viewport={{"width": {init_w}, "height": {init_h}}})',
        "            page = context.new_page()",
    ]

    indent = " " * 12
    needs_tab_trace = finding.category == "keyboard_focus_trap" or any(
        s.kind == "keyboard_tab_probe" for s in steps
    )
    if needs_tab_trace:
        lines.append(f"{indent}_tab_trace: list[str] = []")

    lines.extend(_emit_python_listeners(finding, indent))
    lines.append("")

    state_js = (
        "() => JSON.stringify({"
        "url: location.href, "
        "len: document.body ? document.body.innerHTML.length : 0, "
        "text: (document.body && document.body.innerText || '').slice(0, 500), "
        "active: document.activeElement ? document.activeElement.tagName + '#' + (document.activeElement.id || '') : ''"
        "})"
    )

    for idx, step in enumerate(steps):
        if finding.category == "dead_click_no_effect" and dead_click_idx == idx:
            lines.append(f"{indent}before_state = page.evaluate({state_js!r})")
            lines.append(f"{indent}_tracking_click_requests = True")
            lines.extend(_emit_python_step(step, finding, target, indent))
            lines.append(f"{indent}_tracking_click_requests = False")
            lines.append(f"{indent}after_state = page.evaluate({state_js!r})")
        else:
            lines.extend(_emit_python_step(step, finding, target, indent))

    if finding.category == "dead_click_no_effect" and dead_click_idx is None:
        click_sel = finding.selector or "button, a"
        lines.append(f"{indent}before_state = page.evaluate({state_js!r})")
        lines.append(f"{indent}_tracking_click_requests = True")
        lines.append(f"{indent}page.locator({click_sel!r}).first.click(timeout=5000)")
        lines.append(f"{indent}page.wait_for_timeout(150)")
        lines.append(f"{indent}_tracking_click_requests = False")
        lines.append(f"{indent}after_state = page.evaluate({state_js!r})")

    lines.append("")
    lines.extend(_emit_python_assertion(finding, steps, indent))
    lines.extend(
        [
            "        finally:",
            "            browser.close()",
            "",
            "",
            'if __name__ == "__main__":',
            f"    {test_fn}()",
            "",
        ]
    )
    return "\n".join(lines)


def _emit_ts_chaos(kind: NetworkChaosKind, pattern: str, indent: str) -> list[str]:
    if kind == "none":
        return [f"{indent}// network_chaos: none"]
    pat = _ts_str(pattern)
    if kind == "empty_json":
        return [
            f"{indent}await page.route({pat}, async (route) => {{",
            f"{indent}  if (['fetch', 'xhr'].includes(route.request().resourceType())) {{",
            f"{indent}    await route.fulfill({{ status: 200, contentType: 'application/json', body: '{{}}' }});",
            f"{indent}  }} else {{",
            f"{indent}    await route.continue();",
            f"{indent}  }}",
            f"{indent}}});",
        ]
    if kind == "http_500":
        return [
            f"{indent}await page.route({pat}, async (route) => {{",
            f"{indent}  if (['fetch', 'xhr'].includes(route.request().resourceType())) {{",
            f"{indent}    await route.fulfill({{ status: 500, contentType: 'application/json', body: '{{\"error\":\"injected_500\"}}' }});",
            f"{indent}  }} else {{",
            f"{indent}    await route.continue();",
            f"{indent}  }}",
            f"{indent}}});",
        ]
    if kind == "broken_images":
        return [
            f"{indent}await page.route({pat}, async (route) => {{",
            f"{indent}  if (route.request().resourceType() === 'image') {{",
            f"{indent}    await route.fulfill({{ status: 404, body: '' }});",
            f"{indent}  }} else {{",
            f"{indent}    await route.continue();",
            f"{indent}  }}",
            f"{indent}}});",
        ]
    if kind == "network_abort":
        return [
            f"{indent}await page.route({pat}, async (route) => {{",
            f"{indent}  if (['fetch', 'xhr'].includes(route.request().resourceType())) {{",
            f"{indent}    await route.abort('failed');",
            f"{indent}  }} else {{",
            f"{indent}    await route.continue();",
            f"{indent}  }}",
            f"{indent}}});",
        ]
    return [f"{indent}// network_chaos: {kind}"]


def _emit_ts_step(
    step: ActionStep,
    finding: ExploitFinding,
    target: str,
    indent: str,
) -> list[str]:
    kind = step.kind
    if kind == "goto":
        url_expr = _normalize_target_expr_ts(step.value, finding, target)
        return [
            f"{indent}await page.goto({url_expr}, {{ waitUntil: 'domcontentloaded', timeout: 15000 }});",
            f"{indent}await page.waitForTimeout(150);",
        ]
    if kind == "click":
        sel = _ts_str(step.selector or finding.selector or "body")
        return [
            f"{indent}await page.locator({sel}).first().click({{ timeout: 5000 }});",
            f"{indent}await page.waitForTimeout(120);",
        ]
    if kind == "double_click":
        sel = _ts_str(step.selector or finding.selector or "body")
        return [
            f"{indent}await page.locator({sel}).first().dblclick({{ timeout: 5000 }});",
            f"{indent}await page.waitForTimeout(120);",
        ]
    if kind == "fill":
        sel = _ts_str(step.selector or finding.selector or "input, textarea")
        return [f"{indent}await page.locator({sel}).first().fill({_ts_str(step.value)}, {{ timeout: 5000 }});"]
    if kind == "select":
        sel = _ts_str(step.selector or finding.selector or "select")
        return [f"{indent}await page.locator({sel}).first().selectOption({_ts_str(step.value)}, {{ timeout: 5000 }});"]
    if kind == "submit":
        if step.selector.strip():
            sel = _ts_str(step.selector)
            return [
                f"{indent}await page.locator({sel}).first().evaluate((el) => {{",
                f"{indent}  if (el instanceof HTMLFormElement) {{ el.requestSubmit ? el.requestSubmit() : el.submit(); }}",
                f"{indent}  else if ('form' in el && (el as HTMLButtonElement).form) {{ (el as HTMLButtonElement).form!.requestSubmit(); }}",
                f"{indent}  else {{ (el as HTMLElement).click(); }}",
                f"{indent}}});",
                f"{indent}await page.waitForTimeout(120);",
            ]
        return [
            f"{indent}await page.evaluate(() => {{ const f = document.querySelector('form'); if (f) {{ f.requestSubmit ? f.requestSubmit() : f.submit(); }} }});",
            f"{indent}await page.waitForTimeout(120);",
        ]
    if kind == "press":
        key = _ts_str(step.value or "Enter")
        if step.selector.strip():
            sel = _ts_str(step.selector)
            return [
                f"{indent}await page.locator({sel}).first().press({key}, {{ timeout: 5000 }});",
                f"{indent}await page.waitForTimeout(120);",
            ]
        return [
            f"{indent}await page.keyboard.press({key});",
            f"{indent}await page.waitForTimeout(120);",
        ]
    if kind == "scroll":
        mode, val = _parse_scroll_target(step)
        if mode == "selector":
            return [f"{indent}await page.locator({_ts_str(str(val))}).first().scrollIntoViewIfNeeded({{ timeout: 5000 }});"]
        val_json = json.dumps(val, ensure_ascii=True)
        return [
            f"{indent}await page.evaluate((target) => window.scrollTo(0, target === 'bottom' ? document.body.scrollHeight : (target === 'top' ? 0 : Number(target) || 0)), {val_json});"
        ]
    if kind == "set_viewport":
        w, h = _resolve_viewport_dimensions(step.value or finding.viewport, step.meta)
        return [f"{indent}await page.setViewportSize({{ width: {w}, height: {h} }});"]
    if kind == "emulate_color_scheme":
        scheme = step.value if step.value in ("dark", "light", "no-preference") else "dark"
        return [f"{indent}await page.emulateMedia({{ colorScheme: {_ts_str(scheme)} }});"]
    if kind == "set_zoom":
        zoom_val = _ts_str(_parse_zoom_value(step))
        return [f"{indent}await page.evaluate((z) => {{ (document.documentElement.style as any).zoom = String(z); }}, {zoom_val});"]
    if kind == "inject_dirty_data":
        sel = _ts_str(step.selector or finding.selector)
        val = _ts_str(step.value)
        return [
            f"{indent}await page.evaluate(([sel, val]) => {{",
            f"{indent}  const el = sel ? document.querySelector(sel) : document.body;",
            f"{indent}  if (!el) return;",
            f"{indent}  if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) {{",
            f"{indent}    el.value = val;",
            f"{indent}    el.dispatchEvent(new Event('input', {{ bubbles: true }}));",
            f"{indent}    el.dispatchEvent(new Event('change', {{ bubbles: true }}));",
            f"{indent}  }} else {{",
            f"{indent}    el.textContent = val;",
            f"{indent}  }}",
            f"{indent}}}, [{sel}, {val}]);",
        ]
    if kind == "set_rtl":
        direction = "ltr" if step.value.strip().lower() == "ltr" else "rtl"
        return [f"{indent}await page.evaluate((d) => {{ document.documentElement.setAttribute('dir', d); }}, {_ts_str(direction)});"]
    if kind == "network_chaos":
        chaos_kind, pattern = _normalize_chaos_params(step, finding)
        return _emit_ts_chaos(chaos_kind, pattern, indent)
    if kind == "keyboard_tab_probe":
        count = _parse_tab_count(step)
        return [
            f"{indent}for (let i = 0; i < {count}; i += 1) {{",
            f"{indent}  await page.keyboard.press('Tab');",
            f"{indent}  tabTrace.push(await page.evaluate(() => {{ const a = document.activeElement; return a ? `${{a.tagName}}#${{a.id || ''}}.${{typeof a.className === 'string' ? a.className : ''}}` : 'NONE'; }}));",
            f"{indent}}}",
        ]
    return [f"{indent}// Unrecognized action step: {_single_line_comment(kind)}"]


def _emit_ts_listeners(finding: ExploitFinding, indent: str) -> list[str]:
    cat = finding.category
    lines: list[str] = []
    if cat in ("uncaught_js_exception", "unhandled_network_failure"):
        lines.append(f"{indent}const pageErrors: string[] = [];")
        lines.append(f"{indent}page.on('pageerror', (err) => pageErrors.push(String(err)));")
    if cat == "console_error":
        lines.append(f"{indent}const consoleErrors: string[] = [];")
        lines.append(
            f"{indent}page.on('console', (msg) => {{ if (msg.type() === 'error') consoleErrors.push(msg.text()); }});"
        )
    if cat == "http_5xx_crash":
        lines.append(f"{indent}const server5xx: string[] = [];")
        lines.append(
            f"{indent}page.on('response', (res) => {{ if (res.status() >= 500) server5xx.push(`${{res.status()}} ${{res.url()}}`); }});"
        )
    if cat == "unhandled_network_failure":
        lines.append(f"{indent}const requestFailures: string[] = [];")
        lines.append(
            f"{indent}page.on('requestfailed', (req) => requestFailures.push(`${{req.url()}}: ${{req.failure()?.errorText || 'failed'}}`));"
        )
    if cat == "dead_click_no_effect":
        lines.append(f"{indent}const requestsAfterClick: string[] = [];")
        lines.append(f"{indent}let trackingClickRequests = false;")
        lines.append(
            f"{indent}page.on('request', (req) => {{ if (trackingClickRequests) requestsAfterClick.push(req.url()); }});"
        )
    return lines


def _emit_ts_assertion(
    finding: ExploitFinding,
    steps: tuple[ActionStep, ...],
    indent: str,
) -> list[str]:
    cat = finding.category
    if cat == "uncaught_js_exception":
        return [f"{indent}expect(pageErrors, 'Uncaught JS exception(s) detected').toEqual([]);"]
    if cat == "console_error":
        return [f"{indent}expect(consoleErrors, 'Console error(s) detected').toEqual([]);"]
    if cat == "http_5xx_crash":
        return [f"{indent}expect(server5xx, 'HTTP 5xx response(s) detected').toEqual([]);"]
    if cat == "unhandled_network_failure":
        has_chaos = finding.chaos_profile.kind != "none" or any(
            s.kind == "network_chaos" for s in steps
        )
        if has_chaos:
            return [
                f"{indent}expect(pageErrors, 'Unhandled JS crash during network chaos').toEqual([]);",
                f"{indent}const bodyText = await page.evaluate(() => (document.body?.innerText || '').trim());",
                f"{indent}expect(bodyText.length, 'Page rendered empty fallback under network failure').toBeGreaterThan(0);",
            ]
        return [
            f"{indent}expect(pageErrors, 'Uncaught JS exception(s) detected').toEqual([]);",
            f"{indent}expect(requestFailures, 'Unhandled network failure(s) detected').toEqual([]);",
        ]
    if cat == "xss_raw_html_reflection":
        return [
            f"{indent}await expect(page.locator('[data-pc-xss-canary=\"1\"]')).toHaveCount(0);",
            f"{indent}const xssFired = await page.evaluate(() => (window as any).__pc_xss_fired || 0);",
            f"{indent}expect(xssFired, 'XSS canary script executed').toBe(0);",
        ]
    if cat == "broken_asset_404":
        img_sel = _ts_str(finding.selector or "img")
        return [
            f"{indent}const imgStates = await page.evaluate((sel) =>",
            f"{indent}  Array.from(document.querySelectorAll(sel))",
            f"{indent}    .flatMap((el) => (el.tagName === 'IMG' ? [el as HTMLImageElement] : Array.from(el.querySelectorAll('img'))))",
            f"{indent}    .map((el) => ({{ src: el.getAttribute('src') || '', complete: el.complete, naturalWidth: el.naturalWidth }})),",
            f"{indent}  {img_sel},",
            f"{indent});",
            f"{indent}for (const img of imgStates) {{",
            f"{indent}  expect(img.complete && img.naturalWidth > 0, `Broken image asset: ${{img.src}}`).toBe(true);",
            f"{indent}}}",
        ]
    if cat == "visual_regression":
        sel = _ts_str(finding.selector)
        return [
            f"{indent}const layoutHealth = await page.evaluate((sel) => {{",
            f"{indent}  const overflowPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);",
            f"{indent}  const target = sel ? document.querySelector(sel) : null;",
            f"{indent}  const rect = target ? target.getBoundingClientRect() : null;",
            f"{indent}  const targetOverflowPx = rect ? Math.max(0, rect.right - window.innerWidth) : 0;",
            f"{indent}  return {{ overflowPx, targetOverflowPx, bodyLen: (document.body?.innerText || '').trim().length }};",
            f"{indent}}}, {sel});",
            f"{indent}expect(layoutHealth.overflowPx, 'Horizontal viewport overflow detected').toBeLessThanOrEqual(2);",
            f"{indent}expect(layoutHealth.targetOverflowPx, 'Target element overflows viewport').toBeLessThanOrEqual(2);",
            f"{indent}expect(layoutHealth.bodyLen, 'Page body rendered empty').toBeGreaterThan(0);",
        ]
    if cat == "dead_click_no_effect":
        return [
            f"{indent}expect(afterState !== beforeState || requestsAfterClick.length > 0, 'Clicking control produced zero state or network change').toBe(true);",
        ]
    if cat == "keyboard_focus_trap":
        return [
            f"{indent}if (tabTrace.length === 0) {{",
            f"{indent}  for (let i = 0; i < 12; i += 1) {{",
            f"{indent}    await page.keyboard.press('Tab');",
            f"{indent}    tabTrace.push(await page.evaluate(() => {{ const a = document.activeElement; return a ? `${{a.tagName}}#${{a.id || ''}}.${{typeof a.className === 'string' ? a.className : ''}}` : 'NONE'; }}));",
            f"{indent}  }}",
            f"{indent}}}",
            f"{indent}const focusableCount = await page.evaluate(() =>",
            f"{indent}  Array.from(document.querySelectorAll('a[href], button, input, select, textarea, [tabindex]:not([tabindex=\"-1\"])'))",
            f"{indent}    .filter((el) => (el as HTMLElement).offsetParent !== null).length",
            f"{indent});",
            f"{indent}if (focusableCount >= 2) {{",
            f"{indent}  expect(new Set(tabTrace).size, 'Keyboard focus trapped on a single control').toBeGreaterThanOrEqual(2);",
            f"{indent}}}",
        ]
    if cat == "modal_unclosable":
        modal_sel = _ts_str(finding.selector or "[role='dialog'], dialog[open], .modal")
        pressed_escape = any(
            s.kind == "press" and s.value.strip().lower() == "escape" for s in steps
        )
        lines: list[str] = []
        if not pressed_escape:
            lines.append(f"{indent}await page.keyboard.press('Escape');")
            lines.append(f"{indent}await page.waitForTimeout(150);")
        lines.append(f"{indent}await expect(page.locator({modal_sel}).first()).toBeHidden();")
        return lines

    return [f"{indent}expect(true).toBe(true);"]


def generate_typescript_repro(finding: ExploitFinding, target: str) -> str:
    """Generate a standalone, runnable TypeScript @playwright/test regression spec."""
    steps = _effective_steps(finding, target)
    init_w, init_h = _resolve_viewport_dimensions(finding.viewport)
    title_comment = _single_line_comment(finding.title)
    summary_comment = _single_line_comment(finding.summary)
    test_title = _ts_str(f"[{finding.finding_id}] {title_comment}")

    dead_click_idx: int | None = None
    if finding.category == "dead_click_no_effect":
        click_indices = [i for i, st in enumerate(steps) if st.kind == "click"]
        if click_indices:
            dead_click_idx = click_indices[-1]

    lines: list[str] = [
        "// Copyright 2026 PixelCritic Contributors",
        "// Licensed under the Apache License, Version 2.0",
        f"// PixelCritic Auto-Generated Repro [{finding.finding_id}] ({finding.severity.upper()} / {finding.category})",
        f"// Title: {title_comment}",
        f"// Summary: {summary_comment}",
        "",
        "import { test, expect } from '@playwright/test';",
        "",
        f"const TARGET_URL = process.env.PIXELCRITIC_TARGET || {_ts_str(target)};",
        "",
        f"test.use({{ viewport: {{ width: {init_w}, height: {init_h} }} }});",
        "",
        f"test({test_title}, async ({{ page }}) => {{",
    ]

    indent = "  "
    needs_tab_trace = finding.category == "keyboard_focus_trap" or any(
        s.kind == "keyboard_tab_probe" for s in steps
    )
    if needs_tab_trace:
        lines.append(f"{indent}const tabTrace: string[] = [];")

    lines.extend(_emit_ts_listeners(finding, indent))
    lines.append("")

    ts_state_fn = (
        "() => JSON.stringify({"
        " url: location.href,"
        " len: document.body ? document.body.innerHTML.length : 0,"
        " text: (document.body?.innerText || '').slice(0, 500),"
        " active: document.activeElement ? `${document.activeElement.tagName}#${document.activeElement.id || ''}` : ''"
        " })"
    )

    for idx, step in enumerate(steps):
        if finding.category == "dead_click_no_effect" and dead_click_idx == idx:
            lines.append(f"{indent}const beforeState = await page.evaluate({ts_state_fn});")
            lines.append(f"{indent}trackingClickRequests = true;")
            lines.extend(_emit_ts_step(step, finding, target, indent))
            lines.append(f"{indent}trackingClickRequests = false;")
            lines.append(f"{indent}const afterState = await page.evaluate({ts_state_fn});")
        else:
            lines.extend(_emit_ts_step(step, finding, target, indent))

    if finding.category == "dead_click_no_effect" and dead_click_idx is None:
        click_sel = _ts_str(finding.selector or "button, a")
        lines.append(f"{indent}const beforeState = await page.evaluate({ts_state_fn});")
        lines.append(f"{indent}trackingClickRequests = true;")
        lines.append(f"{indent}await page.locator({click_sel}).first().click({{ timeout: 5000 }});")
        lines.append(f"{indent}await page.waitForTimeout(150);")
        lines.append(f"{indent}trackingClickRequests = false;")
        lines.append(f"{indent}const afterState = await page.evaluate({ts_state_fn});")

    lines.append("")
    lines.extend(_emit_ts_assertion(finding, steps, indent))
    lines.append("});")
    lines.append("")
    return "\n".join(lines)


def export_repros(
    findings: Sequence[ExploitFinding],
    target: str,
    out_dir: Path | str,
) -> list[ExploitFinding]:
    """Write runnable Python and TypeScript Playwright repros for every finding."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    updated: list[ExploitFinding] = []
    for idx, finding in enumerate(findings, start=1):
        py_name, ts_name, py_func = _repro_filenames(idx, finding)
        py_path = dest / py_name
        ts_path = dest / ts_name

        py_code = generate_python_repro(finding, target, func_name=py_func)
        ts_code = generate_typescript_repro(finding, target)

        py_path.write_text(py_code, encoding="utf-8")
        ts_path.write_text(ts_code, encoding="utf-8")

        updated.append(
            replace(
                finding,
                repro_py_path=str(py_path),
                repro_ts_path=str(ts_path),
            )
        )
    return updated


# ---------------------------------------------------------------------------
# 4. Coding-Agent Repair Brief (SUMMARY.md)
# ---------------------------------------------------------------------------


def _md_inline(text: str, *, max_len: int = 180) -> str:
    cleaned = _single_line_comment(text, max_len=max_len)
    return cleaned.replace("`", "'")


def _format_step_human(step: ActionStep) -> str:
    parts: list[str] = [step.kind]
    if step.selector:
        parts.append(f"selector={_md_inline(step.selector, max_len=80)}")
    if step.value:
        parts.append(f"value={_md_inline(step.value, max_len=100)}")
    if step.payload_id:
        parts.append(f"payload={_md_inline(step.payload_id, max_len=40)}")
    return " | ".join(parts)


def _format_source_location(loc: dict[str, Any]) -> tuple[str, str]:
    file_path = str(loc.get("file") or loc.get("path") or "unknown")
    line_no = loc.get("line")
    pointer = f"{file_path}:{line_no}" if line_no not in (None, "") else file_path
    snippet = str(loc.get("snippet") or "").strip()
    return pointer, snippet


def _display_rel_path(raw_path: str | None, base_dir: Path | None) -> str:
    if not raw_path:
        return ""
    if base_dir is not None:
        try:
            rel = os.path.relpath(Path(raw_path).resolve(), base_dir.resolve())
            if not rel.startswith(".."):
                return Path(rel).as_posix()
        except (OSError, ValueError):
            pass
    return raw_path


def render_summary_markdown(summary: FuzzSummary) -> str:
    """Render a compact coding-agent repair brief ready to paste into Claude Code / Cursor / Codex."""
    vectors_csv = ",".join(summary.vectors)
    viewports_csv = ",".join(summary.viewports)
    repro_cmd = (
        f"pixelcritic fuzz {summary.target} "
        f"--seed {summary.seed} "
        f"--vectors {vectors_csv} "
        f"--viewports {viewports_csv}"
    )
    base_dir = Path(summary.out_dir) if summary.out_dir else None

    lines: list[str] = [
        "# PixelCritic Fuzz Repair Brief",
        "",
        f"- **Target:** `{_md_inline(summary.target, max_len=180)}`",
        f"- **Seed:** `{summary.seed}` | **Duration:** `{summary.duration_ms:.1f} ms`",
        f"- **Coverage:** `{summary.states_explored}` states, `{summary.entry_points_discovered}` entry points, `{summary.actions_executed}` actions",
        (
            f"- **Findings:** `{len(summary.findings)}` total "
            f"(`{summary.critical_count}` critical, `{summary.major_count}` major, `{summary.minor_count}` minor)"
        ),
        f"- **Reproduce Run:** `{_md_inline(repro_cmd, max_len=240)}`",
        "",
    ]

    if not summary.findings:
        lines.extend(
            [
                "## Status: All Clear (0 Exploits)",
                "",
                "No reproducible crashes, security reflections, broken assets, or structural defects were triggered.",
                "",
            ]
        )
        return "\n".join(lines)

    ordered = sorted(
        summary.findings,
        key=lambda f: (_SEVERITY_ORDER.get(f.severity, 9), f.finding_id),
    )

    for finding in ordered:
        steps = finding.minimal_steps or finding.steps
        shrink_note = ""
        if finding.minimal_steps and len(finding.steps) > len(finding.minimal_steps):
            shrink_note = f" (minimized {len(finding.steps)} -> {len(finding.minimal_steps)} steps)"

        lines.extend(
            [
                f"## [{finding.severity.upper()}] {finding.finding_id}: {_md_inline(finding.title, max_len=140)}",
                "",
                (
                    f"- **Category:** `{finding.category}` | **Vector:** `{finding.vector}` | "
                    f"**Viewport:** `{finding.viewport}` | **Occurrences:** `{finding.occurrence_count}`"
                ),
                f"- **URL:** `{_md_inline(finding.url, max_len=160)}`",
            ]
        )
        if finding.selector:
            lines.append(f"- **Selector:** `{_md_inline(finding.selector, max_len=120)}`")
        if finding.chaos_profile.kind != "none":
            lines.append(
                f"- **Network Chaos:** `{finding.chaos_profile.kind}` (`{_md_inline(finding.chaos_profile.url_pattern, max_len=80)}`)"
            )
        if finding.summary:
            lines.append(f"- **Details:** {_md_inline(finding.summary, max_len=240)}")

        lines.append(f"- **Minimal Steps{shrink_note}:**")
        if steps:
            for s_idx, step in enumerate(steps, start=1):
                lines.append(f"  {s_idx}. `{_format_step_human(step)}`")
        else:
            lines.append(f"  1. `goto | value={_md_inline(finding.url or summary.target, max_len=120)}`")

        if finding.source_locations:
            lines.append("- **Candidate Source Locations:**")
            for loc in finding.source_locations[:5]:
                pointer, snippet = _format_source_location(loc)
                if snippet:
                    lines.append(f"  - `{_md_inline(pointer, max_len=120)}` -- `{_md_inline(snippet, max_len=100)}`")
                else:
                    lines.append(f"  - `{_md_inline(pointer, max_len=120)}`")

        if finding.repro_py_path:
            rel_py = _display_rel_path(finding.repro_py_path, base_dir)
            lines.append(f"- **Python Repro:** `{rel_py}` (`python3 {rel_py}` or `pytest {rel_py}`)")
        if finding.repro_ts_path:
            rel_ts = _display_rel_path(finding.repro_ts_path, base_dir)
            lines.append(f"- **TypeScript Repro:** `{rel_ts}` (`npx playwright test {rel_ts}`)")
        if finding.screenshot_path:
            rel_shot = _display_rel_path(finding.screenshot_path, base_dir)
            lines.append(f"- **Screenshot:** `{rel_shot}`")

        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Self-Contained Offline Editorial Visual Bug Reel (report.html)
# ---------------------------------------------------------------------------


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _resolve_screenshot_src(screenshot_path: str | None, html_dir: Path) -> str | None:
    """Resolve a safe offline image src (relative path or base64 data URI); never emits remote URLs."""
    if not screenshot_path:
        return None
    raw = screenshot_path.strip()
    lower = raw.lower()
    if lower.startswith(("http://", "https://", "javascript:", "data:", "vbscript:")):
        return None

    candidate = Path(raw)
    if not candidate.is_absolute():
        rel_candidate = html_dir / candidate
        if rel_candidate.is_file():
            try:
                rel = os.path.relpath(rel_candidate.resolve(), html_dir.resolve())
                if not rel.startswith(".."):
                    return Path(rel).as_posix()
            except (OSError, ValueError):
                pass
        if ".." not in candidate.parts:
            return candidate.as_posix()
        return None

    if candidate.is_file():
        try:
            rel = os.path.relpath(candidate.resolve(), html_dir.resolve())
            if not rel.startswith(".."):
                return Path(rel).as_posix()
        except (OSError, ValueError):
            pass

        mime = _IMAGE_MIME_TYPES.get(candidate.suffix.lower())
        if mime is not None:
            try:
                raw_bytes = candidate.read_bytes()
                if len(raw_bytes) <= _MAX_INLINE_SCREENSHOT_BYTES:
                    b64 = base64.b64encode(raw_bytes).decode("ascii")
                    return f"data:{mime};base64,{b64}"
            except OSError:
                return None
    return None


def _render_evidence_html(finding: ExploitFinding) -> str:
    if not finding.evidence:
        return ""
    rows: list[str] = []
    for key, val in list(finding.evidence.items())[:8]:
        val_str = json.dumps(val, ensure_ascii=False) if isinstance(val, (dict, list)) else str(val)
        if len(val_str) > 220:
            val_str = val_str[:217] + "..."
        rows.append(
            f"<div class='ev-row'><dt>{_esc(key)}</dt><dd><code>{_esc(val_str)}</code></dd></div>"
        )
    return f"<dl class='ev-list'>{''.join(rows)}</dl>"


def _render_source_locations_html(finding: ExploitFinding) -> str:
    if not finding.source_locations:
        return ""
    items: list[str] = []
    for loc in finding.source_locations[:6]:
        pointer, snippet = _format_source_location(loc)
        snip_html = f"<span class='src-snip'>{_esc(snippet[:120])}</span>" if snippet else ""
        items.append(
            f"<li><code class='src-ptr'>{_esc(pointer)}</code>{snip_html}</li>"
        )
    return (
        "<div class='block'>"
        "<div class='block-label'>Candidate Source Locations</div>"
        f"<ul class='src-list'>{''.join(items)}</ul>"
        "</div>"
    )


def _render_steps_html(finding: ExploitFinding, target: str) -> str:
    steps = finding.minimal_steps or finding.steps
    if not steps:
        steps = (ActionStep(kind="goto", value=finding.url or target),)

    shrink_badge = ""
    if finding.minimal_steps and len(finding.steps) > len(finding.minimal_steps):
        shrink_badge = (
            f"<span class='shrink-pill'>Minimized {len(finding.steps)} &rarr; {len(finding.minimal_steps)}</span>"
        )

    items: list[str] = []
    for idx, step in enumerate(steps, start=1):
        meta_bits: list[str] = []
        if step.selector:
            meta_bits.append(f"<code class='step-sel'>{_esc(step.selector)}</code>")
        if step.value:
            shown = step.value if len(step.value) <= 140 else step.value[:137] + "..."
            meta_bits.append(f"<code class='step-val'>{_esc(shown)}</code>")
        if step.payload_id:
            meta_bits.append(f"<span class='step-tag'>{_esc(step.payload_id)}</span>")
        detail_html = " ".join(meta_bits) if meta_bits else "<span class='muted'>default</span>"
        items.append(
            "<li>"
            f"<span class='step-num'>{idx}</span>"
            f"<span class='step-kind'>{_esc(step.kind)}</span>"
            f"<span class='step-detail'>{detail_html}</span>"
            "</li>"
        )

    return (
        "<div class='block'>"
        f"<div class='block-label'>Minimal Repro Trace {shrink_badge}</div>"
        f"<ol class='step-list'>{''.join(items)}</ol>"
        "</div>"
    )


def _render_finding_card_html(
    idx: int,
    finding: ExploitFinding,
    target: str,
    html_dir: Path,
) -> str:
    _, _, py_func = _repro_filenames(idx, finding)
    py_code = generate_python_repro(finding, target, func_name=py_func)
    ts_code = generate_typescript_repro(finding, target)

    rel_py = _display_rel_path(finding.repro_py_path, html_dir)
    rel_ts = _display_rel_path(finding.repro_ts_path, html_dir)
    shot_src = _resolve_screenshot_src(finding.screenshot_path, html_dir)

    if shot_src:
        visual_html = (
            "<figure class='shot-frame'>"
            "<div class='shot-bar'>"
            f"<span class='shot-dot'></span><span class='shot-url'>{_esc(finding.viewport)} &middot; {_esc(finding.url)}</span>"
            "</div>"
            f"<button type='button' class='shot-trigger' data-zoom-src='{_esc(shot_src)}' data-zoom-caption='{_esc(finding.title)}' aria-label='Inspect screenshot full size'>"
            f"<img src='{_esc(shot_src)}' alt='Screenshot for {_esc(finding.finding_id)}' loading='lazy' />"
            "</button>"
            "</figure>"
        )
    else:
        visual_html = (
            "<div class='shot-placeholder'>"
            "<div class='shot-placeholder-eyebrow'>Runtime Exploit Capture</div>"
            f"<div class='shot-placeholder-cat'>{_esc(finding.category)}</div>"
            f"<div class='shot-placeholder-url'>{_esc(finding.url)}</div>"
            f"{f'<code class=\"shot-placeholder-sel\">{_esc(finding.selector)}</code>' if finding.selector else ''}"
            "</div>"
        )

    occ_html = (
        f"<span class='chip chip-neutral'>&times;{int(finding.occurrence_count)}</span>"
        if finding.occurrence_count > 1
        else ""
    )
    chaos_html = (
        f"<span class='chip chip-chaos'>chaos:{_esc(finding.chaos_profile.kind)}</span>"
        if finding.chaos_profile.kind != "none"
        else ""
    )
    selector_line = (
        f"<div class='meta-line'><span class='meta-k'>Selector</span><code>{_esc(finding.selector)}</code></div>"
        if finding.selector
        else ""
    )
    evidence_html = _render_evidence_html(finding)
    source_html = _render_source_locations_html(finding)
    steps_html = _render_steps_html(finding, target)

    sev_cls = finding.severity if finding.severity in ("critical", "major", "minor") else "minor"
    card_id = f"finding-{idx:02d}"
    return (
        f"<article class='bug-card sev-{sev_cls}' id='{card_id}' "
        f"data-severity='{_esc(sev_cls)}' data-vector='{_esc(finding.vector)}'>"
        "<header class='bug-head'>"
        "<div class='bug-badges'>"
        f"<span class='sev-badge sev-{sev_cls}'>{_esc(finding.severity.upper())}</span>"
        f"<span class='chip chip-id'>{_esc(finding.finding_id)}</span>"
        f"<span class='chip chip-cat'>{_esc(finding.category)}</span>"
        f"<span class='chip chip-vec'>{_esc(finding.vector)}</span>"
        f"<span class='chip chip-vp'>{_esc(finding.viewport)}</span>"
        f"{chaos_html}"
        f"{occ_html}"
        "</div>"
        f"<h2 class='bug-title'>{_esc(finding.title)}</h2>"
        f"<p class='bug-summary'>{_esc(finding.summary)}</p>"
        "</header>"
        "<div class='bug-grid'>"
        "<div class='bug-col-visual'>"
        f"{visual_html}"
        "<div class='meta-card'>"
        f"<div class='meta-line'><span class='meta-k'>URL</span><code>{_esc(finding.url)}</code></div>"
        f"{selector_line}"
        f"{evidence_html}"
        "</div>"
        f"{source_html}"
        "</div>"
        "<div class='bug-col-repro'>"
        f"{steps_html}"
        "<div class='block code-block'>"
        "<div class='code-toolbar'>"
        "<div class='code-tabs' role='tablist'>"
        "<button type='button' class='code-tab is-active' data-code-tab='py' role='tab' aria-selected='true'>Python (pytest-playwright)</button>"
        "<button type='button' class='code-tab' data-code-tab='ts' role='tab' aria-selected='false'>TypeScript (@playwright/test)</button>"
        "</div>"
        "<button type='button' class='copy-btn' data-copy-repro>Copy</button>"
        "</div>"
        f"<div class='code-panel' data-code-panel='py'>"
        f"{f'<div class=\"code-path\">{_esc(rel_py)}</div>' if rel_py else ''}"
        f"<pre><code>{_esc(py_code)}</code></pre>"
        "</div>"
        f"<div class='code-panel' data-code-panel='ts' hidden>"
        f"{f'<div class=\"code-path\">{_esc(rel_ts)}</div>' if rel_ts else ''}"
        f"<pre><code>{_esc(ts_code)}</code></pre>"
        "</div>"
        "</div>"
        "</div>"
        "</div>"
        "</article>"
    )


_BUG_REEL_CSS = """
:root {
  --bg: #f6f5f2;
  --surface: #ffffff;
  --surface-subtle: #efede8;
  --code-bg: #15171c;
  --code-fg: #e7ebf2;
  --ink: #16181d;
  --ink-muted: #586070;
  --border: #dddad2;
  --border-strong: #c5c0b6;
  --crit: #b91c1c;
  --crit-bg: #fef2f2;
  --crit-bd: #fecaca;
  --maj: #b45309;
  --maj-bg: #fffbeb;
  --maj-bd: #fde68a;
  --min: #1d4ed8;
  --min-bg: #eff6ff;
  --min-bd: #bfdbfe;
  --ok: #15803d;
  --ok-bg: #f0fdf4;
  --ok-bd: #bbf7d0;
  --accent: #18181b;
  --accent-fg: #ffffff;
  --radius: 12px;
  --sans: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", system-ui, sans-serif;
  --mono: ui-monospace, "SFMono-Regular", "JetBrains Mono", "Fira Code", Menlo, Consolas, monospace;
}

@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #101216;
    --surface: #171a20;
    --surface-subtle: #1f232b;
    --code-bg: #0c0e12;
    --code-fg: #e5eaf2;
    --ink: #f3f4f6;
    --ink-muted: #9ca3af;
    --border: #282d37;
    --border-strong: #39404f;
    --crit: #f87171;
    --crit-bg: #2d1619;
    --crit-bd: #5c242b;
    --maj: #fbbf24;
    --maj-bg: #2c2112;
    --maj-bd: #5c421d;
    --min: #60a5fa;
    --min-bg: #152238;
    --min-bd: #25406b;
    --ok: #4ade80;
    --ok-bg: #13291d;
    --ok-bd: #22543a;
    --accent: #f3f4f6;
    --accent-fg: #101216;
  }
}

:root[data-theme="dark"] {
  --bg: #101216;
  --surface: #171a20;
  --surface-subtle: #1f232b;
  --code-bg: #0c0e12;
  --code-fg: #e5eaf2;
  --ink: #f3f4f6;
  --ink-muted: #9ca3af;
  --border: #282d37;
  --border-strong: #39404f;
  --crit: #f87171;
  --crit-bg: #2d1619;
  --crit-bd: #5c242b;
  --maj: #fbbf24;
  --maj-bg: #2c2112;
  --maj-bd: #5c421d;
  --min: #60a5fa;
  --min-bg: #152238;
  --min-bd: #25406b;
  --ok: #4ade80;
  --ok-bg: #13291d;
  --ok-bd: #22543a;
  --accent: #f3f4f6;
  --accent-fg: #101216;
}

* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); line-height: 1.5; -webkit-font-smoothing: antialiased; }
code, pre { font-family: var(--mono); }

.shell { max-width: 1360px; margin: 0 auto; padding: 28px 24px 64px; }

.topbar {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px;
  padding-bottom: 20px; border-bottom: 1px solid var(--border);
}
.brand-eyebrow { font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--ink-muted); font-weight: 600; }
.brand-title { margin: 2px 0 0; font-size: 24px; font-weight: 700; letter-spacing: -0.02em; }
.topbar-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
.meta-pill {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: 999px;
  background: var(--surface); border: 1px solid var(--border); font-size: 12px; color: var(--ink-muted);
}
.meta-pill strong { color: var(--ink); font-family: var(--mono); font-weight: 600; }
.theme-btn {
  padding: 6px 12px; border-radius: 999px; border: 1px solid var(--border-strong);
  background: var(--surface); color: var(--ink); font-size: 12px; font-weight: 600; cursor: pointer;
}
.theme-btn:hover { background: var(--surface-subtle); }

.metrics {
  display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; margin: 22px 0;
}
@media (max-width: 980px) { .metrics { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 560px) { .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); } }

.metric {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 16px;
}
.metric-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--ink-muted); font-weight: 600; }
.metric-value { margin-top: 6px; font-size: 28px; font-weight: 700; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; line-height: 1.1; }
.metric.is-crit .metric-value { color: var(--crit); }
.metric.is-maj .metric-value { color: var(--maj); }
.metric.is-min .metric-value { color: var(--min); }

.filter-bar {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 12px 14px; margin-bottom: 22px;
}
.filter-groups { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; }
.filter-group { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.filter-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--ink-muted); font-weight: 600; margin-right: 4px; }
.pill {
  border: 1px solid var(--border); background: transparent; color: var(--ink);
  border-radius: 999px; padding: 5px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
}
.pill:hover { background: var(--surface-subtle); }
.pill.is-active { background: var(--accent); color: var(--accent-fg); border-color: var(--accent); }
.filter-count { font-size: 12px; color: var(--ink-muted); font-variant-numeric: tabular-nums; }

.reel { display: flex; flex-direction: column; gap: 20px; }
.bug-card[hidden] { display: none; }
.bug-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  overflow: hidden;
}
.bug-card.sev-critical { border-left: 4px solid var(--crit); }
.bug-card.sev-major { border-left: 4px solid var(--maj); }
.bug-card.sev-minor { border-left: 4px solid var(--min); }

.bug-head { padding: 18px 20px 14px; border-bottom: 1px solid var(--border); }
.bug-badges { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 8px; }
.sev-badge {
  font-size: 11px; font-weight: 700; letter-spacing: 0.06em; padding: 2px 8px; border-radius: 6px; border: 1px solid transparent;
}
.sev-badge.sev-critical { color: var(--crit); background: var(--crit-bg); border-color: var(--crit-bd); }
.sev-badge.sev-major { color: var(--maj); background: var(--maj-bg); border-color: var(--maj-bd); }
.sev-badge.sev-minor { color: var(--min); background: var(--min-bg); border-color: var(--min-bd); }
.chip {
  font-size: 11px; font-family: var(--mono); padding: 2px 8px; border-radius: 6px;
  background: var(--surface-subtle); border: 1px solid var(--border); color: var(--ink-muted);
}
.chip-id { color: var(--ink); font-weight: 600; }
.chip-chaos { color: var(--maj); }
.bug-title { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.015em; word-break: break-word; }
.bug-summary { margin: 6px 0 0; font-size: 14px; color: var(--ink-muted); word-break: break-word; }

.bug-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr); gap: 20px; padding: 18px 20px 20px; }
@media (max-width: 960px) { .bug-grid { grid-template-columns: 1fr; } }

.shot-frame {
  margin: 0; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: var(--surface-subtle);
}
.shot-bar {
  display: flex; align-items: center; gap: 8px; padding: 7px 11px; border-bottom: 1px solid var(--border);
  font-size: 11px; font-family: var(--mono); color: var(--ink-muted);
}
.shot-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--border-strong); flex: none; }
.shot-url { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.shot-trigger {
  display: block; width: 100%; padding: 0; border: 0; background: transparent; cursor: zoom-in;
}
.shot-trigger img { display: block; width: 100%; max-height: 360px; object-fit: contain; background: var(--surface-subtle); }

.shot-placeholder {
  border: 1px dashed var(--border-strong); border-radius: 10px; padding: 22px 18px; background: var(--surface-subtle);
}
.shot-placeholder-eyebrow { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--ink-muted); font-weight: 600; }
.shot-placeholder-cat { margin-top: 6px; font-size: 16px; font-weight: 700; font-family: var(--mono); }
.shot-placeholder-url { margin-top: 6px; font-size: 12px; color: var(--ink-muted); word-break: break-all; }
.shot-placeholder-sel { display: inline-block; margin-top: 10px; font-size: 12px; padding: 3px 7px; border-radius: 6px; background: var(--surface); border: 1px solid var(--border); }

.meta-card {
  margin-top: 12px; padding: 12px 14px; border-radius: 10px; border: 1px solid var(--border); background: var(--surface-subtle);
  font-size: 12px;
}
.meta-line { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 6px; align-items: baseline; }
.meta-line:last-child { margin-bottom: 0; }
.meta-k { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-muted); font-weight: 600; min-width: 64px; }
.meta-line code { font-size: 12px; word-break: break-all; }

.ev-list { margin: 10px 0 0; padding-top: 10px; border-top: 1px solid var(--border); display: grid; gap: 6px; }
.ev-row { display: grid; grid-template-columns: 110px minmax(0, 1fr); gap: 8px; align-items: baseline; }
.ev-row dt { font-size: 11px; color: var(--ink-muted); font-family: var(--mono); overflow-wrap: anywhere; }
.ev-row dd { margin: 0; font-size: 12px; overflow-wrap: anywhere; }

.block { margin-top: 14px; }
.bug-col-repro > .block:first-child { margin-top: 0; }
.block-label {
  display: flex; align-items: center; gap: 8px; font-size: 11px; text-transform: uppercase;
  letter-spacing: 0.08em; color: var(--ink-muted); font-weight: 700; margin-bottom: 8px;
}
.shrink-pill {
  font-size: 10px; text-transform: none; letter-spacing: 0; padding: 2px 7px; border-radius: 999px;
  background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok-bd); font-family: var(--mono);
}

.step-list { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
.step-list li {
  display: grid; grid-template-columns: 22px auto minmax(0, 1fr); gap: 8px; align-items: start;
  padding: 7px 10px; border-radius: 8px; background: var(--surface-subtle); border: 1px solid var(--border); font-size: 12px;
}
.step-num {
  display: inline-flex; align-items: center; justify-content: center; width: 20px; height: 20px; border-radius: 6px;
  background: var(--surface); border: 1px solid var(--border); font-size: 11px; font-family: var(--mono); font-weight: 700;
}
.step-kind { font-family: var(--mono); font-weight: 700; font-size: 11px; color: var(--ink); padding-top: 2px; }
.step-detail { display: flex; flex-wrap: wrap; gap: 6px; overflow-wrap: anywhere; }
.step-sel, .step-val {
  font-size: 11px; padding: 1px 6px; border-radius: 5px; background: var(--surface); border: 1px solid var(--border);
  overflow-wrap: anywhere;
}
.step-tag { font-size: 10px; padding: 1px 6px; border-radius: 999px; background: var(--min-bg); color: var(--min); }
.muted { color: var(--ink-muted); }

.src-list { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
.src-list li {
  padding: 7px 10px; border-radius: 8px; background: var(--surface-subtle); border: 1px solid var(--border);
  display: flex; flex-direction: column; gap: 3px;
}
.src-ptr { font-size: 12px; font-weight: 700; color: var(--ink); word-break: break-all; }
.src-snip { font-size: 11px; font-family: var(--mono); color: var(--ink-muted); overflow-wrap: anywhere; }

.code-block { border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: var(--code-bg); }
.code-toolbar {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 8px 10px; background: var(--surface-subtle); border-bottom: 1px solid var(--border);
}
.code-tabs { display: flex; gap: 4px; flex-wrap: wrap; }
.code-tab {
  border: 1px solid transparent; background: transparent; color: var(--ink-muted);
  border-radius: 6px; padding: 4px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
}
.code-tab.is-active { background: var(--surface); color: var(--ink); border-color: var(--border); }
.copy-btn {
  border: 1px solid var(--border-strong); background: var(--surface); color: var(--ink);
  border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 700; cursor: pointer;
}
.copy-btn:hover { background: var(--accent); color: var(--accent-fg); }
.code-panel[hidden] { display: none; }
.code-path {
  padding: 6px 12px; font-size: 11px; font-family: var(--mono); color: #9ca3af;
  border-bottom: 1px solid #222630; background: #111318; word-break: break-all;
}
.code-panel pre {
  margin: 0; padding: 12px 14px; overflow-x: auto; max-height: 320px;
  font-size: 12px; line-height: 1.5; color: var(--code-fg);
}

.clean-state {
  background: var(--ok-bg); border: 1px solid var(--ok-bd); border-radius: var(--radius);
  padding: 36px 28px; text-align: center;
}
.clean-state h2 { margin: 0; color: var(--ok); font-size: 22px; }
.clean-state p { margin: 8px auto 0; max-width: 560px; color: var(--ink-muted); font-size: 14px; }

.lightbox {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.82); display: flex; align-items: center; justify-content: center;
  padding: 24px; z-index: 999;
}
.lightbox[hidden] { display: none; }
.lightbox-inner {
  max-width: 92vw; max-height: 90vh; background: var(--surface); border-radius: 12px; padding: 12px;
  display: flex; flex-direction: column; gap: 10px;
}
.lightbox-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; font-size: 13px; font-weight: 600; }
.lightbox-close {
  border: 1px solid var(--border-strong); background: var(--surface-subtle); color: var(--ink);
  border-radius: 6px; padding: 4px 10px; cursor: pointer; font-weight: 700;
}
.lightbox-inner img { max-width: 100%; max-height: 78vh; object-fit: contain; border-radius: 8px; }
"""


_BUG_REEL_JS = """
(() => {
  const root = document.documentElement;
  const themeBtn = document.querySelector('[data-toggle-theme]');
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      const current = root.getAttribute('data-theme');
      const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
      const isDark = current ? current === 'dark' : prefersDark;
      const next = isDark ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      themeBtn.textContent = next === 'dark' ? 'Light Mode' : 'Dark Mode';
    });
  }

  let activeSeverity = 'all';
  let activeVector = 'all';
  const cards = Array.from(document.querySelectorAll('.bug-card'));
  const countEl = document.querySelector('[data-visible-count]');

  function applyFilters() {
    let shown = 0;
    for (const card of cards) {
      const sevOk = activeSeverity === 'all' || card.dataset.severity === activeSeverity;
      const vecOk = activeVector === 'all' || card.dataset.vector === activeVector;
      const visible = sevOk && vecOk;
      card.hidden = !visible;
      if (visible) shown += 1;
    }
    if (countEl) {
      countEl.textContent = `Showing ${shown} of ${cards.length}`;
    }
  }

  for (const btn of document.querySelectorAll('[data-filter-severity]')) {
    btn.addEventListener('click', () => {
      activeSeverity = btn.getAttribute('data-filter-severity') || 'all';
      for (const peer of document.querySelectorAll('[data-filter-severity]')) {
        peer.classList.toggle('is-active', peer === btn);
      }
      applyFilters();
    });
  }

  for (const btn of document.querySelectorAll('[data-filter-vector]')) {
    btn.addEventListener('click', () => {
      activeVector = btn.getAttribute('data-filter-vector') || 'all';
      for (const peer of document.querySelectorAll('[data-filter-vector]')) {
        peer.classList.toggle('is-active', peer === btn);
      }
      applyFilters();
    });
  }

  for (const card of cards) {
    const tabs = Array.from(card.querySelectorAll('[data-code-tab]'));
    const panels = Array.from(card.querySelectorAll('[data-code-panel]'));
    for (const tab of tabs) {
      tab.addEventListener('click', () => {
        const lang = tab.getAttribute('data-code-tab');
        for (const t of tabs) {
          const active = t === tab;
          t.classList.toggle('is-active', active);
          t.setAttribute('aria-selected', active ? 'true' : 'false');
        }
        for (const p of panels) {
          p.hidden = p.getAttribute('data-code-panel') !== lang;
        }
      });
    }

    const copyBtn = card.querySelector('[data-copy-repro]');
    if (copyBtn) {
      copyBtn.addEventListener('click', async () => {
        const activePanel = panels.find((p) => !p.hidden) || panels[0];
        const codeEl = activePanel ? activePanel.querySelector('code') : null;
        const text = codeEl ? codeEl.textContent || '' : '';
        try {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(text);
          }
          copyBtn.textContent = 'Copied';
          setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1400);
        } catch (_err) {
          copyBtn.textContent = 'Copy';
        }
      });
    }
  }

  const lightbox = document.querySelector('[data-lightbox]');
  const lightboxImg = document.querySelector('[data-lightbox-img]');
  const lightboxCap = document.querySelector('[data-lightbox-caption]');
  const lightboxClose = document.querySelector('[data-lightbox-close]');
  if (lightbox && lightboxImg && lightboxCap) {
    for (const trigger of document.querySelectorAll('[data-zoom-src]')) {
      trigger.addEventListener('click', () => {
        lightboxImg.setAttribute('src', trigger.getAttribute('data-zoom-src') || '');
        lightboxCap.textContent = trigger.getAttribute('data-zoom-caption') || '';
        lightbox.hidden = false;
      });
    }
    const closeBox = () => { lightbox.hidden = true; };
    if (lightboxClose) lightboxClose.addEventListener('click', closeBox);
    lightbox.addEventListener('click', (ev) => { if (ev.target === lightbox) closeBox(); });
    document.addEventListener('keydown', (ev) => { if (ev.key === 'Escape' && !lightbox.hidden) closeBox(); });
  }

  applyFilters();
})();
"""


def render_html_bug_reel(summary: FuzzSummary, out_path: Path | str) -> Path:
    """Render a self-contained, offline, XSS-safe HTML visual bug reel to out_path."""
    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    html_dir = target_path.parent

    total = len(summary.findings)
    duration_label = (
        f"{summary.duration_ms / 1000.0:.2f}s"
        if summary.duration_ms >= 1000.0
        else f"{summary.duration_ms:.0f}ms"
    )

    present_vectors: list[str] = list(
        dict.fromkeys(
            [str(v) for v in summary.vectors] + [str(f.vector) for f in summary.findings]
        )
    )
    vector_pills = [
        "<button type='button' class='pill is-active' data-filter-vector='all'>All Vectors</button>"
    ]
    for vec in present_vectors:
        vector_pills.append(
            f"<button type='button' class='pill' data-filter-vector='{_esc(vec)}'>{_esc(vec)}</button>"
        )

    cards_html = "\n".join(
        _render_finding_card_html(idx, finding, summary.target, html_dir)
        for idx, finding in enumerate(summary.findings, start=1)
    )

    if total == 0:
        body_section = (
            "<section class='clean-state'>"
            "<h2>All Clear &mdash; 0 Exploits Reproduced</h2>"
            f"<p>Explored {int(summary.states_explored)} state(s), discovered {int(summary.entry_points_discovered)} "
            f"interactive entry point(s), and executed {int(summary.actions_executed)} deterministic action(s) "
            f"with seed <code>{_esc(summary.seed)}</code>.</p>"
            "</section>"
        )
    else:
        body_section = (
            "<section class='filter-bar' aria-label='Filter findings'>"
            "<div class='filter-groups'>"
            "<div class='filter-group'>"
            "<span class='filter-label'>Severity</span>"
            f"<button type='button' class='pill is-active' data-filter-severity='all'>All ({total})</button>"
            f"<button type='button' class='pill' data-filter-severity='critical'>Critical ({summary.critical_count})</button>"
            f"<button type='button' class='pill' data-filter-severity='major'>Major ({summary.major_count})</button>"
            f"<button type='button' class='pill' data-filter-severity='minor'>Minor ({summary.minor_count})</button>"
            "</div>"
            "<div class='filter-group'>"
            "<span class='filter-label'>Vector</span>"
            f"{''.join(vector_pills)}"
            "</div>"
            "</div>"
            f"<div class='filter-count' data-visible-count>Showing {total} of {total}</div>"
            "</section>"
            f"<section class='reel'>{cards_html}</section>"
        )

    doc = (
        "<!doctype html>\n"
        "<html lang='en'>\n"
        "<head>\n"
        "<meta charset='utf-8' />\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1' />\n"
        f"<title>PixelCritic Bug Reel &middot; {_esc(summary.target)}</title>\n"
        f"<style>{_BUG_REEL_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        "<main class='shell'>\n"
        "<header class='topbar'>\n"
        "<div>\n"
        "<div class='brand-eyebrow'>PixelCritic Deterministic UI Fuzzer</div>\n"
        "<h1 class='brand-title'>Visual Bug Reel</h1>\n"
        "</div>\n"
        "<div class='topbar-meta'>\n"
        f"<span class='meta-pill'>Target <strong>{_esc(summary.target)}</strong></span>\n"
        f"<span class='meta-pill'>Seed <strong>{_esc(summary.seed)}</strong></span>\n"
        f"<span class='meta-pill'>Runtime <strong>{_esc(duration_label)}</strong></span>\n"
        f"<span class='meta-pill'>Viewports <strong>{_esc(', '.join(summary.viewports))}</strong></span>\n"
        "<button type='button' class='theme-btn' data-toggle-theme>Toggle Theme</button>\n"
        "</div>\n"
        "</header>\n"
        "<section class='metrics' aria-label='Fuzzing summary metrics'>\n"
        f"<div class='metric'><div class='metric-label'>States Explored</div><div class='metric-value'>{int(summary.states_explored)}</div></div>\n"
        f"<div class='metric'><div class='metric-label'>Entry Points</div><div class='metric-value'>{int(summary.entry_points_discovered)}</div></div>\n"
        f"<div class='metric'><div class='metric-label'>Actions Executed</div><div class='metric-value'>{int(summary.actions_executed)}</div></div>\n"
        f"<div class='metric is-crit'><div class='metric-label'>Critical Exploits</div><div class='metric-value'>{summary.critical_count}</div></div>\n"
        f"<div class='metric is-maj'><div class='metric-label'>Major Exploits</div><div class='metric-value'>{summary.major_count}</div></div>\n"
        f"<div class='metric is-min'><div class='metric-label'>Minor Exploits</div><div class='metric-value'>{summary.minor_count}</div></div>\n"
        "</section>\n"
        f"{body_section}\n"
        "</main>\n"
        "<div class='lightbox' data-lightbox hidden role='dialog' aria-modal='true'>\n"
        "<div class='lightbox-inner'>\n"
        "<div class='lightbox-head'>\n"
        "<span data-lightbox-caption></span>\n"
        "<button type='button' class='lightbox-close' data-lightbox-close>Close</button>\n"
        "</div>\n"
        "<img data-lightbox-img alt='Expanded screenshot preview' />\n"
        "</div>\n"
        "</div>\n"
        f"<script>{_BUG_REEL_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )

    target_path.write_text(doc, encoding="utf-8")
    return target_path


# ---------------------------------------------------------------------------
# 6. Full Artifact Bundle Writer
# ---------------------------------------------------------------------------


def write_fuzz_artifacts(summary: FuzzSummary, out_dir: Path | str) -> FuzzSummary:
    """Write report.json, SUMMARY.md, report.html, and repros/*.{py,spec.ts} to out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    repros_dir = out_path / "repros"

    exported_findings = export_repros(summary.findings, summary.target, repros_dir)

    report_json_path = out_path / "report.json"
    summary_md_path = out_path / "SUMMARY.md"
    report_html_path = out_path / "report.html"

    updated = replace(
        summary,
        findings=tuple(exported_findings),
        out_dir=str(out_path),
        report_html_path=str(report_html_path),
        report_json_path=str(report_json_path),
        summary_md_path=str(summary_md_path),
    )

    report_json_path.write_text(
        json.dumps(updated.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary_md_path.write_text(render_summary_markdown(updated), encoding="utf-8")
    render_html_bug_reel(updated, report_html_path)

    return updated


__all__ = [
    "SETUP_ACTION_KINDS",
    "export_repros",
    "generate_python_repro",
    "generate_typescript_repro",
    "minimize_exploit_steps",
    "render_html_bug_reel",
    "render_summary_markdown",
    "write_fuzz_artifacts",
]
