# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic delta-debug trace minimizer, canonical Playwright repro exporter, and regression report."""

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

DEFAULT_KEYBOARD_TAB_COUNT = 16

_DIRTY_DATA_MODES: frozenset[str] = frozenset({"long_copy", "extreme_numbers", "rtl_flip"})
_DIRTY_DATA_LONG_COPY_SUFFIX: str = " [Erweiterte Konfigurationsbeschreibung]"

_SINGULAR_API_SEGMENTS: tuple[str, ...] = (
    "me",
    "self",
    "current",
    "profile",
    "user",
    "account",
    "session",
    "auth",
    "config",
    "configuration",
    "status",
    "health",
    "summary",
    "detail",
    "details",
    "item",
    "cart",
    "checkout",
    "settings",
    "address",
    "progress",
    "access",
    "dashboard",
    "overview",
    "info",
    "coupon",
)

_EVIDENCE_LEVEL_LABELS: dict[str, str] = {
    "observed": "OBSERVED",
    "reproduced": "REPRODUCED",
    "regression_test_verified": "REGRESSION TEST VERIFIED",
}

_CLASSIFICATION_LABELS: dict[str, str] = {
    "pr_regression": "PR Regression",
    "stress_induced": "Stress-Induced",
    "newly_discovered_state": "Newly Discovered",
    "existing_debt": "Existing Debt",
}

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
    raw = step.meta.get("max_tabs", step.meta.get("count"))
    if isinstance(raw, int) and raw > 0:
        return min(raw, 50)
    if step.value.strip().isdigit():
        return max(1, min(int(step.value.strip()), 50))
    return DEFAULT_KEYBOARD_TAB_COUNT


def _parse_zoom_value(step: ActionStep) -> str:
    if isinstance(step.meta.get("zoom_percent"), (int, float)):
        pct = max(25, min(500, int(round(float(step.meta["zoom_percent"])))))
        return f"{pct}%"
    if isinstance(step.meta.get("factor"), (int, float)):
        pct = max(25, min(500, int(round(float(step.meta["factor"]) * 100))))
        return f"{pct}%"
    raw = str(step.meta.get("zoom") or step.value or "200%").strip()
    if not raw:
        return "200%"
    if raw.endswith("%"):
        try:
            pct = max(25, min(500, int(round(float(raw[:-1])))))
            return f"{pct}%"
        except ValueError:
            return raw
    try:
        val = float(raw)
        pct = int(round(val * 100)) if val <= 10.0 else int(round(val))
        pct = max(25, min(500, pct))
        return f"{pct}%"
    except ValueError:
        return raw


def _dirty_data_mode(step: ActionStep) -> str | None:
    raw = (step.value or str(step.meta.get("mode", ""))).strip().lower()
    if raw in _DIRTY_DATA_MODES:
        return raw
    return None


def _resolve_select_action(step: ActionStep) -> tuple[str, str]:
    resolved = step.meta.get("resolved_value")
    if isinstance(resolved, str) and resolved:
        return ("value", resolved)
    val_low = step.value.strip().lower()
    if val_low in ("first", "last"):
        return ("index", val_low)
    strat = str(step.meta.get("select_strategy", "")).strip().lower()
    if not step.value.strip() and strat in ("first", "last"):
        return ("index", strat)
    return ("value", step.value)


def _extract_expected_error_signature(finding: ExploitFinding) -> str:
    ev = finding.evidence or {}
    if finding.category == "uncaught_js_exception":
        raw = str(ev.get("error") or ev.get("message") or ev.get("error_signature") or "").strip()
    elif finding.category == "console_error":
        raw = str(
            ev.get("text") or ev.get("error") or ev.get("message") or ev.get("error_signature") or ""
        ).strip()
    else:
        raw = ""
    if not raw:
        return ""
    return raw.splitlines()[0].strip()[:160]


def _extract_storage_state_path(finding: ExploitFinding) -> str:
    ev = finding.evidence or {}
    raw = ev.get("storage_state_path")
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else ""


def _evidence_level_label(level: str) -> str:
    return _EVIDENCE_LEVEL_LABELS.get(str(level or "").strip().lower(), "OBSERVED")


def _evidence_level_counts(findings: Sequence[ExploitFinding]) -> tuple[int, int, int]:
    """Return (reproduced_count, observed_count, verified_count) across findings."""
    verified = 0
    reproduced = 0
    for finding in findings:
        lvl = str(finding.evidence_level or "").strip().lower()
        if lvl == "regression_test_verified":
            verified += 1
            reproduced += 1
        elif lvl == "reproduced":
            reproduced += 1
    observed = len(findings) - reproduced
    return reproduced, observed, verified


def _classification_label(classification: str) -> str:
    return _CLASSIFICATION_LABELS.get(
        str(classification or "").strip().lower(),
        "Newly Discovered",
    )


def _is_incomplete_run(summary: FuzzSummary) -> bool:
    return summary.execution_status != "complete" or int(summary.actions_failed) > 0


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

_APPLY_DIRTY_DATA_REPRO_JS = r"""({ mode, suffix }) => {
  if (mode === 'rtl_flip') {
    document.documentElement.setAttribute('dir', 'rtl');
    return;
  }
  const isHidden = (el) => {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return true;
    const tag = el.tagName;
    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT' || tag === 'TEMPLATE' || tag === 'SVG') {
      return true;
    }
    if (el.hidden) return true;
    const cs = window.getComputedStyle(el);
    return (
      cs.display === 'none' ||
      cs.visibility === 'hidden' ||
      cs.visibility === 'collapse' ||
      cs.contentVisibility === 'hidden'
    );
  };
  const isLongCopyTarget = (el) => {
    const tag = el.tagName;
    if (tag === 'A' && el.closest && el.closest('header, nav') && window.getComputedStyle(el).whiteSpace === 'nowrap') {
      return false;
    }
    if (/^H[1-6]$/.test(tag) || tag === 'BUTTON' || tag === 'A' || tag === 'TH' || tag === 'TD') {
      return true;
    }
    const role = (el.getAttribute('role') || '').toLowerCase();
    if (role === 'heading' || role === 'button' || role === 'tab' || role === 'menuitem') return true;
    const cls = typeof el.className === 'string' ? el.className : '';
    return /\b(?:badge|pill|tag|chip|kpi|stat)\b/i.test(cls) || /(?:badge|pill|chip)/i.test(cls);
  };
  const mutateNumericText = (raw) => {
    let out = raw;
    out = out.replace(/\$\s?\d[\d,]*(?:\.\d+)?/g, '$9,999,999.99');
    out = out.replace(/\u20ac\s?\d[\d,]*(?:\.\d+)?/g, '\u20ac9,999,999.99');
    out = out.replace(/\u00a3\s?\d[\d,]*(?:\.\d+)?/g, '\u00a39,999,999.99');
    out = out.replace(/\u00a5\s?\d[\d,]*(?:\.\d+)?/g, '\u00a59,999,999');
    out = out.replace(/\b\d+(?:\.\d+)?%/g, '999.99%');
    if (out === raw) {
      out = out.replace(/(?<![A-Za-z_#:\$\u20ac\u00a3\u00a5-])\b\d[\d,]*(?:\.\d+)?\b(?![A-Za-z_%])/g, '9,999,999');
    }
    return out;
  };
  const seen = new Set();
  const walk = (node, insideTarget) => {
    if (!node) return;
    if (node.nodeType === Node.TEXT_NODE) {
      if (seen.has(node)) return;
      const val = node.nodeValue || '';
      if (!val.trim()) return;
      if (mode === 'long_copy') {
        if (!insideTarget) return;
        seen.add(node);
        if (!val.includes(suffix)) node.nodeValue = val.replace(/\s+$/, '') + suffix;
      } else if (mode === 'extreme_numbers') {
        seen.add(node);
        const nextVal = mutateNumericText(val);
        if (nextVal !== val) node.nodeValue = nextVal;
      }
      return;
    }
    if (node.nodeType === Node.ELEMENT_NODE) {
      if (isHidden(node)) return;
      const nextInside = insideTarget || (mode === 'long_copy' && isLongCopyTarget(node));
      if (node.shadowRoot) {
        for (const child of node.shadowRoot.childNodes) walk(child, nextInside);
      }
      for (const child of node.childNodes) walk(child, nextInside);
    }
  };
  walk(document.body || document.documentElement, false);
}"""

_ACTIVE_ELEMENT_SIG_JS = (
    "() => {"
    " const pathOf = (el) => {"
    "  const segs = [];"
    "  let cur = el;"
    "  while (cur && cur.nodeType === Node.ELEMENT_NODE) {"
    "   if (cur.id) { segs.unshift(cur.tagName + '#' + cur.id); break; }"
    "   let idx = 1;"
    "   let sib = cur.previousElementSibling;"
    "   while (sib) { if (sib.tagName === cur.tagName) idx += 1; sib = sib.previousElementSibling; }"
    "   segs.unshift(cur.tagName + ':nth(' + idx + ')');"
    "   cur = cur.parentElement;"
    "  }"
    "  return segs.join('>');"
    " };"
    " let a = document.activeElement;"
    " const hosts = [];"
    " while (a && a.shadowRoot && a.shadowRoot.activeElement) {"
    "  hosts.push(pathOf(a));"
    "  a = a.shadowRoot.activeElement;"
    " }"
    " if (!a || a === document.body || a === document.documentElement) return 'BODY';"
    " const local = pathOf(a);"
    " return hosts.length ? hosts.join('>>') + '>>' + local : local;"
    "}"
)

_COUNT_FOCUSABLE_JS = (
    "() => {"
    " const isVisible = (el) => {"
    "  let cur = el;"
    "  while (cur && cur.nodeType === Node.ELEMENT_NODE) {"
    "   if (cur.hidden || cur.getAttribute('aria-hidden') === 'true') return false;"
    "   const cs = window.getComputedStyle(cur);"
    "   if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse' || parseFloat(cs.opacity) === 0) return false;"
    "   const r = cur.getRootNode();"
    "   cur = cur.parentElement || (r instanceof ShadowRoot ? r.host : null);"
    "  }"
    "  const rect = el.getBoundingClientRect();"
    "  return rect.width > 0 && rect.height > 0;"
    " };"
    " const isTabbable = (el) => {"
    "  if (!isVisible(el)) return false;"
    "  if (el.disabled === true || el.getAttribute('aria-disabled') === 'true' || Boolean(el.closest && el.closest('fieldset[disabled]'))) return false;"
    "  const tiAttr = el.getAttribute('tabindex');"
    "  if (tiAttr !== null) { const ti = parseInt(tiAttr, 10); if (!Number.isNaN(ti)) return ti >= 0; }"
    "  const tag = el.tagName.toLowerCase();"
    "  if (tag === 'a' && el.hasAttribute('href')) return true;"
    "  if (tag === 'button' || tag === 'textarea' || tag === 'select' || tag === 'summary') return true;"
    "  if (tag === 'input' && (el.getAttribute('type') || 'text').toLowerCase() !== 'hidden') return true;"
    "  return Boolean(el.isContentEditable);"
    " };"
    " let total = 0;"
    " const walk = (root) => {"
    "  if (!root) return;"
    "  for (const el of root.children || []) {"
    "   if (isTabbable(el)) total += 1;"
    "   if (el.shadowRoot) walk(el.shadowRoot);"
    "   walk(el);"
    "  }"
    " };"
    " walk(document);"
    " return total;"
    "}"
)

_MODAL_CLOSE_BUTTON_SELECTOR = (
    'button[aria-label*="close" i], '
    'button[title*="close" i], '
    '[data-dismiss="modal"], '
    '[data-bs-dismiss="modal"], '
    '.modal-close, '
    '.close, '
    'form[method="dialog"] button'
)


def _emit_python_chaos(
    kind: NetworkChaosKind,
    pattern: str,
    indent: str,
    *,
    handler_idx: int = 0,
) -> list[str]:
    if kind == "none":
        return [f"{indent}# network_chaos: none"]

    fn_name = f"_handle_chaos_{handler_idx}" if handler_idx > 0 else "_handle_chaos"
    lines: list[str] = [
        f"{indent}def {fn_name}(route) -> None:",
        f"{indent}    req = route.request",
        f"{indent}    if _target_origin is not None and _origin_of(req.url) != _target_origin:",
        f"{indent}        route.fallback()",
        f"{indent}        return",
        f'{indent}    if req.resource_type == "document":',
        f"{indent}        route.fallback()",
        f"{indent}        return",
    ]
    if kind == "empty_json":
        lines.extend(
            [
                f'{indent}    if req.resource_type in ("fetch", "xhr"):',
                f'{indent}        body = "{{}}" if _is_singular_endpoint(req.url) else "[]"',
                f"{indent}        route.fulfill(",
                f"{indent}            status=200,",
                f'{indent}            content_type="application/json; charset=utf-8",',
                f'{indent}            headers={{"X-PixelCritic-Chaos": "1"}},',
                f"{indent}            body=body,",
                f"{indent}        )",
                f"{indent}        return",
            ]
        )
    elif kind == "http_500":
        lines.extend(
            [
                f'{indent}    if req.resource_type in ("fetch", "xhr"):',
                f"{indent}        route.fulfill(",
                f"{indent}            status=500,",
                f'{indent}            content_type="application/json; charset=utf-8",',
                f'{indent}            headers={{"X-PixelCritic-Chaos": "1"}},',
                f'{indent}            body=\'{{"error":"Injected 500 chaos"}}\',',
                f"{indent}        )",
                f"{indent}        return",
            ]
        )
    elif kind == "broken_images":
        lines.extend(
            [
                f'{indent}    if req.resource_type == "image":',
                f"{indent}        route.fulfill(",
                f"{indent}            status=404,",
                f'{indent}            content_type="text/plain; charset=utf-8",',
                f'{indent}            headers={{"X-PixelCritic-Chaos": "1"}},',
                f'{indent}            body="Injected 404 image chaos",',
                f"{indent}        )",
                f"{indent}        return",
            ]
        )
    elif kind == "network_abort":
        lines.extend(
            [
                f'{indent}    if req.resource_type in ("fetch", "xhr"):',
                f'{indent}        route.abort("failed")',
                f"{indent}        return",
            ]
        )
    lines.extend(
        [
            f"{indent}    route.fallback()",
            f"{indent}page.route({pattern!r}, {fn_name})",
        ]
    )
    return lines


def _emit_python_step(
    step: ActionStep,
    finding: ExploitFinding,
    target: str,
    indent: str,
    *,
    chaos_idx: int = 0,
) -> list[str]:
    kind = step.kind
    if kind == "goto":
        url_expr = _normalize_target_expr_py(step.value, finding, target)
        return [
            f'{indent}page.goto({url_expr}, wait_until="load", timeout=15000)',
            f"{indent}_settle_page(page)",
            f"{indent}page.wait_for_timeout(80)",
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
        return [f"{indent}_fill_resilient(page, {sel!r}, {step.value!r})"]
    if kind == "select":
        sel = step.selector or finding.selector or "select"
        sel_mode, sel_val = _resolve_select_action(step)
        if sel_mode == "index":
            if sel_val == "last":
                idx_js = (
                    "(el) => { const enabled = Array.from(el.options || [])"
                    ".map((o, i) => ({ i, disabled: o.disabled || Boolean(o.closest && o.closest('optgroup[disabled]')) }))"
                    ".filter((o) => !o.disabled);"
                    " return enabled.length ? enabled[enabled.length - 1].i : Math.max(0, (el.options || []).length - 1); }"
                )
            else:
                idx_js = (
                    "(el) => { const enabled = Array.from(el.options || [])"
                    ".map((o, i) => ({ i, disabled: o.disabled || Boolean(o.closest && o.closest('optgroup[disabled]')) }))"
                    ".filter((o) => !o.disabled);"
                    " return enabled.length ? enabled[0].i : 0; }"
                )
            return [
                f"{indent}_select_loc = page.locator({sel!r}).first",
                f"{indent}_select_idx = _select_loc.evaluate({idx_js!r})",
                f"{indent}_select_loc.select_option(index=int(_select_idx), timeout=5000)",
            ]
        return [f"{indent}page.locator({sel!r}).first.select_option({sel_val!r}, timeout=5000)"]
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
        dirty_mode = _dirty_data_mode(step)
        if dirty_mode is not None:
            return [
                f"{indent}page.evaluate(",
                f"{indent}    _APPLY_DIRTY_DATA_JS,",
                f'{indent}    {{"mode": {dirty_mode!r}, "suffix": {_DIRTY_DATA_LONG_COPY_SUFFIX!r}}},',
                f"{indent})",
                f"{indent}page.wait_for_timeout(70)",
            ]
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
        return _emit_python_chaos(chaos_kind, pattern, indent, handler_idx=chaos_idx)
    if kind == "keyboard_tab_probe":
        count = _parse_tab_count(step)
        return [
            f"{indent}for _ in range({count}):",
            f'{indent}    page.keyboard.press("Tab")',
            f"{indent}    _tab_trace.append(",
            f"{indent}        page.evaluate({_ACTIVE_ELEMENT_SIG_JS!r})",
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
    *,
    modal_precondition_emitted: bool = False,
) -> list[str]:
    cat = finding.category
    if cat == "uncaught_js_exception":
        expected_sig = _extract_expected_error_signature(finding)
        if expected_sig:
            return [
                f"{indent}expected_sig = {expected_sig!r}",
                f"{indent}matching_errors = [err for err in page_errors if expected_sig.lower() in err.lower()]",
                f'{indent}assert not matching_errors, f"Reproduced expected uncaught JS exception ({{expected_sig!r}}): {{matching_errors}}"',
                f'{indent}assert not page_errors, f"Unexpected uncaught JS exception(s) (expected signature {{expected_sig!r}}): {{page_errors}}"',
            ]
        return [f'{indent}assert not page_errors, f"Uncaught JS exception(s): {{page_errors}}"']
    if cat == "console_error":
        expected_sig = _extract_expected_error_signature(finding)
        if expected_sig:
            return [
                f"{indent}expected_sig = {expected_sig!r}",
                f"{indent}matching_errors = [err for err in console_errors if expected_sig.lower() in err.lower()]",
                f'{indent}assert not matching_errors, f"Reproduced expected console error ({{expected_sig!r}}): {{matching_errors}}"',
                f'{indent}assert not console_errors, f"Unexpected console error(s) (expected signature {{expected_sig!r}}): {{console_errors}}"',
            ]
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
            f"{indent}    for _ in range({DEFAULT_KEYBOARD_TAB_COUNT}):",
            f'{indent}        page.keyboard.press("Tab")',
            f"{indent}        _tab_trace.append(",
            f"{indent}            page.evaluate({_ACTIVE_ELEMENT_SIG_JS!r})",
            f"{indent}        )",
            f"{indent}focusable_count = page.evaluate({_COUNT_FOCUSABLE_JS!r})",
            f"{indent}_non_body_trace = [sig for sig in _tab_trace if sig not in ('BODY', 'NONE')]",
            f"{indent}_trap_reason = ''",
            f"{indent}if len(_non_body_trace) >= 4 and focusable_count > 1 and len(set(_non_body_trace[-4:])) == 1:",
            f"{indent}    _trap_reason = f'focus_stuck_single_element: {{_non_body_trace[-1]}}'",
            f"{indent}if not _trap_reason and len(_non_body_trace) >= 6:",
            f"{indent}    for _k in (1, 2, 3, 4):",
            f"{indent}        if focusable_count <= _k or len(_non_body_trace) < 2 * _k:",
            f"{indent}            continue",
            f"{indent}        _tail = _non_body_trace[-2 * _k :]",
            f"{indent}        _first, _second = _tail[:_k], _tail[_k:]",
            f"{indent}        if _k == 1:",
            f"{indent}            if len(_non_body_trace) >= 4 and len(set(_non_body_trace[-4:])) == 1:",
            f"{indent}                _trap_reason = f'focus_cycle_1_element: {{_first}}'",
            f"{indent}                break",
            f"{indent}        elif len(set(_first)) == _k and _first == _second:",
            f"{indent}            _trap_reason = f'focus_cycle_{{_k}}_elements: {{_first}}'",
            f"{indent}            break",
            f'{indent}assert not _trap_reason, f"Keyboard focus trap detected ({{_trap_reason}}): {{_non_body_trace}}"',
        ]
    if cat == "modal_unclosable":
        modal_sel = finding.selector or "[role='dialog'], dialog[open], .modal"
        lines: list[str] = []
        if not modal_precondition_emitted:
            lines.extend(
                [
                    f"{indent}modal = page.locator({modal_sel!r}).first",
                    f"{indent}expect(modal).to_be_visible(timeout=5000)",
                    f'{indent}page.keyboard.press("Escape")',
                    f'{indent}page.evaluate("() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")',
                    f"{indent}page.wait_for_timeout(150)",
                ]
            )
        lines.extend(
            [
                f"{indent}if modal.count() > 0 and modal.is_visible():",
                f"{indent}    _close_btn = modal.locator({_MODAL_CLOSE_BUTTON_SELECTOR!r}).or_(",
                f"{indent}        modal.locator('button, [role=\"button\"], a[href]').filter(",
                f'{indent}            has_text=re.compile(r"^\\s*(?:close|dismiss|cancel|×|✕|x)\\s*$", re.IGNORECASE)',
                f"{indent}        )",
                f"{indent}    )",
                f"{indent}    for _ci in range(min(_close_btn.count(), 5)):",
                f"{indent}        _cand = _close_btn.nth(_ci)",
                f"{indent}        try:",
                f"{indent}            if _cand.is_visible() and _cand.is_enabled():",
                f"{indent}                _cand.click(timeout=1500)",
                f'{indent}                page.evaluate("() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")',
                f"{indent}                page.wait_for_timeout(150)",
                f"{indent}                break",
                f"{indent}        except Exception:",
                f"{indent}            continue",
                f'{indent}assert modal.count() == 0 or not modal.is_visible(), f"Modal remained unclosable after Escape and Close button: {{{modal_sel!r}}}"',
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
    ev_label = _evidence_level_label(finding.evidence_level)
    cls_label = _classification_label(finding.classification)
    storage_state_default = _extract_storage_state_path(finding)

    chaos_kinds = [
        _normalize_chaos_params(s, finding)[0]
        for s in steps
        if s.kind == "network_chaos"
    ]
    has_chaos = any(k != "none" for k in chaos_kinds)
    has_empty_json_chaos = "empty_json" in chaos_kinds
    has_dirty_mode = any(
        s.kind == "inject_dirty_data" and _dirty_data_mode(s) is not None for s in steps
    )
    has_fill = any(s.kind == "fill" for s in steps)
    needs_expect = finding.category == "modal_unclosable"

    dead_click_idx: int | None = None
    if finding.category == "dead_click_no_effect":
        click_indices = [i for i, st in enumerate(steps) if st.kind == "click"]
        if click_indices:
            dead_click_idx = click_indices[-1]

    modal_escape_idx: int | None = None
    if finding.category == "modal_unclosable":
        for i, st in enumerate(steps):
            if st.kind == "press" and st.value.strip().lower() == "escape":
                modal_escape_idx = i
                break

    lines: list[str] = [
        "# Copyright 2026 PixelCritic Contributors",
        "# Licensed under the Apache License, Version 2.0",
        f"# PixelCritic Auto-Generated Regression Test [{finding.finding_id}] ({finding.severity.upper()} / {finding.category} / {ev_label})",
        f"# Classification: {cls_label}",
        f"# Title: {title_comment}",
        f"# Summary: {summary_comment}",
        "",
        "from __future__ import annotations",
        "",
        "import os",
    ]
    if has_empty_json_chaos or finding.category == "modal_unclosable":
        lines.append("import re")
    lines.append("from pathlib import Path")
    if has_chaos:
        lines.append("from urllib.parse import urlsplit")
    lines.extend(
        [
            "",
            "from playwright.sync_api import sync_playwright",
        ]
    )
    if needs_expect:
        lines.append("from playwright.sync_api import expect")

    lines.append("")
    lines.append(f'TARGET_URL = os.environ.get("PIXELCRITIC_TARGET_URL", {target!r})')
    if storage_state_default:
        lines.append(
            f'STORAGE_STATE = os.environ.get("PIXELCRITIC_STORAGE_STATE", {storage_state_default!r})'
        )
    else:
        lines.append('STORAGE_STATE = os.environ.get("PIXELCRITIC_STORAGE_STATE")')
    lines.extend(
        [
            'ALLOW_MUTATIONS = os.environ.get("PIXELCRITIC_ALLOW_MUTATIONS", "").strip().lower() in {"1", "true", "yes"}',
            'SAFE_MODE = os.environ.get("PIXELCRITIC_SAFE_MODE", "").strip().lower() in {"1", "true", "yes"}',
            "BLOCK_HTTP_MUTATIONS = (not ALLOW_MUTATIONS) and (bool(STORAGE_STATE) or SAFE_MODE)",
            '_MUTATING_HTTP_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})',
        ]
    )

    lines.extend(
        [
            "",
            "",
            "def _resolve_url(raw: str) -> str:",
            '    if raw.startswith(("http://", "https://", "file://", "data:", "about:")):',
            "        return raw",
            "    return Path(raw).resolve().as_uri()",
            "",
            "",
            "def _settle_page(page) -> None:",
            "    page.evaluate(",
            '        "async () => {"',
            '        " if (document.fonts && document.fonts.ready) {"',
            '        " await Promise.race([document.fonts.ready.catch(() => undefined), new Promise((r) => setTimeout(r, 250))]);"',
            '        " }"',
            '        " await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));"',
            '        "}"',
            "    )",
        ]
    )

    if has_fill:
        lines.extend(
            [
                "",
                "",
                "def _fill_resilient(page, selector: str, value: str) -> None:",
                "    loc = page.locator(selector).first",
                "    try:",
                "        loc.fill(value, timeout=5000)",
                "    except Exception:",
                "        loc.evaluate(",
                '            "(el, val) => {"',
                '            " if (el.isContentEditable) { el.textContent = val; }"',
                '            " else {"',
                '            "  const proto = el.tagName === \'TEXTAREA\'"',
                '            "   ? (window.HTMLTextAreaElement && window.HTMLTextAreaElement.prototype)"',
                '            "   : (window.HTMLInputElement && window.HTMLInputElement.prototype);"',
                '            "  const desc = proto && Object.getOwnPropertyDescriptor(proto, \'value\');"',
                '            "  if (desc && typeof desc.set === \'function\') { desc.set.call(el, val); }"',
                '            "  else { el.value = val; }"',
                '            " }"',
                '            " el.dispatchEvent(new Event(\'input\', { bubbles: true }));"',
                '            " el.dispatchEvent(new Event(\'change\', { bubbles: true }));"',
                '            "}",',
                "            value,",
                "        )",
            ]
        )

    if has_chaos:
        lines.extend(
            [
                "",
                "",
                "def _origin_of(url: str) -> tuple[str, str] | None:",
                '    parts = urlsplit(url or "")',
                '    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:',
                "        return None",
                "    return (parts.scheme.lower(), parts.netloc.lower())",
            ]
        )

    if has_empty_json_chaos:
        segs_repr = ", ".join(repr(s) for s in _SINGULAR_API_SEGMENTS)
        lines.extend(
            [
                "",
                f"_SINGULAR_API_SEGMENTS = frozenset({{{segs_repr}}})",
                "",
                "",
                "def _is_singular_endpoint(url: str) -> bool:",
                '    path = urlsplit(url).path.strip("/")',
                "    if not path:",
                "        return True",
                '    last = path.rsplit("/", 1)[-1]',
                '    if last.lower().endswith(".json"):',
                "        last = last[:-5]",
                "    low = last.lower()",
                "    if not low or low in _SINGULAR_API_SEGMENTS:",
                "        return True",
                '    if re.match(r"^(?:\\d+|[0-9a-fA-F]{16,}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$", last):',
                "        return True",
                '    return not low.endswith("s")',
            ]
        )

    if has_dirty_mode:
        lines.extend(
            [
                "",
                f'_APPLY_DIRTY_DATA_JS = r"""{_APPLY_DIRTY_DATA_REPRO_JS}"""',
            ]
        )

    is_mobile_ctx = init_w <= 768
    ctx_parts = [
        f'"viewport": {{"width": {init_w}, "height": {init_h}}}',
        '"reduced_motion": "reduce"',
        f'"device_scale_factor": {2 if is_mobile_ctx else 1}',
    ]
    if is_mobile_ctx:
        ctx_parts.extend(['"is_mobile": True', '"has_touch": True'])
    ctx_literal = "{" + ", ".join(ctx_parts) + "}"

    lines.extend(
        [
            "",
            "",
            f"def {test_fn}() -> None:",
            "    with sync_playwright() as p:",
            "        browser = p.chromium.launch(headless=True)",
            "        try:",
            f"            context_options = {ctx_literal}",
            "            if STORAGE_STATE:",
            '                context_options["storage_state"] = STORAGE_STATE',
            "            context = browser.new_context(**context_options)",
            "            page = context.new_page()",
            "            if BLOCK_HTTP_MUTATIONS:",
            "                def _guard_http_mutations(route) -> None:",
            '                    if (route.request.method or "GET").upper() in _MUTATING_HTTP_METHODS:',
            "                        route.fulfill(",
            "                            status=403,",
            '                            content_type="application/json; charset=utf-8",',
            '                            headers={"X-PixelCritic-SafeMode-Blocked": "1"},',
            '                            body=\'{"blocked_by":"pixelcritic_safe_mode"}\',',
            "                        )",
            "                        return",
            "                    route.fallback()",
            '                page.route("**/*", _guard_http_mutations)',
        ]
    )

    indent = " " * 12
    if has_chaos:
        lines.append(f"{indent}_target_origin = _origin_of(_resolve_url(TARGET_URL))")
    needs_tab_trace = finding.category == "keyboard_focus_trap" or any(
        s.kind == "keyboard_tab_probe" for s in steps
    )
    if needs_tab_trace:
        lines.append(f"{indent}_tab_trace: list[str] = []")

    lines.extend(_emit_python_listeners(finding, indent))
    lines.append("")

    state_js = (
        "(sel) => {"
        " const el = sel ? document.querySelector(sel) : null;"
        " const ae = document.activeElement;"
        " const otherActive = ae && ae !== document.body && ae !== document.documentElement && ae !== el"
        " ? (ae.tagName + '#' + (ae.id || '')) : '';"
        " const ctrl = el ? ["
        "  el.getAttribute('aria-pressed') || '',"
        "  el.getAttribute('aria-expanded') || '',"
        "  el.getAttribute('aria-selected') || '',"
        "  el.getAttribute('aria-checked') || '',"
        "  String(Boolean((el).checked)),"
        "  String(Boolean((el).open)),"
        "  String(Boolean((el).disabled)),"
        "  typeof el.className === 'string' ? el.className : ''"
        " ].join('|') : '';"
        " return JSON.stringify({"
        "  url: location.href,"
        "  len: document.body ? document.body.innerHTML.length : 0,"
        "  text: (document.body && document.body.innerText || '').slice(0, 500),"
        "  scroll: Math.round(window.scrollX) + ',' + Math.round(window.scrollY),"
        "  ctrl: ctrl,"
        "  active: otherActive"
        " });"
        "}"
    )

    chaos_counter = 0
    modal_precondition_emitted = False
    modal_sel = finding.selector or "[role='dialog'], dialog[open], .modal"
    for idx, step in enumerate(steps):
        if finding.category == "modal_unclosable" and modal_escape_idx == idx:
            lines.append(f"{indent}modal = page.locator({modal_sel!r}).first")
            lines.append(f"{indent}expect(modal).to_be_visible(timeout=5000)")
            modal_precondition_emitted = True
        if finding.category == "dead_click_no_effect" and dead_click_idx == idx:
            dead_sel = step.selector or finding.selector or ""
            lines.append(f"{indent}before_state = page.evaluate({state_js!r}, {dead_sel!r})")
            lines.append(f"{indent}_tracking_click_requests = True")
            lines.extend(_emit_python_step(step, finding, target, indent, chaos_idx=chaos_counter))
            lines.append(f"{indent}_tracking_click_requests = False")
            lines.append(f"{indent}after_state = page.evaluate({state_js!r}, {dead_sel!r})")
        else:
            lines.extend(_emit_python_step(step, finding, target, indent, chaos_idx=chaos_counter))
        if step.kind == "network_chaos":
            chaos_counter += 1

    if finding.category == "dead_click_no_effect" and dead_click_idx is None:
        click_sel = finding.selector or "button, a"
        lines.append(f"{indent}before_state = page.evaluate({state_js!r}, {click_sel!r})")
        lines.append(f"{indent}_tracking_click_requests = True")
        lines.append(f"{indent}page.locator({click_sel!r}).first.click(timeout=5000)")
        lines.append(f"{indent}page.wait_for_timeout(150)")
        lines.append(f"{indent}_tracking_click_requests = False")
        lines.append(f"{indent}after_state = page.evaluate({state_js!r}, {click_sel!r})")

    lines.append("")
    lines.extend(
        _emit_python_assertion(
            finding,
            steps,
            indent,
            modal_precondition_emitted=modal_precondition_emitted,
        )
    )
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
    header = [
        f"{indent}await page.route({pat}, async (route) => {{",
        f"{indent}  const req = route.request();",
        f"{indent}  if (targetOrigin !== null && originOf(req.url()) !== targetOrigin) {{",
        f"{indent}    await route.fallback();",
        f"{indent}    return;",
        f"{indent}  }}",
        f"{indent}  if (req.resourceType() === 'document') {{",
        f"{indent}    await route.fallback();",
        f"{indent}    return;",
        f"{indent}  }}",
    ]
    if kind == "empty_json":
        return header + [
            f"{indent}  if (['fetch', 'xhr'].includes(req.resourceType())) {{",
            f"{indent}    const body = isSingularEndpoint(req.url()) ? '{{}}' : '[]';",
            f"{indent}    await route.fulfill({{",
            f"{indent}      status: 200,",
            f"{indent}      contentType: 'application/json; charset=utf-8',",
            f"{indent}      headers: {{ 'X-PixelCritic-Chaos': '1' }},",
            f"{indent}      body,",
            f"{indent}    }});",
            f"{indent}    return;",
            f"{indent}  }}",
            f"{indent}  await route.fallback();",
            f"{indent}}});",
        ]
    if kind == "http_500":
        return header + [
            f"{indent}  if (['fetch', 'xhr'].includes(req.resourceType())) {{",
            f"{indent}    await route.fulfill({{",
            f"{indent}      status: 500,",
            f"{indent}      contentType: 'application/json; charset=utf-8',",
            f"{indent}      headers: {{ 'X-PixelCritic-Chaos': '1' }},",
            f"{indent}      body: '{{\"error\":\"Injected 500 chaos\"}}',",
            f"{indent}    }});",
            f"{indent}    return;",
            f"{indent}  }}",
            f"{indent}  await route.fallback();",
            f"{indent}}});",
        ]
    if kind == "broken_images":
        return header + [
            f"{indent}  if (req.resourceType() === 'image') {{",
            f"{indent}    await route.fulfill({{",
            f"{indent}      status: 404,",
            f"{indent}      contentType: 'text/plain; charset=utf-8',",
            f"{indent}      headers: {{ 'X-PixelCritic-Chaos': '1' }},",
            f"{indent}      body: 'Injected 404 image chaos',",
            f"{indent}    }});",
            f"{indent}    return;",
            f"{indent}  }}",
            f"{indent}  await route.fallback();",
            f"{indent}}});",
        ]
    if kind == "network_abort":
        return header + [
            f"{indent}  if (['fetch', 'xhr'].includes(req.resourceType())) {{",
            f"{indent}    await route.abort('failed');",
            f"{indent}    return;",
            f"{indent}  }}",
            f"{indent}  await route.fallback();",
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
            f"{indent}await page.goto({url_expr}, {{ waitUntil: 'load', timeout: 15000 }});",
            f"{indent}await settlePage();",
            f"{indent}await page.waitForTimeout(80);",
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
        return [f"{indent}await fillResilient({sel}, {_ts_str(step.value)});"]
    if kind == "select":
        sel = _ts_str(step.selector or finding.selector or "select")
        sel_mode, sel_val = _resolve_select_action(step)
        if sel_mode == "index":
            pick_expr = (
                "enabled.length ? enabled[enabled.length - 1].i : Math.max(0, (el.options || []).length - 1)"
                if sel_val == "last"
                else "enabled.length ? enabled[0].i : 0"
            )
            return [
                f"{indent}{{",
                f"{indent}  const selectLoc = page.locator({sel}).first();",
                f"{indent}  const optIdx = await selectLoc.evaluate((el: HTMLSelectElement) => {{",
                f"{indent}    const enabled = Array.from(el.options || []).map((o, i) => ({{ i, disabled: o.disabled || Boolean(o.closest && o.closest('optgroup[disabled]')) }})).filter((o) => !o.disabled);",
                f"{indent}    return {pick_expr};",
                f"{indent}  }});",
                f"{indent}  await selectLoc.selectOption({{ index: optIdx }}, {{ timeout: 5000 }});",
                f"{indent}}}",
            ]
        return [f"{indent}await page.locator({sel}).first().selectOption({_ts_str(sel_val)}, {{ timeout: 5000 }});"]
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
        dirty_mode = _dirty_data_mode(step)
        if dirty_mode is not None:
            return [
                f"{indent}await applyDirtyDataStress({_ts_str(dirty_mode)});",
                f"{indent}await page.waitForTimeout(70);",
            ]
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
            f"{indent}  tabTrace.push(await getActiveElementSig());",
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
    *,
    modal_precondition_emitted: bool = False,
) -> list[str]:
    cat = finding.category
    if cat == "uncaught_js_exception":
        expected_sig = _extract_expected_error_signature(finding)
        if expected_sig:
            sig_ts = _ts_str(expected_sig)
            return [
                f"{indent}const expectedSig = {sig_ts};",
                f"{indent}const matchingErrors = pageErrors.filter((err) => err.toLowerCase().includes(expectedSig.toLowerCase()));",
                f"{indent}expect(matchingErrors, `Reproduced expected uncaught JS exception (${{expectedSig}})`).toEqual([]);",
                f"{indent}expect(pageErrors, `Unexpected uncaught JS exception(s) (expected signature: ${{expectedSig}})`).toEqual([]);",
            ]
        return [f"{indent}expect(pageErrors, 'Uncaught JS exception(s) detected').toEqual([]);"]
    if cat == "console_error":
        expected_sig = _extract_expected_error_signature(finding)
        if expected_sig:
            sig_ts = _ts_str(expected_sig)
            return [
                f"{indent}const expectedSig = {sig_ts};",
                f"{indent}const matchingErrors = consoleErrors.filter((err) => err.toLowerCase().includes(expectedSig.toLowerCase()));",
                f"{indent}expect(matchingErrors, `Reproduced expected console error (${{expectedSig}})`).toEqual([]);",
                f"{indent}expect(consoleErrors, `Unexpected console error(s) (expected signature: ${{expectedSig}})`).toEqual([]);",
            ]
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
        vis_cat = (finding.visual_category or "").strip().lower()
        init_w, _ = _resolve_viewport_dimensions(finding.viewport)
        out = [
            f"{indent}const layoutHealth = await page.evaluate(({{ sel, vpW }}) => {{",
            f"{indent}  const effectiveW = Math.min(window.innerWidth || vpW, vpW);",
            f"{indent}  const overflowPx = Math.max(0, document.documentElement.scrollWidth - effectiveW);",
            f"{indent}  const target = sel ? document.querySelector(sel) : null;",
            f"{indent}  const rect = target ? target.getBoundingClientRect() : null;",
            f"{indent}  const targetOverflowPx = rect ? Math.max(0, rect.right - effectiveW) : 0;",
            f"{indent}  return {{ overflowPx, targetOverflowPx, bodyLen: (document.body?.innerText || '').trim().length }};",
            f"{indent}}}, {{ sel: {sel}, vpW: {init_w} }});",
            f"{indent}expect(layoutHealth.overflowPx, 'Horizontal viewport overflow detected').toBeLessThanOrEqual(2);",
            f"{indent}expect(layoutHealth.targetOverflowPx, 'Target element overflows viewport').toBeLessThanOrEqual(2);",
            f"{indent}expect(layoutHealth.bodyLen, 'Page body rendered empty').toBeGreaterThan(0);",
        ]
        if vis_cat == "wcag_contrast_fail" and finding.selector:
            out.extend(
                [
                    f"{indent}const contrastCheck = await page.evaluate((sel) => {{",
                    f"{indent}  const parseRgba = (raw: string): [number, number, number, number] => {{",
                    f"{indent}    const m = raw.match(/rgba?\\((\\d+\\.?\\d*)[,\\s]+(\\d+\\.?\\d*)[,\\s]+(\\d+\\.?\\d*)(?:[,\\s/]+(\\d*\\.?\\d+))?/i);",
                    f"{indent}    if (!m) return [0, 0, 0, 0];",
                    f"{indent}    return [parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]), m[4] === undefined ? 1 : parseFloat(m[4])];",
                    f"{indent}  }};",
                    f"{indent}  const blend = (top: [number, number, number, number], bot: [number, number, number, number]): [number, number, number, number] => {{",
                    f"{indent}    const a = top[3];",
                    f"{indent}    return [top[0] * a + bot[0] * (1 - a), top[1] * a + bot[1] * (1 - a), top[2] * a + bot[2] * (1 - a), 1];",
                    f"{indent}  }};",
                    f"{indent}  const lum = (rgb: [number, number, number, number]): number => {{",
                    f"{indent}    const ch = [rgb[0], rgb[1], rgb[2]].map((v) => {{ const s = v / 255; return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4); }});",
                    f"{indent}    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];",
                    f"{indent}  }};",
                    f"{indent}  const el = document.querySelector(sel);",
                    f"{indent}  if (!el) return {{ found: false, ratio: 21, threshold: 4.5 }};",
                    f"{indent}  const cs = window.getComputedStyle(el);",
                    f"{indent}  const chain: [number, number, number, number][] = [];",
                    f"{indent}  let cur: Element | null = el;",
                    f"{indent}  while (cur) {{",
                    f"{indent}    const bg = parseRgba(window.getComputedStyle(cur).backgroundColor || '');",
                    f"{indent}    if (bg[3] > 0) chain.push(bg);",
                    f"{indent}    if (bg[3] >= 0.999) break;",
                    f"{indent}    cur = cur.parentElement;",
                    f"{indent}  }}",
                    f"{indent}  let effBg: [number, number, number, number] = [255, 255, 255, 1];",
                    f"{indent}  for (let i = chain.length - 1; i >= 0; i -= 1) effBg = blend(chain[i], effBg);",
                    f"{indent}  const fg = blend(parseRgba(cs.color || 'rgb(0,0,0)'), effBg);",
                    f"{indent}  const l1 = Math.max(lum(fg), lum(effBg));",
                    f"{indent}  const l2 = Math.min(lum(fg), lum(effBg));",
                    f"{indent}  const ratio = Math.round(((l1 + 0.05) / (l2 + 0.05)) * 100) / 100;",
                    f"{indent}  const fs = parseFloat(cs.fontSize || '16');",
                    f"{indent}  const fw = parseInt(cs.fontWeight || '400', 10) || 400;",
                    f"{indent}  const threshold = (fs >= 24 || (fs >= 18.66 && fw >= 700)) ? 3.0 : 4.5;",
                    f"{indent}  return {{ found: true, ratio, threshold }};",
                    f"{indent}}}, {sel});",
                    f"{indent}expect(contrastCheck.ratio, `WCAG contrast failure on {finding.selector}: ${{contrastCheck.ratio}}:1 < ${{contrastCheck.threshold}}:1`).toBeGreaterThanOrEqual(contrastCheck.threshold);",
                ]
            )
        elif vis_cat == "touch_target_under_44px" and finding.selector:
            out.extend(
                [
                    f"{indent}const touchRect = await page.evaluate((sel) => {{",
                    f"{indent}  const el = document.querySelector(sel);",
                    f"{indent}  if (!el) return {{ width: 999, height: 999 }};",
                    f"{indent}  const r = el.getBoundingClientRect();",
                    f"{indent}  return {{ width: Math.round(r.width * 10) / 10, height: Math.round(r.height * 10) / 10 }};",
                    f"{indent}}}, {sel});",
                    f"{indent}expect(Math.min(touchRect.width, touchRect.height), `Touch target under 44px on {finding.selector} (${{touchRect.width}}x${{touchRect.height}}px)`).toBeGreaterThanOrEqual(44);",
                ]
            )
        return out
    if cat == "dead_click_no_effect":
        return [
            f"{indent}expect(afterState !== beforeState || requestsAfterClick.length > 0, 'Clicking control produced zero state or network change').toBe(true);",
        ]
    if cat == "keyboard_focus_trap":
        return [
            f"{indent}if (tabTrace.length === 0) {{",
            f"{indent}  for (let i = 0; i < {DEFAULT_KEYBOARD_TAB_COUNT}; i += 1) {{",
            f"{indent}    await page.keyboard.press('Tab');",
            f"{indent}    tabTrace.push(await getActiveElementSig());",
            f"{indent}  }}",
            f"{indent}}}",
            f"{indent}const focusableCount = await page.evaluate(() => {{",
            f"{indent}  const isVisible = (el: Element): boolean => {{",
            f"{indent}    let cur: Element | null = el;",
            f"{indent}    while (cur && cur.nodeType === Node.ELEMENT_NODE) {{",
            f"{indent}      if ((cur as HTMLElement).hidden || cur.getAttribute('aria-hidden') === 'true') return false;",
            f"{indent}      const cs = window.getComputedStyle(cur);",
            f"{indent}      if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse' || parseFloat(cs.opacity) === 0) return false;",
            f"{indent}      const r = cur.getRootNode();",
            f"{indent}      cur = cur.parentElement || (r instanceof ShadowRoot ? r.host : null);",
            f"{indent}    }}",
            f"{indent}    const rect = el.getBoundingClientRect();",
            f"{indent}    return rect.width > 0 && rect.height > 0;",
            f"{indent}  }};",
            f"{indent}  const isTabbable = (el: Element): boolean => {{",
            f"{indent}    if (!isVisible(el)) return false;",
            f"{indent}    const h = el as HTMLElement & {{ disabled?: boolean }};",
            f"{indent}    if (h.disabled === true || el.getAttribute('aria-disabled') === 'true' || Boolean(el.closest && el.closest('fieldset[disabled]'))) return false;",
            f"{indent}    const tiAttr = el.getAttribute('tabindex');",
            f"{indent}    if (tiAttr !== null) {{",
            f"{indent}      const ti = parseInt(tiAttr, 10);",
            f"{indent}      if (!Number.isNaN(ti)) return ti >= 0;",
            f"{indent}    }}",
            f"{indent}    const tag = el.tagName.toLowerCase();",
            f"{indent}    if (tag === 'a' && el.hasAttribute('href')) return true;",
            f"{indent}    if (tag === 'button' || tag === 'textarea' || tag === 'select' || tag === 'summary') return true;",
            f"{indent}    if (tag === 'input' && (el.getAttribute('type') || 'text').toLowerCase() !== 'hidden') return true;",
            f"{indent}    return Boolean(h.isContentEditable);",
            f"{indent}  }};",
            f"{indent}  let total = 0;",
            f"{indent}  const walk = (root: Document | ShadowRoot | Element | null): void => {{",
            f"{indent}    if (!root) return;",
            f"{indent}    for (const el of Array.from(root.children || [])) {{",
            f"{indent}      if (isTabbable(el)) total += 1;",
            f"{indent}      if (el.shadowRoot) walk(el.shadowRoot);",
            f"{indent}      walk(el);",
            f"{indent}    }}",
            f"{indent}  }};",
            f"{indent}  walk(document);",
            f"{indent}  return total;",
            f"{indent}}});",
            f"{indent}const nonBodyTrace = tabTrace.filter((sig) => sig !== 'BODY' && sig !== 'NONE');",
            f"{indent}let trapReason = '';",
            f"{indent}if (nonBodyTrace.length >= 4 && focusableCount > 1 && new Set(nonBodyTrace.slice(-4)).size === 1) {{",
            f"{indent}  trapReason = `focus_stuck_single_element: ${{nonBodyTrace[nonBodyTrace.length - 1]}}`;",
            f"{indent}}}",
            f"{indent}if (!trapReason && nonBodyTrace.length >= 6) {{",
            f"{indent}  for (let k = 1; k <= 4; k += 1) {{",
            f"{indent}    if (focusableCount <= k || nonBodyTrace.length < 2 * k) continue;",
            f"{indent}    const tail = nonBodyTrace.slice(-2 * k);",
            f"{indent}    const first = tail.slice(0, k);",
            f"{indent}    const second = tail.slice(k);",
            f"{indent}    if (k === 1) {{",
            f"{indent}      if (nonBodyTrace.length >= 4 && new Set(nonBodyTrace.slice(-4)).size === 1) {{",
            f"{indent}        trapReason = `focus_cycle_1_element: ${{JSON.stringify(first)}}`;",
            f"{indent}        break;",
            f"{indent}      }}",
            f"{indent}    }} else if (new Set(first).size === k && first.every((sig, idx) => sig === second[idx])) {{",
            f"{indent}      trapReason = `focus_cycle_${{k}}_elements: ${{JSON.stringify(first)}}`;",
            f"{indent}      break;",
            f"{indent}    }}",
            f"{indent}  }}",
            f"{indent}}}",
            f"{indent}expect(trapReason, `Keyboard focus trap detected (${{trapReason}}): ${{JSON.stringify(nonBodyTrace)}}`).toBe('');",
        ]
    if cat == "modal_unclosable":
        modal_sel = _ts_str(finding.selector or "[role='dialog'], dialog[open], .modal")
        close_css_ts = _ts_str(_MODAL_CLOSE_BUTTON_SELECTOR)
        lines: list[str] = []
        if not modal_precondition_emitted:
            lines.extend(
                [
                    f"{indent}const modal = page.locator({modal_sel}).first();",
                    f"{indent}await expect(modal).toBeVisible({{ timeout: 5000 }});",
                    f"{indent}await page.keyboard.press('Escape');",
                    f"{indent}await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));",
                    f"{indent}await page.waitForTimeout(150);",
                ]
            )
        lines.extend(
            [
                f"{indent}if ((await modal.count()) > 0 && (await modal.isVisible())) {{",
                f"{indent}  const closeBtn = modal",
                f"{indent}    .locator({close_css_ts})",
                f"{indent}    .or(",
                f"{indent}      modal",
                f"{indent}        .locator('button, [role=\"button\"], a[href]')",
                f"{indent}        .filter({{ hasText: /^\\s*(?:close|dismiss|cancel|\\u00d7|\\u2715|x)\\s*$/i }})",
                f"{indent}    );",
                f"{indent}  const closeCount = Math.min(await closeBtn.count(), 5);",
                f"{indent}  for (let ci = 0; ci < closeCount; ci += 1) {{",
                f"{indent}    const cand = closeBtn.nth(ci);",
                f"{indent}    try {{",
                f"{indent}      if ((await cand.isVisible()) && (await cand.isEnabled())) {{",
                f"{indent}        await cand.click({{ timeout: 1500 }});",
                f"{indent}        await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));",
                f"{indent}        await page.waitForTimeout(150);",
                f"{indent}        break;",
                f"{indent}      }}",
                f"{indent}    }} catch {{",
                f"{indent}      continue;",
                f"{indent}    }}",
                f"{indent}  }}",
                f"{indent}}}",
                f"{indent}await expect(modal).toBeHidden();",
            ]
        )
        return lines

    return [f"{indent}expect(true).toBe(true);"]


def generate_typescript_repro(finding: ExploitFinding, target: str) -> str:
    """Generate a standalone, runnable TypeScript @playwright/test regression spec."""
    steps = _effective_steps(finding, target)
    init_w, init_h = _resolve_viewport_dimensions(finding.viewport)
    title_comment = _single_line_comment(finding.title)
    summary_comment = _single_line_comment(finding.summary)
    ev_label = _evidence_level_label(finding.evidence_level)
    cls_label = _classification_label(finding.classification)
    storage_state_default = _extract_storage_state_path(finding)
    test_title = _ts_str(f"[{finding.finding_id}] {title_comment}")

    chaos_kinds = [
        _normalize_chaos_params(s, finding)[0]
        for s in steps
        if s.kind == "network_chaos"
    ]
    has_chaos = any(k != "none" for k in chaos_kinds)
    has_empty_json_chaos = "empty_json" in chaos_kinds
    has_dirty_mode = any(
        s.kind == "inject_dirty_data" and _dirty_data_mode(s) is not None for s in steps
    )
    has_fill = any(s.kind == "fill" for s in steps)

    dead_click_idx: int | None = None
    if finding.category == "dead_click_no_effect":
        click_indices = [i for i, st in enumerate(steps) if st.kind == "click"]
        if click_indices:
            dead_click_idx = click_indices[-1]

    modal_escape_idx: int | None = None
    if finding.category == "modal_unclosable":
        for i, st in enumerate(steps):
            if st.kind == "press" and st.value.strip().lower() == "escape":
                modal_escape_idx = i
                break

    lines: list[str] = [
        "// Copyright 2026 PixelCritic Contributors",
        "// Licensed under the Apache License, Version 2.0",
        f"// PixelCritic Auto-Generated Regression Test [{finding.finding_id}] ({finding.severity.upper()} / {finding.category} / {ev_label})",
        f"// Classification: {cls_label}",
        f"// Title: {title_comment}",
        f"// Summary: {summary_comment}",
        "",
        "import { test, expect } from '@playwright/test';",
        "",
        f"const TARGET_URL = process.env.PIXELCRITIC_TARGET_URL || {_ts_str(target)};",
    ]
    if storage_state_default:
        lines.append(
            f"const STORAGE_STATE = process.env.PIXELCRITIC_STORAGE_STATE || {_ts_str(storage_state_default)};"
        )
    else:
        lines.append("const STORAGE_STATE = process.env.PIXELCRITIC_STORAGE_STATE || undefined;")
    lines.extend(
        [
            "const ALLOW_MUTATIONS = ['1', 'true', 'yes'].includes((process.env.PIXELCRITIC_ALLOW_MUTATIONS || '').trim().toLowerCase());",
            "const SAFE_MODE = ['1', 'true', 'yes'].includes((process.env.PIXELCRITIC_SAFE_MODE || '').trim().toLowerCase());",
            "const BLOCK_HTTP_MUTATIONS = !ALLOW_MUTATIONS && (Boolean(STORAGE_STATE) || SAFE_MODE);",
            "const MUTATING_HTTP_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);",
        ]
    )

    if has_chaos:
        lines.extend(
            [
                "",
                "function originOf(rawUrl: string): string | null {",
                "  try {",
                "    const parsed = new URL(rawUrl);",
                "    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;",
                "    return parsed.origin.toLowerCase();",
                "  } catch {",
                "    return null;",
                "  }",
                "}",
            ]
        )

    if has_empty_json_chaos:
        segs_ts = ", ".join(_ts_str(s) for s in _SINGULAR_API_SEGMENTS)
        lines.extend(
            [
                "",
                f"const SINGULAR_API_SEGMENTS = new Set([{segs_ts}]);",
                "",
                "function isSingularEndpoint(rawUrl: string): boolean {",
                "  let pathname = '';",
                "  try {",
                "    pathname = new URL(rawUrl).pathname;",
                "  } catch {",
                "    pathname = rawUrl;",
                "  }",
                "  const trimmed = pathname.replace(/^\\/+|\\/+$/g, '');",
                "  if (!trimmed) return true;",
                "  let last = trimmed.split('/').pop() || '';",
                "  if (last.toLowerCase().endsWith('.json')) last = last.slice(0, -5);",
                "  const low = last.toLowerCase();",
                "  if (!low || SINGULAR_API_SEGMENTS.has(low)) return true;",
                "  if (/^(?:\\d+|[0-9a-fA-F]{16,}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$/.test(last)) {",
                "    return true;",
                "  }",
                "  return !low.endsWith('s');",
                "}",
            ]
        )

    is_mobile_ts = init_w <= 768
    ts_use_lines = [
        "",
        "test.use({",
        f"  viewport: {{ width: {init_w}, height: {init_h} }},",
        "  reducedMotion: 'reduce',",
        f"  deviceScaleFactor: {2 if is_mobile_ts else 1},",
    ]
    if is_mobile_ts:
        ts_use_lines.extend(["  isMobile: true,", "  hasTouch: true,"])
    ts_use_lines.extend(
        [
            "  ...(STORAGE_STATE ? { storageState: STORAGE_STATE } : {}),",
            "});",
            "",
            f"test({test_title}, async ({{ page }}) => {{",
        ]
    )
    lines.extend(ts_use_lines)

    indent = "  "
    lines.extend(
        [
            f"{indent}await page.emulateMedia({{ reducedMotion: 'reduce' }});",
            f"{indent}if (BLOCK_HTTP_MUTATIONS) {{",
            f"{indent}  await page.route('**/*', async (route) => {{",
            f"{indent}    const req = route.request();",
            f"{indent}    if (MUTATING_HTTP_METHODS.has((req.method() || 'GET').toUpperCase())) {{",
            f"{indent}      await route.fulfill({{",
            f"{indent}        status: 403,",
            f"{indent}        contentType: 'application/json; charset=utf-8',",
            f"{indent}        headers: {{ 'X-PixelCritic-SafeMode-Blocked': '1' }},",
            f"{indent}        body: '{{\"blocked_by\":\"pixelcritic_safe_mode\"}}',",
            f"{indent}      }});",
            f"{indent}      return;",
            f"{indent}    }}",
            f"{indent}    await route.fallback();",
            f"{indent}  }});",
            f"{indent}}}",
            f"{indent}const settlePage = async () => {{",
            f"{indent}  await page.evaluate(async () => {{",
            f"{indent}    if (document.fonts && document.fonts.ready) {{",
            f"{indent}      await Promise.race([",
            f"{indent}        document.fonts.ready.catch(() => undefined),",
            f"{indent}        new Promise((r) => setTimeout(r, 250)),",
            f"{indent}      ]);",
            f"{indent}    }}",
            f"{indent}    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));",
            f"{indent}  }});",
            f"{indent}}};",
        ]
    )

    if has_fill:
        lines.extend(
            [
                f"{indent}const fillResilient = async (selector: string, value: string) => {{",
                f"{indent}  const loc = page.locator(selector).first();",
                f"{indent}  try {{",
                f"{indent}    await loc.fill(value, {{ timeout: 5000 }});",
                f"{indent}  }} catch {{",
                f"{indent}    await loc.evaluate((el, val) => {{",
                f"{indent}      if ((el as HTMLElement).isContentEditable) {{",
                f"{indent}        el.textContent = val;",
                f"{indent}      }} else {{",
                f"{indent}        const proto =",
                f"{indent}          el.tagName === 'TEXTAREA'",
                f"{indent}            ? window.HTMLTextAreaElement?.prototype",
                f"{indent}            : window.HTMLInputElement?.prototype;",
                f"{indent}        const desc = proto ? Object.getOwnPropertyDescriptor(proto, 'value') : undefined;",
                f"{indent}        if (desc && typeof desc.set === 'function') {{",
                f"{indent}          desc.set.call(el, val);",
                f"{indent}        }} else {{",
                f"{indent}          (el as HTMLInputElement | HTMLTextAreaElement).value = val;",
                f"{indent}        }}",
                f"{indent}      }}",
                f"{indent}      el.dispatchEvent(new Event('input', {{ bubbles: true }}));",
                f"{indent}      el.dispatchEvent(new Event('change', {{ bubbles: true }}));",
                f"{indent}    }}, value);",
                f"{indent}  }}",
                f"{indent}}};",
            ]
        )

    if has_dirty_mode:
        lines.extend(
            [
                f"{indent}const applyDirtyDataStress = async (mode: string) => {{",
                f"{indent}  await page.evaluate(({{ mode, suffix }}: {{ mode: string; suffix: string }}) => {{",
                f"{indent}    if (mode === 'rtl_flip') {{",
                f"{indent}      document.documentElement.setAttribute('dir', 'rtl');",
                f"{indent}      return;",
                f"{indent}    }}",
                f"{indent}    const isHidden = (el: Element): boolean => {{",
                f"{indent}      const tag = el.tagName;",
                f"{indent}      if (['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'SVG'].includes(tag)) return true;",
                f"{indent}      if ((el as HTMLElement).hidden) return true;",
                f"{indent}      const cs = window.getComputedStyle(el);",
                f"{indent}      return cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse';",
                f"{indent}    }};",
                f"{indent}    const isLongCopyTarget = (el: Element): boolean => {{",
                f"{indent}      const tag = el.tagName;",
                f"{indent}      if (tag === 'A' && el.closest && el.closest('header, nav') && window.getComputedStyle(el).whiteSpace === 'nowrap') return false;",
                f"{indent}      if (/^H[1-6]$/.test(tag) || ['BUTTON', 'A', 'TH', 'TD'].includes(tag)) return true;",
                f"{indent}      const role = (el.getAttribute('role') || '').toLowerCase();",
                f"{indent}      if (['heading', 'button', 'tab', 'menuitem'].includes(role)) return true;",
                f"{indent}      const cls = typeof el.className === 'string' ? el.className : '';",
                f"{indent}      return /\\b(?:badge|pill|tag|chip|kpi|stat)\\b/i.test(cls) || /(?:badge|pill|chip)/i.test(cls);",
                f"{indent}    }};",
                f"{indent}    const mutateNum = (raw: string): string => {{",
                f"{indent}      let out = raw",
                f"{indent}        .replace(/\\$\\s?\\d[\\d,]*(?:\\.\\d+)?/g, '$9,999,999.99')",
                f"{indent}        .replace(/\\u20ac\\s?\\d[\\d,]*(?:\\.\\d+)?/g, '\\u20ac9,999,999.99')",
                f"{indent}        .replace(/\\u00a3\\s?\\d[\\d,]*(?:\\.\\d+)?/g, '\\u00a39,999,999.99')",
                f"{indent}        .replace(/\\u00a5\\s?\\d[\\d,]*(?:\\.\\d+)?/g, '\\u00a59,999,999')",
                f"{indent}        .replace(/\\b\\d+(?:\\.\\d+)?%/g, '999.99%');",
                f"{indent}      if (out === raw) {{",
                f"{indent}        out = out.replace(/(?<![A-Za-z_#:\\$\\u20ac\\u00a3\\u00a5-])\\b\\d[\\d,]*(?:\\.\\d+)?\\b(?![A-Za-z_%])/g, '9,999,999');",
                f"{indent}      }}",
                f"{indent}      return out;",
                f"{indent}    }};",
                f"{indent}    const seen = new Set<Node>();",
                f"{indent}    const walk = (node: Node | null, insideTarget: boolean): void => {{",
                f"{indent}      if (!node) return;",
                f"{indent}      if (node.nodeType === Node.TEXT_NODE) {{",
                f"{indent}        if (seen.has(node)) return;",
                f"{indent}        const val = node.nodeValue || '';",
                f"{indent}        if (!val.trim()) return;",
                f"{indent}        if (mode === 'long_copy') {{",
                f"{indent}          if (!insideTarget) return;",
                f"{indent}          seen.add(node);",
                f"{indent}          if (!val.includes(suffix)) node.nodeValue = val.replace(/\\s+$/, '') + suffix;",
                f"{indent}        }} else if (mode === 'extreme_numbers') {{",
                f"{indent}          seen.add(node);",
                f"{indent}          const nextVal = mutateNum(val);",
                f"{indent}          if (nextVal !== val) node.nodeValue = nextVal;",
                f"{indent}        }}",
                f"{indent}        return;",
                f"{indent}      }}",
                f"{indent}      if (node.nodeType === Node.ELEMENT_NODE) {{",
                f"{indent}        const el = node as Element;",
                f"{indent}        if (isHidden(el)) return;",
                f"{indent}        const nextInside = insideTarget || (mode === 'long_copy' && isLongCopyTarget(el));",
                f"{indent}        if (el.shadowRoot) {{",
                f"{indent}          for (const ch of Array.from(el.shadowRoot.childNodes)) walk(ch, nextInside);",
                f"{indent}        }}",
                f"{indent}        for (const ch of Array.from(el.childNodes)) walk(ch, nextInside);",
                f"{indent}      }}",
                f"{indent}    }};",
                f"{indent}    walk(document.body || document.documentElement, false);",
                f"{indent}  }}, {{ mode, suffix: {_ts_str(_DIRTY_DATA_LONG_COPY_SUFFIX)} }});",
                f"{indent}}};",
            ]
        )

    if has_chaos:
        lines.append(f"{indent}const targetOrigin = originOf(TARGET_URL);")

    needs_tab_trace = finding.category == "keyboard_focus_trap" or any(
        s.kind == "keyboard_tab_probe" for s in steps
    )
    if needs_tab_trace:
        lines.extend(
            [
                f"{indent}const tabTrace: string[] = [];",
                f"{indent}const getActiveElementSig = async (): Promise<string> =>",
                f"{indent}  page.evaluate(() => {{",
                f"{indent}    const pathOf = (el: Element): string => {{",
                f"{indent}      const segs: string[] = [];",
                f"{indent}      let cur: Element | null = el;",
                f"{indent}      while (cur && cur.nodeType === Node.ELEMENT_NODE) {{",
                f"{indent}        if (cur.id) {{",
                f"{indent}          segs.unshift(`${{cur.tagName}}#${{cur.id}}`);",
                f"{indent}          break;",
                f"{indent}        }}",
                f"{indent}        let idx = 1;",
                f"{indent}        let sib = cur.previousElementSibling;",
                f"{indent}        while (sib) {{",
                f"{indent}          if (sib.tagName === cur.tagName) idx += 1;",
                f"{indent}          sib = sib.previousElementSibling;",
                f"{indent}        }}",
                f"{indent}        segs.unshift(`${{cur.tagName}}:nth(${{idx}})`);",
                f"{indent}        cur = cur.parentElement;",
                f"{indent}      }}",
                f"{indent}      return segs.join('>');",
                f"{indent}    }};",
                f"{indent}    let a: Element | null = document.activeElement;",
                f"{indent}    const hosts: string[] = [];",
                f"{indent}    while (a && a.shadowRoot && a.shadowRoot.activeElement) {{",
                f"{indent}      hosts.push(pathOf(a));",
                f"{indent}      a = a.shadowRoot.activeElement;",
                f"{indent}    }}",
                f"{indent}    if (!a || a === document.body || a === document.documentElement) return 'BODY';",
                f"{indent}    const local = pathOf(a);",
                f"{indent}    return hosts.length ? `${{hosts.join('>>')}}>>${{local}}` : local;",
                f"{indent}  }});",
            ]
        )

    lines.extend(_emit_ts_listeners(finding, indent))
    lines.append("")

    ts_state_fn = (
        "(sel: string) => {"
        " const el = sel ? document.querySelector(sel) : null;"
        " const ae = document.activeElement;"
        " const otherActive = ae && ae !== document.body && ae !== document.documentElement && ae !== el"
        " ? `${ae.tagName}#${ae.id || ''}` : '';"
        " const ctrl = el ? ["
        "  el.getAttribute('aria-pressed') || '',"
        "  el.getAttribute('aria-expanded') || '',"
        "  el.getAttribute('aria-selected') || '',"
        "  el.getAttribute('aria-checked') || '',"
        "  String(Boolean((el as HTMLInputElement).checked)),"
        "  String(Boolean((el as HTMLDetailsElement).open)),"
        "  String(Boolean((el as HTMLButtonElement).disabled)),"
        "  typeof el.className === 'string' ? el.className : ''"
        " ].join('|') : '';"
        " return JSON.stringify({"
        "  url: location.href,"
        "  len: document.body ? document.body.innerHTML.length : 0,"
        "  text: (document.body?.innerText || '').slice(0, 500),"
        "  scroll: `${Math.round(window.scrollX)},${Math.round(window.scrollY)}`,"
        "  ctrl,"
        "  active: otherActive"
        " });"
        "}"
    )

    modal_precondition_emitted = False
    modal_sel_ts = _ts_str(finding.selector or "[role='dialog'], dialog[open], .modal")
    for idx, step in enumerate(steps):
        if finding.category == "modal_unclosable" and modal_escape_idx == idx:
            lines.append(f"{indent}const modal = page.locator({modal_sel_ts}).first();")
            lines.append(f"{indent}await expect(modal).toBeVisible({{ timeout: 5000 }});")
            modal_precondition_emitted = True
        if finding.category == "dead_click_no_effect" and dead_click_idx == idx:
            dead_sel_ts = _ts_str(step.selector or finding.selector or "")
            lines.append(f"{indent}const beforeState = await page.evaluate({ts_state_fn}, {dead_sel_ts});")
            lines.append(f"{indent}trackingClickRequests = true;")
            lines.extend(_emit_ts_step(step, finding, target, indent))
            lines.append(f"{indent}trackingClickRequests = false;")
            lines.append(f"{indent}const afterState = await page.evaluate({ts_state_fn}, {dead_sel_ts});")
        else:
            lines.extend(_emit_ts_step(step, finding, target, indent))

    if finding.category == "dead_click_no_effect" and dead_click_idx is None:
        click_sel = _ts_str(finding.selector or "button, a")
        lines.append(f"{indent}const beforeState = await page.evaluate({ts_state_fn}, {click_sel});")
        lines.append(f"{indent}trackingClickRequests = true;")
        lines.append(f"{indent}await page.locator({click_sel}).first().click({{ timeout: 5000 }});")
        lines.append(f"{indent}await page.waitForTimeout(150);")
        lines.append(f"{indent}trackingClickRequests = false;")
        lines.append(f"{indent}const afterState = await page.evaluate({ts_state_fn}, {click_sel});")

    lines.append("")
    lines.extend(
        _emit_ts_assertion(
            finding,
            steps,
            indent,
            modal_precondition_emitted=modal_precondition_emitted,
        )
    )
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
    """Render a compact regression report ready to paste into Claude Code / Cursor / Codex."""
    vectors_csv = ",".join(summary.vectors)
    viewports_csv = ",".join(summary.viewports)
    repro_cmd = (
        f"pixelcritic fuzz {summary.target} "
        f"--seed {summary.seed} "
        f"--vectors {vectors_csv} "
        f"--viewports {viewports_csv}"
    )
    base_dir = Path(summary.out_dir) if summary.out_dir else None
    is_incomplete = _is_incomplete_run(summary)

    coverage_bits = [
        f"`{summary.states_explored}` states",
        f"`{summary.entry_points_discovered}` entry points",
        f"`{summary.actions_executed}` actions",
    ]
    if int(summary.actions_failed) > 0:
        coverage_bits.append(f"`{int(summary.actions_failed)}` failed")
    if int(summary.max_depth_reached) > 0:
        coverage_bits.append(f"max depth `{int(summary.max_depth_reached)}`")
    if int(summary.blocked_mutations) > 0:
        coverage_bits.append(f"`{int(summary.blocked_mutations)}` blocked mutations")

    reproduced_count, observed_count, verified_count = _evidence_level_counts(summary.findings)
    evidence_md = f"`{reproduced_count} reproduced, {observed_count} observed`"
    if verified_count > 0:
        evidence_md += f", `{verified_count}` regression test verified"

    lines: list[str] = [
        "# PixelCritic Regression Report",
        "",
        f"- **Target:** `{_md_inline(summary.target, max_len=180)}`",
        (
            f"- **Seed:** `{summary.seed}` | **Duration:** `{summary.duration_ms:.1f} ms` | "
            f"**Execution Status:** `{summary.execution_status}`"
        ),
        f"- **Coverage:** {', '.join(coverage_bits)}",
        (
            f"- **Browser Findings:** `{len(summary.findings)}` total "
            f"({evidence_md}; `{summary.critical_count}` critical, `{summary.major_count}` major, `{summary.minor_count}` minor)"
        ),
        f"- **Reproduce Run:** `{_md_inline(repro_cmd, max_len=240)}`",
        "",
    ]

    if not summary.findings:
        if is_incomplete:
            lines.extend(
                [
                    "## Status: Incomplete Run (0 findings observed before budget/errors — coverage incomplete)",
                    "",
                    (
                        f"Execution ended with status `{summary.execution_status}` and "
                        f"`{int(summary.actions_failed)}` failed action(s). "
                        "Zero findings observed before stopping does not establish full coverage."
                    ),
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "## Status: All Clear (0 Findings)",
                    "",
                    "Completed run cleanly with 0 browser findings triggered.",
                    "",
                ]
            )
        return "\n".join(lines)

    if is_incomplete:
        lines.extend(
            [
                (
                    f"> **Warning: Incomplete Run** (execution status `{summary.execution_status}`, "
                    f"`{int(summary.actions_failed)}` failed action(s) — coverage incomplete)."
                ),
                "",
            ]
        )

    ordered = sorted(
        summary.findings,
        key=lambda f: (_SEVERITY_ORDER.get(f.severity, 9), f.finding_id),
    )

    for finding in ordered:
        steps = finding.minimal_steps or finding.steps
        shrink_note = ""
        if finding.minimal_steps and len(finding.steps) > len(finding.minimal_steps):
            shrink_note = f" (minimized {len(finding.steps)} -> {len(finding.minimal_steps)} steps)"

        ev_label = _evidence_level_label(finding.evidence_level)
        cls_label = _classification_label(finding.classification)

        lines.extend(
            [
                f"## [{finding.severity.upper()}] {finding.finding_id}: {_md_inline(finding.title, max_len=140)}",
                "",
                f"- **Evidence Level:** `{ev_label}` | **Classification:** `{cls_label}`",
                (
                    f"- **Category:** `{finding.category}` | **Vector:** `{finding.vector}` | "
                    f"**Viewport:** `{finding.viewport}` | **Occurrences:** `{int(finding.occurrence_count)}`"
                ),
                f"- **URL:** `{_md_inline(finding.url, max_len=160)}`",
            ]
        )
        if finding.component_group:
            lines.append(
                f"- **Component Group:** `{_md_inline(finding.component_group, max_len=120)}` "
                f"(`{int(finding.occurrence_count)}` grouped occurrence(s))"
            )
        if finding.selector:
            lines.append(f"- **Selector:** `{_md_inline(finding.selector, max_len=120)}`")
        if finding.sample_selectors:
            shown_samples = [
                f"`{_md_inline(s, max_len=80)}`" for s in finding.sample_selectors[:8]
            ]
            extra = len(finding.sample_selectors) - len(shown_samples)
            extra_note = f" (+{extra} more)" if extra > 0 else ""
            lines.append(f"- **Sample Selectors:** {', '.join(shown_samples)}{extra_note}")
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
            "<div class='shot-placeholder-eyebrow'>Runtime Finding Capture</div>"
            f"<div class='shot-placeholder-cat'>{_esc(finding.category)}</div>"
            f"<div class='shot-placeholder-url'>{_esc(finding.url)}</div>"
            f"{f'<code class=\"shot-placeholder-sel\">{_esc(finding.selector)}</code>' if finding.selector else ''}"
            "</div>"
        )

    ev_key = str(finding.evidence_level or "observed").strip().lower()
    if ev_key not in _EVIDENCE_LEVEL_LABELS:
        ev_key = "observed"
    ev_label = _evidence_level_label(ev_key)

    cls_key = str(finding.classification or "newly_discovered_state").strip().lower()
    if cls_key not in _CLASSIFICATION_LABELS:
        cls_key = "newly_discovered_state"
    cls_label = _classification_label(cls_key)

    group_chip = (
        f"<span class='chip chip-group'>group:{_esc(finding.component_group)}</span>"
        if finding.component_group
        else ""
    )
    occ_html = (
        f"<span class='chip chip-neutral' title='Grouped occurrences'>&times;{int(finding.occurrence_count)}</span>"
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
    group_line = ""
    if finding.component_group or finding.occurrence_count > 1:
        group_name = finding.component_group or finding.selector or finding.category
        group_line = (
            "<div class='meta-line'>"
            "<span class='meta-k'>Group</span>"
            f"<code>{_esc(group_name)}</code>"
            f"<span class='muted'>({int(finding.occurrence_count)} occurrences)</span>"
            "</div>"
        )
    samples_line = ""
    if finding.sample_selectors:
        sample_chips = "".join(
            f"<code class='sample-sel'>{_esc(s)}</code>" for s in finding.sample_selectors[:8]
        )
        rem = len(finding.sample_selectors) - min(len(finding.sample_selectors), 8)
        rem_html = f"<span class='muted'>+{rem} more</span>" if rem > 0 else ""
        samples_line = (
            "<div class='meta-line'>"
            "<span class='meta-k'>Samples</span>"
            f"<span class='sample-sel-list'>{sample_chips}{rem_html}</span>"
            "</div>"
        )
    evidence_html = _render_evidence_html(finding)
    source_html = _render_source_locations_html(finding)
    steps_html = _render_steps_html(finding, target)

    sev_cls = finding.severity if finding.severity in ("critical", "major", "minor") else "minor"
    card_id = f"finding-{idx:02d}"
    return (
        f"<article class='bug-card sev-{sev_cls}' id='{card_id}' "
        f"data-severity='{_esc(sev_cls)}' data-vector='{_esc(finding.vector)}' "
        f"data-evidence-level='{_esc(ev_key)}' data-classification='{_esc(cls_key)}'>"
        "<header class='bug-head'>"
        "<div class='bug-badges'>"
        f"<span class='sev-badge sev-{sev_cls}'>{_esc(finding.severity.upper())}</span>"
        f"<span class='ev-badge ev-{_esc(ev_key)}'>{_esc(ev_label)}</span>"
        f"<span class='cls-badge cls-{_esc(cls_key)}'>{_esc(cls_label)}</span>"
        f"<span class='chip chip-id'>{_esc(finding.finding_id)}</span>"
        f"<span class='chip chip-cat'>{_esc(finding.category)}</span>"
        f"<span class='chip chip-vec'>{_esc(finding.vector)}</span>"
        f"<span class='chip chip-vp'>{_esc(finding.viewport)}</span>"
        f"{group_chip}"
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
        f"{group_line}"
        f"{samples_line}"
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
.meta-pill.is-warn { background: var(--maj-bg); border-color: var(--maj-bd); color: var(--maj); }
.meta-pill.is-warn strong { color: var(--maj); }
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
.metric-sub { margin-top: 4px; font-size: 11px; color: var(--maj); font-family: var(--mono); font-weight: 600; }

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
.ev-badge {
  font-size: 10px; font-weight: 700; letter-spacing: 0.05em; padding: 2px 8px; border-radius: 6px; border: 1px solid var(--border);
  background: var(--surface-subtle); color: var(--ink-muted);
}
.ev-badge.ev-reproduced { color: var(--min); background: var(--min-bg); border-color: var(--min-bd); }
.ev-badge.ev-regression_test_verified { color: var(--ok); background: var(--ok-bg); border-color: var(--ok-bd); }
.cls-badge {
  font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 6px; border: 1px solid var(--border);
  background: var(--surface); color: var(--ink);
}
.cls-badge.cls-pr_regression { color: var(--crit); background: var(--crit-bg); border-color: var(--crit-bd); }
.cls-badge.cls-stress_induced { color: var(--maj); background: var(--maj-bg); border-color: var(--maj-bd); }
.cls-badge.cls-newly_discovered_state { color: var(--min); background: var(--min-bg); border-color: var(--min-bd); }
.cls-badge.cls-existing_debt { color: var(--ink-muted); background: var(--surface-subtle); border-color: var(--border); }
.chip {
  font-size: 11px; font-family: var(--mono); padding: 2px 8px; border-radius: 6px;
  background: var(--surface-subtle); border: 1px solid var(--border); color: var(--ink-muted);
}
.chip-id { color: var(--ink); font-weight: 600; }
.chip-group { color: var(--ink); }
.chip-chaos { color: var(--maj); }
.sample-sel-list { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.sample-sel {
  font-size: 11px; padding: 1px 6px; border-radius: 5px; background: var(--surface); border: 1px solid var(--border);
}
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

.incomplete-state {
  background: var(--maj-bg); border: 1px solid var(--maj-bd); border-radius: var(--radius);
  padding: 32px 28px; text-align: center;
}
.incomplete-state h2 { margin: 0; color: var(--maj); font-size: 20px; }
.incomplete-state p { margin: 8px auto 0; max-width: 640px; color: var(--ink-muted); font-size: 14px; }
.incomplete-banner {
  background: var(--maj-bg); border: 1px solid var(--maj-bd); color: var(--maj);
  border-radius: var(--radius); padding: 12px 16px; margin-bottom: 16px; font-size: 13px;
}
.section-eyebrow {
  margin: 0 0 10px; font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em;
  color: var(--ink-muted); font-weight: 700;
}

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
    """Render a self-contained, offline, XSS-safe HTML PixelCritic Regression Report to out_path."""
    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    html_dir = target_path.parent

    total = len(summary.findings)
    is_incomplete = _is_incomplete_run(summary)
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
        if is_incomplete:
            body_section = (
                "<section class='incomplete-state' role='status'>"
                "<h2>Incomplete Run (0 findings observed before budget/errors — coverage incomplete)</h2>"
                f"<p>Execution status: <code>{_esc(summary.execution_status)}</code> &middot; "
                f"Failed actions: <code>{int(summary.actions_failed)}</code> &middot; "
                f"Explored {int(summary.states_explored)} state(s), discovered {int(summary.entry_points_discovered)} "
                f"interactive entry point(s), and executed {int(summary.actions_executed)} action(s) "
                f"with seed <code>{_esc(summary.seed)}</code>.</p>"
                "</section>"
            )
        else:
            body_section = (
                "<section class='clean-state' role='status'>"
                "<h2>All Clear &mdash; 0 Browser Findings</h2>"
                f"<p>Completed exploration of {int(summary.states_explored)} state(s), discovered {int(summary.entry_points_discovered)} "
                f"interactive entry point(s), and executed {int(summary.actions_executed)} deterministic action(s) "
                f"with 0 failed actions (seed <code>{_esc(summary.seed)}</code>).</p>"
                "</section>"
            )
    else:
        reproduced_count, observed_count, verified_count = _evidence_level_counts(summary.findings)
        evidence_breakdown = f"{reproduced_count} reproduced, {observed_count} observed"
        if verified_count > 0:
            evidence_breakdown += f" &middot; {verified_count} regression test verified"
        incomplete_banner = (
            "<section class='incomplete-banner' role='status'>"
            f"<strong>Incomplete Run:</strong> execution status <code>{_esc(summary.execution_status)}</code>, "
            f"failed actions <code>{int(summary.actions_failed)}</code> — coverage incomplete."
            "</section>"
            if is_incomplete
            else ""
        )
        body_section = (
            f"{incomplete_banner}"
            f"<h2 class='section-eyebrow'>Browser Findings ({evidence_breakdown})</h2>"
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

    status_pill_cls = "meta-pill is-warn" if is_incomplete else "meta-pill"
    status_text = (
        f"{summary.execution_status} ({int(summary.actions_failed)} failed)"
        if int(summary.actions_failed) > 0
        else str(summary.execution_status)
    )
    failed_sub = (
        f"<div class='metric-sub'>{int(summary.actions_failed)} failed</div>"
        if int(summary.actions_failed) > 0
        else ""
    )

    doc = (
        "<!doctype html>\n"
        "<html lang='en'>\n"
        "<head>\n"
        "<meta charset='utf-8' />\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1' />\n"
        f"<title>PixelCritic Regression Report &middot; {_esc(summary.target)}</title>\n"
        f"<style>{_BUG_REEL_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        "<main class='shell'>\n"
        "<header class='topbar'>\n"
        "<div>\n"
        "<div class='brand-eyebrow'>PixelCritic Browser Verification</div>\n"
        "<h1 class='brand-title'>PixelCritic Regression Report</h1>\n"
        "</div>\n"
        "<div class='topbar-meta'>\n"
        f"<span class='meta-pill'>Target <strong>{_esc(summary.target)}</strong></span>\n"
        f"<span class='meta-pill'>Seed <strong>{_esc(summary.seed)}</strong></span>\n"
        f"<span class='meta-pill'>Runtime <strong>{_esc(duration_label)}</strong></span>\n"
        f"<span class='meta-pill'>Viewports <strong>{_esc(', '.join(summary.viewports))}</strong></span>\n"
        f"<span class='{status_pill_cls}'>Status <strong>{_esc(status_text)}</strong></span>\n"
        "<button type='button' class='theme-btn' data-toggle-theme>Toggle Theme</button>\n"
        "</div>\n"
        "</header>\n"
        "<section class='metrics' aria-label='Verification summary metrics'>\n"
        f"<div class='metric'><div class='metric-label'>States Explored</div><div class='metric-value'>{int(summary.states_explored)}</div></div>\n"
        f"<div class='metric'><div class='metric-label'>Entry Points</div><div class='metric-value'>{int(summary.entry_points_discovered)}</div></div>\n"
        f"<div class='metric'><div class='metric-label'>Actions Executed</div><div class='metric-value'>{int(summary.actions_executed)}</div>{failed_sub}</div>\n"
        f"<div class='metric is-crit'><div class='metric-label'>Critical Findings</div><div class='metric-value'>{summary.critical_count}</div></div>\n"
        f"<div class='metric is-maj'><div class='metric-label'>Major Findings</div><div class='metric-value'>{summary.major_count}</div></div>\n"
        f"<div class='metric is-min'><div class='metric-label'>Minor Findings</div><div class='metric-value'>{summary.minor_count}</div></div>\n"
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
