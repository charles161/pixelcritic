# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic adversarial stress vectors for PixelCritic UI fuzzing."""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

from playwright.sync_api import Error as PlaywrightError, Page, Route

from pixelcritic.fuzzer.types import (
    VIEWPORT_PRESETS,
    ActionStep,
    EntryPoint,
    NetworkChaosProfile,
)

# ---------------------------------------------------------------------------
# Vector 1: Deterministic Typed Input & Boundary Corpus
# ---------------------------------------------------------------------------

LONG_UNBROKEN_160: str = (
    "Grundstücksverkehrsgenehmigungszuständigkeitsübertragungsverordnung"
    "_overflow_test_1234567890_" + "A" * 67
)
assert len(LONG_UNBROKEN_160) == 160

XSS_CANARY_IMG: str = '<img src="x" data-pc-xss-canary="1" onerror="window.__pc_xss_fired=1">'

TYPED_INPUT_CORPUS: dict[str, tuple[tuple[str, str], ...]] = {
    "text": (
        ("empty_str", ""),
        ("long_unbroken_160", LONG_UNBROKEN_160),
        ("xss_probe_img", XSS_CANARY_IMG),
        (
            "rtl_arabic_long",
            "مرحبا بالعالم هذا نص عربي طويل جدا لاختبار تخطيط الصفحة والتفاف النص",
        ),
        ("special_chars_quotes", 'O\'Reilly & "Quotes" <tag> \' OR \'1\'=\'1'),
        ("emoji_flood", "👨‍👩‍👧‍👦🔥💯🚀✨" * 6),
    ),
    "number": (
        ("zero", "0"),
        ("negative", "-999999"),
        ("huge_float", "9999999999.99"),
    ),
    "email": (
        ("malformed_email", "not-an-email"),
        (
            "ultra_long_email",
            "very.long.username.overflow.test.1234567890@sub.example-domain.test",
        ),
        ("empty_str", ""),
    ),
    "url": (
        ("invalid_url", "not a valid://url with spaces"),
        ("empty_str", ""),
        ("long_url", "https://example.invalid/" + "segment/" * 15),
    ),
    "tel": (
        ("empty_str", ""),
        ("long_tel", "+1-555-0199-8888-7777-6666-5555"),
        ("invalid_tel", "not-a-phone-number!!"),
    ),
    "date": (
        ("far_future_date", "2099-12-31"),
        ("empty_str", ""),
    ),
    "datetime-local": (
        ("far_future_datetime", "2099-12-31T23:59"),
        ("empty_str", ""),
    ),
    "time": (
        ("end_of_day_time", "23:59"),
        ("empty_str", ""),
    ),
    "password": (
        ("empty_str", ""),
        ("long_unbroken_160", LONG_UNBROKEN_160),
        ("special_chars_quotes", 'O\'Reilly & "Quotes" <tag> \' OR \'1\'=\'1'),
    ),
}

_NON_FILLABLE_INPUT_TYPES: frozenset[str] = frozenset(
    {
        "button",
        "submit",
        "reset",
        "image",
        "hidden",
        "checkbox",
        "radio",
        "file",
        "color",
    }
)

_PRIORITY_PAYLOAD_IDS: tuple[str, ...] = (
    "empty_str",
    "long_unbroken_160",
    "xss_probe_img",
)


def _corpus_key_for_entry(ep: EntryPoint) -> str | None:
    tag = ep.tag.lower()
    role = ep.role.lower()
    if tag == "select":
        return "select"
    if tag == "textarea":
        return "text"
    if tag == "input":
        itype = (ep.input_type or "text").lower()
        if itype == "checkbox":
            return "checkbox"
        if itype == "radio":
            return "radio"
        if itype in _NON_FILLABLE_INPUT_TYPES:
            return None
        if itype in ("number", "range"):
            return "number"
        if itype in TYPED_INPUT_CORPUS:
            return itype
        return "text"
    if role in ("checkbox", "radio"):
        return role
    if role in ("textbox", "searchbox"):
        return "text"
    return None


def _select_corpus_items(
    corpus_key: str,
    selector: str,
    *,
    seed: int,
    max_inputs_per_field: int,
) -> list[tuple[str, str]]:
    items = list(TYPED_INPUT_CORPUS[corpus_key])
    if max_inputs_per_field <= 0:
        return []
    if len(items) <= max_inputs_per_field:
        return items

    priority = [item for item in items if item[0] in _PRIORITY_PAYLOAD_IDS]
    remainder = [item for item in items if item[0] not in _PRIORITY_PAYLOAD_IDS]

    if len(priority) >= max_inputs_per_field:
        return priority[:max_inputs_per_field]

    rng = random.Random(f"{seed}:{selector}:{corpus_key}")
    needed = max_inputs_per_field - len(priority)
    picked_remainder = rng.sample(remainder, k=min(needed, len(remainder)))
    # Preserve canonical corpus order for deterministic diffs
    chosen_ids = {pid for pid, _ in priority} | {pid for pid, _ in picked_remainder}
    return [item for item in items if item[0] in chosen_ids][:max_inputs_per_field]


def generate_input_steps(
    entry_points: Sequence[EntryPoint],
    *,
    seed: int = 42,
    max_inputs_per_field: int = 4,
    select_options_by_selector: dict[str, Sequence[str]] | None = None,
    allow_mutations: bool = False,
) -> list[ActionStep]:
    """Generate deterministic typed input, boundary, select, checkbox/radio, and submit steps.

    Skips all destructive controls and destructive forms unless ``allow_mutations=True``.
    Produces identical step sequences for the same ``entry_points``, ``seed``, and
    ``max_inputs_per_field``. When ``select_options_by_selector`` supplies concrete
    ``<option>`` values, ``ActionStep.value`` records those exact option values directly.
    """
    if max_inputs_per_field <= 0:
        return []

    ordered = sorted(entry_points, key=lambda ep: (ep.dom_order, ep.role, ep.selector))

    destructive_forms: set[str] = (
        set()
        if allow_mutations
        else {ep.selector for ep in ordered if ep.tag.lower() == "form" and ep.is_destructive}
    )
    submit_btn_by_form: dict[str, EntryPoint] = {}
    for ep in ordered:
        form_sel = ep.form_selector.strip()
        if (not allow_mutations and ep.is_destructive) or not form_sel or form_sel in destructive_forms:
            continue
        tag = ep.tag.lower()
        itype = ep.input_type.lower()
        is_submit_btn = (tag == "button" and itype in ("", "submit")) or (
            tag == "input" and itype in ("submit", "image")
        )
        if is_submit_btn and form_sel not in submit_btn_by_form:
            submit_btn_by_form[form_sel] = ep

    steps: list[ActionStep] = []
    forms_exercised: list[str] = []

    for ep in ordered:
        if not allow_mutations and ep.is_destructive:
            continue
        form_sel = ep.form_selector.strip()
        if form_sel and form_sel in destructive_forms:
            continue

        corpus_key = _corpus_key_for_entry(ep)
        if corpus_key is None:
            continue

        if corpus_key == "select":
            raw_opts = (
                [str(v) for v in select_options_by_selector.get(ep.selector, ())]
                if select_options_by_selector is not None
                else []
            )
            if raw_opts:
                concrete_plans: list[tuple[str, str]] = [("select_first", raw_opts[0])]
                if len(raw_opts) > 1 and raw_opts[-1] != raw_opts[0]:
                    concrete_plans.append(("select_last", raw_opts[-1]))
                for payload_id, opt_val in concrete_plans[:max_inputs_per_field]:
                    steps.append(
                        ActionStep(
                            kind="select",
                            selector=ep.selector,
                            value=opt_val,
                            payload_id=payload_id,
                            vector="inputs",
                            meta={"field_tag": "select", "concrete_value": True},
                        )
                    )
            else:
                select_plans = (
                    ("select_first", "first"),
                    ("select_last", "last"),
                )[:max_inputs_per_field]
                for payload_id, strategy in select_plans:
                    steps.append(
                        ActionStep(
                            kind="select",
                            selector=ep.selector,
                            value=strategy,
                            payload_id=payload_id,
                            vector="inputs",
                            meta={"select_strategy": strategy, "field_tag": "select"},
                        )
                    )
            if form_sel and form_sel not in forms_exercised:
                forms_exercised.append(form_sel)
            continue

        if corpus_key in ("checkbox", "radio"):
            steps.append(
                ActionStep(
                    kind="click",
                    selector=ep.selector,
                    value="toggle" if corpus_key == "checkbox" else "select_radio",
                    payload_id="toggle_checkbox" if corpus_key == "checkbox" else "select_radio",
                    vector="inputs",
                    meta={
                        "field_tag": ep.tag.lower(),
                        "input_type": corpus_key,
                        "form_selector": form_sel,
                    },
                )
            )
            if form_sel and form_sel not in forms_exercised:
                forms_exercised.append(form_sel)
            continue

        payloads = _select_corpus_items(
            corpus_key,
            ep.selector,
            seed=seed,
            max_inputs_per_field=max_inputs_per_field,
        )
        for payload_id, value in payloads:
            steps.append(
                ActionStep(
                    kind="fill",
                    selector=ep.selector,
                    value=value,
                    payload_id=payload_id,
                    vector="inputs",
                    meta={
                        "corpus": corpus_key,
                        "input_type": ep.input_type or ep.tag.lower(),
                        "form_selector": form_sel,
                    },
                )
            )
            if form_sel:
                steps.append(
                    ActionStep(
                        kind="submit",
                        selector=form_sel,
                        value="",
                        payload_id=f"{payload_id}_submit",
                        vector="inputs",
                        meta={
                            "field_selector": ep.selector,
                            "trigger_payload_id": payload_id,
                        },
                    )
                )
            else:
                steps.append(
                    ActionStep(
                        kind="press",
                        selector=ep.selector,
                        value="Enter",
                        payload_id=f"{payload_id}_enter",
                        vector="inputs",
                        meta={
                            "field_selector": ep.selector,
                            "trigger_payload_id": payload_id,
                        },
                    )
                )

        if form_sel and form_sel not in forms_exercised:
            forms_exercised.append(form_sel)

    # Synthesize deterministic double-submit race probes on safe exercised forms
    for form_sel in forms_exercised:
        submit_ep = submit_btn_by_form.get(form_sel)
        if submit_ep is not None:
            steps.append(
                ActionStep(
                    kind="double_click",
                    selector=submit_ep.selector,
                    value="",
                    payload_id="double_submit_race",
                    vector="inputs",
                    meta={"form_selector": form_sel},
                )
            )

    return steps


# ---------------------------------------------------------------------------
# Vector 2: Reversible Live DOM Dirty-Data & Pseudo-L10n Stress
# ---------------------------------------------------------------------------

DIRTY_DATA_MODES: tuple[str, ...] = ("long_copy", "extreme_numbers", "rtl_flip")
LONG_COPY_SUFFIX: str = " [Erweiterte Konfigurationsbeschreibung]"

DIRTY_DATA_JS_SNIPPET: str = r"""
({ mode, suffix = " [Erweiterte Konfigurationsbeschreibung]" }) => {
  if (!window.__pc_dirty_backup) {
    window.__pc_dirty_backup = {
      textNodes: new Map(),
      dirSaved: false,
      hasDirAttr: false,
      origDir: null,
      appliedModes: [],
    };
  }
  const backup = window.__pc_dirty_backup;

  const isHiddenEl = (el) => {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return true;
    const tag = el.tagName;
    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT' || tag === 'TEMPLATE' || tag === 'SVG') {
      return true;
    }
    if (el.hidden) return true;
    if (
      el.parentElement &&
      el.parentElement.tagName === 'DETAILS' &&
      !el.parentElement.hasAttribute('open') &&
      tag !== 'SUMMARY'
    ) {
      return true;
    }
    const cs = window.getComputedStyle(el);
    return (
      cs.display === 'none' ||
      cs.visibility === 'hidden' ||
      cs.visibility === 'collapse' ||
      cs.contentVisibility === 'hidden'
    );
  };

  if (mode === 'rtl_flip') {
    if (!backup.dirSaved) {
      backup.dirSaved = true;
      backup.hasDirAttr = document.documentElement.hasAttribute('dir');
      backup.origDir = document.documentElement.getAttribute('dir');
    }
    document.documentElement.setAttribute('dir', 'rtl');
    backup.appliedModes.push('rtl_flip');
    return {
      mode,
      mutated_count: 1,
      dir: document.documentElement.getAttribute('dir') || '',
    };
  }

  const isLongCopyTarget = (el) => {
    const tag = el.tagName;
    if (tag === 'A' && el.closest && el.closest('header, nav')) {
      const cs = window.getComputedStyle(el);
      if (cs.whiteSpace === 'nowrap') return false;
    }
    if (/^H[1-6]$/.test(tag)) return true;
    if (tag === 'BUTTON' || tag === 'A' || tag === 'TH' || tag === 'TD') return true;
    const role = (el.getAttribute('role') || '').toLowerCase();
    if (role === 'heading' || role === 'button' || role === 'tab' || role === 'menuitem') return true;
    const cls = typeof el.className === 'string' ? el.className : '';
    if (/\b(?:badge|pill|tag|chip|kpi|stat)\b/i.test(cls) || /(?:badge|pill|chip)/i.test(cls)) {
      return true;
    }
    return false;
  };

  const seenTextNodes = new Set();
  let mutated = 0;

  const saveAndSet = (tn, nextVal) => {
    if (nextVal === tn.nodeValue) return;
    if (!backup.textNodes.has(tn)) {
      backup.textNodes.set(tn, tn.nodeValue);
    }
    tn.nodeValue = nextVal;
    mutated += 1;
  };

  const mutateNumericText = (raw) => {
    let out = raw;
    out = out.replace(/\$\s?\d[\d,]*(?:\.\d+)?/g, '$9,999,999.99');
    out = out.replace(/€\s?\d[\d,]*(?:\.\d+)?/g, '€9,999,999.99');
    out = out.replace(/£\s?\d[\d,]*(?:\.\d+)?/g, '£9,999,999.99');
    out = out.replace(/¥\s?\d[\d,]*(?:\.\d+)?/g, '¥9,999,999');
    out = out.replace(/\b\d+(?:\.\d+)?%/g, '999.99%');
    // Only replace standalone numbers if no currency/percent already matched this chunk
    if (out === raw) {
      out = out.replace(/(?<![A-Za-z_#:$€£¥-])\b\d[\d,]*(?:\.\d+)?\b(?![A-Za-z_%])/g, '9,999,999');
    }
    return out;
  };

  const walkNode = (node, insideTarget) => {
    if (!node) return;
    if (node.nodeType === Node.TEXT_NODE) {
      if (seenTextNodes.has(node)) return;
      const val = node.nodeValue || '';
      if (!val.trim()) return;
      if (mode === 'long_copy') {
        if (!insideTarget) return;
        seenTextNodes.add(node);
        if (!val.includes(suffix)) {
          saveAndSet(node, val.replace(/\s+$/, '') + suffix);
        }
      } else if (mode === 'extreme_numbers') {
        seenTextNodes.add(node);
        const nextVal = mutateNumericText(val);
        saveAndSet(node, nextVal);
      }
      return;
    }

    if (node.nodeType === Node.ELEMENT_NODE) {
      if (isHiddenEl(node)) return;
      const nextInside = insideTarget || (mode === 'long_copy' && isLongCopyTarget(node));
      if (node.shadowRoot) {
        for (const child of node.shadowRoot.childNodes) {
          walkNode(child, nextInside);
        }
      }
      for (const child of node.childNodes) {
        walkNode(child, nextInside);
      }
      return;
    }

    if (node.childNodes) {
      for (const child of node.childNodes) {
        walkNode(child, insideTarget);
      }
    }
  };

  walkNode(document.body || document.documentElement, false);
  backup.appliedModes.push(mode);
  return {
    mode,
    mutated_count: mutated,
    dir: document.documentElement.getAttribute('dir') || '',
  };
}
"""

REVERT_DIRTY_DATA_JS_SNIPPET: str = r"""
() => {
  const backup = window.__pc_dirty_backup;
  if (!backup) {
    return { reverted: true, text_nodes_restored: 0, dir_restored: false };
  }
  let restored = 0;
  if (backup.textNodes && typeof backup.textNodes.forEach === 'function') {
    backup.textNodes.forEach((origVal, tn) => {
      try {
        tn.nodeValue = origVal;
        restored += 1;
      } catch (_err) {
        // Detached node is safely ignored
      }
    });
    backup.textNodes.clear();
  }
  let dirRestored = false;
  if (backup.dirSaved) {
    if (backup.hasDirAttr && backup.origDir !== null) {
      document.documentElement.setAttribute('dir', backup.origDir);
    } else {
      document.documentElement.removeAttribute('dir');
    }
    dirRestored = true;
  }
  delete window.__pc_dirty_backup;
  return {
    reverted: true,
    text_nodes_restored: restored,
    dir_restored: dirRestored,
  };
}
"""


def apply_dirty_data_stress(page: Page, mode: str) -> dict[str, Any]:
    """Apply a reversible live-DOM dirty-data or pseudo-L10n stress mutation.

    Supported modes: ``"long_copy"``, ``"extreme_numbers"``, ``"rtl_flip"``.
    Originals are backed up on ``window.__pc_dirty_backup`` so
    :func:`revert_dirty_data_stress` restores the DOM cleanly.
    """
    if mode not in DIRTY_DATA_MODES:
        valid = ", ".join(DIRTY_DATA_MODES)
        raise ValueError(f"Unknown dirty-data mode {mode!r}; expected one of: {valid}")
    result: dict[str, Any] = page.evaluate(
        DIRTY_DATA_JS_SNIPPET,
        {"mode": mode, "suffix": LONG_COPY_SUFFIX},
    )
    return result


def revert_dirty_data_stress(page: Page) -> dict[str, Any]:
    """Restore all DOM text nodes and ``dir`` attribute modified by dirty-data stress."""
    result: dict[str, Any] = page.evaluate(REVERT_DIRTY_DATA_JS_SNIPPET)
    return result


# ---------------------------------------------------------------------------
# Vector 3: Viewport, 200% Zoom, Dark Mode & Scroll Matrix
# ---------------------------------------------------------------------------


def build_env_stress_steps(viewports: Sequence[str] | None = None) -> list[ActionStep]:
    """Build the deterministic environment stress matrix (viewports, scroll, dark/light, 200% zoom)."""
    vp_list = tuple(viewports) if viewports is not None else tuple(VIEWPORT_PRESETS.keys())
    for vp in vp_list:
        if vp not in VIEWPORT_PRESETS:
            valid = ", ".join(VIEWPORT_PRESETS.keys())
            raise ValueError(f"Unknown viewport preset {vp!r}; expected one of: {valid}")

    steps: list[ActionStep] = []
    for vp in vp_list:
        width, height, is_mobile = VIEWPORT_PRESETS[vp]
        steps.append(
            ActionStep(
                kind="set_viewport",
                value=vp,
                payload_id=f"viewport_{vp}",
                vector="viewports",
                meta={
                    "viewport": vp,
                    "width": width,
                    "height": height,
                    "is_mobile": is_mobile,
                },
            )
        )
        steps.append(
            ActionStep(
                kind="scroll",
                value="480",
                payload_id=f"scroll_480_{vp}",
                vector="viewports",
                meta={"x": 0, "y": 480, "viewport": vp},
            )
        )
        steps.append(
            ActionStep(
                kind="scroll",
                value="0",
                payload_id=f"scroll_top_{vp}",
                vector="viewports",
                meta={"x": 0, "y": 0, "viewport": vp},
            )
        )

    steps.extend(
        [
            ActionStep(
                kind="emulate_color_scheme",
                value="dark",
                payload_id="color_scheme_dark",
                vector="viewports",
                meta={"color_scheme": "dark"},
            ),
            ActionStep(
                kind="emulate_color_scheme",
                value="light",
                payload_id="color_scheme_light",
                vector="viewports",
                meta={"color_scheme": "light"},
            ),
            ActionStep(
                kind="set_zoom",
                value="200%",
                payload_id="zoom_200",
                vector="viewports",
                meta={"zoom_percent": 200, "factor": 2.0},
            ),
            ActionStep(
                kind="set_zoom",
                value="100%",
                payload_id="zoom_100_reset",
                vector="viewports",
                meta={"zoom_percent": 100, "factor": 1.0},
            ),
        ]
    )
    return steps


# ---------------------------------------------------------------------------
# Vector 4: Deterministic Network & API Chaos Intercepts
# ---------------------------------------------------------------------------

_CHAOS_ROUTES: WeakKeyDictionary[Page, list[tuple[str, Callable[[Route], None]]]] = (
    WeakKeyDictionary()
)

SINGULAR_API_SEGMENTS: frozenset[str] = frozenset(
    {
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
    }
)

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_NUMERIC_OR_HEX_ID_RE = re.compile(r"^(?:\d+|[0-9a-fA-F]{16,})$")


def _normalize_origin(url: str) -> tuple[str, str] | None:
    if not url:
        return None
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    return (parts.scheme.lower(), parts.netloc.lower())


def is_singular_endpoint(url: str) -> bool:
    """Return True if ``url`` heuristically represents a singular JSON object endpoint."""
    path = urlsplit(url).path.strip("/")
    if not path:
        return True
    last = path.rsplit("/", 1)[-1]
    if last.lower().endswith(".json"):
        last = last[:-5]
    low = last.lower()
    if not low:
        return True
    if low in SINGULAR_API_SEGMENTS:
        return True
    if _NUMERIC_OR_HEX_ID_RE.match(last) or _UUID_RE.match(last):
        return True
    return not low.endswith("s")


def install_network_chaos(
    page: Page,
    profile: NetworkChaosProfile,
    *,
    target_origin: str,
) -> dict[str, Any]:
    """Install deterministic Playwright ``page.route`` fault injection for ``profile``.

    Never intercepts initial HTML ``document`` requests. Only intercepts requests
    matching ``target_origin`` (when provided) so cross-origin isolation routes remain intact.
    """
    clear_network_chaos(page)

    if profile.kind == "none":
        return {"installed": False, "kind": "none", "label": profile.label}

    expected_origin = _normalize_origin(target_origin)
    pattern = profile.url_pattern or "**/*"
    stats: dict[str, int] = {"intercepted": 0}

    def _handle(route: Route) -> None:
        req = route.request
        if expected_origin is not None:
            req_origin = _normalize_origin(req.url)
            if req_origin != expected_origin:
                route.fallback()
                return

        # Never block the initial HTML document itself
        if req.resource_type == "document":
            route.fallback()
            return

        is_api = req.resource_type in ("xhr", "fetch")

        if profile.kind == "empty_json" and is_api:
            stats["intercepted"] += 1
            body = "{}" if is_singular_endpoint(req.url) else "[]"
            route.fulfill(
                status=200,
                content_type="application/json; charset=utf-8",
                headers={"X-PixelCritic-Chaos": "1"},
                body=body,
            )
            return

        if profile.kind == "http_500" and is_api:
            stats["intercepted"] += 1
            route.fulfill(
                status=500,
                content_type="application/json; charset=utf-8",
                headers={"X-PixelCritic-Chaos": "1"},
                body='{"error":"Injected 500 chaos"}',
            )
            return

        if profile.kind == "broken_images" and req.resource_type == "image":
            stats["intercepted"] += 1
            route.fulfill(
                status=404,
                content_type="text/plain; charset=utf-8",
                headers={"X-PixelCritic-Chaos": "1"},
                body="Injected 404 image chaos",
            )
            return

        if profile.kind == "network_abort" and is_api:
            stats["intercepted"] += 1
            route.abort("failed")
            return

        route.fallback()

    page.route(pattern, _handle)
    _CHAOS_ROUTES[page] = [(pattern, _handle)]
    return {
        "installed": True,
        "kind": profile.kind,
        "label": profile.label,
        "url_pattern": pattern,
        "target_origin": target_origin,
        "stats": stats,
    }


def clear_network_chaos(page: Page) -> None:
    """Remove all chaos route handlers previously installed on ``page``."""
    handlers = _CHAOS_ROUTES.pop(page, [])
    for pattern, handler in handlers:
        try:
            page.unroute(pattern, handler)
        except PlaywrightError:
            pass


# ---------------------------------------------------------------------------
# Vector 5: Keyboard Focus-Trap, Modal-Escape & Focus-Ring Probe
# ---------------------------------------------------------------------------

_KEYBOARD_INSPECT_JS = r"""
() => {
  const esc = (s) => (window.CSS && CSS.escape ? CSS.escape(s) : String(s).replace(/([^\w-])/g, '\\$1'));

  const buildLocalSelector = (el, root) => {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return '';
    const testId = el.getAttribute('data-testid') || el.getAttribute('data-test');
    if (testId) {
      const sel = `[data-testid="${testId.replace(/"/g, '\\"')}"]`;
      if (root && root.querySelectorAll && root.querySelectorAll(sel).length === 1) return sel;
    }
    if (el.id) {
      const sel = `#${esc(el.id)}`;
      try {
        if (root && root.querySelectorAll && root.querySelectorAll(sel).length === 1) return sel;
      } catch (_e) {}
    }
    const tag = el.tagName.toLowerCase();
    const parts = [];
    let cur = el;
    while (cur && cur.nodeType === Node.ELEMENT_NODE) {
      let seg = cur.tagName.toLowerCase();
      if (cur.id) {
        seg = `#${esc(cur.id)}`;
        parts.unshift(seg);
        break;
      }
      const parent = cur.parentElement;
      if (parent) {
        let idx = 1;
        let sib = cur.previousElementSibling;
        while (sib) {
          if (sib.tagName === cur.tagName) idx += 1;
          sib = sib.previousElementSibling;
        }
        seg = `${seg}:nth-of-type(${idx})`;
      }
      parts.unshift(seg);
      cur = parent;
    }
    return parts.join(' > ') || tag;
  };

  const isVisible = (el) => {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return false;
    let cur = el;
    while (cur && cur.nodeType === Node.ELEMENT_NODE) {
      if (cur.hidden || cur.getAttribute('aria-hidden') === 'true') return false;
      if (
        cur.parentElement &&
        cur.parentElement.tagName === 'DETAILS' &&
        !cur.parentElement.hasAttribute('open') &&
        cur.tagName !== 'SUMMARY'
      ) {
        return false;
      }
      const cs = window.getComputedStyle(cur);
      if (
        cs.display === 'none' ||
        cs.visibility === 'hidden' ||
        cs.visibility === 'collapse' ||
        cs.contentVisibility === 'hidden'
      ) {
        return false;
      }
      if (parseFloat(cs.opacity) === 0) return false;
      const root = cur.getRootNode();
      cur = cur.parentElement || (root instanceof ShadowRoot ? root.host : null);
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };

  const isDisabled = (el) => {
    if (!el) return true;
    if (el.disabled === true || el.getAttribute('aria-disabled') === 'true') return true;
    if (el.closest && el.closest('fieldset[disabled]')) return true;
    return false;
  };

  const isTabbable = (el) => {
    if (!isVisible(el) || isDisabled(el)) return false;
    const tag = el.tagName.toLowerCase();
    const tiAttr = el.getAttribute('tabindex');
    if (tiAttr !== null) {
      const ti = parseInt(tiAttr, 10);
      if (!Number.isNaN(ti) && ti < 0) return false;
      if (!Number.isNaN(ti) && ti >= 0) return true;
    }
    if (tag === 'a' && el.hasAttribute('href')) return true;
    if (tag === 'button' || tag === 'textarea' || tag === 'select' || tag === 'summary') return true;
    if (tag === 'input' && (el.getAttribute('type') || 'text').toLowerCase() !== 'hidden') return true;
    if (el.isContentEditable) return true;
    return false;
  };

  const isOpenModal = (el) => {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return false;
    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    const ariaModal = el.getAttribute('aria-modal') === 'true';
    if (tag === 'dialog' && el.hasAttribute('open')) return isVisible(el);
    if (role === 'dialog' || role === 'alertdialog' || ariaModal) return isVisible(el);
    return false;
  };

  const CLOSE_RE =
    /\b(?:close|dismiss|cancel|done|ok|exit|fermer|schließen|cerrar|chiudi|fechar)\b|[×✕✖⨯✗✘]|閉じる|关闭|닫기/i;
  const findVisibleCloseSelector = (modalEl, modalDomRoot, modalHostChain, modalLocalSel) => {
    let foundSel = '';
    const scan = (node, domRoot, chain) => {
      if (!node || foundSel) return;
      const children = node.children || [];
      for (const child of children) {
        if (foundSel) return;
        const localSel = buildLocalSelector(child, domRoot);
        const fullSel = chain.length ? chain.concat(localSel).join(' >> ') : localSel;
        const tag = child.tagName.toLowerCase();
        const role = (child.getAttribute('role') || '').toLowerCase();
        if (
          (tag === 'button' || role === 'button' || (tag === 'a' && child.hasAttribute('href'))) &&
          isVisible(child) &&
          !isDisabled(child)
        ) {
          const form = child.closest && child.closest('form[method="dialog"]');
          const text = [
            child.getAttribute('aria-label') || '',
            child.getAttribute('title') || '',
            child.innerText || child.textContent || '',
            child.id || '',
            typeof child.className === 'string' ? child.className : '',
          ].join(' ');
          if (form || CLOSE_RE.test(text)) {
            foundSel = fullSel;
            return;
          }
        }
        if (child.shadowRoot) scan(child.shadowRoot, child.shadowRoot, chain.concat(localSel));
        scan(child, domRoot, chain);
      }
    };
    if (modalEl.shadowRoot) {
      scan(modalEl.shadowRoot, modalEl.shadowRoot, modalHostChain.concat(modalLocalSel));
    }
    scan(modalEl, modalDomRoot, modalHostChain);
    return foundSel;
  };

  const countTabbablesInSubtree = (modalEl) => {
    let count = 0;
    const scan = (root) => {
      if (!root) return;
      const children = root.children || [];
      for (const child of children) {
        if (isTabbable(child)) count += 1;
        if (child.shadowRoot) scan(child.shadowRoot);
        scan(child);
      }
    };
    if (modalEl.shadowRoot) scan(modalEl.shadowRoot);
    scan(modalEl);
    return count;
  };

  // Count all tabbable elements and open modals across standard DOM + Shadow DOM
  let totalFocusable = 0;
  const openModals = [];
  const walk = (node, domRoot, hostChain) => {
    if (!node) return;
    const children = node.children || [];
    for (const el of children) {
      const localSel = buildLocalSelector(el, domRoot);
      const fullSel = hostChain.length ? hostChain.concat(localSel).join(' >> ') : localSel;
      if (isTabbable(el)) {
        totalFocusable += 1;
      }
      if (isOpenModal(el)) {
        const closeSelector = findVisibleCloseSelector(el, domRoot, hostChain, localSel);
        openModals.push({
          selector: fullSel,
          hasClose: Boolean(closeSelector),
          closeSelector,
          focusableCount: countTabbablesInSubtree(el),
          el,
        });
      }
      if (el.shadowRoot) {
        walk(el.shadowRoot, el.shadowRoot, hostChain.concat(localSel));
      }
      walk(el, domRoot, hostChain);
    }
  };
  walk(document, document, []);

  // Inspect deep activeElement (piercing open Shadow DOM)
  let active = document.activeElement;
  const activeHosts = [];
  let activeRoot = document;
  while (active && active.shadowRoot && active.shadowRoot.activeElement) {
    activeHosts.push(buildLocalSelector(active, activeRoot));
    activeRoot = active.shadowRoot;
    active = activeRoot.activeElement;
  }

  let activeSig = 'document:body';
  let isBody = true;
  let missingFocusRing = false;
  let insideOpenModal = false;

  if (
    active &&
    active.nodeType === Node.ELEMENT_NODE &&
    active !== document.body &&
    active !== document.documentElement
  ) {
    isBody = false;
    const localActiveSel = buildLocalSelector(active, activeRoot);
    activeSig = activeHosts.length
      ? activeHosts.concat(localActiveSel).join(' >> ')
      : localActiveSel;
    const cs = window.getComputedStyle(active);
    const outlineNone =
      cs.outlineStyle === 'none' || parseFloat(cs.outlineWidth || '0') === 0;
    const shadowNone = cs.boxShadow === 'none' || cs.boxShadow === '';
    missingFocusRing = outlineNone && shadowNone;

    // Check if active element lies inside any currently open modal
    let cur = active;
    while (cur && cur.nodeType === Node.ELEMENT_NODE) {
      if (openModals.some((m) => m.el === cur)) {
        insideOpenModal = true;
        break;
      }
      const r = cur.getRootNode();
      cur = cur.parentElement || (r instanceof ShadowRoot ? r.host : null);
    }
  }

  const modalCloseSelectors = [];
  const seenClose = new Set();
  let modalFocusableCount = 0;
  for (const m of openModals) {
    if (m.closeSelector && !seenClose.has(m.closeSelector)) {
      seenClose.add(m.closeSelector);
      modalCloseSelectors.push(m.closeSelector);
    }
    if (m.focusableCount > modalFocusableCount) {
      modalFocusableCount = m.focusableCount;
    }
  }

  return {
    totalFocusable,
    activeSig,
    isBody,
    missingFocusRing,
    insideOpenModal,
    openModalCount: openModals.length,
    openModalSelectors: openModals.map((m) => m.selector),
    modalHasVisibleClose: openModals.length > 0 ? openModals.every((m) => m.hasClose) : false,
    modalCloseSelectors,
    modalFocusableCount,
  };
}
"""


def _detect_focus_trap(
    non_body_trace: list[str],
    total_focusable: int,
) -> tuple[bool, str, list[str]]:
    """Deterministically detect single-element stuck focus or <=4-element focus cycle."""
    if len(non_body_trace) < 4:
        return False, "", []

    # Case 1: stuck on a single element for >= 4 consecutive Tab presses
    tail4 = non_body_trace[-4:]
    if len(set(tail4)) == 1 and total_focusable > 1:
        return True, "focus_stuck_single_element", [tail4[0]]

    # Case 2: cycle of 2..4 distinct elements repeating >= 3 times while more focusables exist
    for cycle_len in (2, 3, 4):
        reps = 3
        window_len = cycle_len * reps
        if len(non_body_trace) >= window_len and total_focusable > cycle_len:
            tail = non_body_trace[-window_len:]
            period = tail[:cycle_len]
            if len(set(period)) == cycle_len and tail == period * reps:
                reason = (
                    "focus_cycle_two_elements"
                    if cycle_len == 2
                    else f"focus_cycle_{cycle_len}_elements"
                )
                return True, reason, list(period)

    return False, "", []


def run_keyboard_a11y_probe(page: Page, *, max_tabs: int = 20) -> dict[str, Any]:
    """Deterministically probe Tab order, focus traps, Escape/Close modal dismissal, and focus rings."""
    tabs_budget = max(0, int(max_tabs))
    before_state: dict[str, Any] = page.evaluate(_KEYBOARD_INSPECT_JS)
    open_modals_before = int(before_state["openModalCount"])
    modal_has_visible_close = bool(before_state["modalHasVisibleClose"])
    open_modal_selectors = list(before_state["openModalSelectors"])
    modal_focusable_count = int(before_state.get("modalFocusableCount", 0))
    total_focusable = int(before_state["totalFocusable"])

    visited_sequence: list[str] = []
    non_body_trace: list[str] = []
    non_body_in_modal: list[bool] = []
    missing_focus_ring_elements: list[str] = []
    missing_seen: set[str] = set()

    for _ in range(tabs_budget):
        page.keyboard.press("Tab")
        snap: dict[str, Any] = page.evaluate(_KEYBOARD_INSPECT_JS)
        total_focusable = max(total_focusable, int(snap["totalFocusable"]))
        sig = str(snap["activeSig"])
        visited_sequence.append(sig)
        if not snap["isBody"]:
            non_body_trace.append(sig)
            non_body_in_modal.append(bool(snap["insideOpenModal"]))
            if snap["missingFocusRing"] and sig not in missing_seen:
                missing_seen.add(sig)
                missing_focus_ring_elements.append(sig)

    open_modals_after_escape = open_modals_before
    modal_closed_on_escape = False
    close_button_attempted = False
    close_button_selector = ""
    open_modals_after_close_click = open_modals_before
    modal_closed_on_close_button = False

    if open_modals_before > 0:
        page.keyboard.press("Escape")
        page.evaluate(
            "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
        )
        after_esc: dict[str, Any] = page.evaluate(_KEYBOARD_INSPECT_JS)
        open_modals_after_escape = int(after_esc["openModalCount"])
        open_modals_after_close_click = open_modals_after_escape
        modal_closed_on_escape = open_modals_after_escape < open_modals_before

        # Live close-button verification when Escape did not dismiss the modal
        if not modal_closed_on_escape and modal_has_visible_close:
            close_selectors = list(
                after_esc.get("modalCloseSelectors")
                or before_state.get("modalCloseSelectors")
                or []
            )
            if close_selectors:
                close_button_selector = str(close_selectors[0])
                close_button_attempted = True
                try:
                    page.locator(close_button_selector).first.click(timeout=1500)
                except PlaywrightError:
                    pass
                try:
                    page.evaluate(
                        "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
                    )
                    after_close: dict[str, Any] = page.evaluate(_KEYBOARD_INSPECT_JS)
                    open_modals_after_close_click = int(after_close["openModalCount"])
                    modal_closed_on_close_button = (
                        open_modals_after_close_click < open_modals_before
                    )
                except PlaywrightError:
                    pass

    trap_detected, trap_reason, trap_elements = _detect_focus_trap(
        non_body_trace, total_focusable
    )
    # Intentional focus containment inside an accessible modal is ONLY valid when:
    # (a) the modal is actually dismissible (Escape or working Close button), AND
    # (b) Tab cycles across >= 2 controls inside it (or it genuinely has only 1 focusable control).
    modal_dismissible = modal_closed_on_escape or modal_closed_on_close_button
    trap_unique_len = len(set(trap_elements))
    trap_window = len(trap_elements) * (4 if len(trap_elements) == 1 else 3)
    if (
        trap_detected
        and open_modals_before > 0
        and modal_dismissible
        and (trap_unique_len >= 2 or (trap_unique_len == 1 and modal_focusable_count == 1))
        and non_body_in_modal
        and len(non_body_in_modal) >= trap_window
        and all(non_body_in_modal[-trap_window:])
    ):
        trap_detected = False
        trap_reason = ""
        trap_elements = []

    modal_unclosable = (
        open_modals_before > 0
        and (not modal_closed_on_escape)
        and (
            (not modal_has_visible_close)
            or (close_button_attempted and not modal_closed_on_close_button)
            or (trap_detected and len(set(trap_elements)) <= 1)
        )
    )
    unclosable_modal_selectors = open_modal_selectors if modal_unclosable else []

    return {
        "tabs_pressed": tabs_budget,
        "total_focusable_count": total_focusable,
        "visited_sequence": visited_sequence,
        "unique_visited_count": len(set(non_body_trace)),
        "focus_trap_detected": trap_detected,
        "trap_reason": trap_reason,
        "trap_elements": trap_elements,
        "open_modals_before": open_modals_before,
        "open_modals_after_escape": open_modals_after_escape,
        "modal_has_visible_close": modal_has_visible_close,
        "modal_closed_on_escape": modal_closed_on_escape,
        "close_button_attempted": close_button_attempted,
        "close_button_selector": close_button_selector,
        "open_modals_after_close_click": open_modals_after_close_click,
        "modal_closed_on_close_button": modal_closed_on_close_button,
        "modal_unclosable": modal_unclosable,
        "unclosable_modal_selectors": unclosable_modal_selectors,
        "missing_focus_ring_elements": missing_focus_ring_elements,
        "missing_focus_ring_count": len(missing_focus_ring_elements),
    }


__all__ = [
    "DIRTY_DATA_JS_SNIPPET",
    "DIRTY_DATA_MODES",
    "LONG_COPY_SUFFIX",
    "LONG_UNBROKEN_160",
    "REVERT_DIRTY_DATA_JS_SNIPPET",
    "SINGULAR_API_SEGMENTS",
    "TYPED_INPUT_CORPUS",
    "XSS_CANARY_IMG",
    "apply_dirty_data_stress",
    "build_env_stress_steps",
    "clear_network_chaos",
    "generate_input_steps",
    "install_network_chaos",
    "is_singular_endpoint",
    "revert_dirty_data_stress",
    "run_keyboard_a11y_probe",
]
