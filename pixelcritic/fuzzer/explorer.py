# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Stack-agnostic, deterministic DOM/Shadow-DOM discovery, state hashing & step execution."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any
from urllib.parse import parse_qsl, urljoin, urlsplit
from weakref import WeakKeyDictionary

from playwright.sync_api import Error as PlaywrightError, Page, Route

from pixelcritic.fuzzer.adversary import (
    apply_dirty_data_stress,
    clear_network_chaos,
    install_network_chaos,
    revert_dirty_data_stress,
    run_keyboard_a11y_probe,
)
from pixelcritic.fuzzer.types import (
    VIEWPORT_PRESETS,
    ActionStep,
    EntryPoint,
    NetworkChaosProfile,
)

# ---------------------------------------------------------------------------
# Volatile Text & URL Normalization (AFL-style Stable State Hashing)
# ---------------------------------------------------------------------------

_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_CLOCK_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:\s*[APap][Mm])?\b")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_LONG_HEX_RE = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_LARGE_NUM_RE = re.compile(
    r"(?<![A-Za-z_])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{4,}(?:\.\d+)?|\d+\.\d{4,})(?![A-Za-z_])"
)
_MULTI_SPACE_RE = re.compile(r"\s+")


def _normalize_volatile_text(text: str, *, max_len: int = 80) -> str:
    """Strip clocks, ISO timestamps, UUIDs, long hex, and large numbers while preserving small counters (0-999)."""
    if not text:
        return ""
    out = _ISO_TS_RE.sub("<TS>", text)
    out = _UUID_RE.sub("<UUID>", out)
    out = _CLOCK_TIME_RE.sub("<TIME>", out)
    out = _LONG_HEX_RE.sub("<HEX>", out)
    out = _LARGE_NUM_RE.sub("<NUM>", out)
    out = _MULTI_SPACE_RE.sub(" ", out).strip().lower()
    return out[:max_len]


def _normalize_url_for_hash(url: str) -> dict[str, Any]:
    """Normalize URL to (pathname, sorted normalized query pairs, normalized fragment)."""
    parts = urlsplit(url or "")
    scheme = parts.scheme.lower()
    if scheme in ("http", "https"):
        raw_segs = [seg for seg in parts.path.split("/") if seg]
        norm_segs: list[str] = []
        for seg in raw_segs:
            if _UUID_RE.fullmatch(seg) or _LONG_HEX_RE.fullmatch(seg) or seg.isdigit():
                norm_segs.append("<ID>")
            else:
                norm_segs.append(seg.lower())
        pathname = "/" + "/".join(norm_segs)
        norm_query = sorted(
            [
                k.strip().lower()[:32],
                _normalize_volatile_text(v, max_len=32),
            ]
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
        )
        return {
            "pathname": pathname,
            "query": norm_query,
            "hash": _normalize_volatile_text(parts.fragment, max_len=64),
        }
    return {
        "scheme": scheme or "about",
        "hash": _normalize_volatile_text(parts.fragment, max_len=64),
    }


_STATE_SNAPSHOT_JS = r"""
() => {
  const INTERACTIVE_ROLES = new Set([
    'button', 'link', 'tab', 'switch', 'menuitem',
    'checkbox', 'radio', 'combobox', 'textbox', 'searchbox',
  ]);
  const LANDMARK_TAGS = new Set(['main', 'nav', 'header', 'footer', 'aside']);
  const LANDMARK_ROLES = new Set([
    'main', 'navigation', 'banner', 'contentinfo', 'complementary',
    'search', 'region', 'dialog', 'alertdialog', 'tablist', 'tabpanel',
    'menu', 'menubar',
  ]);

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
    const tag = el.tagName.toLowerCase();
    const rect = el.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) return true;
    if (tag === 'form') {
      return Boolean(el.querySelector('input, button, select, textarea'));
    }
    return false;
  };

  const getLabelledBy = (el) => {
    const ids = (el.getAttribute('aria-labelledby') || '').trim().split(/\s+/).filter(Boolean);
    if (!ids.length) return '';
    const root = el.getRootNode() || document;
    const chunks = [];
    for (const id of ids) {
      const target = (root.getElementById && root.getElementById(id)) || document.getElementById(id);
      if (target) chunks.push((target.innerText || target.textContent || '').trim());
    }
    return chunks.join(' ').trim();
  };

  const conciseText = (el) => {
    const ariaLabel = (el.getAttribute('aria-label') || '').trim();
    if (ariaLabel) return ariaLabel.slice(0, 120);
    const labelled = getLabelledBy(el);
    if (labelled) return labelled.slice(0, 120);
    const tag = el.tagName.toLowerCase();
    if (tag === 'input') {
      const itype = (el.getAttribute('type') || 'text').toLowerCase();
      if (itype === 'submit' || itype === 'button' || itype === 'reset') {
        return (el.value || '').trim().slice(0, 120);
      }
      return (el.getAttribute('placeholder') || el.getAttribute('name') || '').trim().slice(0, 120);
    }
    if (tag === 'form') {
      return (el.getAttribute('name') || el.id || '').trim().slice(0, 120);
    }
    return (el.innerText || el.textContent || '').trim().slice(0, 120);
  };

  const isInteractive = (el) => {
    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute('role') || '').trim().toLowerCase().split(/\s+/)[0] || '';
    if (tag === 'a' && el.hasAttribute('href')) return true;
    if (tag === 'button' || tag === 'textarea' || tag === 'select' || tag === 'summary' || tag === 'form') {
      return true;
    }
    if (tag === 'input' && (el.getAttribute('type') || 'text').toLowerCase() !== 'hidden') return true;
    if (INTERACTIVE_ROLES.has(role)) return true;
    if (el.hasAttribute('aria-expanded') || el.hasAttribute('aria-haspopup')) return true;
    const ce = el.getAttribute('contenteditable');
    if (ce === 'true' || ce === '') return true;
    return false;
  };

  const BLOCK_CHILD_TAGS = new Set([
    'div', 'section', 'article', 'main', 'nav', 'header', 'footer', 'aside',
    'ul', 'ol', 'li', 'table', 'thead', 'tbody', 'tr', 'form', 'fieldset', 'dialog',
    'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'pre', 'blockquote',
  ]);
  const STATUS_ROLES = new Set(['status', 'alert', 'log', 'progressbar', 'meter']);

  const isCompactMetricContainer = (el) => {
    const tag = el.tagName.toLowerCase();
    if (tag === 'script' || tag === 'style' || tag === 'noscript' || tag === 'svg' || tag === 'option') {
      return false;
    }
    if (el.children.length > 3) return false;
    for (const ch of el.children) {
      const ctag = ch.tagName.toLowerCase();
      if (BLOCK_CHILD_TAGS.has(ctag) || isInteractive(ch)) return false;
      if (ch.children && ch.children.length > 0) return false;
    }
    const txt = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
    if (!txt || txt.length > 64) return false;
    return /\d/.test(txt);
  };

  const signatures = [];
  let openDialogCount = 0;

  const walk = (root, inShadow, insideMetric) => {
    if (!root) return;
    const children = root.children || [];
    for (const el of children) {
      const tag = el.tagName.toLowerCase();
      const role = (el.getAttribute('role') || '').trim().toLowerCase().split(/\s+/)[0] || '';
      const visible = isVisible(el);
      let capturedMetric = insideMetric;

      if (visible) {
        const isModal =
          (tag === 'dialog' && el.hasAttribute('open')) ||
          role === 'dialog' ||
          role === 'alertdialog' ||
          el.getAttribute('aria-modal') === 'true';
        if (isModal) {
          openDialogCount += 1;
        }

        const isLandmark =
          LANDMARK_TAGS.has(tag) ||
          LANDMARK_ROLES.has(role) ||
          (tag === 'section' && (el.hasAttribute('aria-label') || el.hasAttribute('aria-labelledby')));
        if (isLandmark) {
          const lmLabel = (el.getAttribute('aria-label') || getLabelledBy(el) || '').slice(0, 80);
          signatures.push({
            kind: 'landmark',
            tag,
            role,
            state: el.hasAttribute('open') ? 'open' : '',
            text: lmLabel,
            inShadow,
          });
        }

        const isHeading = /^h[1-6]$/.test(tag) || role === 'heading';
        if (isHeading) {
          signatures.push({
            kind: 'heading',
            tag,
            role,
            state: '',
            text: conciseText(el),
            inShadow,
          });
        }

        const interactive = isInteractive(el);
        if (interactive) {
          const states = [];
          for (const attr of ['aria-expanded', 'aria-selected', 'aria-checked', 'aria-pressed', 'aria-current']) {
            const v = el.getAttribute(attr);
            if (v !== null) states.push(`${attr}=${v}`);
          }
          if (tag === 'details' && el.hasAttribute('open')) states.push('open=true');
          if (tag === 'input' && (el.type === 'checkbox' || el.type === 'radio')) {
            states.push(`checked=${Boolean(el.checked)}`);
          }
          signatures.push({
            kind: 'control',
            tag,
            role,
            state: states.join(','),
            text: conciseText(el),
            inShadow,
          });
        }

        const isStatusNode =
          tag === 'output' || STATUS_ROLES.has(role) || el.hasAttribute('aria-live');
        if (!isHeading && !interactive && !insideMetric && (isStatusNode || (!isLandmark && isCompactMetricContainer(el)))) {
          const metricText = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 64);
          if (metricText) {
            signatures.push({
              kind: isStatusNode ? 'status' : 'metric',
              tag,
              role,
              state: '',
              text: metricText,
              inShadow,
            });
            capturedMetric = true;
          }
        }
      }

      if (el.shadowRoot) {
        walk(el.shadowRoot, true, capturedMetric);
      }
      walk(el, inShadow, capturedMetric);
    }
  };

  walk(document, false, false);

  return {
    url: window.location.href || '',
    title: document.title || '',
    openDialogCount,
    signatures,
  };
}
"""


def compute_state_hash(page: Page) -> str:
    """Compute a stable DOM-coverage SHA-256 fingerprint for ``page``.

    Hashes normalized URL (pathname + sorted non-UUID query param pairs +
    normalized hash), visible open dialog/modal count, document-ordered visible
    landmark/heading/control/counter signatures, and normalized document title —
    stripping clocks, ISO timestamps, UUIDs, and large volatile numbers while
    preserving small structural counters (0-999) and document order.
    """
    raw: dict[str, Any] = page.evaluate(_STATE_SNAPSHOT_JS)
    norm_sigs: list[str] = []
    for sig in raw.get("signatures", []):
        norm_text = _normalize_volatile_text(str(sig.get("text", "")), max_len=64)
        token = "|".join(
            [
                str(sig.get("kind", "")),
                str(sig.get("tag", "")),
                str(sig.get("role", "")),
                str(sig.get("state", "")),
                "shadow" if sig.get("inShadow") else "light",
                norm_text,
            ]
        )
        norm_sigs.append(token)

    payload = {
        "url": _normalize_url_for_hash(str(raw.get("url", ""))),
        "title": _normalize_volatile_text(str(raw.get("title", "")), max_len=80),
        "open_dialogs": int(raw.get("openDialogCount", 0)),
        "signatures": norm_sigs,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


# ---------------------------------------------------------------------------
# Entry-Point Discovery (Standard DOM + Open Shadow DOM + Destructive Classifier)
# ---------------------------------------------------------------------------

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_SEP_RE = re.compile(r"[-_/.:?=&+#]+")

DESTRUCTIVE_PATTERN = re.compile(
    r"\b(?:"
    r"delete|remove|destroy|logout|sign[\s-]?out|log[\s-]?out|"
    r"pay|purchase|charge|checkout|transfer|unsubscribe|"
    r"reset[\s-]?password|cancel[\s-]?subscription|deactivate|drop|wipe"
    r")\b",
    re.IGNORECASE,
)

_EXTERNAL_NON_HTTP_SCHEMES: tuple[str, ...] = ("mailto:", "tel:", "sms:", "ftp:")


def _tokenize_for_destructive_check(raw: str) -> str:
    if not raw:
        return ""
    step1 = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", raw)
    step2 = _TOKEN_SEP_RE.sub(" ", step1)
    return _MULTI_SPACE_RE.sub(" ", step2).strip().lower()


def classify_destructive_control(
    *,
    label: str = "",
    aria_label: str = "",
    el_id: str = "",
    name: str = "",
    href: str = "",
    action: str = "",
    class_name: str = "",
    http_method: str = "",
    hx_delete: bool = False,
    hx_mutating: str = "",
    safe_mode: bool = True,
    allow_mutations: bool = False,
) -> tuple[bool, str]:
    """Deterministically classify whether an interactive control is destructive."""
    if hx_delete:
        return True, "http_method:hx-delete"

    method_low = http_method.strip().lower()
    if method_low == "delete":
        return True, "http_method:delete"

    fields = (
        ("label", label),
        ("aria_label", aria_label),
        ("id", el_id),
        ("name", name),
        ("href", href),
        ("action", action),
        ("class", class_name),
    )
    for field_name, raw_val in fields:
        if not raw_val:
            continue
        tokenized = _tokenize_for_destructive_check(raw_val)
        match = DESTRUCTIVE_PATTERN.search(tokenized)
        if match:
            matched_token = _MULTI_SPACE_RE.sub("_", match.group(0).strip().lower())
            return True, f"destructive_keyword:{field_name}:{matched_token}"

    if safe_mode and not allow_mutations:
        if method_low in ("put", "patch"):
            return True, f"mutating_method:{method_low}"
        if hx_mutating:
            return True, f"mutating_method:{hx_mutating.lower()}"

    return False, ""


# ---------------------------------------------------------------------------
# Network-Level Safe-Mode Mutation Guard & Localhost Check
# ---------------------------------------------------------------------------

MUTATING_HTTP_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})

_MUTATION_GUARD_ROUTES: WeakKeyDictionary[Page, list[tuple[str, Callable[[Route], None]]]] = (
    WeakKeyDictionary()
)


def is_localhost_url(url: str) -> bool:
    """Return True for local loopback targets (localhost, 127.0.0.1, ::1) and file:// URIs."""
    raw = (url or "").strip()
    if not raw:
        return False
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme == "file":
        return True
    if scheme in ("http", "https"):
        host = (parts.hostname or "").lower().rstrip(".")
        return host in ("localhost", "127.0.0.1", "::1")
    return False


def install_mutation_guard(
    page: Page,
    *,
    target_origin: str = "",
    allow_mutations: bool = False,
    block_http_mutations: bool | None = None,
) -> dict[str, Any]:
    """Install a Playwright route guard that intercepts mutating HTTP requests in safe mode.

    When blocking is enabled (default when ``allow_mutations=False``, or explicitly
    controlled via ``block_http_mutations``), both same-origin and cross-origin ``POST``,
    ``PUT``, ``PATCH``, and ``DELETE`` requests are fulfilled safely with HTTP 403, header
    ``X-PixelCritic-SafeMode-Blocked: 1``, and body ``{"blocked_by":"pixelcritic_safe_mode"}``
    while incrementing ``stats["blocked"]``.
    """
    clear_mutation_guard(page)

    effective_block = (
        (not allow_mutations)
        if block_http_mutations is None
        else bool(block_http_mutations)
    )
    stats: dict[str, Any] = {"blocked": 0, "methods": {}, "urls": []}
    if not effective_block:
        return {
            "installed": False,
            "target_origin": target_origin,
            "allow_mutations": bool(allow_mutations),
            "block_http_mutations": False,
            "stats": stats,
        }

    expected_origin = _origin_tuple(target_origin)
    pattern = "**/*"

    def _handle(route: Route) -> None:
        req = route.request
        method = (req.method or "GET").upper()
        if method not in MUTATING_HTTP_METHODS:
            route.fallback()
            return

        req_origin = _origin_tuple(req.url)
        if req_origin is None:
            route.fallback()
            return

        stats["blocked"] = int(stats["blocked"]) + 1
        methods_map: dict[str, int] = stats["methods"]
        methods_map[method] = methods_map.get(method, 0) + 1
        urls_list: list[str] = stats["urls"]
        if len(urls_list) < 50:
            urls_list.append(f"{method} {req.url}")

        resp_headers = {"X-PixelCritic-SafeMode-Blocked": "1"}
        req_origin_hdr = (req.headers or {}).get("origin", "")
        if req_origin_hdr and req_origin != expected_origin:
            resp_headers["Access-Control-Allow-Origin"] = req_origin_hdr
            resp_headers["Access-Control-Expose-Headers"] = "X-PixelCritic-SafeMode-Blocked"
            if req_origin_hdr != "null":
                resp_headers["Access-Control-Allow-Credentials"] = "true"

        route.fulfill(
            status=403,
            content_type="application/json; charset=utf-8",
            headers=resp_headers,
            body='{"blocked_by":"pixelcritic_safe_mode"}',
        )

    page.route(pattern, _handle)
    _MUTATION_GUARD_ROUTES[page] = [(pattern, _handle)]
    return {
        "installed": True,
        "target_origin": target_origin,
        "allow_mutations": bool(allow_mutations),
        "block_http_mutations": True,
        "stats": stats,
    }


def clear_mutation_guard(page: Page) -> None:
    """Remove any mutation guard route handlers previously installed on ``page``."""
    handlers = _MUTATION_GUARD_ROUTES.pop(page, [])
    for pattern, handler in handlers:
        try:
            page.unroute(pattern, handler)
        except PlaywrightError:
            pass


def _origin_tuple(url: str) -> tuple[str, str] | None:
    if not url:
        return None
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    return (parts.scheme.lower(), parts.netloc.lower())


def _is_allowed_href(
    raw_href: str,
    *,
    expected_origin: tuple[str, str] | None,
    base_url: str,
) -> bool:
    href = raw_href.strip()
    if not href:
        return True
    low = href.lower()
    if low.startswith(_EXTERNAL_NON_HTTP_SCHEMES):
        return False
    if low.startswith("javascript:") or href.startswith("#"):
        return True
    if expected_origin is None:
        return True
    resolved = urljoin(base_url, href)
    resolved_origin = _origin_tuple(resolved)
    if resolved_origin is None:
        return True
    return resolved_origin == expected_origin


_DISCOVER_ENTRY_POINTS_JS = r"""
() => {
  const INTERACTIVE_ROLES = new Set([
    'button', 'link', 'tab', 'switch', 'menuitem',
    'checkbox', 'radio', 'combobox', 'textbox', 'searchbox',
  ]);

  const esc = (s) =>
    window.CSS && CSS.escape ? CSS.escape(s) : String(s).replace(/([^\w-])/g, '\\$1');

  const safeQueryCount = (root, sel) => {
    try {
      return root.querySelectorAll(sel).length;
    } catch (_err) {
      return 0;
    }
  };

  const buildLocalSelector = (el, root) => {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return '';
    const testId = el.getAttribute('data-testid') || el.getAttribute('data-test') || el.getAttribute('data-cy');
    if (testId) {
      const attrName = el.hasAttribute('data-testid')
        ? 'data-testid'
        : el.hasAttribute('data-test')
          ? 'data-test'
          : 'data-cy';
      const sel = `[${attrName}="${testId.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"]`;
      if (safeQueryCount(root, sel) === 1) return sel;
    }
    if (el.id) {
      const sel = `#${esc(el.id)}`;
      if (safeQueryCount(root, sel) === 1) return sel;
    }
    const tag = el.tagName.toLowerCase();
    const nameAttr = el.getAttribute('name');
    if (nameAttr && (tag === 'input' || tag === 'select' || tag === 'textarea' || tag === 'button' || tag === 'form')) {
      const sel = `${tag}[name="${nameAttr.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"]`;
      if (safeQueryCount(root, sel) === 1) return sel;
      if (tag === 'input') {
        const itype = (el.getAttribute('type') || 'text').toLowerCase();
        const valAttr = el.getAttribute('value');
        if ((itype === 'radio' || itype === 'checkbox') && valAttr !== null && valAttr !== '') {
          const pairSel = `input[name="${nameAttr.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"][value="${valAttr.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"]`;
          if (safeQueryCount(root, pairSel) === 1) return pairSel;
        }
      }
    }
    const ariaLabel = el.getAttribute('aria-label');
    if (ariaLabel) {
      const sel = `${tag}[aria-label="${ariaLabel.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"]`;
      if (safeQueryCount(root, sel) === 1) return sel;
    }
    if (tag === 'a' && el.hasAttribute('href')) {
      const hrefVal = el.getAttribute('href') || '';
      if (hrefVal && hrefVal.length <= 120) {
        const sel = `a[href="${hrefVal.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"]`;
        if (safeQueryCount(root, sel) === 1) return sel;
      }
    }

    // Universal deterministic CSS path inside current root
    const parts = [];
    let cur = el;
    while (cur && cur.nodeType === Node.ELEMENT_NODE) {
      let seg = cur.tagName.toLowerCase();
      if (cur.id) {
        const idSel = `#${esc(cur.id)}`;
        if (safeQueryCount(root, idSel) === 1) {
          parts.unshift(idSel);
          break;
        }
      }
      let idx = 1;
      let sib = cur.previousElementSibling;
      while (sib) {
        if (sib.tagName === cur.tagName) idx += 1;
        sib = sib.previousElementSibling;
      }
      seg = `${seg}:nth-of-type(${idx})`;
      parts.unshift(seg);
      const candidate = parts.join(' > ');
      if (safeQueryCount(root, candidate) === 1) {
        return candidate;
      }
      cur = cur.parentElement;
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
    const tag = el.tagName.toLowerCase();
    const rect = el.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) return true;
    if (tag === 'form') {
      const kids = el.querySelectorAll('input, button, select, textarea');
      for (const k of kids) {
        const kr = k.getBoundingClientRect();
        if (kr.width > 0 && kr.height > 0) return true;
      }
    }
    return false;
  };

  const isDisabled = (el) => {
    if (!el) return true;
    if (el.disabled === true || el.getAttribute('aria-disabled') === 'true') return true;
    const fs = el.closest && el.closest('fieldset[disabled]');
    if (fs) {
      const firstLegend = fs.querySelector(':scope > legend');
      if (!firstLegend || !firstLegend.contains(el)) return true;
    }
    return false;
  };

  const isInteractive = (el) => {
    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute('role') || '').trim().toLowerCase().split(/\s+/)[0] || '';
    if (tag === 'a' && el.hasAttribute('href')) return true;
    if (tag === 'button' || tag === 'textarea' || tag === 'select' || tag === 'summary' || tag === 'form') {
      return true;
    }
    if (tag === 'input' && (el.getAttribute('type') || 'text').toLowerCase() !== 'hidden') return true;
    if (INTERACTIVE_ROLES.has(role)) return true;
    if (el.hasAttribute('aria-expanded') || el.hasAttribute('aria-haspopup')) return true;
    const ce = el.getAttribute('contenteditable');
    if (ce === 'true' || ce === '') return true;
    return false;
  };

  const inferRole = (el) => {
    const explicit = (el.getAttribute('role') || '').trim().toLowerCase().split(/\s+/)[0];
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'button' || tag === 'summary') return 'button';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'select') return 'combobox';
    if (tag === 'form') return 'form';
    if (tag === 'input') {
      const itype = (el.getAttribute('type') || 'text').toLowerCase();
      if (itype === 'checkbox') return 'checkbox';
      if (itype === 'radio') return 'radio';
      if (itype === 'button' || itype === 'submit' || itype === 'reset' || itype === 'image') {
        return 'button';
      }
      if (itype === 'search') return 'searchbox';
      if (itype === 'number') return 'spinbutton';
      if (itype === 'range') return 'slider';
      return 'textbox';
    }
    const ce = el.getAttribute('contenteditable');
    if (ce === 'true' || ce === '') return 'textbox';
    return 'button';
  };

  const getLabel = (el, root) => {
    const ariaLabel = (el.getAttribute('aria-label') || '').trim();
    if (ariaLabel) return ariaLabel.slice(0, 120);

    const labelledBy = (el.getAttribute('aria-labelledby') || '').trim().split(/\s+/).filter(Boolean);
    if (labelledBy.length) {
      const parts = [];
      for (const id of labelledBy) {
        const ref = (root.getElementById && root.getElementById(id)) || document.getElementById(id);
        if (ref) parts.push((ref.innerText || ref.textContent || '').trim());
      }
      const joined = parts.join(' ').trim();
      if (joined) return joined.slice(0, 120);
    }

    const tag = el.tagName.toLowerCase();
    if (tag === 'input' || tag === 'select' || tag === 'textarea') {
      if (el.labels && el.labels.length > 0) {
        const lbl = (el.labels[0].innerText || el.labels[0].textContent || '').trim();
        if (lbl) return lbl.slice(0, 120);
      }
      if (el.id && root.querySelector) {
        const lblEl = root.querySelector(`label[for="${esc(el.id)}"]`);
        if (lblEl) {
          const lbl = (lblEl.innerText || lblEl.textContent || '').trim();
          if (lbl) return lbl.slice(0, 120);
        }
      }
      const itype = (el.getAttribute('type') || 'text').toLowerCase();
      if (itype === 'submit' || itype === 'button' || itype === 'reset') {
        const val = (el.value || '').trim();
        if (val) return val.slice(0, 120);
      }
      if (itype === 'image' && el.getAttribute('alt')) {
        return (el.getAttribute('alt') || '').trim().slice(0, 120);
      }
      const ph = (el.getAttribute('placeholder') || '').trim();
      if (ph) return ph.slice(0, 120);
      if (itype === 'checkbox' || itype === 'radio') {
        const valAttr = (el.getAttribute('value') || '').trim();
        if (valAttr && valAttr.toLowerCase() !== 'on') return valAttr.slice(0, 120);
      }
      return (el.getAttribute('name') || el.getAttribute('title') || '').trim().slice(0, 120);
    }

    if (tag === 'form') {
      const legend = el.querySelector('legend, h1, h2, h3');
      const ltxt = legend ? (legend.innerText || legend.textContent || '').trim() : '';
      return (ltxt || el.getAttribute('name') || el.id || '').trim().slice(0, 120);
    }

    const text = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
    if (text) return text.slice(0, 120);
    const title = (el.getAttribute('title') || '').trim();
    if (title) return title.slice(0, 120);
    const imgAlt = el.querySelector && el.querySelector('img[alt]');
    if (imgAlt) return (imgAlt.getAttribute('alt') || '').trim().slice(0, 120);
    return '';
  };

  const results = [];
  const formsBySel = {};
  let order = 0;

  const extractFormMeta = (formEl, formRoot) => {
    const hxMutating = formEl.hasAttribute('hx-put')
      ? 'hx-put'
      : formEl.hasAttribute('hx-patch')
        ? 'hx-patch'
        : '';
    return {
      label: getLabel(formEl, formRoot),
      aria_label: (formEl.getAttribute('aria-label') || '').trim(),
      el_id: formEl.id || '',
      name: (formEl.getAttribute('name') || '').trim(),
      action: (formEl.getAttribute('action') || '').trim(),
      class_name: typeof formEl.className === 'string' ? formEl.className : '',
      http_method: (formEl.getAttribute('method') || '').trim(),
      hx_delete: formEl.hasAttribute('hx-delete'),
      hx_mutating: hxMutating,
    };
  };

  const walk = (node, domRoot, hostChain) => {
    if (!node) return;
    const children = node.children || [];
    for (const el of children) {
      const localSel = buildLocalSelector(el, domRoot);
      const fullSel = hostChain.length ? hostChain.concat(localSel).join(' >> ') : localSel;

      if (isInteractive(el) && isVisible(el) && !isDisabled(el)) {
        const tag = el.tagName.toLowerCase();
        const rect = el.getBoundingClientRect();
        let formSel = '';
        let httpMethod = '';
        let formAction = '';
        const ownerForm = tag === 'form' ? el : el.form || (el.closest && el.closest('form'));
        if (ownerForm) {
          const formRoot = ownerForm.getRootNode();
          const formLocal = buildLocalSelector(ownerForm, formRoot);
          const resolvedFormSel = hostChain.length
            ? hostChain.concat(formLocal).join(' >> ')
            : formLocal;
          if (tag !== 'form') {
            formSel = resolvedFormSel;
          } else {
            formAction = (ownerForm.getAttribute('action') || '').trim();
          }
          if (resolvedFormSel && !formsBySel[resolvedFormSel]) {
            formsBySel[resolvedFormSel] = extractFormMeta(ownerForm, formRoot);
          }
          httpMethod =
            (el.getAttribute('formmethod') || ownerForm.getAttribute('method') || '').trim();
        }
        const hxMutating = el.hasAttribute('hx-put')
          ? 'hx-put'
          : el.hasAttribute('hx-patch')
            ? 'hx-patch'
            : '';

        results.push({
          selector: fullSel,
          tag,
          role: inferRole(el),
          input_type:
            tag === 'input'
              ? (el.getAttribute('type') || 'text').toLowerCase()
              : tag === 'button'
                ? (el.getAttribute('type') || '').toLowerCase()
                : '',
          label: getLabel(el, domRoot),
          aria_label: (el.getAttribute('aria-label') || '').trim(),
          el_id: el.id || '',
          name: (el.getAttribute('name') || '').trim(),
          href: (el.getAttribute('href') || '').trim(),
          action: formAction,
          class_name: typeof el.className === 'string' ? el.className : '',
          in_shadow_dom: hostChain.length > 0,
          shadow_host_chain: hostChain.slice(),
          form_selector: formSel,
          bbox: [
            Math.round(rect.x),
            Math.round(rect.y),
            Math.round(rect.width),
            Math.round(rect.height),
          ],
          dom_order: order,
          http_method: httpMethod,
          hx_delete: el.hasAttribute('hx-delete'),
          hx_mutating: hxMutating,
        });
        order += 1;
      }

      if (el.shadowRoot) {
        walk(el.shadowRoot, el.shadowRoot, hostChain.concat(localSel));
      }
      walk(el, domRoot, hostChain);
    }
  };

  walk(document, document, []);
  return { items: results, forms: formsBySel };
}
"""


def discover_entry_points(
    page: Page,
    *,
    safe_mode: bool = True,
    allow_mutations: bool = False,
    same_origin: str | None = None,
) -> list[EntryPoint]:
    """Discover all visible, enabled interactive controls across standard DOM and open Shadow DOM.

    - Classifies destructive controls (``is_destructive=True``, ``destructive_reason``)
      and propagates any destructive ``<form>``'s flag directly onto ALL child
      ``<input>``/``<textarea>``/``<select>``/``<button>`` controls belonging to that form.
    - Filters cross-origin ``a[href]`` links using ``same_origin`` (or ``page.url``
      origin when HTTP/HTTPS) so crawlers never escape to third-party domains.
    - Returns entries in 100% deterministic ``(dom_order, role, selector)`` order.
    """
    raw_payload: dict[str, Any] = page.evaluate(_DISCOVER_ENTRY_POINTS_JS)
    raw_items: list[dict[str, Any]] = list(raw_payload.get("items", []))
    raw_forms: dict[str, dict[str, Any]] = dict(raw_payload.get("forms", {}))
    page_url = page.url or ""
    expected_origin = _origin_tuple(same_origin) if same_origin else _origin_tuple(page_url)
    base_url = page_url if _origin_tuple(page_url) is not None else (same_origin or "")

    destructive_forms: dict[str, str] = {}
    for form_sel, form_meta in raw_forms.items():
        form_destructive, form_reason = classify_destructive_control(
            label=str(form_meta.get("label", "")),
            aria_label=str(form_meta.get("aria_label", "")),
            el_id=str(form_meta.get("el_id", "")),
            name=str(form_meta.get("name", "")),
            action=str(form_meta.get("action", "")),
            class_name=str(form_meta.get("class_name", "")),
            http_method=str(form_meta.get("http_method", "")),
            hx_delete=bool(form_meta.get("hx_delete", False)),
            hx_mutating=str(form_meta.get("hx_mutating", "")),
            safe_mode=safe_mode,
            allow_mutations=allow_mutations,
        )
        if form_destructive:
            destructive_forms[form_sel] = form_reason

    entries: list[EntryPoint] = []
    seen_selectors: set[str] = set()

    for item in raw_items:
        sel = str(item["selector"])
        if not sel or sel in seen_selectors:
            continue

        tag = str(item["tag"]).lower()
        href = str(item.get("href", ""))
        if tag == "a" and href:
            if not _is_allowed_href(href, expected_origin=expected_origin, base_url=base_url):
                continue

        is_destructive, reason = classify_destructive_control(
            label=str(item.get("label", "")),
            aria_label=str(item.get("aria_label", "")),
            el_id=str(item.get("el_id", "")),
            name=str(item.get("name", "")),
            href=href,
            action=str(item.get("action", "")),
            class_name=str(item.get("class_name", "")),
            http_method=str(item.get("http_method", "")),
            hx_delete=bool(item.get("hx_delete", False)),
            hx_mutating=str(item.get("hx_mutating", "")),
            safe_mode=safe_mode,
            allow_mutations=allow_mutations,
        )
        if tag == "form" and is_destructive and sel not in destructive_forms:
            destructive_forms[sel] = reason

        raw_bbox = item.get("bbox", [0, 0, 0, 0])
        bbox = (
            int(raw_bbox[0]),
            int(raw_bbox[1]),
            int(raw_bbox[2]),
            int(raw_bbox[3]),
        )
        ep = EntryPoint(
            selector=sel,
            tag=tag,
            role=str(item.get("role", "")),
            input_type=str(item.get("input_type", "")),
            label=str(item.get("label", "")),
            href=href,
            in_shadow_dom=bool(item.get("in_shadow_dom", False)),
            shadow_host_chain=tuple(str(h) for h in item.get("shadow_host_chain", [])),
            form_selector=str(item.get("form_selector", "")),
            bbox=bbox,
            dom_order=int(item.get("dom_order", 0)),
            is_destructive=is_destructive,
            destructive_reason=reason,
        )
        seen_selectors.add(sel)
        entries.append(ep)

    # Propagate destructive <form> classification directly onto all child form controls
    if destructive_forms:
        propagated: list[EntryPoint] = []
        for ep in entries:
            if (
                not ep.is_destructive
                and ep.form_selector
                and ep.form_selector in destructive_forms
            ):
                propagated.append(
                    replace(
                        ep,
                        is_destructive=True,
                        destructive_reason=f"parent_form:{destructive_forms[ep.form_selector]}",
                    )
                )
            else:
                propagated.append(ep)
        entries = propagated

    entries.sort(key=lambda e: (e.dom_order, e.role, e.selector))
    return entries


def resolve_select_options(
    page: Page,
    selector: str,
    *,
    timeout_ms: int = 4000,
) -> list[str]:
    """Return concrete enabled ``<option>`` values for ``selector`` (DOM or Shadow DOM)."""
    if not selector:
        return []
    try:
        raw = page.locator(selector).first.evaluate(
            """(sel) => {
              if (!sel || sel.tagName.toLowerCase() !== 'select') return [];
              const opts = Array.from(sel.options || []);
              return opts
                .filter((o) => {
                  if (o.disabled) return false;
                  const parent = o.parentElement;
                  if (parent && parent.tagName === 'OPTGROUP' && parent.disabled) return false;
                  return true;
                })
                .map((o) => String(o.value));
            }""",
            timeout=timeout_ms,
        )
        if isinstance(raw, list):
            return [str(v) for v in raw]
    except PlaywrightError:
        pass
    return []


# ---------------------------------------------------------------------------
# Deterministic Action Step Execution & Click Delta Telemetry
# ---------------------------------------------------------------------------

_INSTALL_ACTION_PROBE_JS = r"""
() => {
  const esc = (s) =>
    window.CSS && CSS.escape ? CSS.escape(s) : String(s).replace(/([^\w-])/g, '\\$1');

  const localSel = (el, root) => {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return '';
    if (el.id) return `#${esc(el.id)}`;
    let idx = 1;
    let sib = el.previousElementSibling;
    while (sib) {
      if (sib.tagName === el.tagName) idx += 1;
      sib = sib.previousElementSibling;
    }
    return `${el.tagName.toLowerCase()}:nth-of-type(${idx})`;
  };

  const deepActiveSig = () => {
    let el = document.activeElement;
    if (!el || el === document.body || el === document.documentElement) {
      return 'document:body';
    }
    const hosts = [];
    let root = document;
    while (el && el.shadowRoot && el.shadowRoot.activeElement) {
      hosts.push(localSel(el, root));
      root = el.shadowRoot;
      el = root.activeElement;
    }
    const leaf = localSel(el, root);
    return hosts.length ? hosts.concat(leaf).join(' >> ') : leaf;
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
      const r = cur.getRootNode();
      cur = cur.parentElement || (r instanceof ShadowRoot ? r.host : null);
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };

  const captureSnapshot = () => {
    let openDialogs = 0;
    const ariaPairs = [];
    const shadowRoots = [];
    let idx = 0;

    const walk = (root) => {
      if (!root) return;
      const children = root.children || [];
      for (const el of children) {
        const tag = el.tagName.toLowerCase();
        const role = (el.getAttribute('role') || '').toLowerCase();
        if (
          ((tag === 'dialog' && el.hasAttribute('open')) ||
            role === 'dialog' ||
            role === 'alertdialog' ||
            el.getAttribute('aria-modal') === 'true') &&
          isVisible(el)
        ) {
          openDialogs += 1;
        }
        const bits = [];
        for (const a of [
          'aria-expanded', 'aria-selected', 'aria-checked', 'aria-pressed',
          'aria-current', 'aria-hidden', 'aria-invalid', 'open',
        ]) {
          if (el.hasAttribute(a)) bits.push(`${a}=${el.getAttribute(a)}`);
        }
        if (tag === 'input' && (el.type === 'checkbox' || el.type === 'radio')) {
          bits.push(`checked=${Boolean(el.checked)}`);
        }
        if (tag === 'select') {
          bits.push(`sel=${el.selectedIndex}`);
        }
        if (bits.length) {
          ariaPairs.push(`${idx}:${tag}:${bits.join(',')}`);
        }
        idx += 1;
        if (el.shadowRoot) {
          shadowRoots.push(el.shadowRoot);
          walk(el.shadowRoot);
        }
        walk(el);
      }
    };
    walk(document);
    return {
      openDialogs,
      ariaDigest: ariaPairs.join(';'),
      activeSig: deepActiveSig(),
      scrollX: window.scrollX || 0,
      scrollY: window.scrollY || 0,
      shadowRoots,
    };
  };

  if (window.__pc_action_probe && Array.isArray(window.__pc_action_probe.observers)) {
    for (const o of window.__pc_action_probe.observers) {
      try { o.disconnect(); } catch (_e) {}
    }
  }

  const before = captureSnapshot();
  const state = {
    mutations: 0,
    observers: [],
    beforeOpenDialogs: before.openDialogs,
    beforeAriaDigest: before.ariaDigest,
    beforeActiveSig: before.activeSig,
    beforeScrollX: before.scrollX,
    beforeScrollY: before.scrollY,
    captureSnapshot,
  };

  const onMut = (records) => {
    state.mutations += records.length;
  };
  const cfg = { childList: true, subtree: true, attributes: true, characterData: true };
  if (document.documentElement) {
    const obs = new MutationObserver(onMut);
    obs.observe(document.documentElement, cfg);
    state.observers.push(obs);
  }
  for (const sr of before.shadowRoots) {
    const obs = new MutationObserver(onMut);
    obs.observe(sr, cfg);
    state.observers.push(obs);
  }

  window.__pc_action_probe = state;
  return {
    openDialogs: before.openDialogs,
    activeSig: before.activeSig,
  };
}
"""

_FINISH_ACTION_PROBE_JS = r"""
async () => {
  await new Promise((r) => setTimeout(r, 40));
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const state = window.__pc_action_probe;
  if (!state) {
    return { navigated: true };
  }
  for (const o of state.observers || []) {
    try { o.disconnect(); } catch (_e) {}
  }
  const after = state.captureSnapshot();
  delete window.__pc_action_probe;
  return {
    navigated: false,
    mutations: state.mutations,
    openDialogsBefore: state.beforeOpenDialogs,
    openDialogsAfter: after.openDialogs,
    ariaChanged: after.ariaDigest !== state.beforeAriaDigest,
    activeBefore: state.beforeActiveSig,
    activeAfter: after.activeSig,
    scrollChanged:
      Math.abs(after.scrollX - state.beforeScrollX) > 1 ||
      Math.abs(after.scrollY - state.beforeScrollY) > 1,
  };
}
"""

_INSPECT_TARGET_JS = r"""
(el) => {
  const esc = (s) =>
    window.CSS && CSS.escape ? CSS.escape(s) : String(s).replace(/([^\w-])/g, '\\$1');
  const localSel = (node) => {
    if (!node || node.nodeType !== Node.ELEMENT_NODE) return '';
    if (node.id) return `#${esc(node.id)}`;
    let idx = 1;
    let sib = node.previousElementSibling;
    while (sib) {
      if (sib.tagName === node.tagName) idx += 1;
      sib = sib.previousElementSibling;
    }
    return `${node.tagName.toLowerCase()}:nth-of-type(${idx})`;
  };

  const hosts = [];
  let root = el.getRootNode();
  while (root instanceof ShadowRoot) {
    hosts.unshift(localSel(root.host));
    root = root.host.getRootNode();
  }
  const leaf = localSel(el);
  const sig = hosts.length ? hosts.concat(leaf).join(' >> ') : leaf;

  const tag = el.tagName.toLowerCase();
  const role = (el.getAttribute('role') || '').toLowerCase();
  const itype = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : '';
  const nonTextInput = new Set(['button', 'submit', 'reset', 'image', 'checkbox', 'radio']);
  const isTextInput =
    tag === 'textarea' ||
    tag === 'select' ||
    (tag === 'input' && !nonTextInput.has(itype)) ||
    el.isContentEditable ||
    role === 'textbox' ||
    role === 'searchbox' ||
    role === 'combobox';

  return { sig, tag, isTextInput };
}
"""

_SET_ZOOM_JS = r"""
(percent) => {
  if (!window.__pc_zoom_backup) {
    window.__pc_zoom_backup = {
      zoom: document.documentElement.style.zoom || '',
      fontSize: document.documentElement.style.fontSize || '',
    };
  }
  if (percent === 100) {
    document.documentElement.style.zoom = window.__pc_zoom_backup.zoom;
    document.documentElement.style.fontSize = window.__pc_zoom_backup.fontSize;
    delete document.documentElement.dataset.pcZoom;
    delete window.__pc_zoom_backup;
    return { zoom_percent: 100, reset: true };
  }
  document.documentElement.style.zoom = `${percent}%`;
  document.documentElement.dataset.pcZoom = String(percent);
  return { zoom_percent: percent, reset: false };
}
"""


def _parse_zoom_percent(step: ActionStep) -> int:
    if "zoom_percent" in step.meta:
        return max(25, min(500, int(step.meta["zoom_percent"])))
    if "factor" in step.meta:
        return max(25, min(500, int(round(float(step.meta["factor"]) * 100))))
    raw = (step.value or "200%").strip()
    if raw.endswith("%"):
        return max(25, min(500, int(round(float(raw[:-1])))))
    val = float(raw)
    if val <= 10.0:
        return max(25, min(500, int(round(val * 100))))
    return max(25, min(500, int(round(val))))


def _base_telemetry(step: ActionStep) -> dict[str, Any]:
    return {
        "ok": True,
        "kind": step.kind,
        "selector": step.selector,
        "dom_mutated": False,
        "url_changed": False,
        "focus_changed": False,
        "aria_changed": False,
        "dialog_opened": False,
        "scroll_changed": False,
        "network_requests": 0,
        "elapsed_ms": 0.0,
        "error": "",
    }


def _run_with_delta_telemetry(
    page: Page,
    step: ActionStep,
    *,
    timeout_ms: int,
    action_fn: Any,
) -> dict[str, Any]:
    """Execute an interactive action wrapped in DOM/URL/ARIA/focus/network delta telemetry."""
    out = _base_telemetry(step)
    t0 = time.perf_counter()
    url_before = page.url or ""
    net_count = 0

    def _on_req(_req: Any) -> None:
        nonlocal net_count
        net_count += 1

    target_sig = ""
    target_is_text_input = False
    if step.selector:
        try:
            info = page.locator(step.selector).first.evaluate(_INSPECT_TARGET_JS, timeout=timeout_ms)
            target_sig = str(info.get("sig", ""))
            target_is_text_input = bool(info.get("isTextInput", False))
        except PlaywrightError:
            pass

    page.on("request", _on_req)
    try:
        try:
            page.evaluate(_INSTALL_ACTION_PROBE_JS)
        except PlaywrightError:
            pass

        action_fn()

        url_after = page.url or ""
        out["url_changed"] = url_after != url_before
        out["network_requests"] = net_count

        try:
            probe = page.evaluate(_FINISH_ACTION_PROBE_JS)
        except PlaywrightError:
            # Page navigated or reloaded during the settle window
            probe = {"navigated": True}

        if probe.get("navigated"):
            out["dom_mutated"] = True
            out["url_changed"] = (page.url or "") != url_before or True
        else:
            out["dom_mutated"] = int(probe.get("mutations", 0)) > 0
            out["dialog_opened"] = int(probe.get("openDialogsAfter", 0)) > int(
                probe.get("openDialogsBefore", 0)
            )
            out["aria_changed"] = bool(probe.get("ariaChanged", False))
            out["scroll_changed"] = bool(probe.get("scrollChanged", False))

            active_before = str(probe.get("activeBefore", "document:body"))
            active_after = str(probe.get("activeAfter", "document:body"))
            raw_focus_changed = active_after != active_before
            if target_is_text_input:
                out["focus_changed"] = raw_focus_changed
            else:
                # Clicking any button focuses that button natively in Chromium; only count
                # focus_changed as a real app effect when focus moves to a different element.
                out["focus_changed"] = (
                    raw_focus_changed
                    and active_after != target_sig
                    and active_after != "document:body"
                )
    except Exception as exc:  # noqa: BLE001
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            page.remove_listener("request", _on_req)
        except PlaywrightError:
            pass
        out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    return out


def execute_action_step(
    page: Page,
    step: ActionStep,
    *,
    timeout_ms: int = 4000,
) -> dict[str, Any]:
    """Execute a single deterministic :class:`ActionStep` on ``page`` (DOM or Shadow DOM).

    Returns structured telemetry including ``dom_mutated``, ``url_changed``,
    ``focus_changed``, ``aria_changed``, ``dialog_opened``, ``elapsed_ms``, and ``error``.
    """
    kind = step.kind

    if kind == "click":
        return _run_with_delta_telemetry(
            page,
            step,
            timeout_ms=timeout_ms,
            action_fn=lambda: page.locator(step.selector).first.click(timeout=timeout_ms),
        )

    if kind == "double_click":
        return _run_with_delta_telemetry(
            page,
            step,
            timeout_ms=timeout_ms,
            action_fn=lambda: page.locator(step.selector).first.dblclick(timeout=timeout_ms),
        )

    if kind == "submit":

        def _do_submit() -> None:
            loc = page.locator(step.selector).first
            tag = str(loc.evaluate("(el) => el.tagName.toLowerCase()", timeout=timeout_ms))
            if tag == "form":
                loc.evaluate(
                    """(form) => {
                      if (typeof form.requestSubmit === 'function') {
                        form.requestSubmit();
                      } else {
                        form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
                      }
                    }""",
                    timeout=timeout_ms,
                )
            elif tag in ("button", "a"):
                loc.click(timeout=timeout_ms)
            else:
                loc.press("Enter", timeout=timeout_ms)

        return _run_with_delta_telemetry(page, step, timeout_ms=timeout_ms, action_fn=_do_submit)

    if kind == "press":
        key = step.value or "Enter"

        def _do_press() -> None:
            if step.selector:
                page.locator(step.selector).first.press(key, timeout=timeout_ms)
            else:
                page.keyboard.press(key)

        return _run_with_delta_telemetry(page, step, timeout_ms=timeout_ms, action_fn=_do_press)

    out = _base_telemetry(step)
    t0 = time.perf_counter()
    try:
        if kind == "goto":
            url_before = page.url or ""
            target_url = step.value or step.selector
            page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
            out["url_changed"] = (page.url or "") != url_before
            out["dom_mutated"] = True

        elif kind == "fill":
            loc = page.locator(step.selector).first
            try:
                loc.fill(step.value, timeout=timeout_ms)
            except PlaywrightError:
                # Fallback for adversarial values rejected by strict native input masks;
                # uses native prototype value setter so React/Vue controlled inputs observe it.
                loc.evaluate(
                    """(el, val) => {
                      if (el.isContentEditable) {
                        el.textContent = val;
                      } else {
                        const proto =
                          el.tagName === 'TEXTAREA'
                            ? window.HTMLTextAreaElement && window.HTMLTextAreaElement.prototype
                            : window.HTMLInputElement && window.HTMLInputElement.prototype;
                        const desc = proto && Object.getOwnPropertyDescriptor(proto, 'value');
                        if (desc && typeof desc.set === 'function') {
                          desc.set.call(el, val);
                        } else {
                          el.value = val;
                        }
                      }
                      el.dispatchEvent(new Event('input', { bubbles: true }));
                      el.dispatchEvent(new Event('change', { bubbles: true }));
                    }""",
                    step.value,
                    timeout=timeout_ms,
                )
            out["dom_mutated"] = True

        elif kind == "select":
            loc = page.locator(step.selector).first
            strategy = str(step.meta.get("select_strategy", "")).lower()
            if not strategy and step.value.strip().lower() in ("first", "last"):
                opts = resolve_select_options(page, step.selector, timeout_ms=timeout_ms)
                if step.value not in opts:
                    strategy = step.value.strip().lower()
            if strategy in ("first", "last"):
                chosen = loc.evaluate(
                    """(sel, strat) => {
                      const opts = Array.from(sel.options || []);
                      const enabled = opts
                        .map((o, i) => ({
                          i,
                          value: String(o.value),
                          disabled: o.disabled || Boolean(
                            o.parentElement &&
                            o.parentElement.tagName === 'OPTGROUP' &&
                            o.parentElement.disabled
                          ),
                        }))
                        .filter((o) => !o.disabled);
                      if (!enabled.length) return null;
                      return strat === 'last' ? enabled[enabled.length - 1] : enabled[0];
                    }""",
                    strategy,
                    timeout=timeout_ms,
                )
                if isinstance(chosen, dict) and isinstance(chosen.get("i"), int) and chosen["i"] >= 0:
                    loc.select_option(index=chosen["i"], timeout=timeout_ms)
                    out["resolved_value"] = str(chosen.get("value", ""))
                    out["resolved_index"] = int(chosen["i"])
                    out["aria_changed"] = True
                    out["dom_mutated"] = True
                else:
                    out["ok"] = False
                    out["error"] = f"No enabled options available for select {step.selector!r}"
            else:
                selected_vals = loc.select_option(step.value, timeout=timeout_ms)
                resolved_val = selected_vals[0] if selected_vals else step.value
                out["resolved_value"] = str(resolved_val)
                out["aria_changed"] = True
                out["dom_mutated"] = True

        elif kind == "scroll":
            before_y = page.evaluate("() => window.scrollY || 0")
            x = int(step.meta.get("x", 0))
            y = int(step.meta["y"]) if "y" in step.meta else int(step.value or 0)
            if step.selector:
                page.locator(step.selector).first.scroll_into_view_if_needed(timeout=timeout_ms)
            else:
                page.evaluate("([sx, sy]) => window.scrollTo(sx, sy)", [x, y])
            page.evaluate("() => new Promise(r => requestAnimationFrame(r))")
            after_y = page.evaluate("() => window.scrollY || 0")
            out["scroll_changed"] = abs(after_y - before_y) > 1

        elif kind == "set_viewport":
            preset = step.value.strip().lower()
            if preset in VIEWPORT_PRESETS:
                w, h, _ = VIEWPORT_PRESETS[preset]
            elif "width" in step.meta and "height" in step.meta:
                w, h = int(step.meta["width"]), int(step.meta["height"])
            elif "x" in preset:
                w_s, h_s = preset.split("x", 1)
                w, h = int(w_s), int(h_s)
            else:
                raise ValueError(f"Invalid viewport specification: {step.value!r}")
            page.set_viewport_size({"width": w, "height": h})
            page.evaluate(
                "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
            )

        elif kind == "emulate_color_scheme":
            scheme_raw = (step.value or str(step.meta.get("color_scheme", "dark"))).strip().lower()
            if scheme_raw in ("reset", "none"):
                page.emulate_media(color_scheme=None)
            elif scheme_raw in ("dark", "light", "no-preference"):
                page.emulate_media(color_scheme=scheme_raw)  # type: ignore[arg-type]
            else:
                raise ValueError(f"Unsupported color_scheme: {scheme_raw!r}")

        elif kind == "set_zoom":
            percent = _parse_zoom_percent(step)
            zoom_res = page.evaluate(_SET_ZOOM_JS, percent)
            out["zoom"] = zoom_res
            out["dom_mutated"] = True

        elif kind == "inject_dirty_data":
            mode = (step.value or str(step.meta.get("mode", "long_copy"))).strip().lower()
            if mode in ("revert", "reset", "none"):
                out["dirty_data"] = revert_dirty_data_stress(page)
            else:
                out["dirty_data"] = apply_dirty_data_stress(page, mode)
            out["dom_mutated"] = True

        elif kind == "set_rtl":
            val = (step.value or "rtl").strip().lower()
            if val in ("rtl", "true", "1"):
                out["dirty_data"] = apply_dirty_data_stress(page, "rtl_flip")
            else:
                out["dirty_data"] = revert_dirty_data_stress(page)
            out["dom_mutated"] = True

        elif kind == "network_chaos":
            chaos_kind = (step.value or str(step.meta.get("kind", "none"))).strip().lower()
            if chaos_kind == "none":
                clear_network_chaos(page)
                out["chaos"] = {"installed": False, "kind": "none"}
            else:
                profile = NetworkChaosProfile(
                    kind=chaos_kind,  # type: ignore[arg-type]
                    url_pattern=str(step.meta.get("url_pattern", "**/*")),
                    label=str(step.meta.get("label", chaos_kind)),
                )
                origin = str(step.meta.get("target_origin", page.url or ""))
                out["chaos"] = install_network_chaos(page, profile, target_origin=origin)

        elif kind == "keyboard_tab_probe":
            max_tabs = int(step.meta.get("max_tabs", step.value or 20))
            probe_res = run_keyboard_a11y_probe(page, max_tabs=max_tabs)
            out["a11y_probe"] = probe_res

        else:
            raise ValueError(f"Unsupported ActionStep kind: {kind!r}")

    except Exception as exc:  # noqa: BLE001
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    return out


__all__ = [
    "DESTRUCTIVE_PATTERN",
    "MUTATING_HTTP_METHODS",
    "classify_destructive_control",
    "clear_mutation_guard",
    "compute_state_hash",
    "discover_entry_points",
    "execute_action_step",
    "install_mutation_guard",
    "is_localhost_url",
    "resolve_select_options",
]
