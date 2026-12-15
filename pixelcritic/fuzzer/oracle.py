# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic hard-proof exploit oracle, telemetry recorder, and evidence capture."""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Page

from pixelcritic.fuzzer.types import (
    ActionStep,
    BugCategory,
    EvidenceLevel,
    ExploitFinding,
    FindingClassification,
    NetworkChaosProfile,
    Severity,
)
from pixelcritic.oracle.detector import detect_defects
from pixelcritic.runtime.baseline import (
    BASELINE_SCHEMA_VERSION,
    BaselineEntry,
    BaselineSnapshot,
    diff_against_baseline,
    make_defect_fingerprint,
)

CHAOS_HEADER_NAME = "X-PixelCritic-Chaos"
SAFE_MODE_BLOCKED_HEADER_NAME = "X-PixelCritic-SafeMode-Blocked"
XSS_CANARY_ATTR = "data-pc-xss-canary"
MAX_SAMPLE_SELECTORS = 5

_SEVERITY_RANK: dict[str, int] = {"critical": 0, "major": 1, "minor": 2}
_VALID_SEVERITIES: frozenset[str] = frozenset(_SEVERITY_RANK.keys())
_EVIDENCE_LEVEL_RANK: dict[str, int] = {
    "observed": 0,
    "reproduced": 1,
    "regression_test_verified": 2,
}
_CLASSIFICATION_RANK: dict[str, int] = {
    "existing_debt": 0,
    "newly_discovered_state": 1,
    "stress_induced": 2,
    "pr_regression": 3,
}
_VALID_CLASSIFICATIONS: frozenset[str] = frozenset(_CLASSIFICATION_RANK.keys())
_STRESS_VECTORS: frozenset[str] = frozenset({"viewports", "dirty_data", "chaos"})

_BROWSER_NET_CONSOLE_RE = re.compile(
    r"^Failed to load resource:\s*(?:the server responded with a status of \d+|net::ERR_[A-Z0-9_]+)",
    re.IGNORECASE,
)
_FAVICON_PATH_RE = re.compile(r"(?:^|/)(?:favicon\.(?:ico|png|svg)|apple-touch-icon[^/]*)$", re.I)
_PC_ID_ATTR_RE = re.compile(r"""\[data-pc-id\s*=\s*['"][^'"]+['"]\]""")
_COMBINATOR_RE = re.compile(r"\s*(>>|[>+~])\s*")
_WHITESPACE_RE = re.compile(r"\s+")
_NTH_PSEUDO_RE = re.compile(r":nth-(?:last-)?(?:of-type|child)\([^)]*\)", re.IGNORECASE)
_CSS_HEX_ESCAPE_RE = re.compile(r"\\([0-9a-fA-F]{1,6})[ \t\r\n\f]?")
_CSS_IDENT_STOP_CHARS: frozenset[str] = frozenset(" \t\r\n\f>+~.#:[],()")
_PURE_DIGITS_RE = re.compile(r"^\d+$")
_PURE_UUID_OR_HEX_DASH_RE = re.compile(
    r"^(?=.*\d)[0-9a-fA-F]{6,}(?:-[0-9a-fA-F]{4,})+$"
)
_PURE_HEX_HASH_RE = re.compile(r"^(?=.*\d)[0-9a-fA-F]{6,}$")
_REACT_USE_ID_RE = re.compile(r"^:r[0-9a-zA-Z]+:$", re.IGNORECASE)
_PREFIX_UUID_OR_HEX_DASH_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9_-]*?[-_])((?=.*\d)[0-9a-fA-F]{6,}(?:-[0-9a-fA-F]{4,})+)$"
)
_PREFIX_HEX_HASH_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*?[-_])((?=.*\d)[0-9a-fA-F]{6,})$")
_PREFIX_DELIM_DIGITS_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*?[-_])\d+$")
_PREFIX_REACT_USE_ID_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*?[-_]):r[0-9a-zA-Z]+:$", re.IGNORECASE)
_PREFIX_MID_DYNAMIC_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9_-]*?[-_])(?:\d{5,}|(?=.*\d)[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4,})+)([-_][A-Za-z][A-Za-z0-9_-]*)$"
)
_PREFIX_TRAILING_LONG_DIGITS_RE = re.compile(r"^([A-Za-z][A-Za-z_-]*)\d{4,}$")

_STACK_V8_PAREN_RE = re.compile(r"^\s*at\s+(?:async\s+)?(?P<fn>.+?)\s+\((?P<loc>.+)\)\s*$")
_STACK_V8_BARE_RE = re.compile(r"^\s*at\s+(?:async\s+)?(?P<loc>.+?)\s*$")
_STACK_FF_RE = re.compile(r"^\s*(?P<fn>[^@\s]*)@(?P<loc>.+?)\s*$")
_TRAILING_LINE_COL_RE = re.compile(r":\d+(?::\d+)?$")
_EMBEDDED_URL_RE = re.compile(r"(https?://[^\s),]+|file://[^\s),]+)")
_URL_PORT_RE = re.compile(r"(https?://[^/\s:?#]+):\d+")
_URL_QUERY_RE = re.compile(r"(https?://[^\s?#]+)[?#][^\s)\"']*")
_LINE_COL_RE = re.compile(r":\d+(?::\d+)?\b")
_LINE_WORD_RE = re.compile(r"\bline\s+\d+(?:[,\s]+col(?:umn)?\s+\d+)?\b", re.IGNORECASE)
_HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]{4,}\b")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_LONG_INT_RE = re.compile(r"\b\d{5,}\b")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

_HIGHLIGHT_RED_RGB: tuple[int, int, int] = (220, 38, 38)
_CANDIDATE_FONTS: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
)


# ---------------------------------------------------------------------------
# Internal normalization & formatting helpers
# ---------------------------------------------------------------------------


def _to_detector_viewport(viewport: str) -> str:
    low = str(viewport or "desktop").strip().lower()
    if low == "desktop":
        return "desktop"
    if low in ("mobile", "se", "tablet") or "mobile" in low:
        return "mobile"
    return "desktop"


def _canonicalize_selector(raw_selector: str) -> str:
    sel = str(raw_selector or "").strip()
    if not sel:
        return ""
    stripped = _PC_ID_ATTR_RE.sub("", sel).strip()
    if stripped:
        sel = stripped
    sel = _COMBINATOR_RE.sub(r" \1 ", sel)
    return _WHITESPACE_RE.sub(" ", sel).strip()


def _normalize_error_signature(raw: str) -> str:
    """Strip volatile line/col numbers, ports, memory addresses, UUIDs, and stack tails."""
    text = str(raw or "").strip()
    if not text:
        return ""
    first_line = text.splitlines()[0].strip()
    s = _URL_QUERY_RE.sub(r"\1", first_line)
    s = _URL_PORT_RE.sub(r"\1", s)
    s = _UUID_RE.sub("<uuid>", s)
    s = _HEX_ADDR_RE.sub("<hex>", s)
    s = _LINE_WORD_RE.sub("<loc>", s)
    s = _LINE_COL_RE.sub(":<n>", s)
    s = _LONG_INT_RE.sub("<num>", s)
    s = _WHITESPACE_RE.sub(" ", s).strip().lower()
    return s[:220]


def _is_favicon_url(url: str) -> bool:
    if not url:
        return False
    try:
        path = urlparse(url).path or ""
    except Exception:
        path = url
    return bool(_FAVICON_PATH_RE.search(path))


def _is_benign_favicon_console_error(text: str, loc_url: str = "") -> bool:
    low = text.lower()
    if _is_favicon_url(loc_url) and (
        "404" in low or "failed to load resource" in low or "err_aborted" in low
    ):
        return True
    if "favicon.ico" in low and ("404" in low or "failed to load resource" in low):
        return True
    return False


def _is_browser_network_console_noise(text: str) -> bool:
    return bool(_BROWSER_NET_CONSOLE_RE.match(str(text or "").strip()))


def _is_same_origin(page_url: str, target_url: str) -> bool:
    try:
        p = urlparse(page_url)
        t = urlparse(target_url)
        if not p.scheme or not p.netloc or not t.scheme or not t.netloc:
            return False
        return (p.scheme.lower(), p.netloc.lower()) == (t.scheme.lower(), t.netloc.lower())
    except Exception:
        return False


def _unescape_css_ident(raw: str) -> str:
    """Decode CSS backslash escapes (including hex escapes like `\\35 `) inside an identifier."""
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            m = _CSS_HEX_ESCAPE_RE.match(raw, i)
            if m:
                try:
                    cp = int(m.group(1), 16)
                    out.append(chr(cp) if 0 < cp <= 0x10FFFF else "")
                except ValueError:
                    out.append(m.group(1))
                i = m.end()
                continue
            out.append(raw[i + 1])
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _classify_dynamic_id(id_val: str) -> tuple[str, str | None, str | None]:
    """Classify an unescaped DOM id as ``pure_dynamic``, ``prefixed_dynamic``, or ``static``."""
    val = id_val.strip()
    if not val:
        return ("static", None, None)
    if (
        _PURE_DIGITS_RE.match(val)
        or _PURE_UUID_OR_HEX_DASH_RE.match(val)
        or _PURE_HEX_HASH_RE.match(val)
        or _REACT_USE_ID_RE.match(val)
    ):
        return ("pure_dynamic", None, None)

    for rx in (
        _PREFIX_UUID_OR_HEX_DASH_RE,
        _PREFIX_HEX_HASH_RE,
        _PREFIX_DELIM_DIGITS_RE,
        _PREFIX_REACT_USE_ID_RE,
        _PREFIX_TRAILING_LONG_DIGITS_RE,
    ):
        m = rx.match(val)
        if m:
            return ("prefixed_dynamic", m.group(1), None)

    m_mid = _PREFIX_MID_DYNAMIC_RE.match(val)
    if m_mid:
        return ("prefixed_dynamic", m_mid.group(1), m_mid.group(2))

    return ("static", None, None)


def _split_top_level_selector_list(sel: str) -> list[str]:
    """Split a CSS selector list on top-level commas, respecting quotes/brackets/parens/escapes."""
    parts: list[str] = []
    buf: list[str] = []
    bracket_depth = 0
    paren_depth = 0
    quote: str | None = None
    i = 0
    n = len(sel)
    while i < n:
        ch = sel[i]
        if ch == "\\" and i + 1 < n:
            m = _CSS_HEX_ESCAPE_RE.match(sel, i)
            if m:
                buf.append(m.group(0))
                i = m.end()
            else:
                buf.append(sel[i : i + 2])
                i += 2
            continue
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif ch == "," and bracket_depth == 0 and paren_depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_selector_tokens(sel: str) -> list[tuple[str, str]]:
    """Split one complex selector into ``('seg', text)`` and ``('comb', op)`` tokens."""
    tokens: list[tuple[str, str]] = []
    buf: list[str] = []
    bracket_depth = 0
    paren_depth = 0
    quote: str | None = None
    i = 0
    n = len(sel)

    def _flush_seg() -> None:
        if buf:
            text = "".join(buf).strip()
            if text:
                tokens.append(("seg", text))
            buf.clear()

    while i < n:
        ch = sel[i]
        if ch == "\\" and i + 1 < n:
            m = _CSS_HEX_ESCAPE_RE.match(sel, i)
            if m:
                buf.append(m.group(0))
                i = m.end()
            else:
                buf.append(sel[i : i + 2])
                i += 2
            continue
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "[":
            bracket_depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
            buf.append(ch)
            i += 1
            continue
        if ch == "(":
            paren_depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch == ")" and paren_depth > 0:
            paren_depth -= 1
            buf.append(ch)
            i += 1
            continue

        if bracket_depth == 0 and paren_depth == 0:
            if ch in (">", "+", "~"):
                _flush_seg()
                op = ">>" if ch == ">" and i + 1 < n and sel[i + 1] == ">" else ch
                i += len(op)
                while i < n and sel[i].isspace():
                    i += 1
                if tokens and tokens[-1][0] == "comb":
                    tokens[-1] = ("comb", op)
                elif tokens:
                    tokens.append(("comb", op))
                continue
            if ch.isspace():
                _flush_seg()
                while i < n and sel[i].isspace():
                    i += 1
                if i < n and sel[i] not in (">", "+", "~"):
                    if tokens and tokens[-1][0] == "seg":
                        tokens.append(("comb", " "))
                continue

        buf.append(ch)
        i += 1

    _flush_seg()
    if tokens and tokens[-1][0] == "comb":
        tokens.pop()
    return tokens


def _normalize_selector_segment(seg: str) -> tuple[str, bool]:
    """Normalize one compound CSS segment; returns ``(normalized_seg, had_pure_dynamic_id)``."""
    cleaned = _PC_ID_ATTR_RE.sub("", seg)
    cleaned = _NTH_PSEUDO_RE.sub("", cleaned).strip()
    if not cleaned:
        return ("", False)

    out: list[str] = []
    had_pure_dynamic = False
    bracket_depth = 0
    paren_depth = 0
    quote: str | None = None
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if ch == "\\" and i + 1 < n:
            m = _CSS_HEX_ESCAPE_RE.match(cleaned, i)
            if m:
                out.append(m.group(0))
                i = m.end()
            else:
                out.append(cleaned[i : i + 2])
                i += 2
            continue
        if quote is not None:
            out.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "[":
            bracket_depth += 1
            out.append(ch)
            i += 1
            continue
        if ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
            out.append(ch)
            i += 1
            continue
        if ch == "(":
            paren_depth += 1
            out.append(ch)
            i += 1
            continue
        if ch == ")" and paren_depth > 0:
            paren_depth -= 1
            out.append(ch)
            i += 1
            continue

        if ch == "#" and bracket_depth == 0 and paren_depth == 0:
            start = i
            j = i + 1
            while j < n:
                cj = cleaned[j]
                if cj == "\\" and j + 1 < n:
                    m = _CSS_HEX_ESCAPE_RE.match(cleaned, j)
                    if m:
                        j = m.end()
                    else:
                        j += 2
                    continue
                if cj in _CSS_IDENT_STOP_CHARS:
                    break
                j += 1
            raw_ident = cleaned[start + 1 : j]
            unescaped = _unescape_css_ident(raw_ident)
            kind, prefix, suffix = _classify_dynamic_id(unescaped)
            if kind == "pure_dynamic":
                had_pure_dynamic = True
            elif kind == "prefixed_dynamic" and prefix:
                esc_prefix = prefix.replace("\\", "\\\\").replace('"', '\\"')
                prior = "".join(out)
                lead = "*" if not prior else ""
                attr = f'{lead}[id^="{esc_prefix}"]'
                if suffix:
                    esc_suffix = suffix.replace("\\", "\\\\").replace('"', '\\"')
                    attr += f'[id$="{esc_suffix}"]'
                out.append(attr)
            else:
                out.append(cleaned[start:j])
            i = j
            continue

        out.append(ch)
        i += 1

    return ("".join(out).strip(), had_pure_dynamic)


def _normalize_single_complex_selector(sel: str) -> str:
    tokens = _parse_selector_tokens(sel)
    if not tokens:
        return ""

    rebuilt: list[tuple[str, str, bool]] = []
    any_pure_dynamic = False
    for kind, text in tokens:
        if kind == "comb":
            rebuilt.append(("comb", text, False))
        else:
            norm_seg, had_pure = _normalize_selector_segment(text)
            if had_pure:
                any_pure_dynamic = True
            rebuilt.append(("seg", norm_seg, had_pure))

    # Drop leading bare dynamic-ID anchors (e.g., `#\35 0903220 > td > span.rank` -> `td > span.rank`).
    while rebuilt and rebuilt[0][0] == "seg" and rebuilt[0][1] == "" and rebuilt[0][2]:
        rebuilt.pop(0)
        if rebuilt and rebuilt[0][0] == "comb":
            rebuilt.pop(0)

    if not rebuilt:
        return "*[id]" if any_pure_dynamic else ""

    parts: list[str] = []
    for kind, text, _had_pure in rebuilt:
        if kind == "comb":
            parts.append(" " if text == " " else f" {text} ")
        else:
            parts.append(text if text else "*")
    return _WHITESPACE_RE.sub(" ", "".join(parts)).strip()


def normalize_component_group(selector: str) -> str:
    """Normalize a concrete CSS selector into a stable component-family group selector.

    Strips dynamic numeric/UUID/hex/React IDs and positional `:nth-of-type` / `:nth-child`
    indices so repeated rows/cards collapse into one root-cause component family.
    """
    raw = str(selector or "").strip()
    if not raw:
        return ""
    stripped = _PC_ID_ATTR_RE.sub("", raw).strip()
    if stripped:
        raw = stripped
    complex_selectors = _split_top_level_selector_list(raw)
    if not complex_selectors:
        return ""
    normalized = [
        norm for part in complex_selectors if (norm := _normalize_single_complex_selector(part))
    ]
    return ", ".join(dict.fromkeys(normalized))


def _normalize_stack_location(raw_loc: str) -> str:
    loc = str(raw_loc or "").strip()
    if not loc:
        return ""
    # Unwrap nested `eval at foo (http://...:10:5), <anonymous>:1:1` to the inner script URL.
    if "eval at " in loc:
        m_url = _EMBEDDED_URL_RE.search(loc)
        if m_url:
            loc = m_url.group(1)
    loc = _TRAILING_LINE_COL_RE.sub("", loc).strip()
    low = loc.lower()
    if low in ("<anonymous>", "anonymous", "native", "[native code]"):
        return "<anonymous>"
    if low.startswith(("http://", "https://")):
        try:
            parsed = urlparse(loc)
            path = (parsed.path or "/").strip()
            return path.lower()
        except Exception:
            return loc.lower()
    if low.startswith("file://"):
        try:
            parsed = urlparse(loc)
            name = Path(parsed.path).name
            return (name or parsed.path).lower()
        except Exception:
            return loc.lower()
    # Strip query/fragment on relative paths
    loc = loc.split("?", 1)[0].split("#", 1)[0].strip()
    return loc.lower()


def _normalize_stack_function(raw_fn: str) -> str:
    fn = str(raw_fn or "").strip()
    if not fn:
        return ""
    fn = re.sub(r"^(?:async|new)\s+", "", fn).strip()
    fn = _WHITESPACE_RE.sub(" ", fn).lower()
    if fn in ("<anonymous>", "anonymous", "eval"):
        return ""
    return fn[:80]


def _extract_primary_stack_frame(raw: str) -> str:
    """Extract normalized first meaningful ``function@script_path`` from a JS stack trace."""
    text = str(raw or "").strip()
    if not text:
        return ""
    lines = text.splitlines()
    if len(lines) < 2:
        return ""

    parsed_frames: list[tuple[str, str]] = []
    for line in lines[1:]:
        s = line.strip()
        if not s:
            continue
        fn_raw = ""
        loc_raw = ""
        m = _STACK_V8_PAREN_RE.match(line)
        if m:
            fn_raw = m.group("fn")
            loc_raw = m.group("loc")
        else:
            m_ff = _STACK_FF_RE.match(line)
            if m_ff and (
                "://" in m_ff.group("loc")
                or ":" in m_ff.group("loc")
                or m_ff.group("loc").endswith(".js")
            ):
                fn_raw = m_ff.group("fn")
                loc_raw = m_ff.group("loc")
            else:
                m_bare = _STACK_V8_BARE_RE.match(line)
                if m_bare:
                    loc_raw = m_bare.group("loc")
                else:
                    continue
        norm_fn = _normalize_stack_function(fn_raw)
        norm_loc = _normalize_stack_location(loc_raw)
        if norm_fn or norm_loc:
            parsed_frames.append((norm_fn, norm_loc))

    if not parsed_frames:
        return ""

    # Prefer the first frame pointing to a concrete script path (skips builtin Array.map (<anonymous>)).
    chosen_fn = ""
    chosen_loc = ""
    for fn, loc in parsed_frames:
        if loc and loc != "<anonymous>":
            chosen_fn, chosen_loc = fn, loc
            break
    if not chosen_loc:
        for fn, loc in parsed_frames:
            if fn:
                chosen_fn, chosen_loc = fn, loc
                break
    if not chosen_fn and not chosen_loc:
        return ""
    if chosen_fn and chosen_loc:
        return f"{chosen_fn}@{chosen_loc}"
    return chosen_loc or chosen_fn


def classify_finding_vector(
    vector: str,
    classification: FindingClassification | None = None,
) -> FindingClassification:
    """Resolve honest 4-way finding classification from vector or explicit override."""
    if classification is not None:
        norm = str(classification).strip().lower()
        if norm not in _VALID_CLASSIFICATIONS:
            raise ValueError(
                f"Unsupported finding classification {classification!r}; "
                f"expected one of {sorted(_VALID_CLASSIFICATIONS)}"
            )
        return norm  # type: ignore[return-value]
    vec = str(vector or "").strip().lower()
    if vec in _STRESS_VECTORS:
        return "stress_induced"
    return "newly_discovered_state"


def _merge_sample_selectors(
    *groups: Sequence[str],
    limit: int = MAX_SAMPLE_SELECTORS,
) -> tuple[str, ...]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for raw_sel in group:
            sel = str(raw_sel or "").strip()
            if sel and sel not in seen:
                seen.add(sel)
                merged.append(sel)
                if len(merged) >= limit:
                    return tuple(merged)
    return tuple(merged)


def _format_page_error(err: Any) -> str:
    name = str(getattr(err, "name", "") or "").strip()
    message = str(getattr(err, "message", "") or str(err) or "").strip()
    stack = str(getattr(err, "stack", "") or "").strip()
    if stack:
        stack_lines = [line.rstrip() for line in stack.splitlines() if line.strip()]
        if stack_lines:
            first = stack_lines[0].strip()
            if name and not first.startswith(f"{name}:") and name not in first:
                stack_lines[0] = f"{name}: {first}"
            if message and message.splitlines()[0].strip() not in stack_lines[0]:
                header = (
                    f"{name}: {message}"
                    if name and not message.startswith(f"{name}:")
                    else message
                )
                return "\n".join([header, *stack_lines])
            return "\n".join(stack_lines)
    if not message:
        return name or "Uncaught page error"
    first_line = message.splitlines()[0].strip()
    if name and not first_line.startswith(f"{name}:") and name not in first_line:
        return f"{name}: {message}"
    return message


def _normalize_severity(raw: Any, default: Severity = "major") -> Severity:
    val = str(raw or "").strip().lower()
    if val in _VALID_SEVERITIES:
        return val  # type: ignore[return-value]
    return default


def _normalize_bbox_1000(raw: Any) -> list[int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x1 = int(round(float(raw[0])))
        y1 = int(round(float(raw[1])))
        x2 = int(round(float(raw[2])))
        y2 = int(round(float(raw[3])))
    except (TypeError, ValueError):
        return None
    x1 = max(0, min(999, x1))
    y1 = max(0, min(999, y1))
    x2 = max(x1 + 1, min(1000, x2))
    y2 = max(y1 + 1, min(1000, y2))
    return [x1, y1, x2, y2]


def _extract_selector_from_probe(probe: dict[str, Any], *keys: str) -> str:
    for k in keys:
        val = probe.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list) and val:
            first = str(val[0]).strip()
            if first:
                return first
    return ""


# ---------------------------------------------------------------------------
# 1. Fingerprinting, Finding IDs & Deduplicating Registry
# ---------------------------------------------------------------------------


def make_exploit_fingerprint(
    category: str,
    selector: str,
    error_signature: str,
    viewport: str,
    visual_category: str = "",
) -> str:
    """Compute a stable 40-char SHA-1 fingerprint stripping volatile line/col & address noise.

    - ``visual_regression`` and ``broken_asset_404`` group by normalized ``component_group``
      so repeated dynamic rows/cards collapse into a single root-cause finding.
    - ``uncaught_js_exception`` preserves the normalized error message plus the first
      meaningful script filename/function (without volatile line:col or localhost ports) so
      identical crashes deduplicate while distinct components stay separate.
    """
    cat = str(category or "").strip().lower()
    vis = str(visual_category or "").strip().lower()
    vp = str(viewport or "desktop").strip().lower()

    if cat == "visual_regression":
        comp_group = normalize_component_group(selector)
        effective_vis = vis or _normalize_error_signature(error_signature)
        canonical = f"{cat}|{effective_vis}|{vp}|{comp_group}"
        return hashlib.sha1(canonical.encode("utf-8")).hexdigest()

    if cat == "broken_asset_404":
        comp_group = normalize_component_group(selector)
        if comp_group:
            canonical = f"{cat}|{vis}|{vp}|{comp_group}"
        else:
            canonical = f"{cat}|{vis}|{vp}||{_normalize_error_signature(error_signature)}"
        return hashlib.sha1(canonical.encode("utf-8")).hexdigest()

    if cat == "uncaught_js_exception":
        norm_msg = _normalize_error_signature(error_signature)
        frame_sig = _extract_primary_stack_frame(error_signature)
        norm_sig = f"{norm_msg}|frame={frame_sig}" if frame_sig else norm_msg
        canonical = f"{cat}|{vis}|{vp}||{norm_sig}"
        return hashlib.sha1(canonical.encode("utf-8")).hexdigest()

    norm_sel = "" if cat == "console_error" else _canonicalize_selector(selector)
    norm_sig = _normalize_error_signature(error_signature)
    canonical = f"{cat}|{vis}|{vp}|{norm_sel}|{norm_sig}"
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def make_finding_id(category: str, fingerprint: str) -> str:
    """Create a deterministic, filesystem-safe finding ID from category and fingerprint."""
    slug = _SAFE_FILENAME_RE.sub("-", str(category or "finding").strip().lower()).strip("-")
    slug = slug[:28] or "finding"
    return f"{slug}-{fingerprint[:10]}"


class ExploitRegistry:
    """Deduplicating store for exploit findings keeping synchronized shortest traces & groups."""

    def __init__(self) -> None:
        self._by_fingerprint: dict[str, ExploitFinding] = {}
        self._last_trace_updated: bool = False

    def __len__(self) -> int:
        return len(self._by_fingerprint)

    def __contains__(self, fingerprint: object) -> bool:
        return isinstance(fingerprint, str) and fingerprint in self._by_fingerprint

    def __iter__(self) -> Iterator[ExploitFinding]:
        return iter(self.all_findings())

    @property
    def last_trace_updated(self) -> bool:
        """Whether the most recent ``add``/``add_with_status`` inserted or adopted a shorter trace."""
        return self._last_trace_updated

    def get(self, fingerprint: str) -> ExploitFinding | None:
        return self._by_fingerprint.get(fingerprint)

    def add_with_status(self, finding: ExploitFinding) -> tuple[ExploitFinding, bool]:
        """Insert or merge a finding by fingerprint, returning ``(stored_finding, trace_updated)``.

        ``trace_updated`` is ``True`` when the finding is brand new OR when a shorter step trace
        was adopted (in which case ``evidence``, ``url``, ``selector``, and artifact paths are
        synchronized with the new occurrence so screenshots never go stale).
        """
        fp = finding.fingerprint
        existing = self._by_fingerprint.get(fp)
        comp_group = finding.component_group or (
            normalize_component_group(finding.selector) if finding.selector else ""
        )
        incoming_samples = _merge_sample_selectors(
            finding.sample_selectors,
            (finding.selector,) if finding.selector else (),
        )

        if existing is None:
            normalized = replace(
                finding,
                component_group=comp_group,
                sample_selectors=incoming_samples,
            )
            self._by_fingerprint[fp] = normalized
            self._last_trace_updated = True
            return normalized, True

        new_count = existing.occurrence_count + max(1, int(finding.occurrence_count))
        merged_group = existing.component_group or comp_group
        merged_samples = _merge_sample_selectors(
            existing.sample_selectors,
            (existing.selector,) if existing.selector else (),
            incoming_samples,
        )

        best_severity: Severity = (
            finding.severity
            if _SEVERITY_RANK.get(finding.severity, 9) < _SEVERITY_RANK.get(existing.severity, 9)
            else existing.severity
        )
        best_evidence_level: EvidenceLevel = (
            finding.evidence_level
            if _EVIDENCE_LEVEL_RANK.get(finding.evidence_level, 0)
            > _EVIDENCE_LEVEL_RANK.get(existing.evidence_level, 0)
            else existing.evidence_level
        )
        best_classification: FindingClassification = (
            finding.classification
            if _CLASSIFICATION_RANK.get(finding.classification, 0)
            > _CLASSIFICATION_RANK.get(existing.classification, 0)
            else existing.classification
        )

        adopted_shorter_trace = bool(
            finding.steps and (not existing.steps or len(finding.steps) < len(existing.steps))
        )

        if adopted_shorter_trace:
            updated = replace(
                existing,
                severity=best_severity,
                title=finding.title or existing.title,
                summary=finding.summary or existing.summary,
                vector=finding.vector or existing.vector,
                url=finding.url or existing.url,
                selector=finding.selector or existing.selector,
                evidence=dict(finding.evidence),
                steps=finding.steps,
                minimal_steps=finding.minimal_steps,
                chaos_profile=finding.chaos_profile,
                screenshot_path=finding.screenshot_path,
                repro_py_path=finding.repro_py_path,
                repro_ts_path=finding.repro_ts_path,
                source_locations=(
                    finding.source_locations
                    if finding.source_locations
                    else (
                        existing.source_locations
                        if finding.selector == existing.selector
                        else []
                    )
                ),
                occurrence_count=new_count,
                evidence_level=best_evidence_level,
                classification=best_classification,
                component_group=merged_group,
                sample_selectors=merged_samples,
            )
            self._by_fingerprint[fp] = updated
            self._last_trace_updated = True
            return updated, True

        best_minimal = existing.minimal_steps
        if finding.minimal_steps and (
            not existing.minimal_steps or len(finding.minimal_steps) < len(existing.minimal_steps)
        ):
            best_minimal = finding.minimal_steps

        merged_evidence = dict(existing.evidence)
        if (
            "bbox_1000" not in merged_evidence
            and "bbox_1000" in finding.evidence
            and finding.selector == existing.selector
        ):
            merged_evidence["bbox_1000"] = finding.evidence["bbox_1000"]

        updated = replace(
            existing,
            severity=best_severity,
            minimal_steps=best_minimal,
            evidence=merged_evidence,
            screenshot_path=existing.screenshot_path or finding.screenshot_path,
            repro_py_path=existing.repro_py_path or finding.repro_py_path,
            repro_ts_path=existing.repro_ts_path or finding.repro_ts_path,
            source_locations=existing.source_locations or finding.source_locations,
            occurrence_count=new_count,
            evidence_level=best_evidence_level,
            classification=best_classification,
            component_group=merged_group,
            sample_selectors=merged_samples,
        )
        self._by_fingerprint[fp] = updated
        self._last_trace_updated = False
        return updated, False

    def add(self, finding: ExploitFinding) -> ExploitFinding:
        """Insert or merge a finding by fingerprint, incrementing count & keeping shortest steps."""
        stored, _ = self.add_with_status(finding)
        return stored

    def add_many(self, findings: Sequence[ExploitFinding]) -> list[ExploitFinding]:
        return [self.add(item) for item in findings]

    def update_artifacts(
        self,
        fingerprint: str,
        *,
        screenshot_path: str | None = None,
        repro_py_path: str | None = None,
        repro_ts_path: str | None = None,
    ) -> ExploitFinding | None:
        existing = self._by_fingerprint.get(fingerprint)
        if existing is None:
            return None
        updated = replace(
            existing,
            screenshot_path=screenshot_path if screenshot_path is not None else existing.screenshot_path,
            repro_py_path=repro_py_path if repro_py_path is not None else existing.repro_py_path,
            repro_ts_path=repro_ts_path if repro_ts_path is not None else existing.repro_ts_path,
        )
        self._by_fingerprint[fingerprint] = updated
        return updated

    def all_findings(self) -> tuple[ExploitFinding, ...]:
        items = list(self._by_fingerprint.values())
        items.sort(
            key=lambda f: (
                _SEVERITY_RANK.get(f.severity, 9),
                f.category,
                f.visual_category,
                f.viewport,
                f.finding_id,
            )
        )
        return tuple(items)

    def counts_by_severity(self) -> dict[str, int]:
        counts = {"critical": 0, "major": 0, "minor": 0}
        for f in self._by_fingerprint.values():
            if f.severity in counts:
                counts[f.severity] += 1
        return counts


# ---------------------------------------------------------------------------
# 2. Per-Action Playwright Page Telemetry Recorder
# ---------------------------------------------------------------------------


@dataclass
class ActionTelemetry:
    """Snapshot of browser runtime events collected during an action window."""

    page_errors: list[str] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    http_5xx: list[dict[str, Any]] = field(default_factory=list)
    network_failures: list[dict[str, Any]] = field(default_factory=list)
    requests_started: int = 0
    dialogs_seen: int = 0
    popups_seen: int = 0
    console_error_entries: list[dict[str, Any]] = field(default_factory=list)
    injected_chaos_urls: list[str] = field(default_factory=list)
    safe_mode_blocked_urls: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_errors": list(self.page_errors),
            "console_errors": list(self.console_errors),
            "http_5xx": [dict(x) for x in self.http_5xx],
            "network_failures": [dict(x) for x in self.network_failures],
            "requests_started": int(self.requests_started),
            "dialogs_seen": int(self.dialogs_seen),
            "popups_seen": int(self.popups_seen),
            "console_error_entries": [dict(x) for x in self.console_error_entries],
            "injected_chaos_urls": list(self.injected_chaos_urls),
            "safe_mode_blocked_urls": list(self.safe_mode_blocked_urls),
        }

    @classmethod
    def from_raw(cls, raw: ActionTelemetry | dict[str, Any] | None) -> ActionTelemetry:
        if raw is None:
            return cls()
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise TypeError(f"Expected ActionTelemetry, dict, or None; got {type(raw).__name__}")
        console_errs = [str(x) for x in (raw.get("console_errors") or [])]
        raw_entries = raw.get("console_error_entries")
        if isinstance(raw_entries, list):
            entries = [dict(x) for x in raw_entries if isinstance(x, dict)]
        else:
            entries = [
                {
                    "text": text,
                    "url": "",
                    "is_browser_network_error": _is_browser_network_console_noise(text),
                }
                for text in console_errs
            ]
        return cls(
            page_errors=[str(x) for x in (raw.get("page_errors") or [])],
            console_errors=console_errs,
            http_5xx=[dict(x) for x in (raw.get("http_5xx") or []) if isinstance(x, dict)],
            network_failures=[
                dict(x) for x in (raw.get("network_failures") or []) if isinstance(x, dict)
            ],
            requests_started=int(raw.get("requests_started", 0) or 0),
            dialogs_seen=int(raw.get("dialogs_seen", 0) or 0),
            popups_seen=int(raw.get("popups_seen", 0) or 0),
            console_error_entries=entries,
            injected_chaos_urls=[str(x) for x in (raw.get("injected_chaos_urls") or [])],
            safe_mode_blocked_urls=[str(x) for x in (raw.get("safe_mode_blocked_urls") or [])],
        )


class PageTelemetryRecorder:
    """Attaches cleanly to a Playwright Page to capture per-action errors & network activity."""

    def __init__(
        self,
        page: Page,
        *,
        strict_console: bool = False,
        chaos_header: str = CHAOS_HEADER_NAME,
        safe_mode_blocked_header: str = SAFE_MODE_BLOCKED_HEADER_NAME,
    ) -> None:
        self._page = page
        self._strict_console = bool(strict_console)
        self._chaos_header = str(chaos_header or CHAOS_HEADER_NAME).strip().lower()
        self._safe_mode_blocked_header = (
            str(safe_mode_blocked_header or SAFE_MODE_BLOCKED_HEADER_NAME).strip().lower()
        )
        self._running = False

        self._page_errors: list[str] = []
        self._console_errors: list[str] = []
        self._console_error_entries: list[dict[str, Any]] = []
        self._http_5xx: list[dict[str, Any]] = []
        self._network_failures: list[dict[str, Any]] = []
        self._injected_chaos_urls: set[str] = set()
        self._safe_mode_blocked_urls: set[str] = set()
        self._requests_started = 0
        self._dialogs_seen = 0
        self._popups_seen = 0

        self._listeners: list[tuple[str, Any]] = [
            ("pageerror", self._on_pageerror),
            ("console", self._on_console),
            ("request", self._on_request),
            ("response", self._on_response),
            ("requestfailed", self._on_requestfailed),
            ("dialog", self._on_dialog),
            ("popup", self._on_popup),
        ]

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> PageTelemetryRecorder:
        if self._running:
            return self
        for event_name, handler in self._listeners:
            self._page.on(event_name, handler)
        self._running = True
        return self

    def stop(self) -> None:
        if not self._running:
            return
        for event_name, handler in self._listeners:
            try:
                self._page.remove_listener(event_name, handler)
            except Exception:
                pass
        self._running = False

    def __enter__(self) -> PageTelemetryRecorder:
        return self.start()

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()

    def clear(self) -> None:
        self._page_errors.clear()
        self._console_errors.clear()
        self._console_error_entries.clear()
        self._http_5xx.clear()
        self._network_failures.clear()
        self._injected_chaos_urls.clear()
        self._safe_mode_blocked_urls.clear()
        self._requests_started = 0
        self._dialogs_seen = 0
        self._popups_seen = 0

    def peek(self) -> ActionTelemetry:
        return ActionTelemetry(
            page_errors=list(self._page_errors),
            console_errors=list(self._console_errors),
            http_5xx=[dict(x) for x in self._http_5xx],
            network_failures=[dict(x) for x in self._network_failures],
            requests_started=self._requests_started,
            dialogs_seen=self._dialogs_seen,
            popups_seen=self._popups_seen,
            console_error_entries=[dict(x) for x in self._console_error_entries],
            injected_chaos_urls=sorted(self._injected_chaos_urls),
            safe_mode_blocked_urls=sorted(self._safe_mode_blocked_urls),
        )

    def drain(self) -> ActionTelemetry:
        snap = self.peek()
        self.clear()
        return snap

    def _on_pageerror(self, err: Any) -> None:
        try:
            msg = _format_page_error(err)
            if msg:
                self._page_errors.append(msg)
        except Exception:
            pass

    def _on_console(self, msg: Any) -> None:
        try:
            msg_type = str(getattr(msg, "type", "") or "").lower()
            if msg_type != "error":
                return
            text = str(getattr(msg, "text", "") or "").strip()
            if not text:
                return
            loc = getattr(msg, "location", None) or {}
            loc_url = str(loc.get("url", "") or "") if isinstance(loc, dict) else ""
            is_browser_net = _is_browser_network_console_noise(text)
            if is_browser_net and loc_url and loc_url in self._safe_mode_blocked_urls:
                return
            if not self._strict_console and _is_benign_favicon_console_error(text, loc_url):
                return
            self._console_errors.append(text)
            self._console_error_entries.append(
                {
                    "text": text,
                    "url": loc_url,
                    "line": loc.get("lineNumber") if isinstance(loc, dict) else None,
                    "column": loc.get("columnNumber") if isinstance(loc, dict) else None,
                    "is_browser_network_error": is_browser_net,
                }
            )
        except Exception:
            pass

    def _on_request(self, req: Any) -> None:
        try:
            url = str(getattr(req, "url", "") or "")
            if not url or _is_favicon_url(url) or url.startswith(("data:", "blob:", "about:")):
                return
            self._requests_started += 1
        except Exception:
            pass

    def _scrub_safe_mode_blocked_url(self, blocked_url: str) -> None:
        if not blocked_url:
            return
        if self._console_error_entries:
            kept_entries: list[dict[str, Any]] = []
            kept_texts: list[str] = []
            for entry in self._console_error_entries:
                if entry.get("is_browser_network_error") and entry.get("url") == blocked_url:
                    continue
                kept_entries.append(entry)
                kept_texts.append(str(entry.get("text") or ""))
            self._console_error_entries = kept_entries
            self._console_errors = kept_texts
        if self._network_failures:
            self._network_failures = [
                nf for nf in self._network_failures if nf.get("url") != blocked_url
            ]

    def _on_response(self, resp: Any) -> None:
        try:
            status = int(getattr(resp, "status", 0) or 0)
            url = str(getattr(resp, "url", "") or "")
            raw_headers = getattr(resp, "headers", None) or {}
            headers = (
                {str(k).lower(): str(v) for k, v in raw_headers.items()}
                if isinstance(raw_headers, dict)
                else {}
            )
            is_safe_mode_blocked = headers.get(
                self._safe_mode_blocked_header, ""
            ).strip().lower() in ("1", "true", "yes")
            if is_safe_mode_blocked:
                if url:
                    self._safe_mode_blocked_urls.add(url)
                    self._scrub_safe_mode_blocked_url(url)
                return
            is_chaos = headers.get(self._chaos_header, "").strip().lower() in ("1", "true", "yes")
            if is_chaos and url:
                self._injected_chaos_urls.add(url)
            if status >= 500:
                req = getattr(resp, "request", None)
                method = str(getattr(req, "method", "GET") or "GET") if req else "GET"
                rtype = str(getattr(req, "resource_type", "") or "") if req else ""
                self._http_5xx.append(
                    {
                        "url": url,
                        "status": status,
                        "status_text": str(getattr(resp, "status_text", "") or ""),
                        "method": method,
                        "resource_type": rtype,
                        "injected_chaos": is_chaos,
                    }
                )
        except Exception:
            pass

    def _on_requestfailed(self, req: Any) -> None:
        try:
            url = str(getattr(req, "url", "") or "")
            if not url or _is_favicon_url(url) or url in self._safe_mode_blocked_urls:
                return
            failure = getattr(req, "failure", None)
            if isinstance(failure, dict):
                err_text = str(failure.get("errorText") or failure.get("error_text") or "")
            else:
                err_text = str(failure or "")
            method = str(getattr(req, "method", "GET") or "GET")
            rtype = str(getattr(req, "resource_type", "") or "")
            page_url = ""
            try:
                page_url = str(self._page.url or "")
            except Exception:
                pass
            self._network_failures.append(
                {
                    "url": url,
                    "method": method,
                    "resource_type": rtype,
                    "failure": err_text,
                    "same_origin": _is_same_origin(page_url, url),
                }
            )
        except Exception:
            pass

    def _on_dialog(self, _dialog: Any) -> None:
        self._dialogs_seen += 1

    def _on_popup(self, _popup: Any) -> None:
        self._popups_seen += 1


# ---------------------------------------------------------------------------
# 3. Deterministic DOM Probes: XSS Canary, Broken Assets & Dead Clicks
# ---------------------------------------------------------------------------

_SHARED_PROBE_DOM_JS: str = r"""
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const escCss = (s) => {
    if (typeof CSS !== "undefined" && typeof CSS.escape === "function") {
      return CSS.escape(s);
    }
    return String(s).replace(/([^\w-])/g, "\\$1");
  };
  const escAttr = (s) => String(s).replace(/\\/g, "\\\\").replace(/"/g, '\\"');
  const getEffectiveDisplay = (el) => {
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const d = window.getComputedStyle(cur).display;
      if (d === "none") return "none";
      cur = cur.parentElement;
    }
    return window.getComputedStyle(el).display || "";
  };
  const getEffectiveOpacity = (el) => {
    let op = 1.0;
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const v = parseFloat(window.getComputedStyle(cur).opacity);
      if (Number.isFinite(v)) op *= clamp(v, 0, 1);
      if (op <= 0) return 0;
      cur = cur.parentElement;
    }
    return op;
  };
  const isUniqueInRoot = (root, sel, el) => {
    try {
      const list = root.querySelectorAll(sel);
      return list.length === 1 && list[0] === el;
    } catch (_e) {
      return false;
    }
  };
  const buildSelector = (el) => {
    if (!el || el.nodeType !== 1) return "";
    if (el === document.documentElement) return "html";
    if (el === document.body) return "body";
    const root = el.getRootNode && el.getRootNode().querySelectorAll ? el.getRootNode() : document;
    if (el.id) {
      const idSel = "#" + escCss(el.id);
      if (isUniqueInRoot(root, idSel, el)) return idSel;
    }
    const tid = el.getAttribute("data-testid");
    if (tid) {
      const tidSel = `[data-testid="${escAttr(tid)}"]`;
      if (isUniqueInRoot(root, tidSel, el)) return tidSel;
    }
    const tag = el.tagName.toLowerCase();
    const parts = [];
    let cur = el;
    let depth = 0;
    while (cur && cur.nodeType === 1 && cur !== document.documentElement && depth < 10) {
      if (cur.id) {
        const anchor = "#" + escCss(cur.id);
        if (isUniqueInRoot(root, anchor, cur)) {
          parts.unshift(anchor);
          const candidate = parts.join(" > ");
          if (isUniqueInRoot(root, candidate, el)) return candidate;
          break;
        }
      }
      const cTag = cur.tagName.toLowerCase();
      if (cTag === "body") {
        parts.unshift("body");
        break;
      }
      let idx = 0;
      let total = 0;
      if (cur.parentElement) {
        for (const ch of cur.parentElement.children) {
          if (ch.tagName === cur.tagName) {
            total += 1;
            if (ch === cur) idx = total;
          }
        }
      }
      parts.unshift(total > 1 ? `${cTag}:nth-of-type(${idx})` : cTag);
      const candidate = parts.join(" > ");
      if (isUniqueInRoot(root, candidate, el)) return candidate;
      cur = cur.parentElement;
      depth += 1;
    }
    return parts.join(" > ") || tag;
  };
  const rectToBbox1000 = (rect, vw, vh) => {
    if (!rect || (rect.width < 1 && rect.height < 1)) return null;
    const x1 = clamp(Math.round((rect.left / vw) * 1000), 0, 999);
    const y1 = clamp(Math.round((rect.top / vh) * 1000), 0, 999);
    const x2 = clamp(Math.round((rect.right / vw) * 1000), x1 + 1, 1000);
    const y2 = clamp(Math.round((rect.bottom / vh) * 1000), y1 + 1, 1000);
    return [x1, y1, x2, y2];
  };
  const collectRoots = () => {
    const roots = [document];
    const seen = new Set(roots);
    const queue = [document];
    while (queue.length > 0 && roots.length < 64) {
      const cur = queue.shift();
      let els = [];
      try {
        els = Array.from(cur.querySelectorAll("*"));
      } catch (_e) {
        continue;
      }
      for (const el of els) {
        if (el.shadowRoot && !seen.has(el.shadowRoot)) {
          seen.add(el.shadowRoot);
          roots.push(el.shadowRoot);
          queue.push(el.shadowRoot);
        }
      }
    }
    return roots;
  };
"""

_DETECT_XSS_CANARY_JS: str = (
    "() => {\n"
    "  const vw = Math.max(1, window.innerWidth || document.documentElement.clientWidth || 1440);\n"
    "  const vh = Math.max(1, window.innerHeight || document.documentElement.clientHeight || 900);\n"
    + _SHARED_PROBE_DOM_JS
    + r"""
  const scriptExecuted = window.__pc_xss_fired === 1 || window.__pc_xss_fired === true;
  const elements = [];
  const roots = collectRoots();
  for (const root of roots) {
    let matches = [];
    try {
      matches = Array.from(root.querySelectorAll('[data-pc-xss-canary="1"]'));
    } catch (_e) {
      continue;
    }
    for (const el of matches) {
      const rect = el.getBoundingClientRect();
      let bbox = rectToBbox1000(rect, vw, vh);
      const parent = el.parentElement;
      if (!bbox && parent) {
        bbox = rectToBbox1000(parent.getBoundingClientRect(), vw, vh);
      }
      elements.push({
        selector: buildSelector(el),
        parent_selector: parent ? buildSelector(parent) : "",
        tag: el.tagName.toLowerCase(),
        outer_html: String(el.outerHTML || "").slice(0, 240),
        bbox_1000: bbox,
      });
    }
  }
  const primary = elements.length > 0 ? elements[0] : null;
  const primarySelector = primary ? (primary.parent_selector || primary.selector) : "";
  const primaryBbox = primary ? primary.bbox_1000 : null;
  return {
    detected: Boolean(scriptExecuted || elements.length > 0),
    script_executed: Boolean(scriptExecuted),
    canary_count: elements.length,
    canary_elements: elements,
    selector: primarySelector,
    bbox_1000: primaryBbox,
  };
}
"""
)

_DETECT_BROKEN_ASSETS_JS: str = (
    "() => {\n"
    "  const vw = Math.max(1, window.innerWidth || document.documentElement.clientWidth || 1440);\n"
    "  const vh = Math.max(1, window.innerHeight || document.documentElement.clientHeight || 900);\n"
    + _SHARED_PROBE_DOM_JS
    + r"""
  const broken = [];
  const roots = collectRoots();
  for (const root of roots) {
    let imgs = [];
    try {
      imgs = Array.from(root.querySelectorAll("img"));
    } catch (_e) {
      continue;
    }
    for (const img of imgs) {
      if (img.hasAttribute("data-pc-xss-canary") || img.closest('[data-pc-xss-canary]')) {
        continue;
      }
      const rawSrc = (img.getAttribute("src") || "").trim();
      const curSrc = (img.currentSrc || "").trim();
      const rawSrcset = (img.getAttribute("srcset") || "").trim();
      if (!rawSrc && !curSrc && !rawSrcset) continue;

      if (getEffectiveDisplay(img) === "none") continue;
      const st = window.getComputedStyle(img);
      if (st.visibility === "hidden" || st.visibility === "collapse") continue;
      if (getEffectiveOpacity(img) < 0.05) continue;

      // Only flag images that finished attempting to load and decoded with 0 natural width.
      if (!img.complete || img.naturalWidth > 0) continue;

      const rect = img.getBoundingClientRect();
      const measureRect = (rect.width >= 1 || rect.height >= 1)
        ? rect
        : (img.parentElement ? img.parentElement.getBoundingClientRect() : rect);
      const inViewport =
        measureRect.right > 0 &&
        measureRect.left < vw &&
        measureRect.bottom > 0 &&
        measureRect.top < vh;

      const loading = (img.getAttribute("loading") || img.loading || "").toLowerCase();
      if (loading === "lazy" && !inViewport) {
        continue;
      }

      const bbox = rectToBbox1000(measureRect, vw, vh) || [0, 0, 100, 100];
      broken.push({
        selector: buildSelector(img),
        src: curSrc || rawSrc || rawSrcset.slice(0, 160),
        alt: String(img.getAttribute("alt") || ""),
        loading: loading || "eager",
        in_viewport: inViewport,
        natural_width: Number(img.naturalWidth || 0),
        natural_height: Number(img.naturalHeight || 0),
        bbox_1000: bbox,
      });
    }
  }
  return broken;
}
"""
)

_CLICK_PROBE_COMMON_JS: str = (
    _SHARED_PROBE_DOM_JS
    + r"""
  const inspectClickTarget = (sel, vw, vh) => {
    let el = null;
    try {
      el = document.querySelector(sel);
    } catch (_e) {
      el = null;
    }
    if (!el) {
      return {
        exists: false,
        visible: false,
        enabled: false,
        eligible: false,
        ineligible_reason: "element_not_found",
        target_sig: "",
        control_state: null,
        bbox_1000: null,
      };
    }

    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute("role") || "").trim().toLowerCase();
    const inputType = (el.getAttribute("type") || "").trim().toLowerCase();
    const hasAriaExpanded = el.hasAttribute("aria-expanded");

    const st = window.getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    const visible =
      getEffectiveDisplay(el) !== "none" &&
      st.visibility !== "hidden" &&
      st.visibility !== "collapse" &&
      getEffectiveOpacity(el) >= 0.1 &&
      rect.width >= 1 &&
      rect.height >= 1;

    const disabled =
      Boolean(el.disabled) ||
      el.getAttribute("aria-disabled") === "true" ||
      Boolean(el.closest("fieldset[disabled]")) ||
      st.pointerEvents === "none";

    const enabled = !disabled;
    const isExcludedTag = ["input", "label", "select", "textarea", "option"].includes(tag);
    const isAllowedControl =
      !isExcludedTag &&
      (tag === "button" ||
        tag === "summary" ||
        role === "button" ||
        role === "tab" ||
        hasAriaExpanded);

    const isSubmitButton =
      tag === "button" && ((el.getAttribute("type") || "submit").trim().toLowerCase() === "submit");
    const owningForm =
      el.form || (el.getAttribute("form") ? document.getElementById(el.getAttribute("form")) : null);
    const blockedByFormValidation = Boolean(
      isSubmitButton &&
        owningForm &&
        !owningForm.noValidate &&
        !el.formNoValidate &&
        typeof owningForm.checkValidity === "function" &&
        !owningForm.checkValidity()
    );

    const ariaCurrent = (el.getAttribute("aria-current") || "").trim().toLowerCase();
    const isAriaPressedButton = (node) => {
      if (!node || node.nodeType !== 1 || !node.hasAttribute("aria-pressed")) return false;
      const nTag = (node.tagName || "").toLowerCase();
      const nRole = (node.getAttribute("role") || "").trim().toLowerCase();
      return nTag === "button" || nRole === "button";
    };
    let isGroupedPressedSelection = false;
    if (el.getAttribute("aria-pressed") === "true") {
      const groupHost = el.closest('[role="group"], [role="radiogroup"], [role="tablist"]');
      if (groupHost) {
        const groupBtns = Array.from(groupHost.querySelectorAll("[aria-pressed]")).filter(
          isAriaPressedButton
        );
        isGroupedPressedSelection = groupBtns.length >= 2 && groupBtns.some((n) => n !== el);
      } else if (el.parentElement) {
        const siblingBtns = Array.from(el.parentElement.children || []).filter(
          isAriaPressedButton
        );
        isGroupedPressedSelection = siblingBtns.length >= 2 && siblingBtns.some((n) => n !== el);
      }
    }
    const isAlreadyActiveSelection = Boolean(
      (role === "tab" && el.getAttribute("aria-selected") === "true") ||
        el.getAttribute("aria-selected") === "true" ||
        isGroupedPressedSelection ||
        (ariaCurrent && ariaCurrent !== "false") ||
        (tag === "input" && inputType === "radio" && Boolean(el.checked))
    );

    const isPristineReset = Boolean(
      tag === "button" &&
        inputType === "reset" &&
        owningForm &&
        Array.from(owningForm.elements || []).every((field) => {
          const ft = (field.type || "").toLowerCase();
          if (ft === "checkbox" || ft === "radio") return field.checked === field.defaultChecked;
          if ("defaultValue" in field) return field.value === field.defaultValue;
          return true;
        })
    );

    let eligible = true;
    let reason = "";
    if (!visible) {
      eligible = false;
      reason = "not_visible";
    } else if (!enabled) {
      eligible = false;
      reason = "disabled";
    } else if (!isAllowedControl) {
      eligible = false;
      reason = "ineligible_control";
    } else if (blockedByFormValidation) {
      eligible = false;
      reason = "blocked_by_form_validation";
    } else if (isAlreadyActiveSelection) {
      eligible = false;
      reason = "already_active_selection";
    } else if (isPristineReset) {
      eligible = false;
      reason = "pristine_reset_button";
    }

    const ariaAttrs = {};
    for (const attr of Array.from(el.attributes || [])) {
      if (attr.name.startsWith("aria-") || attr.name === "data-state" || attr.name === "open") {
        ariaAttrs[attr.name] = attr.value;
      }
    }
    const parentDetails = tag === "summary" ? el.closest("details") : null;
    const controlState = {
      tag,
      role,
      class_name: typeof el.className === "string" ? el.className : (el.getAttribute("class") || ""),
      text: (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim().slice(0, 120),
      disabled: Boolean(el.disabled),
      checked: typeof el.checked === "boolean" ? el.checked : null,
      details_open: parentDetails ? Boolean(parentDetails.open) : null,
      aria: ariaAttrs,
    };

    return {
      exists: true,
      visible,
      enabled,
      eligible,
      ineligible_reason: reason,
      target_sig: buildSelector(el),
      control_state: controlState,
      bbox_1000: rectToBbox1000(rect, vw, vh),
    };
  };

  const capturePageState = (sel) => {
    const vw = Math.max(1, window.innerWidth || document.documentElement.clientWidth || 1440);
    const vh = Math.max(1, window.innerHeight || document.documentElement.clientHeight || 900);
    const target = inspectClickTarget(sel, vw, vh);

    const active = document.activeElement;
    const activeSig =
      active && active !== document.body && active !== document.documentElement
        ? buildSelector(active)
        : "";

    let containerScrollSum = 0;
    let visibleDialogCount = 0;
    let openDetailsCount = 0;
    const formValues = [];

    const body = document.body;
    const allEls = body ? Array.from(body.querySelectorAll("*")) : [];
    for (const el of allEls) {
      if (el.scrollTop) containerScrollSum += el.scrollTop;
      if (el.scrollLeft) containerScrollSum += el.scrollLeft;
      const t = el.tagName.toLowerCase();
      if (t === "details" && el.open) openDetailsCount += 1;
      if (
        (t === "dialog" && el.open) ||
        ((el.getAttribute("role") === "dialog" || el.getAttribute("aria-modal") === "true") &&
          getEffectiveDisplay(el) !== "none" &&
          window.getComputedStyle(el).visibility !== "hidden")
      ) {
        visibleDialogCount += 1;
      }
      if (t === "input" || t === "textarea" || t === "select") {
        const type = (el.getAttribute("type") || "").toLowerCase();
        if (type === "checkbox" || type === "radio") {
          formValues.push(`${t}:${Boolean(el.checked)}`);
        } else {
          formValues.push(`${t}:${String(el.value || "").slice(0, 64)}`);
        }
      }
    }

    const bodyText = body ? (body.innerText || body.textContent || "").replace(/\s+/g, " ").trim() : "";
    const domDigest = `${allEls.length}|${openDetailsCount}|${visibleDialogCount}|${bodyText.length}|${bodyText.slice(0, 500)}|${bodyText.slice(-200)}`;
    const formValuesDigest = formValues.join("|");

    return {
      ...target,
      url: String(window.location.href || ""),
      scroll_x: Number(window.scrollX || 0),
      scroll_y: Number(window.scrollY || 0),
      container_scroll_sum: Number(containerScrollSum),
      active_sig: activeSig,
      open_dialogs_count: visibleDialogCount,
      dom_digest: domDigest,
      form_values_digest: formValuesDigest,
    };
  };
"""
)

_ARM_CLICK_PROBE_JS: str = (
    "(sel) => {\n"
    + _CLICK_PROBE_COMMON_JS
    + r"""
  try {
    if (window.__pcClickProbeObservers && Array.isArray(window.__pcClickProbeObservers)) {
      for (const obs of window.__pcClickProbeObservers) {
        try { obs.disconnect(); } catch (_e) {}
      }
    }
  } catch (_e) {}

  window.__pcClickProbeMutations = 0;
  window.__pcClickProbeObservers = [];
  const roots = collectRoots();
  for (const root of roots) {
    try {
      const targetNode = root === document ? document.documentElement : root;
      if (!targetNode) continue;
      const obs = new MutationObserver((records) => {
        window.__pcClickProbeMutations = (window.__pcClickProbeMutations || 0) + records.length;
      });
      obs.observe(targetNode, {
        subtree: true,
        childList: true,
        attributes: true,
        characterData: true,
      });
      window.__pcClickProbeObservers.push(obs);
    } catch (_e) {}
  }

  return capturePageState(sel);
}
"""
)

_READ_CLICK_PROBE_JS: str = (
    "(sel) => {\n"
    + _CLICK_PROBE_COMMON_JS
    + r"""
  const mutations = Number(window.__pcClickProbeMutations || 0);
  try {
    if (window.__pcClickProbeObservers && Array.isArray(window.__pcClickProbeObservers)) {
      for (const obs of window.__pcClickProbeObservers) {
        try { obs.disconnect(); } catch (_e) {}
      }
    }
  } catch (_e) {}
  window.__pcClickProbeObservers = [];
  window.__pcClickProbeMutations = 0;

  const state = capturePageState(sel);
  state.mutation_count = mutations;
  return state;
}
"""
)


def detect_xss_canary(page: Page) -> dict[str, Any]:
    """Deterministically prove whether adversarial HTML/XSS input reflected raw into live DOM."""
    raw = page.evaluate(_DETECT_XSS_CANARY_JS)
    if not isinstance(raw, dict):
        return {
            "detected": False,
            "script_executed": False,
            "canary_count": 0,
            "canary_elements": [],
            "selector": "",
            "bbox_1000": None,
        }
    bbox = _normalize_bbox_1000(raw.get("bbox_1000"))
    return {
        "detected": bool(raw.get("detected", False)),
        "script_executed": bool(raw.get("script_executed", False)),
        "canary_count": int(raw.get("canary_count", 0) or 0),
        "canary_elements": list(raw.get("canary_elements") or []),
        "selector": str(raw.get("selector") or ""),
        "bbox_1000": bbox,
    }


def detect_broken_assets(page: Page) -> list[dict[str, Any]]:
    """Scan live DOM for visible <img> elements with complete && naturalWidth === 0.

    Explicitly excludes offscreen `loading="lazy"` images, hidden elements, images still
    loading (`complete === false`), and injected XSS canary elements.
    """
    raw = page.evaluate(_DETECT_BROKEN_ASSETS_JS)
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        bbox = _normalize_bbox_1000(item.get("bbox_1000")) or [0, 0, 100, 100]
        out.append(
            {
                "selector": str(item.get("selector") or ""),
                "src": str(item.get("src") or ""),
                "alt": str(item.get("alt") or ""),
                "loading": str(item.get("loading") or "eager"),
                "in_viewport": bool(item.get("in_viewport", False)),
                "natural_width": int(item.get("natural_width", 0) or 0),
                "natural_height": int(item.get("natural_height", 0) or 0),
                "bbox_1000": bbox,
            }
        )
    return out


def capture_click_probe_state(page: Page, selector: str) -> dict[str, Any]:
    """Arm a DOM MutationObserver and snapshot pre-click control + page state."""
    raw = page.evaluate(_ARM_CLICK_PROBE_JS, selector)
    return dict(raw) if isinstance(raw, dict) else {"eligible": False, "ineligible_reason": "probe_error"}


def read_click_probe_state(page: Page, selector: str) -> dict[str, Any]:
    """Disconnect the DOM MutationObserver and snapshot post-click control + page state."""
    raw = page.evaluate(_READ_CLICK_PROBE_JS, selector)
    return dict(raw) if isinstance(raw, dict) else {"mutation_count": 0}


def evaluate_click_effect(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    selector: str = "",
    requests_started: int = 0,
    dialogs_seen: int = 0,
    popups_seen: int = 0,
    page_errors: int = 0,
) -> dict[str, Any]:
    """Compare pre- and post-click snapshots to determine if a control is truly dead."""
    resolved_selector = str(selector or before.get("target_sig") or "")
    bbox = _normalize_bbox_1000(before.get("bbox_1000"))

    if not before.get("eligible", False):
        return {
            "selector": resolved_selector,
            "eligible": False,
            "ineligible_reason": str(before.get("ineligible_reason") or "ineligible"),
            "is_dead_click": False,
            "verified_twice": False,
            "effects_detected": [],
            "bbox_1000": bbox,
        }

    effects: list[str] = []
    if int(after.get("mutation_count", 0) or 0) > 0 or before.get("dom_digest") != after.get("dom_digest"):
        effects.append("dom_mutation")
    if before.get("form_values_digest") != after.get("form_values_digest"):
        effects.append("form_value_change")
    if before.get("url") != after.get("url"):
        effects.append("url_change")
    if before.get("control_state") != after.get("control_state"):
        effects.append("aria_or_control_state_change")
    if (
        int(before.get("open_dialogs_count", 0) or 0) != int(after.get("open_dialogs_count", 0) or 0)
        or dialogs_seen > 0
        or popups_seen > 0
    ):
        effects.append("dialog_or_popup")

    after_active = str(after.get("active_sig") or "")
    before_active = str(before.get("active_sig") or "")
    target_sig = str(before.get("target_sig") or "")
    if after_active and after_active != before_active and after_active != target_sig:
        effects.append("focus_shift_to_target")

    if int(requests_started or 0) > 0:
        effects.append("network_request")

    dx = abs(float(after.get("scroll_x", 0.0) or 0.0) - float(before.get("scroll_x", 0.0) or 0.0))
    dy = abs(float(after.get("scroll_y", 0.0) or 0.0) - float(before.get("scroll_y", 0.0) or 0.0))
    dc = abs(
        float(after.get("container_scroll_sum", 0.0) or 0.0)
        - float(before.get("container_scroll_sum", 0.0) or 0.0)
    )
    if dx > 1.0 or dy > 1.0 or dc > 1.0:
        effects.append("scroll_delta")

    is_dead = len(effects) == 0 and int(page_errors or 0) == 0
    return {
        "selector": resolved_selector,
        "eligible": True,
        "ineligible_reason": "",
        "is_dead_click": is_dead,
        "verified_twice": False,
        "effects_detected": effects,
        "requests_started": int(requests_started or 0),
        "mutation_count": int(after.get("mutation_count", 0) or 0),
        "page_errors_during_click": int(page_errors or 0),
        "bbox_1000": bbox,
    }


def _run_single_click_attempt(
    page: Page,
    selector: str,
    *,
    telemetry: PageTelemetryRecorder | None,
    settle_ms: int,
    timeout_ms: int,
) -> dict[str, Any]:
    before = capture_click_probe_state(page, selector)
    if not before.get("eligible", False):
        read_click_probe_state(page, selector)
        return evaluate_click_effect(before, {}, selector=selector)

    temp_recorder: PageTelemetryRecorder | None = None
    active_rec = telemetry
    if active_rec is None or not active_rec.is_running:
        temp_recorder = PageTelemetryRecorder(page).start()
        active_rec = temp_recorder

    pre = active_rec.peek()
    click_failed = False
    try:
        page.locator(selector).first.click(timeout=timeout_ms)
        if settle_ms > 0:
            page.wait_for_timeout(settle_ms)
        try:
            page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        except Exception:
            pass
    except Exception:
        click_failed = True

    post = active_rec.peek()
    if temp_recorder is not None:
        temp_recorder.stop()

    after = read_click_probe_state(page, selector)
    if click_failed:
        # Click navigated away or target detached/covered; do not misclassify as dead click.
        return {
            "selector": str(selector or before.get("target_sig") or ""),
            "eligible": True,
            "ineligible_reason": "click_interrupted",
            "is_dead_click": False,
            "verified_twice": False,
            "effects_detected": ["click_interrupted"],
            "bbox_1000": _normalize_bbox_1000(before.get("bbox_1000")),
        }

    return evaluate_click_effect(
        before,
        after,
        selector=selector,
        requests_started=max(0, post.requests_started - pre.requests_started),
        dialogs_seen=max(0, post.dialogs_seen - pre.dialogs_seen),
        popups_seen=max(0, post.popups_seen - pre.popups_seen),
        page_errors=max(0, len(post.page_errors) - len(pre.page_errors)),
    )


def probe_dead_click(
    page: Page,
    selector: str,
    *,
    telemetry: PageTelemetryRecorder | None = None,
    settle_ms: int = 80,
    verify_twice: bool = True,
    timeout_ms: int = 3000,
) -> dict[str, Any]:
    """Click an eligible interactive control and verify whether it produces any observable effect.

    When the first click yields zero observable effects and `verify_twice=True`, clicks a
    second time to rule out focus-dismissal or deferred-chunk warmups before reporting a bug.
    """
    first = _run_single_click_attempt(
        page,
        selector,
        telemetry=telemetry,
        settle_ms=settle_ms,
        timeout_ms=timeout_ms,
    )
    if not first.get("is_dead_click", False) or not verify_twice:
        return first

    page.wait_for_timeout(40)
    second = _run_single_click_attempt(
        page,
        selector,
        telemetry=telemetry,
        settle_ms=settle_ms,
        timeout_ms=timeout_ms,
    )
    second["verified_twice"] = True
    second["is_dead_click"] = bool(first.get("is_dead_click") and second.get("is_dead_click"))
    if not second["is_dead_click"] and not second.get("effects_detected"):
        second["effects_detected"] = ["resolved_on_second_click"]
    return second


# ---------------------------------------------------------------------------
# 4. Keyboard A11y Probe Evaluator (Plain-Dict Contract, Zero Circular Import)
# ---------------------------------------------------------------------------


def evaluate_keyboard_a11y_probe(
    probe_result: dict[str, Any] | None,
    *,
    viewport: str = "desktop",
    url: str = "",
    vector: str = "a11y",
    steps: Sequence[ActionStep] = (),
    chaos_profile: NetworkChaosProfile | None = None,
    classification: FindingClassification | None = None,
) -> list[ExploitFinding]:
    """Convert plain-dict telemetry from `run_keyboard_a11y_probe()` into ExploitFindings."""
    if not probe_result or not isinstance(probe_result, dict):
        return []

    findings: list[ExploitFinding] = []
    step_tuple = tuple(steps)
    chaos = chaos_profile or NetworkChaosProfile()
    resolved_classification = classify_finding_vector(vector, classification=classification)

    # Check explicit focus trap signals (supports both concise & run_keyboard_a11y_probe() keys).
    focus_trap = bool(
        probe_result.get("focus_trap_detected")
        or probe_result.get("focus_trap")
        or probe_result.get("keyboard_focus_trap")
        or probe_result.get("trap_detected")
        or probe_result.get("is_trapped")
    )
    if focus_trap:
        trap_sel = _extract_selector_from_probe(
            probe_result,
            "trap_selector",
            "trap_elements",
            "active_selector",
            "selector",
            "trapped_selectors",
        )
        bbox = _normalize_bbox_1000(
            probe_result.get("trap_bbox_1000") or probe_result.get("bbox_1000")
        )
        sev = _normalize_severity(probe_result.get("trap_severity"), default="major")
        trap_reason = str(probe_result.get("trap_reason") or "").strip()
        sig = f"keyboard_focus_trap:{trap_sel or 'page'}:{trap_reason}"
        fp = make_exploit_fingerprint("keyboard_focus_trap", trap_sel, sig, viewport)
        evidence: dict[str, Any] = {
            "probe": dict(probe_result),
            "trap_selector": trap_sel,
        }
        if trap_reason:
            evidence["trap_reason"] = trap_reason
        if bbox is not None:
            evidence["bbox_1000"] = bbox
        findings.append(
            ExploitFinding(
                finding_id=make_finding_id("keyboard_focus_trap", fp),
                fingerprint=fp,
                category="keyboard_focus_trap",
                severity=sev,
                title=(
                    f"Keyboard focus trap on {trap_sel}"
                    if trap_sel
                    else "Keyboard focus trap detected"
                ),
                summary=(
                    f"Sequential Tab navigation trapped focus at {trap_sel or 'page'}"
                    + (f" ({trap_reason})" if trap_reason else "")
                    + " without allowing keyboard escape."
                ),
                vector=vector,
                viewport=viewport,
                url=url,
                selector=trap_sel,
                evidence=evidence,
                steps=step_tuple,
                chaos_profile=chaos,
                classification=resolved_classification,
                component_group=normalize_component_group(trap_sel) if trap_sel else "",
                sample_selectors=(trap_sel,) if trap_sel else (),
            )
        )

    # Check unclosable modal signals (strictly zero FP when modal closed on Escape or has close).
    open_modals_before = int(probe_result.get("open_modals_before", 0) or 0)
    modal_open = bool(
        open_modals_before > 0
        or probe_result.get("modal_open")
        or probe_result.get("has_open_modal")
        or probe_result.get("modal_detected")
    )
    escape_closed = (
        probe_result.get("modal_closed_on_escape")
        if "modal_closed_on_escape" in probe_result
        else probe_result.get("escape_closed")
    )
    close_btn_closed = (
        probe_result.get("modal_has_visible_close")
        if "modal_has_visible_close" in probe_result
        else probe_result.get("close_button_closed")
    )
    modal_still_open = probe_result.get("modal_still_open")
    if modal_still_open is None and "open_modals_after_escape" in probe_result:
        modal_still_open = int(probe_result.get("open_modals_after_escape", 0) or 0) > 0

    explicit_unclosable = bool(
        probe_result.get("modal_unclosable") or probe_result.get("unclosable_modal")
    )
    inferred_unclosable = bool(
        modal_open
        and escape_closed is False
        and close_btn_closed is not True
        and (close_btn_closed is False or modal_still_open is True)
    )
    if explicit_unclosable or inferred_unclosable:
        modal_sel = _extract_selector_from_probe(
            probe_result,
            "unclosable_modal_selectors",
            "modal_selector",
            "dialog_selector",
            "selector",
        )
        bbox = _normalize_bbox_1000(
            probe_result.get("modal_bbox_1000") or probe_result.get("bbox_1000")
        )
        sev = _normalize_severity(probe_result.get("modal_severity"), default="critical")
        sig = f"modal_unclosable:{modal_sel or 'dialog'}"
        fp = make_exploit_fingerprint("modal_unclosable", modal_sel, sig, viewport)
        evidence = {
            "probe": dict(probe_result),
            "modal_selector": modal_sel,
        }
        if bbox is not None:
            evidence["bbox_1000"] = bbox
        findings.append(
            ExploitFinding(
                finding_id=make_finding_id("modal_unclosable", fp),
                fingerprint=fp,
                category="modal_unclosable",
                severity=sev,
                title=(
                    f"Unclosable modal {modal_sel}" if modal_sel else "Unclosable modal detected"
                ),
                summary=(
                    f"Open modal {modal_sel or '(dialog)'} could not be dismissed via Escape "
                    "or keyboard close control."
                ),
                vector=vector,
                viewport=viewport,
                url=url,
                selector=modal_sel,
                evidence=evidence,
                steps=step_tuple,
                chaos_profile=chaos,
                classification=resolved_classification,
                component_group=normalize_component_group(modal_sel) if modal_sel else "",
                sample_selectors=(modal_sel,) if modal_sel else (),
            )
        )

    return findings


# ---------------------------------------------------------------------------
# 5. Differential Visual Regression Detector & Component-Family Baseline Diff
# ---------------------------------------------------------------------------


def capture_component_baseline_keys(
    baseline: BaselineSnapshot | dict[str, Any] | Sequence[Any] | None,
) -> frozenset[tuple[str, str]]:
    """Extract normalized ``(category, component_group)`` keys from a baseline snapshot.

    Enables suppressing pre-existing component-family debt (e.g., ``*[id^="score_"]``,
    ``td > span.rank``, ``span.sitebit``) across paginated navigation and responsive viewports
    even when dynamic row IDs or viewport fingerprints change.
    """
    if baseline is None:
        return frozenset()

    items: Sequence[Any]
    if isinstance(baseline, BaselineSnapshot):
        items = baseline.entries
    elif isinstance(baseline, dict):
        raw_entries = baseline.get("entries")
        if isinstance(raw_entries, list):
            items = raw_entries
        elif isinstance(baseline.get("defects"), list):
            items = baseline["defects"]
        else:
            items = ()
    else:
        items = baseline

    keys: set[tuple[str, str]] = set()
    for item in items:
        cat = ""
        sel = ""
        comp_group = ""
        if isinstance(item, BaselineEntry):
            cat = item.category.strip().lower()
            sel = item.selector
        elif isinstance(item, ExploitFinding):
            cat = (item.visual_category or item.category).strip().lower()
            comp_group = item.component_group.strip()
            sel = item.selector
        elif isinstance(item, dict):
            cat = str(item.get("visual_category") or item.get("category") or "").strip().lower()
            comp_group = str(item.get("component_group") or "").strip()
            sel = str(item.get("selector") or item.get("element_signature") or "")
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            cat = str(item[0] or "").strip().lower()
            comp_group = str(item[1] or "").strip()
        else:
            continue

        group = comp_group or normalize_component_group(sel)
        if cat and group:
            keys.add((cat, group))
    return frozenset(keys)


def filter_baseline_component_debt(
    findings: Sequence[ExploitFinding],
    desktop_baseline: (
        BaselineSnapshot | Collection[tuple[str, str]] | dict[str, Any] | Sequence[Any] | None
    ),
) -> list[ExploitFinding]:
    """Suppress visual/asset findings whose ``(category, component_group)`` already existed in baseline.

    Functional findings (JS crashes, HTTP 5xx, XSS, keyboard traps, etc.) are never suppressed.
    """
    if not findings or desktop_baseline is None:
        return list(findings)

    if isinstance(desktop_baseline, (set, frozenset)):
        baseline_keys = frozenset(
            (str(k[0]).strip().lower(), str(k[1]).strip())
            for k in desktop_baseline
            if isinstance(k, tuple) and len(k) == 2 and k[0] and k[1]
        )
    else:
        baseline_keys = capture_component_baseline_keys(desktop_baseline)

    if not baseline_keys:
        return list(findings)

    kept: list[ExploitFinding] = []
    for finding in findings:
        if finding.category == "visual_regression":
            vis_cat = (finding.visual_category or "").strip().lower()
            comp_group = finding.component_group or normalize_component_group(finding.selector)
            if vis_cat and comp_group and (vis_cat, comp_group) in baseline_keys:
                continue
        elif finding.category == "broken_asset_404":
            comp_group = finding.component_group or normalize_component_group(finding.selector)
            if comp_group and (
                ("broken_or_unmatted_image", comp_group) in baseline_keys
                or ("broken_asset_404", comp_group) in baseline_keys
            ):
                continue
        kept.append(finding)
    return kept


def capture_visual_baseline(
    page: Page,
    *,
    viewport: str = "desktop",
    url: str = "",
    extra_selectors: Sequence[str] | None = None,
) -> BaselineSnapshot:
    """Capture an initial BaselineSnapshot using the deterministic 14-class oracle."""
    det_vp = _to_detector_viewport(viewport)
    snap = detect_defects(page, viewport=det_vp, extra_selectors=extra_selectors)
    entries: list[BaselineEntry] = []
    for defect in snap.defects:
        d = {
            "category": defect.category,
            "severity": defect.severity,
            "viewport": defect.viewport,
            "selector": defect.selector,
            "element_signature": defect.element_signature,
            "bbox_1000": list(defect.bbox_1000),
            "explanation": defect.explanation,
        }
        entries.append(
            BaselineEntry(
                fingerprint=make_defect_fingerprint(d),
                category=defect.category.strip().lower(),
                severity=defect.severity.strip().lower(),
                viewport=defect.viewport.strip().lower(),
                selector=_canonicalize_selector(defect.selector or defect.element_signature),
                text_prefix="",
                bbox_1000=defect.bbox_1000,
                explanation=defect.explanation.strip(),
            )
        )
    resolved_url = url or str(getattr(page, "url", "") or "")
    return BaselineSnapshot(
        schema_version=BASELINE_SCHEMA_VERSION,
        created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        url=resolved_url,
        viewport=det_vp,
        entries=tuple(entries),
    )


def detect_differential_visual_exploits(
    page: Page,
    *,
    viewport: str = "desktop",
    baseline_snapshot: BaselineSnapshot | dict[str, Any] | Sequence[Any] | None = None,
    include_taste: bool = False,
    vector: str = "states",
    url: str = "",
    steps: Sequence[ActionStep] = (),
    chaos_profile: NetworkChaosProfile | None = None,
    extra_selectors: Sequence[str] | None = None,
    ignore_categories: Collection[str] | None = None,
    classification: FindingClassification | None = None,
    suppress_baseline_component_debt: bool = True,
) -> list[ExploitFinding]:
    """Run deterministic 14-class oracle and emit ONLY newly introduced visual regressions."""
    det_vp = _to_detector_viewport(viewport)
    snap = detect_defects(page, viewport=det_vp, extra_selectors=extra_selectors)

    # Filter out:
    # 1. Spurious broken-image detections caused by our own injected XSS canary (<img data-pc-xss-canary="1">).
    # 2. Form <input>/<textarea> horizontal scrolling on long typed strings (standard HTML input behavior).
    # 3. Intentional modal backdrops (where the occluder itself IS an open dialog/modal covering background page).
    candidate_selectors = list(
        dict.fromkeys(
            [d.selector for d in snap.defects if d.selector]
            + [
                str(d.evidence.get("occluder_selector"))
                for d in snap.defects
                if isinstance(d.evidence, dict) and d.evidence.get("occluder_selector")
            ]
        )
    )
    dom_meta: dict[str, dict[str, Any]] = {}
    if candidate_selectors:
        try:
            dom_meta = page.evaluate(
                r"""(sels) => {
                    const out = {};
                    const isIntentionalOverlayEl = (el) => {
                        if (!el) return false;
                        const role = (el.getAttribute('role') || '').toLowerCase();
                        if (
                            el.tagName === 'DIALOG'
                            || role === 'dialog'
                            || role === 'alertdialog'
                            || role === 'menu'
                            || role === 'listbox'
                            || el.getAttribute('aria-modal') === 'true'
                        ) {
                            return true;
                        }
                        if (el.matches && (
                            el.matches('[popover]:popover-open')
                            || el.matches('details[open] > ul, details[open] > ol, details[open] > div')
                        )) {
                            return true;
                        }
                        const idCls = ((el.id || '') + ' ' + (typeof el.className === 'string' ? el.className : '')).toLowerCase();
                        if (/(?:^|[\s_-])(modal|dialog-ux|backdrop-ux|modal-backdrop|drawer-backdrop|dropdown-menu|popover|collapse-inner|offcanvas|slideover|drawer|flyout)(?:$|[\s_-])/i.test(idCls)) {
                            return true;
                        }
                        if (el.classList && el.classList.contains('collapse') && el.classList.contains('show')) {
                            return true;
                        }
                        for (const ch of Array.from(el.children || [])) {
                            const cRole = (ch.getAttribute('role') || '').toLowerCase();
                            const cCls = ((ch.id || '') + ' ' + (typeof ch.className === 'string' ? ch.className : '')).toLowerCase();
                            if (cRole === 'menu' || cRole === 'listbox' || /(?:^|[\s_-])(dropdown-menu|collapse-inner|popover)(?:$|[\s_-])/i.test(cCls)) {
                                return true;
                            }
                        }
                        return false;
                    };
                    const isHeaderOrNavEl = (el) => {
                        if (!el) return false;
                        const tag = (el.tagName || '').toLowerCase();
                        const role = (el.getAttribute('role') || '').toLowerCase();
                        if (tag === 'header' || tag === 'nav' || role === 'banner' || role === 'navigation') {
                            return true;
                        }
                        const idCls = ((el.id || '') + ' ' + (typeof el.className === 'string' ? el.className : '')).toLowerCase();
                        return /(?:^|[\s_-])(topbar|navbar|header|nav)(?:$|[\s_-])/i.test(idCls);
                    };
                    for (const sel of sels) {
                        let node = null;
                        try { node = document.querySelector(sel); } catch (_) { continue; }
                        if (!node) continue;
                        out[sel] = {
                            tag: (node.tagName || '').toLowerCase(),
                            is_xss_canary: node.hasAttribute('data-pc-xss-canary')
                                || Boolean(node.querySelector && node.querySelector('[data-pc-xss-canary="1"]')),
                            is_modal_occluder: isIntentionalOverlayEl(node),
                            is_header_or_nav: isHeaderOrNavEl(node),
                        };
                    }
                    return out;
                }""",
                candidate_selectors,
            ) or {}
        except Exception:  # noqa: BLE001
            dom_meta = {}

    filtered_defects = []
    for d in snap.defects:
        meta = dom_meta.get(d.selector or "", {})
        if d.category == "broken_or_unmatted_image" and (
            XSS_CANARY_ATTR in (d.selector or "") or meta.get("is_xss_canary")
        ):
            continue
        if d.category == "text_clipping_truncation" and meta.get("tag") in ("input", "textarea"):
            continue
        if d.category == "z_index_occlusion":
            occ_sel = str((d.evidence or {}).get("occluder_selector") or d.selector or "")
            occ_meta = dom_meta.get(occ_sel, meta)
            # Only skip when an open modal/dropdown/popover itself is the occluder of
            # background page content — NEVER skip when a sticky header/topbar/nav occludes a modal!
            is_header_occluder = bool(
                occ_meta.get(
                    "is_header_or_nav",
                    any(tok in occ_sel.lower() for tok in ("topbar", "header", "nav")),
                )
            )
            if occ_meta.get("is_modal_occluder") and not is_header_occluder:
                continue
        filtered_defects.append(d)

    diff = diff_against_baseline(
        filtered_defects,
        baseline_snapshot,
        ignore_categories=ignore_categories,
        include_taste=include_taste,
    )

    resolved_url = url or str(getattr(page, "url", "") or "")
    step_tuple = tuple(steps)
    chaos = chaos_profile or NetworkChaosProfile()
    resolved_classification = classify_finding_vector(vector, classification=classification)
    grouped_registry = ExploitRegistry()

    for defect in diff.new_defects:
        vis_cat = str(defect.get("category") or "").strip().lower()
        sel = str(defect.get("selector") or defect.get("element_signature") or "").strip()
        comp_group = normalize_component_group(sel)
        sev = _normalize_severity(defect.get("severity"), default="major")
        explanation = str(defect.get("explanation") or f"New visual regression: {vis_cat}").strip()
        bbox = _normalize_bbox_1000(defect.get("bbox_1000"))

        fp = make_exploit_fingerprint(
            category="visual_regression",
            selector=sel,
            error_signature=vis_cat,
            viewport=viewport,
            visual_category=vis_cat,
        )
        evidence: dict[str, Any] = {
            "visual_category": vis_cat,
            "metric_value": defect.get("metric_value"),
            "threshold": defect.get("threshold"),
            "explanation": explanation,
            "baseline_fingerprint": defect.get("fingerprint", ""),
        }
        if bbox is not None:
            evidence["bbox_1000"] = bbox
        raw_ev = defect.get("evidence")
        if isinstance(raw_ev, dict) and raw_ev:
            evidence["detector_evidence"] = dict(raw_ev)

        display_target = comp_group or sel
        title = f"Visual regression: {vis_cat}" + (f" ({display_target})" if display_target else "")
        grouped_registry.add(
            ExploitFinding(
                finding_id=make_finding_id(f"visual-{vis_cat}", fp),
                fingerprint=fp,
                category="visual_regression",
                severity=sev,
                title=title,
                summary=explanation,
                vector=vector,
                viewport=viewport,
                url=resolved_url,
                selector=sel,
                visual_category=vis_cat,
                evidence=evidence,
                steps=step_tuple,
                chaos_profile=chaos,
                classification=resolved_classification,
                component_group=comp_group,
                sample_selectors=(sel,) if sel else (),
            )
        )

    findings = list(grouped_registry.all_findings())
    if suppress_baseline_component_debt and baseline_snapshot is not None:
        findings = filter_baseline_component_debt(findings, baseline_snapshot)
    return findings


# ---------------------------------------------------------------------------
# 6. Unified Action Exploit Evaluator
# ---------------------------------------------------------------------------


def evaluate_action_exploits(
    page: Page | None = None,
    *,
    telemetry: ActionTelemetry | dict[str, Any] | None = None,
    viewport: str = "desktop",
    url: str = "",
    vector: str = "states",
    selector: str = "",
    steps: Sequence[ActionStep] = (),
    chaos_profile: NetworkChaosProfile | None = None,
    ignore_injected_network_errors: bool | None = None,
    check_xss_canary: bool = False,
    check_broken_assets: bool = False,
    check_visual_regression: bool = False,
    baseline_snapshot: BaselineSnapshot | dict[str, Any] | Sequence[Any] | None = None,
    include_taste: bool = False,
    click_probe: dict[str, Any] | None = None,
    a11y_probe: dict[str, Any] | None = None,
    report_network_failures: bool = False,
    strict_console: bool = False,
    classification: FindingClassification | None = None,
) -> list[ExploitFinding]:
    """Evaluate telemetry and live DOM probes after an action into ExploitFindings."""
    tel = ActionTelemetry.from_raw(telemetry)
    chaos = chaos_profile or NetworkChaosProfile()
    ignore_net = (
        bool(ignore_injected_network_errors)
        if ignore_injected_network_errors is not None
        else (chaos.kind != "none")
    )
    resolved_url = url or (str(getattr(page, "url", "") or "") if page is not None else "")
    step_tuple = tuple(steps)
    resolved_classification = classify_finding_vector(vector, classification=classification)
    sel_group = normalize_component_group(selector) if selector else ""
    sel_samples = (selector,) if selector else ()
    findings: list[ExploitFinding] = []
    chaos_urls = set(tel.injected_chaos_urls)
    safe_mode_blocked_urls = set(tel.safe_mode_blocked_urls)

    # 1. Uncaught JS exceptions (always critical, NEVER suppressed by chaos mode).
    for err_msg in tel.page_errors:
        first_line = err_msg.splitlines()[0].strip() if err_msg else "Uncaught JS exception"
        fp = make_exploit_fingerprint(
            category="uncaught_js_exception",
            selector=selector,
            error_signature=err_msg,
            viewport=viewport,
        )
        findings.append(
            ExploitFinding(
                finding_id=make_finding_id("uncaught_js_exception", fp),
                fingerprint=fp,
                category="uncaught_js_exception",
                severity="critical",
                title=f"Uncaught JS exception: {first_line[:96]}",
                summary=err_msg[:400],
                vector=vector,
                viewport=viewport,
                url=resolved_url,
                selector=selector,
                evidence={"error": err_msg},
                steps=step_tuple,
                chaos_profile=chaos,
                classification=resolved_classification,
                component_group=sel_group,
                sample_selectors=sel_samples,
            )
        )

    # 2. Live HTTP >= 500 server crashes (excluding intentionally injected chaos 500s).
    reported_5xx_urls: set[str] = set()
    for resp in tel.http_5xx:
        resp_url = str(resp.get("url") or "")
        if resp.get("injected_chaos") is True:
            if resp_url:
                chaos_urls.add(resp_url)
            continue
        if resp_url and resp_url in safe_mode_blocked_urls:
            continue
        if ignore_net:
            continue
        status = int(resp.get("status", 500) or 500)
        method = str(resp.get("method") or "GET").upper()
        reported_5xx_urls.add(resp_url)
        sig = f"{method} {status} {resp_url}"
        fp = make_exploit_fingerprint(
            category="http_5xx_crash",
            selector=selector,
            error_signature=sig,
            viewport=viewport,
        )
        findings.append(
            ExploitFinding(
                finding_id=make_finding_id("http_5xx_crash", fp),
                fingerprint=fp,
                category="http_5xx_crash",
                severity="critical",
                title=f"HTTP {status} server crash on {method} {urlparse(resp_url).path or resp_url}",
                summary=f"Server returned HTTP {status} for {method} {resp_url}.",
                vector=vector,
                viewport=viewport,
                url=resolved_url,
                selector=selector,
                evidence=dict(resp),
                steps=step_tuple,
                chaos_profile=chaos,
                classification=resolved_classification,
                component_group=sel_group,
                sample_selectors=sel_samples,
            )
        )

    # Pre-scan broken visible assets if requested so browser-generated 404 resource
    # console lines for those exact image URLs are not double-counted as console_error.
    broken_assets: list[dict[str, Any]] = (
        detect_broken_assets(page) if (check_broken_assets and page is not None) else []
    )
    broken_asset_urls = {str(a.get("src") or "") for a in broken_assets if a.get("src")}

    # 3. Real console errors (filtering benign favicon 404, safe-mode 403, & chaos network noise).
    console_entries = tel.console_error_entries or [
        {
            "text": text,
            "url": "",
            "is_browser_network_error": _is_browser_network_console_noise(text),
        }
        for text in tel.console_errors
    ]
    for entry in console_entries:
        text = str(entry.get("text") or "").strip()
        loc_url = str(entry.get("url") or "").strip()
        if not text:
            continue
        if not strict_console and _is_benign_favicon_console_error(text, loc_url):
            continue
        is_browser_net = bool(
            entry.get("is_browser_network_error") or _is_browser_network_console_noise(text)
        )
        if is_browser_net:
            if loc_url and loc_url in safe_mode_blocked_urls:
                continue
            if ignore_net or (loc_url and loc_url in chaos_urls):
                continue
            if loc_url and (loc_url in reported_5xx_urls or loc_url in broken_asset_urls):
                continue
            if check_xss_canary and "404" in text and (not loc_url or loc_url.rstrip("/").endswith("/x")):
                continue
        fp = make_exploit_fingerprint(
            category="console_error",
            selector=selector,
            error_signature=text,
            viewport=viewport,
        )
        findings.append(
            ExploitFinding(
                finding_id=make_finding_id("console_error", fp),
                fingerprint=fp,
                category="console_error",
                severity="major",
                title=f"Console error: {text[:96]}",
                summary=text[:400],
                vector=vector,
                viewport=viewport,
                url=resolved_url,
                selector=selector,
                evidence=dict(entry),
                steps=step_tuple,
                chaos_profile=chaos,
                classification=resolved_classification,
                component_group=sel_group,
                sample_selectors=sel_samples,
            )
        )

    # 4. Optional same-origin unhandled network failures (disabled during chaos injection).
    if report_network_failures and not ignore_net:
        for nf in tel.network_failures:
            nf_url = str(nf.get("url") or "")
            failure = str(nf.get("failure") or "")
            rtype = str(nf.get("resource_type") or "").lower()
            if not nf.get("same_origin", False):
                continue
            if nf_url in chaos_urls or nf_url in safe_mode_blocked_urls or rtype not in ("fetch", "xhr"):
                continue
            if failure in ("net::ERR_ABORTED", "net::ERR_BLOCKED_BY_CLIENT"):
                continue
            sig = f"{nf.get('method', 'GET')} {failure} {nf_url}"
            fp = make_exploit_fingerprint(
                category="unhandled_network_failure",
                selector=selector,
                error_signature=sig,
                viewport=viewport,
            )
            findings.append(
                ExploitFinding(
                    finding_id=make_finding_id("unhandled_network_failure", fp),
                    fingerprint=fp,
                    category="unhandled_network_failure",
                    severity="major",
                    title=f"Unhandled network failure ({failure}) on {urlparse(nf_url).path or nf_url}",
                    summary=f"Same-origin {rtype} request to {nf_url} failed with {failure}.",
                    vector=vector,
                    viewport=viewport,
                    url=resolved_url,
                    selector=selector,
                    evidence=dict(nf),
                    steps=step_tuple,
                    chaos_profile=chaos,
                    classification=resolved_classification,
                    component_group=sel_group,
                    sample_selectors=sel_samples,
                )
            )

    # 5. Deterministic XSS script execution vs unescaped HTML reflection canary.
    if check_xss_canary and page is not None:
        xss = detect_xss_canary(page)
        if xss.get("detected"):
            xss_sel = str(xss.get("selector") or selector)
            script_executed = bool(xss.get("script_executed", False))
            xss_evidence = {**xss, "script_executed": script_executed}
            sig = f"xss_canary:{xss_sel}:exec={int(script_executed)}"
            fp = make_exploit_fingerprint(
                category="xss_raw_html_reflection",
                selector=xss_sel,
                error_signature=sig,
                viewport=viewport,
            )
            if script_executed:
                xss_severity: Severity = "critical"
                xss_title = (
                    f"XSS script execution via raw HTML injection in {xss_sel}"
                    if xss_sel
                    else "XSS script execution via raw HTML injection"
                )
                xss_summary = (
                    "Adversarial HTML payload reflected unescaped into live DOM "
                    "and executed script handler (window.__pc_xss_fired === 1)."
                )
            else:
                xss_severity = "major"
                xss_title = (
                    f"Unescaped HTML reflection (no script execution observed) in {xss_sel}"
                    if xss_sel
                    else "Unescaped HTML reflection (no script execution observed)"
                )
                xss_summary = (
                    "Adversarial HTML canary node reflected unescaped into live DOM "
                    "without observed script execution."
                )
            findings.append(
                ExploitFinding(
                    finding_id=make_finding_id("xss_raw_html_reflection", fp),
                    fingerprint=fp,
                    category="xss_raw_html_reflection",
                    severity=xss_severity,
                    title=xss_title,
                    summary=xss_summary,
                    vector=vector,
                    viewport=viewport,
                    url=resolved_url,
                    selector=xss_sel,
                    evidence=xss_evidence,
                    steps=step_tuple,
                    chaos_profile=chaos,
                    classification=resolved_classification,
                    component_group=normalize_component_group(xss_sel) if xss_sel else "",
                    sample_selectors=(xss_sel,) if xss_sel else (),
                )
            )

    # 6. Suspected ineffective control (advisory minor; suppressed if click threw a JS crash).
    if (
        click_probe
        and isinstance(click_probe, dict)
        and click_probe.get("is_dead_click") is True
        and not tel.page_errors
        and int(click_probe.get("page_errors_during_click", 0) or 0) == 0
    ):
        dead_sel = str(click_probe.get("selector") or selector)
        fp = make_exploit_fingerprint(
            category="dead_click_no_effect",
            selector=dead_sel,
            error_signature=f"dead_click:{dead_sel}",
            viewport=viewport,
        )
        findings.append(
            ExploitFinding(
                finding_id=make_finding_id("dead_click_no_effect", fp),
                fingerprint=fp,
                category="dead_click_no_effect",
                severity="minor",
                title=(
                    f"Suspected ineffective control (no observable effect): {dead_sel}"
                    if dead_sel
                    else "Suspected ineffective control (no observable effect)"
                ),
                summary=(
                    f"Clicking enabled control {dead_sel or '(button)'} produced no immediately "
                    "observable DOM, URL, ARIA, focus, network, or scroll change (advisory: "
                    "control may trigger clipboard, download, storage, or delayed side effects)."
                ),
                vector=vector,
                viewport=viewport,
                url=resolved_url,
                selector=dead_sel,
                evidence=dict(click_probe),
                steps=step_tuple,
                chaos_profile=chaos,
                classification=resolved_classification,
                component_group=normalize_component_group(dead_sel) if dead_sel else "",
                sample_selectors=(dead_sel,) if dead_sel else (),
            )
        )

    # 7. Keyboard focus trap & unclosable modal probe results.
    if a11y_probe:
        findings.extend(
            evaluate_keyboard_a11y_probe(
                a11y_probe,
                viewport=viewport,
                url=resolved_url,
                vector=vector,
                steps=step_tuple,
                chaos_profile=chaos,
                classification=resolved_classification,
            )
        )

    # 8. Visible unavailable images (excluding offscreen lazy-loaded images; grouped by component).
    if broken_assets:
        asset_registry = ExploitRegistry()
        for asset in broken_assets:
            asset_sel = str(asset.get("selector") or "")
            asset_src = str(asset.get("src") or "")
            comp_group = normalize_component_group(asset_sel)
            src_display = (
                (asset_src[:117] + "...") if len(asset_src) > 120 else asset_src
            ) or asset_sel
            fp = make_exploit_fingerprint(
                category="broken_asset_404",
                selector=asset_sel,
                error_signature=asset_src,
                viewport=viewport,
            )
            asset_registry.add(
                ExploitFinding(
                    finding_id=make_finding_id("broken_asset_404", fp),
                    fingerprint=fp,
                    category="broken_asset_404",
                    severity="major",
                    title=(
                        f"Unavailable image (naturalWidth=0): {src_display}"
                        if src_display
                        else "Unavailable image (naturalWidth=0)"
                    ),
                    summary=(
                        f"Visible <img> {asset_sel} decoded with naturalWidth=0 "
                        f"(src={asset_src}); image resource was unavailable."
                    ),
                    vector=vector,
                    viewport=viewport,
                    url=resolved_url,
                    selector=asset_sel,
                    evidence=asset,
                    steps=step_tuple,
                    chaos_profile=chaos,
                    classification=resolved_classification,
                    component_group=comp_group,
                    sample_selectors=(asset_sel,) if asset_sel else (),
                )
            )
        findings.extend(asset_registry.all_findings())

    # 9. Differential visual regressions against initial baseline.
    if check_visual_regression and page is not None:
        findings.extend(
            detect_differential_visual_exploits(
                page,
                viewport=viewport,
                baseline_snapshot=baseline_snapshot,
                include_taste=include_taste,
                vector=vector,
                url=resolved_url,
                steps=step_tuple,
                chaos_profile=chaos,
                classification=resolved_classification,
            )
        )

    return findings


# ---------------------------------------------------------------------------
# 7. Annotated Evidence Screenshot Capture
# ---------------------------------------------------------------------------


def _load_badge_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for font_path in _CANDIDATE_FONTS:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _annotate_exploit_box(
    png_bytes: bytes,
    bbox_1000: Sequence[int | float],
    badge_title: str,
) -> bytes:
    """Draw a crisp red highlight rectangle and clamped title badge onto PNG bytes."""
    base = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    width, height = base.size

    x1 = max(0, min(width - 1, int(round(float(bbox_1000[0]) / 1000.0 * width))))
    y1 = max(0, min(height - 1, int(round(float(bbox_1000[1]) / 1000.0 * height))))
    x2 = max(x1 + 1, min(width, int(round(float(bbox_1000[2]) / 1000.0 * width))))
    y2 = max(y1 + 1, min(height, int(round(float(bbox_1000[3]) / 1000.0 * height))))
    rx2 = max(x1, min(width - 1, x2 - 1))
    ry2 = max(y1, min(height - 1, y2 - 1))

    r, g, b = _HIGHLIGHT_RED_RGB
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    fill_draw = ImageDraw.Draw(overlay)
    fill_draw.rectangle([x1, y1, rx2, ry2], fill=(r, g, b, 38))

    composed = Image.alpha_composite(base, overlay)
    draw = ImageDraw.Draw(composed)

    border_w = 3 if min(width, height) >= 320 else 2
    draw.rectangle(
        [max(0, x1 - 1), max(0, y1 - 1), min(width - 1, rx2 + 1), min(height - 1, ry2 + 1)],
        outline=(15, 23, 42, 190),
        width=1,
    )
    draw.rectangle([x1, y1, rx2, ry2], outline=(r, g, b, 255), width=border_w)

    font_size = max(12, min(16, int(round(height * 0.022))))
    font = _load_badge_font(font_size)
    pad_x = 8
    pad_y = 4
    label = (badge_title or "Exploit finding").strip()
    max_text_w = max(24, width - 2 * pad_x - 4)

    tb = draw.textbbox((0, 0), label, font=font)
    text_w = tb[2] - tb[0]
    text_h = tb[3] - tb[1]
    if text_w > max_text_w:
        base_text = label
        while len(base_text) > 4:
            base_text = base_text[:-1]
            cand = base_text.rstrip() + "..."
            tb = draw.textbbox((0, 0), cand, font=font)
            text_w = tb[2] - tb[0]
            text_h = tb[3] - tb[1]
            label = cand
            if text_w <= max_text_w:
                break

    pill_w = min(width, text_w + 2 * pad_x)
    pill_h = min(height, text_h + 2 * pad_y)
    pref_y = y1 - pill_h - 4
    if pref_y < 0:
        pref_y = min(height - pill_h, y1 + 4)

    pill_x1 = max(0, min(width - pill_w, x1))
    pill_y1 = max(0, min(height - pill_h, pref_y))
    pill_rect = [
        pill_x1,
        pill_y1,
        max(pill_x1, pill_x1 + pill_w - 1),
        max(pill_y1, pill_y1 + pill_h - 1),
    ]
    draw.rounded_rectangle(
        pill_rect,
        radius=5,
        fill=(r, g, b, 248),
        outline=(15, 23, 42, 180),
        width=1,
    )
    draw.text(
        (pill_x1 + pad_x - tb[0], pill_y1 + pad_y - tb[1]),
        label,
        fill=(255, 255, 255, 255),
        font=font,
    )

    out_buf = io.BytesIO()
    composed.convert("RGB").save(out_buf, format="PNG")
    return out_buf.getvalue()


def capture_exploit_screenshot(
    page: Page,
    finding: ExploitFinding,
    out_dir: Path | str,
) -> str | None:
    """Capture a viewport PNG screenshot for a finding, highlighting bbox_1000 when present."""
    try:
        png_bytes = page.screenshot(type="png", full_page=False)
    except Exception:
        return None

    bbox = _normalize_bbox_1000((finding.evidence or {}).get("bbox_1000"))
    if bbox is not None:
        badge = finding.title or f"{finding.category}: {finding.visual_category}".strip(": ")
        try:
            png_bytes = _annotate_exploit_box(png_bytes, bbox, badge)
        except Exception:
            pass

    safe_id = _SAFE_FILENAME_RE.sub("-", str(finding.finding_id or "finding")).strip("-") or "finding"
    dest = Path(out_dir) / "screenshots" / f"{safe_id}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(png_bytes)
    return str(dest)


__all__ = [
    "CHAOS_HEADER_NAME",
    "MAX_SAMPLE_SELECTORS",
    "SAFE_MODE_BLOCKED_HEADER_NAME",
    "XSS_CANARY_ATTR",
    "ActionTelemetry",
    "BugCategory",
    "ExploitRegistry",
    "FindingClassification",
    "PageTelemetryRecorder",
    "capture_click_probe_state",
    "capture_component_baseline_keys",
    "capture_exploit_screenshot",
    "capture_visual_baseline",
    "classify_finding_vector",
    "detect_broken_assets",
    "detect_differential_visual_exploits",
    "detect_xss_canary",
    "evaluate_action_exploits",
    "evaluate_click_effect",
    "evaluate_keyboard_a11y_probe",
    "filter_baseline_component_debt",
    "make_exploit_fingerprint",
    "make_finding_id",
    "normalize_component_group",
    "probe_dead_click",
    "read_click_probe_state",
]
