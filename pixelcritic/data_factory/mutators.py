# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic 14-class fault/slop mutator engine and wild-bug CSS repair synthesizer."""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from bs4 import BeautifulSoup
from playwright.sync_api import Page

from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import DetectedDefect, PageSnapshot, detect_defects
from pixelcritic.oracle.verifier import VerificationResult, verify_css_patches_on_page
from pixelcritic.runtime.annotate import compute_bbox_mae
from pixelcritic.schema import MAX_DECLARATIONS, CSSPatch, ViewportKind
from pixelcritic.taxonomy import ALL_CATEGORIES, get_category_spec, is_valid_category

# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MutationSpec:
    """Pre-verification mutation plan containing mutated HTML and minimal inverse CSS fixes."""

    categories: tuple[str, ...]
    viewport: ViewportKind
    mutated_html: str
    inverse_patches: list[CSSPatch]
    target_selectors: list[str]
    variant: int = 0
    descriptions: tuple[str, ...] = ()
    patch_categories: tuple[str, ...] = ()


@dataclass(frozen=True)
class MutationResult:
    """Round-trip Playwright-verified result of applying 1..3 mutations to a clean page."""

    categories: tuple[str, ...]
    viewport: ViewportKind
    mutated_html: str
    inverse_patches: list[CSSPatch]
    target_selectors: list[str]
    detected_defects: list[DetectedDefect]
    bbox_maes: dict[str, float]
    verification: VerificationResult | None
    verified: bool
    variant: int = 0
    baseline_defect_count: int = 0
    failure_reason: str | None = None


@dataclass(frozen=True)
class _SingleDelta:
    """Internal composable mutation delta produced by a single category mutator."""

    category: str
    css_rules: str
    inverse_patches: tuple[CSSPatch, ...]
    target_selectors: tuple[str, ...]
    html_injections: tuple[tuple[str, str], ...] = ()
    reserved_selectors: tuple[str, ...] = ()
    description: str = ""


# ---------------------------------------------------------------------------
# Orthogonal Composition Groups
# ---------------------------------------------------------------------------

ORTHOGONAL_GROUPS: dict[str, tuple[str, ...]] = {
    "header_nav": (
        "nav_wrap_break",
        "z_index_occlusion",
    ),
    "typography_contrast": (
        "typography_hierarchy_collapse",
        "wcag_contrast_fail",
    ),
    "media_surface": (
        "broken_or_unmatted_image",
        "material_or_palette_clash",
    ),
    "controls_fold": (
        "text_clipping_truncation",
        "touch_target_under_44px",
        "viewport_cta_below_fold_or_cut",
    ),
    "layout_rhythm": (
        "horizontal_overflow",
        "element_overlap_collision",
        "baseline_grid_misalignment",
        "cramped_spacing_or_dead_void",
    ),
    "anti_slop": (
        "ai_slop_card_or_badge_confetti",
    ),
}

_CATEGORY_TO_GROUP: dict[str, str] = {
    cat: grp for grp, cats in ORTHOGONAL_GROUPS.items() for cat in cats
}

_FORBIDDEN_PATCH_ROOTS = frozenset({"*", "html", "body", ":root"})


def are_categories_compatible(
    categories: Sequence[str],
    viewport: ViewportKind = "desktop",
) -> bool:
    """Return True iff 1..3 categories are valid, viewport-supported, and mutually orthogonal."""
    cats = list(categories)
    if not (1 <= len(cats) <= 3):
        return False
    if len(set(cats)) != len(cats):
        return False
    seen_groups: set[str] = set()
    for cat in cats:
        if not is_valid_category(cat):
            return False
        spec = get_category_spec(cat)
        if viewport not in spec.viewports:
            return False
        grp = _CATEGORY_TO_GROUP[cat]
        if grp in seen_groups:
            return False
        seen_groups.add(grp)
    return True


def sample_compatible_combinations(
    count: int,
    num_defects: int = 2,
    viewport: ViewportKind = "desktop",
    seed: int = 0,
) -> list[tuple[str, ...]]:
    """Deterministically sample ``count`` orthogonal 2- or 3-defect category combinations."""
    if not (1 <= num_defects <= 3):
        raise ValueError(f"num_defects must be in 1..3, got {num_defects}")
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")

    rng = random.Random(seed)
    eligible_groups: list[tuple[str, list[str]]] = []
    for grp, cats in ORTHOGONAL_GROUPS.items():
        valid = [c for c in cats if viewport in get_category_spec(c).viewports]
        if valid:
            eligible_groups.append((grp, valid))

    if len(eligible_groups) < num_defects:
        raise ValueError(f"Not enough orthogonal groups for {num_defects} defects on {viewport}")

    out: list[tuple[str, ...]] = []
    for _ in range(count):
        chosen_groups = rng.sample(eligible_groups, k=num_defects)
        combo = tuple(rng.choice(cats) for _, cats in chosen_groups)
        out.append(combo)
    return out


# ---------------------------------------------------------------------------
# Exact WCAG Color & Luminance Helpers
# ---------------------------------------------------------------------------

_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_RGB_RE = re.compile(
    r"rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)",
    re.IGNORECASE,
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _parse_rgb(color: str | Sequence[float] | None, default: tuple[float, float, float] = (255.0, 255.0, 255.0)) -> tuple[float, float, float]:
    if color is None:
        return default
    if isinstance(color, (list, tuple)) and len(color) >= 3:
        return (
            _clamp(float(color[0]), 0.0, 255.0),
            _clamp(float(color[1]), 0.0, 255.0),
            _clamp(float(color[2]), 0.0, 255.0),
        )
    if not isinstance(color, str):
        return default
    text = color.strip()
    m_hex = _HEX_RE.match(text)
    if m_hex:
        h = m_hex.group(1)
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        return (float(int(h[0:2], 16)), float(int(h[2:4], 16)), float(int(h[4:6], 16)))
    m_rgb = _RGB_RE.search(text)
    if m_rgb:
        return (
            _clamp(float(m_rgb.group(1)), 0.0, 255.0),
            _clamp(float(m_rgb.group(2)), 0.0, 255.0),
            _clamp(float(m_rgb.group(3)), 0.0, 255.0),
        )
    return default


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    r = int(round(_clamp(rgb[0], 0.0, 255.0)))
    g = int(round(_clamp(rgb[1], 0.0, 255.0)))
    b = int(round(_clamp(rgb[2], 0.0, 255.0)))
    return f"#{r:02x}{g:02x}{b:02x}"


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    def _lin(v: float) -> float:
        s = _clamp(v, 0.0, 255.0) / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])


def _contrast_ratio(fg: tuple[float, float, float], bg: tuple[float, float, float]) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi = max(l1, l2)
    lo = min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _pick_low_contrast_hex(
    bg_rgb: tuple[float, float, float],
    target_ratio: float = 2.05,
) -> str:
    """Compute a washed-out foreground hex color yielding ~``target_ratio`` contrast vs ``bg_rgb``."""
    cr_black = _contrast_ratio((0.0, 0.0, 0.0), bg_rgb)
    cr_white = _contrast_ratio((255.0, 255.0, 255.0), bg_rgb)
    endpoint = (0.0, 0.0, 0.0) if cr_black >= cr_white else (255.0, 255.0, 255.0)

    lo, hi = 0.0, 1.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        cand = (
            bg_rgb[0] + mid * (endpoint[0] - bg_rgb[0]),
            bg_rgb[1] + mid * (endpoint[1] - bg_rgb[1]),
            bg_rgb[2] + mid * (endpoint[2] - bg_rgb[2]),
        )
        if _contrast_ratio(cand, bg_rgb) < target_ratio:
            lo = mid
        else:
            hi = mid

    t = 0.5 * (lo + hi)
    chosen = (
        bg_rgb[0] + t * (endpoint[0] - bg_rgb[0]),
        bg_rgb[1] + t * (endpoint[1] - bg_rgb[1]),
        bg_rgb[2] + t * (endpoint[2] - bg_rgb[2]),
    )
    return _rgb_to_hex(chosen)


def _pick_high_contrast_hex(
    bg_rgb: tuple[float, float, float],
    prefer_hex: str | None = None,
    min_ratio: float = 5.5,
) -> str:
    """Return a readable foreground hex guaranteed to achieve strong WCAG AA/AAA contrast."""
    if prefer_hex:
        pref_rgb = _parse_rgb(prefer_hex, default=(-1.0, -1.0, -1.0))
        if pref_rgb[0] >= 0.0 and _contrast_ratio(pref_rgb, bg_rgb) >= min_ratio:
            return _rgb_to_hex(pref_rgb)

    dark_slate = (17.0, 24.0, 39.0)  # #111827
    off_white = (248.0, 250.0, 252.0)  # #f8fafc
    cr_dark = _contrast_ratio(dark_slate, bg_rgb)
    cr_light = _contrast_ratio(off_white, bg_rgb)
    if max(cr_dark, cr_light) >= 5.0:
        return "#111827" if cr_dark >= cr_light else "#f8fafc"

    cr_black = _contrast_ratio((0.0, 0.0, 0.0), bg_rgb)
    cr_white = _contrast_ratio((255.0, 255.0, 255.0), bg_rgb)
    return "#000000" if cr_black >= cr_white else "#ffffff"


def _is_blue_palette(rgb: tuple[float, float, float]) -> bool:
    return rgb[2] > rgb[0] + 14.0 and rgb[2] > rgb[1] + 6.0


# ---------------------------------------------------------------------------
# HTML Injection Helpers
# ---------------------------------------------------------------------------

_HEAD_CLOSE_RE = re.compile(r"</head>", re.IGNORECASE)
_BODY_OPEN_RE = re.compile(r"<body\b[^>]*>", re.IGNORECASE)
_BODY_CLOSE_RE = re.compile(r"</body>", re.IGNORECASE)
_MAIN_OPEN_RE = re.compile(r"<main\b[^>]*>", re.IGNORECASE)
_MAIN_CLOSE_RE = re.compile(r"</main>", re.IGNORECASE)
_H1_OPEN_RE = re.compile(r"<h1\b", re.IGNORECASE)
_PC_ACTIONS_RE = re.compile(
    r'(<div\b[^>]*class="[^"]*\bpc-actions\b[^"]*"[^>]*>.*?</div>)',
    re.IGNORECASE | re.DOTALL,
)
_HERO_SECTION_CLOSE_RE = re.compile(r"(<section\b[^>]*>.*?</section>)", re.IGNORECASE | re.DOTALL)
_VIEWPORT_META_RE = re.compile(
    r'(<meta\b[^>]*name=["\']viewport["\'][^>]*content=["\'])([^"\']*)(["\'][^>]*>)',
    re.IGNORECASE,
)


def _ensure_mobile_viewport_min_scale(html: str) -> str:
    """Lock mobile minimum-scale=1 so Chromium is_mobile does not auto-zoom past overflow."""
    def _repl(match: re.Match[str]) -> str:
        prefix, content, suffix = match.group(1), match.group(2), match.group(3)
        if "minimum-scale" in content.lower():
            return match.group(0)
        new_content = f"{content.rstrip(', ')}, minimum-scale=1"
        return f"{prefix}{new_content}{suffix}"

    if _VIEWPORT_META_RE.search(html):
        return _VIEWPORT_META_RE.sub(_repl, html, count=1)
    meta_tag = '<meta name="viewport" content="width=device-width, initial-scale=1, minimum-scale=1">'
    if _HEAD_CLOSE_RE.search(html):
        return _HEAD_CLOSE_RE.sub(lambda m: f"{meta_tag}\n{m.group(0)}", html, count=1)
    return html


def _inject_style_block(html: str, css: str) -> str:
    if not css.strip():
        return html
    style_tag = f'<style data-pixelcritic-mutation="1">\n{css.strip()}\n</style>'
    if _HEAD_CLOSE_RE.search(html):
        return _HEAD_CLOSE_RE.sub(lambda m: f"{style_tag}\n{m.group(0)}", html, count=1)
    if _BODY_OPEN_RE.search(html):
        return _BODY_OPEN_RE.sub(lambda m: f"{style_tag}\n{m.group(0)}", html, count=1)
    return f"{style_tag}\n{html}"


def _apply_html_injection(html: str, anchor: str, snippet: str) -> str:
    if not snippet:
        return html
    if anchor == "before_h1" and _H1_OPEN_RE.search(html):
        return _H1_OPEN_RE.sub(lambda m: f"{snippet}\n{m.group(0)}", html, count=1)
    if anchor == "after_main_open" and _MAIN_OPEN_RE.search(html):
        return _MAIN_OPEN_RE.sub(lambda m: f"{m.group(0)}\n{snippet}", html, count=1)
    if anchor == "after_pc_actions" and _PC_ACTIONS_RE.search(html):
        return _PC_ACTIONS_RE.sub(lambda m: f"{m.group(1)}\n{snippet}", html, count=1)
    if anchor == "after_hero_section":
        main_match = _MAIN_OPEN_RE.search(html)
        search_start = main_match.end() if main_match else 0
        sec_match = _HERO_SECTION_CLOSE_RE.search(html, pos=search_start)
        if sec_match:
            return html[: sec_match.end()] + f"\n{snippet}" + html[sec_match.end() :]
    if anchor == "before_main_close" and _MAIN_CLOSE_RE.search(html):
        return _MAIN_CLOSE_RE.sub(lambda m: f"{snippet}\n{m.group(0)}", html, count=1)
    if _BODY_CLOSE_RE.search(html):
        return _BODY_CLOSE_RE.sub(lambda m: f"{snippet}\n{m.group(0)}", html, count=1)
    return f"{html}\n{snippet}"


# ---------------------------------------------------------------------------
# Live Clean-DOM Inspector (Playwright) & Static Fallback (BeautifulSoup)
# ---------------------------------------------------------------------------

_INSPECT_CLEAN_DOM_JS: str = r"""
(viewport) => {
  const vw = Math.max(1, Math.round(window.innerWidth || document.documentElement.clientWidth || 1440));
  const vh = Math.max(1, Math.round(window.innerHeight || document.documentElement.clientHeight || 900));
  const docEl = document.documentElement;
  const body = document.body;

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const escCss = (s) => (typeof CSS !== "undefined" && CSS.escape) ? CSS.escape(s) : String(s).replace(/([^\w-])/g, "\\$1");
  const escAttr = (s) => String(s).replace(/\\/g, "\\\\").replace(/"/g, '\\"');

  const parseColor = (str) => {
    if (!str || str === "transparent") return { r: 0, g: 0, b: 0, a: 0 };
    const m = str.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)/i);
    if (m) {
      let a = 1;
      if (m[4] !== undefined) a = m[4].endsWith("%") ? parseFloat(m[4]) / 100 : parseFloat(m[4]);
      return { r: clamp(parseFloat(m[1]), 0, 255), g: clamp(parseFloat(m[2]), 0, 255), b: clamp(parseFloat(m[3]), 0, 255), a: Number.isFinite(a) ? clamp(a, 0, 1) : 1 };
    }
    return { r: 0, g: 0, b: 0, a: 0 };
  };

  const composite = (fg, bg) => {
    const a = fg.a + bg.a * (1 - fg.a);
    if (a <= 0) return { r: 255, g: 255, b: 255, a: 1 };
    return {
      r: (fg.r * fg.a + bg.r * bg.a * (1 - fg.a)) / a,
      g: (fg.g * fg.a + bg.g * bg.a * (1 - fg.a)) / a,
      b: (fg.b * fg.a + bg.b * bg.a * (1 - fg.a)) / a,
      a,
    };
  };

  const relLum = (c) => {
    const lin = (v) => {
      const s = clamp(v, 0, 255) / 255;
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b);
  };

  const toHex = (c) => {
    const h = (n) => clamp(Math.round(n), 0, 255).toString(16).padStart(2, "0");
    return "#" + h(c.r) + h(c.g) + h(c.b);
  };

  const effectiveBg = (el) => {
    const layers = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const st = window.getComputedStyle(cur);
      const bg = parseColor(st.backgroundColor);
      const op = parseFloat(st.opacity);
      const effA = bg.a * (Number.isFinite(op) ? clamp(op, 0, 1) : 1);
      if (effA > 0) layers.push({ r: bg.r, g: bg.g, b: bg.b, a: effA });
      if (effA >= 0.999) break;
      cur = cur.parentElement;
    }
    let acc = { r: 255, g: 255, b: 255, a: 1 };
    for (let i = layers.length - 1; i >= 0; i--) acc = composite(layers[i], acc);
    return acc;
  };

  const cleanClasses = (el) => {
    const raw = typeof el.className === "string" ? el.className : (el.getAttribute("class") || "");
    return raw.split(/\s+/).map((c) => c.trim()).filter((c) => /^[a-zA-Z_-][a-zA-Z0-9_-]{0,40}$/.test(c));
  };

  const isUnique = (sel, el) => {
    try {
      const list = document.querySelectorAll(sel);
      return list.length === 1 && list[0] === el;
    } catch (_e) {
      return false;
    }
  };

  const nthPart = (el) => {
    const tag = el.tagName.toLowerCase();
    const p = el.parentElement;
    if (!p) return tag;
    let idx = 0, total = 0;
    for (const ch of p.children) {
      if (ch.tagName === el.tagName) {
        total += 1;
        if (ch === el) idx = total;
      }
    }
    return total <= 1 ? tag : `${tag}:nth-of-type(${idx})`;
  };

  const buildSelector = (el) => {
    if (!el || el === docEl) return "html";
    if (el === body) return "body";
    if (el.id) {
      const s = "#" + escCss(el.id);
      if (isUnique(s, el)) return s;
    }
    const tid = el.getAttribute("data-testid");
    if (tid) {
      const s = `[data-testid="${escAttr(tid)}"]`;
      if (isUnique(s, el)) return s;
    }
    const tag = el.tagName.toLowerCase();
    const cls = cleanClasses(el);
    for (let i = 0; i < Math.min(cls.length, 3); i++) {
      const s = `${tag}.${escCss(cls[i])}`;
      if (isUnique(s, el)) return s;
    }
    if (cls.length >= 2) {
      const s = `${tag}.${escCss(cls[0])}.${escCss(cls[1])}`;
      if (isUnique(s, el)) return s;
    }
    const parts = [];
    let cur = el;
    let depth = 0;
    while (cur && cur.nodeType === 1 && cur !== docEl && depth < 10) {
      if (cur.id) {
        const anchor = "#" + escCss(cur.id);
        if (isUnique(anchor, cur)) {
          parts.unshift(anchor);
          const cand = parts.join(" > ");
          if (isUnique(cand, el)) return cand;
          break;
        }
      }
      const cTag = cur.tagName.toLowerCase();
      if (cTag === "body") {
        parts.unshift("body");
        const cand = parts.join(" > ");
        if (isUnique(cand, el)) return cand;
        break;
      }
      const cCls = cleanClasses(cur);
      let seg = nthPart(cur);
      if (cCls.length > 0 && !seg.includes(":nth-of-type")) seg = `${cTag}.${escCss(cCls[0])}`;
      parts.unshift(seg);
      const cand = parts.join(" > ");
      if (isUnique(cand, el)) return cand;
      cur = cur.parentElement;
      depth += 1;
    }
    return parts.join(" > ");
  };

  const packRect = (r) => ({
    left: Math.round(r.left * 10) / 10,
    top: Math.round(r.top * 10) / 10,
    right: Math.round(r.right * 10) / 10,
    bottom: Math.round(r.bottom * 10) / 10,
    width: Math.round(r.width * 10) / 10,
    height: Math.round(r.height * 10) / 10,
  });

  const isVisible = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const st = window.getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden" || parseFloat(st.opacity) < 0.1) return false;
    const r = el.getBoundingClientRect();
    return r.width >= 1 && r.height >= 1;
  };

  const isInFold = (el) => {
    if (!isVisible(el)) return false;
    const r = el.getBoundingClientRect();
    return r.right > 0 && r.left < vw && r.bottom > 0 && r.top < vh;
  };

  const hasOverflowAncestor = (el) => {
    let cur = el.parentElement;
    while (cur && cur.nodeType === 1 && cur !== body && cur !== docEl) {
      const cs = window.getComputedStyle(cur);
      if (["hidden", "auto", "scroll", "clip"].includes(cs.overflowX || cs.overflow)) return true;
      cur = cur.parentElement;
    }
    return false;
  };

  let bottomNavHeight = 0;
  for (const el of Array.from(document.querySelectorAll("*"))) {
    const st = window.getComputedStyle(el);
    if (st.position === "fixed") {
      const r = el.getBoundingClientRect();
      if (r.bottom >= vh - 8 && r.top >= vh * 0.78 && r.height >= 24 && r.height <= 140) {
        bottomNavHeight = Math.max(bottomNavHeight, r.height);
      }
    }
  }
  const usableBottom = Math.max(120, vh - bottomNavHeight);

  const isSubstantiallyInFold = (el, minVisPx = 42) => {
    if (!isInFold(el)) return false;
    const r = el.getBoundingClientRect();
    const visH = Math.min(r.bottom, usableBottom) - Math.max(r.top, 0);
    const visW = Math.min(r.right, vw) - Math.max(r.left, 0);
    return visH >= Math.min(minVisPx, Math.max(12, r.height * 0.6)) && visW >= 24;
  };

  const rootBg = effectiveBg(body || docEl);
  const rootLuma = relLum(rootBg);
  const rootStyle = window.getComputedStyle(docEl);
  const cssVars = {};
  for (const k of ["--bg", "--surface", "--surface-alt", "--ink", "--muted", "--accent", "--accent-ink", "--border"]) {
    const v = (rootStyle.getPropertyValue(k) || "").trim();
    if (v) cssVars[k] = v;
  }

  const headerEl = document.querySelector("header");
  const headerInfo = headerEl && isInFold(headerEl) ? {
    selector: buildSelector(headerEl),
    rect: packRect(headerEl.getBoundingClientRect()),
    bg_hex: toHex(effectiveBg(headerEl)),
  } : null;

  let navInfo = null;
  const navEl = document.querySelector("header nav") || document.querySelector("nav");
  if (navEl && isInFold(navEl) && !navEl.closest("aside")) {
    const items = Array.from(navEl.querySelectorAll("a, button, [role='tab']"))
      .filter((n) => isInFold(n))
      .map((n) => ({
        selector: buildSelector(n),
        text: (n.innerText || n.textContent || "").trim(),
        rect: packRect(n.getBoundingClientRect()),
      }));
    const rawNavSel = buildSelector(navEl);
    const qualifiedNavSel = (rawNavSel === "nav" && navEl.closest("header")) ? "header nav" : rawNavSel;
    navInfo = {
      selector: qualifiedNavSel,
      rect: packRect(navEl.getBoundingClientRect()),
      items,
    };
  }

  const mainEl = document.querySelector("main");
  const mainInfo = mainEl ? (() => {
    const st = window.getComputedStyle(mainEl);
    return {
      selector: buildSelector(mainEl),
      rect: packRect(mainEl.getBoundingClientRect()),
      padding_top: parseFloat(st.paddingTop) || 0,
      margin_top: parseFloat(st.marginTop) || 0,
    };
  })() : null;

  const h1El = document.querySelector("h1");
  const h1Info = h1El && isInFold(h1El) ? (() => {
    const st = window.getComputedStyle(h1El);
    const bg = effectiveBg(h1El);
    const fg = parseColor(st.color);
    return {
      selector: buildSelector(h1El),
      rect: packRect(h1El.getBoundingClientRect()),
      font_size: parseFloat(st.fontSize) || 36,
      font_weight: st.fontWeight || "700",
      line_height: st.lineHeight || "1.15",
      color_hex: toHex(fg),
      bg_rgb: [bg.r, bg.g, bg.b],
      bg_luma: relLum(bg),
    };
  })() : null;

  const packBtn = (el) => {
    const st = window.getComputedStyle(el);
    const bg = effectiveBg(el);
    const fg = parseColor(st.color);
    const parent = el.parentElement;
    const pst = parent ? window.getComputedStyle(parent) : null;
    const heroSplit = el.closest(".pc-hero-split");
    let colSlack = 0;
    if (heroSplit) {
      let col = el;
      while (col && col.parentElement !== heroSplit) col = col.parentElement;
      if (col) {
        colSlack = Math.max(0, col.getBoundingClientRect().top - heroSplit.getBoundingClientRect().top);
      }
    }
    return {
      selector: buildSelector(el),
      tag: el.tagName.toLowerCase(),
      text: (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim(),
      rect: packRect(el.getBoundingClientRect()),
      color_hex: toHex(fg),
      bg_rgb: [bg.r, bg.g, bg.b],
      bg_hex: toHex(bg),
      bg_luma: relLum(bg),
      border_color_hex: toHex(parseColor(st.borderColor)),
      font_size: parseFloat(st.fontSize) || 15,
      padding: st.padding || "12px 20px",
      display: st.display || "inline-flex",
      parent_selector: parent ? buildSelector(parent) : null,
      parent_rect: parent ? packRect(parent.getBoundingClientRect()) : null,
      parent_margin_top: pst ? (parseFloat(pst.marginTop) || 0) : 0,
      parent_padding_top: pst ? (parseFloat(pst.paddingTop) || 0) : 0,
      col_slack: Math.round(colSlack * 10) / 10,
    };
  };

  let primaryCtaEl = document.querySelector('[data-primary-cta="true"]');
  if (!primaryCtaEl || !isVisible(primaryCtaEl)) {
    const scope = mainEl || body;
    primaryCtaEl = scope ? scope.querySelector(".pc-btn-primary, .cta, .btn-primary, button") : null;
  }
  const primaryCtaInfo = primaryCtaEl && isVisible(primaryCtaEl) ? packBtn(primaryCtaEl) : null;

  const secCtaEl = document.querySelector(".pc-btn-secondary");
  const secondaryCtaInfo = secCtaEl && isInFold(secCtaEl) ? packBtn(secCtaEl) : null;

  const bodyPs = Array.from((mainEl || body).querySelectorAll("p"))
    .filter((p) => {
      if (!isInFold(p) || p.closest("header, nav, footer")) return false;
      const txt = (p.innerText || p.textContent || "").replace(/\s+/g, " ").trim();
      return txt.length >= 20;
    })
    .slice(0, 8)
    .map((p) => {
      const st = window.getComputedStyle(p);
      const bg = effectiveBg(p);
      const fg = parseColor(st.color);
      return {
        selector: buildSelector(p),
        rect: packRect(p.getBoundingClientRect()),
        font_size: parseFloat(st.fontSize) || 16,
        line_height: st.lineHeight || "1.55",
        color_hex: toHex(fg),
        bg_rgb: [bg.r, bg.g, bg.b],
        bg_luma: relLum(bg),
      };
    });

  const heroSecEl = (mainEl || body).querySelector("section.pc-hero-split, main > section, section");
  const heroSecInfo = heroSecEl && isInFold(heroSecEl) ? (() => {
    const st = window.getComputedStyle(heroSecEl);
    return {
      selector: buildSelector(heroSecEl),
      rect: packRect(heroSecEl.getBoundingClientRect()),
      padding_top: parseFloat(st.paddingTop) || 0,
      margin_top: parseFloat(st.marginTop) || 0,
    };
  })() : null;

  const heroImgEl = Array.from(document.querySelectorAll("img")).find((img) => isInFold(img) && img.naturalWidth > 0);
  const heroImgInfo = heroImgEl ? (() => {
    const st = window.getComputedStyle(heroImgEl);
    const pBg = effectiveBg(heroImgEl.parentElement || body || docEl);
    return {
      selector: buildSelector(heroImgEl),
      rect: packRect(heroImgEl.getBoundingClientRect()),
      natural_width: heroImgEl.naturalWidth,
      natural_height: heroImgEl.naturalHeight,
      parent_bg_rgb: [pBg.r, pBg.g, pBg.b],
      parent_bg_luma: relLum(pBg),
      border_radius: st.borderRadius || "12px",
      border: st.border || "none",
    };
  })() : null;

  const cardEls = Array.from((mainEl || body).querySelectorAll(".pc-card, .pc-kpi, article, aside.pc-sidebar, form.pc-form-grid"))
    .filter((el) => isSubstantiallyInFold(el, 56))
    .slice(0, 12);
  const cards = cardEls.map((el) => {
    const st = window.getComputedStyle(el);
    const bg = effectiveBg(el);
    const bc = parseColor(st.borderLeftColor || st.borderColor);
    return {
      selector: buildSelector(el),
      rect: packRect(el.getBoundingClientRect()),
      bg_rgb: [bg.r, bg.g, bg.b],
      bg_hex: toHex(bg),
      bg_luma: relLum(bg),
      border_color_hex: bc.a > 0.05 ? toHex(bc) : "#d4d4d8",
      border_radius: st.borderRadius || "12px",
      padding_top: parseFloat(st.paddingTop) || 20,
      padding_left: parseFloat(st.paddingLeft) || 20,
      padding: st.padding || "24px",
      width: el.getBoundingClientRect().width,
      height: el.getBoundingClientRect().height,
    };
  });

  const cardGrids = [];
  for (const el of Array.from((mainEl || body).querySelectorAll(".pc-grid, .pc-kpi-row, section, div"))) {
    if (!isSubstantiallyInFold(el, 56)) continue;
    const st = window.getComputedStyle(el);
    if (!["grid", "inline-grid", "flex", "inline-flex"].includes(st.display)) continue;
    const kids = Array.from(el.children).filter(
      (c) => isSubstantiallyInFold(c, 56) && (c.classList.contains("pc-card") || c.classList.contains("pc-kpi") || c.tagName.toLowerCase() === "article")
    );
    if (kids.length >= 2) {
      const r0 = kids[0].getBoundingClientRect();
      const r1 = kids[1].getBoundingClientRect();
      const horiz = Math.abs(r0.top - r1.top) < Math.min(r0.height, r1.height) * 0.5;
      cardGrids.push({
        selector: buildSelector(el),
        rect: packRect(el.getBoundingClientRect()),
        gap: st.gap || "20px",
        is_horizontal: horiz,
        child_selectors: kids.map((c) => buildSelector(c)),
      });
    }
  }

  const horizontalRows = [];
  for (const el of Array.from(body.querySelectorAll("*"))) {
    if (!isSubstantiallyInFold(el, 32)) continue;
    const st = window.getComputedStyle(el);
    const isFlex = st.display === "flex" || st.display === "inline-flex";
    const isGrid = st.display === "grid" || st.display === "inline-grid";
    if (!isFlex && !isGrid) continue;
    if (isFlex && st.flexDirection && st.flexDirection.startsWith("column")) continue;
    const kids = Array.from(el.children).filter((c) => {
      if (!isSubstantiallyInFold(c, 32)) return false;
      const cr = c.getBoundingClientRect();
      return cr.width >= 16 && cr.height >= 16;
    });
    if (kids.length < 2) continue;
    const r0 = kids[0].getBoundingClientRect();
    const rowKids = [kids[0]];
    for (let i = 1; i < kids.length; i++) {
      const cr = kids[i].getBoundingClientRect();
      const vOv = Math.min(cr.bottom, r0.bottom) - Math.max(cr.top, r0.top);
      const minH = Math.min(cr.height, r0.height);
      const horizSep = cr.left >= r0.right - 4 || r0.left >= cr.right - 4;
      if (minH > 0 && vOv / minH >= 0.25 && horizSep) {
        rowKids.push(kids[i]);
      }
    }
    if (rowKids.length >= 2) {
      const isNav = Boolean(el.closest("header, nav") || el.tagName.toLowerCase() === "nav" || el.classList.contains("pc-bottom-nav"));
      const isHeroSplit = el.classList.contains("pc-hero-split") || el.classList.contains("pc-workspace") || el.classList.contains("pc-header-inner");
      if (isHeroSplit) continue;
      horizontalRows.push({
        selector: buildSelector(el),
        is_nav: isNav,
        is_grid: isGrid,
        align_items: (st.alignItems || "normal").toLowerCase(),
        children: rowKids.map((c) => ({ selector: buildSelector(c), rect: packRect(c.getBoundingClientRect()) })),
      });
    }
  }
  horizontalRows.sort((a, b) => Number(a.is_nav) - Number(b.is_nav));

  const overflowCandidates = [];
  for (const el of Array.from((mainEl || body).querySelectorAll("section.pc-hero-split, section.pc-grid, main > section, div.pc-workspace, article.pc-card, form.pc-form-grid"))) {
    if (!isInFold(el) || hasOverflowAncestor(el)) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 180 || r.height < 60) continue;
    overflowCandidates.push({
      selector: buildSelector(el),
      rect: packRect(r),
      has_img: Boolean(el.querySelector("img")),
      tag: el.tagName.toLowerCase(),
    });
  }

  const interactiveControls = [];
  for (const el of Array.from(body.querySelectorAll("button, a[href], input:not([type='hidden']), select"))) {
    if (!isInFold(el)) continue;
    const st = window.getComputedStyle(el);
    if (el.tagName.toLowerCase() === "a" && st.display === "inline" && el.closest("p")) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 24 || r.height < 24) continue;
    interactiveControls.push({
      selector: buildSelector(el),
      tag: el.tagName.toLowerCase(),
      text: (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim(),
      rect: packRect(r),
      is_primary_cta: el.hasAttribute("data-primary-cta") || el.classList.contains("pc-btn-primary"),
      in_header: Boolean(el.closest("header, nav, .pc-bottom-nav")),
      font_size: parseFloat(st.fontSize) || 14,
      padding: st.padding || "10px 16px",
    });
  }

  return {
    viewport,
    vw,
    vh,
    root_bg: {
      rgb: [rootBg.r, rootBg.g, rootBg.b],
      hex: toHex(rootBg),
      luma: rootLuma,
      is_blue_root: rootBg.b > rootBg.r + 14 && rootBg.b > rootBg.g + 6,
    },
    css_vars: cssVars,
    header: headerInfo,
    nav: navInfo,
    main: mainInfo,
    bottom_nav_height: bottomNavHeight,
    h1: h1Info,
    primary_cta: primaryCtaInfo,
    secondary_cta: secondaryCtaInfo,
    body_ps: bodyPs,
    hero_section: heroSecInfo,
    hero_img: heroImgInfo,
    cards,
    card_grids: cardGrids,
    horizontal_rows: horizontalRows,
    overflow_candidates: overflowCandidates,
    interactive_controls: interactiveControls,
  };
}
"""


def inspect_clean_dom(page: Page, viewport: ViewportKind = "desktop") -> dict[str, Any]:
    """Inspect a live clean page in Playwright to supply exact DOM-aware mutation parameters."""
    raw = page.evaluate(_INSPECT_CLEAN_DOM_JS, viewport)
    return dict(raw) if isinstance(raw, dict) else {}


def _extract_css_vars_static(html: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for var_name in ("--bg", "--surface", "--surface-alt", "--ink", "--muted", "--accent", "--accent-ink", "--border"):
        m = re.search(rf"{re.escape(var_name)}\s*:\s*([^;}}]+);", html)
        if m:
            found[var_name] = m.group(1).strip()
    return found


def _build_static_dom_info(clean_html: str, viewport: ViewportKind) -> dict[str, Any]:
    """Fallback static BeautifulSoup DOM inspector when mutators are called without Playwright."""
    vw = 1440 if viewport == "desktop" else 390
    vh = 900 if viewport == "desktop" else 844
    soup = BeautifulSoup(clean_html, "html.parser")
    css_vars = _extract_css_vars_static(clean_html)
    root_bg_rgb = _parse_rgb(css_vars.get("--bg"), default=(250.0, 248.0, 244.0))
    root_luma = _relative_luminance(root_bg_rgb)
    surface_rgb = _parse_rgb(css_vars.get("--surface"), default=(255.0, 255.0, 255.0))
    accent_rgb = _parse_rgb(css_vars.get("--accent"), default=(24.0, 24.0, 27.0))

    header_el = soup.find("header")
    nav_el = header_el.find("nav") if header_el else soup.find("nav")
    main_el = soup.find("main")
    h1_el = soup.find("h1")
    cta_el = soup.find(attrs={"data-primary-cta": "true"}) or soup.select_one(".pc-btn-primary, button")
    sec_el = soup.select_one(".pc-btn-secondary")
    hero_sec = soup.select_one("section.pc-hero-split") or (main_el.find("section") if main_el else soup.find("section"))
    img_el = soup.find("img")
    p_els = [p for p in (main_el.find_all("p") if main_el else soup.find_all("p")) if len(p.get_text(strip=True)) >= 20]
    card_els = soup.select(".pc-card, .pc-kpi, article")
    grid_el = soup.select_one(".pc-grid, .pc-kpi-row")

    header_sel = "header.pc-header" if (header_el and "pc-header" in (header_el.get("class") or [])) else "header"
    main_sel = "main.pc-main" if (main_el and "pc-main" in (main_el.get("class") or [])) else "main"
    h1_sel = "h1"
    if h1_el and h1_el.get("class"):
        h1_sel = f"h1.{h1_el.get('class')[0]}"
    cta_sel = "button.pc-btn-primary" if (cta_el and "pc-btn-primary" in (cta_el.get("class") or [])) else (cta_el.name if cta_el else "button")
    sec_sel = "a.pc-btn-secondary" if sec_el else None
    img_sel = "img.pc-visual" if (img_el and "pc-visual" in (img_el.get("class") or [])) else "img"

    hero_sel = "section.pc-hero-split" if (hero_sec and "pc-hero-split" in (hero_sec.get("class") or [])) else "main > section:nth-of-type(1)"
    p_sel = f"{hero_sel} p" if hero_sec else "main p:nth-of-type(1)"

    cards = []
    for idx in range(min(3, len(card_els))):
        csel = f"section.pc-grid > article.pc-card:nth-of-type({idx + 1})" if grid_el and "pc-grid" in (grid_el.get("class") or []) else f"article:nth-of-type({idx + 1})"
        cards.append(
            {
                "selector": csel,
                "rect": {"left": 120 + idx * 390, "top": 540, "right": 490 + idx * 390, "bottom": 710, "width": 370, "height": 170},
                "bg_rgb": list(surface_rgb),
                "bg_hex": _rgb_to_hex(surface_rgb),
                "bg_luma": _relative_luminance(surface_rgb),
                "border_color_hex": css_vars.get("--border", "#d4d4d8"),
                "border_radius": "12px",
                "padding_top": 24,
                "padding_left": 24,
                "padding": "24px",
                "width": 370,
                "height": 170,
            }
        )

    card_grids = []
    if grid_el and len(cards) >= 2:
        gsel = "section.pc-grid" if "pc-grid" in (grid_el.get("class") or []) else "section.pc-kpi-row"
        card_grids.append(
            {
                "selector": gsel,
                "rect": {"left": 120, "top": 540, "right": 1320, "bottom": 720, "width": 1200, "height": 180},
                "gap": "22px",
                "is_horizontal": viewport == "desktop",
                "child_selectors": [c["selector"] for c in cards],
            }
        )

    horizontal_rows: list[dict[str, Any]] = []
    if viewport == "desktop" and len(cards) >= 2:
        horizontal_rows.append(
            {
                "selector": card_grids[0]["selector"] if card_grids else "section.pc-grid",
                "is_nav": False,
                "is_grid": True,
                "align_items": "normal",
                "children": [{"selector": c["selector"], "rect": c["rect"]} for c in cards],
            }
        )
    if sec_sel:
        horizontal_rows.append(
            {
                "selector": "div.pc-actions",
                "is_nav": False,
                "is_grid": False,
                "align_items": "center",
                "children": [
                    {"selector": cta_sel, "rect": {"left": 120, "top": 360, "right": 280, "bottom": 408, "width": 160, "height": 48}},
                    {"selector": sec_sel, "rect": {"left": 292, "top": 360, "right": 430, "bottom": 408, "width": 138, "height": 48}},
                ],
            }
        )
    if nav_el:
        horizontal_rows.append(
            {
                "selector": "header nav",
                "is_nav": True,
                "is_grid": False,
                "align_items": "center",
                "children": [
                    {"selector": "header nav > a:nth-of-type(1)", "rect": {"left": 900, "top": 12, "right": 960, "bottom": 56, "width": 60, "height": 44}},
                    {"selector": "header nav > a:nth-of-type(2)", "rect": {"left": 968, "top": 12, "right": 1028, "bottom": 56, "width": 60, "height": 44}},
                    {"selector": "header nav > a:nth-of-type(3)", "rect": {"left": 1036, "top": 12, "right": 1096, "bottom": 56, "width": 60, "height": 44}},
                ],
            }
        )

    return {
        "viewport": viewport,
        "vw": vw,
        "vh": vh,
        "root_bg": {
            "rgb": list(root_bg_rgb),
            "hex": _rgb_to_hex(root_bg_rgb),
            "luma": root_luma,
            "is_blue_root": _is_blue_palette(root_bg_rgb),
        },
        "css_vars": css_vars,
        "header": {"selector": header_sel, "rect": {"left": 0, "top": 0, "right": vw, "bottom": 68, "width": vw, "height": 68}} if header_el else None,
        "nav": {
            "selector": "header nav",
            "rect": {"left": 900, "top": 12, "right": 1120, "bottom": 56, "width": 220, "height": 44},
            "items": [
                {"selector": f"header nav > a:nth-of-type({i})", "text": "Link", "rect": {"left": 900 + i * 65, "top": 12, "right": 960 + i * 65, "bottom": 56, "width": 60, "height": 44}}
                for i in (1, 2, 3)
            ],
        }
        if nav_el
        else None,
        "main": {"selector": main_sel, "rect": {"left": 0, "top": 68, "right": vw, "bottom": vh, "width": vw, "height": vh - 68}, "padding_top": 36 if viewport == "desktop" else 20, "margin_top": 0}
        if main_el
        else None,
        "bottom_nav_height": 68.0 if soup.select_one(".pc-bottom-nav") else 0.0,
        "h1": {
            "selector": h1_sel,
            "rect": {"left": 120, "top": 150, "right": 700, "bottom": 250, "width": 580, "height": 100},
            "font_size": 44 if viewport == "desktop" else 30,
            "font_weight": "700",
            "line_height": "1.12",
            "color_hex": css_vars.get("--ink", "#18181b"),
            "bg_rgb": list(root_bg_rgb),
            "bg_luma": root_luma,
        }
        if h1_el
        else None,
        "primary_cta": {
            "selector": cta_sel,
            "tag": cta_el.name if cta_el else "button",
            "text": cta_el.get_text(strip=True) if cta_el else "Continue",
            "rect": {"left": 120, "top": 360, "right": 280, "bottom": 408, "width": 160, "height": 48},
            "color_hex": css_vars.get("--accent-ink", "#ffffff"),
            "bg_rgb": list(accent_rgb),
            "bg_hex": _rgb_to_hex(accent_rgb),
            "bg_luma": _relative_luminance(accent_rgb),
            "border_color_hex": "transparent",
            "font_size": 15,
            "padding": "12px 22px",
            "display": "inline-flex",
            "parent_selector": "div.pc-actions",
            "parent_rect": {"left": 120, "top": 360, "right": 450, "bottom": 408, "width": 330, "height": 48},
            "parent_margin_top": 20,
            "parent_padding_top": 0,
        }
        if cta_el
        else None,
        "secondary_cta": {
            "selector": sec_sel,
            "tag": "a",
            "text": sec_el.get_text(strip=True),
            "rect": {"left": 292, "top": 360, "right": 430, "bottom": 408, "width": 138, "height": 48},
            "color_hex": css_vars.get("--ink", "#18181b"),
            "bg_rgb": list(surface_rgb),
            "bg_hex": _rgb_to_hex(surface_rgb),
            "bg_luma": _relative_luminance(surface_rgb),
            "border_color_hex": css_vars.get("--border", "#d4d4d8"),
            "font_size": 15,
            "padding": "12px 18px",
            "display": "inline-flex",
            "parent_selector": "div.pc-actions",
            "parent_rect": {"left": 120, "top": 360, "right": 450, "bottom": 408, "width": 330, "height": 48},
            "parent_margin_top": 20,
            "parent_padding_top": 0,
        }
        if sec_el and sec_sel
        else None,
        "body_ps": [
            {
                "selector": p_sel,
                "rect": {"left": 120, "top": 260, "right": 680, "bottom": 320, "width": 560, "height": 60},
                "font_size": 16,
                "line_height": "1.55",
                "color_hex": css_vars.get("--muted", "#4b4b52"),
                "bg_rgb": list(root_bg_rgb),
                "bg_luma": root_luma,
            }
        ]
        if p_els
        else [],
        "hero_section": {
            "selector": hero_sel,
            "rect": {"left": 120, "top": 104, "right": 1320, "bottom": 480, "width": 1200, "height": 376},
            "padding_top": 0,
            "margin_top": 0,
        }
        if hero_sec
        else None,
        "hero_img": {
            "selector": img_sel,
            "rect": {"left": 740, "top": 110, "right": 1260, "bottom": 435, "width": 520, "height": 325},
            "natural_width": 640,
            "natural_height": 400,
            "parent_bg_rgb": list(root_bg_rgb),
            "parent_bg_luma": root_luma,
            "border_radius": "12px",
            "border": "1px solid #d4d4d8",
        }
        if img_el
        else None,
        "cards": cards,
        "card_grids": card_grids,
        "horizontal_rows": horizontal_rows,
        "overflow_candidates": [
            {
                "selector": hero_sel,
                "rect": {"left": 120, "top": 104, "right": 1320, "bottom": 480, "width": 1200, "height": 376},
                "has_img": bool(img_el),
                "tag": "section",
            }
        ],
        "interactive_controls": [
            {
                "selector": sec_sel or cta_sel,
                "tag": "a" if sec_sel else "button",
                "text": (sec_el or cta_el).get_text(strip=True) if (sec_el or cta_el) else "Action",
                "rect": {"left": 292, "top": 360, "right": 430, "bottom": 408, "width": 138, "height": 48},
                "is_primary_cta": sec_sel is None,
                "in_header": False,
                "font_size": 15,
                "padding": "12px 18px",
            }
        ],
    }


# ---------------------------------------------------------------------------
# All 14 Individual Fault & Slop Mutators
# ---------------------------------------------------------------------------


def _delta_horizontal_overflow(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    candidates: list[dict[str, Any]] = list(dom.get("overflow_candidates") or [])
    avoid_img = "broken_or_unmatted_image" in active
    avoid_cards = bool(
        {"baseline_grid_misalignment", "element_overlap_collision", "cramped_spacing_or_dead_void"} & active
    )

    chosen: str | None = None
    for cand in candidates:
        sel = cand["selector"]
        if sel in reserved:
            continue
        if avoid_img and cand.get("has_img"):
            continue
        if avoid_cards and ("pc-grid" in sel or "pc-card" in sel):
            continue
        chosen = sel
        break

    if chosen is None:
        for cand in candidates:
            if cand["selector"] not in reserved:
                chosen = cand["selector"]
                break
    if chosen is None:
        hero = dom.get("hero_section")
        chosen = hero["selector"] if hero else "main > section"

    style_mode = abs(int(variant)) % 2
    if style_mode == 0:
        if viewport == "desktop":
            css = f"{chosen} {{ width: 124vw; min-width: 1760px; max-width: none; }}"
        else:
            css = f"{chosen} {{ width: 145vw; min-width: 560px; max-width: none; }}"
        inv = CSSPatch(
            selector=chosen,
            declarations={"width": "auto", "min-width": "0px", "max-width": "100%"},
        )
        desc = f"Widened {chosen} past the {viewport} viewport boundary."
    else:
        shift = "260px" if viewport == "desktop" else "165px"
        css = f"{chosen} {{ margin-left: {shift}; width: 100%; max-width: none; }}"
        inv = CSSPatch(
            selector=chosen,
            declarations={
                "width": "auto",
                "min-width": "0px",
                "max-width": "100%",
                "margin-left": "0px",
            },
        )
        desc = f"Shifted {chosen} right by {shift} causing horizontal overflow."

    return _SingleDelta(
        category="horizontal_overflow",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(chosen,),
        reserved_selectors=(chosen,),
        description=desc,
    )


def _delta_text_clipping_truncation(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    style_mode = abs(int(variant)) % 2
    sec_cta = dom.get("secondary_cta")
    prim_cta = dom.get("primary_cta")
    body_ps: list[dict[str, Any]] = list(dom.get("body_ps") or [])

    # Variant 0: horizontal clipping on a visible button (keeps width >= 54px so mobile touch stays >= 44px!)
    btn_target: dict[str, Any] | None = None
    if style_mode == 0:
        for cand in (sec_cta, prim_cta):
            if not cand:
                continue
            sel = cand["selector"]
            if sel in reserved:
                continue
            if cand["rect"]["width"] >= 96 and len(cand.get("text", "")) >= 8:
                btn_target = cand
                break

    if btn_target is not None:
        sel = btn_target["selector"]
        w = float(btn_target["rect"]["width"])
        clip_w = int(max(54, min(78, round(w * 0.50))))
        css = (
            f"{sel} {{ width: {clip_w}px; max-width: {clip_w}px; min-width: {clip_w}px; "
            f"padding-left: 6px; padding-right: 6px; overflow: hidden; white-space: nowrap; "
            f"text-overflow: clip; justify-content: flex-start; }}"
        )
        orig_pad = str(btn_target.get("padding") or "12px 18px")
        inv = CSSPatch(
            selector=sel,
            declarations={
                "width": "auto",
                "max-width": "none",
                "overflow": "visible",
                "padding": orig_pad,
                "justify-content": "center",
            },
        )
        return _SingleDelta(
            category="text_clipping_truncation",
            css_rules=css,
            inverse_patches=(inv,),
            target_selectors=(sel,),
            reserved_selectors=(sel,),
            description=f"Constrained {sel} to {clip_w}px with overflow:hidden clipping its label.",
        )

    # Variant 1 (or fallback): horizontal clipping on a visible multi-line body paragraph or h1
    # Adding padding-left shifts glyphs right inside the clipped box so pixel MAE is guaranteed > 3.5!
    p_target = next((p for p in body_ps if p["selector"] not in reserved and p["rect"]["width"] >= 200), None)
    if p_target is None and body_ps:
        p_target = body_ps[0]
    if p_target is None:
        h1 = dom.get("h1")
        sel = h1["selector"] if h1 else "main p"
    else:
        sel = p_target["selector"]

    css = (
        f"{sel} {{ max-width: 140px; padding-left: 18px; overflow: hidden; "
        f"white-space: nowrap; text-overflow: clip; }}"
    )
    inv = CSSPatch(
        selector=sel,
        declarations={
            "max-width": "none",
            "padding-left": "0px",
            "overflow": "visible",
            "white-space": "normal",
        },
    )
    return _SingleDelta(
        category="text_clipping_truncation",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(sel,),
        reserved_selectors=(sel,),
        description=f"Constrained {sel} to 140px with nowrap + overflow:hidden clipping prose.",
    )


def _delta_element_overlap_collision(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    style_mode = abs(int(variant)) % 2
    card_grids: list[dict[str, Any]] = list(dom.get("card_grids") or [])
    prim_cta = dom.get("primary_cta")

    # Variant 0 on desktop: slide 2nd card in horizontal card grid over 1st card
    if style_mode == 0 and viewport == "desktop":
        for grid in card_grids:
            if not grid.get("is_horizontal"):
                continue
            children = list(grid.get("child_selectors") or [])
            if len(children) >= 2:
                target = children[1] if children[1] not in reserved else (children[2] if len(children) >= 3 and children[2] not in reserved else None)
                if target is not None:
                    css = f"{target} {{ margin-left: -136px; position: relative; z-index: 2; }}"
                    inv = CSSPatch(
                        selector=target,
                        declarations={
                            "margin-left": "0px",
                            "position": "static",
                            "z-index": "auto",
                        },
                    )
                    return _SingleDelta(
                        category="element_overlap_collision",
                        css_rules=css,
                        inverse_patches=(inv,),
                        target_selectors=(target,),
                        reserved_selectors=(target,),
                        description=f"Pulled {target} left by -136px to collide with its sibling card.",
                    )

    # Variant 1 (and mobile default): pull div.pc-actions upward onto the preceding hero copy
    actions_sel = prim_cta["parent_selector"] if (prim_cta and prim_cta.get("parent_selector")) else "div.pc-actions"
    if actions_sel not in reserved and "viewport_cta_below_fold_or_cut" not in active:
        orig_mt = int(round(float(prim_cta.get("parent_margin_top", 20)))) if prim_cta else 20
        actions_top = float((prim_cta.get("parent_rect") or {}).get("top", 340)) if prim_cta else 340.0
        header_bot = float((dom.get("header") or {}).get("rect", {}).get("bottom", 68))
        # Compute safe negative margin so actions collide cleanly with copy above without touching header
        max_pull = max(44, int(actions_top - header_bot - 18))
        pull_px = min(56, max_pull)
        css = f"{actions_sel} {{ margin-top: -{pull_px}px; position: relative; z-index: 2; }}"
        inv = CSSPatch(
            selector=actions_sel,
            declarations={
                "margin-top": f"{max(16, orig_mt)}px",
                "position": "static",
                "z-index": "auto",
            },
        )
        return _SingleDelta(
            category="element_overlap_collision",
            css_rules=css,
            inverse_patches=(inv,),
            target_selectors=(actions_sel,),
            reserved_selectors=(actions_sel,),
            description=f"Pulled {actions_sel} upward by -{pull_px}px colliding into hero text.",
        )

    # Fallback: pull first hero paragraph up into h1
    body_ps: list[dict[str, Any]] = list(dom.get("body_ps") or [])
    p_sel = body_ps[0]["selector"] if body_ps else "main p"
    css = f"{p_sel} {{ margin-top: -48px; position: relative; z-index: 2; }}"
    inv = CSSPatch(
        selector=p_sel,
        declarations={"margin-top": "0px", "position": "static", "z-index": "auto"},
    )
    return _SingleDelta(
        category="element_overlap_collision",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(p_sel,),
        reserved_selectors=(p_sel,),
        description=f"Pulled {p_sel} upward by -48px colliding into the headline.",
    )


def _delta_wcag_contrast_fail(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    style_mode = abs(int(variant)) % 3
    body_ps: list[dict[str, Any]] = list(dom.get("body_ps") or [])
    prim_cta = dom.get("primary_cta")
    h1 = dom.get("h1")

    # Pick element based on variant while avoiding selectors reserved by other active mutators
    candidates: list[tuple[str, dict[str, Any], float]] = []
    if style_mode == 0:
        for p in body_ps:
            candidates.append(("p", p, 2.05))
        if prim_cta:
            candidates.append(("cta", prim_cta, 1.95))
        if h1:
            candidates.append(("h1", h1, 1.85))
    elif style_mode == 1:
        if prim_cta:
            candidates.append(("cta", prim_cta, 1.95))
        for p in body_ps:
            candidates.append(("p", p, 2.05))
        if h1:
            candidates.append(("h1", h1, 1.85))
    else:
        if h1:
            candidates.append(("h1", h1, 1.85))
        for p in body_ps:
            candidates.append(("p", p, 2.05))
        if prim_cta:
            candidates.append(("cta", prim_cta, 1.95))

    chosen_info: dict[str, Any] | None = None
    target_cr = 2.0
    for kind, info, cr in candidates:
        sel = info["selector"]
        if sel in reserved:
            continue
        if kind == "cta" and "material_or_palette_clash" in active:
            continue
        if kind == "h1" and "typography_hierarchy_collapse" in active:
            continue
        chosen_info = info
        target_cr = cr
        break

    if chosen_info is None and candidates:
        _, chosen_info, target_cr = candidates[0]

    assert chosen_info is not None, "No visible text target found for wcag_contrast_fail"
    sel = chosen_info["selector"]
    bg_rgb = _parse_rgb(chosen_info.get("bg_rgb"), default=_parse_rgb(dom["root_bg"]["rgb"]))
    orig_fg = chosen_info.get("color_hex")
    bad_fg = _pick_low_contrast_hex(bg_rgb, target_ratio=target_cr)
    good_fg = _pick_high_contrast_hex(bg_rgb, prefer_hex=orig_fg, min_ratio=5.5)

    css = f"{sel} {{ color: {bad_fg}; }}"
    inv = CSSPatch(selector=sel, declarations={"color": good_fg})
    return _SingleDelta(
        category="wcag_contrast_fail",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(sel,),
        reserved_selectors=(sel,),
        description=f"Washed out {sel} foreground to {bad_fg} (~{target_cr:.1f}:1 contrast).",
    )


def _delta_touch_target_under_44px(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    style_mode = abs(int(variant)) % 2
    sec_cta = dom.get("secondary_cta")
    prim_cta = dom.get("primary_cta")
    controls: list[dict[str, Any]] = list(dom.get("interactive_controls") or [])

    target: dict[str, Any] | None = None
    if style_mode == 0:
        for cand in (sec_cta, prim_cta):
            if cand and cand["selector"] not in reserved:
                target = cand
                break
    else:
        for cand in (prim_cta, sec_cta):
            if cand and cand["selector"] not in reserved:
                target = cand
                break

    if target is None:
        target = next((c for c in controls if not c.get("in_header") and c["selector"] not in reserved), None)
    if target is None and controls:
        target = controls[0]

    sel = target["selector"] if target else "button.pc-btn-primary"
    orig_pad = str((target or {}).get("padding") or "12px 18px")
    orig_fs = int(round(float((target or {}).get("font_size") or 15)))

    # Keep overflow: visible so shrinking to height 24px never triggers text_clipping_truncation!
    css = (
        f"{sel} {{ min-width: 24px; min-height: 24px; height: 24px; "
        f"padding: 2px 8px; font-size: 11px; line-height: 1.2; overflow: visible; }}"
    )
    inv = CSSPatch(
        selector=sel,
        declarations={
            "min-width": "48px",
            "min-height": "48px",
            "width": "auto",
            "height": "auto",
            "padding": orig_pad,
            "font-size": f"{max(14, orig_fs)}px",
        },
    )
    return _SingleDelta(
        category="touch_target_under_44px",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(sel,),
        reserved_selectors=(sel,),
        description=f"Shrank mobile interactive control {sel} to 24px height (< 44px floor).",
    )


def _delta_nav_wrap_break(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    nav = dom.get("nav")
    raw_nav_sel = nav["selector"] if nav else "header nav"
    # Qualify bare "nav" to "header nav" so specificity matches/beats `header nav { flex-wrap: nowrap; }`
    nav_sel = "header nav" if raw_nav_sel == "nav" else raw_nav_sel
    style_mode = abs(int(variant)) % 2

    if style_mode == 0:
        # Constrain nav container width and allow wrapping onto 2+ rows
        css = f"{nav_sel} {{ flex-wrap: wrap; max-width: 115px; }}"
        inv = CSSPatch(
            selector=nav_sel,
            declarations={"flex-wrap": "nowrap", "max-width": "none"},
        )
        return _SingleDelta(
            category="nav_wrap_break",
            css_rules=css,
            inverse_patches=(inv,),
            target_selectors=(nav_sel,),
            reserved_selectors=(nav_sel,),
            description=f"Constrained {nav_sel} to 115px with flex-wrap:wrap forcing multi-row nav.",
        )

    # Variant 1: force short nav pill labels onto 2 lines (keeping min-width >= 46px for mobile touch!)
    link_sel = f"{nav_sel} a"
    css = (
        f"{link_sel} {{ white-space: normal; width: 46px; min-width: 46px; "
        f"padding: 4px 11px; word-break: break-all; line-height: 1.15; text-align: center; }}"
    )
    inv = CSSPatch(
        selector=link_sel,
        declarations={
            "white-space": "nowrap",
            "width": "auto",
            "word-break": "normal",
            "padding": "0px 12px",
        },
    )
    return _SingleDelta(
        category="nav_wrap_break",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(link_sel, nav_sel),
        reserved_selectors=(nav_sel, link_sel),
        description=f"Forced short nav labels in {link_sel} to wrap onto two lines.",
    )


def _delta_z_index_occlusion(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    style_mode = abs(int(variant)) % 2
    header = dom.get("header")
    main = dom.get("main")
    h1 = dom.get("h1")

    # If composed with nav_wrap_break or viewport_cta_below_fold_or_cut, use floating banner variant!
    force_banner = (
        "viewport_cta_below_fold_or_cut" in active
        or "nav_wrap_break" in active
        or (header and header["selector"] in reserved)
    )
    if style_mode == 0 and not force_banner and header and h1:
        header_sel = header["selector"]
        header_h = float(header["rect"]["height"])
        h1_top = float(h1["rect"]["top"])
        h1_h = float(h1["rect"]["height"])

        # Switching header from sticky -> fixed removes it from normal flow so <main> rises by header_h.
        # Position the fixed header directly over the lower/middle portion of h1 BELOW the clean header zone
        # (top >= header_h + 6) so the occluded intersection pixels differ strongly from the clean render!
        h1_after_fixed_top = max(0.0, h1_top - header_h)
        h1_after_fixed_bot = h1_after_fixed_top + h1_h
        fixed_top = int(round(max(header_h + 6.0, min(h1_after_fixed_top + 6.0, h1_after_fixed_bot - 22.0))))
        if fixed_top + 16 < h1_after_fixed_bot:
            css_vars = dom.get("css_vars") or {}
            root_luma = float(dom["root_bg"]["luma"])
            orig_hdr_bg = str(header.get("bg_hex") or dom["root_bg"]["hex"])
            tinted_hdr_bg = css_vars.get("--surface-alt") or ("#e5e7eb" if root_luma >= 0.4 else "#1e293b")
            css = (
                f"{header_sel} {{ position: fixed; top: {fixed_top}px; left: 0; right: 0; "
                f"z-index: 999; background-color: {tinted_hdr_bg}; box-shadow: 0 6px 20px rgba(0, 0, 0, 0.14); }}"
            )
            inv = CSSPatch(
                selector=header_sel,
                declarations={
                    "position": "sticky",
                    "top": "0px",
                    "background-color": orig_hdr_bg,
                    "box-shadow": "none",
                },
            )
            return _SingleDelta(
                category="z_index_occlusion",
                css_rules=css,
                inverse_patches=(inv,),
                target_selectors=(header_sel, h1["selector"]),
                reserved_selectors=(header_sel,),
                description=f"Fixed {header_sel} dropped to top:{fixed_top}px directly occluding {h1['selector']}.",
            )

    # Variant 1 (and fallback): floating fixed banner directly over h1; inverse restores position:static at top of <main>
    header_h = float(header["rect"]["height"]) if header else 68.0
    h1_top = float(h1["rect"]["top"]) if h1 else (header_h + 48.0)
    banner_top = int(max(header_h + 4.0, round(h1_top + 4.0)))
    css_vars = dom.get("css_vars") or {}
    root_luma = float(dom["root_bg"]["luma"])
    bg_hex = css_vars.get("--surface-alt") or ("#eef2f6" if root_luma >= 0.4 else "#1f2937")
    fg_hex = _pick_high_contrast_hex(_parse_rgb(bg_hex), prefer_hex=css_vars.get("--ink"), min_ratio=6.0)
    border_hex = css_vars.get("--border") or ("#cbd5e1" if root_luma >= 0.4 else "#334155")

    banner_html = (
        '<div class="pc-floating-banner" role="region" aria-label="Service announcement">'
        "Scheduled infrastructure maintenance window this Sunday at 02:00 UTC."
        "</div>"
    )
    css = (
        f"div.pc-floating-banner {{ position: fixed; top: {banner_top}px; left: 24px; right: 24px; "
        f"z-index: 999; padding: 16px 20px; background-color: {bg_hex}; color: {fg_hex}; "
        f"border: 1px solid {border_hex}; border-radius: 8px; font-size: 14px; font-weight: 600; "
        f"line-height: 1.4; margin-bottom: 16px; }}"
    )
    inv = CSSPatch(
        selector="div.pc-floating-banner",
        declarations={
            "position": "static",
            "top": "auto",
            "left": "auto",
            "right": "auto",
            "z-index": "auto",
        },
    )
    return _SingleDelta(
        category="z_index_occlusion",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=("div.pc-floating-banner",),
        html_injections=(("after_main_open", banner_html),),
        reserved_selectors=("div.pc-floating-banner",),
        description=f"Floating fixed banner at top:{banner_top}px occludes primary hero heading.",
    )


def _delta_broken_or_unmatted_image(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    img = dom.get("hero_img")
    img_sel = img["selector"] if img else "img.pc-visual"
    style_mode = abs(int(variant)) % 2

    if style_mode == 0:
        # Preserve original vertical height while squeezing width to ~42% under object-fit: fill!
        # Guarantees >130% aspect distortion and massive pixel MAE with 0px vertical layout shift
        # (so mobile fold_text_chars never jumps on repair).
        orig_w = float((img or {}).get("rect", {}).get("width", 520 if viewport == "desktop" else 358))
        orig_h = float((img or {}).get("rect", {}).get("height", 325 if viewport == "desktop" else 224))
        squeezed_w = max(84, int(round(orig_w * 0.42)))
        keep_h = max(84, int(round(orig_h)))
        css = f"{img_sel} {{ object-fit: fill; width: {squeezed_w}px; height: {keep_h}px; }}"
        inv = CSSPatch(
            selector=img_sel,
            declarations={"object-fit": "cover", "width": "100%", "height": "auto"},
        )
        return _SingleDelta(
            category="broken_or_unmatted_image",
            css_rules=css,
            inverse_patches=(inv,),
            target_selectors=(img_sel,),
            reserved_selectors=(img_sel,),
            description=f"Squeezed {img_sel} to {squeezed_w}x{keep_h}px with object-fit:fill causing aspect distortion.",
        )

    # Variant 1: stark unmatted solid box matte (pure black on light surface, pure white on dark surface)
    parent_luma = float((img or {}).get("parent_bg_luma", dom["root_bg"]["luma"]))
    matte_hex = "#000000" if parent_luma >= 0.48 else "#ffffff"
    orig_br = str((img or {}).get("border_radius") or "12px")
    if orig_br in ("0", "0px"):
        orig_br = "12px"
    css = (
        f"{img_sel} {{ background-color: {matte_hex}; padding: 18px; "
        f"border: 2px solid {matte_hex}; border-radius: 0px; object-fit: cover; box-sizing: border-box; }}"
    )
    inv = CSSPatch(
        selector=img_sel,
        declarations={
            "background-color": "transparent",
            "padding": "0px",
            "border": "none",
            "border-radius": orig_br,
        },
    )
    return _SingleDelta(
        category="broken_or_unmatted_image",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(img_sel,),
        reserved_selectors=(img_sel,),
        description=f"Wrapped {img_sel} in an unmatted {matte_hex} rectangular box seam.",
    )


def _delta_baseline_grid_misalignment(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    rows: list[dict[str, Any]] = list(dom.get("horizontal_rows") or [])
    eligible_rows: list[dict[str, Any]] = []
    for row in rows:
        kids = list(row.get("children") or [])
        if len(kids) < 2:
            continue
        if row.get("is_nav") and "nav_wrap_break" in active:
            continue
        if "pc-actions" in row["selector"] and "viewport_cta_below_fold_or_cut" in active:
            continue
        eligible_rows.append(row)

    chosen_row: dict[str, Any] | None = None
    if eligible_rows:
        idx = abs(int(variant)) % len(eligible_rows)
        # Try preferred variant index first, then scan others for an unreserved child
        for offset in range(len(eligible_rows)):
            cand = eligible_rows[(idx + offset) % len(eligible_rows)]
            if any(ch["selector"] not in reserved for ch in cand["children"][1:]):
                chosen_row = cand
                break
        if chosen_row is None:
            chosen_row = eligible_rows[0]

    if chosen_row is not None:
        kids = chosen_row["children"]
        target_child = next((c for c in kids[1:] if c["selector"] not in reserved), kids[1])
        target_sel = target_child["selector"]
        is_nav = bool(chosen_row.get("is_nav"))
        is_grid = bool(chosen_row.get("is_grid"))
        align_items = str(chosen_row.get("align_items") or "normal")

        if is_nav:
            # Stay <= 14px so nav_wrap_break (threshold > 14px) does NOT falsely trigger!
            css = f"{target_sel} {{ transform: translateY(11px); }}"
            inv = CSSPatch(
                selector=target_sel,
                declarations={"margin-top": "0px", "transform": "none"},
            )
            return _SingleDelta(
                category="baseline_grid_misalignment",
                css_rules=css,
                inverse_patches=(inv,),
                target_selectors=(target_sel,),
                reserved_selectors=(target_sel,),
                description=f"Shifted nav item {target_sel} down by 11px off shared horizontal baseline.",
            )

        if is_grid and align_items != "center":
            css = f"{target_sel} {{ margin-top: 22px; }}"
            inv = CSSPatch(
                selector=target_sel,
                declarations={"margin-top": "0px", "transform": "none", "align-self": "stretch"},
            )
            return _SingleDelta(
                category="baseline_grid_misalignment",
                css_rules=css,
                inverse_patches=(inv,),
                target_selectors=(target_sel,),
                reserved_selectors=(target_sel,),
                description=f"Shifted sibling grid card {target_sel} down by 22px breaking row baseline.",
            )

        # Flex row with align-items: center (e.g., .pc-actions, .pc-pill-row): translateY shifts both top & cy cleanly
        shift = 15 if viewport == "mobile" else 18
        css = f"{target_sel} {{ transform: translateY({shift}px); }}"
        inv = CSSPatch(
            selector=target_sel,
            declarations={"margin-top": "0px", "transform": "none", "align-self": "auto"},
        )
        return _SingleDelta(
            category="baseline_grid_misalignment",
            css_rules=css,
            inverse_patches=(inv,),
            target_selectors=(target_sel,),
            reserved_selectors=(target_sel,),
            description=f"Shifted flex sibling {target_sel} vertically by {shift}px breaking row alignment.",
        )

    # Static fallback
    target_sel = "section.pc-grid > article.pc-card:nth-of-type(2)"
    css = f"{target_sel} {{ margin-top: 22px; }}"
    inv = CSSPatch(
        selector=target_sel,
        declarations={"margin-top": "0px", "transform": "none", "align-self": "stretch"},
    )
    return _SingleDelta(
        category="baseline_grid_misalignment",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(target_sel,),
        reserved_selectors=(target_sel,),
        description=f"Shifted {target_sel} down by 22px off grid baseline.",
    )


def _delta_viewport_cta_below_fold_or_cut(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    vh = float(dom["vh"])
    cta = dom.get("primary_cta")
    bottom_nav_h = float(dom.get("bottom_nav_height", 0.0))

    actions_sel = cta["parent_selector"] if (cta and cta.get("parent_selector")) else "div.pc-actions"
    cta_top = float(cta["rect"]["top"]) if cta else 360.0
    cta_h = float(cta["rect"]["height"]) if cta else 48.0
    orig_mt = int(round(float(cta.get("parent_margin_top", 20)))) if cta else 20

    # Account for nav wrap growth and centered hero-column slack (when growing left column removes align-items:center offset)
    nav_growth = 44.0 if "nav_wrap_break" in active else 0.0
    col_slack = float(cta.get("col_slack", 0.0)) if cta else 0.0

    # Keep top ~22px of CTA visible at the bottom fold edge so bbox_mae inside the sliced CTA is huge!
    # When a fixed bottom tab bar exists, elevate div.pc-actions above the bottom bar (z-index: 40)
    # so the CTA is sliced cleanly across y=vh without colliding into z_index_occlusion!
    slice_visible = 24.0 if (abs(int(variant)) % 2 == 0) else 16.0
    desired_top = vh - min(slice_visible, max(14.0, cta_h * 0.45))

    delta_px = max(120, int(round((desired_top - (cta_top + nav_growth)) + orig_mt + col_slack)))
    if bottom_nav_h > 0:
        css = f"{actions_sel} {{ margin-top: {delta_px}px; position: relative; z-index: 40; }}"
        inv = CSSPatch(
            selector=actions_sel,
            declarations={
                "margin-top": f"{max(12, orig_mt)}px",
                "padding-top": "0px",
                "position": "static",
                "z-index": "auto",
            },
        )
    else:
        css = f"{actions_sel} {{ margin-top: {delta_px}px; }}"
        inv = CSSPatch(
            selector=actions_sel,
            declarations={"margin-top": f"{max(12, orig_mt)}px", "padding-top": "0px"},
        )
    return _SingleDelta(
        category="viewport_cta_below_fold_or_cut",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(actions_sel, cta["selector"] if cta else "button.pc-btn-primary"),
        reserved_selectors=(actions_sel,),
        description=f"Inflated {actions_sel} margin-top to {delta_px}px slicing primary CTA across fold.",
    )


def _delta_ai_slop_card_or_badge_confetti(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    style_mode = abs(int(variant)) % 3
    cards: list[dict[str, Any]] = list(dom.get("cards") or [])
    hero = dom.get("hero_section")

    # Variant 2: injected decorative badge confetti strip right before <h1>
    if style_mode == 2:
        strip_html = (
            '<div class="status-strip" data-decorative="true">'
            '<span class="slop-badge">[SYS_READY]</span>'
            '<span class="slop-badge">[AI_ONLINE]</span>'
            '<span class="slop-badge">01 / LIVE</span>'
            '<span class="slop-badge">PRO</span>'
            '<span class="slop-badge">NEURAL</span>'
            '<span class="slop-badge">v4.2</span>'
            "</div>"
        )
        css = (
            "div.status-strip { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 0 0 12px; }\n"
            "div.status-strip .slop-badge { display: inline-block; padding: 3px 9px; border-radius: 999px; "
            "font-size: 11px; font-weight: 700; line-height: 1.3; background: #ede9fe; color: #4c1d95; "
            "border: 1px solid #c4b5fd; }"
        )
        inv = CSSPatch(selector="div.status-strip", declarations={"display": "none"})
        return _SingleDelta(
            category="ai_slop_card_or_badge_confetti",
            css_rules=css,
            inverse_patches=(inv,),
            target_selectors=("div.status-strip",),
            html_injections=(("before_h1", strip_html),),
            reserved_selectors=("div.status-strip",),
            description="Injected decorative AI micro-label badge confetti strip above hero headline.",
        )

    # Pick an in-fold card (or hero section on mobile if cards are below fold)
    target_card = next((c for c in cards if c["selector"] not in reserved), None)
    if target_card is None and cards:
        target_card = cards[0]

    if style_mode == 1 and target_card is not None:
        # Variant 1: thick colored left accent border stripe on rounded card (+ left padding shift for clear pixel MAE)
        sel = target_card["selector"]
        orig_border = str(target_card.get("border_color_hex") or "#d4d4d8")
        orig_pl = int(round(float(target_card.get("padding_left", 24))))
        css = (
            f"{sel} {{ border-left: 7px solid #8b5cf6; border-radius: 12px; "
            f"padding-left: {orig_pl + 14}px; }}"
        )
        inv = CSSPatch(
            selector=sel,
            declarations={
                "border-left-width": "1px",
                "border-left-color": orig_border,
                "padding-left": f"{orig_pl}px",
            },
        )
        return _SingleDelta(
            category="ai_slop_card_or_badge_confetti",
            css_rules=css,
            inverse_patches=(inv,),
            target_selectors=(sel,),
            reserved_selectors=(sel,),
            description=f"Added thick purple left accent stripe on rounded card {sel}.",
        )

    # Variant 0: purple-indigo neon glow halo + purple AI gradient on card or hero container
    sel = target_card["selector"] if target_card is not None else (hero["selector"] if hero else "main > section")
    css = (
        f"{sel} {{ box-shadow: 0 0 36px rgba(139, 92, 246, 0.72); "
        f"background-image: linear-gradient(135deg, #6366f1, #a855f7); }}"
    )
    inv = CSSPatch(
        selector=sel,
        declarations={"box-shadow": "none", "background-image": "none"},
    )
    return _SingleDelta(
        category="ai_slop_card_or_badge_confetti",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(sel,),
        reserved_selectors=(sel,),
        description=f"Applied purple AI gradient and neon glow aura to {sel}.",
    )


def _delta_typography_hierarchy_collapse(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    style_mode = abs(int(variant)) % 2
    h1 = dom.get("h1")
    body_ps: list[dict[str, Any]] = list(dom.get("body_ps") or [])

    if style_mode == 0 and h1 and h1["selector"] not in reserved:
        sel = h1["selector"]
        orig_fs = int(round(float(h1.get("font_size", 40 if viewport == "desktop" else 30))))
        restore_fs = max(32, orig_fs) if viewport == "desktop" else max(28, min(36, orig_fs))
        css = f"{sel} {{ font-size: 16px; font-weight: 400; line-height: 1.45; }}"
        inv = CSSPatch(
            selector=sel,
            declarations={
                "font-size": f"{restore_fs}px",
                "font-weight": "700",
                "line-height": "1.15",
            },
        )
        return _SingleDelta(
            category="typography_hierarchy_collapse",
            css_rules=css,
            inverse_patches=(inv,),
            target_selectors=(sel,),
            reserved_selectors=(sel,),
            description=f"Flattened {sel} to 16px regular collapsing heading-to-body scale to 1.0x.",
        )

    # Variant 1: crush primary body paragraph font-size, line-height, and tracking
    p_target = next((p for p in body_ps if p["selector"] not in reserved), None)
    if p_target is None and body_ps:
        p_target = body_ps[0]
    sel = p_target["selector"] if p_target else "main p"
    css = f"{sel} {{ font-size: 11px; line-height: 1.05; letter-spacing: -0.04em; }}"
    inv = CSSPatch(
        selector=sel,
        declarations={"font-size": "16px", "line-height": "1.55", "letter-spacing": "0em"},
    )
    return _SingleDelta(
        category="typography_hierarchy_collapse",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(sel,),
        reserved_selectors=(sel,),
        description=f"Crushed {sel} prose to 11px / 1.05 line-height / -0.04em tracking.",
    )


def _delta_cramped_spacing_or_dead_void(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    style_mode = abs(int(variant)) % 2
    cards: list[dict[str, Any]] = list(dom.get("cards") or [])
    card_grids: list[dict[str, Any]] = list(dom.get("card_grids") or [])
    vh = float(dom["vh"])

    # Variant 0: crush in-fold card padding to 2px and multi-card grid gap to 0px
    if style_mode == 0 and cards:
        card_sels = [c["selector"] for c in cards if c["selector"] not in reserved]
        if not card_sels:
            card_sels = [cards[0]["selector"]]
        target_card = cards[0]
        # Mutate the first unreserved card cleanly (plus its parent grid gap if present and unreserved)
        c_sel = card_sels[0]
        orig_pad = str(target_card.get("padding") or "24px")
        css_parts = [f"{c_sel} {{ padding: 2px; }}"]
        inv_patches: list[CSSPatch] = [CSSPatch(selector=c_sel, declarations={"padding": orig_pad})]
        targets = [c_sel]

        grid = next((g for g in card_grids if g["selector"] not in reserved), None)
        if grid is not None:
            g_sel = grid["selector"]
            orig_gap = str(grid.get("gap") or "20px")
            css_parts.append(f"{g_sel} {{ gap: 0px; }}")
            inv_patches.append(CSSPatch(selector=g_sel, declarations={"gap": orig_gap}))
            targets.append(g_sel)

        return _SingleDelta(
            category="cramped_spacing_or_dead_void",
            css_rules="\n".join(css_parts),
            inverse_patches=tuple(inv_patches),
            target_selectors=tuple(targets),
            reserved_selectors=tuple(targets),
            description=f"Crushed card padding on {c_sel} to 2px (and grid gap to 0px).",
        )

    # Variant 1 (or fallback when no cards in fold): inject visible blank dead-void spacer AFTER CTA
    # so primary CTA remains cleanly above the fold (zero collateral viewport_cta_below_fold_or_cut!).
    spacer_h = int(round(vh * 0.48))
    hero = dom.get("hero_section")
    hero_bot = float(hero["rect"]["bottom"]) if hero else 480.0
    cta = dom.get("primary_cta")
    cta_bot = float(cta["rect"]["bottom"]) if cta else 380.0

    # Choose insertion anchor guaranteeing >= 46% of viewport height is occupied by the visible blank spacer
    if vh - hero_bot >= vh * 0.48:
        anchor = "after_hero_section"
    elif cta_bot <= vh * 0.52:
        anchor = "after_pc_actions"
    else:
        anchor = "after_hero_section"

    spacer_html = '<div class="pc-void-spacer"></div>'
    css = f"div.pc-void-spacer {{ width: 100%; height: {spacer_h}px; min-height: {spacer_h}px; }}"
    inv = CSSPatch(
        selector="div.pc-void-spacer",
        declarations={"height": "16px", "min-height": "0px"},
    )
    return _SingleDelta(
        category="cramped_spacing_or_dead_void",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=("div.pc-void-spacer",),
        html_injections=((anchor, spacer_html),),
        reserved_selectors=("div.pc-void-spacer",),
        description=f"Injected {spacer_h}px blank dead-void spacer below hero actions.",
    )


def _delta_material_or_palette_clash(
    dom: dict[str, Any],
    viewport: ViewportKind,
    variant: int,
    reserved: set[str],
    active: set[str],
) -> _SingleDelta:
    style_mode = abs(int(variant)) % 3
    root_info = dom["root_bg"]
    root_luma = float(root_info["luma"])
    is_blue_root = bool(root_info.get("is_blue_root", False))
    prim_cta = dom.get("primary_cta")
    sec_cta = dom.get("secondary_cta")
    cards: list[dict[str, Any]] = list(dom.get("cards") or [])
    main = dom.get("main")
    css_vars = dom.get("css_vars") or {}

    # Variant 0: default Tailwind blue (#2563eb) CTA on non-blue palette
    if style_mode == 0 and not is_blue_root:
        cta_target = None
        for cand in (prim_cta, sec_cta):
            if cand and cand["selector"] not in reserved:
                cta_target = cand
                break
        if cta_target is not None:
            sel = cta_target["selector"]
            orig_bg = str(cta_target.get("bg_hex") or ("#18181b" if root_luma >= 0.4 else "#e2e8f0"))
            orig_fg = _pick_high_contrast_hex(
                _parse_rgb(orig_bg),
                prefer_hex=cta_target.get("color_hex"),
                min_ratio=5.0,
            )
            orig_border = str(cta_target.get("border_color_hex") or orig_bg)
            css = f"{sel} {{ background-color: #2563eb; color: #ffffff; border-color: #2563eb; }}"
            inv = CSSPatch(
                selector=sel,
                declarations={
                    "background-color": orig_bg,
                    "color": orig_fg,
                    "border-color": orig_border,
                },
            )
            return _SingleDelta(
                category="material_or_palette_clash",
                css_rules=css,
                inverse_patches=(inv,),
                target_selectors=(sel,),
                reserved_selectors=(sel,),
                description=f"Replaced {sel} accent with clashing Tailwind default blue (#2563eb).",
            )

    # Variant 2: unframed harsh jet-black slab on light page (rootLuma > 0.80)
    if style_mode == 2 and root_luma > 0.80 and cards:
        card = next((c for c in cards if c["selector"] not in reserved and c["width"] >= 160 and c["height"] >= 64), None)
        if card is not None:
            sel = card["selector"]
            orig_bg = str(card.get("bg_hex") or "#ffffff")
            orig_border = str(card.get("border_color_hex") or "#d4d4d8")
            orig_br = str(card.get("border_radius") or "12px")
            orig_ink = css_vars.get("--ink") or "#18181b"
            orig_muted = css_vars.get("--muted") or "#4b4b52"

            if "--ink" in css_vars:
                css = (
                    f"{sel} {{ background-color: #000000; color: #ffffff; --ink: #ffffff; "
                    f"--muted: #e4e4e7; border-radius: 0px; border-color: #000000; }}"
                )
                inv = CSSPatch(
                    selector=sel,
                    declarations={
                        "background-color": orig_bg,
                        "color": orig_ink,
                        "--ink": orig_ink,
                        "--muted": orig_muted,
                        "border-radius": orig_br,
                        "border-color": orig_border,
                    },
                )
                return _SingleDelta(
                    category="material_or_palette_clash",
                    css_rules=css,
                    inverse_patches=(inv,),
                    target_selectors=(sel,),
                    reserved_selectors=(sel,),
                    description=f"Turned {sel} into an unframed jet-black slab on a warm light page.",
                )

            css = (
                f"{sel} {{ background-color: #000000; color: #ffffff; border-radius: 0px; border-color: #000000; }}\n"
                f"{sel} h2, {sel} h3, {sel} p {{ color: #ffffff; }}"
            )
            inv_card = CSSPatch(
                selector=sel,
                declarations={
                    "background-color": orig_bg,
                    "color": orig_ink,
                    "border-radius": orig_br,
                    "border-color": orig_border,
                },
            )
            inv_txt = CSSPatch(
                selector=f"{sel} h2, {sel} h3, {sel} p",
                declarations={"color": orig_ink},
            )
            return _SingleDelta(
                category="material_or_palette_clash",
                css_rules=css,
                inverse_patches=(inv_card, inv_txt),
                target_selectors=(sel,),
                reserved_selectors=(sel,),
                description=f"Turned {sel} into an unframed jet-black slab on a light page.",
            )

    # Variant 1 (and universal fallback on blue-slate/dark roots): tiled CSS blueprint grid backdrop
    hero = dom.get("hero_section")
    target_sel = (
        main["selector"]
        if (main and main["selector"] not in reserved)
        else (hero["selector"] if hero else "main")
    )
    line_rgba = "rgba(37, 99, 235, 0.36)" if root_luma >= 0.4 else "rgba(96, 165, 250, 0.42)"
    css = (
        f"{target_sel} {{ "
        f"background-image: linear-gradient(to right, {line_rgba} 2px, transparent 2px), "
        f"linear-gradient(to bottom, {line_rgba} 2px, transparent 2px); "
        f"background-size: 16px 16px; }}"
    )
    inv = CSSPatch(
        selector=target_sel,
        declarations={"background-image": "none", "background-size": "auto"},
    )
    return _SingleDelta(
        category="material_or_palette_clash",
        css_rules=css,
        inverse_patches=(inv,),
        target_selectors=(target_sel,),
        reserved_selectors=(target_sel,),
        description=f"Painted tiled blueprint grid background across {target_sel}.",
    )


_DELTA_BUILDERS: dict[
    str,
    Callable[[dict[str, Any], ViewportKind, int, set[str], set[str]], _SingleDelta],
] = {
    "horizontal_overflow": _delta_horizontal_overflow,
    "text_clipping_truncation": _delta_text_clipping_truncation,
    "element_overlap_collision": _delta_element_overlap_collision,
    "wcag_contrast_fail": _delta_wcag_contrast_fail,
    "touch_target_under_44px": _delta_touch_target_under_44px,
    "nav_wrap_break": _delta_nav_wrap_break,
    "z_index_occlusion": _delta_z_index_occlusion,
    "broken_or_unmatted_image": _delta_broken_or_unmatted_image,
    "baseline_grid_misalignment": _delta_baseline_grid_misalignment,
    "viewport_cta_below_fold_or_cut": _delta_viewport_cta_below_fold_or_cut,
    "ai_slop_card_or_badge_confetti": _delta_ai_slop_card_or_badge_confetti,
    "typography_hierarchy_collapse": _delta_typography_hierarchy_collapse,
    "cramped_spacing_or_dead_void": _delta_cramped_spacing_or_dead_void,
    "material_or_palette_clash": _delta_material_or_palette_clash,
}


def _make_public_mutator(category: str) -> Callable[..., MutationSpec]:
    def _mutator(
        clean_html: str,
        viewport: ViewportKind = "desktop",
        variant: int = 0,
        dom_info: dict[str, Any] | None = None,
    ) -> MutationSpec:
        return compose_mutations(
            clean_html=clean_html,
            categories=(category,),
            viewport=viewport,
            variant=variant,
            dom_info=dom_info,
        )

    _mutator.__name__ = f"mutate_{category}"
    _mutator.__doc__ = f"Apply controlled '{category}' fault mutation and synthesize inverse CSS fix."
    return _mutator


MUTATOR_REGISTRY: dict[str, Callable[..., MutationSpec]] = {
    cat: _make_public_mutator(cat) for cat in ALL_CATEGORIES
}

assert len(MUTATOR_REGISTRY) == 14
assert set(MUTATOR_REGISTRY.keys()) == set(ALL_CATEGORIES)


# ---------------------------------------------------------------------------
# Multi-Fault Composition & Round-Trip Playwright Verification
# ---------------------------------------------------------------------------


def compose_mutations(
    clean_html: str,
    categories: Sequence[str],
    viewport: ViewportKind = "desktop",
    variant: int = 0,
    dom_info: dict[str, Any] | None = None,
) -> MutationSpec:
    """Compose 1..3 fault mutations cleanly onto ``clean_html`` with minimal inverse CSS patches."""
    cats = tuple(categories)
    if not (1 <= len(cats) <= 3):
        raise ValueError(f"Expected 1..3 categories, got {len(cats)}")
    if len(set(cats)) != len(cats):
        raise ValueError(f"Duplicate categories are not allowed: {cats}")
    for cat in cats:
        if not is_valid_category(cat):
            raise ValueError(f"Unknown PixelCritic defect category: {cat!r}")
    if viewport not in ("desktop", "mobile"):
        raise ValueError(f"viewport must be 'desktop' or 'mobile', got {viewport!r}")

    dom = dom_info if dom_info is not None else _build_static_dom_info(clean_html, viewport)
    active = set(cats)
    reserved: set[str] = set()

    deltas: list[_SingleDelta] = []
    for idx, cat in enumerate(cats):
        builder = _DELTA_BUILDERS[cat]
        delta = builder(dom, viewport, variant, reserved, active)
        deltas.append(delta)
        reserved.update(delta.reserved_selectors)

    mutated_html = clean_html
    if viewport == "mobile" and "horizontal_overflow" in active:
        mutated_html = _ensure_mobile_viewport_min_scale(mutated_html)
    for delta in deltas:
        for anchor, snippet in delta.html_injections:
            mutated_html = _apply_html_injection(mutated_html, anchor, snippet)

    combined_css = "\n".join(d.css_rules for d in deltas if d.css_rules.strip())
    mutated_html = _inject_style_block(mutated_html, combined_css)

    inverse_patches: list[CSSPatch] = []
    patch_categories: list[str] = []
    target_selectors: list[str] = []
    descriptions: list[str] = []

    for delta in deltas:
        for patch in delta.inverse_patches:
            inverse_patches.append(patch)
            patch_categories.append(delta.category)
        for sel in delta.target_selectors:
            if sel not in target_selectors:
                target_selectors.append(sel)
        if delta.description:
            descriptions.append(delta.description)

    return MutationSpec(
        categories=cats,
        viewport=viewport,
        mutated_html=mutated_html,
        inverse_patches=inverse_patches,
        target_selectors=target_selectors,
        variant=variant,
        descriptions=tuple(descriptions),
        patch_categories=tuple(patch_categories),
    )


def apply_and_verify_mutation(
    pool: BrowserPool,
    clean_html: str,
    categories: Sequence[str],
    viewport: ViewportKind = "desktop",
    variant: int = 0,
    min_mae: float = 3.5,
) -> MutationResult:
    """Execute full round-trip Playwright verification of 1..3 mutations on a single warm page."""
    cats = tuple(categories)
    if not (1 <= len(cats) <= 3):
        raise ValueError(f"Expected 1..3 categories, got {len(cats)}")
    if len(set(cats)) != len(cats):
        raise ValueError(f"Duplicate categories are not allowed: {cats}")
    for cat in cats:
        if not is_valid_category(cat):
            raise ValueError(f"Unknown PixelCritic defect category: {cat!r}")
    if viewport not in ("desktop", "mobile"):
        raise ValueError(f"viewport must be 'desktop' or 'mobile', got {viewport!r}")

    def _run(page: Page) -> MutationResult:
        # 1. Render clean HTML and confirm zero baseline defects
        pool.load_html(page, clean_html, wait_ms=20)
        clean_snap = detect_defects(page, viewport=viewport)
        if len(clean_snap.defects) > 0:
            return MutationResult(
                categories=cats,
                viewport=viewport,
                mutated_html=clean_html,
                inverse_patches=[],
                target_selectors=[],
                detected_defects=list(clean_snap.defects),
                bbox_maes={},
                verification=None,
                verified=False,
                variant=variant,
                baseline_defect_count=len(clean_snap.defects),
                failure_reason=f"Clean seed already has {len(clean_snap.defects)} baseline defect(s)",
            )

        clean_png = page.screenshot(type="png", full_page=False)
        dom_info = inspect_clean_dom(page, viewport=viewport)

        # 2. Compose DOM-aware mutations
        spec = compose_mutations(
            clean_html=clean_html,
            categories=cats,
            viewport=viewport,
            variant=variant,
            dom_info=dom_info,
        )

        # 3. Load mutated HTML on the SAME warm worker page
        pool.load_html(page, spec.mutated_html, wait_ms=20)
        mutated_snap = detect_defects(
            page,
            viewport=viewport,
            extra_selectors=spec.target_selectors,
        )
        mutated_png = page.screenshot(type="png", full_page=False)

        # 4. Verify every requested category fired and compute per-category RGB pixel MAE
        defects_by_cat: dict[str, list[DetectedDefect]] = {}
        for defect in mutated_snap.defects:
            defects_by_cat.setdefault(defect.category, []).append(defect)

        missing_cats = [c for c in cats if c not in defects_by_cat]
        bbox_maes: dict[str, float] = {}
        low_mae_cats: list[str] = []
        for cat in cats:
            cat_defects = defects_by_cat.get(cat, [])
            if not cat_defects:
                bbox_maes[cat] = 0.0
                continue
            per_defect_maes = [
                round(compute_bbox_mae(clean_png, mutated_png, d.bbox_1000), 3)
                for d in cat_defects
            ]
            # Minimum MAE across target defects of `cat` guarantees EVERY target defect exceeds min_mae
            min_cat_mae = min(per_defect_maes)
            bbox_maes[cat] = min_cat_mae
            if min_cat_mae <= min_mae:
                low_mae_cats.append(f"{cat}={min_cat_mae:.2f}")

        # 5. Run in-place Playwright verification of inverse patches
        verification = verify_css_patches_on_page(
            page=page,
            patches=spec.inverse_patches,
            viewport=viewport,
            before_snapshot=mutated_snap,
            target_categories=spec.patch_categories or cats,
        )

        failures: list[str] = []
        if missing_cats:
            failures.append(f"missing_categories={missing_cats}")
        if low_mae_cats:
            failures.append(f"low_bbox_mae({min_mae})={low_mae_cats}")
        if not verification.full_page_fixed:
            failures.append(
                f"full_page_fixed=False(remaining={[d.category for d in verification.remaining_defects]})"
            )
        if not verification.anti_hack.passed:
            failures.append(f"anti_hack={verification.anti_hack.violations}")
        if verification.new_regressions:
            failures.append(
                f"new_regressions={[d.category for d in verification.new_regressions]}"
            )
        if verification.invalid_selectors:
            failures.append(f"invalid_selectors={verification.invalid_selectors}")

        verified = len(failures) == 0
        return MutationResult(
            categories=cats,
            viewport=viewport,
            mutated_html=spec.mutated_html,
            inverse_patches=list(spec.inverse_patches),
            target_selectors=list(spec.target_selectors),
            detected_defects=list(mutated_snap.defects),
            bbox_maes=bbox_maes,
            verification=verification,
            verified=verified,
            variant=variant,
            baseline_defect_count=0,
            failure_reason=None if verified else "; ".join(failures),
        )

    return pool.run(_run, viewport=viewport)


# ---------------------------------------------------------------------------
# Wild Bug CSS Repair Synthesizer (`synthesize_wild_fix_patches`)
# ---------------------------------------------------------------------------

_INSPECT_WILD_DEFECTS_JS: str = r"""
(payload) => {
  const vw = Math.max(1, Math.round(window.innerWidth || document.documentElement.clientWidth || 1440));
  const vh = Math.max(1, Math.round(window.innerHeight || document.documentElement.clientHeight || 900));
  const docEl = document.documentElement;
  const body = document.body;
  const selectors = payload.selectors || [];

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const escCss = (s) => (typeof CSS !== "undefined" && CSS.escape) ? CSS.escape(s) : String(s).replace(/([^\w-])/g, "\\$1");
  const escAttr = (s) => String(s).replace(/\\/g, "\\\\").replace(/"/g, '\\"');

  const parseColor = (str) => {
    if (!str || str === "transparent") return { r: 0, g: 0, b: 0, a: 0 };
    const m = str.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)/i);
    if (m) {
      let a = 1;
      if (m[4] !== undefined) a = m[4].endsWith("%") ? parseFloat(m[4]) / 100 : parseFloat(m[4]);
      return { r: clamp(parseFloat(m[1]), 0, 255), g: clamp(parseFloat(m[2]), 0, 255), b: clamp(parseFloat(m[3]), 0, 255), a: Number.isFinite(a) ? clamp(a, 0, 1) : 1 };
    }
    return { r: 0, g: 0, b: 0, a: 0 };
  };

  const composite = (fg, bg) => {
    const a = fg.a + bg.a * (1 - fg.a);
    if (a <= 0) return { r: 255, g: 255, b: 255, a: 1 };
    return {
      r: (fg.r * fg.a + bg.r * bg.a * (1 - fg.a)) / a,
      g: (fg.g * fg.a + bg.g * bg.a * (1 - fg.a)) / a,
      b: (fg.b * fg.a + bg.b * bg.a * (1 - fg.a)) / a,
      a,
    };
  };

  const relLum = (c) => {
    const lin = (v) => {
      const s = clamp(v, 0, 255) / 255;
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b);
  };

  const effectiveBg = (el) => {
    const layers = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const st = window.getComputedStyle(cur);
      const bg = parseColor(st.backgroundColor);
      const op = parseFloat(st.opacity);
      const effA = bg.a * (Number.isFinite(op) ? clamp(op, 0, 1) : 1);
      if (effA > 0) layers.push({ r: bg.r, g: bg.g, b: bg.b, a: effA });
      if (effA >= 0.999) break;
      cur = cur.parentElement;
    }
    let acc = { r: 255, g: 255, b: 255, a: 1 };
    for (let i = layers.length - 1; i >= 0; i--) acc = composite(layers[i], acc);
    return acc;
  };

  const cleanClasses = (el) => {
    const raw = typeof el.className === "string" ? el.className : (el.getAttribute("class") || "");
    return raw.split(/\s+/).map((c) => c.trim()).filter((c) => /^[a-zA-Z_-][a-zA-Z0-9_-]{0,40}$/.test(c));
  };

  const isUnique = (sel, el) => {
    try {
      const list = document.querySelectorAll(sel);
      return list.length === 1 && list[0] === el;
    } catch (_e) {
      return false;
    }
  };

  const nthPart = (el) => {
    const tag = el.tagName.toLowerCase();
    const p = el.parentElement;
    if (!p) return tag;
    let idx = 0, total = 0;
    for (const ch of p.children) {
      if (ch.tagName === el.tagName) {
        total += 1;
        if (ch === el) idx = total;
      }
    }
    return total <= 1 ? tag : `${tag}:nth-of-type(${idx})`;
  };

  const buildSelector = (el) => {
    if (!el || el === docEl) return "html";
    if (el === body) return "body";
    if (el.id) {
      const s = "#" + escCss(el.id);
      if (isUnique(s, el)) return s;
    }
    const tid = el.getAttribute("data-testid");
    if (tid) {
      const s = `[data-testid="${escAttr(tid)}"]`;
      if (isUnique(s, el)) return s;
    }
    const tag = el.tagName.toLowerCase();
    const cls = cleanClasses(el);
    for (let i = 0; i < Math.min(cls.length, 3); i++) {
      const s = `${tag}.${escCss(cls[i])}`;
      if (isUnique(s, el)) return s;
    }
    const parts = [];
    let cur = el;
    let depth = 0;
    while (cur && cur.nodeType === 1 && cur !== docEl && depth < 10) {
      const cTag = cur.tagName.toLowerCase();
      if (cTag === "body") {
        parts.unshift("body");
        if (isUnique(parts.join(" > "), el)) return parts.join(" > ");
        break;
      }
      const cCls = cleanClasses(cur);
      let seg = nthPart(cur);
      if (cCls.length > 0 && !seg.includes(":nth-of-type")) seg = `${cTag}.${escCss(cCls[0])}`;
      parts.unshift(seg);
      if (isUnique(parts.join(" > "), el)) return parts.join(" > ");
      cur = cur.parentElement;
      depth += 1;
    }
    return parts.join(" > ");
  };

  const rootBg = effectiveBg(body || docEl);
  const bodyFont = window.getComputedStyle(body || docEl).fontFamily || "sans-serif";
  const ps = Array.from(document.querySelectorAll("main p, p"))
    .filter((p) => !p.closest("header, nav, footer") && (p.innerText || "").trim().length >= 20)
    .map((p) => parseFloat(window.getComputedStyle(p).fontSize) || 16)
    .sort((a, b) => a - b);
  const medianBodyFs = ps.length > 0 ? ps[Math.floor(ps.length / 2)] : 16;

  // Find all fixed/sticky/high-z occluders
  const occluders = [];
  for (const el of Array.from(body.querySelectorAll("*"))) {
    const st = window.getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden") continue;
    const pos = st.position;
    const zi = parseInt(st.zIndex, 10);
    const r = el.getBoundingClientRect();
    if (r.width < 12 || r.height < 12) continue;
    if (pos === "fixed" || pos === "sticky" || (pos === "absolute" && Number.isFinite(zi) && zi >= 50)) {
      occluders.push({
        selector: buildSelector(el),
        tag: el.tagName.toLowerCase(),
        position: pos,
        rect: { left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height },
      });
    }
  }

  // Find all overflowing elements beyond viewport width
  const overflowEls = [];
  for (const el of Array.from(body.querySelectorAll("*"))) {
    const st = window.getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden") continue;
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    if (r.right > vw + 2 || r.left < -2) {
      overflowEls.push({
        selector: buildSelector(el),
        tag: el.tagName.toLowerCase(),
        right: r.right,
        left: r.left,
        width: r.width,
        margin_left: parseFloat(st.marginLeft) || 0,
        min_width: parseFloat(st.minWidth) || 0,
        white_space: st.whiteSpace || "normal",
        position: st.position || "static",
      });
    }
  }

  const mainEl = document.querySelector("main");
  const mainInfo = mainEl ? {
    selector: buildSelector(mainEl),
    padding_top: parseFloat(window.getComputedStyle(mainEl).paddingTop) || 0,
    padding_bottom: parseFloat(window.getComputedStyle(mainEl).paddingBottom) || 0,
    margin_top: parseFloat(window.getComputedStyle(mainEl).marginTop) || 0,
  } : null;

  const ctaEl = document.querySelector('[data-primary-cta="true"]') || document.querySelector(".pc-btn-primary, button");
  const ctaRect = ctaEl ? ctaEl.getBoundingClientRect() : null;

  const details = {};
  for (const sel of selectors) {
    let el = null;
    try { el = document.querySelector(sel); } catch (_e) { el = null; }
    if (!el) continue;
    const st = window.getComputedStyle(el);
    const r = el.getBoundingClientRect();
    const bg = effectiveBg(el);
    const parent = el.parentElement;
    const pst = parent ? window.getComputedStyle(parent) : null;

    // Walk ancestors for inflated margin/padding (for viewport_cta_below_fold_or_cut)
    // and for negative margins / absolute positioning / transforms (for element_overlap_collision)
    const inflatedAncestors = [];
    const displacedAncestors = [];
    let cur = el;
    let steps = 0;
    while (cur && cur.nodeType === 1 && cur !== body && cur !== docEl && steps < 6) {
      const cs = window.getComputedStyle(cur);
      const mt = parseFloat(cs.marginTop) || 0;
      const ml = parseFloat(cs.marginLeft) || 0;
      const pt = parseFloat(cs.paddingTop) || 0;
      if (mt > 40 || pt > 60) {
        inflatedAncestors.push({
          selector: buildSelector(cur),
          margin_top: mt,
          padding_top: pt,
        });
      }
      if (mt < -4 || ml < -4 || cs.position === "absolute" || (cs.transform && cs.transform !== "none")) {
        displacedAncestors.push({
          selector: buildSelector(cur),
          margin_top: mt,
          margin_left: ml,
          position: cs.position || "static",
          transform: cs.transform || "none",
        });
      }
      cur = cur.parentElement;
      steps += 1;
    }

    // Check child nav if header
    const childNav = el.tagName.toLowerCase() === "header" ? el.querySelector("nav") : null;
    const parentNav = el.closest("nav");

    details[sel] = {
      tag: el.tagName.toLowerCase(),
      rect: { left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height },
      bg_rgb: [bg.r, bg.g, bg.b],
      bg_luma: relLum(bg),
      opacity: parseFloat(st.opacity),
      display: st.display || "",
      position: st.position || "static",
      overflow_x: st.overflowX || st.overflow || "visible",
      overflow_y: st.overflowY || st.overflow || "visible",
      white_space: st.whiteSpace || "normal",
      scroll_width: el.scrollWidth || 0,
      client_width: el.clientWidth || 0,
      scroll_height: el.scrollHeight || 0,
      client_height: el.clientHeight || 0,
      margin_top: parseFloat(st.marginTop) || 0,
      margin_left: parseFloat(st.marginLeft) || 0,
      padding_top: parseFloat(st.paddingTop) || 0,
      padding_left: parseFloat(st.paddingLeft) || 0,
      font_size: parseFloat(st.fontSize) || 16,
      transform: st.transform || "none",
      object_fit: st.objectFit || "fill",
      natural_width: el.tagName.toLowerCase() === "img" ? (el.naturalWidth || 0) : 0,
      parent_display: pst ? pst.display : "",
      parent_align_items: pst ? (pst.alignItems || "normal") : "normal",
      parent_selector: parent && parent !== body && parent !== docEl ? buildSelector(parent) : null,
      in_header_nav: Boolean(el.closest("header, nav")),
      child_nav_selector: childNav ? buildSelector(childNav) : null,
      parent_nav_selector: parentNav ? buildSelector(parentNav) : null,
      is_decorative: (
        el.getAttribute("data-decorative") === "true" ||
        el.getAttribute("aria-hidden") === "true" ||
        /(?:badge|pill|chip|confetti|slop|status-strip)/i.test(cleanClasses(el).join(" "))
      ),
      inflated_ancestors: inflatedAncestors,
      displaced_ancestors: displacedAncestors,
    };
  }

  return {
    vw,
    vh,
    root_bg_rgb: [rootBg.r, rootBg.g, rootBg.b],
    root_luma: relLum(rootBg),
    body_font: bodyFont,
    median_body_fs: medianBodyFs,
    main: mainInfo,
    cta_bottom: ctaRect ? ctaRect.bottom : 0,
    occluders,
    overflow_els: overflowEls,
    details,
  };
}
"""


def _is_valid_patch_selector(selector: str) -> bool:
    sel = selector.strip()
    if not sel:
        return False
    low = sel.lower()
    if low in _FORBIDDEN_PATCH_ROOTS:
        return False
    try:
        CSSPatch(selector=sel, declarations={"margin-top": "0px"})
        return True
    except Exception:
        return False


def _merge_selector_declarations(
    raw_patches: Sequence[tuple[str, dict[str, str]]],
) -> list[CSSPatch]:
    """Merge declarations targeting the same selector and chunk safely to <= MAX_DECLARATIONS."""
    grouped: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for sel, decls in raw_patches:
        clean_sel = sel.strip()
        if not _is_valid_patch_selector(clean_sel) or not decls:
            continue
        if clean_sel not in grouped:
            grouped[clean_sel] = {}
            order.append(clean_sel)
        grouped[clean_sel].update(decls)

    out: list[CSSPatch] = []
    for sel in order:
        items = list(grouped[sel].items())
        for start in range(0, len(items), MAX_DECLARATIONS):
            chunk = dict(items[start : start + MAX_DECLARATIONS])
            try:
                out.append(CSSPatch(selector=sel, declarations=chunk))
            except Exception:
                continue
    return out


def synthesize_wild_fix_patches(
    page: Page,
    viewport: ViewportKind,
    detected_defects: Sequence[DetectedDefect],
) -> list[CSSPatch]:
    """Deterministically synthesize minimal, non-destructive CSS repair patches on a live wild page."""
    if not detected_defects:
        return []

    defect_selectors = list(dict.fromkeys(d.selector for d in detected_defects if d.selector))
    ctx: dict[str, Any] = page.evaluate(
        _INSPECT_WILD_DEFECTS_JS,
        {"selectors": defect_selectors, "viewport": viewport},
    )
    details: dict[str, dict[str, Any]] = ctx.get("details") or {}
    vw = float(ctx.get("vw", 1440 if viewport == "desktop" else 390))
    vh = float(ctx.get("vh", 900 if viewport == "desktop" else 844))
    root_luma = float(ctx.get("root_luma", 0.9))
    median_body_fs = float(ctx.get("median_body_fs", 16.0))
    main_info = ctx.get("main")
    occluders: list[dict[str, Any]] = list(ctx.get("occluders") or [])
    overflow_els: list[dict[str, Any]] = list(ctx.get("overflow_els") or [])

    raw_patches: list[tuple[str, dict[str, str]]] = []

    for defect in detected_defects:
        cat = defect.category
        sel = defect.selector
        sig = defect.element_signature or ""
        info = details.get(sel) or {}

        if cat == "horizontal_overflow":
            # Fix both the reported selector and top widest offenders (excluding html/body)
            targets = [o for o in overflow_els if _is_valid_patch_selector(o["selector"])]
            targets.sort(key=lambda o: max(o["right"] - vw, -o["left"]), reverse=True)
            chosen_overflow = targets[:3] if targets else [{"selector": sel, "margin_left": info.get("margin_left", 0), "white_space": info.get("white_space", "normal"), "position": info.get("position", "static")}]
            for item in chosen_overflow:
                decls: dict[str, str] = {
                    "width": "auto",
                    "max-width": "100%",
                    "min-width": "0px",
                    "box-sizing": "border-box",
                }
                if float(item.get("margin_left", 0)) > 16:
                    decls["margin-left"] = "0px"
                if str(item.get("white_space", "")) == "nowrap":
                    decls["white-space"] = "normal"
                raw_patches.append((item["selector"], decls))

        elif cat == "text_clipping_truncation":
            clip_x = float(info.get("scroll_width", 0)) - float(info.get("client_width", 0))
            clip_y = float(info.get("scroll_height", 0)) - float(info.get("client_height", 0))
            is_abs_tiny = (
                str(info.get("position", "")) == "absolute"
                and (float(info.get("client_width", 99)) <= 4 or float(info.get("client_height", 99)) <= 4)
            )
            if is_abs_tiny:
                decls = {
                    "position": "static",
                    "overflow": "visible",
                    "width": "auto",
                    "height": "auto",
                    "clip": "auto",
                    "clip-path": "none",
                }
            else:
                decls = {"overflow": "visible"}
                if clip_x > 2 or clip_y <= 2:
                    decls["width"] = "auto"
                    decls["max-width"] = "100%"
                    if str(info.get("white_space", "")) == "nowrap" and float(info.get("scroll_width", 0)) > vw * 0.85:
                        decls["white-space"] = "normal"
                if clip_y > 2:
                    decls["height"] = "auto"
                    decls["max-height"] = "none"
                    if str(info.get("display", "")) == "flex":
                        decls["display"] = "block"
            raw_patches.append((sel, decls))

        elif cat == "element_overlap_collision":
            displaced = list(info.get("displaced_ancestors") or [])
            target_entry = displaced[0] if displaced else {
                "selector": sel,
                "margin_top": info.get("margin_top", 0),
                "margin_left": info.get("margin_left", 0),
                "position": info.get("position", "static"),
                "transform": info.get("transform", "none"),
            }
            t_sel = str(target_entry["selector"])
            decls = {}
            if float(target_entry.get("margin_top", 0)) < 0:
                decls["margin-top"] = "16px"
            if float(target_entry.get("margin_left", 0)) < 0:
                decls["margin-left"] = "0px"
            if str(target_entry.get("position", "")) == "absolute":
                decls["position"] = "static"
                decls["top"] = "auto"
                decls["left"] = "auto"
            if str(target_entry.get("transform", "none")) != "none":
                decls["transform"] = "none"
            if not decls:
                decls = {"margin-top": "16px", "margin-left": "0px", "position": "static"}
            raw_patches.append((t_sel, decls))

        elif cat == "wcag_contrast_fail":
            bg_rgb = _parse_rgb(info.get("bg_rgb"), default=_parse_rgb(ctx.get("root_bg_rgb")))
            best_fg = _pick_high_contrast_hex(bg_rgb, min_ratio=5.5)
            decls = {"color": best_fg}
            op = info.get("opacity")
            if isinstance(op, (int, float)) and op < 0.9:
                decls["opacity"] = "1"
            raw_patches.append((sel, decls))

        elif cat == "touch_target_under_44px":
            in_nav = bool(info.get("in_header_nav", False))
            if in_nav:
                decls = {
                    "min-width": "44px",
                    "min-height": "44px",
                    "height": "auto",
                    "padding": "8px 10px",
                }
            else:
                decls = {
                    "min-width": "48px",
                    "min-height": "48px",
                    "width": "auto",
                    "height": "auto",
                    "padding": "10px 16px",
                    "font-size": f"{max(14, int(round(float(info.get('font_size', 14)))))}px",
                }
            if str(info.get("display", "")) == "inline":
                decls.pop("font-size", None)
                decls["display"] = "inline-flex"
            raw_patches.append((sel, decls))

        elif cat == "nav_wrap_break":
            tag = str(info.get("tag", ""))
            if tag in ("a", "button"):
                raw_patches.append(
                    (
                        sel,
                        {
                            "white-space": "nowrap",
                            "width": "auto",
                            "word-break": "normal",
                        },
                    )
                )
                p_nav = info.get("parent_nav_selector")
                if p_nav:
                    raw_patches.append((p_nav, {"flex-wrap": "nowrap", "max-width": "none", "width": "auto"}))
            elif tag == "header":
                c_nav = info.get("child_nav_selector")
                if c_nav:
                    raw_patches.append((c_nav, {"flex-wrap": "nowrap", "max-width": "none", "width": "auto"}))
                    raw_patches.append((f"{c_nav} a", {"white-space": "nowrap", "width": "auto"}))
                else:
                    raw_patches.append((sel, {"height": "auto", "flex-wrap": "nowrap"}))
            else:
                raw_patches.append((sel, {"flex-wrap": "nowrap", "max-width": "none", "width": "auto"}))
                raw_patches.append((f"{sel} a", {"white-space": "nowrap", "width": "auto"}))

        elif cat == "z_index_occlusion":
            target_rect = info.get("rect") or {}
            # Find the fixed/sticky/absolute occluder intersecting the target
            matched_occ = None
            for occ in occluders:
                if occ["selector"] == sel:
                    matched_occ = occ
                    break
                if target_rect:
                    or_ = occ["rect"]
                    iw = min(or_["right"], target_rect.get("right", 0)) - max(or_["left"], target_rect.get("left", 0))
                    ih = min(or_["bottom"], target_rect.get("bottom", 0)) - max(or_["top"], target_rect.get("top", 0))
                    if iw >= 4 and ih >= 4:
                        matched_occ = occ
                        break

            if matched_occ is not None:
                occ_tag = matched_occ["tag"]
                occ_rect = matched_occ["rect"]
                is_top_header = occ_tag == "header" or (occ_rect["top"] <= 20 and occ_rect["height"] <= 140 and occ_rect["width"] >= vw * 0.7)
                is_bottom_bar = occ_rect["bottom"] >= vh - 12 and occ_rect["top"] >= vh * 0.75
                if is_top_header and main_info:
                    needed_pt = int(round(occ_rect["bottom"] + 28))
                    cta_bot = float(ctx.get("cta_bottom", 0))
                    added = max(0.0, needed_pt - float(main_info.get("padding_top", 0)))
                    if cta_bot > 0 and cta_bot + added > vh - 16:
                        raw_patches.append((matched_occ["selector"], {"position": "sticky", "top": "0px"}))
                        raw_patches.append((main_info["selector"], {"margin-top": "0px"}))
                    else:
                        raw_patches.append(
                            (main_info["selector"], {"padding-top": f"{needed_pt}px", "margin-top": "0px"})
                        )
                elif is_bottom_bar and main_info:
                    needed_pb = int(round(occ_rect["height"] + 36))
                    raw_patches.append((main_info["selector"], {"padding-bottom": f"{needed_pb}px"}))
                else:
                    raw_patches.append(
                        (
                            matched_occ["selector"],
                            {
                                "position": "static",
                                "top": "auto",
                                "left": "auto",
                                "right": "auto",
                                "z-index": "auto",
                            },
                        )
                    )
            elif main_info:
                raw_patches.append((main_info["selector"], {"padding-top": "96px", "margin-top": "0px"}))

        elif cat == "broken_or_unmatted_image":
            obj_fit = str(info.get("object_fit", "fill")).lower()
            decls = {"object-fit": "cover", "width": "100%", "height": "auto"}
            if "unmatted" in defect.explanation.lower() or obj_fit != "fill":
                decls = {
                    "background-color": "transparent",
                    "padding": "0px",
                    "border": "none",
                    "border-radius": "12px",
                    "object-fit": "cover",
                    "height": "auto",
                }
            raw_patches.append((sel, decls))

        elif cat == "baseline_grid_misalignment":
            if "icon and label" in defect.explanation.lower():
                raw_patches.append((sel, {"align-items": "center"}))
            else:
                p_disp = str(info.get("parent_display", ""))
                p_align = str(info.get("parent_align_items", "normal")).lower()
                p_sel = info.get("parent_selector")
                if p_align == "center":
                    raw_patches.append(
                        (sel, {"margin-top": "0px", "transform": "none", "align-self": "center"})
                    )
                elif "grid" in p_disp:
                    raw_patches.append(
                        (sel, {"margin-top": "0px", "transform": "none", "align-self": "stretch"})
                    )
                    if p_sel and p_align in ("end", "flex-end") and _is_valid_patch_selector(str(p_sel)):
                        raw_patches.append((str(p_sel), {"align-items": "start"}))
                else:
                    raw_patches.append(
                        (sel, {"margin-top": "0px", "transform": "none", "align-self": "flex-start"})
                    )
                    if p_sel and _is_valid_patch_selector(str(p_sel)):
                        raw_patches.append((str(p_sel), {"align-items": "flex-start"}))

        elif cat == "viewport_cta_below_fold_or_cut":
            inflated = list(info.get("inflated_ancestors") or [])
            if inflated:
                top_inf = inflated[0]
                decls = {}
                if float(top_inf["margin_top"]) > 40:
                    decls["margin-top"] = "16px"
                if float(top_inf["padding_top"]) > 60:
                    decls["padding-top"] = "20px"
                raw_patches.append((top_inf["selector"], decls))
            else:
                raw_patches.append((sel, {"margin-top": "16px"}))

        elif cat == "ai_slop_card_or_badge_confetti":
            if sig.endswith("#neon"):
                raw_patches.append((sel, {"box-shadow": "none"}))
            elif sig.endswith("#gradient"):
                raw_patches.append((sel, {"background-image": "none"}))
            elif sig.endswith("#stripe"):
                border_col = "#d4d4d8" if root_luma >= 0.4 else "#334155"
                raw_patches.append((sel, {"border-left-width": "1px", "border-left-color": border_col}))
            elif sig.endswith("#confetti") or sig.endswith("#microlabel"):
                if info.get("is_decorative"):
                    raw_patches.append((sel, {"display": "none"}))
                else:
                    p_sel = info.get("parent_selector")
                    tag = str(info.get("tag", ""))
                    group_sel = f"{p_sel} > {tag}" if (sig.endswith("#confetti") and p_sel and tag) else sel
                    target_sel = group_sel if _is_valid_patch_selector(group_sel) else sel
                    raw_patches.append(
                        (target_sel, {"border-radius": "2px", "background-color": "transparent", "border": "none"})
                    )
            elif sig.endswith("#nested"):
                raw_patches.append(
                    (sel, {"border": "none", "box-shadow": "none", "background-color": "transparent"})
                )
            else:
                raw_patches.append((sel, {"box-shadow": "none", "background-image": "none"}))

        elif cat == "typography_hierarchy_collapse":
            if sig.endswith("#h1scale"):
                target_h1_fs = max(32, int(round(median_body_fs * 2.2))) if viewport == "desktop" else max(28, int(round(median_body_fs * 1.9)))
                raw_patches.append(
                    (sel, {"font-size": f"{target_h1_fs}px", "font-weight": "700", "line-height": "1.15"})
                )
            elif sig == "doc::font_sprawl":
                body_font = str(ctx.get("body_font") or "sans-serif")
                raw_patches.append((sel, {"font-family": body_font}))
            else:
                raw_patches.append(
                    (sel, {"font-size": "16px", "line-height": "1.55", "letter-spacing": "0em"})
                )

        elif cat == "cramped_spacing_or_dead_void":
            if sig.endswith("#pad"):
                raw_patches.append((sel, {"padding": "22px"}))
            elif sig.endswith("#gap"):
                raw_patches.append((sel, {"gap": "20px"}))
            elif sig.endswith("#spacer"):
                raw_patches.append((sel, {"height": "16px", "min-height": "0px"}))
            elif sig.endswith("#topvoid"):
                raw_patches.append((sel, {"padding-top": "24px", "margin-top": "0px"}))
            else:
                raw_patches.append((sel, {"padding": "22px", "gap": "20px"}))

        elif cat == "material_or_palette_clash":
            if sig.endswith("#twblue"):
                if root_luma >= 0.4:
                    raw_patches.append(
                        (sel, {"background-color": "#18181b", "color": "#ffffff", "border-color": "#18181b"})
                    )
                else:
                    raw_patches.append(
                        (sel, {"background-color": "#e2e8f0", "color": "#0f172a", "border-color": "#e2e8f0"})
                    )
            elif sig.endswith("#blackslab"):
                raw_patches.append(
                    (
                        sel,
                        {
                            "background-color": "#ffffff",
                            "color": "#18181b",
                            "border-radius": "12px",
                            "border": "1px solid #d4d4d8",
                        },
                    )
                )
                raw_patches.append((f"{sel} h2, {sel} h3, {sel} p", {"color": "#18181b"}))
            elif sig.endswith("#scrim"):
                raw_patches.append((sel, {"background-color": "rgba(0, 0, 0, 0.25)", "background-image": "none"}))
            elif sig.endswith("#blueprint"):
                raw_patches.append((sel, {"background-image": "none", "background-size": "auto"}))
            else:
                raw_patches.append((sel, {"background-image": "none"}))

    return _merge_selector_declarations(raw_patches)


__all__ = [
    "MUTATOR_REGISTRY",
    "ORTHOGONAL_GROUPS",
    "MutationResult",
    "MutationSpec",
    "apply_and_verify_mutation",
    "are_categories_compatible",
    "compose_mutations",
    "inspect_clean_dom",
    "sample_compatible_combinations",
    "synthesize_wild_fix_patches",
]
