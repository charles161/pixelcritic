# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Fast, surgical, sibling-aware deterministic CSS auto-repair engine (zero VLM)."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from playwright.sync_api import Page

from pixelcritic.oracle.anti_hack import AntiHackResult, check_anti_hack
from pixelcritic.oracle.detector import (
    DetectedDefect,
    PageSnapshot,
    detect_defects,
    is_non_css_defect,
)
from pixelcritic.oracle.verifier import (
    VerificationResult,
    render_patches_css,
    verify_css_patches_on_page,
)
from pixelcritic.schema import MAX_DECLARATIONS, CSSPatch

_FORBIDDEN_PATCH_ROOTS = frozenset({"*", "html", "body", ":root"})


@dataclass(frozen=True)
class NonCSSDefect:
    """Defect that cannot be honestly fixed with CSS alone (e.g. broken/404 image URL)."""

    category: str
    severity: str
    selector: str
    fix_type: str
    reason: str
    defect: DetectedDefect
    src: str = ""


@dataclass(frozen=True)
class AutoRepairResult:
    """Verified outcome of deterministic auto-repair synthesis on a live Playwright page."""

    css_patches: list[CSSPatch]
    verified_css: str
    before_defects: list[DetectedDefect]
    after_defects: list[DetectedDefect]
    non_css_defects: list[NonCSSDefect]
    resolved_count: int
    remaining_css_count: int
    full_css_fixed: bool
    full_page_fixed: bool
    anti_hack: AntiHackResult
    used_force_important: bool
    rounds_run: int
    verify_ms: float


_INSPECT_REPAIR_CONTEXT_JS: str = r"""
(arg) => {
  const selectors = Array.isArray(arg && arg.selectors) ? arg.selectors : [];
  const vw = Math.max(1, Math.round((arg && arg.viewportWidth) || document.documentElement.clientWidth || window.innerWidth || 1440));
  const vh = Math.max(1, Math.round((arg && arg.viewportHeight) || document.documentElement.clientHeight || window.innerHeight || 900));
  const docEl = document.documentElement;
  const body = document.body;

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const escCss = (s) => (typeof CSS !== "undefined" && typeof CSS.escape === "function" ? CSS.escape(s) : String(s).replace(/([^\w-])/g, "\\$1"));
  const escAttr = (s) => String(s).replace(/\\/g, "\\\\").replace(/"/g, '\\"');

  const parseColor = (str) => {
    if (!str || str === "transparent") return { r: 0, g: 0, b: 0, a: 0 };
    const m = str.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)/i);
    if (m) {
      let a = 1;
      if (m[4] !== undefined) a = m[4].endsWith("%") ? parseFloat(m[4]) / 100 : parseFloat(m[4]);
      return { r: clamp(parseFloat(m[1]), 0, 255), g: clamp(parseFloat(m[2]), 0, 255), b: clamp(parseFloat(m[3]), 0, 255), a: Number.isFinite(a) ? clamp(a, 0, 1) : 1 };
    }
    const ms = str.match(/color\(\s*srgb\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)(?:\s*\/\s*([\d.]+%?))?\s*\)/i);
    if (ms) {
      let a = 1;
      if (ms[4] !== undefined) a = ms[4].endsWith("%") ? parseFloat(ms[4]) / 100 : parseFloat(ms[4]);
      return { r: clamp(parseFloat(ms[1]) * 255, 0, 255), g: clamp(parseFloat(ms[2]) * 255, 0, 255), b: clamp(parseFloat(ms[3]) * 255, 0, 255), a: Number.isFinite(a) ? clamp(a, 0, 1) : 1 };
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

  const domSignature = (el) => {
    const parts = [];
    let cur = el;
    while (cur && cur.nodeType === 1 && cur !== docEl) {
      const t = cur.tagName.toLowerCase();
      if (t === "body") {
        parts.unshift("body");
        break;
      }
      parts.unshift(nthPart(cur));
      cur = cur.parentElement;
    }
    return parts.join(">") || el.tagName.toLowerCase();
  };

  const isUnique = (sel, el) => {
    try {
      const list = document.querySelectorAll(sel);
      return list.length === 1 && list[0] === el;
    } catch (_e) {
      return false;
    }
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

  const isPrimaryCtaEl = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const tag = el.tagName.toLowerCase();
    const clsStr = cleanClasses(el).join(" ");
    const r = el.getBoundingClientRect();
    const inputType = tag === "input" ? (el.getAttribute("type") || "").toLowerCase() : "";
    return Boolean(
      el.hasAttribute("data-primary-cta") ||
      inputType === "submit" ||
      /(?:^|\s|[-_])(buy|checkout|submit|primary|cta|hero-cta|wire)/i.test(clsStr) ||
      ((tag === "button" || tag === "a") && r.width >= vw * 0.55 && r.height >= 40)
    );
  };

  const isDecorativeEl = (el, st, rect, textLen) => {
    if (!el || el.nodeType !== 1) return false;
    const tag = el.tagName.toLowerCase();
    if (/^(html|body|h[1-6]|main|header|nav|footer|article|section|form|table|thead|tbody|tr|td|th|ul|ol|p|blockquote|pre|code|img|video|canvas|button|a|input|select|textarea|label)$/.test(tag)) {
      return false;
    }
    if (el.hasAttribute("data-primary-cta")) return false;
    if (el.querySelector("h1,h2,h3,h4,h5,h6,button,a,input,select,textarea,form,p,article,table,img,video,canvas,[data-primary-cta]")) {
      return false;
    }
    const clsId = (cleanClasses(el).join(" ") + " " + (el.id || "")).toLowerCase();
    if (/(?:badge|pill|chip|tag|confetti|glow|slop|sparkle|micro|status-dot|ornament|decor)/i.test(clsId)) {
      return true;
    }
    const br = parseFloat(st.borderRadius) || 0;
    if (textLen > 0 && textLen <= 36 && rect.height <= 42 && rect.width <= 260 && br >= 8) {
      return true;
    }
    const visKids = Array.from(el.children).filter((c) => {
      const cs = window.getComputedStyle(c);
      return cs.display !== "none" && cs.visibility !== "hidden";
    });
    if (visKids.length >= 2 && textLen <= 280) {
      return visKids.every((c) => {
        const cs = window.getComputedStyle(c);
        const cr = c.getBoundingClientRect();
        const ct = (c.innerText || c.textContent || "").replace(/\s+/g, " ").trim();
        return isDecorativeEl(c, cs, cr, ct.length);
      });
    }
    return false;
  };

  const rootBg = effectiveBg(body || docEl);
  const rootLuma = relLum(rootBg);
  const bodyFont = window.getComputedStyle(body || docEl).fontFamily || "sans-serif";
  const ps = Array.from(document.querySelectorAll("main p, p"))
    .filter((p) => !p.closest("header, nav, footer") && (p.innerText || "").trim().length >= 20)
    .map((p) => parseFloat(window.getComputedStyle(p).fontSize) || 16)
    .sort((a, b) => a - b);
  const medianBodyFs = ps.length > 0 ? ps[Math.floor(ps.length / 2)] : 16;

  // Estimate fold text chars for smart confetti trim ratio calculation
  let foldTextChars = 0;
  for (const el of body ? Array.from(body.querySelectorAll("*")) : []) {
    const st = window.getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden" || parseFloat(st.opacity) < 0.15) continue;
    const r = el.getBoundingClientRect();
    if (r.right <= 0 || r.left >= vw || r.bottom <= 0 || r.top >= vh) continue;
    let dTxt = "";
    for (const n of el.childNodes) {
      if (n.nodeType === 3 && n.nodeValue) dTxt += n.nodeValue;
    }
    dTxt = dTxt.replace(/\s+/g, " ").trim();
    if (dTxt.length > 0) foldTextChars += dTxt.length;
  }

  // Positioned occluders (fixed, sticky, and absolute floating overlays)
  const occluders = [];
  for (const el of body ? Array.from(body.querySelectorAll("*")) : []) {
    const st = window.getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden") continue;
    if (st.pointerEvents === "none") continue;
    const pos = st.position;
    const r = el.getBoundingClientRect();
    if (r.width < 12 || r.height < 12) continue;
    const zi = parseInt(st.zIndex, 10);
    const bg = parseColor(st.backgroundColor);
    const hasSurface = bg.a >= 0.25 || (st.backgroundImage && st.backgroundImage !== "none");
    const txt = (el.innerText || el.textContent || "").trim();
    const isAbsOv = pos === "absolute" && (r.width * r.height) >= 1600 && ((Number.isFinite(zi) && zi >= 10) || (hasSurface && txt.length > 0));
    if (pos === "fixed" || pos === "sticky" || isAbsOv) {
      occluders.push({
        selector: buildSelector(el),
        tag: el.tagName.toLowerCase(),
        position: pos,
        rect: { left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height },
      });
    }
  }

  // Overflowing elements beyond viewport width (not clipped by an overflow ancestor)
  const isClippedX = (el) => {
    let cur = el.parentElement;
    while (cur && cur.nodeType === 1 && cur !== docEl && cur !== body) {
      const cs = window.getComputedStyle(cur);
      const ov = cs.overflowX || cs.overflow;
      if (ov === "hidden" || ov === "auto" || ov === "scroll" || ov === "clip") {
        const cr = cur.getBoundingClientRect();
        if (cr.right <= vw + 2 && cr.left >= -2) return true;
      }
      cur = cur.parentElement;
    }
    return false;
  };
  const overflowEls = [];
  for (const el of body ? Array.from(body.querySelectorAll("*")) : []) {
    const st = window.getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden") continue;
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    if ((r.right > vw + 2 || r.left < -2) && !isClippedX(el)) {
      overflowEls.push({
        selector: buildSelector(el),
        signature: domSignature(el),
        tag: el.tagName.toLowerCase(),
        display: st.display || "",
        right: r.right,
        left: r.left,
        width: r.width,
        margin_left: parseFloat(st.marginLeft) || 0,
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

  const ctaEl = document.querySelector('[data-primary-cta="true"]') || document.querySelector(".pc-btn-primary, .buy-cta, .hero-cta, button");
  const ctaRect = ctaEl ? ctaEl.getBoundingClientRect() : null;

  const details = {};
  const classCandidatePairs = new Set();

  for (const sel of selectors) {
    let el = null;
    try { el = document.querySelector(sel); } catch (_e) { el = null; }
    if (!el) continue;
    const st = window.getComputedStyle(el);
    const r = el.getBoundingClientRect();
    const bg = effectiveBg(el);
    const ownBg = parseColor(st.backgroundColor);
    const parentBg = el.parentElement ? effectiveBg(el.parentElement) : rootBg;
    const fg = parseColor(st.color);
    const tag = el.tagName.toLowerCase();
    const clsList = cleanClasses(el);
    const txt = (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim();

    const parent = el.parentElement;
    const parentSel = parent && parent !== body && parent !== docEl ? buildSelector(parent) : null;
    for (const c of clsList) {
      classCandidatePairs.add(`.${escCss(c)}`);
      classCandidatePairs.add(`${tag}.${escCss(c)}`);
      if (parentSel) {
        classCandidatePairs.add(`${parentSel} > .${escCss(c)}`);
        classCandidatePairs.add(`${parentSel} > ${tag}.${escCss(c)}`);
      }
    }

    // Also inspect direct child classes if this is a confetti badge container
    const childClassCounts = {};
    const visChildren = Array.from(el.children).filter((ch) => {
      const cs = window.getComputedStyle(ch);
      return cs.display !== "none" && cs.visibility !== "hidden";
    });
    for (const ch of visChildren) {
      for (const cc of cleanClasses(ch)) {
        const key = `.${escCss(cc)}`;
        childClassCounts[key] = (childClassCounts[key] || 0) + 1;
        classCandidatePairs.add(key);
      }
    }

    // Check if any descendants have explicit colors differing from inherited color
    const descendantTagsWithText = [];
    for (const dEl of Array.from(el.querySelectorAll("h1,h2,h3,h4,h5,h6,p,span,a,li,div"))) {
      const dSt = window.getComputedStyle(dEl);
      if (dSt.display === "none") continue;
      let hasDirect = false;
      for (const n of dEl.childNodes) {
        if (n.nodeType === 3 && n.nodeValue && n.nodeValue.trim()) { hasDirect = true; break; }
      }
      if (!hasDirect) continue;
      const dFg = parseColor(dSt.color);
      descendantTagsWithText.push({
        tag: dEl.tagName.toLowerCase(),
        fg_rgb: [dFg.r, dFg.g, dFg.b],
      });
    }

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
        inflatedAncestors.push({ selector: buildSelector(cur), margin_top: mt, padding_top: pt });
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

    const pst = parent ? window.getComputedStyle(parent) : null;
    const childNav = tag === "header" ? el.querySelector("nav") : null;
    const parentNav = el.closest("nav");

    details[sel] = {
      tag,
      classes: clsList,
      signature: domSignature(el),
      parent_signature: parent ? domSignature(parent) : "",
      parent_selector: parentSel,
      parent_display: pst ? pst.display : "",
      parent_align_items: pst ? (pst.alignItems || "normal") : "normal",
      rect: { left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height },
      bg_rgb: [bg.r, bg.g, bg.b],
      own_bg_rgb: [ownBg.r, ownBg.g, ownBg.b],
      own_bg_alpha: ownBg.a,
      parent_bg_rgb: [parentBg.r, parentBg.g, parentBg.b],
      parent_bg_luma: relLum(parentBg),
      fg_rgb: [fg.r, fg.g, fg.b],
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
      border_width: parseFloat(st.borderTopWidth) || 0,
      transform: st.transform || "none",
      object_fit: st.objectFit || "fill",
      natural_width: tag === "img" ? (el.naturalWidth || 0) : 0,
      complete: tag === "img" ? Boolean(el.complete) : true,
      img_src: tag === "img" ? (el.getAttribute("src") || el.currentSrc || "") : "",
      in_header_nav: Boolean(el.closest("header, nav")),
      child_nav_selector: childNav ? buildSelector(childNav) : null,
      parent_nav_selector: parentNav ? buildSelector(parentNav) : null,
      is_decorative: isDecorativeEl(el, st, r, txt.length),
      text_len: txt.length,
      vis_child_count: visChildren.length,
      child_class_counts: childClassCounts,
      descendant_text_nodes: descendantTagsWithText,
      inflated_ancestors: inflatedAncestors,
      displaced_ancestors: displacedAncestors,
    };
  }

  // Live DOM purity audit for every candidate shared class selector
  const classAudit = {};
  for (const cSel of classCandidatePairs) {
    let nodes = [];
    try { nodes = Array.from(document.querySelectorAll(cSel)); } catch (_e) { continue; }
    classAudit[cSel] = {
      count: nodes.length,
      signatures: nodes.map((n) => domSignature(n)),
      has_primary_cta: nodes.some((n) => isPrimaryCtaEl(n)),
    };
  }

  return {
    vw,
    vh,
    root_bg_rgb: [rootBg.r, rootBg.g, rootBg.b],
    root_luma: rootLuma,
    body_font: bodyFont,
    median_body_fs: medianBodyFs,
    fold_text_chars: foldTextChars,
    main: mainInfo,
    cta_bottom: ctaRect ? ctaRect.bottom : 0,
    occluders,
    overflow_els: overflowEls,
    details,
    class_audit: classAudit,
  };
}
"""


# ---------------------------------------------------------------------------
# Color & Contrast Utilities (WCAG 2.1)
# ---------------------------------------------------------------------------


def _clamp_byte(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    return f"#{_clamp_byte(rgb[0]):02x}{_clamp_byte(rgb[1]):02x}{_clamp_byte(rgb[2]):02x}"


def _parse_rgb_seq(raw: Any, default: tuple[float, float, float] = (255.0, 255.0, 255.0)) -> tuple[float, float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        try:
            return (float(raw[0]), float(raw[1]), float(raw[2]))
        except (TypeError, ValueError):
            return default
    return default


def _rel_lum(rgb: tuple[float, float, float]) -> float:
    def _lin(ch: float) -> float:
        s = max(0.0, min(255.0, ch)) / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])


def _contrast_ratio(fg: tuple[float, float, float], bg: tuple[float, float, float]) -> float:
    l1 = _rel_lum(fg)
    l2 = _rel_lum(bg)
    hi = max(l1, l2)
    lo = min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _is_default_tailwind_blue(rgb: tuple[float, float, float]) -> bool:
    for tr, tg, tb, rad in ((37, 99, 235, 30), (59, 130, 246, 30), (29, 78, 216, 24)):
        if math.hypot(rgb[0] - tr, rgb[1] - tg, rgb[2] - tb) <= rad:
            return True
    return False


def _pick_contrast_declarations(
    bg_rgb: tuple[float, float, float],
    fg_rgb: tuple[float, float, float],
    *,
    has_own_opaque_bg: bool = False,
    min_ratio: float = 5.5,
) -> dict[str, str]:
    """Choose a high-contrast WCAG AA declaration set without breaking brand hue on buttons."""
    bg_lum = _rel_lum(bg_rgb)
    # Prefer refined ink/paper neutrals first
    candidates: list[tuple[str, tuple[float, float, float]]] = (
        [
            ("#0f172a", (15.0, 23.0, 42.0)),
            ("#111827", (17.0, 24.0, 39.0)),
            ("#000000", (0.0, 0.0, 0.0)),
            ("#f8fafc", (248.0, 250.0, 252.0)),
            ("#ffffff", (255.0, 255.0, 255.0)),
        ]
        if bg_lum >= 0.35
        else [
            ("#e2e8f0", (226.0, 232.0, 240.0)),
            ("#f8fafc", (248.0, 250.0, 252.0)),
            ("#ffffff", (255.0, 255.0, 255.0)),
            ("#0f172a", (15.0, 23.0, 42.0)),
            ("#000000", (0.0, 0.0, 0.0)),
        ]
    )

    for hex_col, rgb in candidates:
        if _contrast_ratio(rgb, bg_rgb) >= min_ratio:
            return {"color": hex_col}

    # Mid-tone opaque button/pill dead zone (e.g. #0284c7 with white text):
    # darken background along the same hue so white text cleanly clears >= 5.5:1!
    if has_own_opaque_bg and _rel_lum(fg_rgb) >= 0.55:
        white = (255.0, 255.0, 255.0)
        for scale in (0.82, 0.72, 0.62, 0.52, 0.42):
            darker = (bg_rgb[0] * scale, bg_rgb[1] * scale, bg_rgb[2] * scale)
            if _contrast_ratio(white, darker) >= min_ratio and not _is_default_tailwind_blue(darker):
                return {"background-color": _rgb_to_hex(darker), "color": "#ffffff"}

    # Fallback to whichever of pure black or pure white maximizes contrast
    black_cr = _contrast_ratio((0.0, 0.0, 0.0), bg_rgb)
    white_cr = _contrast_ratio((255.0, 255.0, 255.0), bg_rgb)
    return {"color": "#000000" if black_cr >= white_cr else "#ffffff"}


def _paired_clean_surface(surface_luma: float, *, subtle: bool = False) -> dict[str, str]:
    """Always emit paired readable background-color + color + border-color for slop/clash cleanup."""
    if surface_luma >= 0.4:
        return {
            "background-color": "#f1f5f9" if subtle else "#ffffff",
            "color": "#0f172a",
            "border-color": "#cbd5e1",
        }
    return {
        "background-color": "#1e293b",
        "color": "#f8fafc",
        "border-color": "#334155",
    }


# ---------------------------------------------------------------------------
# Non-CSS Classification & Selector Helpers
# ---------------------------------------------------------------------------


def classify_non_css_defects(
    defects: Sequence[DetectedDefect],
) -> tuple[list[DetectedDefect], list[NonCSSDefect]]:
    """Split defects into (css_fixable_defects, non_css_defects)."""
    css_fixable: list[DetectedDefect] = []
    non_css: list[NonCSSDefect] = []

    for defect in defects:
        if is_non_css_defect(defect):
            ev = defect.evidence or {}
            src = str(ev.get("src") or "").strip()
            src_hint = f'<img src="{src}">' if src else "<img src=...>"
            reason = (
                f"Broken image URL cannot be fixed with CSS; replace or fix {src_hint}."
            )
            non_css.append(
                NonCSSDefect(
                    category=defect.category,
                    severity=defect.severity,
                    selector=defect.selector,
                    fix_type=str(ev.get("fix_type") or "asset_or_markup"),
                    reason=reason,
                    defect=defect,
                    src=src,
                )
            )
        else:
            css_fixable.append(defect)

    return css_fixable, non_css


def _is_valid_patch_selector(selector: str) -> bool:
    sel = selector.strip()
    if not sel or sel.lower() in _FORBIDDEN_PATCH_ROOTS:
        return False
    try:
        CSSPatch(selector=sel, declarations={"margin-top": "0px"})
        return True
    except Exception:
        return False


def _merge_patches(raw_patches: Sequence[tuple[str, dict[str, str]]]) -> list[CSSPatch]:
    """Merge declarations per selector and chunk cleanly to <= MAX_DECLARATIONS."""
    grouped: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for raw_sel, decls in raw_patches:
        sel = raw_sel.strip()
        if not decls or not _is_valid_patch_selector(sel):
            continue
        if sel not in grouped:
            grouped[sel] = {}
            order.append(sel)
        grouped[sel].update(decls)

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


def _infer_viewport(page: Page, defects: Sequence[DetectedDefect], viewport: str | None) -> str:
    if viewport in ("desktop", "mobile"):
        return viewport
    for d in defects:
        if d.viewport in ("desktop", "mobile"):
            return d.viewport
    vp_size = getattr(page, "viewport_size", None) or {}
    width = int(vp_size.get("width", 1440) or 1440)
    return "mobile" if width <= 500 else "desktop"


def _resolve_sibling_class_groups(
    group_defects: Sequence[DetectedDefect],
    details: dict[str, dict[str, Any]],
    class_audit: dict[str, dict[str, Any]],
) -> tuple[list[tuple[str, list[DetectedDefect]]], list[DetectedDefect]]:
    """Collapse multi-element sibling defects sharing a pure live-verified class into 1 rule.

    Returns ([(shared_selector, covered_defects), ...], remaining_individual_defects).
    """
    if len(group_defects) < 2:
        return [], list(group_defects)

    # Map each defect to its live DOM signature and candidate classes (global + parent-scoped)
    defect_sigs: set[str] = set()
    by_class: dict[str, list[DetectedDefect]] = defaultdict(list)
    by_tag_class: dict[str, list[DetectedDefect]] = defaultdict(list)
    by_scoped_class: dict[str, list[DetectedDefect]] = defaultdict(list)
    by_scoped_tag_class: dict[str, list[DetectedDefect]] = defaultdict(list)

    for d in group_defects:
        info = details.get(d.selector)
        if not info:
            continue
        sig = str(info.get("signature") or "")
        if sig:
            defect_sigs.add(sig)
        tag = str(info.get("tag") or "")
        p_sel = info.get("parent_selector")
        for cls in info.get("classes") or []:
            by_class[f".{cls}"].append(d)
            if tag:
                by_tag_class[f"{tag}.{cls}"].append(d)
            if p_sel:
                by_scoped_class[f"{p_sel} > .{cls}"].append(d)
                if tag:
                    by_scoped_tag_class[f"{p_sel} > {tag}.{cls}"].append(d)

    claimed_ids: set[int] = set()
    grouped_results: list[tuple[str, list[DetectedDefect]]] = []

    # Evaluate candidates ordered by (most defects covered, simplest pure selector first)
    candidates: list[tuple[int, str, list[DetectedDefect]]] = []
    for priority, bucket in (
        (0, by_class),
        (1, by_tag_class),
        (2, by_scoped_class),
        (3, by_scoped_tag_class),
    ):
        for sel, items in bucket.items():
            if len(items) >= 2:
                candidates.append((priority, sel, items))

    candidates.sort(key=lambda triple: (-len(triple[2]), triple[0], len(triple[1])))

    for _priority, cand_sel, items in candidates:
        uncovered = [d for d in items if id(d) not in claimed_ids]
        if len(uncovered) < 2:
            continue
        audit = class_audit.get(cand_sel)
        if not audit:
            continue
        matched_sigs = set(audit.get("signatures") or [])
        if len(matched_sigs) < 2:
            continue
        # STRICT PURITY GATE: every element matched by the shared class selector MUST be
        # in the affected defect group (never touches an unrelated primary CTA or clean control!).
        if not matched_sigs.issubset(defect_sigs):
            continue
        if not _is_valid_patch_selector(cand_sel):
            continue

        grouped_results.append((cand_sel, uncovered))
        for d in uncovered:
            claimed_ids.add(id(d))

    remaining = [d for d in group_defects if id(d) not in claimed_ids]
    return grouped_results, remaining


# ---------------------------------------------------------------------------
# Pure Planner: plan_css_patches(page, defects)
# ---------------------------------------------------------------------------


def _defect_subkind(defect: DetectedDefect) -> str:
    sig = str(defect.element_signature or "")
    if "#" in sig:
        return sig.rsplit("#", 1)[1]
    return ""


def plan_css_patches(
    page: Page,
    defects: Sequence[DetectedDefect],
    *,
    viewport: str | None = None,
) -> list[CSSPatch]:
    """Pure deterministic CSS repair planner using live DOM inspection (zero DOM mutation)."""
    css_defects, _non_css = classify_non_css_defects(defects)
    if not css_defects:
        return []

    vp = _infer_viewport(page, css_defects, viewport)
    vp_size = getattr(page, "viewport_size", None) or {}
    default_w, default_h = (390, 844) if vp == "mobile" else (1440, 900)
    vp_w = int(vp_size.get("width", default_w)) or default_w
    vp_h = int(vp_size.get("height", default_h)) or default_h

    defect_selectors = list(
        dict.fromkeys(
            [d.selector for d in css_defects if d.selector]
            + [
                str(d.evidence.get("occluder_selector"))
                for d in css_defects
                if isinstance(d.evidence, dict) and d.evidence.get("occluder_selector")
            ]
        )
    )
    ctx: dict[str, Any] = page.evaluate(
        _INSPECT_REPAIR_CONTEXT_JS,
        {"selectors": defect_selectors, "viewportWidth": vp_w, "viewportHeight": vp_h},
    )
    details: dict[str, dict[str, Any]] = ctx.get("details") or {}
    class_audit: dict[str, dict[str, Any]] = ctx.get("class_audit") or {}
    vw = float(ctx.get("vw", vp_w))
    vh = float(ctx.get("vh", vp_h))
    root_bg = _parse_rgb_seq(ctx.get("root_bg_rgb"))
    root_luma = float(ctx.get("root_luma", 0.9))
    median_body_fs = float(ctx.get("median_body_fs", 16.0))
    fold_text_chars = int(ctx.get("fold_text_chars", 0))
    main_info = ctx.get("main")
    occluders: list[dict[str, Any]] = list(ctx.get("occluders") or [])
    overflow_els: list[dict[str, Any]] = list(ctx.get("overflow_els") or [])

    raw_patches: list[tuple[str, dict[str, str]]] = []

    # Group defects by category for clean sibling-aware synthesis
    by_category: dict[str, list[DetectedDefect]] = defaultdict(list)
    for d in css_defects:
        by_category[d.category].append(d)

    # 1. wcag_contrast_fail (sibling-aware + mid-tone brand-hue safe)
    if "wcag_contrast_fail" in by_category:
        groups, singles = _resolve_sibling_class_groups(
            by_category["wcag_contrast_fail"], details, class_audit
        )
        for shared_sel, items in groups:
            rep = details.get(items[0].selector) or {}
            bg_rgb = _parse_rgb_seq(rep.get("bg_rgb"), default=root_bg)
            fg_rgb = _parse_rgb_seq(rep.get("fg_rgb"), default=(0.0, 0.0, 0.0))
            decls = _pick_contrast_declarations(
                bg_rgb,
                fg_rgb,
                has_own_opaque_bg=float(rep.get("own_bg_alpha", 0.0)) >= 0.85,
            )
            op = rep.get("opacity")
            if isinstance(op, (int, float)) and op < 0.9:
                decls["opacity"] = "1"
            raw_patches.append((shared_sel, decls))
        for d in singles:
            info = details.get(d.selector) or {}
            bg_rgb = _parse_rgb_seq(info.get("bg_rgb"), default=root_bg)
            fg_rgb = _parse_rgb_seq(info.get("fg_rgb"), default=(0.0, 0.0, 0.0))
            decls = _pick_contrast_declarations(
                bg_rgb,
                fg_rgb,
                has_own_opaque_bg=float(info.get("own_bg_alpha", 0.0)) >= 0.85,
            )
            op = info.get("opacity")
            if isinstance(op, (int, float)) and op < 0.9:
                decls["opacity"] = "1"
            raw_patches.append((d.selector, decls))

    # 2. touch_target_under_44px (sibling-aware, NEVER shrinks full-width CTAs)
    if "touch_target_under_44px" in by_category:
        groups, singles = _resolve_sibling_class_groups(
            by_category["touch_target_under_44px"], details, class_audit
        )
        for shared_sel, items in groups:
            rep = details.get(items[0].selector) or {}
            decls = {
                "min-width": "44px",
                "min-height": "44px",
                "height": "auto",
                "padding": "10px 14px",
            }
            if str(rep.get("display", "")) == "inline":
                decls["display"] = "inline-flex"
                decls["align-items"] = "center"
            raw_patches.append((shared_sel, decls))
        for d in singles:
            info = details.get(d.selector) or {}
            decls = {
                "min-width": "44px",
                "min-height": "44px",
                "height": "auto",
                "padding": "10px 14px",
            }
            if str(info.get("display", "")) == "inline":
                decls["display"] = "inline-flex"
                decls["align-items"] = "center"
            raw_patches.append((d.selector, decls))

    # 3. horizontal_overflow (target root overflowing containers, not inner children)
    if "horizontal_overflow" in by_category:
        valid_ov = [o for o in overflow_els if _is_valid_patch_selector(str(o.get("selector", "")))]
        # Drop children whose overflowing ancestor is already in valid_ov
        ov_sigs = {str(o.get("signature", "")) for o in valid_ov if o.get("signature")}
        root_ov = [
            o
            for o in valid_ov
            if not any(
                other_sig != str(o.get("signature", ""))
                and str(o.get("signature", "")).startswith(other_sig + ">")
                for other_sig in ov_sigs
            )
        ]
        chosen = root_ov if root_ov else valid_ov
        chosen.sort(key=lambda o: max(float(o.get("right", 0)) - vw, -float(o.get("left", 0))), reverse=True)
        if not chosen:
            chosen = [
                {
                    "selector": by_category["horizontal_overflow"][0].selector,
                    "margin_left": 0.0,
                    "white_space": "normal",
                }
            ]
        for item in chosen[:3]:
            decls = {
                "width": "100%",
                "max-width": "100%",
                "min-width": "0px",
                "overflow-x": "auto",
                "box-sizing": "border-box",
            }
            if float(item.get("margin_left", 0)) > 16:
                decls["margin-left"] = "0px"
            elif str(item.get("white_space", "")) == "nowrap":
                decls["white-space"] = "normal"
            raw_patches.append((str(item["selector"]), decls))

    # 4. text_clipping_truncation
    for d in by_category.get("text_clipping_truncation", ()):
        info = details.get(d.selector) or {}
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
            decls = {
                "overflow": "visible",
                "width": "auto",
                "max-width": "100%",
                "height": "auto",
                "white-space": "normal",
                "overflow-wrap": "anywhere",
            }
        raw_patches.append((d.selector, decls))

    # 5. z_index_occlusion (move floating overlays cleanly into normal flow, NEVER hide!)
    handled_occluders: set[str] = set()
    for d in by_category.get("z_index_occlusion", ()):
        ev = d.evidence or {}
        occ_sel_hint = str(ev.get("occluder_selector") or "")
        info = details.get(d.selector) or {}
        target_rect = info.get("rect") or {}

        matched_occ = None
        for occ in occluders:
            if occ["selector"] == occ_sel_hint or occ["selector"] == d.selector:
                matched_occ = occ
                break
        if matched_occ is None and target_rect:
            for occ in occluders:
                or_ = occ["rect"]
                iw = min(or_["right"], target_rect.get("right", 0)) - max(or_["left"], target_rect.get("left", 0))
                ih = min(or_["bottom"], target_rect.get("bottom", 0)) - max(or_["top"], target_rect.get("top", 0))
                if iw >= 4 and ih >= 4:
                    matched_occ = occ
                    break

        if matched_occ is not None:
            occ_sel = str(matched_occ["selector"])
            if occ_sel in handled_occluders:
                continue
            handled_occluders.add(occ_sel)
            occ_tag = str(matched_occ["tag"])
            occ_rect = matched_occ["rect"]
            is_top_header = occ_tag == "header" or (
                occ_rect["top"] <= 24 and occ_rect["height"] <= 140 and occ_rect["width"] >= vw * 0.7
            )
            is_bottom_bar = occ_rect["bottom"] >= vh - 12 and occ_rect["top"] >= vh * 0.75
            if is_top_header and main_info:
                needed_pt = int(round(occ_rect["bottom"] + 28))
                cta_bot = float(ctx.get("cta_bottom", 0))
                added = max(0.0, needed_pt - float(main_info.get("padding_top", 0)))
                if cta_bot > 0 and cta_bot + added > vh - 16:
                    raw_patches.append((occ_sel, {"position": "sticky", "top": "0px"}))
                    raw_patches.append((main_info["selector"], {"margin-top": "0px"}))
                else:
                    raw_patches.append(
                        (main_info["selector"], {"padding-top": f"{needed_pt}px", "margin-top": "0px"})
                    )
            elif is_bottom_bar and main_info:
                needed_pb = int(round(occ_rect["height"] + 36))
                raw_patches.append((main_info["selector"], {"padding-bottom": f"{needed_pb}px"}))
            else:
                # Floating banner/callout: move cleanly into normal document flow
                raw_patches.append(
                    (
                        occ_sel,
                        {
                            "position": "static",
                            "top": "auto",
                            "left": "auto",
                            "right": "auto",
                            "z-index": "auto",
                            "margin": "16px auto",
                        },
                    )
                )
        elif main_info:
            raw_patches.append((main_info["selector"], {"padding-top": "96px", "margin-top": "0px"}))

    # 6. element_overlap_collision
    for d in by_category.get("element_overlap_collision", ()):
        info = details.get(d.selector) or {}
        displaced = list(info.get("displaced_ancestors") or [])
        target_entry = (
            displaced[0]
            if displaced
            else {
                "selector": d.selector,
                "margin_top": info.get("margin_top", 0),
                "margin_left": info.get("margin_left", 0),
                "position": info.get("position", "static"),
                "transform": info.get("transform", "none"),
            }
        )
        t_sel = str(target_entry["selector"])
        decls: dict[str, str] = {}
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

    # 7. nav_wrap_break
    for d in by_category.get("nav_wrap_break", ()):
        info = details.get(d.selector) or {}
        tag = str(info.get("tag", ""))
        if tag in ("a", "button"):
            raw_patches.append(
                (d.selector, {"white-space": "nowrap", "width": "auto", "word-break": "normal"})
            )
            p_nav = info.get("parent_nav_selector")
            if p_nav:
                raw_patches.append((str(p_nav), {"flex-wrap": "nowrap", "max-width": "none", "width": "auto"}))
        elif tag == "header":
            c_nav = info.get("child_nav_selector")
            if c_nav:
                raw_patches.append((str(c_nav), {"flex-wrap": "nowrap", "max-width": "none", "width": "auto"}))
                raw_patches.append((f"{c_nav} a", {"white-space": "nowrap", "width": "auto"}))
            else:
                raw_patches.append((d.selector, {"height": "auto", "flex-wrap": "nowrap"}))
        else:
            raw_patches.append((d.selector, {"flex-wrap": "nowrap", "max-width": "none", "width": "auto"}))
            raw_patches.append((f"{d.selector} a", {"white-space": "nowrap", "width": "auto"}))

    # 8. broken_or_unmatted_image (ONLY loaded images with naturalWidth > 0 reach here!)
    for d in by_category.get("broken_or_unmatted_image", ()):
        info = details.get(d.selector) or {}
        # Double-check live DOM naturalWidth > 0 as a second line of defense!
        if int(info.get("natural_width", 0)) <= 0 or not bool(info.get("complete", True)):
            continue
        ev = d.evidence or {}
        reason = str(ev.get("reason") or "")
        if reason == "unmatted_solid_box" or "unmatted" in d.explanation.lower():
            raw_patches.append(
                (
                    d.selector,
                    {
                        "background-color": "transparent",
                        "padding": "0px",
                        "border-radius": "8px",
                    },
                )
            )
        else:
            raw_patches.append(
                (
                    d.selector,
                    {
                        "object-fit": "cover",
                        "height": "auto",
                    },
                )
            )

    # 9. ai_slop_card_or_badge_confetti (sibling-aware + ALWAYS contrast-safe paired cleanup!)
    if "ai_slop_card_or_badge_confetti" in by_category:
        slop_defects = by_category["ai_slop_card_or_badge_confetti"]
        surface_slop = [d for d in slop_defects if _defect_subkind(d) in ("neon", "gradient", "stripe", "")]
        confetti_slop = [d for d in slop_defects if _defect_subkind(d) in ("confetti", "microlabel")]
        nested_slop = [d for d in slop_defects if _defect_subkind(d) == "nested"]

        # Deduplicate surface slop defects targeting the exact same element (e.g. both #neon and #gradient)
        seen_surface_sels: set[str] = set()
        unique_surface_slop: list[DetectedDefect] = []
        for d in surface_slop:
            if d.selector not in seen_surface_sels:
                seen_surface_sels.add(d.selector)
                unique_surface_slop.append(d)

        groups, singles = _resolve_sibling_class_groups(unique_surface_slop, details, class_audit)
        for shared_sel, items in groups:
            rep = details.get(items[0].selector) or {}
            parent_luma = float(rep.get("parent_bg_luma", root_luma))
            is_subtle = bool(rep.get("is_decorative", False)) or str(rep.get("tag", "")) == "span"
            paired = _paired_clean_surface(parent_luma, subtle=is_subtle)
            decls = {
                "background-image": "none",
                "box-shadow": "none",
                "background-color": paired["background-color"],
                "color": paired["color"],
                "border": f"1px solid {paired['border-color']}",
            }
            raw_patches.append((shared_sel, decls))

        for d in singles:
            info = details.get(d.selector) or {}
            parent_luma = float(info.get("parent_bg_luma", root_luma))
            is_subtle = bool(info.get("is_decorative", False)) or str(info.get("tag", "")) == "span"
            paired = _paired_clean_surface(parent_luma, subtle=is_subtle)
            decls = {
                "background-image": "none",
                "box-shadow": "none",
                "background-color": paired["background-color"],
                "color": paired["color"],
                "border": f"1px solid {paired['border-color']}",
            }
            raw_patches.append((d.selector, decls))

            # Ensure explicit-colored text descendants inside cleaned slop card stay readable!
            new_bg_rgb = (241.0, 245.0, 249.0) if (parent_luma >= 0.4 and is_subtle) else (
                (255.0, 255.0, 255.0) if parent_luma >= 0.4 else (30.0, 41.0, 59.0)
            )
            bad_desc_tags: list[str] = []
            for desc in info.get("descendant_text_nodes") or []:
                desc_fg = _parse_rgb_seq(desc.get("fg_rgb"))
                if _contrast_ratio(desc_fg, new_bg_rgb) < 4.5:
                    t = str(desc.get("tag") or "")
                    if t and t not in bad_desc_tags:
                        bad_desc_tags.append(t)
            if bad_desc_tags:
                desc_sel = ", ".join(f"{d.selector} {t}" for t in bad_desc_tags[:4])
                if _is_valid_patch_selector(desc_sel):
                    raw_patches.append((desc_sel, {"color": paired["color"]}))

        for d in confetti_slop:
            info = details.get(d.selector) or {}
            paired = _paired_clean_surface(root_luma, subtle=True)
            # Never auto-hide user text/badges with display:none; instead calm badge confetti
            # into restrained, high-contrast inline tags while preserving 100% of user content.
            child_counts: dict[str, int] = dict(info.get("child_class_counts") or {})
            best_child_cls = (
                max(child_counts.items(), key=lambda kv: kv[1])[0]
                if child_counts
                else None
            )
            raw_patches.append(
                (
                    d.selector,
                    {
                        "display": "flex",
                        "flex-wrap": "wrap",
                        "gap": "8px",
                        "background-image": "none",
                        "box-shadow": "none",
                        "background-color": "transparent",
                    },
                )
            )
            child_sel = (
                f"{d.selector} {best_child_cls}"
                if best_child_cls and _is_valid_patch_selector(f"{d.selector} {best_child_cls}")
                else f"{d.selector} > *"
            )
            if _is_valid_patch_selector(child_sel):
                raw_patches.append(
                    (
                        child_sel,
                        {
                            "border-radius": "0px",
                            "background-image": "none",
                            "box-shadow": "none",
                            "background-color": "transparent",
                            "border": "none",
                            "padding": "2px 4px",
                            "color": paired["color"],
                        },
                    )
                )

        for d in nested_slop:
            raw_patches.append(
                (d.selector, {"border": "none", "box-shadow": "none", "background-color": "transparent"})
            )

    # 10. material_or_palette_clash (ALWAYS contrast-safe paired cleanup!)
    for d in by_category.get("material_or_palette_clash", ()):
        sub = _defect_subkind(d)
        info = details.get(d.selector) or {}
        if sub == "twblue":
            if root_luma >= 0.4:
                raw_patches.append(
                    (d.selector, {"background-color": "#18181b", "color": "#ffffff", "border-color": "#18181b"})
                )
            else:
                raw_patches.append(
                    (d.selector, {"background-color": "#e2e8f0", "color": "#0f172a", "border-color": "#e2e8f0"})
                )
        elif sub == "blackslab":
            paired = _paired_clean_surface(root_luma, subtle=False)
            raw_patches.append(
                (
                    d.selector,
                    {
                        "background-color": paired["background-color"],
                        "color": paired["color"],
                        "border": f"1px solid {paired['border-color']}",
                    },
                )
            )
            desc_sel = f"{d.selector} h2, {d.selector} h3, {d.selector} p"
            if _is_valid_patch_selector(desc_sel):
                raw_patches.append((desc_sel, {"color": paired["color"]}))
        elif sub == "scrim":
            raw_patches.append((d.selector, {"background-color": "rgba(0, 0, 0, 0.20)"}))
        elif sub == "blueprint":
            raw_patches.append((d.selector, {"background-image": "none"}))
        else:
            paired = _paired_clean_surface(float(info.get("parent_bg_luma", root_luma)), subtle=False)
            raw_patches.append(
                (
                    d.selector,
                    {
                        "background-image": "none",
                        "background-color": paired["background-color"],
                        "color": paired["color"],
                        "border-color": paired["border-color"],
                    },
                )
            )

    # 11. baseline_grid_misalignment
    for d in by_category.get("baseline_grid_misalignment", ()):
        info = details.get(d.selector) or {}
        if "icon and label" in d.explanation.lower():
            raw_patches.append((d.selector, {"align-items": "center"}))
        else:
            p_disp = str(info.get("parent_display", ""))
            p_align = str(info.get("parent_align_items", "normal")).lower()
            p_sel = info.get("parent_selector")
            if p_align == "center":
                raw_patches.append((d.selector, {"margin-top": "0px", "transform": "none", "align-self": "center"}))
            elif "grid" in p_disp:
                raw_patches.append((d.selector, {"margin-top": "0px", "transform": "none", "align-self": "stretch"}))
                if p_sel and p_align in ("end", "flex-end") and _is_valid_patch_selector(str(p_sel)):
                    raw_patches.append((str(p_sel), {"align-items": "start"}))
            else:
                raw_patches.append((d.selector, {"margin-top": "0px", "transform": "none", "align-self": "flex-start"}))
                if p_sel and _is_valid_patch_selector(str(p_sel)):
                    raw_patches.append((str(p_sel), {"align-items": "flex-start"}))

    # 12. viewport_cta_below_fold_or_cut
    for d in by_category.get("viewport_cta_below_fold_or_cut", ()):
        info = details.get(d.selector) or {}
        inflated = list(info.get("inflated_ancestors") or [])
        if inflated:
            top_inf = inflated[0]
            decls = {}
            if float(top_inf.get("margin_top", 0)) > 40:
                decls["margin-top"] = "16px"
            if float(top_inf.get("padding_top", 0)) > 60:
                decls["padding-top"] = "20px"
            raw_patches.append((str(top_inf["selector"]), decls))
        else:
            raw_patches.append((d.selector, {"margin-top": "16px"}))

    # 13. typography_hierarchy_collapse
    for d in by_category.get("typography_hierarchy_collapse", ()):
        sub = _defect_subkind(d)
        if sub == "h1scale":
            target_h1 = (
                max(32, int(round(median_body_fs * 2.2)))
                if vp == "desktop"
                else max(28, int(round(median_body_fs * 1.9)))
            )
            raw_patches.append(
                (d.selector, {"font-size": f"{target_h1}px", "font-weight": "700", "line-height": "1.15"})
            )
        elif d.element_signature == "doc::font_sprawl":
            body_font = str(ctx.get("body_font") or "sans-serif")
            raw_patches.append((d.selector, {"font-family": body_font}))
        else:
            raw_patches.append(
                (d.selector, {"font-size": "16px", "line-height": "1.55", "letter-spacing": "0em"})
            )

    # 14. cramped_spacing_or_dead_void (sibling-aware for multi-card padding)
    if "cramped_spacing_or_dead_void" in by_category:
        pad_defects = [d for d in by_category["cramped_spacing_or_dead_void"] if _defect_subkind(d) == "pad"]
        other_spacing = [d for d in by_category["cramped_spacing_or_dead_void"] if _defect_subkind(d) != "pad"]
        groups, singles = _resolve_sibling_class_groups(pad_defects, details, class_audit)
        for shared_sel, _items in groups:
            raw_patches.append((shared_sel, {"padding": "22px"}))
        for d in singles:
            raw_patches.append((d.selector, {"padding": "22px"}))
        for d in other_spacing:
            sub = _defect_subkind(d)
            if sub == "gap":
                raw_patches.append((d.selector, {"gap": "20px"}))
            elif sub == "spacer":
                raw_patches.append((d.selector, {"height": "16px", "min-height": "0px"}))
            elif sub == "topvoid":
                raw_patches.append((d.selector, {"padding-top": "24px", "margin-top": "0px"}))
            else:
                raw_patches.append((d.selector, {"padding": "22px", "gap": "20px"}))

    return _merge_patches(raw_patches)


# ---------------------------------------------------------------------------
# Verified Commit Loop: synthesize_verified_repairs(page, defects, *, max_rounds=2)
# ---------------------------------------------------------------------------


def _combine_patch_lists(
    existing: Sequence[CSSPatch],
    additions: Sequence[CSSPatch],
) -> list[CSSPatch]:
    pairs: list[tuple[str, dict[str, str]]] = [
        (p.selector, dict(p.declarations)) for p in existing
    ]
    pairs.extend((p.selector, dict(p.declarations)) for p in additions)
    return _merge_patches(pairs)


def synthesize_verified_repairs(
    page: Page,
    defects: Sequence[DetectedDefect] | None = None,
    *,
    viewport: str | None = None,
    before_snapshot: PageSnapshot | None = None,
    max_rounds: int = 2,
    force_important: bool = False,
    time_budget_ms: float = 2500.0,
    max_prune_evals: int = 16,
) -> AutoRepairResult:
    """Synthesize, verify live on Playwright, and prune CSS repairs cleanly within budget."""
    t0 = time.perf_counter()

    seed_defects = list(defects) if defects is not None else []
    vp = _infer_viewport(page, seed_defects, viewport)

    if before_snapshot is None:
        before_snap = detect_defects(page, viewport=vp)
    else:
        before_snap = before_snapshot

    before_defects = list(before_snap.defects) if defects is None else seed_defects
    css_before, non_css_defects = classify_non_css_defects(before_defects)

    if not css_before:
        clean_anti_hack = check_anti_hack(before=before_snap, after=before_snap, patches=())
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AutoRepairResult(
            css_patches=[],
            verified_css="",
            before_defects=before_defects,
            after_defects=list(before_defects),
            non_css_defects=non_css_defects,
            resolved_count=0,
            remaining_css_count=0,
            full_css_fixed=True,
            full_page_fixed=len(non_css_defects) == 0,
            anti_hack=clean_anti_hack,
            used_force_important=bool(force_important),
            rounds_run=0,
            verify_ms=elapsed_ms,
        )

    committed_patches: list[CSSPatch] = []
    committed_ver: VerificationResult | None = None
    active_force_important = bool(force_important)
    current_remaining_css = list(css_before)
    rounds_run = 0
    total_rounds = max(1, int(max_rounds))

    for round_idx in range(1, total_rounds + 1):
        if not current_remaining_css:
            break
        rounds_run = round_idx

        # If we already have committed patches from Round 1, temporarily apply them
        # while planning Round 2 so the live DOM reflects post-Round-1 geometry/colors!
        temp_handle = None
        try:
            if committed_patches:
                temp_css = render_patches_css(
                    committed_patches, force_important=active_force_important
                )
                temp_handle = page.add_style_tag(content=temp_css)
                page.evaluate(
                    "(el) => { if (el) el.setAttribute('data-pixelcritic-plan', '1'); "
                    "return new Promise(r => requestAnimationFrame(r)); }",
                    temp_handle,
                )
            round_candidates = plan_css_patches(page, current_remaining_css, viewport=vp)
        finally:
            if temp_handle is not None:
                try:
                    page.evaluate(
                        "(el) => { if (el && el.isConnected) el.remove(); "
                        "document.querySelectorAll('style[data-pixelcritic-plan=\"1\"]').forEach(n => n.remove()); "
                        "void document.documentElement.offsetHeight; }",
                        temp_handle,
                    )
                    temp_handle.dispose()
                except Exception:
                    pass

        if not round_candidates:
            break

        merged_bundle = _combine_patch_lists(committed_patches, round_candidates)
        prev_fixed = committed_ver.fixed_count if committed_ver is not None else 0
        target_cats = sorted({d.category for d in before_defects})

        if merged_bundle == committed_patches:
            if not active_force_important and current_remaining_css and committed_patches:
                imp_ver = verify_css_patches_on_page(
                    page=page,
                    patches=committed_patches,
                    viewport=vp,
                    before_snapshot=before_snap,
                    target_categories=target_cats,
                    force_important=True,
                )
                if (
                    imp_ver.anti_hack.passed
                    and len(imp_ver.invalid_selectors) == 0
                    and len(imp_ver.new_regressions) == 0
                    and imp_ver.fixed_count > prev_fixed
                ):
                    active_force_important = True
                    committed_ver = imp_ver
                    current_remaining_css, non_css_defects = classify_non_css_defects(
                        imp_ver.remaining_defects
                    )
            break

        bundle_ver = verify_css_patches_on_page(
            page=page,
            patches=merged_bundle,
            viewport=vp,
            before_snapshot=before_snap,
            target_categories=target_cats,
            force_important=active_force_important,
        )

        # Fallback to force_important=True ONLY if clean CSS had 0 effect due to inline style specificity
        if (
            not active_force_important
            and bundle_ver.anti_hack.passed
            and len(bundle_ver.invalid_selectors) == 0
            and bundle_ver.fixed_count <= prev_fixed
        ):
            imp_ver = verify_css_patches_on_page(
                page=page,
                patches=merged_bundle,
                viewport=vp,
                before_snapshot=before_snap,
                target_categories=target_cats,
                force_important=True,
            )
            if (
                imp_ver.anti_hack.passed
                and len(imp_ver.invalid_selectors) == 0
                and len(imp_ver.new_regressions) == 0
                and imp_ver.fixed_count > prev_fixed
            ):
                active_force_important = True
                bundle_ver = imp_ver

        # Fast-path commit: entire bundle is clean, zero regressions, anti-hack passed, strictly improves!
        if (
            bundle_ver.anti_hack.passed
            and len(bundle_ver.invalid_selectors) == 0
            and len(bundle_ver.new_regressions) == 0
            and bundle_ver.fixed_count > prev_fixed
        ):
            committed_patches = merged_bundle
            committed_ver = bundle_ver
            current_remaining_css, non_css_defects = classify_non_css_defects(
                bundle_ver.remaining_defects
            )
            if not current_remaining_css:
                break
            continue

        # Bounded binary-split verified pruning: handles 100+ patch legacy pages in O(log N)
        # instead of O(N) Playwright roundtrips while staying strictly within time_budget_ms.
        working_patches = list(committed_patches)
        working_ver = committed_ver
        working_fixed = prev_fixed
        prune_evals = 0

        def _within_budget() -> bool:
            return (
                prune_evals < max_prune_evals
                and ((time.perf_counter() - t0) * 1000.0) < time_budget_ms
            )

        def _prune_chunk(chunk: Sequence[CSSPatch]) -> None:
            nonlocal working_patches, working_ver, working_fixed, prune_evals
            if not chunk or not _within_budget():
                return
            trial_patches = _combine_patch_lists(working_patches, chunk)
            if trial_patches == working_patches:
                return
            prune_evals += 1
            trial_ver = verify_css_patches_on_page(
                page=page,
                patches=trial_patches,
                viewport=vp,
                before_snapshot=before_snap,
                target_categories=target_cats,
                force_important=active_force_important,
            )
            if (
                trial_ver.anti_hack.passed
                and len(trial_ver.invalid_selectors) == 0
                and len(trial_ver.new_regressions) == 0
                and (trial_ver.fixed_count > working_fixed or trial_ver.partial_improvement)
            ):
                working_patches = trial_patches
                working_ver = trial_ver
                working_fixed = trial_ver.fixed_count
                return
            if len(chunk) > 1 and _within_budget():
                mid = len(chunk) // 2
                _prune_chunk(chunk[:mid])
                _prune_chunk(chunk[mid:])

        if len(round_candidates) <= 8:
            for cand in round_candidates:
                if not _within_budget():
                    break
                _prune_chunk([cand])
        else:
            # Start with binary split directly since the full bundle already failed above.
            mid0 = len(round_candidates) // 2
            _prune_chunk(round_candidates[:mid0])
            _prune_chunk(round_candidates[mid0:])

        if working_ver is not None and working_fixed > prev_fixed:
            committed_patches = working_patches
            committed_ver = working_ver
            current_remaining_css, non_css_defects = classify_non_css_defects(
                working_ver.remaining_defects
            )
            if not current_remaining_css or ((time.perf_counter() - t0) * 1000.0) >= time_budget_ms:
                break
        else:
            break

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if committed_ver is None:
        clean_anti_hack = check_anti_hack(before=before_snap, after=before_snap, patches=())
        return AutoRepairResult(
            css_patches=[],
            verified_css="",
            before_defects=before_defects,
            after_defects=list(before_defects),
            non_css_defects=non_css_defects,
            resolved_count=0,
            remaining_css_count=len(css_before),
            full_css_fixed=False,
            full_page_fixed=False,
            anti_hack=clean_anti_hack,
            used_force_important=active_force_important,
            rounds_run=rounds_run,
            verify_ms=elapsed_ms,
        )

    after_defects = list(committed_ver.remaining_defects) + list(committed_ver.new_regressions)
    rem_css, final_non_css = classify_non_css_defects(after_defects)

    return AutoRepairResult(
        css_patches=committed_patches,
        verified_css=committed_ver.verified_css,
        before_defects=before_defects,
        after_defects=after_defects,
        non_css_defects=final_non_css,
        resolved_count=committed_ver.resolved_count,
        remaining_css_count=len(rem_css),
        full_css_fixed=bool(
            committed_ver.anti_hack.passed
            and len(committed_ver.new_regressions) == 0
            and len(rem_css) == 0
        ),
        full_page_fixed=bool(committed_ver.full_page_fixed),
        anti_hack=committed_ver.anti_hack,
        used_force_important=active_force_important,
        rounds_run=rounds_run,
        verify_ms=elapsed_ms,
    )


__all__ = [
    "AutoRepairResult",
    "NonCSSDefect",
    "classify_non_css_defects",
    "plan_css_patches",
    "synthesize_verified_repairs",
]
