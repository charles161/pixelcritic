# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic 14-class Playwright structural, accessibility, and anti-slop oracle."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from playwright.sync_api import Page

from pixelcritic.taxonomy import SEVERITY_RANK, is_valid_category


@dataclass(frozen=True)
class DetectedDefect:
    """Single deterministically detected UI defect with numeric metric for RL tracking."""

    category: str
    severity: str
    viewport: str
    bbox_1000: tuple[int, int, int, int]
    selector: str
    metric_value: float
    threshold: float
    higher_is_better: bool
    explanation: str
    element_signature: str
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def is_non_css(self) -> bool:
        """Return True when this defect requires an asset/markup fix rather than CSS."""
        return is_non_css_defect(self)


def is_non_css_defect(defect: DetectedDefect) -> bool:
    """Return True when a detected defect cannot be honestly fixed via CSS alone."""
    ev = defect.evidence or {}
    if ev.get("asset_missing") is True or ev.get("fix_type") == "asset_or_markup":
        return True
    if ev.get("css_fixable") is False:
        return True
    if defect.category == "broken_or_unmatted_image":
        low = defect.explanation.lower()
        if "failed to load" in low or "naturalwidth=0" in low:
            return True
    return False


@dataclass(frozen=True)
class PageSnapshot:
    """Complete deterministic oracle snapshot of a rendered viewport."""

    viewport: str
    width: int
    height: int
    defects: list[DetectedDefect]
    fold_text_chars: int
    fold_interactive_count: int
    element_states: dict[str, dict[str, Any]]
    scores: dict[str, float]
    interactive_controls: dict[str, dict[str, Any]] = field(default_factory=dict)


_SHARED_DOM_HELPERS_JS: str = r"""
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const escCss = (s) => {
    if (typeof CSS !== "undefined" && typeof CSS.escape === "function") {
      return CSS.escape(s);
    }
    return String(s).replace(/([^\w-])/g, "\\$1");
  };
  const escAttr = (s) => String(s).replace(/\\/g, "\\\\").replace(/"/g, '\\"');

  const parseColor = (str) => {
    if (!str || str === "transparent") return { r: 0, g: 0, b: 0, a: 0 };
    const m = str.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)/i);
    if (m) {
      let a = 1;
      if (m[4] !== undefined) {
        a = m[4].endsWith("%") ? parseFloat(m[4]) / 100 : parseFloat(m[4]);
      }
      return {
        r: clamp(parseFloat(m[1]), 0, 255),
        g: clamp(parseFloat(m[2]), 0, 255),
        b: clamp(parseFloat(m[3]), 0, 255),
        a: Number.isFinite(a) ? clamp(a, 0, 1) : 1,
      };
    }
    const ms = str.match(/color\(\s*srgb\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)(?:\s*\/\s*([\d.]+%?))?\s*\)/i);
    if (ms) {
      let a = 1;
      if (ms[4] !== undefined) {
        a = ms[4].endsWith("%") ? parseFloat(ms[4]) / 100 : parseFloat(ms[4]);
      }
      return {
        r: clamp(parseFloat(ms[1]) * 255, 0, 255),
        g: clamp(parseFloat(ms[2]) * 255, 0, 255),
        b: clamp(parseFloat(ms[3]) * 255, 0, 255),
        a: Number.isFinite(a) ? clamp(a, 0, 1) : 1,
      };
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

  const contrastRatio = (fg, bg) => {
    const l1 = relLum(fg);
    const l2 = relLum(bg);
    const hi = Math.max(l1, l2);
    const lo = Math.min(l1, l2);
    return Math.round(((hi + 0.05) / (lo + 0.05)) * 100) / 100;
  };

  const getEffectiveOpacity = (el) => {
    let op = 1.0;
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const st = window.getComputedStyle(cur);
      const v = parseFloat(st.opacity);
      if (Number.isFinite(v)) op *= clamp(v, 0, 1);
      if (op <= 0) return 0;
      cur = cur.parentElement;
    }
    return op;
  };

  const getEffectiveDisplay = (el) => {
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const d = window.getComputedStyle(cur).display;
      if (d === "none") return "none";
      cur = cur.parentElement;
    }
    return window.getComputedStyle(el).display || "";
  };

  const effectiveBgInfo = (el) => {
    const layers = [];
    let cur = el;
    let hasBgImage = false;
    while (cur && cur.nodeType === 1) {
      const st = window.getComputedStyle(cur);
      const bg = parseColor(st.backgroundColor);
      const op = parseFloat(st.opacity);
      const effA = bg.a * (Number.isFinite(op) ? clamp(op, 0, 1) : 1);
      const bgImg = st.backgroundImage || "none";
      if (bgImg !== "none" && /(?:url|gradient)\s*\(/i.test(bgImg)) {
        if (cur === el && effA >= 0.85) {
          // Element itself has an opaque/semi-opaque solid backgroundColor
        } else if (layers.length === 0 || layers.every((l) => l.a < 0.85)) {
          hasBgImage = true;
        }
      }
      if (effA > 0) {
        layers.push({ r: bg.r, g: bg.g, b: bg.b, a: effA });
      }
      if (effA >= 0.999) break;
      cur = cur.parentElement;
    }
    let acc = { r: 255, g: 255, b: 255, a: 1 };
    for (let i = layers.length - 1; i >= 0; i--) {
      acc = composite(layers[i], acc);
    }
    return { color: acc, hasBgImage };
  };

  const effectiveBg = (el) => effectiveBgInfo(el).color;

  const isUnique = (sel, el) => {
    try {
      const list = document.querySelectorAll(sel);
      return list.length === 1 && list[0] === el;
    } catch (_e) {
      return false;
    }
  };

  const cleanClasses = (el) => {
    const raw = typeof el.className === "string" ? el.className : (el.getAttribute("class") || "");
    return raw
      .split(/\s+/)
      .map((c) => c.trim())
      .filter((c) => /^[a-zA-Z_-][a-zA-Z0-9_-]{0,40}$/.test(c));
  };

  const nthOfTypePart = (el) => {
    const tag = el.tagName.toLowerCase();
    const parent = el.parentElement;
    if (!parent) return tag;
    let idx = 0;
    let total = 0;
    for (const child of parent.children) {
      if (child.tagName === el.tagName) {
        total += 1;
        if (child === el) idx = total;
      }
    }
    if (total <= 1) return tag;
    return `${tag}:nth-of-type(${idx})`;
  };

  const domSignature = (el) => {
    const parts = [];
    let cur = el;
    while (cur && cur.nodeType === 1 && cur !== document.documentElement) {
      const tag = cur.tagName.toLowerCase();
      if (tag === "body") {
        parts.unshift("body");
        break;
      }
      parts.unshift(nthOfTypePart(cur));
      cur = cur.parentElement;
    }
    return parts.join(">") || el.tagName.toLowerCase();
  };

  const buildUniqueSelector = (el) => {
    if (!el || el === document.documentElement) return "html";
    if (el === document.body) return "body";
    if (el.id) {
      const idSel = "#" + escCss(el.id);
      if (isUnique(idSel, el)) return idSel;
    }
    const testId = el.getAttribute("data-testid");
    if (testId) {
      const tidSel = `[data-testid="${escAttr(testId)}"]`;
      if (isUnique(tidSel, el)) return tidSel;
    }
    const tag = el.tagName.toLowerCase();
    const classes = cleanClasses(el);
    for (let i = 0; i < Math.min(classes.length, 3); i++) {
      const cSel = `${tag}.${escCss(classes[i])}`;
      if (isUnique(cSel, el)) return cSel;
    }
    if (classes.length >= 2) {
      const c2 = `${tag}.${escCss(classes[0])}.${escCss(classes[1])}`;
      if (isUnique(c2, el)) return c2;
    }
    const parts = [];
    let cur = el;
    let depth = 0;
    while (cur && cur.nodeType === 1 && cur !== document.documentElement && depth < 12) {
      if (cur.id) {
        const anchor = "#" + escCss(cur.id);
        if (isUnique(anchor, cur)) {
          parts.unshift(anchor);
          const candidate = parts.join(" > ");
          if (isUnique(candidate, el)) return candidate;
          break;
        }
      }
      const cTag = cur.tagName.toLowerCase();
      if (cTag === "body") {
        parts.unshift("body");
        const candidate = parts.join(" > ");
        if (isUnique(candidate, el)) return candidate;
        break;
      }
      const cls = cleanClasses(cur);
      let seg = nthOfTypePart(cur);
      if (cls.length > 0 && !seg.includes(":nth-of-type")) {
        seg = `${cTag}.${escCss(cls[0])}`;
      }
      parts.unshift(seg);
      const candidate = parts.join(" > ");
      if (isUnique(candidate, el)) return candidate;
      cur = cur.parentElement;
      depth += 1;
    }
    const full = [];
    cur = el;
    while (cur && cur.nodeType === 1 && cur !== document.documentElement) {
      const cTag = cur.tagName.toLowerCase();
      if (cTag === "body") {
        full.unshift("body");
        break;
      }
      full.unshift(nthOfTypePart(cur));
      cur = cur.parentElement;
    }
    return full.join(" > ");
  };

  const isDecorativeEl = (el, st, rect, textLen) => {
    if (!el || el.nodeType !== 1) return false;
    const tag = el.tagName.toLowerCase();
    if (
      /^(html|body|h[1-6]|main|header|nav|footer|article|section|form|table|thead|tbody|tr|td|th|ul|ol|p|blockquote|pre|code|img|video|canvas|button|a|input|select|textarea|label)$/.test(tag)
    ) {
      return false;
    }
    if (el.hasAttribute("data-primary-cta")) return false;
    const role = (el.getAttribute("role") || "").toLowerCase();
    if (["button", "tab", "link", "menuitem", "switch", "checkbox", "heading", "main", "navigation", "form"].includes(role)) {
      return false;
    }
    if (el.querySelector("h1,h2,h3,h4,h5,h6,button,a,input,select,textarea,form,p,article,table,img,video,canvas,[data-primary-cta]")) {
      return false;
    }
    const clsId = ((typeof el.className === "string" ? el.className : (el.getAttribute("class") || "")) + " " + (el.id || "")).toLowerCase();
    if (/(?:^|\s|[-_])(pc-card|pc-kpi|pc-main|pc-hero|pc-grid|pc-sidebar|pc-form)/.test(clsId)) {
      return false;
    }
    if (
      el.getAttribute("aria-hidden") === "true" ||
      el.getAttribute("data-decorative") === "true" ||
      el.getAttribute("data-slop-badge") === "true"
    ) {
      return true;
    }
    if (st.pointerEvents === "none" && textLen === 0) {
      return true;
    }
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
      const allKidsDeco = visKids.every((c) => {
        const cs = window.getComputedStyle(c);
        const cr = c.getBoundingClientRect();
        const ct = (c.innerText || c.textContent || "").replace(/\s+/g, " ").trim();
        return isDecorativeEl(c, cs, cr, ct.length);
      });
      if (allKidsDeco) return true;
    }
    return false;
  };

  const inspectOneElement = (el, vw, vh) => {
    const st = window.getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    const effDisplay = getEffectiveDisplay(el);
    const effVis = st.visibility || "visible";
    const effOp = getEffectiveOpacity(el);
    const txt = (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim();
    const visible =
      effDisplay !== "none" &&
      effVis !== "hidden" &&
      effVis !== "collapse" &&
      effOp >= 0.15 &&
      rect.width >= 1 &&
      rect.height >= 1;
    const inViewport =
      visible &&
      rect.right > 0 &&
      rect.left < vw &&
      rect.bottom > 0 &&
      rect.top < vh;
    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute("role") || "").toLowerCase();
    const isInteractive =
      (tag === "a" && el.hasAttribute("href")) ||
      tag === "button" ||
      (tag === "input" && (el.getAttribute("type") || "text").toLowerCase() !== "hidden") ||
      tag === "select" ||
      tag === "textarea" ||
      tag === "summary" ||
      ["button", "tab", "link", "menuitem", "switch", "checkbox"].includes(role);
    return {
      visible,
      display: effDisplay,
      visibility: effVis,
      opacity: Math.round(effOp * 1000) / 1000,
      rect: {
        left: Math.round(rect.left * 100) / 100,
        top: Math.round(rect.top * 100) / 100,
        right: Math.round(rect.right * 100) / 100,
        bottom: Math.round(rect.bottom * 100) / 100,
        width: Math.round(rect.width * 100) / 100,
        height: Math.round(rect.height * 100) / 100,
      },
      in_viewport: inViewport,
      is_decorative: isDecorativeEl(el, st, rect, txt.length),
      text_len: txt.length,
      tag,
      classes: cleanClasses(el),
      signature: domSignature(el),
      parent_signature: el.parentElement ? domSignature(el.parentElement) : "",
      is_interactive: isInteractive,
      position: st.position || "static",
      transform: st.transform || "none",
    };
  };

  const inspectSelectorList = (selectors, vw, vh) => {
    const out = {};
    for (const sel of selectors || []) {
      if (!sel || typeof sel !== "string") continue;
      let matchedNodes = [];
      let invalid = false;
      try {
        matchedNodes = Array.from(document.querySelectorAll(sel));
      } catch (_e) {
        invalid = true;
      }
      if (invalid || matchedNodes.length === 0) {
        out[sel] = {
          matched: false,
          match_count: 0,
          invalid_selector: invalid,
          visible: false,
          display: "",
          visibility: "",
          opacity: 0.0,
          rect: { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 },
          in_viewport: false,
          is_decorative: false,
          text_len: 0,
          nodes: [],
        };
        continue;
      }
      const nodeStates = matchedNodes.slice(0, 12).map((n) => inspectOneElement(n, vw, vh));
      const primary = nodeStates[0];
      out[sel] = {
        matched: true,
        match_count: matchedNodes.length,
        invalid_selector: false,
        visible: primary.visible,
        display: primary.display,
        visibility: primary.visibility,
        opacity: primary.opacity,
        rect: primary.rect,
        in_viewport: primary.in_viewport,
        is_decorative: nodeStates.every((ns) => ns.is_decorative),
        text_len: primary.text_len,
        tag: primary.tag,
        position: primary.position,
        transform: primary.transform,
        nodes: nodeStates,
      };
    }
    return out;
  };
"""

_INSPECT_SELECTORS_JS: str = (
    "(arg) => {\n"
    "  const selectors = Array.isArray(arg) ? arg : (arg && arg.selectors ? arg.selectors : []);\n"
    "  const vw = Math.max(1, Math.round((!Array.isArray(arg) && arg && arg.viewportWidth) || document.documentElement.clientWidth || window.innerWidth || 1440));\n"
    "  const vh = Math.max(1, Math.round((!Array.isArray(arg) && arg && arg.viewportHeight) || document.documentElement.clientHeight || window.innerHeight || 900));\n"
    + _SHARED_DOM_HELPERS_JS
    + "\n  return inspectSelectorList(selectors, vw, vh);\n}\n"
)

_DETECT_DEFECTS_JS: str = (
    "(opts) => {\n"
    "  const viewportKind = (opts && opts.viewport) === 'mobile' ? 'mobile' : 'desktop';\n"
    "  const extraSelectors = (opts && Array.isArray(opts.extraSelectors)) ? opts.extraSelectors : [];\n"
    "  const defaultW = viewportKind === 'mobile' ? 390 : 1440;\n"
    "  const defaultH = viewportKind === 'mobile' ? 844 : 900;\n"
    "  const vw = Math.max(1, Math.round((opts && opts.viewportWidth) || defaultW));\n"
    "  const vh = Math.max(1, Math.round((opts && opts.viewportHeight) || defaultH));\n"
    "  const docEl = document.documentElement;\n"
    "  const body = document.body;\n"
    + _SHARED_DOM_HELPERS_JS
    + r"""
  const toBbox1000 = (x1Px, y1Px, x2Px, y2Px) => {
    const x1 = clamp(Math.round((x1Px / vw) * 1000), 0, 999);
    const x2 = clamp(Math.round((x2Px / vw) * 1000), x1 + 1, 1000);
    const y1 = clamp(Math.round((y1Px / vh) * 1000), 0, 999);
    const y2 = clamp(Math.round((y2Px / vh) * 1000), y1 + 1, 1000);
    return [x1, y1, x2, y2];
  };

  const rectToBbox = (r) => toBbox1000(r.left, r.top, r.right, r.bottom);

  const unionRects = (rects) => {
    let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
    for (const r of rects) {
      if (r.left < x1) x1 = r.left;
      if (r.top < y1) y1 = r.top;
      if (r.right > x2) x2 = r.right;
      if (r.bottom > y2) y2 = r.bottom;
    }
    if (!Number.isFinite(x1)) return { left: 0, top: 0, right: vw, bottom: vh, width: vw, height: vh };
    return { left: x1, top: y1, right: x2, bottom: y2, width: Math.max(0, x2 - x1), height: Math.max(0, y2 - y1) };
  };

  const SKIP_TAGS = new Set([
    "script", "style", "noscript", "template", "meta", "link", "head", "title", "br", "wbr",
    "path", "circle", "rect", "line", "polygon", "polyline", "ellipse", "g", "defs",
    "clippath", "lineargradient", "radialgradient", "stop", "use", "symbol", "mask", "filter",
    "option", "optgroup",
  ]);
  const INTERACTIVE_TAGS = new Set(["a", "button", "input", "select", "textarea", "summary"]);
  const INTERACTIVE_ROLES = new Set(["button", "tab", "link", "menuitem", "switch", "checkbox"]);

  const directText = (el) => {
    let out = "";
    for (const n of el.childNodes) {
      if (n.nodeType === 3 && n.nodeValue) out += n.nodeValue;
    }
    return out.replace(/\s+/g, " ").trim();
  };

  const visibleText = (el) => (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim();

  const isClippedByOverflowAncestor = (el, axis) => {
    let cur = el.parentElement;
    while (cur && cur.nodeType === 1 && cur !== docEl && cur !== body) {
      const cs = window.getComputedStyle(cur);
      const ov = axis === "x" ? (cs.overflowX || cs.overflow) : (cs.overflowY || cs.overflow);
      if (ov === "hidden" || ov === "auto" || ov === "scroll" || ov === "clip") {
        const cr = cur.getBoundingClientRect();
        if (axis === "x" && cr.right <= vw + 2 && cr.left >= -2) return true;
        if (axis === "y" && cr.bottom <= vh + 2 && cr.top >= -2) return true;
      }
      cur = cur.parentElement;
    }
    return false;
  };

  const getClippedRect = (el, rawRect) => {
    let left = rawRect.left, top = rawRect.top, right = rawRect.right, bottom = rawRect.bottom;
    let cur = el.parentElement;
    while (cur && cur.nodeType === 1 && cur !== docEl && cur !== body) {
      const cs = window.getComputedStyle(cur);
      const ovX = cs.overflowX || cs.overflow;
      const ovY = cs.overflowY || cs.overflow;
      if (ovX === "hidden" || ovX === "auto" || ovX === "scroll" || ovX === "clip") {
        const cr = cur.getBoundingClientRect();
        left = Math.max(left, cr.left);
        right = Math.min(right, cr.right);
      }
      if (ovY === "hidden" || ovY === "auto" || ovY === "scroll" || ovY === "clip") {
        const cr = cur.getBoundingClientRect();
        top = Math.max(top, cr.top);
        bottom = Math.min(bottom, cr.bottom);
      }
      cur = cur.parentElement;
    }
    return {
      left,
      top,
      right,
      bottom,
      width: Math.max(0, right - left),
      height: Math.max(0, bottom - top),
    };
  };

  const countTextLines = (el) => {
    const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    const tops = [];
    let node;
    while ((node = walker.nextNode())) {
      if (!node.nodeValue || !node.nodeValue.trim()) continue;
      const range = document.createRange();
      range.selectNodeContents(node);
      for (const r of Array.from(range.getClientRects())) {
        if (r.width < 1 || r.height < 1) continue;
        if (!tops.some((t) => Math.abs(t - r.top) < 5)) {
          tops.push(r.top);
        }
      }
    }
    return tops.length;
  };

  const splitTopLevelCommas = (str) => {
    const parts = [];
    let buf = "";
    let depth = 0;
    for (const ch of str) {
      if (ch === "(") depth += 1;
      else if (ch === ")") depth = Math.max(0, depth - 1);
      if (ch === "," && depth === 0) {
        parts.push(buf.trim());
        buf = "";
      } else {
        buf += ch;
      }
    }
    if (buf.trim()) parts.push(buf.trim());
    return parts;
  };

  const isPurpleOrNeonColor = (c) => {
    const isPurpleIndigo = c.b >= 175 && c.r >= 75 && c.g <= 165 && (c.b - c.g) >= 35;
    const isNeonCyan = c.g >= 180 && c.b >= 200 && c.r <= 120;
    const isNeonMagenta = c.r >= 190 && c.b >= 180 && c.g <= 110;
    return isPurpleIndigo || isNeonCyan || isNeonMagenta;
  };

  const isPurpleAiGradientColor = (c) => {
    // Matches #6366f1 (99,102,241), #8b5cf6 (139,92,246), #a855f7 (168,85,247), #7c3aed (124,58,237)
    return c.b >= 185 && c.r >= 80 && c.g <= 155 && (c.b - c.g) >= 40;
  };

  const isDefaultTailwindBlue = (c) => {
    if (c.a < 0.7) return false;
    const dist = (tr, tg, tb) => Math.hypot(c.r - tr, c.g - tg, c.b - tb);
    return dist(37, 99, 235) <= 28 || dist(59, 130, 246) <= 28 || dist(29, 78, 216) <= 22;
  };

  const rootBgCol = effectiveBg(body || docEl);
  const rootLuma = relLum(rootBgCol);
  const docScrollWidth = Math.max(vw, docEl ? docEl.scrollWidth : 0, body ? body.scrollWidth : 0);
  const docScrollHeight = Math.max(vh, docEl ? docEl.scrollHeight : 0, body ? body.scrollHeight : 0);
  const maxScrollY = Math.max(0, docScrollHeight - vh);

  const defects = [];
  const seenDefectKeys = new Set();
  const addDefect = (d) => {
    const key = `${d.category}::${d.element_signature}`;
    if (seenDefectKeys.has(key)) return;
    seenDefectKeys.add(key);
    defects.push(d);
  };

  // Pre-collect visible DOM metadata in a single pass
  const allEls = body ? Array.from(body.querySelectorAll("*")) : [];
  const metaList = [];
  const metaMap = new Map();

  for (const el of allEls) {
    const tag = el.tagName.toLowerCase();
    if (SKIP_TAGS.has(tag)) continue;
    const st = window.getComputedStyle(el);
    const effDisplay = getEffectiveDisplay(el);
    if (effDisplay === "none") continue;
    if (st.visibility === "hidden" || st.visibility === "collapse") continue;
    if (st.contentVisibility === "hidden") continue;
    const closedDetails = el.closest ? el.closest("details:not([open])") : null;
    if (closedDetails && el !== closedDetails && !(el.closest && el.closest("summary"))) continue;
    const effOp = getEffectiveOpacity(el);
    if (effOp < 0.05) continue;

    const rect = el.getBoundingClientRect();
    const isBrokenCandidate = tag === "img" && (!el.complete || el.naturalWidth === 0 || el.naturalHeight === 0);
    if (!isBrokenCandidate) {
      if (typeof el.checkVisibility === "function") {
        try {
          if (!el.checkVisibility({ contentVisibilityAuto: true })) continue;
        } catch (_e) {}
      }
      if (rect.width < 1 || rect.height < 1) continue;
    }

    const inFold = rect.right > 0 && rect.left < vw && rect.bottom > 0 && rect.top < vh;
    const nearFold = rect.bottom >= 0 && rect.top < vh;
    const dTxt = directText(el);
    const fullTxt = visibleText(el);
    const role = (el.getAttribute("role") || "").toLowerCase();
    const isInteractive =
      (tag === "a" && el.hasAttribute("href")) ||
      tag === "button" ||
      (tag === "input" && (el.getAttribute("type") || "text").toLowerCase() !== "hidden") ||
      tag === "select" ||
      tag === "textarea" ||
      tag === "summary" ||
      INTERACTIVE_ROLES.has(role);

    const rec = {
      el,
      tag,
      st,
      rect,
      effOp,
      inFold,
      nearFold,
      dTxt,
      fullTxt,
      role,
      isInteractive,
      ariaHidden: el.getAttribute("aria-hidden") === "true" || Boolean(el.closest('[aria-hidden="true"]')),
    };
    metaList.push(rec);
    metaMap.set(el, rec);
  }

  // Compute fold_text_chars and fold_interactive_count cleanly
  let foldTextChars = 0;
  let foldInteractiveCount = 0;
  for (const rec of metaList) {
    if (rec.ariaHidden || rec.effOp < 0.15) continue;
    if (!rec.inFold) continue;
    if (rec.dTxt.length > 0) {
      foldTextChars += rec.dTxt.length;
    }
    if (rec.isInteractive) {
      foldInteractiveCount += 1;
    }
  }

  // =========================================================================
  // 1. horizontal_overflow (critical)
  // =========================================================================
  if (docScrollWidth > vw + 2) {
    const isDocRtl = (window.getComputedStyle(docEl).direction || "").toLowerCase() === "rtl";
    const offenders = [];
    for (const rec of metaList) {
      const overflowsRight = rec.rect.right > vw + 2;
      const overflowsLeft = isDocRtl && rec.rect.left < -2;
      if (overflowsRight || overflowsLeft) {
        if (isClippedByOverflowAncestor(rec.el, "x")) continue;
        const amt = Math.max(overflowsRight ? rec.rect.right - vw : 0, overflowsLeft ? -rec.rect.left : 0);
        offenders.push({ rec, amt });
      }
    }
    if (offenders.length > 0) {
      offenders.sort((a, b) => {
        if (Math.abs(b.amt - a.amt) > 2) return b.amt - a.amt;
        // Prefer more specific (deeper) element when amounts match
        return domSignature(b.rec.el).length - domSignature(a.rec.el).length;
      });
      const primary = offenders[0].rec;
      const foldOffenders = offenders.filter((o) => o.rec.rect.bottom > 0 && o.rec.rect.top < vh);
      const uRect = unionRects((foldOffenders.length > 0 ? foldOffenders : offenders).map((o) => o.rec.rect));
      const excess = Math.round((docScrollWidth - vw) * 100) / 100;
      addDefect({
        category: "horizontal_overflow",
        severity: "critical",
        viewport: viewportKind,
        bbox_1000: rectToBbox(uRect),
        selector: buildUniqueSelector(primary.el),
        metric_value: excess,
        threshold: 1.0,
        higher_is_better: false,
        explanation: `Document scrollWidth (${docScrollWidth}px) exceeds viewport (${vw}px) by ${excess}px.`,
        element_signature: "doc::horizontal_overflow",
      });
    }
  }

  // =========================================================================
  // 2. text_clipping_truncation (major)
  // =========================================================================
  for (const rec of metaList) {
    if (!rec.inFold) continue;
    if (rec.ariaHidden) continue;
    if (["img", "svg", "hr", "video", "canvas", "table", "thead", "tbody", "tr"].includes(rec.tag)) continue;
    if (rec.role === "progressbar") continue;
    const ovX = rec.st.overflowX || rec.st.overflow;
    const ovY = rec.st.overflowY || rec.st.overflow;
    const hidesX = ovX === "hidden" || ovX === "clip";
    const hidesY = ovY === "hidden" || ovY === "clip";
    if (!hidesX && !hidesY) continue;

    // Skip standard visually-hidden accessibility (.sr-only) spans/elements
    const clipVal = (rec.st.clip || "").replace(/\s+/g, "");
    const clipPathVal = (rec.st.clipPath || "").replace(/\s+/g, "");
    const isSrOnly =
      (rec.rect.width <= 2 && rec.rect.height <= 2 && hidesX && hidesY) ||
      clipVal === "rect(0px,0px,0px,0px)" ||
      clipVal === "rect(1px,1px,1px,1px)" ||
      clipPathVal.includes("inset(50%)") ||
      rec.el.classList.contains("sr-only") ||
      rec.el.classList.contains("visually-hidden");
    if (isSrOnly) continue;

    const isInputControl = rec.tag === "input" || rec.tag === "textarea";
    const textContent = isInputControl ? String(rec.el.value || rec.el.placeholder || "").trim() : rec.fullTxt;
    if (!textContent) continue;

    // Avoid blaming an outer wrapper if it has no direct text and a descendant itself has overflow hidden/clip
    const ownsMeaningfulText =
      rec.dTxt.length > 0 ||
      isInputControl ||
      rec.isInteractive ||
      /^(h[1-6]|p|li|td|th|label|span|strong|em|dt|dd|figcaption)$/.test(rec.tag) ||
      !rec.el.querySelector("*");
    if (!ownsMeaningfulText) {
      // Still allow if container itself is explicitly clipping inner unwrapped text block
      const hasClipChild = Array.from(rec.el.children).some((ch) => {
        const cs = window.getComputedStyle(ch);
        return ["hidden", "clip"].includes(cs.overflowX) || ["hidden", "clip"].includes(cs.overflowY);
      });
      if (hasClipChild) continue;
    }

    const allowEllipsis =
      (rec.tag === "td" || rec.tag === "th" || rec.el.hasAttribute("data-allow-ellipsis") || Boolean(rec.el.closest("[data-allow-ellipsis]"))) &&
      rec.st.textOverflow === "ellipsis" &&
      rec.st.whiteSpace === "nowrap";

    const clipX = hidesX && !allowEllipsis && rec.el.clientWidth > 0 ? Math.max(0, rec.el.scrollWidth - rec.el.clientWidth) : 0;
    const clipY = hidesY && rec.el.clientHeight > 0 ? Math.max(0, rec.el.scrollHeight - rec.el.clientHeight) : 0;
    const maxClip = Math.max(clipX, clipY);
    if (maxClip > 6) {
      addDefect({
        category: "text_clipping_truncation",
        severity: "major",
        viewport: viewportKind,
        bbox_1000: rectToBbox(rec.rect),
        selector: buildUniqueSelector(rec.el),
        metric_value: Math.round(maxClip * 100) / 100,
        threshold: 2.0,
        higher_is_better: false,
        explanation: `Text element overflows its clipped bounds by ${Math.round(maxClip)}px (scrollW=${rec.el.scrollWidth}/clientW=${rec.el.clientWidth}, scrollH=${rec.el.scrollHeight}/clientH=${rec.el.clientHeight}).`,
        element_signature: domSignature(rec.el),
      });
    }
  }

  // =========================================================================
  // 3. element_overlap_collision (critical)
  // =========================================================================
  const isIntentionalBgMedia = (el, rect, st) => {
    const tag = el.tagName.toLowerCase();
    if (!["img", "video", "canvas", "svg"].includes(tag)) return false;
    if (el.hasAttribute("data-bg-media") || el.getAttribute("aria-hidden") === "true") return true;
    if (st.pointerEvents === "none") return true;
    const zi = parseInt(st.zIndex, 10);
    if (Number.isFinite(zi) && zi < 0) return true;
    // Check if the media element (or a direct wrapper) is positioned absolute/fixed as a full-bleed backdrop
    let positioned = null;
    let cur = el;
    for (let depth = 0; depth < 3 && cur && cur !== docEl && cur !== body; depth++) {
      const cs = cur === el ? st : window.getComputedStyle(cur);
      if (cs.position === "absolute" || cs.position === "fixed") {
        positioned = cur;
        break;
      }
      cur = cur.parentElement;
    }
    if (positioned) {
      const ofit = (st.objectFit || "").toLowerCase();
      if (ofit === "cover") return true;
      const offsetParent = positioned.offsetParent || positioned.parentElement;
      if (offsetParent) {
        const pr = offsetParent.getBoundingClientRect();
        const parentArea = Math.max(1, pr.width * pr.height);
        const mediaArea = rect.width * rect.height;
        if (mediaArea / parentArea >= 0.55) return true;
      }
      if (rect.width >= vw * 0.7 && rect.height >= vh * 0.45) return true;
    }
    return false;
  };

  const isAbsOverlayCandidate = (el, st, rect, fullTxt) => {
    if (!el || st.position !== "absolute") return false;
    const area = rect.width * rect.height;
    if (area < 1600) return false;
    if (st.pointerEvents === "none") return false;
    if (isIntentionalBgMedia(el, rect, st)) return false;
    const clsStr = cleanClasses(el).join(" ");
    if (el.classList.contains("scrim") || /(?:^|\s|[-_])(scrim|backdrop|bg-photo|hero-bg)/i.test(clsStr)) {
      return false;
    }
    const zi = parseInt(st.zIndex, 10);
    if (Number.isFinite(zi) && zi < 0) return false;
    if (Number.isFinite(zi) && zi >= 10) return true;
    const bgCol = parseColor(st.backgroundColor);
    const hasSurface = bgCol.a >= 0.25 || (st.backgroundImage && st.backgroundImage !== "none");
    if (hasSurface && fullTxt.length > 0) return true;
    // Recognize transparent position:absolute wrappers (z-index >= 1) whose direct child paints an opaque popover/flyout surface (e.g., Bootstrap collapse-inner)
    if (Number.isFinite(zi) && zi >= 1 && fullTxt.length > 0) {
      for (const ch of Array.from(el.children || [])) {
        const cs = window.getComputedStyle(ch);
        const cBg = parseColor(cs.backgroundColor);
        const cHasShadow = cs.boxShadow && cs.boxShadow !== "none";
        if (cBg.a >= 0.75 || (cHasShadow && cBg.a >= 0.25)) {
          return true;
        }
      }
    }
    return false;
  };

  const getFixedStickyRoot = (el) => {
    let cur = el;
    while (cur && cur.nodeType === 1 && cur !== docEl && cur !== body) {
      const pos = window.getComputedStyle(cur).position;
      if (pos === "fixed" || pos === "sticky") return cur;
      cur = cur.parentElement;
    }
    return null;
  };

  const getHighZOverlayRoot = (el) => {
    let cur = el;
    while (cur && cur.nodeType === 1 && cur !== docEl && cur !== body) {
      const cs = window.getComputedStyle(cur);
      if (cs.position === "absolute") {
        const m = metaMap.get(cur);
        const r = m ? m.rect : cur.getBoundingClientRect();
        const txt = m ? m.fullTxt : visibleText(cur);
        if (isAbsOverlayCandidate(cur, cs, r, txt)) return cur;
      }
      cur = cur.parentElement;
    }
    return null;
  };

  const overlapNodes = [];
  for (const rec of metaList) {
    if (!rec.inFold || rec.ariaHidden) continue;
    if (rec.st.pointerEvents === "none") continue;
    if (rec.el.hasAttribute("data-bg-media")) continue;
    if (isIntentionalBgMedia(rec.el, rec.rect, rec.st)) continue;
    const zi = parseInt(rec.st.zIndex, 10);
    if (Number.isFinite(zi) && zi < 0) continue;
    if (rec.rect.width < 10 || rec.rect.height < 10) continue;
    const isContent =
      rec.dTxt.length > 0 ||
      rec.isInteractive ||
      rec.tag === "img" ||
      rec.tag === "pre" ||
      rec.tag === "blockquote" ||
      rec.el.classList.contains("pc-card") ||
      rec.el.classList.contains("pc-kpi");
    if (!isContent) continue;
    const cRect = getClippedRect(rec.el, rec.rect);
    if (cRect.width < 10 || cRect.height < 10) continue;
    overlapNodes.push({
      rec,
      cRect,
      fsRoot: getFixedStickyRoot(rec.el),
      hzRoot: getHighZOverlayRoot(rec.el),
      sig: domSignature(rec.el),
    });
    if (overlapNodes.length >= 120) break;
  }

  const reportedOverlapElements = new Set();
  for (let i = 0; i < overlapNodes.length; i++) {
    const a = overlapNodes[i];
    for (let j = i + 1; j < overlapNodes.length; j++) {
      const b = overlapNodes[j];
      if (a.rec.el.contains(b.rec.el) || b.rec.el.contains(a.rec.el)) continue;
      // Fixed/sticky or high-z absolute overlay collisions belong to z_index_occlusion
      if (a.fsRoot !== b.fsRoot) continue;
      if (a.hzRoot !== b.hzRoot) continue;

      const ix1 = Math.max(a.cRect.left, b.cRect.left);
      const iy1 = Math.max(a.cRect.top, b.cRect.top);
      const ix2 = Math.min(a.cRect.right, b.cRect.right);
      const iy2 = Math.min(a.cRect.bottom, b.cRect.bottom);
      const iw = ix2 - ix1;
      const ih = iy2 - iy1;
      if (iw < 8 || ih < 8) continue;

      const interArea = iw * ih;
      const minArea = Math.min(a.cRect.width * a.cRect.height, b.cRect.width * b.cRect.height);
      if (minArea <= 0) continue;
      const ratio = interArea / minArea;
      if (ratio <= 0.12) continue;

      // For wrapped display:inline elements (e.g., adjacent <a> links across line breaks),
      // verify actual line-fragment overlap via getClientRects() instead of union bounding boxes.
      if (a.rec.st.display === "inline" || b.rec.st.display === "inline") {
        const rectsA = Array.from(a.rec.el.getClientRects ? a.rec.el.getClientRects() : [a.cRect]).filter(
          (r) => r.width >= 2 && r.height >= 2
        );
        const rectsB = Array.from(b.rec.el.getClientRects ? b.rec.el.getClientRects() : [b.cRect]).filter(
          (r) => r.width >= 2 && r.height >= 2
        );
        let maxFragArea = 0;
        for (const ra of rectsA) {
          for (const rb of rectsB) {
            const fw = Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left);
            const fh = Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top);
            if (fw >= 4 && fh >= 4) {
              maxFragArea = Math.max(maxFragArea, fw * fh);
            }
          }
        }
        if (maxFragArea <= 0) continue;
      }

      // Avoid emitting redundant child collisions if parent cards already recorded an overlap
      let redundant = false;
      for (const prevPair of reportedOverlapElements) {
        const [pa, pb] = prevPair;
        if ((pa.contains(a.rec.el) || a.rec.el.contains(pa)) && (pb.contains(b.rec.el) || b.rec.el.contains(pb))) {
          redundant = true;
          break;
        }
        if ((pa.contains(b.rec.el) || b.rec.el.contains(pa)) && (pb.contains(a.rec.el) || a.rec.el.contains(pb))) {
          redundant = true;
          break;
        }
      }
      if (redundant) continue;
      reportedOverlapElements.add([a.rec.el, b.rec.el]);

      // Prefer the displaced element (negative margin or absolute position) as selector
      const aNeg = (parseFloat(a.rec.st.marginTop) || 0) < 0 || (parseFloat(a.rec.st.marginLeft) || 0) < 0 || a.rec.st.position === "absolute";
      const bNeg = (parseFloat(b.rec.st.marginTop) || 0) < 0 || (parseFloat(b.rec.st.marginLeft) || 0) < 0 || b.rec.st.position === "absolute";
      const culprit = bNeg && !aNeg ? b.rec : (aNeg && !bNeg ? a.rec : b.rec);

      const box = (iw < 20 || ih < 20)
        ? unionRects([a.cRect, b.cRect])
        : { left: ix1 - 8, top: iy1 - 8, right: ix2 + 8, bottom: iy2 + 8 };
      const pairSig = a.sig < b.sig ? `${a.sig}|${b.sig}` : `${b.sig}|${a.sig}`;
      addDefect({
        category: "element_overlap_collision",
        severity: "critical",
        viewport: viewportKind,
        bbox_1000: toBbox1000(box.left, box.top, box.right, box.bottom),
        selector: buildUniqueSelector(culprit.el),
        metric_value: Math.round(ratio * 1000) / 1000,
        threshold: 0.0,
        higher_is_better: false,
        explanation: `Foreground elements collide by ${Math.round(ratio * 100)}% (${Math.round(iw)}x${Math.round(ih)}px overlap).`,
        element_signature: pairSig,
      });
    }
  }

  // =========================================================================
  // 4. wcag_contrast_fail (critical normal / major large)
  // =========================================================================
  for (const rec of metaList) {
    if (!rec.inFold || rec.ariaHidden) continue;
    if (rec.el.disabled) continue;
    const isValInput =
      (rec.tag === "input" && ["text", "email", "search", "url", "tel", "number", "password"].includes((rec.el.getAttribute("type") || "text").toLowerCase()) && String(rec.el.value || "").trim().length > 0) ||
      rec.tag === "select" ||
      (rec.tag === "textarea" && String(rec.el.value || "").trim().length > 0);
    const ownsText = rec.dTxt.length > 0 || isValInput || (rec.isInteractive && rec.fullTxt.length > 0 && rec.el.children.length === 0);
    if (!ownsText) continue;

    const bgInfo = effectiveBgInfo(rec.el);
    if (bgInfo.hasBgImage) continue;

    const fgRaw = parseColor(rec.st.color);
    const fgAlpha = fgRaw.a * rec.effOp;
    const fgEff = fgAlpha < 1 ? composite({ r: fgRaw.r, g: fgRaw.g, b: fgRaw.b, a: fgAlpha }, bgInfo.color) : fgRaw;
    const cr = contrastRatio(fgEff, bgInfo.color);

    const fs = parseFloat(rec.st.fontSize) || 16;
    const fw = parseInt(rec.st.fontWeight, 10) || 400;
    const isLarge = fs >= 24 || (fs >= 18.66 && fw >= 700);
    const minCr = isLarge ? 3.0 : 4.5;
    if (cr < minCr) {
      addDefect({
        category: "wcag_contrast_fail",
        severity: isLarge ? "major" : "critical",
        viewport: viewportKind,
        bbox_1000: rectToBbox(rec.rect),
        selector: buildUniqueSelector(rec.el),
        metric_value: cr,
        threshold: minCr,
        higher_is_better: true,
        explanation: `Text contrast ratio ${cr.toFixed(2)}:1 falls below WCAG AA ${minCr.toFixed(1)}:1 threshold.`,
        element_signature: domSignature(rec.el),
      });
    }
  }

  // =========================================================================
  // 5. touch_target_under_44px (major, mobile ONLY)
  // =========================================================================
  if (viewportKind === "mobile") {
    for (const rec of metaList) {
      if (!rec.inFold || rec.ariaHidden) continue;
      if (!rec.isInteractive) continue;
      if (rec.el.disabled) continue;

      // Ignore inline links inside prose paragraphs
      const isInlineProseLink =
        rec.tag === "a" &&
        rec.st.display === "inline" &&
        Boolean(rec.el.closest("p, blockquote, dd")) &&
        !rec.el.closest("header, nav, footer") &&
        !/btn|cta|primary/i.test(cleanClasses(rec.el).join(" "));
      if (isInlineProseLink) continue;

      const minDim = Math.min(rec.rect.width, rec.rect.height);
      if (minDim < 43.5) {
        addDefect({
          category: "touch_target_under_44px",
          severity: "major",
          viewport: viewportKind,
          bbox_1000: rectToBbox(rec.rect),
          selector: buildUniqueSelector(rec.el),
          metric_value: Math.round(minDim * 100) / 100,
          threshold: 44.0,
          higher_is_better: true,
          explanation: `Mobile touch target is ${Math.round(rec.rect.width)}x${Math.round(rec.rect.height)}px, below the 44x44px floor.`,
          element_signature: domSignature(rec.el),
        });
      }
    }
  }

  // =========================================================================
  // 6. nav_wrap_break (major)
  // =========================================================================
  const navContainers = [];
  for (const rec of metaList) {
    if (!rec.inFold) continue;
    const isTopHeader = rec.tag === "header" && rec.rect.top < 140;
    const isHorizontalNav =
      (rec.tag === "nav" && !rec.el.closest("aside") && rec.st.flexDirection !== "column") ||
      (rec.el.classList.contains("pc-bottom-nav")) ||
      (rec.role === "tablist" && rec.st.position === "fixed");
    if (isTopHeader || isHorizontalNav) {
      navContainers.push({ rec, isTopHeader, isHorizontalNav });
    }
  }

  for (const { rec, isTopHeader, isHorizontalNav } of navContainers) {
    let worstSpread = 0;
    let wrappedItem = null;
    let wrappedLines = 1;

    if (isHorizontalNav) {
      const items = Array.from(rec.el.querySelectorAll("a, button, [role='tab']")).filter((n) => {
        const m = metaMap.get(n);
        if (!m || m.rect.width <= 0 || m.rect.height <= 0) return false;
        // Exclude vertically stacked items inside dropdown/popover submenus within a navbar
        if (
          n.closest &&
          (n.closest("details ul, details ol, [role='menu'], [role='listbox'], .dropdown-menu, ul ul") ||
            (m.st.position === "absolute" || m.st.position === "fixed"))
        ) {
          return false;
        }
        return true;
      });
      if (items.length >= 2) {
        const tops = items.map((n) => n.getBoundingClientRect().top);
        const ySpread = Math.max(...tops) - Math.min(...tops);
        if (ySpread > 14) {
          worstSpread = Math.max(worstSpread, ySpread);
        }
      }
      for (const item of items) {
        const txt = visibleText(item);
        if (txt.length > 0 && txt.length <= 18) {
          const lines = countTextLines(item);
          if (lines >= 2) {
            wrappedLines = Math.max(wrappedLines, lines);
            wrappedItem = item;
          }
        }
      }
    }

    let headerOverflowH = 0;
    if (isTopHeader) {
      // Check if top header bar itself wrapped (brand + nav stacked) or exceeded desktop 108px cap
      if (viewportKind === "desktop" && rec.rect.height > 108) {
        headerOverflowH = rec.rect.height - 108;
      }
      const brandEl = rec.el.querySelector(".pc-brand, a:first-of-type");
      const navEl = rec.el.querySelector("nav");
      if (brandEl && navEl && !navEl.contains(brandEl)) {
        const br = brandEl.getBoundingClientRect();
        const nr = navEl.getBoundingClientRect();
        const headerRowSpread = Math.abs(br.top - nr.top);
        if (headerRowSpread > 18 && nr.top >= br.bottom - 4) {
          worstSpread = Math.max(worstSpread, headerRowSpread);
        }
      }
    }

    const linesMetric = wrappedLines >= 2 ? (wrappedLines - 1) * 16 : 0;
    const metric = Math.max(worstSpread, linesMetric, headerOverflowH);
    if (metric > 0) {
      const targetEl = wrappedItem && worstSpread <= 14 && headerOverflowH === 0 ? wrappedItem : rec.el;
      addDefect({
        category: "nav_wrap_break",
        severity: "major",
        viewport: viewportKind,
        bbox_1000: rectToBbox(targetEl.getBoundingClientRect()),
        selector: buildUniqueSelector(targetEl),
        metric_value: Math.round(metric * 100) / 100,
        threshold: 6.0,
        higher_is_better: false,
        explanation: `Navigation bar wraps unexpectedly (row spread=${Math.round(worstSpread)}px, item lines=${wrappedLines}, height=${Math.round(rec.rect.height)}px).`,
        element_signature: domSignature(rec.el),
      });
    }
  }

  // =========================================================================
  // 7. z_index_occlusion (critical)
  // =========================================================================
  const rawOccluders = [];
  for (const rec of metaList) {
    if (!rec.inFold || rec.ariaHidden) continue;
    if (rec.st.pointerEvents === "none") continue;
    const pos = rec.st.position;
    const isFixedSticky = pos === "fixed" || pos === "sticky";
    const isAbsOverlay = isAbsOverlayCandidate(rec.el, rec.st, rec.rect, rec.fullTxt);
    if (isFixedSticky || isAbsOverlay) {
      rawOccluders.push(rec);
    }
  }
  const occluders = rawOccluders.filter(
    (occ) => !rawOccluders.some((other) => other !== occ && other.el.contains(occ.el))
  );

  const occlusionTargets = metaList.filter((rec) => {
    if (!rec.inFold || rec.ariaHidden) return false;
    if (rec.rect.width < 12 || rec.rect.height < 12) return false;
    if (["img", "svg", "video", "canvas"].includes(rec.tag)) return false;
    return (
      /^(h[1-6]|p|button|a|input|select|textarea|li|td|th|dt|dd|label|figcaption|blockquote|pre)$/.test(rec.tag) ||
      rec.el.hasAttribute("data-primary-cta") ||
      rec.isInteractive ||
      rec.dTxt.length > 0
    );
  });

  for (const occ of occluders) {
    const isTopDockedHeader =
      occ.tag === "header" ||
      (occ.rect.top <= 24 && occ.rect.height <= 140 && occ.rect.width >= vw * 0.7);
    const isBottomDockedBar =
      occ.st.position === "fixed" &&
      occ.rect.bottom >= vh - 8 &&
      occ.rect.top >= vh * 0.78 &&
      occ.rect.height <= 120;
    const isFloatingOverlay = !isTopDockedHeader && !isBottomDockedBar;
    const floatingHitsByContainer = new Map();

    for (const tgt of occlusionTargets) {
      if (occ.el === tgt.el || occ.el.contains(tgt.el) || tgt.el.contains(occ.el)) continue;
      // Only consider occluder actually intersecting target visually
      const ix1 = Math.max(occ.rect.left, tgt.rect.left, 0);
      const iy1 = Math.max(occ.rect.top, tgt.rect.top, 0);
      const ix2 = Math.min(occ.rect.right, tgt.rect.right, vw);
      const iy2 = Math.min(occ.rect.bottom, tgt.rect.bottom, vh);
      const iw = ix2 - ix1;
      const ih = iy2 - iy1;
      if (iw < 6 || ih < 6) continue;

      const isPrimaryTarget = tgt.tag === "h1" || tgt.el.hasAttribute("data-primary-cta");
      if (isTopDockedHeader && !isPrimaryTarget && window.scrollY > 4) {
        // Normal-flow content scrolled behind a sticky/fixed topbar is expected scroll behavior;
        // only flag if target itself is fixed (cannot scroll clear) or was already occluded at scrollY=0.
        let tgtFixed = false;
        let curT = tgt.el;
        while (curT && curT !== docEl && curT !== body) {
          if (window.getComputedStyle(curT).position === "fixed") {
            tgtFixed = true;
            break;
          }
          curT = curT.parentElement;
        }
        if (!tgtFixed && tgt.rect.top + window.scrollY >= occ.rect.bottom - 2) {
          continue;
        }
      }
      if (isBottomDockedBar && !isPrimaryTarget) {
        // On a scrollable page with a bottom-docked tab bar, only flag if target cannot scroll clear at maxScrollY
        if (tgt.rect.bottom - maxScrollY <= occ.rect.top + 2) {
          continue;
        }
      }

      const tArea = tgt.rect.width * tgt.rect.height;
      const occRatio = tArea > 0 ? (iw * ih) / tArea : 0;
      const minRatio = isPrimaryTarget || tgt.isInteractive ? 0.05 : 0.08;
      if (occRatio < minRatio) continue;

      // Verify via document.elementFromPoint(cx, cy)
      const cx = (ix1 + ix2) / 2;
      const cy = (iy1 + iy2) / 2;
      const samplePts = [
        [cx, cy],
        [ix1 + Math.min(4, iw / 3), iy1 + Math.min(4, ih / 3)],
        [ix2 - Math.min(4, iw / 3), iy2 - Math.min(4, ih / 3)],
      ];
      let hitOccluder = false;
      for (const [px, py] of samplePts) {
        if (px < 0 || px >= vw || py < 0 || py >= vh) continue;
        const hit = document.elementFromPoint(px, py);
        if (hit && (hit === occ.el || occ.el.contains(hit)) && hit !== tgt.el && !tgt.el.contains(hit) && !hit.contains(tgt.el)) {
          hitOccluder = true;
          break;
        }
      }
      if (!hitOccluder) continue;

      if (isFloatingOverlay) {
        const cardContainer = tgt.el.closest("article, .pc-card, .pc-kpi, .kpi-box") || tgt.el;
        const keyEl = (cardContainer && !cardContainer.contains(occ.el)) ? cardContainer : tgt.el;
        const existing = floatingHitsByContainer.get(keyEl);
        if (!existing) {
          floatingHitsByContainer.set(keyEl, {
            keyEl,
            bestTgt: tgt,
            maxRatio: occRatio,
            x1: ix1,
            y1: iy1,
            x2: ix2,
            y2: iy2,
          });
        } else {
          existing.x1 = Math.min(existing.x1, ix1);
          existing.y1 = Math.min(existing.y1, iy1);
          existing.x2 = Math.max(existing.x2, ix2);
          existing.y2 = Math.max(existing.y2, iy2);
          if (occRatio > existing.maxRatio) {
            existing.maxRatio = occRatio;
            existing.bestTgt = tgt;
          }
        }
        continue;
      }

      const occSel = buildUniqueSelector(occ.el);
      const tgtSel = buildUniqueSelector(tgt.el);
      const occSig = `${domSignature(occ.el)}|${domSignature(tgt.el)}`;
      addDefect({
        category: "z_index_occlusion",
        severity: "critical",
        viewport: viewportKind,
        bbox_1000: toBbox1000(ix1 - 4, iy1 - 4, ix2 + 4, iy2 + 4),
        selector: tgtSel,
        metric_value: Math.round(occRatio * 1000) / 1000,
        threshold: 0.0,
        higher_is_better: false,
        explanation: `Fixed/overlay element occludes ${Math.round(occRatio * 100)}% of target content (verified by elementFromPoint).`,
        element_signature: occSig,
        evidence: {
          occluder_selector: occSel,
          occluder_position: occ.st.position,
          occluded_selector: tgtSel,
          occlusion_ratio: Math.round(occRatio * 1000) / 1000,
          is_floating_overlay: false,
        },
      });
    }

    if (isFloatingOverlay && floatingHitsByContainer.size > 0) {
      const occSel = buildUniqueSelector(occ.el);
      for (const hit of floatingHitsByContainer.values()) {
        const occludedSel = buildUniqueSelector(hit.keyEl);
        const occSig = `${domSignature(occ.el)}|${domSignature(hit.keyEl)}`;
        addDefect({
          category: "z_index_occlusion",
          severity: "critical",
          viewport: viewportKind,
          bbox_1000: toBbox1000(hit.x1 - 4, hit.y1 - 4, hit.x2 + 4, hit.y2 + 4),
          selector: occSel,
          metric_value: Math.round(hit.maxRatio * 1000) / 1000,
          threshold: 0.0,
          higher_is_better: false,
          explanation: `Floating ${occ.st.position} overlay (${occSel}) occludes ${Math.round(hit.maxRatio * 100)}% of ${occludedSel} (verified by elementFromPoint).`,
          element_signature: occSig,
          evidence: {
            occluder_selector: occSel,
            occluder_position: occ.st.position,
            occluded_selector: occludedSel,
            occlusion_ratio: Math.round(hit.maxRatio * 1000) / 1000,
            is_floating_overlay: true,
          },
        });
      }
    }
  }

  // =========================================================================
  // 8. broken_or_unmatted_image (critical broken / major distorted or unmatted)
  // =========================================================================
  for (const rec of metaList) {
    if (rec.tag !== "img") continue;
    if (!rec.nearFold || rec.ariaHidden) continue;
    const img = rec.el;
    const imgSrc = img.getAttribute("src") || img.currentSrc || "";
    const isBroken = !img.complete || img.naturalWidth === 0 || img.naturalHeight === 0;
    if (isBroken) {
      const x1 = rec.rect.left;
      const y1 = rec.rect.top;
      const x2 = x1 + Math.max(24, rec.rect.width);
      const y2 = y1 + Math.max(24, rec.rect.height);
      addDefect({
        category: "broken_or_unmatted_image",
        severity: "critical",
        viewport: viewportKind,
        bbox_1000: toBbox1000(x1, y1, x2, y2),
        selector: buildUniqueSelector(img),
        metric_value: 1.0,
        threshold: 0.15,
        higher_is_better: false,
        explanation: `Image failed to load (complete=${img.complete}, naturalWidth=${img.naturalWidth}).`,
        element_signature: domSignature(img),
        evidence: {
          reason: "asset_missing",
          asset_missing: true,
          fix_type: "asset_or_markup",
          css_fixable: false,
          src: imgSrc,
          complete: Boolean(img.complete),
          natural_width: Number(img.naturalWidth || 0),
          natural_height: Number(img.naturalHeight || 0),
        },
      });
      continue;
    }

    // Check severe aspect ratio distortion when stretched via object-fit: fill
    if (rec.rect.width >= 20 && rec.rect.height >= 20) {
      const objFit = (rec.st.objectFit || "fill").toLowerCase();
      if (objFit === "fill") {
        const natRatio = img.naturalWidth / img.naturalHeight;
        const renRatio = rec.rect.width / rec.rect.height;
        const distortion = Math.abs(natRatio / renRatio - 1);
        if (distortion > 0.35) {
          addDefect({
            category: "broken_or_unmatted_image",
            severity: "major",
            viewport: viewportKind,
            bbox_1000: rectToBbox(rec.rect),
            selector: buildUniqueSelector(img),
            metric_value: Math.round(distortion * 1000) / 1000,
            threshold: 0.15,
            higher_is_better: false,
            explanation: `Image aspect ratio is distorted by ${Math.round(distortion * 100)}% under object-fit: fill.`,
            element_signature: domSignature(img),
            evidence: {
              reason: "aspect_ratio_distortion",
              asset_missing: false,
              fix_type: "css",
              css_fixable: true,
              src: imgSrc,
              natural_width: Number(img.naturalWidth || 0),
              natural_height: Number(img.naturalHeight || 0),
              rendered_width: Math.round(rec.rect.width * 100) / 100,
              rendered_height: Math.round(rec.rect.height * 100) / 100,
              distortion_ratio: Math.round(distortion * 1000) / 1000,
            },
          });
          continue;
        }
      }
    }

    // Check stark contrasting unmatted solid box matte
    const blend = (rec.st.mixBlendMode || "normal").toLowerCase();
    if (blend === "normal") {
      const imgBg = parseColor(rec.st.backgroundColor);
      if (imgBg.a >= 0.85) {
        const parentBg = effectiveBg(img.parentElement || body || docEl);
        const lumaDelta = Math.abs(relLum(imgBg) - relLum(parentBg));
        const br = parseFloat(rec.st.borderRadius) || 0;
        const isStark =
          (imgBg.r >= 242 && imgBg.g >= 242 && imgBg.b >= 242) ||
          (imgBg.r <= 18 && imgBg.g <= 18 && imgBg.b <= 18);
        if (lumaDelta > 0.55 && (br <= 2 || img.hasAttribute("data-unmatted") || isStark)) {
          addDefect({
            category: "broken_or_unmatted_image",
            severity: "major",
            viewport: viewportKind,
            bbox_1000: rectToBbox(rec.rect),
            selector: buildUniqueSelector(img),
            metric_value: Math.round(lumaDelta * 1000) / 1000,
            threshold: 0.15,
            higher_is_better: false,
            explanation: `Image displays an unmatted solid contrasting box (luma delta ${lumaDelta.toFixed(2)} vs parent surface).`,
            element_signature: domSignature(img),
            evidence: {
              reason: "unmatted_solid_box",
              asset_missing: false,
              fix_type: "css",
              css_fixable: true,
              src: imgSrc,
              natural_width: Number(img.naturalWidth || 0),
              natural_height: Number(img.naturalHeight || 0),
              luma_delta: Math.round(lumaDelta * 1000) / 1000,
            },
          });
        }
      }
    }
  }

  // =========================================================================
  // 9. baseline_grid_misalignment (minor, or major if >= 18px)
  // =========================================================================
  for (const rec of metaList) {
    if (!rec.inFold || rec.ariaHidden) continue;
    const disp = rec.st.display || "";
    const isFlex = disp === "flex" || disp === "inline-flex";
    const isGrid = disp === "grid" || disp === "inline-grid";
    if (!isFlex && !isGrid) continue;
    if (isFlex && rec.st.flexDirection && rec.st.flexDirection.startsWith("column")) continue;

    const visChildren = Array.from(rec.el.children)
      .map((ch) => metaMap.get(ch))
      .filter((m) => m && m.inFold && !m.ariaHidden && m.rect.width >= 8 && m.rect.height >= 8);
    if (visChildren.length < 2) continue;

    // 9B: Check icon + label flex pair vertical center divergence
    if (isFlex && visChildren.length <= 4) {
      const iconChild = visChildren.find((c) =>
        (c.tag === "svg" || c.tag === "img" || c.el.classList.contains("icon") || c.el.hasAttribute("data-icon")) &&
        c.rect.width <= 48 && c.rect.height <= 48
      );
      const labelChild = visChildren.find((c) =>
        c !== iconChild &&
        c.fullTxt.length > 0 &&
        c.rect.height <= 48 &&
        (c.rect.left >= (iconChild ? iconChild.rect.right - 4 : 0) || (iconChild && iconChild.rect.left >= c.rect.right - 4))
      );
      if (iconChild && labelChild) {
        const cyA = (iconChild.rect.top + iconChild.rect.bottom) / 2;
        const cyB = (labelChild.rect.top + labelChild.rect.bottom) / 2;
        const cDrift = Math.abs(cyA - cyB);
        if (cDrift > 5 && cDrift <= 48) {
          const uBox = unionRects([iconChild.rect, labelChild.rect]);
          addDefect({
            category: "baseline_grid_misalignment",
            severity: cDrift >= 18 ? "major" : "minor",
            viewport: viewportKind,
            bbox_1000: rectToBbox(uBox),
            selector: buildUniqueSelector(rec.el),
            metric_value: Math.round(cDrift * 100) / 100,
            threshold: 2.0,
            higher_is_better: false,
            explanation: `Icon and label vertical centers diverge by ${Math.round(cDrift)}px inside flex row.`,
            element_signature: domSignature(rec.el),
          });
          continue;
        }
      }
    }

    // 9A: Group horizontally adjacent siblings into rows and check top-edge/center drift
    const rows = [];
    for (const ch of visChildren) {
      let placed = false;
      for (const row of rows) {
        const ref = row[0];
        const vOverlap = Math.min(ch.rect.bottom, ref.rect.bottom) - Math.max(ch.rect.top, ref.rect.top);
        const minH = Math.min(ch.rect.height, ref.rect.height);
        const horizSep = ch.rect.left >= ref.rect.right - 4 || ref.rect.left >= ch.rect.right - 4;
        if (minH > 0 && vOverlap / minH >= 0.2 && horizSep) {
          row.push(ch);
          placed = true;
          break;
        }
      }
      if (!placed) rows.push([ch]);
    }

    const alignItems = (rec.st.alignItems || "normal").toLowerCase();
    for (const row of rows) {
      if (row.length < 2) continue;
      // Skip nav rows that already wrapped massively (>48px)
      const tops = row.map((c) => c.rect.top);
      const heights = row.map((c) => c.rect.height);
      const cys = row.map((c) => (c.rect.top + c.rect.bottom) / 2);
      const topDrift = Math.max(...tops) - Math.min(...tops);
      const cyDrift = Math.max(...cys) - Math.min(...cys);
      const hDiff = Math.max(...heights) - Math.min(...heights);

      let drift = 0;
      if (alignItems === "center") {
        // Intentionally center-aligned unequal-height columns (e.g. hero split) have cyDrift ~ 0
        if (cyDrift >= 6 && cyDrift <= 48) {
          drift = cyDrift;
        }
      } else if (alignItems === "end" || alignItems === "flex-end") {
        // Intentionally bottom-aligned unequal-height columns (e.g. 2-col section header)
        const bottoms = row.map((c) => c.rect.bottom);
        const botDrift = Math.max(...bottoms) - Math.min(...bottoms);
        if (botDrift >= 6 && botDrift <= 48) {
          drift = botDrift;
        }
      } else if (alignItems === "baseline" && hDiff >= 6) {
        // Intentionally baseline-aligned headers/subtitles
        drift = 0;
      } else {
        if (topDrift >= 6 && topDrift <= 48) {
          drift = topDrift;
        }
      }

      if (drift >= 6) {
        // Pick outlier child furthest from row median top
        const sortedTops = [...tops].sort((a, b) => a - b);
        const medTop = sortedTops[Math.floor(sortedTops.length / 2)];
        let outlier = row[0];
        let bestDev = -1;
        for (const c of row) {
          const dev = Math.abs(c.rect.top - medTop);
          if (dev > bestDev) {
            bestDev = dev;
            outlier = c;
          }
        }
        const uBox = unionRects(row.map((c) => c.rect));
        addDefect({
          category: "baseline_grid_misalignment",
          severity: drift >= 18 ? "major" : "minor",
          viewport: viewportKind,
          bbox_1000: rectToBbox(uBox),
          selector: buildUniqueSelector(outlier.el),
          metric_value: Math.round(drift * 100) / 100,
          threshold: 2.0,
          higher_is_better: false,
          explanation: `Sibling items in horizontal row drift off shared alignment by ${Math.round(drift)}px.`,
          element_signature: domSignature(rec.el),
        });
        break;
      }
    }
  }

  // =========================================================================
  // 10. viewport_cta_below_fold_or_cut (major)
  // =========================================================================
  let primaryCta = document.querySelector('[data-primary-cta="true"]');
  if (!primaryCta || !metaMap.has(primaryCta)) {
    const scope = document.querySelector("main") || body;
    if (scope) {
      primaryCta =
        scope.querySelector(".pc-btn-primary, .cta, .btn-primary, [class*='cta']") ||
        scope.querySelector("section button, button");
    }
  }
  if (primaryCta && metaMap.has(primaryCta)) {
    const ctaRec = metaMap.get(primaryCta);
    const r = ctaRec.rect;
    const isCut = r.top < vh && r.bottom > vh + 4;
    const isBelow = r.top >= vh;
    if (isCut || isBelow) {
      let bbox;
      if (isBelow) {
        const x1 = clamp(Math.round((r.left / vw) * 1000), 0, 999);
        const x2 = clamp(Math.round((r.right / vw) * 1000), x1 + 1, 1000);
        bbox = [x1, 900, x2, 1000];
      } else {
        bbox = toBbox1000(r.left, r.top, r.right, Math.min(r.bottom, vh));
      }
      const metric = Math.max(0, Math.round((r.bottom - (vh - 16)) * 100) / 100);
      addDefect({
        category: "viewport_cta_below_fold_or_cut",
        severity: "major",
        viewport: viewportKind,
        bbox_1000: bbox,
        selector: buildUniqueSelector(primaryCta),
        metric_value: metric,
        threshold: 0.0,
        higher_is_better: false,
        explanation: isBelow
          ? `Primary CTA is pushed below viewport fold (top=${Math.round(r.top)}px >= vh=${vh}px).`
          : `Primary CTA is sliced by viewport bottom edge (bottom=${Math.round(r.bottom)}px > vh=${vh}px).`,
        element_signature: domSignature(primaryCta),
      });
    }
  }

  // =========================================================================
  // 11. ai_slop_card_or_badge_confetti (major)
  // =========================================================================
  const pillBadges = [];
  const microMarkerEls = [];
  const emojiHeadingEls = [];
  const HYPE_EMOJI_RE = /^(?:[\u{1F680}\u{26A1}\u{1F525}\u{2728}\u{1F4A1}\u{1F3AF}\u{1F31F}\u{1F48E}\u{1F916}\u{1F9E0}\u{1F4C8}\u{1F389}\u{2705}\u{1F52E}])/u;
  const MICRO_LABEL_RE = /(?:\[\s*(?:SYS|AI|NEURAL|CORE|LIVE|ONLINE|STATUS)_[A-Z0-9_]+\s*\]|^0[1-9]\s*\/\s*\S+)/i;

  const isBoxedCardLike = (rec) => {
    if (rec.rect.width < 100 || rec.rect.height < 40) return false;
    if (["html", "body", "main", "header", "footer", "nav", "table", "thead", "tbody", "tr", "td", "th", "button", "a", "input", "select", "textarea", "img", "svg", "pre", "code", "ul", "ol"].includes(rec.tag)) {
      return false;
    }
    const blw = parseFloat(rec.st.borderLeftWidth) || 0;
    const brw = parseFloat(rec.st.borderRightWidth) || 0;
    const bc = parseColor(rec.st.borderLeftColor);
    const hasBorder = blw >= 1 && brw >= 1 && rec.st.borderLeftStyle !== "none" && rec.st.borderRightStyle !== "none" && bc.a > 0.1;
    const hasShadow = rec.st.boxShadow && rec.st.boxShadow !== "none";
    const bg = parseColor(rec.st.backgroundColor);
    let hasDistinctBg = false;
    if (bg.a >= 0.5 && rec.el.parentElement) {
      const pBg = effectiveBg(rec.el.parentElement);
      const diff = Math.abs(bg.r - pBg.r) + Math.abs(bg.g - pBg.g) + Math.abs(bg.b - pBg.b);
      if (diff >= 18) hasDistinctBg = true;
    }
    return hasBorder || hasShadow || hasDistinctBg;
  };

  for (const rec of metaList) {
    if (!rec.inFold) continue;

    // 11a. Heavy purple/indigo/cyan neon glow box-shadow
    const bs = rec.st.boxShadow || "none";
    if (bs !== "none") {
      const shadows = splitTopLevelCommas(bs);
      let maxNeonBlur = 0;
      for (const sh of shadows) {
        const cm = sh.match(/rgba?\([^)]+\)|color\([^)]+\)/i);
        if (!cm) continue;
        const col = parseColor(cm[0]);
        if (col.a < 0.35 || !isPurpleOrNeonColor(col)) continue;
        const rest = sh.replace(cm[0], "").trim();
        const pxNums = Array.from(rest.matchAll(/-?[\d.]+px/gi)).map((m) => parseFloat(m[0]));
        const blur = pxNums.length >= 3 ? pxNums[2] : 0;
        if (blur >= 18) {
          maxNeonBlur = Math.max(maxNeonBlur, blur);
        }
      }
      if (maxNeonBlur >= 18) {
        addDefect({
          category: "ai_slop_card_or_badge_confetti",
          severity: "major",
          viewport: viewportKind,
          bbox_1000: rectToBbox(rec.rect),
          selector: buildUniqueSelector(rec.el),
          metric_value: Math.round(maxNeonBlur * 100) / 100,
          threshold: 12.0,
          higher_is_better: false,
          explanation: `Heavy neon glow box-shadow (blur ${Math.round(maxNeonBlur)}px) creates generic AI-slop aura.`,
          element_signature: `${domSignature(rec.el)}#neon`,
        });
      }
    }

    // 11b. Purple-indigo AI linear/radial gradient
    const bgImg = rec.st.backgroundImage || "none";
    if (bgImg !== "none" && /(?:linear|radial|conic)-gradient\(/i.test(bgImg)) {
      const colorMatches = bgImg.match(/rgba?\([^)]+\)|color\([^)]+\)/gi) || [];
      const hasAiPurple = colorMatches.some((s) => isPurpleAiGradientColor(parseColor(s)));
      if (hasAiPurple) {
        addDefect({
          category: "ai_slop_card_or_badge_confetti",
          severity: "major",
          viewport: viewportKind,
          bbox_1000: rectToBbox(rec.rect),
          selector: buildUniqueSelector(rec.el),
          metric_value: 1.0,
          threshold: 0.0,
          higher_is_better: false,
          explanation: "Purple-indigo AI gradient surface triggers anti-slop discipline gate.",
          element_signature: `${domSignature(rec.el)}#gradient`,
        });
      }
    }

    // 11c. Thick colored left accent border stripe on rounded card
    const blw = parseFloat(rec.st.borderLeftWidth) || 0;
    const btw = parseFloat(rec.st.borderTopWidth) || 0;
    const br = parseFloat(rec.st.borderRadius) || 0;
    if (blw >= 3 && br >= 6 && blw > btw + 1.5 && rec.st.borderLeftStyle !== "none") {
      const blc = parseColor(rec.st.borderLeftColor);
      const chroma = Math.max(blc.r, blc.g, blc.b) - Math.min(blc.r, blc.g, blc.b);
      if (blc.a >= 0.5 && chroma >= 40) {
        addDefect({
          category: "ai_slop_card_or_badge_confetti",
          severity: "major",
          viewport: viewportKind,
          bbox_1000: rectToBbox(rec.rect),
          selector: buildUniqueSelector(rec.el),
          metric_value: Math.round(blw * 100) / 100,
          threshold: 2.0,
          higher_is_better: false,
          explanation: `Thick ${blw}px colored left accent border stripe on rounded card (${br}px radius).`,
          element_signature: `${domSignature(rec.el)}#stripe`,
        });
      }
    }

    // 11d. Collect pill badges & micro-label markers
    const clsStr = cleanClasses(rec.el).join(" ");
    const isActionBtn = /pc-btn-primary|pc-btn-secondary|pc-pill-btn/.test(clsStr) || rec.el.hasAttribute("data-primary-cta");
    if (!isActionBtn && !rec.el.closest("nav, header, table, form")) {
      const ownBgPill = parseColor(rec.st.backgroundColor);
      const hasPillBox =
        br >= 10 ||
        ownBgPill.a >= 0.08 ||
        (rec.st.backgroundImage && rec.st.backgroundImage !== "none") ||
        (parseFloat(rec.st.borderTopWidth) || 0) >= 0.5 ||
        (rec.st.boxShadow && rec.st.boxShadow !== "none");
      const looksPill =
        rec.fullTxt.length >= 1 &&
        rec.fullTxt.length <= 36 &&
        rec.rect.height <= 42 &&
        rec.rect.width <= 260 &&
        rec.el.children.length <= 2 &&
        hasPillBox &&
        (br >= 10 || /(?:^|\s|[-_])(badge|pill|chip|tag|confetti|slop-badge)/i.test(clsStr));
      if (looksPill && !["h1", "h2", "h3", "p", "li", "td", "th"].includes(rec.tag)) {
        pillBadges.push(rec);
      }
      if (rec.dTxt.length > 0 && rec.dTxt.length <= 40 && MICRO_LABEL_RE.test(rec.dTxt)) {
        microMarkerEls.push(rec);
      }
    }

    // 11e. Emoji boilerplate card headings
    if (/^(h2|h3|h4)$/.test(rec.tag) || rec.el.classList.contains("pc-card-meta")) {
      if (HYPE_EMOJI_RE.test(rec.fullTxt)) {
        emojiHeadingEls.push(rec);
      }
    }

    // 11f. Nested card depth >= 3
    if (isBoxedCardLike(rec)) {
      let depth = 1;
      let cur = rec.el.parentElement;
      while (cur && cur.nodeType === 1 && cur !== body && cur !== docEl) {
        const pm = metaMap.get(cur);
        if (pm && isBoxedCardLike(pm)) depth += 1;
        cur = cur.parentElement;
      }
      if (depth >= 3) {
        addDefect({
          category: "ai_slop_card_or_badge_confetti",
          severity: "major",
          viewport: viewportKind,
          bbox_1000: rectToBbox(rec.rect),
          selector: buildUniqueSelector(rec.el),
          metric_value: depth,
          threshold: 2.0,
          higher_is_better: false,
          explanation: `Nested card-inside-card depth (${depth}) creates boxed card soup.`,
          element_signature: `${domSignature(rec.el)}#nested`,
        });
      }
    }
  }

  if (pillBadges.length >= 6) {
    const parents = new Set(pillBadges.map((b) => b.el.parentElement).filter(Boolean));
    const commonParent = parents.size === 1 ? Array.from(parents)[0] : pillBadges[0].el;
    const uBox = unionRects(pillBadges.map((b) => b.rect));
    addDefect({
      category: "ai_slop_card_or_badge_confetti",
      severity: "major",
      viewport: viewportKind,
      bbox_1000: rectToBbox(uBox),
      selector: buildUniqueSelector(commonParent),
      metric_value: pillBadges.length,
      threshold: 4.0,
      higher_is_better: false,
      explanation: `Badge confetti: ${pillBadges.length} pill badges clutter the fold.`,
      element_signature: `${domSignature(commonParent)}#confetti`,
    });
  }

  const sysBracketMarkers = microMarkerEls.filter((m) => /\[\s*(?:SYS|AI|NEURAL|CORE|LIVE|ONLINE|STATUS)_/i.test(m.dTxt));
  if (sysBracketMarkers.length >= 1 || microMarkerEls.length >= 2) {
    const targets = sysBracketMarkers.length >= 1 ? sysBracketMarkers : microMarkerEls;
    const parents = new Set(targets.map((b) => b.el.parentElement).filter(Boolean));
    const reportEl = targets.length === 1 ? targets[0].el : (parents.size === 1 ? Array.from(parents)[0] : targets[0].el);
    const uBox = unionRects(targets.map((b) => b.rect));
    addDefect({
      category: "ai_slop_card_or_badge_confetti",
      severity: "major",
      viewport: viewportKind,
      bbox_1000: rectToBbox(uBox),
      selector: buildUniqueSelector(reportEl),
      metric_value: targets.length,
      threshold: 0.0,
      higher_is_better: false,
      explanation: `AI micro-label confetti markers detected (${targets.map((t) => t.dTxt).slice(0, 3).join(", ")}).`,
      element_signature: `${domSignature(reportEl)}#microlabel`,
    });
  }

  if (emojiHeadingEls.length >= 2) {
    const uBox = unionRects(emojiHeadingEls.map((e) => e.rect));
    const parents = new Set(emojiHeadingEls.map((e) => e.el.closest(".pc-grid, section") || e.el.parentElement).filter(Boolean));
    const reportEl = parents.size === 1 ? Array.from(parents)[0] : emojiHeadingEls[0].el;
    addDefect({
      category: "ai_slop_card_or_badge_confetti",
      severity: "major",
      viewport: viewportKind,
      bbox_1000: rectToBbox(uBox),
      selector: buildUniqueSelector(reportEl),
      metric_value: emojiHeadingEls.length,
      threshold: 0.0,
      higher_is_better: false,
      explanation: `Boilerplate hype emojis prefix ${emojiHeadingEls.length} card headings.`,
      element_signature: `${domSignature(reportEl)}#emoji`,
    });
  }

  // =========================================================================
  // 12. typography_hierarchy_collapse (major)
  // =========================================================================
  const bodyPs = metaList.filter(
    (rec) =>
      rec.tag === "p" &&
      rec.inFold &&
      !rec.ariaHidden &&
      rec.fullTxt.length >= 20 &&
      !rec.el.closest("header, nav, footer")
  );
  const bodyFsValues = bodyPs.map((p) => parseFloat(p.st.fontSize) || 16).sort((a, b) => a - b);
  const medianBodyFs =
    bodyFsValues.length > 0
      ? bodyFsValues[Math.floor(bodyFsValues.length / 2)]
      : (parseFloat(window.getComputedStyle(body || docEl).fontSize) || 16);

  // 12a. h1 / body ratio < 1.35
  const h1Rec = metaList.find((r) => r.tag === "h1" && r.inFold && !r.ariaHidden);
  if (h1Rec && medianBodyFs > 0) {
    const h1Fs = parseFloat(h1Rec.st.fontSize) || 16;
    const ratio = h1Fs / medianBodyFs;
    if (ratio < 1.35) {
      addDefect({
        category: "typography_hierarchy_collapse",
        severity: "major",
        viewport: viewportKind,
        bbox_1000: rectToBbox(h1Rec.rect),
        selector: buildUniqueSelector(h1Rec.el),
        metric_value: Math.round(ratio * 1000) / 1000,
        threshold: 1.35,
        higher_is_better: true,
        explanation: `H1 (${h1Fs.toFixed(1)}px) to body (${medianBodyFs.toFixed(1)}px) ratio is ${ratio.toFixed(2)}x, below 1.35x hierarchy floor.`,
        element_signature: `${domSignature(h1Rec.el)}#h1scale`,
      });
    }
  }

  // 12b/c/d. Body <p> font-size < 13px, line-height < 1.30, cramped letter-spacing <= -0.015em
  for (const pRec of bodyPs) {
    const fs = parseFloat(pRec.st.fontSize) || 16;
    if (fs < 13.0) {
      addDefect({
        category: "typography_hierarchy_collapse",
        severity: "major",
        viewport: viewportKind,
        bbox_1000: rectToBbox(pRec.rect),
        selector: buildUniqueSelector(pRec.el),
        metric_value: Math.round(fs * 100) / 100,
        threshold: 13.0,
        higher_is_better: true,
        explanation: `Primary body prose font-size (${fs.toFixed(1)}px) falls below 13px readability floor.`,
        element_signature: `${domSignature(pRec.el)}#bodyfs`,
      });
    }
    const lhPx = parseFloat(pRec.st.lineHeight);
    if (Number.isFinite(lhPx) && fs > 0) {
      const lhRatio = lhPx / fs;
      if (lhRatio < 1.3) {
        addDefect({
          category: "typography_hierarchy_collapse",
          severity: "major",
          viewport: viewportKind,
          bbox_1000: rectToBbox(pRec.rect),
          selector: buildUniqueSelector(pRec.el),
          metric_value: Math.round(lhRatio * 1000) / 1000,
          threshold: 1.3,
          higher_is_better: true,
          explanation: `Primary body prose line-height ratio (${lhRatio.toFixed(2)}) is crushed below 1.30.`,
          element_signature: `${domSignature(pRec.el)}#bodylh`,
        });
      }
    }
    if (pRec.st.letterSpacing && pRec.st.letterSpacing !== "normal") {
      const lsPx = parseFloat(pRec.st.letterSpacing);
      if (Number.isFinite(lsPx) && fs > 0 && lsPx <= -0.015 * fs) {
        const lsEm = lsPx / fs;
        addDefect({
          category: "typography_hierarchy_collapse",
          severity: "major",
          viewport: viewportKind,
          bbox_1000: rectToBbox(pRec.rect),
          selector: buildUniqueSelector(pRec.el),
          metric_value: Math.round(lsEm * 10000) / 10000,
          threshold: -0.015,
          higher_is_better: true,
          explanation: `Primary body prose letter-spacing (${lsEm.toFixed(3)}em) is cramped below -0.015em.`,
          element_signature: `${domSignature(pRec.el)}#bodyls`,
        });
      }
    }
  }

  // 12e. > 3 distinct rendered primary font families across visible fold elements
  const normalizePrimaryFont = (ff) => {
    if (!ff) return "";
    const first = ff.split(",")[0].replace(/['"]/g, "").trim().toLowerCase();
    if (!first) return "";
    if (["-apple-system", "blinkmacsystemfont", "system-ui", "ui-sans-serif", "sans-serif"].includes(first)) {
      return "system-sans";
    }
    if (["ui-monospace", "monospace"].includes(first)) return "system-mono";
    if (["ui-serif", "serif"].includes(first)) return "system-serif";
    return first;
  };
  const foldFonts = new Map();
  for (const rec of metaList) {
    if (!rec.inFold || rec.ariaHidden || rec.dTxt.length === 0) continue;
    const fam = normalizePrimaryFont(rec.st.fontFamily);
    if (fam && !foldFonts.has(fam)) {
      foldFonts.set(fam, rec);
    }
  }
  if (foldFonts.size > 3) {
    const fontRecs = Array.from(foldFonts.values());
    const uBox = unionRects(fontRecs.map((r) => r.rect));
    addDefect({
      category: "typography_hierarchy_collapse",
      severity: "major",
      viewport: viewportKind,
      bbox_1000: rectToBbox(uBox),
      selector: buildUniqueSelector(fontRecs[fontRecs.length - 1].el),
      metric_value: foldFonts.size,
      threshold: 3.0,
      higher_is_better: false,
      explanation: `Font sprawl: ${foldFonts.size} distinct font families visible in fold (${Array.from(foldFonts.keys()).join(", ")}).`,
      element_signature: "doc::font_sprawl",
    });
  }

  // =========================================================================
  // 13. cramped_spacing_or_dead_void (major)
  // =========================================================================
  for (const rec of metaList) {
    if (!rec.inFold || rec.ariaHidden) continue;

    // 13a. Cramped card/panel inner padding <= 4px
    const isCardContainer =
      rec.el.classList.contains("pc-card") ||
      rec.el.classList.contains("pc-kpi") ||
      rec.el.classList.contains("pc-sidebar") ||
      rec.el.classList.contains("pc-form-grid") ||
      rec.tag === "article" ||
      rec.tag === "aside" ||
      rec.tag === "blockquote" ||
      rec.el.hasAttribute("data-card") ||
      (isBoxedCardLike(rec) &&
        rec.rect.width >= 140 &&
        rec.rect.height >= 48 &&
        !rec.el.classList.contains("pc-table-wrap") &&
        !rec.el.classList.contains("pc-diff-box") &&
        !rec.el.classList.contains("pc-diff-line") &&
        !rec.el.classList.contains("pc-progress-track") &&
        !rec.el.classList.contains("pc-bottom-nav") &&
        Boolean(rec.el.querySelector("h2, h3, h4, p")));

    if (isCardContainer && rec.fullTxt.length > 0) {
      const pt = parseFloat(rec.st.paddingTop) || 0;
      const pl = parseFloat(rec.st.paddingLeft) || 0;
      const minPad = Math.min(pt, pl);
      if (minPad <= 4) {
        addDefect({
          category: "cramped_spacing_or_dead_void",
          severity: "major",
          viewport: viewportKind,
          bbox_1000: rectToBbox(rec.rect),
          selector: buildUniqueSelector(rec.el),
          metric_value: Math.round(minPad * 100) / 100,
          threshold: 12.0,
          higher_is_better: true,
          explanation: `Card/panel inner padding (${minPad}px) is suffocating (<= 4px).`,
          element_signature: `${domSignature(rec.el)}#pad`,
        });
      }
    }

    // 13b. Multi-card grid/flex container with gap <= 2px
    const disp = rec.st.display || "";
    if (disp === "grid" || disp === "inline-grid" || disp === "flex" || disp === "inline-flex") {
      const cardChildren = Array.from(rec.el.children)
        .map((ch) => metaMap.get(ch))
        .filter((m) => m && m.inFold && (m.el.classList.contains("pc-card") || m.el.classList.contains("pc-kpi") || m.tag === "article" || isBoxedCardLike(m)));
      if (cardChildren.length >= 2 && (rec.el.classList.contains("pc-grid") || rec.el.classList.contains("pc-kpi-row") || cardChildren.length >= 2)) {
        // Check if children are laid out horizontally or vertically
        const c0 = cardChildren[0].rect;
        const c1 = cardChildren[1].rect;
        const horizontal = Math.abs(c0.top - c1.top) < Math.min(c0.height, c1.height) * 0.5;
        const rawGap = horizontal ? rec.st.columnGap : rec.st.rowGap;
        const gapVal = rawGap === "normal" || !rawGap ? 0 : (parseFloat(rawGap) || 0);
        if (gapVal <= 2) {
          addDefect({
            category: "cramped_spacing_or_dead_void",
            severity: "major",
            viewport: viewportKind,
            bbox_1000: rectToBbox(rec.rect),
            selector: buildUniqueSelector(rec.el),
            metric_value: Math.round(gapVal * 100) / 100,
            threshold: 12.0,
            higher_is_better: true,
            explanation: `Multi-card container gap (${gapVal}px) is crushed (<= 2px).`,
            element_signature: `${domSignature(rec.el)}#gap`,
          });
        }
      }
    }

    // 13c. Blank spacer block inside fold (> 44% of vh)
    if (
      (rec.tag === "div" || rec.tag === "section") &&
      rec.fullTxt.length === 0 &&
      !rec.el.querySelector("img, svg, canvas, video, iframe, input, button, select, textarea")
    ) {
      const visTop = Math.max(0, rec.rect.top);
      const visBot = Math.min(vh, rec.rect.bottom);
      const visH = Math.max(0, visBot - visTop);
      if (visH > vh * 0.44 && rec.rect.width >= vw * 0.25) {
        addDefect({
          category: "cramped_spacing_or_dead_void",
          severity: "major",
          viewport: viewportKind,
          bbox_1000: toBbox1000(rec.rect.left, visTop, rec.rect.right, visBot),
          selector: buildUniqueSelector(rec.el),
          metric_value: Math.round((visH / vh) * 1000) / 1000,
          threshold: 0.44,
          higher_is_better: false,
          explanation: `Unmotivated blank spacer occupies ${Math.round((visH / vh) * 100)}% of viewport height.`,
          element_signature: `${domSignature(rec.el)}#spacer`,
        });
      }
    }
  }

  // 13d. Massive empty dead void above h1 (> 48% of fold height with no focal media above)
  if (h1Rec && h1Rec.rect.top > vh * 0.48) {
    const headerEl = document.querySelector("header");
    const headerBot = headerEl ? headerEl.getBoundingClientRect().bottom : 0;
    const hasMediaAbove = metaList.some(
      (m) =>
        (m.tag === "img" || m.tag === "svg" || m.tag === "canvas" || m.tag === "video") &&
        m.rect.top >= headerBot &&
        m.rect.bottom <= h1Rec.rect.top + 20 &&
        m.rect.height >= 80
    );
    if (!hasMediaAbove) {
      // Identify cause element (e.g. main/section with massive padding-top)
      let causeEl = h1Rec.el;
      let cur = h1Rec.el;
      while (cur && cur.nodeType === 1 && cur !== body && cur !== docEl) {
        const cs = window.getComputedStyle(cur);
        const pt = parseFloat(cs.paddingTop) || 0;
        const mt = parseFloat(cs.marginTop) || 0;
        if (pt >= vh * 0.25 || mt >= vh * 0.25) {
          causeEl = cur;
          break;
        }
        cur = cur.parentElement;
      }
      const ratio = h1Rec.rect.top / vh;
      addDefect({
        category: "cramped_spacing_or_dead_void",
        severity: "major",
        viewport: viewportKind,
        bbox_1000: toBbox1000(0, headerBot, vw, h1Rec.rect.top),
        selector: buildUniqueSelector(causeEl),
        metric_value: Math.round(ratio * 1000) / 1000,
        threshold: 0.48,
        higher_is_better: false,
        explanation: `Primary headline sits at ${Math.round(ratio * 100)}% of viewport height, leaving a dead vertical void above content.`,
        element_signature: `${domSignature(causeEl)}#topvoid`,
      });
    }
  }

  // =========================================================================
  // 14. material_or_palette_clash (major)
  // =========================================================================
  const isBlueRootPalette = rootBgCol.b > rootBgCol.r + 14 && rootBgCol.b > rootBgCol.g + 6;
  const mediaNodes = metaList.filter((m) => (m.tag === "img" || m.tag === "svg") && m.inFold && m.rect.width >= 60 && m.rect.height >= 40);

  // Check body too for blueprint grid backdrop
  const blueprintCandidates = body ? [{ el: body, tag: "body", st: window.getComputedStyle(body), rect: { left: 0, top: 0, right: vw, bottom: vh, width: vw, height: vh }, inFold: true }, ...metaList] : metaList;
  for (const rec of blueprintCandidates) {
    if (!rec.inFold) continue;
    const bgImg = rec.st.backgroundImage || "none";
    if (bgImg === "none") continue;

    // 14d. Tiled blueprint CSS grid backdrop
    const isRepeating = /repeating-linear-gradient\(/i.test(bgImg);
    const linearCount = (bgImg.match(/linear-gradient\(/gi) || []).length;
    const bgSizeParts = (rec.st.backgroundSize || "").match(/([\d.]+)px/gi) || [];
    const bgSizeNums = bgSizeParts.map((s) => parseFloat(s)).filter((n) => Number.isFinite(n) && n > 0);
    const hasSmallTile = bgSizeNums.length > 0 && bgSizeNums.some((n) => n <= 48);
    if ((isRepeating && (hasSmallTile || bgSizeNums.length === 0)) || (linearCount >= 2 && hasSmallTile)) {
      const repEl = rec.el === body ? (document.querySelector("main") || body) : rec.el;
      addDefect({
        category: "material_or_palette_clash",
        severity: "major",
        viewport: viewportKind,
        bbox_1000: rectToBbox(rec.rect),
        selector: buildUniqueSelector(repEl),
        metric_value: 1.0,
        threshold: 0.0,
        higher_is_better: false,
        explanation: "Tiled CSS blueprint grid backdrop clashes with editorial surface craft.",
        element_signature: `${domSignature(rec.el)}#blueprint`,
      });
    }
  }

  for (const rec of metaList) {
    if (!rec.inFold || rec.ariaHidden) continue;

    // 14a. Default Tailwind blue CTA on non-blue palette
    const isCtaLike =
      rec.tag === "button" ||
      rec.el.hasAttribute("data-primary-cta") ||
      (rec.tag === "a" && /btn|cta|primary/i.test(cleanClasses(rec.el).join(" ")));
    if (isCtaLike && !isBlueRootPalette) {
      const bg = parseColor(rec.st.backgroundColor);
      if (isDefaultTailwindBlue(bg)) {
        addDefect({
          category: "material_or_palette_clash",
          severity: "major",
          viewport: viewportKind,
          bbox_1000: rectToBbox(rec.rect),
          selector: buildUniqueSelector(rec.el),
          metric_value: 1.0,
          threshold: 0.0,
          higher_is_better: false,
          explanation: "Default Tailwind blue CTA (#2563eb/#3b82f6) clashes with page palette.",
          element_signature: `${domSignature(rec.el)}#twblue`,
        });
      }
    }

    // 14b. Unframed harsh jet-black slab on warm/light page (rootLuma > 0.80)
    if (
      rootLuma > 0.80 &&
      rec.rect.width >= 160 &&
      rec.rect.height >= 64 &&
      ["div", "section", "article", "aside"].includes(rec.tag) &&
      !rec.el.closest("pre, code, header, nav")
    ) {
      const onlyCode = rec.el.querySelector("pre, code") && !rec.el.querySelector("h1, h2, h3, p");
      if (!onlyCode) {
        const bg = parseColor(rec.st.backgroundColor);
        if (bg.a >= 0.90 && bg.r <= 14 && bg.g <= 14 && bg.b <= 14) {
          const delta = Math.round((rootLuma - relLum(bg)) * 1000) / 1000;
          addDefect({
            category: "material_or_palette_clash",
            severity: "major",
            viewport: viewportKind,
            bbox_1000: rectToBbox(rec.rect),
            selector: buildUniqueSelector(rec.el),
            metric_value: delta,
            threshold: 0.50,
            higher_is_better: false,
            explanation: `Harsh jet-black opaque slab sits unframed on light page (luma contrast ${delta.toFixed(2)}).`,
            element_signature: `${domSignature(rec.el)}#blackslab`,
          });
        }
      }
    }

    // 14c. Overdark full-bleed photo/media scrim (rgba(0,0,0, alpha >= 0.65))
    if (rec.tag !== "img" && rec.tag !== "svg" && mediaNodes.length > 0) {
      let scrimAlpha = 0;
      const bg = parseColor(rec.st.backgroundColor);
      if (bg.a >= 0.65 && bg.r <= 30 && bg.g <= 30 && bg.b <= 30) {
        scrimAlpha = Math.max(scrimAlpha, bg.a * rec.effOp);
      }
      const bgImg = rec.st.backgroundImage || "none";
      if (bgImg !== "none" && /gradient\(/i.test(bgImg)) {
        const cols = (bgImg.match(/rgba?\([^)]+\)|color\([^)]+\)/gi) || []).map(parseColor);
        const darkAlphas = cols
          .filter((c) => c.a >= 0.65 && c.r <= 30 && c.g <= 30 && c.b <= 30)
          .map((c) => c.a * rec.effOp);
        if (darkAlphas.length >= 2) {
          scrimAlpha = Math.max(scrimAlpha, Math.min(...darkAlphas));
        }
      }
      if (scrimAlpha >= 0.65) {
        for (const med of mediaNodes) {
          if (med.el === rec.el || med.el.contains(rec.el)) continue;
          const ix1 = Math.max(rec.rect.left, med.rect.left);
          const iy1 = Math.max(rec.rect.top, med.rect.top);
          const ix2 = Math.min(rec.rect.right, med.rect.right);
          const iy2 = Math.min(rec.rect.bottom, med.rect.bottom);
          const iw = Math.max(0, ix2 - ix1);
          const ih = Math.max(0, iy2 - iy1);
          const medArea = med.rect.width * med.rect.height;
          if (medArea > 0 && (iw * ih) / medArea >= 0.6) {
            // Confirm scrim actually paints above media (overlay or descendant positioned over media)
            const isOverlay =
              rec.st.position === "absolute" ||
              rec.st.position === "fixed" ||
              rec.el.classList.contains("scrim") ||
              /scrim|overlay/i.test(cleanClasses(rec.el).join(" "));
            if (isOverlay && !rec.el.contains(med.el)) {
              addDefect({
                category: "material_or_palette_clash",
                severity: "major",
                viewport: viewportKind,
                bbox_1000: rectToBbox(rec.rect),
                selector: buildUniqueSelector(rec.el),
                metric_value: Math.round(scrimAlpha * 1000) / 1000,
                threshold: 0.45,
                higher_is_better: false,
                explanation: `Overdark scrim (alpha ${scrimAlpha.toFixed(2)}) crushes underlying image/media.`,
                element_signature: `${domSignature(rec.el)}#scrim`,
              });
              break;
            }
          }
        }
      }
    }
  }

  // Snapshot visible interactive/CTA controls for collateral geometry regression checks
  const interactiveControls = {};
  for (const rec of metaList) {
    if (rec.ariaHidden) continue;
    const clsList = cleanClasses(rec.el);
    const clsStr = clsList.join(" ");
    const inputType = rec.tag === "input" ? (rec.el.getAttribute("type") || "").toLowerCase() : "";
    const isCtaOrBtnControl =
      rec.tag === "button" ||
      rec.role === "button" ||
      rec.el.hasAttribute("data-primary-cta") ||
      (rec.tag === "input" && (inputType === "submit" || inputType === "button")) ||
      (rec.tag === "a" && (rec.el.classList.contains("btn") || /(?:^|\s|[-_])(btn|button|cta|primary)/i.test(clsStr)));
    if (!isCtaOrBtnControl) continue;
    const sig = domSignature(rec.el);
    const state = inspectOneElement(rec.el, vw, vh);
    const isPrimaryCta = Boolean(
      rec.el.hasAttribute("data-primary-cta") ||
      inputType === "submit" ||
      /(?:^|\s|[-_])(buy|checkout|submit|primary|cta|hero-cta|wire)/i.test(clsStr) ||
      (rec.rect.width >= vw * 0.55 && rec.rect.height >= 40)
    );
    interactiveControls[sig] = {
      ...state,
      selector: buildUniqueSelector(rec.el),
      text: rec.fullTxt.slice(0, 60),
      is_primary_cta: isPrimaryCta,
    };
  }

  // Build element_states for all detected defect selectors + extraSelectors
  const stateSelectors = new Set();
  for (const d of defects) {
    if (d.selector) stateSelectors.add(d.selector);
  }
  for (const s of extraSelectors) {
    if (s && typeof s === "string") stateSelectors.add(s);
  }
  const elementStates = inspectSelectorList(Array.from(stateSelectors), vw, vh);

  return {
    viewport: viewportKind,
    width: vw,
    height: vh,
    defects,
    fold_text_chars: foldTextChars,
    fold_interactive_count: foldInteractiveCount,
    element_states: elementStates,
    interactive_controls: interactiveControls,
  };
}
"""
)

# Per-defect score deductions (visual_craft, usability_a11y, anti_slop)
_SCORE_PENALTIES: dict[str, tuple[float, float, float]] = {
    "horizontal_overflow": (2.5, 3.5, 0.4),
    "text_clipping_truncation": (1.8, 2.2, 0.3),
    "element_overlap_collision": (3.0, 3.2, 0.5),
    "wcag_contrast_fail": (1.2, 3.0, 0.3),
    "touch_target_under_44px": (0.8, 2.2, 0.2),
    "nav_wrap_break": (2.0, 1.8, 0.4),
    "z_index_occlusion": (2.5, 3.5, 0.4),
    "broken_or_unmatted_image": (2.8, 1.5, 0.8),
    "baseline_grid_misalignment": (1.4, 0.5, 0.4),
    "viewport_cta_below_fold_or_cut": (1.8, 2.2, 0.4),
    "ai_slop_card_or_badge_confetti": (2.4, 0.6, 4.0),
    "typography_hierarchy_collapse": (2.8, 1.6, 1.2),
    "cramped_spacing_or_dead_void": (2.6, 1.0, 1.5),
    "material_or_palette_clash": (2.6, 0.8, 3.5),
}


def _compute_scores(defects: Sequence[DetectedDefect]) -> dict[str, float]:
    """Compute calibrated [0.0, 10.0] visual_craft, usability_a11y, and anti_slop scores."""
    visual_craft = 9.3
    usability_a11y = 9.5
    anti_slop = 9.5

    # Diminishing returns after first defect in the same category so multi-instance
    # issues still penalize meaningfully without instantly saturating at 0.0.
    seen_per_cat: dict[str, int] = {}
    for defect in defects:
        idx = seen_per_cat.get(defect.category, 0)
        seen_per_cat[defect.category] = idx + 1
        scale = 1.0 if idx == 0 else (0.5 if idx == 1 else 0.25)
        sev_mult = 1.0 if defect.severity == "critical" else (0.85 if defect.severity == "major" else 0.65)
        dc, du, ds = _SCORE_PENALTIES.get(defect.category, (1.5, 1.5, 1.0))
        visual_craft -= dc * scale * sev_mult
        usability_a11y -= du * scale * sev_mult
        anti_slop -= ds * scale * sev_mult

    return {
        "visual_craft": round(max(0.0, min(10.0, visual_craft)), 1),
        "usability_a11y": round(max(0.0, min(10.0, usability_a11y)), 1),
        "anti_slop": round(max(0.0, min(10.0, anti_slop)), 1),
    }


def _normalize_bbox_tuple(raw: Any) -> tuple[int, int, int, int]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return (0, 0, 1, 1)
    x1 = max(0, min(999, int(round(raw[0]))))
    x2 = max(x1 + 1, min(1000, int(round(raw[2]))))
    y1 = max(0, min(999, int(round(raw[1]))))
    y2 = max(y1 + 1, min(1000, int(round(raw[3]))))
    return (x1, y1, x2, y2)


def inspect_selectors(page: Page, selectors: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Inspect CSS selectors in the live DOM for visibility, geometry, and decorative status."""
    unique_selectors = list(dict.fromkeys(s for s in selectors if isinstance(s, str) and s.strip()))
    if not unique_selectors:
        return {}
    vp_size = getattr(page, "viewport_size", None) or {}
    payload = {
        "selectors": unique_selectors,
        "viewportWidth": int(vp_size.get("width", 0)) or None,
        "viewportHeight": int(vp_size.get("height", 0)) or None,
    }
    result = page.evaluate(_INSPECT_SELECTORS_JS, payload)
    return dict(result) if isinstance(result, dict) else {}


def detect_defects(
    page: Page,
    viewport: str = "desktop",
    extra_selectors: Sequence[str] | None = None,
) -> PageSnapshot:
    """Run the deterministic 14-class Playwright oracle on an already loaded page."""
    if viewport not in ("desktop", "mobile"):
        raise ValueError(f"viewport must be 'desktop' or 'mobile', got {viewport!r}")

    extras = list(dict.fromkeys(s for s in (extra_selectors or ()) if isinstance(s, str) and s.strip()))
    vp_size = getattr(page, "viewport_size", None) or {}
    default_w, default_h = (390, 844) if viewport == "mobile" else (1440, 900)
    vp_w = int(vp_size.get("width", default_w)) or default_w
    vp_h = int(vp_size.get("height", default_h)) or default_h
    raw = page.evaluate(
        _DETECT_DEFECTS_JS,
        {
            "viewport": viewport,
            "extraSelectors": extras,
            "viewportWidth": vp_w,
            "viewportHeight": vp_h,
        },
    )

    parsed_defects: list[DetectedDefect] = []
    for item in raw.get("defects", []):
        cat = str(item.get("category", ""))
        if not is_valid_category(cat):
            continue
        sev = str(item.get("severity", "major"))
        if sev not in SEVERITY_RANK:
            sev = "major"
        bbox = _normalize_bbox_tuple(item.get("bbox_1000"))
        raw_evidence = item.get("evidence")
        evidence_dict = dict(raw_evidence) if isinstance(raw_evidence, dict) else {}
        parsed_defects.append(
            DetectedDefect(
                category=cat,
                severity=sev,
                viewport=str(item.get("viewport", viewport)),
                bbox_1000=bbox,
                selector=str(item.get("selector", "")),
                metric_value=float(item.get("metric_value", 0.0)),
                threshold=float(item.get("threshold", 0.0)),
                higher_is_better=bool(item.get("higher_is_better", False)),
                explanation=str(item.get("explanation", "")),
                element_signature=str(item.get("element_signature", "")),
                evidence=evidence_dict,
            )
        )

    parsed_defects.sort(
        key=lambda d: (
            SEVERITY_RANK[d.severity],
            d.bbox_1000[1],
            d.bbox_1000[0],
            d.category,
            d.selector,
        )
    )

    scores = _compute_scores(parsed_defects)

    raw_controls = raw.get("interactive_controls")
    controls_dict = dict(raw_controls) if isinstance(raw_controls, dict) else {}

    return PageSnapshot(
        viewport=str(raw.get("viewport", viewport)),
        width=int(raw.get("width", 1440 if viewport == "desktop" else 390)),
        height=int(raw.get("height", 900 if viewport == "desktop" else 844)),
        defects=parsed_defects,
        fold_text_chars=int(raw.get("fold_text_chars", 0)),
        fold_interactive_count=int(raw.get("fold_interactive_count", 0)),
        element_states=dict(raw.get("element_states", {})),
        scores=scores,
        interactive_controls=controls_dict,
    )


__all__ = [
    "DetectedDefect",
    "PageSnapshot",
    "detect_defects",
    "inspect_selectors",
    "is_non_css_defect",
]
