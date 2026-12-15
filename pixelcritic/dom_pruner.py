# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Deterministic <=2KB DOM & computed-style pruner with sibling collapse,
browser-issued node IDs (data-pc-id), category-diverse budget packing,
and structured page grounding telemetry for PixelCritic.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

MAX_DOM_BYTES = 2048
MAX_TEXT_CHARS = 60

FLAG_PRIORITY_ORDER: tuple[str, ...] = (
    "overlap",
    "clip_x",
    "clip_y",
    "ovx",
    "overflow_x",
    "broken_img",
    "low_cr",
    "nav_wrap",
    "cta_cut",
    "small_tap",
    "slop_glow",
)
_FLAG_RANK: dict[str, int] = {flag: idx for idx, flag in enumerate(FLAG_PRIORITY_ORDER)}

_DEFAULT_PARENT_DISPLAYS = frozenset({"block", "inline", "flow-root", "table-cell", "table-row"})
_NTH_SUFFIX_RE = re.compile(r":nth-of-type\(\d+\)$")

DOM_EXTRACT_JS: str = r"""(opts) => {
  const viewportKind = (opts && opts.viewportKind) === "mobile" ? "mobile" : "desktop";
  const defaultW = viewportKind === "mobile" ? 390 : 1440;
  const defaultH = viewportKind === "mobile" ? 844 : 900;
  const vw = Math.max(1, Math.round((opts && opts.viewportWidth) || defaultW));
  const vh = Math.max(1, Math.round((opts && opts.viewportHeight) || defaultH));
  const docEl = document.documentElement;
  const body = document.body;
  const sw = Math.max(vw, docEl ? docEl.scrollWidth : 0, body ? body.scrollWidth : 0);
  const sh = Math.max(vh, docEl ? docEl.scrollHeight : 0, body ? body.scrollHeight : 0);
  const ovx = Math.max(0, Math.round(sw - vw));

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const escCss = (s) => {
    if (typeof CSS !== "undefined" && typeof CSS.escape === "function") {
      return CSS.escape(s);
    }
    return String(s).replace(/([^\w-])/g, "\\$1");
  };
  const escAttr = (s) => String(s).replace(/\\/g, "\\\\").replace(/"/g, '\\"');

  // Clear stale browser-issued node IDs so every stamped data-pc-id is 1-to-1 unique.
  for (const prev of Array.from(document.querySelectorAll("[data-pc-id]"))) {
    prev.removeAttribute("data-pc-id");
  }

  const parseColor = (str) => {
    if (!str || str === "transparent") return { r: 0, g: 0, b: 0, a: 0 };
    const m = str.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)/i);
    if (!m) return { r: 0, g: 0, b: 0, a: 0 };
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

  const toHex = (c) => {
    const hex = (n) => clamp(Math.round(n), 0, 255).toString(16).padStart(2, "0");
    return "#" + hex(c.r) + hex(c.g) + hex(c.b);
  };

  const relLum = (c) => {
    const lin = (v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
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

  const effectiveBg = (el) => {
    const layers = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const bg = parseColor(window.getComputedStyle(cur).backgroundColor);
      if (bg.a > 0) layers.push(bg);
      if (bg.a >= 0.999) break;
      cur = cur.parentElement;
    }
    let acc = { r: 255, g: 255, b: 255, a: 1 };
    for (let i = layers.length - 1; i >= 0; i--) {
      acc = composite(layers[i], acc);
    }
    return acc;
  };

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

  const shortTagOrClass = (el) => {
    if (!el || el.nodeType !== 1) return "";
    const tag = el.tagName.toLowerCase();
    if (el.id) return `${tag}#${escCss(el.id)}`;
    const cls = cleanClasses(el);
    if (cls.length > 0) return `${tag}.${escCss(cls[0])}`;
    return tag;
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

  const buildUniqueSelector = (el) => {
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
    while (cur && cur.nodeType === 1 && cur !== docEl && depth < 12) {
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
    while (cur && cur.nodeType === 1 && cur !== docEl) {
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

  const countRootCssVars = () => {
    const vars = new Set();
    if (docEl && docEl.style) {
      for (let i = 0; i < docEl.style.length; i++) {
        const p = docEl.style[i];
        if (p && p.startsWith("--")) vars.add(p);
      }
    }
    for (const sheet of Array.from(document.styleSheets || [])) {
      let rules;
      try {
        rules = sheet.cssRules;
      } catch (_e) {
        continue;
      }
      if (!rules) continue;
      for (const rule of Array.from(rules)) {
        if (rule.type === 1 && rule.selectorText && /(?::root|\bhtml\b)/i.test(rule.selectorText)) {
          const st = rule.style;
          for (let i = 0; i < st.length; i++) {
            const p = st[i];
            if (p && p.startsWith("--")) vars.add(p);
          }
        }
      }
    }
    return vars.size;
  };

  const SKIP_TAGS = new Set([
    "script", "style", "noscript", "template", "meta", "link", "head", "title", "br", "wbr",
    "path", "circle", "rect", "line", "polygon", "polyline", "ellipse", "g", "defs",
    "clippath", "lineargradient", "radialgradient", "stop", "use", "symbol", "mask", "filter",
  ]);
  const INTERACTIVE_TAGS = new Set(["a", "button", "input", "select", "textarea", "summary"]);
  const INTERACTIVE_ROLES = new Set(["button", "tab", "link", "menuitem", "switch", "checkbox"]);
  const GENERIC_FONTS = new Set([
    "sans-serif", "serif", "monospace", "cursive", "fantasy", "system-ui", "ui-sans-serif",
    "ui-serif", "ui-monospace", "-apple-system", "blinkmacsystemfont",
  ]);

  const FLAG_PRIORITY = [
    "overlap",
    "clip_x",
    "clip_y",
    "ovx",
    "overflow_x",
    "broken_img",
    "low_cr",
    "nav_wrap",
    "cta_cut",
    "small_tap",
    "slop_glow",
  ];
  const flagRank = (f) => {
    const idx = FLAG_PRIORITY.indexOf(f);
    return idx >= 0 ? idx : FLAG_PRIORITY.length + 1;
  };

  const directText = (el) => {
    let out = "";
    for (const n of el.childNodes) {
      if (n.nodeType === 3 && n.nodeValue) out += n.nodeValue;
    }
    return out.replace(/\s+/g, " ").trim();
  };

  const visibleText = (el) => (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim();

  const fontSet = [];
  const addFont = (ff) => {
    if (!ff || fontSet.length >= 6) return;
    const first = ff.split(",")[0].replace(/['"]/g, "").trim();
    if (!first) return;
    const low = first.toLowerCase();
    if (GENERIC_FONTS.has(low) && fontSet.length > 0) return;
    if (!fontSet.includes(first)) fontSet.push(first);
  };

  const rootBg = toHex(effectiveBg(body || docEl));
  const h1Count = document.querySelectorAll("h1").length;
  const lang = ((docEl && docEl.getAttribute("lang")) || "").trim().slice(0, 16);

  const candidates = [];
  const visibleFoldNodes = [];
  const allEls = body ? Array.from(body.querySelectorAll("*")) : [];

  for (const el of allEls) {
    const tag = el.tagName.toLowerCase();
    if (SKIP_TAGS.has(tag)) continue;

    const st = window.getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden" || parseFloat(st.opacity) === 0) {
      continue;
    }

    const rect = el.getBoundingClientRect();
    const isBrokenImg =
      tag === "img" &&
      (!el.complete ||
        el.naturalWidth === 0 ||
        (rect.width > 10 &&
          rect.height > 10 &&
          el.naturalHeight > 0 &&
          Math.abs(el.naturalWidth / el.naturalHeight / (rect.width / rect.height) - 1) > 0.35));

    if (!isBrokenImg && (rect.width < 1 || rect.height < 1)) continue;
    if (rect.bottom < -2 || rect.top > vh + 120) continue;

    addFont(st.fontFamily);

    const fs = parseFloat(st.fontSize) || 16;
    const fw = parseInt(st.fontWeight, 10) || 400;
    const lhPx = parseFloat(st.lineHeight);
    const lh = Number.isFinite(lhPx) && fs > 0 ? Math.round((lhPx / fs) * 100) / 100 : 1.2;

    const fgRaw = parseColor(st.color);
    const bgCol = effectiveBg(el);
    const fgCol = fgRaw.a < 1 ? composite(fgRaw, bgCol) : fgRaw;
    const cr = contrastRatio(fgCol, bgCol);

    const dTxt = directText(el);
    const fullTxt = visibleText(el);
    const role = (el.getAttribute("role") || "").toLowerCase();
    const isInteractive = INTERACTIVE_TAGS.has(tag) || INTERACTIVE_ROLES.has(role);
    const classes = cleanClasses(el);

    const flags = [];

    // 1. Horizontal overflow
    if (rect.right > vw + 2 || rect.left < -2) {
      flags.push("ovx");
    }

    // 2. Text clipping
    const ovX = st.overflowX || st.overflow;
    const ovY = st.overflowY || st.overflow;
    if (
      fullTxt.length > 0 &&
      (ovX === "hidden" || ovX === "clip") &&
      st.textOverflow !== "ellipsis" &&
      el.scrollWidth > el.clientWidth + 4
    ) {
      flags.push("clip_x");
    }
    if (
      fullTxt.length > 0 &&
      (ovY === "hidden" || ovY === "clip") &&
      el.scrollHeight > el.clientHeight + 4
    ) {
      flags.push("clip_y");
    }

    // 3. WCAG contrast failure on elements owning direct text
    const ownsText = dTxt.length > 0 || (isInteractive && fullTxt.length > 0 && el.children.length === 0);
    if (ownsText) {
      const isLarge = fs >= 24 || (fs >= 18.66 && fw >= 700);
      const minCr = isLarge ? 3.0 : 4.5;
      if (cr < minCr) {
        flags.push("low_cr");
      }
    }

    // 4. Mobile touch target < 44x44px
    if (viewportKind === "mobile" && isInteractive) {
      const isInlineProseLink =
        tag === "a" &&
        st.display === "inline" &&
        el.parentElement &&
        ["p", "li", "blockquote", "dd"].includes(el.parentElement.tagName.toLowerCase());
      if (!isInlineProseLink && (rect.width < 44 || rect.height < 44)) {
        flags.push("small_tap");
      }
    }

    // 5. Broken or distorted image
    if (isBrokenImg) {
      flags.push("broken_img");
    }

    // 6. Nav wrap break
    if (tag === "nav") {
      const navItems = Array.from(el.querySelectorAll("a, button")).filter((n) => {
        const r = n.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      });
      if (navItems.length >= 2) {
        const ys = navItems.map((n) => n.getBoundingClientRect().top);
        const ySpread = Math.max(...ys) - Math.min(...ys);
        if (ySpread > 14 || rect.height > 104) {
          flags.push("nav_wrap");
        }
      }
    } else if (
      (tag === "a" || tag === "button") &&
      el.closest("nav, header") &&
      fullTxt.length > 0 &&
      fullTxt.length <= 16 &&
      Number.isFinite(lhPx) &&
      rect.height > lhPx * 1.65 + 16
    ) {
      flags.push("nav_wrap");
    }

    // 7. AI-slop neon glow or thick colored accent border stripe
    const boxShadow = st.boxShadow || "";
    const borderLeftW = parseFloat(st.borderLeftWidth) || 0;
    const borderRad = parseFloat(st.borderRadius) || 0;
    if (
      (boxShadow !== "none" && /rgba?\(\s*(?:1[2-9]\d|2\d\d)\s*,\s*(?:[0-9]{1,2}|1[0-5]\d)\s*,\s*(?:2\d\d|1[89]\d)/i.test(boxShadow)) ||
      (borderLeftW >= 4 && borderRad >= 8 && st.borderLeftStyle !== "none")
    ) {
      flags.push("slop_glow");
    }

    // 8. Primary CTA sliced at viewport bottom fold
    if (
      isInteractive &&
      (tag === "button" || role === "button" || /cta|primary|btn/i.test(classes.join(" "))) &&
      rect.top < vh &&
      rect.bottom > vh + 4
    ) {
      flags.push("cta_cut");
    }

    const clsStr = classes.join(" ");
    const isLandmark =
      tag === "h1" ||
      tag === "header" ||
      tag === "nav" ||
      tag === "main" ||
      tag === "img" ||
      tag === "svg" ||
      tag === "canvas" ||
      (tag === "h2" && rect.top < vh) ||
      (isInteractive && (tag === "button" || role === "button" || /cta|primary|btn/i.test(clsStr))) ||
      ((st.display.includes("grid") || st.display.includes("flex")) &&
        el.children.length >= 2 &&
        rect.width >= vw * 0.35 &&
        rect.height >= 60);

    const record = {
      el,
      tag,
      classes,
      rect,
      st,
      fs,
      fw,
      lh,
      fgHex: toHex(fgCol),
      bgHex: toHex(bgCol),
      cr,
      txt: fullTxt.slice(0, 60),
      flags,
      isLandmark,
      isLeafContent: ownsText || isInteractive || tag === "img",
      nodeId: "",
    };

    if (record.isLeafContent && visibleFoldNodes.length < 80 && rect.width >= 8 && rect.height >= 8) {
      visibleFoldNodes.push(record);
    }
    if (flags.length > 0 || isLandmark) {
      candidates.push(record);
    }
  }

  // Pairwise overlap detection on capped fold content nodes
  const overlapAdded = new Set();
  for (let i = 0; i < visibleFoldNodes.length; i++) {
    const a = visibleFoldNodes[i];
    for (let j = i + 1; j < visibleFoldNodes.length; j++) {
      const b = visibleFoldNodes[j];
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const ix1 = Math.max(a.rect.left, b.rect.left);
      const iy1 = Math.max(a.rect.top, b.rect.top);
      const ix2 = Math.min(a.rect.right, b.rect.right);
      const iy2 = Math.min(a.rect.bottom, b.rect.bottom);
      const iw = ix2 - ix1;
      const ih = iy2 - iy1;
      if (iw < 8 || ih < 8) continue;
      const interArea = iw * ih;
      const minArea = Math.min(a.rect.width * a.rect.height, b.rect.width * b.rect.height);
      if (minArea > 0 && interArea / minArea > 0.12) {
        if (!a.flags.includes("overlap")) a.flags.push("overlap");
        if (!b.flags.includes("overlap")) b.flags.push("overlap");
        overlapAdded.add(a);
        overlapAdded.add(b);
      }
    }
  }
  for (const rec of overlapAdded) {
    if (!candidates.includes(rec)) candidates.push(rec);
  }

  // Deduplicate candidates in deterministic DOM order and stamp stable data-pc-id="pc-N" handles.
  const tier1Raw = [];
  const tier2 = [];
  const seen = new Set();
  let pcSeq = 0;
  for (const rec of candidates) {
    if (seen.has(rec.el)) continue;
    seen.add(rec.el);
    pcSeq += 1;
    rec.nodeId = `pc-${pcSeq}`;
    try {
      rec.el.setAttribute("data-pc-id", rec.nodeId);
    } catch (_e) {
      // Ignore read-only SVG/foreign element edge cases.
    }
    if (rec.flags.length > 0) {
      tier1Raw.push(rec);
    } else if (rec.isLandmark) {
      tier2.push(rec);
    }
  }

  const byPos = (a, b) => (a.rect.top - b.rect.top) || (a.rect.left - b.rect.left);
  tier1Raw.sort(byPos);
  tier2.sort(byPos);

  // Collapse Tier-1 siblings sharing (same parentElement, tag, classes, sorted flags)
  // into a single representative annotated with sibling count & shared class context.
  const parentIds = new Map();
  let parentSeq = 0;
  const getParentId = (el) => {
    const p = el.parentElement;
    if (!p) return 0;
    if (!parentIds.has(p)) {
      parentSeq += 1;
      parentIds.set(p, parentSeq);
    }
    return parentIds.get(p);
  };

  const groupMap = new Map();
  const tier1Groups = [];
  for (const rec of tier1Raw) {
    const pid = getParentId(rec.el);
    const clsKey = [...rec.classes].sort().join(".");
    const flagsKey = [...rec.flags].sort().join(",");
    const gKey = `${pid}|${rec.tag}|${clsKey}|${flagsKey}`;
    if (groupMap.has(gKey)) {
      const grp = groupMap.get(gKey);
      grp.members.push(rec);
    } else {
      const grp = { key: gKey, rep: rec, members: [rec] };
      groupMap.set(gKey, grp);
      tier1Groups.push(grp);
    }
  }

  // Category-diverse round-robin selection across distinct defect flag types
  // so repeated small_tap links never starve other defect categories before Python pruning.
  const primaryFlag = (flags) => {
    let best = flags[0] || "";
    let bestRank = flagRank(best);
    for (const fl of flags) {
      const r = flagRank(fl);
      if (r < bestRank) {
        best = fl;
        bestRank = r;
      }
    }
    return best;
  };

  const byImpactPos = (a, b) =>
    (b.members.length - a.members.length) ||
    (a.rep.rect.top - b.rep.rect.top) ||
    (a.rep.rect.left - b.rep.rect.left);
  tier1Groups.sort(byImpactPos);

  const orderedTier1 = [];
  const remaining = [...tier1Groups];
  const covered = new Set();

  // Pass 0: guarantee at least 1 representative per distinct flag category in priority order.
  for (const fl of FLAG_PRIORITY) {
    if (covered.has(fl)) continue;
    const idx = remaining.findIndex((g) => g.rep.flags.includes(fl));
    if (idx >= 0) {
      const picked = remaining.splice(idx, 1)[0];
      orderedTier1.push(picked);
      for (const f of picked.rep.flags) covered.add(f);
    }
  }

  // Pass 1+: round-robin across buckets keyed by primary flag.
  const buckets = new Map();
  for (const grp of remaining) {
    const pf = primaryFlag(grp.rep.flags);
    if (!buckets.has(pf)) buckets.set(pf, []);
    buckets.get(pf).push(grp);
  }
  const bucketKeys = Array.from(buckets.keys()).sort((a, b) => {
    const d = flagRank(a) - flagRank(b);
    return d !== 0 ? d : a.localeCompare(b);
  });
  let more = true;
  while (more && orderedTier1.length < 48) {
    more = false;
    for (const bk of bucketKeys) {
      const arr = buckets.get(bk);
      if (arr && arr.length > 0) {
        orderedTier1.push(arr.shift());
        more = true;
        if (orderedTier1.length >= 48) break;
      }
    }
  }

  const buildEntry = (rec, tier, members) => {
    const r = rec.rect;
    const x1 = clamp(Math.round((r.left / vw) * 1000), 0, 999);
    const x2 = clamp(Math.round((r.right / vw) * 1000), x1 + 1, 1000);
    const y1 = clamp(Math.round((r.top / vh) * 1000), 0, 999);
    const y2 = clamp(Math.round((r.bottom / vh) * 1000), y1 + 1, 1000);

    const styleObj = {
      fs: Math.round(rec.fs * 10) / 10,
      fw: rec.fw,
      lh: rec.lh,
      c: rec.fgHex,
      bg: rec.bgHex,
      cr: rec.cr,
    };
    const ov = rec.st.overflow;
    if (ov && ov !== "visible") styleObj.ov = ov;
    const zi = rec.st.zIndex;
    if (zi && zi !== "auto" && zi !== "0") {
      const ziNum = parseInt(zi, 10);
      styleObj.zi = Number.isFinite(ziNum) ? ziNum : zi;
    }
    const br = parseFloat(rec.st.borderRadius);
    if (Number.isFinite(br) && br > 0) styleObj.br = Math.round(br);
    const pad = (rec.st.padding || "").trim();
    if (pad && pad !== "0px" && pad !== "0px 0px" && pad !== "0px 0px 0px 0px") {
      styleObj.pad = pad;
    }

    const parent = rec.el.parentElement;
    const pSel = parent ? shortTagOrClass(parent) : "";
    let pDisplay = "";
    let pOverflow = "";
    if (parent && parent.nodeType === 1) {
      const pSt = window.getComputedStyle(parent);
      pDisplay = pSt.display || "block";
      pOverflow = pSt.overflow || pSt.overflowX || "visible";
    }

    const sharedClass = rec.classes.length > 0 ? rec.classes[0] : "";
    const sibCount = members ? members.length : 1;
    let groupSelector = "";
    if (sibCount > 1) {
      if (sharedClass) {
        const tagCls = `${rec.tag}.${escCss(sharedClass)}`;
        let matchCount = 0;
        try {
          matchCount = document.querySelectorAll(tagCls).length;
        } catch (_e) {
          matchCount = 0;
        }
        groupSelector = matchCount === sibCount ? tagCls : (pSel ? `${pSel} > ${tagCls}` : tagCls);
      } else {
        groupSelector = pSel ? `${pSel} > ${rec.tag}` : rec.tag;
      }
    }

    const entry = {
      id: rec.nodeId,
      s: buildUniqueSelector(rec.el),
      t: rec.tag,
      b: [x1, y1, x2, y2],
      st: styleObj,
      _tier: tier,
      _parent: { sel: pSel, d: pDisplay, ov: pOverflow },
      _sc: sharedClass,
      _sib: sibCount,
      _sib_ids: members ? members.map((m) => m.nodeId) : [rec.nodeId],
      _gs: groupSelector,
    };
    if (rec.txt) entry.txt = rec.txt;
    if (rec.flags.length > 0) entry.f = rec.flags;
    return entry;
  };

  const els = [
    ...orderedTier1.map((grp) => buildEntry(grp.rep, 1, grp.members)),
    ...tier2.slice(0, 12).map((rec) => buildEntry(rec, 2, [rec])),
  ];

  return {
    vp: { k: viewportKind, w: vw, h: vh, sw: Math.round(sw), sh: Math.round(sh), ovx },
    meta: {
      lang,
      h1: h1Count,
      fonts: fontSet.slice(0, 6),
      bg: rootBg,
      tokens: countRootCssVars(),
    },
    els,
  };
}
"""


GROUNDING_FACTS_JS: str = r"""(opts) => {
  const viewportKind = (opts && opts.viewportKind) === "mobile" ? "mobile" : "desktop";
  const defaultW = viewportKind === "mobile" ? 390 : 1440;
  const defaultH = viewportKind === "mobile" ? 844 : 900;
  const vw = Math.max(1, Math.round((opts && opts.viewportWidth) || defaultW));
  const vh = Math.max(1, Math.round((opts && opts.viewportHeight) || defaultH));
  const docEl = document.documentElement;
  const body = document.body;
  const sw = Math.max(vw, docEl ? docEl.scrollWidth : 0, body ? body.scrollWidth : 0);
  const sh = Math.max(vh, docEl ? docEl.scrollHeight : 0, body ? body.scrollHeight : 0);
  const ovx = Math.max(0, Math.round(sw - vw));

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const escCss = (s) => {
    if (typeof CSS !== "undefined" && typeof CSS.escape === "function") {
      return CSS.escape(s);
    }
    return String(s).replace(/([^\w-])/g, "\\$1");
  };
  const cleanClasses = (el) => {
    const raw = typeof el.className === "string" ? el.className : (el.getAttribute("class") || "");
    return raw
      .split(/\s+/)
      .map((c) => c.trim())
      .filter((c) => /^[a-zA-Z_-][a-zA-Z0-9_-]{0,40}$/.test(c));
  };
  const isUnique = (sel, el) => {
    try {
      const list = document.querySelectorAll(sel);
      return list.length === 1 && list[0] === el;
    } catch (_e) {
      return false;
    }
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
    return total <= 1 ? tag : `${tag}:nth-of-type(${idx})`;
  };
  const buildUniqueSelector = (el) => {
    if (el.id) {
      const idSel = "#" + escCss(el.id);
      if (isUnique(idSel, el)) return idSel;
    }
    const tag = el.tagName.toLowerCase();
    const classes = cleanClasses(el);
    for (let i = 0; i < Math.min(classes.length, 3); i++) {
      const cSel = `${tag}.${escCss(classes[i])}`;
      if (isUnique(cSel, el)) return cSel;
    }
    const parts = [];
    let cur = el;
    let depth = 0;
    while (cur && cur.nodeType === 1 && cur !== docEl && depth < 12) {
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
    return parts.join(" > ") || tag;
  };
  const shortAncestors = (el) => {
    const out = [];
    let cur = el;
    let depth = 0;
    while (cur && cur.nodeType === 1 && cur !== docEl && depth < 8) {
      const tag = cur.tagName.toLowerCase();
      const cls = cleanClasses(cur);
      out.push(buildUniqueSelector(cur));
      if (cur.id) out.push(`#${escCss(cur.id)}`);
      if (cls.length > 0) out.push(`${tag}.${escCss(cls[0])}`);
      out.push(nthOfTypePart(cur));
      cur = cur.parentElement;
      depth += 1;
    }
    return Array.from(new Set(out));
  };

  const parseColor = (str) => {
    if (!str || str === "transparent") return { r: 0, g: 0, b: 0, a: 0 };
    const m = str.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)/i);
    if (!m) return { r: 0, g: 0, b: 0, a: 0 };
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
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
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
  const effectiveBg = (el) => {
    const layers = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const bg = parseColor(window.getComputedStyle(cur).backgroundColor);
      if (bg.a > 0) layers.push(bg);
      if (bg.a >= 0.999) break;
      cur = cur.parentElement;
    }
    let acc = { r: 255, g: 255, b: 255, a: 1 };
    for (let i = layers.length - 1; i >= 0; i--) {
      acc = composite(layers[i], acc);
    }
    return acc;
  };
  const directText = (el) => {
    let out = "";
    for (const n of el.childNodes) {
      if (n.nodeType === 3 && n.nodeValue) out += n.nodeValue;
    }
    return out.replace(/\s+/g, " ").trim();
  };

  const SKIP_TAGS = new Set([
    "script", "style", "noscript", "template", "meta", "link", "head", "title", "br", "wbr",
    "path", "circle", "rect", "line", "polygon", "polyline", "ellipse", "g", "defs",
  ]);
  const INTERACTIVE_TAGS = new Set(["a", "button", "input", "select", "textarea", "summary"]);

  const tagCounts = {
    h1: 0, h2: 0, h3: 0, header: 0, nav: 0, main: 0, footer: 0, aside: 0, img: 0, button: 0, a: 0, table: 0, form: 0,
  };
  const classSet = new Set();
  const idSet = new Set();
  const selectorsPresent = {};
  const nodeIdMap = {};
  const brokenImgSrcs = [];
  const images = [];
  const contrastSamples = {};
  const visibleNodes = [];
  const overlayEls = [];

  const allEls = body ? Array.from(body.querySelectorAll("*")) : [];
  for (const el of allEls) {
    const tag = el.tagName.toLowerCase();
    tagCounts[tag] = (tagCounts[tag] || 0) + 1;

    if (el.id && idSet.size < 1000) {
      idSet.add(el.id);
      const idSel = "#" + escCss(el.id);
      selectorsPresent[idSel] = (selectorsPresent[idSel] || 0) + 1;
      selectorsPresent[`${tag}${idSel}`] = (selectorsPresent[`${tag}${idSel}`] || 0) + 1;
    }
    const classes = cleanClasses(el);
    for (const c of classes) {
      if (classSet.size < 2000) classSet.add(c);
      if (Object.keys(selectorsPresent).length < 1500) {
        const cEsc = escCss(c);
        selectorsPresent[`.${cEsc}`] = (selectorsPresent[`.${cEsc}`] || 0) + 1;
        selectorsPresent[`${tag}.${cEsc}`] = (selectorsPresent[`${tag}.${cEsc}`] || 0) + 1;
      }
    }
    const pcId = el.getAttribute("data-pc-id");
    if (pcId) {
      const uSel = buildUniqueSelector(el);
      nodeIdMap[pcId] = uSel;
      selectorsPresent[`[data-pc-id="${pcId}"]`] = 1;
    }

    if (SKIP_TAGS.has(tag)) continue;
    const st = window.getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden" || parseFloat(st.opacity) === 0) continue;

    const rect = el.getBoundingClientRect();

    if (tag === "img") {
      const src = el.getAttribute("src") || el.currentSrc || "";
      const nw = el.naturalWidth || 0;
      const nh = el.naturalHeight || 0;
      const complete = Boolean(el.complete);
      const missingResource = !complete || nw === 0;
      let distortionPct = null;
      if (!missingResource && nh > 0 && rect.width > 10 && rect.height > 10) {
        distortionPct = Math.round(Math.abs((nw / nh) / (rect.width / rect.height) - 1) * 1000) / 10;
      }
      if (missingResource && src) brokenImgSrcs.push(src);
      const imgSel = buildUniqueSelector(el);
      selectorsPresent[imgSel] = 1;
      images.push({
        selector: imgSel,
        node_id: pcId || "",
        id: el.id || "",
        classes,
        src,
        complete,
        natural_width: nw,
        natural_height: nh,
        rendered_width: Math.round(rect.width),
        rendered_height: Math.round(rect.height),
        aspect_distortion_pct: distortionPct,
        missing_resource: missingResource,
      });
    }

    if (rect.width < 1 || rect.height < 1) continue;
    if (rect.bottom < -2 || rect.top > vh + 120) continue;

    const pos = st.position;
    const ziNum = parseInt(st.zIndex, 10);
    if (
      pos === "fixed" ||
      pos === "sticky" ||
      ((pos === "absolute" || pos === "relative") && Number.isFinite(ziNum) && ziNum >= 10)
    ) {
      overlayEls.push({ el, rect, sel: buildUniqueSelector(el) });
    }

    const dTxt = directText(el);
    const isInteractive = INTERACTIVE_TAGS.has(tag);
    if (dTxt.length > 0 || isInteractive || tag === "img") {
      const uSel = buildUniqueSelector(el);
      if (Object.keys(selectorsPresent).length < 1800) {
        selectorsPresent[uSel] = 1;
      }
      if (dTxt.length > 0 && Object.keys(contrastSamples).length < 150) {
        const fgRaw = parseColor(st.color);
        const bgCol = effectiveBg(el);
        const fgCol = fgRaw.a < 1 ? composite(fgRaw, bgCol) : fgRaw;
        contrastSamples[uSel] = contrastRatio(fgCol, bgCol);
      }
      if (visibleNodes.length < 100 && rect.width >= 8 && rect.height >= 8) {
        visibleNodes.push({
          el,
          tag,
          rect,
          sel: uSel,
          ancestors: shortAncestors(el),
        });
      }
    }
  }

  for (const [t, c] of Object.entries(tagCounts)) {
    selectorsPresent[t] = c;
  }

  // Measured pairwise overlaps on visible fold nodes.
  const overlaps = [];
  for (let i = 0; i < visibleNodes.length; i++) {
    const a = visibleNodes[i];
    for (let j = i + 1; j < visibleNodes.length; j++) {
      const b = visibleNodes[j];
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const ix1 = Math.max(a.rect.left, b.rect.left);
      const iy1 = Math.max(a.rect.top, b.rect.top);
      const ix2 = Math.min(a.rect.right, b.rect.right);
      const iy2 = Math.min(a.rect.bottom, b.rect.bottom);
      const iw = ix2 - ix1;
      const ih = iy2 - iy1;
      if (iw < 8 || ih < 8) continue;
      const interArea = iw * ih;
      const minArea = Math.min(a.rect.width * a.rect.height, b.rect.width * b.rect.height);
      if (minArea > 0 && interArea / minArea > 0.12) {
        overlaps.push({
          selector_a: a.sel,
          selector_b: b.sel,
          ancestors_a: a.ancestors,
          ancestors_b: b.ancestors,
          overlap_w: Math.round(iw),
          overlap_h: Math.round(ih),
          overlap_pct: Math.round((interArea / minArea) * 1000) / 10,
        });
      }
    }
  }

  // Measured fixed/sticky/z-index occlusions verified via elementFromPoint.
  const occlusions = [];
  if (overlayEls.length > 0) {
    for (const node of visibleNodes) {
      const r = node.rect;
      if (r.right <= 0 || r.bottom <= 0 || r.left >= vw || r.top >= vh) continue;
      const xLo = clamp(r.left + 2, 1, vw - 2);
      const xHi = clamp(r.right - 2, xLo, vw - 2);
      const yLo = clamp(r.top + 2, 1, vh - 2);
      const yHi = clamp(r.bottom - 2, yLo, vh - 2);
      const pts = [
        [(xLo + xHi) / 2, (yLo + yHi) / 2],
        [xLo + (xHi - xLo) * 0.25, yLo + (yHi - yLo) * 0.25],
        [xLo + (xHi - xLo) * 0.75, yLo + (yHi - yLo) * 0.25],
        [xLo + (xHi - xLo) * 0.25, yLo + (yHi - yLo) * 0.75],
        [xLo + (xHi - xLo) * 0.75, yLo + (yHi - yLo) * 0.75],
      ];
      let hits = 0;
      let hitOccluder = "";
      for (const [px, py] of pts) {
        const topEl = document.elementFromPoint(px, py);
        if (!topEl || topEl === node.el || node.el.contains(topEl) || topEl.contains(node.el)) {
          continue;
        }
        const matchedOverlay = overlayEls.find(
          (ov) => (ov.el === topEl || ov.el.contains(topEl)) && !ov.el.contains(node.el)
        );
        if (matchedOverlay) {
          hits += 1;
          if (!hitOccluder) hitOccluder = matchedOverlay.sel;
        }
      }
      if (hits > 0) {
        occlusions.push({
          target_selector: node.sel,
          target_tag: node.tag,
          target_ancestors: node.ancestors,
          occluder_selector: hitOccluder,
          occlusion_pct: Math.round((hits / pts.length) * 1000) / 10,
        });
      }
    }
  }

  return {
    viewport: { k: viewportKind, w: vw, h: vh },
    scroll_width: Math.round(sw),
    scroll_height: Math.round(sh),
    overflow_x_px: ovx,
    h1_count: tagCounts.h1 || 0,
    tag_counts: tagCounts,
    selectors_present: selectorsPresent,
    classes_present: Array.from(classSet).sort(),
    ids_present: Array.from(idSet).sort(),
    broken_img_srcs: brokenImgSrcs,
    images,
    overlaps,
    occlusions,
    contrast_samples: contrastSamples,
    node_id_map: nodeIdMap,
    telemetry_complete: true,
  };
}
"""


@dataclass(frozen=True)
class PrunedNode:
    """Rich structured metadata for a single kept node (or collapsed sibling group)."""

    node_id: str
    selector: str
    tag: str
    bbox_1000: tuple[int, int, int, int]
    text: str
    style: dict[str, Any]
    flags: tuple[str, ...]
    tier: int
    shared_class: str | None = None
    sibling_count: int = 1
    sibling_node_ids: tuple[str, ...] = ()
    group_selector: str | None = None
    group_label: str | None = None
    parent_selector: str | None = None
    parent_display: str | None = None
    parent_overflow: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "selector": self.selector,
            "tag": self.tag,
            "bbox_1000": list(self.bbox_1000),
            "text": self.text,
            "style": dict(self.style),
            "flags": list(self.flags),
            "tier": self.tier,
            "shared_class": self.shared_class,
            "sibling_count": self.sibling_count,
            "sibling_node_ids": list(self.sibling_node_ids),
            "group_selector": self.group_selector,
            "group_label": self.group_label,
            "parent_selector": self.parent_selector,
            "parent_display": self.parent_display,
            "parent_overflow": self.parent_overflow,
        }


@dataclass(frozen=True)
class PrunedDOM:
    """Structured pruned DOM payload paired with its <=2KB compact JSON wire string."""

    viewport: dict[str, Any]
    meta: dict[str, Any]
    nodes: tuple[PrunedNode, ...]
    payload: dict[str, Any]
    compact_json: str
    byte_length: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "viewport": dict(self.viewport),
            "meta": dict(self.meta),
            "nodes": [n.to_dict() for n in self.nodes],
            "payload": self.payload,
            "byte_length": self.byte_length,
        }


@dataclass(frozen=True)
class PageGroundingFacts:
    """Deterministic browser telemetry snapshot used to verify and ground VLM claims."""

    viewport: dict[str, Any]
    scroll_width: int
    scroll_height: int
    overflow_x_px: int
    h1_count: int
    tag_counts: dict[str, int] = field(default_factory=dict)
    selectors_present: dict[str, int] = field(default_factory=dict)
    classes_present: tuple[str, ...] = ()
    ids_present: tuple[str, ...] = ()
    broken_img_srcs: tuple[str, ...] = ()
    images: tuple[dict[str, Any], ...] = ()
    overlaps: tuple[dict[str, Any], ...] = ()
    occlusions: tuple[dict[str, Any], ...] = ()
    contrast_samples: dict[str, float] = field(default_factory=dict)
    node_id_map: dict[str, str] = field(default_factory=dict)
    telemetry_complete: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "viewport": dict(self.viewport),
            "scroll_width": self.scroll_width,
            "scroll_height": self.scroll_height,
            "overflow_x_px": self.overflow_x_px,
            "h1_count": self.h1_count,
            "tag_counts": dict(self.tag_counts),
            "selectors_present": dict(self.selectors_present),
            "classes_present": list(self.classes_present),
            "ids_present": list(self.ids_present),
            "broken_img_srcs": list(self.broken_img_srcs),
            "images": [dict(img) for img in self.images],
            "overlaps": [dict(ov) for ov in self.overlaps],
            "occlusions": [dict(occ) for occ in self.occlusions],
            "contrast_samples": dict(self.contrast_samples),
            "node_id_map": dict(self.node_id_map),
            "telemetry_complete": self.telemetry_complete,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PageGroundingFacts:
        """Construct PageGroundingFacts from either a facts dict or a pruned DOM dict."""
        if "vp" in data and "h1_count" not in data:
            return cls.from_pruned_dom(data)

        vp = dict(data.get("viewport") or {"k": "desktop", "w": 1440, "h": 900})
        vw = int(vp.get("w", 1440) or 1440)
        vh = int(vp.get("h", 900) or 900)
        sw = int(data.get("scroll_width", vw) or vw)
        sh = int(data.get("scroll_height", vh) or vh)
        ovx = int(data.get("overflow_x_px", max(0, sw - vw)))
        h1_count = int(data.get("h1_count", 0))
        tag_counts = {str(k).lower(): int(v) for k, v in (data.get("tag_counts") or {}).items()}
        if "h1" not in tag_counts:
            tag_counts["h1"] = h1_count
        selectors_present = {
            str(k): int(v) for k, v in (data.get("selectors_present") or {}).items()
        }
        return cls(
            viewport=vp,
            scroll_width=sw,
            scroll_height=sh,
            overflow_x_px=ovx,
            h1_count=h1_count,
            tag_counts=tag_counts,
            selectors_present=selectors_present,
            classes_present=tuple(str(c) for c in (data.get("classes_present") or ())),
            ids_present=tuple(str(i) for i in (data.get("ids_present") or ())),
            broken_img_srcs=tuple(str(s) for s in (data.get("broken_img_srcs") or ())),
            images=tuple(dict(img) for img in (data.get("images") or ())),
            overlaps=tuple(dict(ov) for ov in (data.get("overlaps") or ())),
            occlusions=tuple(dict(occ) for occ in (data.get("occlusions") or ())),
            contrast_samples={
                str(k): float(v) for k, v in (data.get("contrast_samples") or {}).items()
            },
            node_id_map={str(k): str(v) for k, v in (data.get("node_id_map") or {}).items()},
            telemetry_complete=bool(data.get("telemetry_complete", True)),
        )

    @classmethod
    def from_pruned_dom(cls, pruned: dict[str, Any]) -> PageGroundingFacts:
        """Build a best-effort grounding facts snapshot from a pruned DOM JSON dictionary."""
        vp_raw = dict(pruned.get("vp") or {})
        meta = dict(pruned.get("meta") or {})
        vw = int(vp_raw.get("w", 1440) or 1440)
        vh = int(vp_raw.get("h", 900) or 900)
        sw = int(vp_raw.get("sw", vw) or vw)
        sh = int(vp_raw.get("sh", vh) or vh)
        ovx = int(vp_raw.get("ovx", max(0, sw - vw)))
        h1_count = int(meta.get("h1", 0))

        selectors_present: dict[str, int] = {"h1": h1_count}
        contrast_samples: dict[str, float] = {}
        node_id_map: dict[str, str] = {}
        overlaps: list[dict[str, Any]] = []
        for el in pruned.get("els", []):
            if not isinstance(el, dict):
                continue
            sel = str(el.get("s", "")).strip()
            if sel:
                selectors_present[sel] = 1
            node_id = str(el.get("id", "")).strip()
            if node_id and sel:
                node_id_map[node_id] = sel
                selectors_present[f'[data-pc-id="{node_id}"]'] = 1
            st = el.get("st")
            if isinstance(st, dict) and "cr" in st and sel:
                try:
                    contrast_samples[sel] = float(st["cr"])
                except (TypeError, ValueError):
                    pass
            flags = el.get("f") or []
            if "overlap" in flags and sel:
                overlaps.append({"selector_a": sel, "selector_b": "", "overlap_pct": 0.0})

        return cls(
            viewport={"k": vp_raw.get("k", "desktop"), "w": vw, "h": vh},
            scroll_width=sw,
            scroll_height=sh,
            overflow_x_px=ovx,
            h1_count=h1_count,
            tag_counts={"h1": h1_count},
            selectors_present=selectors_present,
            classes_present=(),
            ids_present=(),
            broken_img_srcs=(),
            images=(),
            overlaps=tuple(overlaps),
            occlusions=(),
            contrast_samples=contrast_samples,
            node_id_map=node_id_map,
            telemetry_complete=False,
        )


def serialize_dom_context(pruned: dict[str, Any]) -> str:
    """Serialize pruned DOM context as deterministic compact UTF-8 JSON."""
    return json.dumps(pruned, separators=(",", ":"), ensure_ascii=False)


def _byte_len(payload: dict[str, Any]) -> int:
    return len(serialize_dom_context(payload).encode("utf-8"))


def _clean_style(style: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, val in style.items():
        if val is None or val == "":
            continue
        if key == "ov" and val == "visible":
            continue
        if key == "zi" and (val == "auto" or val == "0" or val == 0):
            continue
        if key == "pad" and val in ("0px", "0px 0px", "0px 0px 0px 0px"):
            continue
        cleaned[key] = val
    return cleaned


def _normalize_bbox(raw_b: Any) -> list[int]:
    if not isinstance(raw_b, (list, tuple)) or len(raw_b) != 4:
        return [0, 0, 1, 1]
    x1 = max(0, min(999, int(round(raw_b[0]))))
    x2 = max(x1 + 1, min(1000, int(round(raw_b[2]))))
    y1 = max(0, min(999, int(round(raw_b[1]))))
    y2 = max(y1 + 1, min(1000, int(round(raw_b[3]))))
    return [x1, y1, x2, y2]


def _fit_base_header(vp: dict[str, Any], meta: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    """Ensure the base {vp, meta, els: []} payload stays strictly <= max_bytes."""
    base: dict[str, Any] = {"vp": dict(vp), "meta": dict(meta), "els": []}
    if _byte_len(base) <= max_bytes:
        return base

    fonts = list(base["meta"].get("fonts", []))
    while fonts and _byte_len(base) > max_bytes:
        fonts.pop()
        base["meta"]["fonts"] = fonts

    for key in ("fonts", "lang", "tokens", "bg", "h1"):
        if _byte_len(base) <= max_bytes:
            break
        base["meta"].pop(key, None)

    if _byte_len(base) > max_bytes:
        base.pop("meta", None)

    if _byte_len(base) > max_bytes:
        raise ValueError(
            f"max_bytes={max_bytes} is too small to fit even minimal viewport telemetry "
            f"({_byte_len(base)} bytes)"
        )
    return base


def _flag_rank(flag: str) -> int:
    return _FLAG_RANK.get(flag, len(FLAG_PRIORITY_ORDER) + 1)


def _primary_flag(flags: list[str]) -> str:
    if not flags:
        return ""
    return min(flags, key=lambda fl: (_flag_rank(fl), fl))


def _infer_python_sibling_group(
    selector: str,
    tag: str,
    flags: list[str],
    shared_class: str,
) -> tuple[str, str] | None:
    """Detect collapsible sibling runs in raw Python-constructed payloads."""
    if not flags:
        return None
    parts = [p.strip() for p in selector.split(">")]
    leaf = parts[-1]
    if not _NTH_SUFFIX_RE.search(leaf):
        return None
    parent_prefix = " > ".join(parts[:-1]) if len(parts) > 1 else ""
    base_leaf = _NTH_SUFFIX_RE.sub("", leaf)
    group_sel = f"{parent_prefix} > {base_leaf}" if parent_prefix else base_leaf
    flags_key = ",".join(sorted(flags))
    return f"{parent_prefix}|{tag}|{shared_class}|{flags_key}", group_sel


def _format_group_label(
    group_selector: str,
    sibling_count: int,
    flags: list[str],
    *,
    include_flags: bool,
) -> str:
    base = f"{group_selector} (x{sibling_count})"
    if include_flags and flags:
        return f"{base} [{','.join(flags)}]"
    return base


def _order_category_diverse(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Order Tier-1 nodes via coverage + flag round-robin, followed by Tier-2 landmarks."""
    tier1 = [c for c in candidates if c["tier"] == 1]
    tier2 = [c for c in candidates if c["tier"] != 1]

    tier1.sort(key=lambda c: (-c["sibling_count"], c["bbox"][1], c["bbox"][0], c["selector"]))
    tier2.sort(key=lambda c: (c["bbox"][1], c["bbox"][0], c["selector"]))

    ordered_t1: list[dict[str, Any]] = []
    remaining = list(tier1)
    covered_flags: set[str] = set()

    # Pass 0: pick 1 top-most representative for every distinct defect flag in priority order.
    all_present_flags = list(FLAG_PRIORITY_ORDER) + sorted(
        {fl for c in remaining for fl in c["flags"] if fl not in _FLAG_RANK}
    )
    for flag in all_present_flags:
        if flag in covered_flags:
            continue
        match_idx = next(
            (i for i, c in enumerate(remaining) if flag in c["flags"]),
            None,
        )
        if match_idx is not None:
            picked = remaining.pop(match_idx)
            ordered_t1.append(picked)
            covered_flags.update(picked["flags"])

    # Pass 1+: round-robin across buckets keyed by primary flag so no category hogs remaining slots.
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in remaining:
        pf = _primary_flag(item["flags"])
        buckets.setdefault(pf, []).append(item)

    bucket_keys = sorted(buckets.keys(), key=lambda fl: (_flag_rank(fl), fl))
    while any(buckets.values()):
        for key in bucket_keys:
            if buckets[key]:
                ordered_t1.append(buckets[key].pop(0))

    return ordered_t1 + tier2


def _build_compact_entry(
    cand: dict[str, Any],
    *,
    drop_flags: bool,
    compact_fallback: bool = False,
) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    if cand["node_id"]:
        entry["id"] = cand["node_id"]
    entry["s"] = cand["selector"]
    entry["t"] = cand["tag"]
    entry["b"] = cand["bbox"]

    txt = cand["text"]
    if txt:
        if compact_fallback:
            trimmed = txt[:20].strip()
            if trimmed:
                entry["txt"] = trimmed
        else:
            entry["txt"] = txt

    if cand["style"]:
        entry["st"] = cand["style"]

    if not drop_flags and cand["flags"]:
        entry["f"] = list(cand["flags"])

    sib_count = cand["sibling_count"]
    if sib_count > 1:
        entry["sib"] = sib_count
        if cand["group_selector"]:
            entry["grp"] = _format_group_label(
                cand["group_selector"],
                sib_count,
                cand["flags"],
                include_flags=False,
            )

    if cand["shared_class"] and (sib_count > 1 or f".{cand['shared_class']}" not in cand["selector"]):
        entry["sc"] = cand["shared_class"]

    if not compact_fallback:
        p_disp = cand["parent_display"]
        if p_disp and p_disp not in _DEFAULT_PARENT_DISPLAYS:
            entry["pd"] = p_disp
        p_ov = cand["parent_overflow"]
        if p_ov and p_ov != "visible":
            entry["po"] = p_ov

    return entry


def _prune_with_metadata(
    raw: dict[str, Any],
    max_bytes: int = MAX_DOM_BYTES,
    drop_flags: bool = False,
) -> tuple[dict[str, Any], list[PrunedNode]]:
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")

    vp = dict(raw.get("vp", {}))
    meta = dict(raw.get("meta", {}))
    if "fonts" in meta and isinstance(meta["fonts"], list):
        meta["fonts"] = [str(f) for f in meta["fonts"][:6]]

    result = _fit_base_header(vp, meta, max_bytes)

    normalized: list[dict[str, Any]] = []
    py_group_index: dict[str, int] = {}

    for raw_el in raw.get("els", []):
        if not isinstance(raw_el, dict):
            continue
        selector = str(raw_el.get("s", "")).strip()
        if not selector:
            continue

        bbox = _normalize_bbox(raw_el.get("b"))
        raw_flags = raw_el.get("f")
        flags = [str(fl) for fl in raw_flags] if isinstance(raw_flags, list) and raw_flags else []
        tag = str(raw_el.get("t", "div")).lower()

        tier_val = raw_el.get("_tier")
        if isinstance(tier_val, int) and tier_val in (1, 2):
            tier = tier_val
        else:
            tier = 1 if flags else 2

        txt = raw_el.get("txt")
        clean_txt = txt.strip()[:MAX_TEXT_CHARS] if isinstance(txt, str) and txt.strip() else ""

        raw_st = raw_el.get("st")
        cleaned_st = _clean_style(raw_st) if isinstance(raw_st, dict) else {}

        node_id = str(raw_el.get("id", "")).strip()
        parent_raw = raw_el.get("_parent") if isinstance(raw_el.get("_parent"), dict) else {}
        p_sel = str(parent_raw.get("sel") or "").strip() or None
        p_disp = str(parent_raw.get("d") or raw_el.get("pd") or "").strip() or None
        p_ov = str(parent_raw.get("ov") or raw_el.get("po") or "").strip() or None

        shared_class = str(raw_el.get("_sc") or raw_el.get("sc") or "").strip() or None
        sib_count = int(raw_el.get("_sib") or raw_el.get("sib") or 1)
        raw_sib_ids = raw_el.get("_sib_ids")
        sib_ids = (
            [str(sid) for sid in raw_sib_ids if sid]
            if isinstance(raw_sib_ids, list) and raw_sib_ids
            else ([node_id] if node_id else [])
        )
        group_sel = str(raw_el.get("_gs") or "").strip() or None

        # Python-side sibling collapse for raw uncollapsed payloads (when JS didn't pre-collapse).
        if sib_count == 1 and "_sib" not in raw_el:
            inferred = _infer_python_sibling_group(selector, tag, flags, shared_class or "")
            if inferred is not None:
                g_key, inferred_gs = inferred
                if g_key in py_group_index:
                    existing = normalized[py_group_index[g_key]]
                    existing["sibling_count"] += 1
                    if node_id:
                        existing["sibling_node_ids"].append(node_id)
                    if not existing["group_selector"]:
                        existing["group_selector"] = inferred_gs
                    continue
                py_group_index[g_key] = len(normalized)
                group_sel = inferred_gs

        normalized.append(
            {
                "node_id": node_id,
                "selector": selector,
                "tag": tag,
                "bbox": bbox,
                "text": clean_txt,
                "style": cleaned_st,
                "flags": flags,
                "tier": tier,
                "shared_class": shared_class,
                "sibling_count": max(1, sib_count),
                "sibling_node_ids": sib_ids,
                "group_selector": group_sel,
                "parent_selector": p_sel,
                "parent_display": p_disp,
                "parent_overflow": p_ov,
            }
        )

    ordered = _order_category_diverse(normalized)

    kept_entries: list[dict[str, Any]] = []
    kept_nodes: list[PrunedNode] = []
    covered_kept_flags: set[str] = set()

    for cand in ordered:
        entry = _build_compact_entry(cand, drop_flags=drop_flags, compact_fallback=False)
        kept_entries.append(entry)
        result["els"] = kept_entries

        if _byte_len(result) > max_bytes:
            kept_entries.pop()
            # If this entry brings an uncovered Tier-1 flag category, try compact fallback.
            has_uncovered_flag = cand["tier"] == 1 and any(
                fl not in covered_kept_flags for fl in cand["flags"]
            )
            fitted = False
            if has_uncovered_flag:
                compact_entry = _build_compact_entry(
                    cand, drop_flags=drop_flags, compact_fallback=True
                )
                kept_entries.append(compact_entry)
                result["els"] = kept_entries
                if _byte_len(result) <= max_bytes:
                    fitted = True
                else:
                    kept_entries.pop()
                    result["els"] = kept_entries
            if not fitted:
                result["els"] = kept_entries
                continue

        covered_kept_flags.update(cand["flags"])
        visible_flags = () if drop_flags else tuple(cand["flags"])
        grp_label = (
            _format_group_label(
                cand["group_selector"] or cand["selector"],
                cand["sibling_count"],
                list(visible_flags),
                include_flags=not drop_flags,
            )
            if cand["sibling_count"] > 1
            else None
        )
        kept_nodes.append(
            PrunedNode(
                node_id=cand["node_id"],
                selector=cand["selector"],
                tag=cand["tag"],
                bbox_1000=tuple(cand["bbox"]),  # type: ignore[arg-type]
                text=cand["text"],
                style=dict(cand["style"]),
                flags=visible_flags,
                tier=cand["tier"],
                shared_class=cand["shared_class"],
                sibling_count=cand["sibling_count"],
                sibling_node_ids=tuple(cand["sibling_node_ids"]),
                group_selector=cand["group_selector"],
                group_label=grp_label,
                parent_selector=cand["parent_selector"],
                parent_display=cand["parent_display"],
                parent_overflow=cand["parent_overflow"],
            )
        )

    assert _byte_len(result) <= max_bytes, (
        f"Pruned DOM payload exceeded max_bytes ({_byte_len(result)} > {max_bytes})"
    )
    return result, kept_nodes


def prune_dom_payload(
    raw: dict[str, Any],
    max_bytes: int = MAX_DOM_BYTES,
    drop_flags: bool = False,
) -> dict[str, Any]:
    """Clean, collapse siblings, category-diversify, and hard-cap a raw DOM payload to <= max_bytes."""
    result, _nodes = _prune_with_metadata(raw, max_bytes=max_bytes, drop_flags=drop_flags)
    return result


def _resolve_viewport_dims(page: Any, viewport_kind: str) -> tuple[int, int]:
    if viewport_kind not in ("desktop", "mobile"):
        raise ValueError(f"viewport_kind must be 'desktop' or 'mobile', got {viewport_kind!r}")
    vp_size = getattr(page, "viewport_size", None) or {}
    default_w, default_h = (390, 844) if viewport_kind == "mobile" else (1440, 900)
    vp_w = int(vp_size.get("width", default_w)) or default_w
    vp_h = int(vp_size.get("height", default_h)) or default_h
    return vp_w, vp_h


def prune_dom_structured(
    page: Any,
    viewport_kind: str = "desktop",
    max_bytes: int = MAX_DOM_BYTES,
    drop_flags: bool = False,
) -> PrunedDOM:
    """Run DOM_EXTRACT_JS in Playwright and return structured PrunedDOM with node IDs,
    sibling groups, parent layout context, and <=max_bytes compact JSON.
    """
    vp_w, vp_h = _resolve_viewport_dims(page, viewport_kind)
    raw = page.evaluate(
        DOM_EXTRACT_JS,
        {
            "viewportKind": viewport_kind,
            "viewportWidth": vp_w,
            "viewportHeight": vp_h,
        },
    )
    payload, nodes = _prune_with_metadata(raw, max_bytes=max_bytes, drop_flags=drop_flags)
    compact = serialize_dom_context(payload)
    return PrunedDOM(
        viewport=dict(payload.get("vp", {})),
        meta=dict(payload.get("meta", {})),
        nodes=tuple(nodes),
        payload=payload,
        compact_json=compact,
        byte_length=len(compact.encode("utf-8")),
    )


def extract_pruned_dom(
    page: Any,
    viewport_kind: str = "desktop",
    max_bytes: int = MAX_DOM_BYTES,
    drop_flags: bool = False,
) -> tuple[dict[str, Any], str]:
    """Run DOM_EXTRACT_JS in a Playwright page and return (pruned_dict, compact_json)."""
    structured = prune_dom_structured(
        page,
        viewport_kind=viewport_kind,
        max_bytes=max_bytes,
        drop_flags=drop_flags,
    )
    return structured.payload, structured.compact_json


# Backward-compatible convenience alias.
prune_dom = extract_pruned_dom


def extract_grounding_facts(
    page: Any,
    viewport_kind: str = "desktop",
) -> PageGroundingFacts:
    """Extract exact browser telemetry counts, selectors, images, overlaps, and occlusions
    for strict hallucination filtering.
    """
    vp_w, vp_h = _resolve_viewport_dims(page, viewport_kind)
    raw = page.evaluate(
        GROUNDING_FACTS_JS,
        {
            "viewportKind": viewport_kind,
            "viewportWidth": vp_w,
            "viewportHeight": vp_h,
        },
    )
    return PageGroundingFacts.from_dict(raw)


__all__ = [
    "DOM_EXTRACT_JS",
    "FLAG_PRIORITY_ORDER",
    "GROUNDING_FACTS_JS",
    "MAX_DOM_BYTES",
    "MAX_TEXT_CHARS",
    "PageGroundingFacts",
    "PrunedDOM",
    "PrunedNode",
    "extract_grounding_facts",
    "extract_pruned_dom",
    "prune_dom",
    "prune_dom_payload",
    "prune_dom_structured",
    "serialize_dom_context",
]
