"""Deterministic <=2KB DOM & computed-style pruner for PixelCritic."""

from __future__ import annotations

import json
from typing import Any

MAX_DOM_BYTES = 2048
MAX_TEXT_CHARS = 60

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

    // Guaranteed fallback: full nth-of-type chain from body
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
      (tag === "button" || role === "button" || /cta|primary|btn/i.test(cleanClasses(el).join(" "))) &&
      rect.top < vh &&
      rect.bottom > vh + 4
    ) {
      flags.push("cta_cut");
    }

    // Check Tier 2 landmark eligibility
    const clsStr = cleanClasses(el).join(" ");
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

  const tier1 = [];
  const tier2 = [];
  const seen = new Set();
  for (const rec of candidates) {
    if (seen.has(rec.el)) continue;
    seen.add(rec.el);
    if (rec.flags.length > 0) {
      tier1.push(rec);
    } else if (rec.isLandmark) {
      tier2.push(rec);
    }
  }

  const byPos = (a, b) => (a.rect.top - b.rect.top) || (a.rect.left - b.rect.left);
  tier1.sort(byPos);
  tier2.sort(byPos);

  const selected = [
    ...tier1.slice(0, 16).map((r) => ({ rec: r, tier: 1 })),
    ...tier2.slice(0, 12).map((r) => ({ rec: r, tier: 2 })),
  ];

  const els = selected.map(({ rec, tier }) => {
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

    const entry = {
      s: buildUniqueSelector(rec.el),
      t: rec.tag,
      b: [x1, y1, x2, y2],
      st: styleObj,
      _tier: tier,
    };
    if (rec.txt) entry.txt = rec.txt;
    if (rec.flags.length > 0) entry.f = rec.flags;
    return entry;
  });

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

    # 1. Trim fonts list progressively.
    fonts = list(base["meta"].get("fonts", []))
    while fonts and _byte_len(base) > max_bytes:
        fonts.pop()
        base["meta"]["fonts"] = fonts

    # 2. Trim optional meta fields in lowest-impact order if still over budget.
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


def prune_dom_payload(
    raw: dict[str, Any],
    max_bytes: int = MAX_DOM_BYTES,
    drop_flags: bool = False,
) -> dict[str, Any]:
    """Clean, sort, and hard-cap a raw DOM extraction payload to <= max_bytes UTF-8."""
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")

    vp = dict(raw.get("vp", {}))
    meta = dict(raw.get("meta", {}))
    if "fonts" in meta and isinstance(meta["fonts"], list):
        meta["fonts"] = [str(f) for f in meta["fonts"][:6]]

    result = _fit_base_header(vp, meta, max_bytes)

    ranked: list[tuple[tuple[int, int, int, str], dict[str, Any]]] = []
    for raw_el in raw.get("els", []):
        if not isinstance(raw_el, dict):
            continue
        selector = str(raw_el.get("s", "")).strip()
        if not selector:
            continue
        bbox = _normalize_bbox(raw_el.get("b"))
        raw_flags = raw_el.get("f")
        flags = [str(fl) for fl in raw_flags] if isinstance(raw_flags, list) and raw_flags else []

        tier_val = raw_el.get("_tier")
        if isinstance(tier_val, int) and tier_val in (1, 2):
            tier = tier_val
        else:
            tier = 1 if flags else 2

        entry: dict[str, Any] = {
            "s": selector,
            "t": str(raw_el.get("t", "div")).lower(),
            "b": bbox,
        }
        txt = raw_el.get("txt")
        if isinstance(txt, str) and txt.strip():
            entry["txt"] = txt.strip()[:MAX_TEXT_CHARS]

        raw_st = raw_el.get("st")
        if isinstance(raw_st, dict):
            cleaned_st = _clean_style(raw_st)
            if cleaned_st:
                entry["st"] = cleaned_st

        if not drop_flags and flags:
            entry["f"] = flags

        ranked.append(((tier, bbox[1], bbox[0], selector), entry))

    ranked.sort(key=lambda pair: pair[0])

    kept: list[dict[str, Any]] = []
    for _sort_key, entry in ranked:
        kept.append(entry)
        result["els"] = kept
        if _byte_len(result) > max_bytes:
            kept.pop()
            result["els"] = kept
            break

    assert _byte_len(result) <= max_bytes, (
        f"Pruned DOM payload exceeded max_bytes ({_byte_len(result)} > {max_bytes})"
    )
    return result


def extract_pruned_dom(
    page: Any,
    viewport_kind: str = "desktop",
    max_bytes: int = MAX_DOM_BYTES,
    drop_flags: bool = False,
) -> tuple[dict[str, Any], str]:
    """Run DOM_EXTRACT_JS in a Playwright page and return (pruned_dict, compact_json)."""
    if viewport_kind not in ("desktop", "mobile"):
        raise ValueError(f"viewport_kind must be 'desktop' or 'mobile', got {viewport_kind!r}")

    vp_size = getattr(page, "viewport_size", None) or {}
    default_w, default_h = (390, 844) if viewport_kind == "mobile" else (1440, 900)
    vp_w = int(vp_size.get("width", default_w)) or default_w
    vp_h = int(vp_size.get("height", default_h)) or default_h
    raw = page.evaluate(
        DOM_EXTRACT_JS,
        {
            "viewportKind": viewport_kind,
            "viewportWidth": vp_w,
            "viewportHeight": vp_h,
        },
    )
    pruned = prune_dom_payload(raw, max_bytes=max_bytes, drop_flags=drop_flags)
    return pruned, serialize_dom_context(pruned)


__all__ = [
    "DOM_EXTRACT_JS",
    "MAX_DOM_BYTES",
    "MAX_TEXT_CHARS",
    "extract_pruned_dom",
    "prune_dom_payload",
    "serialize_dom_context",
]
