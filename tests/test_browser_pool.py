# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

from __future__ import annotations

import io
import os
import re
import subprocess
import time
from typing import Any

import pytest
from PIL import Image

from pixelcritic.bench.templates import (
    HARD_NEGATIVE_FAMILIES,
    STANDARD_FAMILIES,
    TEMPLATE_FAMILIES,
    get_template,
    render_template,
)
from pixelcritic.oracle.browser_pool import (
    VIEWPORT_SPECS,
    BrowserPool,
    CaptureResult,
    load_html,
    resize_for_model,
)


def _child_pids(pid: int) -> set[int]:
    """Return all descendant process IDs of ``pid`` without spawning helper processes."""
    proc_root = "/proc"
    children_by_parent: dict[int, list[int]] = {}
    if os.path.isdir(proc_root):
        for entry in os.listdir(proc_root):
            if not entry.isdigit():
                continue
            stat_path = os.path.join(proc_root, entry, "stat")
            try:
                with open(stat_path, "r", encoding="utf-8") as f:
                    data = f.read()
                rparen = data.rfind(")")
                if rparen == -1:
                    continue
                fields = data[rparen + 2 :].split()
                ppid = int(fields[1])
                children_by_parent.setdefault(ppid, []).append(int(entry))
            except OSError:
                continue
    else:
        proc = subprocess.run(
            ["ps", "-eo", "pid=,ppid=,comm="],
            check=True,
            capture_output=True,
            text=True,
        )
        for line in proc.stdout.splitlines():
            parts = line.split(None, 2)
            if len(parts) < 3 or parts[2].strip() == "ps":
                continue
            c_pid, p_pid = int(parts[0]), int(parts[1])
            children_by_parent.setdefault(p_pid, []).append(c_pid)

    descendants: set[int] = set()
    stack = [pid]
    while stack:
        cur = stack.pop()
        for child in children_by_parent.get(cur, []):
            if child not in descendants:
                descendants.add(child)
                stack.append(child)
    return descendants


def test_viewport_specs_and_resize_helper() -> None:
    assert VIEWPORT_SPECS["desktop"] == {
        "width": 1440,
        "height": 900,
        "model_width": 896,
        "model_height": 560,
        "is_mobile": False,
        "has_touch": False,
    }
    assert VIEWPORT_SPECS["mobile"] == {
        "width": 390,
        "height": 844,
        "model_width": 392,
        "model_height": 840,
        "is_mobile": True,
        "has_touch": True,
    }

    src = Image.new("RGB", (1440, 900), (24, 36, 48))
    buf = io.BytesIO()
    src.save(buf, format="PNG")

    desk_jpg = resize_for_model(buf.getvalue(), "desktop")
    desk_img = Image.open(io.BytesIO(desk_jpg))
    assert desk_img.format == "JPEG"
    assert desk_img.size == (896, 560)

    mob_src = Image.new("RGB", (390, 844), (24, 36, 48))
    mbuf = io.BytesIO()
    mob_src.save(mbuf, format="PNG")
    mob_jpg = resize_for_model(mbuf.getvalue(), "mobile")
    mob_img = Image.open(io.BytesIO(mob_jpg))
    assert mob_img.format == "JPEG"
    assert mob_img.size == (392, 840)

    with pytest.raises(ValueError):
        resize_for_model(buf.getvalue(), "tablet")


def test_browser_pool_parallel_offline_and_clean_shutdown() -> None:
    baseline_children = _child_pids(os.getpid())

    data_svg = (
        "data:image/svg+xml;base64,"
        "PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxMjAiIGhlaWdodD0iODAi"
        "PjxyZWN0IHdpZHRoPSIxMjAiIGhlaWdodD0iODAiIGZpbGw9IiMxODE4MWIiLz48L3N2Zz4="
    )

    def _make_html(idx: int) -> str:
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Offline Parallel {idx}</title>
  <link rel="stylesheet" href="https://example.invalid/blocked-{idx}.css">
  <script src="https://example.invalid/hang-{idx}.js"></script>
  <style>
    body {{ margin: 0; font-family: system-ui, sans-serif; background: #faf8f4; color: #18181b; padding: 32px; }}
  </style>
</head>
<body>
  <h1 id="title">Parallel Page {idx}</h1>
  <img id="local-img" src="{data_svg}" width="120" height="80" alt="local">
</body>
</html>"""

    with BrowserPool(num_workers=4, timeout_ms=5000, jpeg_quality=82) as pool:
        # 1. Parallel 8-page render across 4 workers with offline route blocking.
        t0 = time.perf_counter()
        tasks = [
            (
                "desktop" if i % 2 == 0 else "mobile",
                (lambda idx: lambda page: _render_and_check(pool, page, _make_html(idx), "desktop" if idx % 2 == 0 else "mobile"))(i),
            )
            for i in range(8)
        ]
        results = pool.map_tasks(tasks)
        elapsed_s = time.perf_counter() - t0

        assert len(results) == 8
        # All 8 pages must finish fast without hanging on https://example.invalid.
        assert elapsed_s < 10.0, f"Offline route guard stalled: took {elapsed_s:.2f}s"

        for idx, (cap, title, img_w) in enumerate(results):
            assert isinstance(cap, CaptureResult)
            assert title == f"Parallel Page {idx}"
            assert img_w == 120
            img = Image.open(io.BytesIO(cap.model_jpeg_bytes))
            assert img.format == "JPEG"
            if idx % 2 == 0:
                assert cap.viewport == "desktop"
                assert (cap.width, cap.height) == (1440, 900)
                assert (cap.model_width, cap.model_height) == (896, 560)
                assert img.size == (896, 560)
                assert cap.full_png_bytes is None
            else:
                assert cap.viewport == "mobile"
                assert (cap.width, cap.height) == (390, 844)
                assert (cap.model_width, cap.model_height) == (392, 840)
                assert img.size == (392, 840)
                assert cap.full_png_bytes is None

        # 2. capture_full_png=True populates exact native-resolution PNGs.
        desk_full = pool.render_html(_make_html(100), viewport="desktop", capture_full_png=True)
        assert desk_full.full_png_bytes is not None
        assert Image.open(io.BytesIO(desk_full.full_png_bytes)).size == (1440, 900)
        assert Image.open(io.BytesIO(desk_full.model_jpeg_bytes)).size == (896, 560)

        mob_full = pool.render_html(_make_html(101), viewport="mobile", capture_full_png=True)
        assert mob_full.full_png_bytes is not None
        assert Image.open(io.BytesIO(mob_full.full_png_bytes)).size == (390, 844)
        assert Image.open(io.BytesIO(mob_full.model_jpeg_bytes)).size == (392, 840)

        # 3. Context isolation across sequential page loads (no leaked scroll or styles).
        pool.run(
            lambda p: (
                load_html(p, "<!doctype html><html><body style='height:3000px'>Tall</body></html>"),
                p.evaluate("() => { window.scrollTo(0, 900); document.documentElement.dataset.leaked = 'yes'; }"),
            ),
            viewport="desktop",
        )
        leak_check = pool.run(
            lambda p: (
                load_html(p, "<!doctype html><html><body>Clean</body></html>"),
                p.evaluate("() => ({ sy: window.scrollY, leaked: document.documentElement.dataset.leaked || null })"),
            )[1],
            viewport="desktop",
        )
        assert leak_check == {"sy": 0, "leaked": None}

        # 4. Auto-respawn when a worker page or entire browser closes unexpectedly.
        pool.run(lambda p: p.close(), viewport="desktop")
        recovered = pool.render_html(_make_html(202), viewport="desktop")
        assert Image.open(io.BytesIO(recovered.model_jpeg_bytes)).size == (896, 560)

        pool.run(lambda p: p.context.browser.close(), viewport="mobile")
        t_rec = time.perf_counter()
        recovered_mob = pool.render_html(_make_html(203), viewport="mobile")
        assert Image.open(io.BytesIO(recovered_mob.model_jpeg_bytes)).size == (392, 840)
        # Offline route guard must remain active after full browser respawn.
        assert time.perf_counter() - t_rec < 5.0

    # After context exit, pool must reject new tasks and leave zero dangling child processes.
    with pytest.raises(RuntimeError):
        pool.render_html("<html><body>after close</body></html>")

    # Give OS a short moment to reap terminated Chromium processes.
    deadline = time.perf_counter() + 3.0
    remaining = _child_pids(os.getpid()) - baseline_children
    while remaining and time.perf_counter() < deadline:
        time.sleep(0.05)
        remaining = _child_pids(os.getpid()) - baseline_children
    assert not remaining, f"Dangling child processes after BrowserPool.close(): {remaining}"


def _render_and_check(
    pool: BrowserPool,
    page: Any,
    html: str,
    viewport: str,
) -> tuple[CaptureResult, str, int]:
    pool.load_html(page, html, wait_ms=20)
    title = page.locator("#title").inner_text()
    img_w = int(page.evaluate("() => document.getElementById('local-img').naturalWidth"))
    cap = pool.capture_viewport(page, viewport=viewport, capture_full_png=False)
    return cap, title, img_w


def test_template_registry_and_determinism() -> None:
    assert len(TEMPLATE_FAMILIES) == 24
    assert len(STANDARD_FAMILIES) == 18
    assert len(HARD_NEGATIVE_FAMILIES) == 6

    ids = [t.family_id for t in TEMPLATE_FAMILIES]
    assert len(set(ids)) == 24

    expected_ids = {
        "synth_saas_pricing",
        "synth_ecom_pdp",
        "synth_fintech_ledger",
        "synth_dev_docs",
        "synth_mobile_consumer",
        "synth_analytics_dash",
        "synth_settings_forms",
        "synth_hardware_showcase",
        "synth_hospitality_booking",
        "synth_community_forum",
        "synth_clinical_portal",
        "synth_climate_telemetry",
        "synth_logistics_fleet",
        "synth_editorial_newsletter",
        "synth_education_course",
        "synth_architecture_studio",
        "synth_bakery_preorder",
        "synth_podcast_studio",
        "synth_hardneg_dark_terminal",
        "synth_hardneg_dense_fin_grid",
        "synth_hardneg_editorial_serif",
        "synth_hardneg_vivid_luxury",
        "synth_hardneg_code_diff",
        "synth_hardneg_compact_mobile_finance",
    }
    assert set(ids) == expected_ids

    # Deterministic rendering, 10 distinct variants, and strict offline/privacy hygiene.
    external_url_re = re.compile(r"https?://", re.IGNORECASE)
    for fam in TEMPLATE_FAMILIES:
        assert get_template(fam.family_id) is fam
        h0_a = fam.render_html(seed_variant=0)
        h0_b = render_template(fam.family_id, seed_variant=0)
        assert h0_a == h0_b
        variants = {fam.render_html(seed_variant=v) for v in range(10)}
        assert len(variants) == 10, f"{fam.family_id} produced only {len(variants)}/10 distinct variants"
        # Allow SVG xmlns URI only; zero external asset/network URLs.
        stripped = h0_a.replace("http://www.w3.org/2000/svg", "")
        assert not external_url_re.search(stripped), f"External URL found in {fam.family_id}"
        assert "/home/" not in h0_a
        assert "&amp;amp;" not in h0_a, f"Double-escaped HTML entity in {fam.family_id}"
        assert "data:image/svg+xml;base64," in h0_a
        assert 'data-primary-cta="true"' in h0_a


_TEMPLATE_AUDIT_JS = r"""
() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const docEl = document.documentElement;
  const overflowX = docEl.scrollWidth - vw;

  function parseRgba(str) {
    if (!str) return null;
    const m = str.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/);
    if (!m) return null;
    return [parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]), m[4] === undefined ? 1 : parseFloat(m[4])];
  }
  function blend(fg, bg) {
    const a = fg[3];
    return [
      fg[0] * a + bg[0] * (1 - a),
      fg[1] * a + bg[1] * (1 - a),
      fg[2] * a + bg[2] * (1 - a),
      1,
    ];
  }
  function effectiveBg(el) {
    const chain = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const c = parseRgba(getComputedStyle(cur).backgroundColor);
      if (c && c[3] > 0) chain.push(c);
      cur = cur.parentElement;
    }
    let acc = [255, 255, 255, 1];
    for (let i = chain.length - 1; i >= 0; i--) {
      acc = blend(chain[i], acc);
    }
    return acc;
  }
  function relLum(rgb) {
    const lin = rgb.slice(0, 3).map(v => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
  }
  function contrast(el) {
    const fgRaw = parseRgba(getComputedStyle(el).color);
    if (!fgRaw) return 21;
    const bg = effectiveBg(el);
    const fg = blend(fgRaw, bg);
    const l1 = relLum(fg), l2 = relLum(bg);
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  }
  function isVisible(el) {
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) < 0.05) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  }

  // Primary CTA fold + occlusion check
  const cta = document.querySelector('[data-primary-cta="true"]');
  let ctaInfo = null;
  if (cta) {
    const r = cta.getBoundingClientRect();
    const cx = Math.max(0, Math.min(vw - 1, r.left + r.width / 2));
    const cy = Math.max(0, Math.min(vh - 1, r.top + r.height / 2));
    const hit = document.elementFromPoint(cx, cy);
    const hitOk = !!hit && (hit === cta || cta.contains(hit) || hit.contains(cta));
    ctaInfo = {
      top: r.top,
      bottom: r.bottom,
      width: r.width,
      height: r.height,
      hitOk,
      contrast: Number(contrast(cta).toFixed(2)),
    };
  }

  // Nav single-row check
  const nav = document.querySelector('header nav');
  let navInfo = null;
  if (nav) {
    const nr = nav.getBoundingClientRect();
    const links = Array.from(nav.querySelectorAll('a, button')).filter(isVisible);
    const ys = links.map(a => a.getBoundingClientRect().top);
    const ySpread = ys.length > 1 ? Math.max(...ys) - Math.min(...ys) : 0;
    const maxLines = links.reduce((acc, a) => {
      const r = a.getBoundingClientRect();
      return Math.max(acc, r.height);
    }, 0);
    navInfo = { height: nr.height, ySpread, linkCount: links.length, maxLinkHeight: maxLines };
  }

  // H1 & body p typography
  const h1s = Array.from(document.querySelectorAll('h1'));
  const h1 = h1s[0];
  const h1Fs = h1 ? parseFloat(getComputedStyle(h1).fontSize) : 0;
  const h1Cr = h1 ? contrast(h1) : 0;

  const mainPs = Array.from(document.querySelectorAll('main p')).filter(isVisible);
  const pFs = mainPs.length ? Math.min(...mainPs.map(el => parseFloat(getComputedStyle(el).fontSize))) : 0;
  const pLh = mainPs.length
    ? Math.min(...mainPs.map(el => {
        const st = getComputedStyle(el);
        return parseFloat(st.lineHeight) / parseFloat(st.fontSize);
      }))
    : 0;
  const pCr = mainPs.length ? Math.min(...mainPs.map(el => contrast(el))) : 0;

  // Card grid
  const grid = document.querySelector('.pc-grid');
  const cards = Array.from(document.querySelectorAll('.pc-grid > .pc-card'));
  const gridStyle = grid ? getComputedStyle(grid) : null;
  const gridGap = gridStyle ? parseFloat(gridStyle.rowGap || gridStyle.gap || '0') : 0;
  const minCardPad = cards.reduce((m, c) => {
    const cs = getComputedStyle(c);
    const pad = Math.min(
      parseFloat(cs.paddingTop),
      parseFloat(cs.paddingRight),
      parseFloat(cs.paddingBottom),
      parseFloat(cs.paddingLeft)
    );
    return Math.min(m, pad);
  }, 999);

  // Images
  const imgs = Array.from(document.querySelectorAll('img')).map(im => {
    const r = im.getBoundingClientRect();
    const natRatio = im.naturalHeight > 0 ? im.naturalWidth / im.naturalHeight : 0;
    const renRatio = r.height > 0 ? r.width / r.height : 0;
    const distortion = natRatio > 0 ? Math.abs(natRatio / renRatio - 1) : 1;
    return { complete: im.complete, naturalWidth: im.naturalWidth, distortion: Number(distortion.toFixed(3)) };
  });

  // Mobile touch targets (all visible interactive controls)
  const smallTargets = [];
  if (vw <= 420) {
    const controls = Array.from(document.querySelectorAll('button, a, input, select, [role="button"], [role="tab"]')).filter(isVisible);
    for (const el of controls) {
      const r = el.getBoundingClientRect();
      if (r.width < 43.5 || r.height < 43.5) {
        smallTargets.push({
          tag: el.tagName.toLowerCase(),
          text: (el.textContent || '').trim().slice(0, 24),
          w: Number(r.width.toFixed(1)),
          h: Number(r.height.toFixed(1)),
        });
      }
    }
  }

  // Bottom bar clearance check (if fixed bottom nav exists)
  const bottomNav = document.querySelector('.pc-bottom-nav');
  let bottomClearance = null;
  if (bottomNav) {
    const main = document.querySelector('main');
    const padB = main ? parseFloat(getComputedStyle(main).paddingBottom) : 0;
    const tabItems = Array.from(bottomNav.querySelectorAll('a, button')).filter(isVisible);
    const minTabDim = tabItems.reduce((m, t) => {
      const r = t.getBoundingClientRect();
      return Math.min(m, r.width, r.height);
    }, 999);
    bottomClearance = { padB, minTabDim };
  }

  // Contrast audit across all primary readable elements
  const lowContrast = [];
  const textEls = Array.from(document.querySelectorAll('h1, h2, h3, p, a, button, th, td, label, li')).filter(isVisible);
  for (const el of textEls) {
    const txt = (el.textContent || '').trim();
    if (!txt) continue;
    const cr = contrast(el);
    if (cr < 4.95) {
      lowContrast.push({
        tag: el.tagName.toLowerCase(),
        text: txt.slice(0, 24),
        cr: Number(cr.toFixed(2)),
      });
    }
  }

  const rawEntities = /&(amp|lt|gt|quot);/.test(document.body.innerText || '');

  return {
    vw,
    vh,
    overflowX,
    rawEntities,
    hasHeader: !!document.querySelector('header'),
    hasNav: !!nav,
    hasMain: !!document.querySelector('main'),
    hasFooter: !!document.querySelector('footer.pc-footer'),
    h1Count: h1s.length,
    h1Fs,
    h1Cr: Number(h1Cr.toFixed(2)),
    pFs,
    pLh: Number(pLh.toFixed(2)),
    pCr: Number(pCr.toFixed(2)),
    ctaInfo,
    navInfo,
    cardCount: cards.length,
    gridGap,
    minCardPad,
    imgs,
    smallTargets,
    bottomClearance,
    lowContrast,
  };
}
"""


def test_all_24_templates_render_cleanly_desktop_and_mobile() -> None:
    """Every one of the 24 templates must pass layout, fold, contrast, and mobile touch checks."""
    with BrowserPool(num_workers=4, timeout_ms=5000) as pool:
        tasks: list[tuple[str, Any]] = []
        meta: list[tuple[str, str]] = []
        for fam in TEMPLATE_FAMILIES:
            html = fam.render_html(seed_variant=0)
            for vp in ("desktop", "mobile"):
                meta.append((fam.family_id, vp))
                tasks.append(
                    (
                        vp,
                        (lambda h: lambda page: _audit_template(pool, page, h))(html),
                    )
                )

        t0 = time.perf_counter()
        audits = pool.map_tasks(tasks)
        elapsed_s = time.perf_counter() - t0
        # 48 template renders across 4 workers should complete rapidly.
        assert elapsed_s < 25.0, f"48 template audits took too long: {elapsed_s:.2f}s"

    failures: list[str] = []
    for (fid, vp), m in zip(meta, audits):
        prefix = f"[{fid}@{vp}]"
        if m["overflowX"] > 0:
            failures.append(f"{prefix} horizontal overflow: {m['overflowX']}px")
        if m["rawEntities"]:
            failures.append(f"{prefix} visible double-escaped HTML entity in body text")
        if not (m["hasHeader"] and m["hasNav"] and m["hasMain"] and m["hasFooter"]):
            failures.append(f"{prefix} missing semantic landmarks: {m}")
        if m["h1Count"] != 1:
            failures.append(f"{prefix} expected exactly 1 h1, got {m['h1Count']}")
        min_h1 = 32.0 if vp == "desktop" else 28.0
        if m["h1Fs"] < min_h1:
            failures.append(f"{prefix} h1 font-size {m['h1Fs']} < {min_h1}")
        if m["pFs"] < 15.0 or m["pLh"] < 1.48:
            failures.append(f"{prefix} body p typography too cramped: fs={m['pFs']}, lh={m['pLh']}")
        cta = m["ctaInfo"]
        if not cta:
            failures.append(f"{prefix} missing [data-primary-cta='true']")
        else:
            if cta["top"] < 0 or cta["bottom"] > m["vh"] - 24:
                failures.append(
                    f"{prefix} primary CTA outside fold: top={cta['top']:.1f}, bottom={cta['bottom']:.1f}, vh={m['vh']}"
                )
            if not cta["hitOk"]:
                failures.append(f"{prefix} primary CTA occluded at center")
            if cta["contrast"] < 5.0:
                failures.append(f"{prefix} primary CTA contrast {cta['contrast']} < 5.0")
        nav = m["navInfo"]
        if not nav or nav["ySpread"] > 6.0 or nav["height"] > 96.0:
            failures.append(f"{prefix} nav wrap/height issue: {nav}")
        if m["cardCount"] < 3:
            failures.append(f"{prefix} expected >= 3 .pc-card items, got {m['cardCount']}")
        if m["minCardPad"] < 20.0:
            failures.append(f"{prefix} card padding {m['minCardPad']} < 20px")
        if m["gridGap"] < 18.0:
            failures.append(f"{prefix} .pc-grid gap {m['gridGap']} < 18px")
        if not m["imgs"] or any(not im["complete"] or im["naturalWidth"] <= 0 or im["distortion"] > 0.15 for im in m["imgs"]):
            failures.append(f"{prefix} broken/distorted inline SVG img: {m['imgs']}")
        if vp == "mobile" and m["smallTargets"]:
            failures.append(f"{prefix} mobile targets < 44px: {m['smallTargets'][:4]}")
        if m["bottomClearance"] is not None:
            bc = m["bottomClearance"]
            if bc["padB"] < 88.0 or bc["minTabDim"] < 47.5:
                failures.append(f"{prefix} bottom tab bar clearance/size failure: {bc}")
        if m["lowContrast"]:
            failures.append(f"{prefix} low contrast elements (<5.0:1): {m['lowContrast'][:4]}")

    assert not failures, "Template quality gate failures:\n" + "\n".join(failures)


def _audit_template(pool: BrowserPool, page: Any, html: str) -> dict[str, Any]:
    pool.load_html(page, html, wait_ms=25)
    return page.evaluate(_TEMPLATE_AUDIT_JS)
