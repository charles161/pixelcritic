"""Live Playwright and unit tests for the <=2KB deterministic DOM pruner."""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import sync_playwright

from pixelcritic.dom_pruner import (
    DOM_EXTRACT_JS,
    MAX_DOM_BYTES,
    extract_pruned_dom,
    prune_dom_payload,
    serialize_dom_context,
)


NORMAL_LANDING_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    :root { --bg: #faf8f4; --ink: #111827; --accent: #0f766e; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: "Inter", sans-serif; background: var(--bg); color: var(--ink); }
    header { display: flex; justify-content: space-between; align-items: center; padding: 16px 32px; }
    nav { display: flex; gap: 20px; align-items: center; }
    .cta-btn { color: #9aa0a6; background: #faf8f4; padding: 10px 16px; text-decoration: none; font-weight: 600; font-size: 14px; }
    main { padding: 48px 32px; }
    h1 { font-size: 48px; margin: 0 0 16px; }
    .clipped-box { width: 80px; overflow: hidden; white-space: nowrap; font-size: 14px; }
  </style>
</head>
<body>
  <header>
    <a href="/" id="brand-logo">Atelier</a>
    <nav aria-label="Main">
      <a href="/work">Work</a>
      <a href="/pricing">Pricing</a>
      <a href="/start" class="cta-btn">Start free trial</a>
    </nav>
  </header>
  <main>
    <h1>Design systems built for clarity</h1>
    <p class="clipped-box">This intentionally long label overflows its 80px container cleanly</p>
    <button id="hero-primary" type="button">Launch Studio</button>
  </main>
</body>
</html>
"""


def _build_adversarial_500_node_html() -> str:
    items = []
    for i in range(520):
        # Mix overflowing, low-contrast, clipped, and normal nodes.
        if i % 25 == 0:
            cls = "card bad-contrast"
        elif i % 37 == 0:
            cls = "card wide-overflow"
        else:
            cls = "card"
        items.append(
            f'<div class="{cls}" data-idx="{i}">'
            f"<h3>Module Card Title Number {i} With Long Descriptive Subtitle Text</h3>"
            f'<button type="button" class="mini-btn">Action {i}</button>'
            f"</div>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    :root {{ --surface: #ffffff; --text: #111827; }}
    body {{ margin: 0; font-family: "Inter", "Plus Jakarta Sans", sans-serif; background: #ffffff; color: #111827; }}
    header {{ padding: 12px 24px; display: flex; gap: 16px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; padding: 12px; }}
    .card {{ padding: 8px; border: 1px solid #e5e7eb; }}
    .bad-contrast {{ color: #d1d5db; background: #ffffff; }}
    .wide-overflow {{ width: 1700px; }}
    .mini-btn {{ width: 24px; height: 24px; font-size: 11px; padding: 2px; }}
  </style>
</head>
<body>
  <header><h1>Adversarial Stress Benchmark Page</h1><nav><a href="#a">Alpha</a><a href="#b">Beta</a></nav></header>
  <main class="grid">{''.join(items)}</main>
</body>
</html>
"""


def test_prune_dom_payload_strips_defaults_sorts_and_enforces_budget() -> None:
    raw = {
        "vp": {"k": "desktop", "w": 1440, "h": 900, "sw": 1492, "sh": 1800, "ovx": 52},
        "meta": {"lang": "en", "h1": 1, "fonts": ["Inter"], "bg": "#faf8f4", "tokens": 5},
        "els": [
            {
                "s": "main > h1",
                "t": "h1",
                "b": [40, 120, 600, 180],
                "txt": "Headline",
                "st": {"fs": 48, "fw": 700, "lh": 1.1, "c": "#111827", "bg": "#faf8f4", "cr": 16.2, "ov": "visible", "zi": "auto"},
                "_tier": 2,
            },
            {
                "s": "header > nav > a.cta-btn",
                "t": "a",
                "b": [892, 18, 988, 56],
                "txt": "Start free trial",
                "st": {"fs": 14, "fw": 600, "lh": 1.2, "c": "#9aa0a6", "bg": "#faf8f4", "cr": 2.48, "ov": "hidden", "zi": 10},
                "f": ["low_cr", "clip_x"],
                "_tier": 1,
            },
        ],
    }

    pruned = prune_dom_payload(raw, max_bytes=MAX_DOM_BYTES, drop_flags=False)
    serialized = serialize_dom_context(pruned)
    assert len(serialized.encode("utf-8")) <= MAX_DOM_BYTES

    # Tier 1 anomaly element must come before Tier 2 landmark element.
    assert pruned["els"][0]["s"] == "header > nav > a.cta-btn"
    assert pruned["els"][0]["f"] == ["low_cr", "clip_x"]
    assert "_tier" not in pruned["els"][0]

    # Default style values ("visible", "auto") must be stripped.
    h1_style = pruned["els"][1]["st"]
    assert "ov" not in h1_style
    assert "zi" not in h1_style

    # Flag dropout omits "f" completely.
    dropped = prune_dom_payload(raw, max_bytes=MAX_DOM_BYTES, drop_flags=True)
    for el in dropped["els"]:
        assert "f" not in el


def test_prune_dom_payload_extreme_budget_trims_meta_fonts() -> None:
    raw = {
        "vp": {"k": "desktop", "w": 1440, "h": 900, "sw": 1440, "sh": 900, "ovx": 0},
        "meta": {
            "lang": "en",
            "h1": 1,
            "fonts": [f"VeryLongCustomFontFamilyNameNumber{i}" for i in range(12)],
            "bg": "#ffffff",
            "tokens": 12,
        },
        "els": [],
    }
    pruned = prune_dom_payload(raw, max_bytes=200)
    serialized = serialize_dom_context(pruned)
    assert len(serialized.encode("utf-8")) <= 200
    assert json.loads(serialized)["vp"]["w"] == 1440


@pytest.mark.parametrize("viewport_kind,size", [("desktop", (1440, 900)), ("mobile", (390, 844))])
def test_live_playwright_dom_pruner_normal_page(
    viewport_kind: str, size: tuple[int, int]
) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": size[0], "height": size[1]})
            page.set_content(NORMAL_LANDING_HTML, wait_until="domcontentloaded")

            pruned, serialized = extract_pruned_dom(page, viewport_kind=viewport_kind)
            assert isinstance(DOM_EXTRACT_JS, str)
            assert len(serialized.encode("utf-8")) <= MAX_DOM_BYTES

            assert pruned["vp"]["k"] == viewport_kind
            assert pruned["vp"]["w"] == size[0]
            assert pruned["vp"]["h"] == size[1]
            assert pruned["meta"]["lang"] == "en"
            assert pruned["meta"]["h1"] == 1
            assert pruned["meta"]["tokens"] >= 3
            assert len(pruned["els"]) >= 2

            # Verify every emitted selector resolves to EXACTLY 1 element in the live DOM!
            for el in pruned["els"]:
                count = page.evaluate("(sel) => document.querySelectorAll(sel).length", el["s"])
                assert count == 1, f"Selector {el['s']!r} matched {count} elements"
                x1, y1, x2, y2 = el["b"]
                assert 0 <= x1 < x2 <= 1000
                assert 0 <= y1 < y2 <= 1000

            # Low-contrast CTA and clipped text should be flagged.
            all_flags = {flag for el in pruned["els"] for flag in el.get("f", [])}
            assert "low_cr" in all_flags
            assert "clip_x" in all_flags

            # drop_flags=True completely removes anomaly hints while retaining elements.
            dropped, dropped_str = extract_pruned_dom(
                page, viewport_kind=viewport_kind, drop_flags=True
            )
            assert len(dropped_str.encode("utf-8")) <= MAX_DOM_BYTES
            assert len(dropped["els"]) >= 2
            assert all("f" not in el for el in dropped["els"])
        finally:
            browser.close()


def test_live_playwright_dom_pruner_adversarial_500_node_dom() -> None:
    html = _build_adversarial_500_node_html()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True)
            page.set_content(html, wait_until="domcontentloaded")

            pruned, serialized = extract_pruned_dom(page, viewport_kind="mobile")
            byte_len = len(serialized.encode("utf-8"))
            assert byte_len <= MAX_DOM_BYTES, f"Exceeded 2048B cap: {byte_len}B"
            assert pruned["vp"]["ovx"] > 0
            assert len(pruned["els"]) >= 1

            # Every kept selector must still uniquely resolve to 1 live DOM node.
            for el in pruned["els"]:
                count = page.evaluate("(sel) => document.querySelectorAll(sel).length", el["s"])
                assert count == 1, f"Selector {el['s']!r} matched {count} elements"

            # Verify mobile small_tap or ovx or low_cr anomalies were detected.
            all_flags = {flag for el in pruned["els"] for flag in el.get("f", [])}
            assert len(all_flags & {"ovx", "low_cr", "small_tap"}) >= 1
        finally:
            browser.close()


def test_live_playwright_dom_pruner_complex_anomalies_and_edge_selectors() -> None:
    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    body { margin: 0; font-family: "Inter", sans-serif; background: #ffffff; color: #111827; }
    nav { width: 120px; display: flex; flex-wrap: wrap; gap: 8px; padding: 12px 16px; }
    nav a { display: inline-block; padding: 6px 10px; }
    .overlap-a { position: absolute; top: 180px; left: 40px; width: 200px; height: 60px; background: #eee; }
    .overlap-b { position: absolute; top: 195px; left: 80px; width: 200px; height: 60px; background: #ddd; }
    .slop-card {
      position: absolute; top: 300px; left: 40px; width: 260px; padding: 16px 20px;
      border-radius: 12px; border-left: 6px solid #7c3aed;
      box-shadow: 0 0 32px rgba(139, 92, 246, 0.75);
    }
    .cut-cta { position: absolute; top: 882px; left: 40px; width: 180px; height: 48px; padding: 12px 20px; }
  </style>
</head>
<body>
  <nav>
    <a href="#1" id="dup-id">Overview</a>
    <a href="#2" id="dup-id">Features</a>
    <a href="#3" class="md:flex w-[120px]">Enterprise</a>
  </nav>
  <img src="data:image/png;base64,INVALID" alt="broken" style="position:absolute;top:120px;left:40px;width:120px;height:80px;" />
  <div class="overlap-a">Collision block A text</div>
  <div class="overlap-b">Collision block B text</div>
  <div class="slop-card">Neon slop card</div>
  <svg width="40" height="40" style="position:absolute;top:120px;left:220px;"><circle cx="20" cy="20" r="16" /></svg>
  <button type="button" class="cut-cta">Cut Primary CTA</button>
</body>
</html>
"""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.set_content(html, wait_until="domcontentloaded")

            pruned, serialized = extract_pruned_dom(page, viewport_kind="desktop")
            assert len(serialized.encode("utf-8")) <= MAX_DOM_BYTES

            for el in pruned["els"]:
                count = page.evaluate("(sel) => document.querySelectorAll(sel).length", el["s"])
                assert count == 1, f"Selector {el['s']!r} matched {count} elements"

            all_flags = {flag for el in pruned["els"] for flag in el.get("f", [])}
            assert {"nav_wrap", "broken_img", "overlap", "slop_glow", "cta_cut"}.issubset(all_flags)

            # Non-zero padding must be emitted in compact st.pad while zero padding is omitted.
            slop_nodes = [el for el in pruned["els"] if "slop_glow" in el.get("f", [])]
            assert len(slop_nodes) >= 1
            assert "pad" in slop_nodes[0]["st"]
            assert slop_nodes[0]["st"]["pad"] != "0px"
        finally:
            browser.close()
