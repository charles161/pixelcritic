# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Offline-ready, high-craft multi-domain HTML UI template library (24 families).

Provides 18 standard clean craft families and 6 hard clean negative families
engineered for PixelCritic-Bench and controlled fault-injection generation.
All templates render deterministically offline using system font stacks and
inline base64 SVG artwork with zero external network URLs.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from html import escape
from typing import Callable


@dataclass(frozen=True)
class TemplateFamily:
    """Metadata and deterministic HTML renderer for one UI template family."""

    family_id: str
    domain: str
    is_hard_negative: bool
    palette_mode: str
    archetype: str
    title: str
    description: str
    render_fn: Callable[[int], str] = field(repr=False)

    def render_html(self, seed_variant: int = 0) -> str:
        """Render deterministic standalone HTML for ``seed_variant`` (0..9)."""
        return self.render_fn(abs(int(seed_variant)) % 10)


@dataclass(frozen=True)
class _Palette:
    bg: str
    surface: str
    surface_alt: str
    ink: str
    muted: str
    accent: str
    accent_ink: str
    border: str
    radius: str = "12px"
    font_display: str = "Georgia, 'Liberation Serif', 'Times New Roman', serif"
    font_body: str = "-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif"
    font_mono: str = "ui-monospace, 'Liberation Mono', 'DejaVu Sans Mono', monospace"


def _svg_data_uri(svg_markup: str) -> str:
    encoded = base64.b64encode(svg_markup.strip().encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _make_svg(
    kind: str,
    pal: _Palette,
    v: int,
    width: int = 640,
    height: int = 400,
) -> str:
    """Generate harmonious inline base64 SVG artwork matched to the template surface."""
    vb_h = 240 if kind == "sparkline" else 400
    height = vb_h
    bg = pal.surface_alt
    fg = pal.ink
    muted = pal.muted
    acc = pal.accent
    border = pal.border
    shift = (v % 5) * 8

    if kind == "saas_canvas":
        bars = [130 + (v * 11) % 60, 190 - (v * 9) % 50, 165 + (v * 7) % 45, 220 - (v * 13) % 40]
        rects = "".join(
            f'<rect x="{96 + i * 115}" y="{300 - h}" width="72" height="{h}" rx="8" '
            f'fill="{acc if i == 3 else fg}" opacity="{0.92 if i == 3 else 0.16 + i * 0.08:.2f}"/>'
            for i, h in enumerate(bars)
        )
        body = (
            f'<rect x="36" y="34" width="568" height="332" rx="16" fill="{pal.surface}" stroke="{border}" stroke-width="2"/>'
            f'<line x1="72" y1="300" x2="568" y2="300" stroke="{border}" stroke-width="2"/>'
            f'<rect x="72" y="64" width="160" height="14" rx="7" fill="{fg}" opacity="0.75"/>'
            f'<rect x="468" y="60" width="96" height="24" rx="12" fill="{acc}" opacity="0.22"/>'
            f"{rects}"
        )
    elif kind == "ceramic_vessel":
        cx = 320 + (v % 3 - 1) * 8
        body = (
            f'<ellipse cx="{cx}" cy="334" rx="126" ry="22" fill="{fg}" opacity="0.12"/>'
            f'<path d="M {cx-54} 118 C {cx-58} 166, {cx-112} 214, {cx-98} 292 '
            f'C {cx-88} 326, {cx+88} 326, {cx+98} 292 '
            f'C {cx+112} 214, {cx+58} 166, {cx+54} 118 Z" '
            f'fill="{pal.surface}" stroke="{fg}" stroke-width="2.5"/>'
            f'<ellipse cx="{cx}" cy="118" rx="54" ry="14" fill="{bg}" stroke="{fg}" stroke-width="2.5"/>'
            f'<path d="M {cx+56} 152 C {cx+116} 150, {cx+118} 226, {cx+84} 248" '
            f'fill="none" stroke="{acc}" stroke-width="10" stroke-linecap="round"/>'
            f'<line x1="{cx-68}" y1="242" x2="{cx+68}" y2="242" stroke="{acc}" stroke-width="3" opacity="0.65"/>'
        )
    elif kind == "bar_chart":
        heights = [90 + ((v * 17 + i * 29) % 150) for i in range(7)]
        bars = "".join(
            f'<rect x="{78 + i * 74}" y="{318 - h}" width="44" height="{h}" rx="6" '
            f'fill="{acc if i == 5 else fg}" opacity="{0.95 if i == 5 else 0.25 + (i % 3) * 0.12:.2f}"/>'
            for i, h in enumerate(heights)
        )
        grid = "".join(
            f'<line x1="60" y1="{y}" x2="584" y2="{y}" stroke="{border}" stroke-width="1.5"/>'
            for y in (98, 152, 206, 260, 318)
        )
        body = (
            f'<rect x="24" y="24" width="592" height="352" rx="14" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f"{grid}{bars}"
        )
    elif kind == "acoustic_device":
        body = (
            f'<ellipse cx="320" cy="336" rx="190" ry="20" fill="{fg}" opacity="0.14"/>'
            f'<rect x="132" y="74" width="376" height="248" rx="34" fill="{pal.surface}" stroke="{fg}" stroke-width="3"/>'
            f'<circle cx="242" cy="198" r="78" fill="{bg}" stroke="{fg}" stroke-width="2.5"/>'
            f'<circle cx="242" cy="198" r="44" fill="{fg}" opacity="0.86"/>'
            f'<circle cx="242" cy="198" r="14" fill="{acc}"/>'
            f'<circle cx="418" cy="156" r="34" fill="{bg}" stroke="{fg}" stroke-width="2.5"/>'
            f'<circle cx="418" cy="156" r="10" fill="{acc}"/>'
            f'<rect x="380" y="222" width="76" height="54" rx="10" fill="{bg}" stroke="{border}" stroke-width="2"/>'
            f'<line x1="396" y1="249" x2="{418 + shift // 2}" y2="249" stroke="{acc}" stroke-width="5" stroke-linecap="round"/>'
        )
    elif kind == "coastal_pavilion":
        body = (
            f'<rect x="0" y="0" width="640" height="248" fill="{bg}"/>'
            f'<circle cx="{486 - shift}" cy="96" r="36" fill="{acc}" opacity="0.28"/>'
            f'<rect x="0" y="248" width="640" height="152" fill="{fg}" opacity="0.12"/>'
            f'<rect x="108" y="156" width="320" height="16" fill="{fg}"/>'
            f'<rect x="136" y="172" width="264" height="76" fill="{pal.surface}" stroke="{fg}" stroke-width="2.5"/>'
            f'<line x1="212" y1="172" x2="212" y2="248" stroke="{fg}" stroke-width="2"/>'
            f'<line x1="296" y1="172" x2="296" y2="248" stroke="{fg}" stroke-width="2"/>'
            f'<rect x="328" y="192" width="46" height="56" fill="{acc}" opacity="0.72"/>'
            f'<line x1="60" y1="292" x2="580" y2="292" stroke="{fg}" stroke-width="2" opacity="0.35"/>'
            f'<line x1="120" y1="330" x2="520" y2="330" stroke="{fg}" stroke-width="1.5" opacity="0.25"/>'
        )
    elif kind == "line_telemetry":
        pts1 = [(64 + i * 84, 290 - ((v * 23 + i * 41) % 165)) for i in range(7)]
        pts2 = [(64 + i * 84, 305 - ((v * 13 + i * 27 + 45) % 130)) for i in range(7)]
        p1 = " ".join(f"{x},{y}" for x, y in pts1)
        p2 = " ".join(f"{x},{y}" for x, y in pts2)
        dots = "".join(
            f'<circle cx="{x}" cy="{y}" r="5" fill="{pal.surface}" stroke="{acc}" stroke-width="3"/>'
            for x, y in pts1
        )
        grid = "".join(
            f'<line x1="56" y1="{y}" x2="584" y2="{y}" stroke="{border}" stroke-width="1.5"/>'
            for y in (92, 162, 232, 302)
        )
        body = (
            f'<rect x="24" y="24" width="592" height="352" rx="14" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f"{grid}"
            f'<polyline points="{p2}" fill="none" stroke="{muted}" stroke-width="2.5" stroke-dasharray="6 6"/>'
            f'<polyline points="{p1}" fill="none" stroke="{acc}" stroke-width="3.5" stroke-linejoin="round"/>'
            f"{dots}"
        )
    elif kind == "arch_elevation":
        body = (
            f'<rect x="24" y="24" width="592" height="352" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f'<line x1="64" y1="322" x2="576" y2="322" stroke="{fg}" stroke-width="3"/>'
            f'<rect x="108" y="114" width="168" height="208" fill="none" stroke="{fg}" stroke-width="2.5"/>'
            f'<rect x="276" y="168" width="236" height="154" fill="{bg}" stroke="{fg}" stroke-width="2.5"/>'
            f'<line x1="108" y1="184" x2="276" y2="184" stroke="{fg}" stroke-width="1.5"/>'
            f'<line x1="192" y1="114" x2="192" y2="322" stroke="{fg}" stroke-width="1.5"/>'
            f'<rect x="{316 + shift // 2}" y="204" width="64" height="118" fill="{acc}" opacity="0.82"/>'
            f'<rect x="408" y="204" width="68" height="58" fill="{pal.surface}" stroke="{fg}" stroke-width="2"/>'
            f'<line x1="108" y1="84" x2="512" y2="84" stroke="{muted}" stroke-width="1.5" stroke-dasharray="4 4"/>'
        )
    elif kind == "waveform":
        bars = []
        for i in range(34):
            amp = 28 + ((i * 37 + v * 19) % 130)
            x = 56 + i * 16
            y = 200 - amp // 2
            fill = acc if i < 16 + (v % 5) else muted
            op = "0.95" if i < 16 + (v % 5) else "0.42"
            bars.append(
                f'<rect x="{x}" y="{y}" width="9" height="{amp}" rx="4.5" fill="{fill}" opacity="{op}"/>'
            )
        cursor_x = 56 + (16 + (v % 5)) * 16 - 3
        body = (
            f'<rect x="24" y="28" width="592" height="344" rx="16" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f'{"".join(bars)}'
            f'<line x1="{cursor_x}" y1="68" x2="{cursor_x}" y2="332" stroke="{fg}" stroke-width="2.5"/>'
        )
    elif kind == "sparkline":
        pts = [(40 + i * 70, 210 - ((i * 21 + v * 17 + (i % 2) * 28) % 135)) for i in range(9)]
        line_pts = " ".join(f"{x},{y}" for x, y in pts)
        area_pts = f"40,224 {line_pts} 600,224"
        lx, ly = pts[-1]
        body = (
            f'<rect x="12" y="12" width="616" height="216" rx="14" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f'<polygon points="{area_pts}" fill="{acc}" opacity="0.16"/>'
            f'<polyline points="{line_pts}" fill="none" stroke="{acc}" stroke-width="3.5" stroke-linejoin="round"/>'
            f'<circle cx="{lx}" cy="{ly}" r="6" fill="{acc}"/>'
        )
    elif kind == "terminal_hist":
        bars = "".join(
            f'<rect x="{64 + i * 44}" y="{310 - (48 + ((i * 31 + v * 19) % 180))}" '
            f'width="28" height="{48 + ((i * 31 + v * 19) % 180)}" rx="3" '
            f'fill="{acc if i % 4 == 0 else fg}" opacity="{0.92 if i % 4 == 0 else 0.32}"/>'
            for i in range(12)
        )
        body = (
            f'<rect x="20" y="20" width="600" height="360" rx="12" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f'<line x1="48" y1="312" x2="592" y2="312" stroke="{border}" stroke-width="1.5"/>'
            f"{bars}"
            f'<rect x="48" y="48" width="128" height="12" rx="4" fill="{acc}"/>'
            f'<rect x="192" y="48" width="96" height="12" rx="4" fill="{muted}" opacity="0.5"/>'
        )
    elif kind == "sourdough":
        arc_shift = (v % 5) * 4
        body = (
            f'<ellipse cx="320" cy="316" rx="188" ry="30" fill="{fg}" opacity="0.12"/>'
            f'<path d="M 142 292 C 142 156, 224 108, 320 108 C 416 108, 498 156, 498 292 Z" '
            f'fill="{acc}" opacity="0.88" stroke="{fg}" stroke-width="2.5"/>'
            f'<path d="M 226 {164 + arc_shift} Q 320 {138 + arc_shift} 414 {172 + arc_shift}" '
            f'fill="none" stroke="{pal.surface}" stroke-width="7" stroke-linecap="round"/>'
            f'<path d="M 248 {210 + arc_shift} Q 320 {190 + arc_shift} 392 {216 + arc_shift}" '
            f'fill="none" stroke="{pal.surface}" stroke-width="5" stroke-linecap="round" opacity="0.85"/>'
            f'<line x1="112" y1="292" x2="528" y2="292" stroke="{fg}" stroke-width="2.5"/>'
        )
    elif kind == "luxury_arch":
        body = (
            f'<rect x="32" y="28" width="576" height="344" rx="16" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f'<path d="M 220 332 L 220 184 A 100 100 0 0 1 420 184 L 420 332 Z" '
            f'fill="{bg}" stroke="{acc}" stroke-width="2.5"/>'
            f'<circle cx="320" cy="184" r="{44 + (v % 3) * 4}" fill="{acc}" opacity="0.88"/>'
            f'<line x1="256" y1="268" x2="384" y2="268" stroke="{fg}" stroke-width="2" opacity="0.7"/>'
            f'<line x1="278" y1="294" x2="362" y2="294" stroke="{acc}" stroke-width="2"/>'
        )
    elif kind == "diff_summary":
        add_w = 240 + (v * 17) % 120
        del_w = 110 + (v * 13) % 70
        body = (
            f'<rect x="20" y="20" width="600" height="360" rx="12" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f'<rect x="64" y="88" width="{add_w}" height="32" rx="6" fill="#22c55e" opacity="0.85"/>'
            f'<rect x="{74 + add_w}" y="88" width="{del_w}" height="32" rx="6" fill="#f87171" opacity="0.85"/>'
            f'<rect x="64" y="156" width="512" height="22" rx="5" fill="{bg}" stroke="{border}" stroke-width="1.5"/>'
            f'<rect x="64" y="202" width="430" height="22" rx="5" fill="{bg}" stroke="{border}" stroke-width="1.5"/>'
            f'<rect x="64" y="248" width="474" height="22" rx="5" fill="{bg}" stroke="{border}" stroke-width="1.5"/>'
            f'<rect x="64" y="294" width="310" height="22" rx="5" fill="{acc}" opacity="0.72"/>'
        )
    elif kind == "wellness_rings":
        body = (
            f'<rect x="20" y="20" width="600" height="360" rx="20" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f'<circle cx="320" cy="200" r="126" fill="none" stroke="{border}" stroke-width="14"/>'
            f'<circle cx="320" cy="200" r="126" fill="none" stroke="{acc}" stroke-width="14" '
            f'stroke-dasharray="{560 + shift * 5} 800" stroke-linecap="round"/>'
            f'<circle cx="320" cy="200" r="84" fill="none" stroke="{fg}" stroke-width="10" opacity="0.32"/>'
            f'<circle cx="320" cy="200" r="42" fill="{acc}" opacity="0.22"/>'
            f'<circle cx="320" cy="200" r="14" fill="{acc}"/>'
        )
    elif kind == "route_map":
        body = (
            f'<rect x="24" y="24" width="592" height="352" rx="14" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f'<path d="M 88 286 C 180 280, 210 142, 324 156 C 420 168, 456 244, 552 120" '
            f'fill="none" stroke="{acc}" stroke-width="4" stroke-linecap="round"/>'
            f'<circle cx="88" cy="286" r="10" fill="{fg}"/>'
            f'<circle cx="324" cy="156" r="10" fill="{acc}"/>'
            f'<circle cx="552" cy="120" r="10" fill="{fg}"/>'
            f'<line x1="88" y1="322" x2="552" y2="322" stroke="{border}" stroke-width="2" stroke-dasharray="6 6"/>'
        )
    else:
        # Clean geometric studio plate (used for editorial, docs, settings, forum, clinical, education, fin grid)
        body = (
            f'<rect x="24" y="24" width="592" height="352" rx="14" fill="{pal.surface}" stroke="{border}" stroke-width="1.5"/>'
            f'<rect x="64" y="68" width="220" height="264" rx="10" fill="{bg}" stroke="{border}" stroke-width="1.5"/>'
            f'<rect x="312" y="68" width="264" height="118" rx="10" fill="{acc}" opacity="0.18" stroke="{acc}" stroke-width="2"/>'
            f'<rect x="312" y="210" width="264" height="122" rx="10" fill="{bg}" stroke="{border}" stroke-width="1.5"/>'
            f'<circle cx="174" cy="168" r="{42 + (v % 3) * 4}" fill="{acc}" opacity="0.85"/>'
            f'<rect x="108" y="244" width="132" height="14" rx="7" fill="{fg}" opacity="0.65"/>'
            f'<rect x="128" y="274" width="92" height="12" rx="6" fill="{muted}" opacity="0.5"/>'
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">'
        f'<rect width="{width}" height="{height}" fill="{bg}"/>'
        f"{body}</svg>"
    )
    return _svg_data_uri(svg)


def _base_css(pal: _Palette, extra_css: str = "") -> str:
    return f"""
:root {{
  --bg: {pal.bg};
  --surface: {pal.surface};
  --surface-alt: {pal.surface_alt};
  --ink: {pal.ink};
  --muted: {pal.muted};
  --accent: {pal.accent};
  --accent-ink: {pal.accent_ink};
  --border: {pal.border};
  --radius: {pal.radius};
  --font-display: {pal.font_display};
  --font-body: {pal.font_body};
  --font-mono: {pal.font_mono};
}}
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-body);
  font-size: 16px;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}}
img.pc-visual {{
  display: block;
  width: 100%;
  height: auto;
  border-radius: var(--radius);
  border: 1px solid var(--border);
}}
header.pc-header {{
  position: sticky;
  top: 0;
  z-index: 20;
  background: var(--bg);
  border-bottom: 1px solid var(--border);
}}
.pc-header-inner {{
  max-width: 1200px;
  margin: 0 auto;
  padding: 12px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}}
.pc-brand {{
  font-family: var(--font-display);
  font-size: 20px;
  font-weight: 700;
  color: var(--ink);
  text-decoration: none;
  white-space: nowrap;
  flex-shrink: 0;
  min-height: 44px;
  min-width: 44px;
  display: inline-flex;
  align-items: center;
}}
header nav {{
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: nowrap;
}}
header nav a {{
  color: var(--ink);
  text-decoration: none;
  font-size: 14px;
  font-weight: 600;
  white-space: nowrap;
  padding: 0 12px;
  min-height: 44px;
  min-width: 44px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 8px;
}}
header nav a:hover {{
  background: var(--surface-alt);
}}
main.pc-main {{
  max-width: 1200px;
  margin: 0 auto;
  padding: 36px 24px 56px;
}}
.pc-eyebrow {{
  display: inline-block;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 0 0 10px;
}}
h1 {{
  font-family: var(--font-display);
  font-size: 44px;
  line-height: 1.12;
  letter-spacing: -0.02em;
  margin: 0 0 14px;
  color: var(--ink);
}}
h2 {{
  font-family: var(--font-display);
  font-size: 24px;
  line-height: 1.25;
  margin: 0 0 10px;
  color: var(--ink);
}}
h3 {{
  font-family: var(--font-body);
  font-size: 18px;
  line-height: 1.3;
  margin: 0 0 8px;
  color: var(--ink);
}}
p {{
  margin: 0 0 14px;
  font-size: 16px;
  line-height: 1.55;
  letter-spacing: 0em;
  color: var(--muted);
}}
.pc-actions {{
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  margin-top: 20px;
}}
.pc-btn-primary {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 48px;
  min-width: 48px;
  padding: 12px 22px;
  border-radius: 10px;
  border: 1px solid transparent;
  background: var(--accent);
  color: var(--accent-ink);
  font-family: var(--font-body);
  font-size: 15px;
  font-weight: 700;
  text-decoration: none;
  cursor: pointer;
  white-space: nowrap;
}}
.pc-btn-secondary {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 48px;
  min-width: 48px;
  padding: 12px 18px;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  font-family: var(--font-body);
  font-size: 15px;
  font-weight: 600;
  text-decoration: none;
  cursor: pointer;
  white-space: nowrap;
}}
.pc-hero-split {{
  display: grid;
  grid-template-columns: minmax(0, 1.08fr) minmax(0, 0.92fr);
  gap: 36px;
  align-items: center;
  margin-bottom: 40px;
}}
.pc-section-head {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 16px;
  margin: 28px 0 18px;
}}
.pc-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 22px;
  margin-top: 24px;
}}
.pc-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 24px;
}}
.pc-card-meta {{
  font-size: 14px;
  font-weight: 700;
  color: var(--ink);
  margin: 0 0 8px;
}}
.pc-kpi-row {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 18px;
  margin: 20px 0 24px;
}}
.pc-kpi {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px 20px;
}}
.pc-kpi-label {{
  font-size: 14px;
  font-weight: 600;
  color: var(--muted);
  margin: 0;
}}
.pc-kpi-val {{
  font-size: 26px;
  font-weight: 700;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  margin: 4px 0 0;
}}
.pc-table-wrap {{
  width: 100%;
  overflow-x: auto;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  margin: 20px 0;
}}
table.pc-table {{
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
  table-layout: fixed;
}}
table.pc-table th, table.pc-table td {{
  text-align: left;
  padding: 12px 14px;
  border-bottom: 1px solid var(--border);
  font-size: 14px;
  color: var(--ink);
}}
table.pc-table th {{
  background: var(--surface-alt);
  font-weight: 700;
  color: var(--ink);
}}
table.pc-table tr:last-child td {{ border-bottom: none; }}
.pc-workspace {{
  display: grid;
  grid-template-columns: 232px minmax(0, 1fr);
  gap: 28px;
  align-items: start;
}}
.pc-sidebar {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 20px;
}}
.pc-sidebar ul {{
  list-style: none;
  padding: 0;
  margin: 12px 0 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}}
.pc-sidebar li a {{
  display: flex;
  align-items: center;
  min-height: 44px;
  padding: 0 12px;
  border-radius: 8px;
  color: var(--ink);
  text-decoration: none;
  font-size: 14px;
  font-weight: 600;
}}
.pc-sidebar li a.is-active {{
  background: var(--surface-alt);
  border: 1px solid var(--border);
}}
pre.pc-code {{
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
  overflow-x: auto;
  font-family: var(--font-mono);
  font-size: 13.5px;
  line-height: 1.55;
  color: var(--ink);
  margin: 18px 0;
}}
.pc-form-grid {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 24px;
  margin: 20px 0;
}}
.pc-field {{
  display: flex;
  flex-direction: column;
  gap: 6px;
}}
.pc-field label {{
  font-size: 14px;
  font-weight: 600;
  color: var(--ink);
}}
.pc-field input, .pc-field select {{
  min-height: 46px;
  padding: 10px 14px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-body);
  font-size: 15px;
  width: 100%;
}}
.pc-pill-row {{
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin: 16px 0;
}}
.pc-pill-btn {{
  min-height: 44px;
  min-width: 48px;
  padding: 8px 16px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  font-family: var(--font-body);
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
}}
.pc-pill-btn.is-selected {{
  background: var(--ink);
  color: var(--bg);
  border-color: var(--ink);
}}
footer.pc-footer {{
  max-width: 1200px;
  margin: 0 auto;
  padding: 24px 24px 40px;
  border-top: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}}
footer.pc-footer p {{
  margin: 0;
  font-size: 14px;
  color: var(--muted);
}}
@media (max-width: 768px) {{
  .pc-header-inner {{
    padding: 8px 12px;
    gap: 8px;
  }}
  .pc-brand {{
    font-size: 16px;
  }}
  header nav {{
    gap: 4px;
  }}
  header nav a {{
    font-size: 13px;
    padding: 0 9px;
    min-height: 44px;
    min-width: 44px;
  }}
  main.pc-main {{
    padding: 20px 16px 40px;
  }}
  h1 {{
    font-size: 30px;
    line-height: 1.15;
    margin-bottom: 10px;
  }}
  h2 {{
    font-size: 21px;
  }}
  .pc-hero-split {{
    grid-template-columns: minmax(0, 1fr);
    gap: 20px;
    margin-bottom: 28px;
  }}
  .pc-workspace {{
    grid-template-columns: minmax(0, 1fr);
    gap: 20px;
  }}
  .pc-sidebar {{
    order: 2;
  }}
  .pc-grid {{
    grid-template-columns: minmax(0, 1fr);
    gap: 20px;
  }}
  .pc-card {{
    padding: 22px;
  }}
  .pc-kpi-row {{
    grid-template-columns: minmax(0, 1fr);
    gap: 14px;
  }}
  .pc-form-grid {{
    grid-template-columns: minmax(0, 1fr);
    padding: 20px;
  }}
  footer.pc-footer {{
    padding: 20px 16px 32px;
  }}
}}
{extra_css}
"""


def _wrap_document(
    *,
    title: str,
    pal: _Palette,
    brand: str,
    nav_links: tuple[str, str, str],
    body_html: str,
    footer_note: str,
    extra_css: str = "",
    after_footer_html: str = "",
) -> str:
    nav_markup = "".join(
        f'<a href="#sec-{i}">{escape(lbl)}</a>' for i, lbl in enumerate(nav_links, start=1)
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>{_base_css(pal, extra_css)}</style>
</head>
<body>
  <header class="pc-header">
    <div class="pc-header-inner">
      <a class="pc-brand" href="#top">{escape(brand)}</a>
      <nav aria-label="Primary navigation">{nav_markup}</nav>
    </div>
  </header>
  <main class="pc-main" id="top">
    {body_html}
  </main>
  <footer class="pc-footer">
    <p>{escape(footer_note)}</p>
    <p>Edition 2026</p>
  </footer>
  {after_footer_html}
</body>
</html>
"""


def _cards_html(cards: list[tuple[str, str, str]]) -> str:
    items = []
    for meta, heading, copy in cards:
        items.append(
            '<article class="pc-card">'
            f'<div class="pc-card-meta">{escape(meta)}</div>'
            f"<h3>{escape(heading)}</h3>"
            f"<p>{escape(copy)}</p>"
            "</article>"
        )
    return f'<section class="pc-grid" aria-label="Highlights">{"".join(items)}</section>'


def _render_landing_split(
    *,
    title: str,
    pal: _Palette,
    brand: str,
    nav: tuple[str, str, str],
    eyebrow: str,
    h1: str,
    lead: str,
    cta_label: str,
    secondary_label: str,
    svg_kind: str,
    img_alt: str,
    cards: list[tuple[str, str, str]],
    footer_note: str,
    v: int,
    mid_html: str = "",
    extra_css: str = "",
) -> str:
    img_uri = _make_svg(svg_kind, pal, v, width=640, height=400)
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">{escape(eyebrow)}</div>
        <h1>{escape(h1)}</h1>
        <p>{escape(lead)}</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">{escape(cta_label)}</button>
          <a href="#details" class="pc-btn-secondary">{escape(secondary_label)}</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="{escape(img_alt)}">
      </div>
    </section>
    {mid_html}
    <div id="details">{_cards_html(cards)}</div>
    """
    return _wrap_document(
        title=title,
        pal=pal,
        brand=brand,
        nav_links=nav,
        body_html=body,
        footer_note=footer_note,
        extra_css=extra_css,
    )


# ---------------------------------------------------------------------------
# 18 Standard Clean Craft Families
# ---------------------------------------------------------------------------


def _tpl_saas_pricing(v: int) -> str:
    tones = [
        _Palette("#faf8f4", "#ffffff", "#f2eee6", "#18181b", "#4b4b52", "#92400e", "#ffffff", "#e2dcd0"),
        _Palette("#f9f7f2", "#ffffff", "#f0ebe1", "#1c1917", "#44403c", "#9a3412", "#ffffff", "#e5ddd0"),
    ]
    pal = tones[v % len(tones)]
    headlines = [
        "Predictable pricing for teams that ship weekly",
        "Clear plans built for calm product engineering",
        "Honest seat pricing without enterprise surprises",
    ]
    base_price = 24 + (v % 5) * 4
    return _render_landing_split(
        title="Kestrel Pricing",
        pal=pal,
        brand="Kestrel",
        nav=("Plans", "Guide", "Status"),
        eyebrow="Annual billing saves 20%",
        h1=headlines[v % len(headlines)],
        lead="Every plan includes unlimited preview environments, automated visual checks, and direct audit history.",
        cta_label="Start Free Trial",
        secondary_label="Compare Plans",
        svg_kind="saas_canvas",
        img_alt="Kestrel workspace release throughput summary",
        cards=[
            (f"${base_price} / seat", "Starter Studio", "Up to five collaborators, daily checks, and full export logs."),
            (f"${base_price * 2} / seat", "Growth Team", "Shared review queues, custom policies, and priority build runners."),
            ("Custom", "Dedicated Cloud", "Isolated regions, SAML sign-on, and guaranteed response SLAs."),
        ],
        footer_note="Kestrel Systems — Transparent billing with zero hidden overages.",
        v=v,
    )


def _tpl_ecom_pdp(v: int) -> str:
    pal = _Palette(
        "#f8f6f2", "#ffffff", "#efebe3", "#1c1917", "#44403c", "#1c1917", "#ffffff", "#ded7ca",
        radius="10px",
    )
    vessel_names = ["Kiln Pitcher No. 04", "Stoneware Carafe No. 07", "Ash Glaze Jug No. 12"]
    price = 68 + (v % 5) * 6
    img_uri = _make_svg("ceramic_vessel", pal, v, width=640, height=400)
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">Wheel-thrown stoneware</div>
        <h1>{escape(vessel_names[v % len(vessel_names)])}</h1>
        <p>Hand-finished matte mineral glaze fired at 1,240 degrees for daily table service. Holds {850 + (v % 4) * 50} ml comfortably.</p>
        <div class="pc-card-meta">${price}.00 USD — Ready to ship in 2 days</div>
        <div class="pc-pill-row" role="group" aria-label="Select size">
          <button type="button" class="pc-pill-btn">Small</button>
          <button type="button" class="pc-pill-btn is-selected">Medium</button>
          <button type="button" class="pc-pill-btn">Large</button>
        </div>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Add to Bag — ${price}</button>
          <a href="#craft" class="pc-btn-secondary">Dimensions</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Hand-thrown ceramic pitcher in studio light">
      </div>
    </section>
    <div id="craft">
      {_cards_html([
          ("Material", "Raw Iron Clay", "Dense grogged clay body retains warmth without sweating on linen tables."),
          ("Care", "Dishwasher Safe", "Lead-free vitrified glaze resists staining from espresso, tea, and citrus."),
          ("Origin", "Small Batch Kiln", "Stamped and numbered individually in batches of forty pieces."),
      ])}
    </div>
    """
    return _wrap_document(
        title="Sora Ceramics — Product",
        pal=pal,
        brand="Sora",
        nav_links=("Shop", "Clay", "Care"),
        body_html=body,
        footer_note="Sora Ceramic Goods — Packed in molded recycled pulp.",
    )


def _tpl_fintech_ledger(v: int) -> str:
    pal = _Palette(
        "#f7f9f8", "#ffffff", "#ecf1ef", "#111c18", "#3b4c45", "#0f5132", "#ffffff", "#d2ded9",
        font_display="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    balance = 418_250 + v * 12_400
    img_uri = _make_svg("bar_chart", pal, v, width=640, height=400)
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">Operating treasury</div>
        <h1>Cashflow ledger &amp; settlements</h1>
        <p>Live reconciliation across checking, payroll reserve, and vendor payouts with exact audit timestamps.</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Issue Payout</button>
          <a href="#ledger" class="pc-btn-secondary">Export CSV</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Monthly treasury cashflow bar chart">
      </div>
    </section>
    <section class="pc-kpi-row" aria-label="Account totals">
      <div class="pc-kpi"><div class="pc-kpi-label">Operating Cash</div><div class="pc-kpi-val">${balance:,.2f}</div></div>
      <div class="pc-kpi"><div class="pc-kpi-label">Pending Receivables</div><div class="pc-kpi-val">${64_800 + v * 1250:,.2f}</div></div>
      <div class="pc-kpi"><div class="pc-kpi-label">30-Day Runway Burn</div><div class="pc-kpi-val">${38_420 + v * 310:,.2f}</div></div>
    </section>
    <div id="ledger" class="pc-table-wrap">
      <table class="pc-table">
        <thead><tr><th>Entry</th><th>Counterparty</th><th>Status</th><th>Amount</th></tr></thead>
        <tbody>
          <tr><td>INV-{401 + v}</td><td>Northwind Freight</td><td>Settled</td><td>+$18,400.00</td></tr>
          <tr><td>PAY-{882 + v}</td><td>Foundry Cloud Ops</td><td>Cleared</td><td>-$4,210.00</td></tr>
          <tr><td>INV-{409 + v}</td><td>Alder Retail Group</td><td>Pending</td><td>+$9,750.00</td></tr>
        </tbody>
      </table>
    </div>
    {_cards_html([
        ("Reconciled", "Daily Ledger Lock", "Automated double-entry proofs close every evening at 18:00 UTC."),
        ("Approvals", "Dual Sign-Off", "Transfers over $10,000 require two designated finance controllers."),
        ("Yield", "4.85% Treasury Reserve", "Idle cash sweeps automatically into short-duration bills."),
    ])}
    """
    return _wrap_document(
        title="Vellum Treasury Ledger",
        pal=pal,
        brand="Vellum",
        nav_links=("Ledger", "Cards", "Vault"),
        body_html=body,
        footer_note="Vellum Financial Workspace — All balances audited in real time.",
    )


def _tpl_dev_docs(v: int) -> str:
    pal = _Palette(
        "#fbfbfc", "#ffffff", "#f1f3f6", "#111827", "#475569", "#1e3a5f", "#ffffff", "#d8dee7",
    )
    endpoint = f"/v{2 + (v % 2)}/audits/snapshots"
    img_uri = _make_svg("studio_plate", pal, v, width=640, height=400)
    body = f"""
    <div class="pc-workspace">
      <aside class="pc-sidebar" aria-label="Documentation sections">
        <div class="pc-card-meta">API Reference</div>
        <ul>
          <li><a href="#top" class="is-active">Create Snapshot</a></li>
          <li><a href="#payload">Response Schema</a></li>
          <li><a href="#limits">Rate Limits</a></li>
        </ul>
      </aside>
      <div>
        <div class="pc-eyebrow">REST Reference — {escape(endpoint)}</div>
        <h1>Submit a visual snapshot</h1>
        <p>Capture desktop and mobile frames deterministically and receive structured layout diagnostics with verified CSS fixes.</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Try Endpoint</button>
          <a href="#payload" class="pc-btn-secondary">Copy cURL</a>
        </div>
        <pre class="pc-code"><code>POST {escape(endpoint)} HTTP/1.1
Content-Type: application/json
X-Trace-Id: snap-{1000 + v}

{{ "viewport": "desktop", "mode": "fast", "strict": true }}</code></pre>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Snapshot request pipeline diagram">
      </div>
    </div>
    <div id="payload">
      {_cards_html([
          ("Latency", "Sub-400ms P95", "Fast mode skips prose traces and streams strict schema JSON directly."),
          ("Isolation", "Offline Sandboxing", "External stylesheets and tracking scripts are blocked before first paint."),
          ("Versioning", "Stable Contracts", "Additive fields never break existing typed clients across minor updates."),
      ])}
    </div>
    """
    return _wrap_document(
        title="Marrow API Documentation",
        pal=pal,
        brand="Marrow",
        nav_links=("Docs", "SDKs", "Keys"),
        body_html=body,
        footer_note="Marrow Developer Docs — OpenAPI 3.1 specification.",
    )


def _tpl_mobile_consumer(v: int) -> str:
    pal = _Palette(
        "#f6f7f4", "#ffffff", "#ebeee7", "#1a241c", "#425245", "#245538", "#ffffff", "#d5dcd0",
        radius="16px",
    )
    streak = 14 + v * 3
    img_uri = _make_svg("wellness_rings", pal, v, width=640, height=400)
    extra_css = """
    main.pc-main { max-width: 760px; padding-bottom: 112px; }
    footer.pc-footer { max-width: 760px; padding-bottom: 112px; }
    .pc-bottom-nav {
      position: fixed;
      left: 0;
      right: 0;
      bottom: 0;
      z-index: 30;
      background: var(--surface);
      border-top: 1px solid var(--border);
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      padding: 8px 12px;
      gap: 6px;
    }
    .pc-bottom-nav a {
      min-height: 52px;
      min-width: 52px;
      display: flex;
      align-items: center;
      justify-content: center;
      text-decoration: none;
      font-size: 13px;
      font-weight: 700;
      color: var(--ink);
      border-radius: 10px;
    }
    .pc-bottom-nav a.is-current {
      background: var(--accent);
      color: var(--accent-ink);
    }
    """
    body = f"""
    <section>
      <div class="pc-eyebrow">Day {streak} quiet cadence</div>
      <h1>Morning breath &amp; focus</h1>
      <p>Three brief sessions planned for today. Keep transitions unhurried and track steady recovery over speed.</p>
      <div class="pc-actions">
        <button type="button" class="pc-btn-primary" data-primary-cta="true">Start 8-Min Session</button>
        <a href="#today" class="pc-btn-secondary">Daily Log</a>
      </div>
      <div style="margin-top: 22px;">
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Daily cadence completion ring">
      </div>
    </section>
    <div id="today">
      {_cards_html([
          ("07:30 AM", "Box Breathing", "Four-second calm cadence to settle heart rate before desk work."),
          ("12:45 PM", "Daylight Walk", "Twenty minutes outdoors without notifications or podcasts."),
          ("09:15 PM", "Evening Wind-Down", "Dim screens and write two sentences closing the day."),
      ])}
    </div>
    """
    bottom_nav = """
    <div class="pc-bottom-nav" role="tablist" aria-label="App tabs">
      <a href="#top" role="tab" class="is-current">Today</a>
      <a href="#today" role="tab">Habits</a>
      <a href="#today" role="tab">Journal</a>
      <a href="#today" role="tab">Profile</a>
    </div>
    """
    return _wrap_document(
        title="Kanso Daily Cadence",
        pal=pal,
        brand="Kanso",
        nav_links=("Today", "Plan", "Notes"),
        body_html=body,
        footer_note="Kanso Calm — Private on-device habit history.",
        extra_css=extra_css,
        after_footer_html=bottom_nav,
    )


def _tpl_analytics_dash(v: int) -> str:
    pal = _Palette(
        "#f8fafc", "#ffffff", "#eef2f6", "#0f172a", "#475569", "#0f4c5c", "#ffffff", "#d5dee8",
        font_display="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    conv = 4.2 + (v % 5) * 0.3
    img_uri = _make_svg("bar_chart", pal, v, width=640, height=400)
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">Weekly product telemetry</div>
        <h1>Activation &amp; cohort retention</h1>
        <p>Track signup-to-first-value conversion across release channels with zero third-party cookie drift.</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Create Report</button>
          <a href="#metrics" class="pc-btn-secondary">Filter Range</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Seven-day cohort activation bar chart">
      </div>
    </section>
    <section id="metrics" class="pc-kpi-row">
      <div class="pc-kpi"><div class="pc-kpi-label">Weekly Active Teams</div><div class="pc-kpi-val">{3_420 + v * 115:,}</div></div>
      <div class="pc-kpi"><div class="pc-kpi-label">Trial Conversion</div><div class="pc-kpi-val">{conv:.1f}%</div></div>
      <div class="pc-kpi"><div class="pc-kpi-label">Median Time to Value</div><div class="pc-kpi-val">{11 - (v % 3)}m 20s</div></div>
    </section>
    {_cards_html([
        ("Funnel Step 1", "Workspace Created", "92.4% of invited teams connect their first repository within ten minutes."),
        ("Funnel Step 2", "First Automated Check", "81.0% enable pull-request summaries during onboarding."),
        ("Retention", "Week-8 Cohort", "74.6% of active workspaces run checks at least four days per week."),
    ])}
    """
    return _wrap_document(
        title="North Analytics Dashboard",
        pal=pal,
        brand="North",
        nav_links=("Metrics", "Funnels", "Alerts"),
        body_html=body,
        footer_note="North Telemetry — Aggregated hourly without personal tracking.",
    )


def _tpl_settings_forms(v: int) -> str:
    pal = _Palette(
        "#f9f9f8", "#ffffff", "#f1f0ec", "#18181b", "#4b5563", "#18181b", "#ffffff", "#dcd9d0",
        font_display="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    org_slug = f"cairn-studio-{10 + v}"
    img_uri = _make_svg("studio_plate", pal, v, width=640, height=400)
    body = f"""
    <div class="pc-workspace">
      <aside class="pc-sidebar" aria-label="Settings navigation">
        <div class="pc-card-meta">Workspace Settings</div>
        <ul>
          <li><a href="#top" class="is-active">General</a></li>
          <li><a href="#billing">Billing</a></li>
          <li><a href="#security">Access</a></li>
        </ul>
      </aside>
      <div>
        <div class="pc-eyebrow">Account administration</div>
        <h1>Organization &amp; billing profile</h1>
        <p>Manage invoice contacts, default retention windows, and domain verification for your workspace.</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Save Changes</button>
          <a href="#billing" class="pc-btn-secondary">Download Receipt</a>
        </div>
        <form class="pc-form-grid" aria-label="Workspace settings form">
          <div class="pc-field">
            <label for="org-name">Workspace Name</label>
            <input id="org-name" type="text" value="Cairn Design Systems">
          </div>
          <div class="pc-field">
            <label for="org-slug">Workspace Slug</label>
            <input id="org-slug" type="text" value="{escape(org_slug)}">
          </div>
          <div class="pc-field">
            <label for="bill-email">Billing Email</label>
            <input id="bill-email" type="email" value="finance@example.org">
          </div>
          <div class="pc-field">
            <label for="retention">Log Retention</label>
            <select id="retention">
              <option>30 days</option>
              <option selected>90 days</option>
              <option>365 days</option>
            </select>
          </div>
        </form>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Workspace security and billing summary">
      </div>
    </div>
    <div id="billing">
      {_cards_html([
          ("Billing Cycle", "Monthly Invoice", "Next statement closes on the 1st of next month with zero seat penalties."),
          ("Compliance", "Audit Trail Active", "All permission and billing changes record actor and timestamp."),
          ("Backups", "Encrypted Export", "Download full JSON workspace archives on demand at any time."),
      ])}
    </div>
    """
    return _wrap_document(
        title="Cairn Account Settings",
        pal=pal,
        brand="Cairn",
        nav_links=("General", "Billing", "Team"),
        body_html=body,
        footer_note="Cairn Workspace — Role-based access controls enabled.",
    )


def _tpl_hardware_showcase(v: int) -> str:
    pal = _Palette(
        "#f1f2f0", "#ffffff", "#e5e7e3", "#141615", "#434946", "#141615", "#ffffff", "#cfd4ce",
        radius="14px",
    )
    edition = f"Model A{1 + (v % 4)}"
    return _render_landing_split(
        title=f"Alder Audio — {edition}",
        pal=pal,
        brand="Alder",
        nav=("Monitor", "Specs", "Reserve"),
        eyebrow=f"Machined aluminum — {edition}",
        h1="Reference acoustics shaped from solid billet",
        lead="Near-field desktop monitor engineered for flat midrange clarity, tactile stepped volume control, and repairable modules.",
        cta_label="Reserve Batch Two",
        secondary_label="Acoustic Sheet",
        svg_kind="acoustic_device",
        img_alt="Alder machined aluminum acoustic desktop monitor",
        cards=[
            ("Enclosure", "6061 Bead-Blasted Alloy", "Zero resonant plastic seams across the 4.2 kg acoustic chassis."),
            ("Driver", "Coaxial Ribbon Array", "Consistent phase response from 42 Hz to 28 kHz at desk distance."),
            ("Longevity", "Modular Amp Board", "Every fastener is standard Torx with ten-year spare part support."),
        ],
        footer_note="Alder Industrial Audio — Assembled and calibrated individually.",
        v=v,
    )


def _tpl_hospitality_booking(v: int) -> str:
    pal = _Palette(
        "#faf7f2", "#ffffff", "#efe8dc", "#1d1b18", "#4f493f", "#1b4d3e", "#ffffff", "#ddd2c0",
        radius="10px",
    )
    rate = 290 + (v % 5) * 20
    booking_bar = f"""
    <form class="pc-form-grid" aria-label="Availability search">
      <div class="pc-field">
        <label for="checkin">Check-in Date</label>
        <input id="checkin" type="text" value="Oct {12 + v}, 2026">
      </div>
      <div class="pc-field">
        <label for="guests">Guests &amp; Suite</label>
        <select id="guests">
          <option selected>2 Guests — Sea Terrace (${rate}/night)</option>
          <option>2 Guests — Pine Courtyard</option>
          <option>4 Guests — Cliff Pavilion</option>
        </select>
      </div>
    </form>
    """
    return _render_landing_split(
        title="Tide House — Coastal Stay",
        pal=pal,
        brand="Tide",
        nav=("Rooms", "Table", "Access"),
        eyebrow="Twelve oceanfront rooms",
        h1="Quiet mornings above the cedar headland",
        lead="Salt-air terraces, wood-fired breakfast each morning, and direct trail access down to the cove.",
        cta_label="Check Availability",
        secondary_label="View Suites",
        svg_kind="coastal_pavilion",
        img_alt="Minimalist coastal architectural pavilion overlooking the water",
        mid_html=booking_bar,
        cards=[
            (f"${rate} / night", "Sea Terrace", "East-facing balcony, soaking tub, and raw linen drapery."),
            ("07:30 - 10:30", "Hearth Kitchen", "Seasonal orchard fruit, cultured butter, and hearth sourdough included."),
            ("Included", "Cedar Sauna", "Private 45-minute bookings overlooking the tide pool each afternoon."),
        ],
        footer_note="Tide House Hospitality — Direct reservations with flexible 48-hour changes.",
        v=v,
    )


def _tpl_community_forum(v: int) -> str:
    pal = _Palette(
        "#f9fafb", "#ffffff", "#eff1f5", "#111827", "#475569", "#1e3a5f", "#ffffff", "#d8dee9",
        font_display="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    threads = 128 + v * 7
    img_uri = _make_svg("studio_plate", pal, v, width=640, height=400)
    body = f"""
    <section>
      <div class="pc-eyebrow">Systems engineering forum — {threads} active threads</div>
      <h1>Calm technical discussions without noise</h1>
      <p>Long-form design notes, benchmark reproductions, and postmortems indexed cleanly by topic.</p>
      <div class="pc-actions">
        <button type="button" class="pc-btn-primary" data-primary-cta="true">New Thread</button>
        <a href="#threads" class="pc-btn-secondary">Weekly Digest</a>
      </div>
      <div class="pc-pill-row" role="tablist" aria-label="Topic filters">
        <button type="button" role="tab" class="pc-pill-btn is-selected">All Topics</button>
        <button type="button" role="tab" class="pc-pill-btn">Storage</button>
        <button type="button" role="tab" class="pc-pill-btn">Rendering</button>
        <button type="button" role="tab" class="pc-pill-btn">Benchmarks</button>
      </div>
      <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Community discussion activity layout">
    </section>
    <div id="threads">
      {_cards_html([
          (f"{18 + v} replies", "Deterministic layout diffing at 60 FPS", "Comparing headless browser reuse against fresh contexts across 50k pages."),
          (f"{11 + v} replies", "Reducing CSS bundle drift in monorepos", "Lessons learned moving from ad-hoc utilities to semantic design tokens."),
          (f"{24 + v} replies", "Zero-allocation PNG cropping benchmarks", "Measuring memory ceilings on 8-core servers under parallel queues."),
      ])}
    </div>
    """
    return _wrap_document(
        title="Bram Engineering Forum",
        pal=pal,
        brand="Bram",
        nav_links=("Feed", "Topics", "Rules"),
        body_html=body,
        footer_note="Bram Commons — Plain-text archive with RSS feeds.",
    )


def _tpl_clinical_portal(v: int) -> str:
    pal = _Palette(
        "#f5f9f8", "#ffffff", "#e8f1ef", "#102a27", "#365450", "#0f5c52", "#ffffff", "#cbe0dc",
        radius="12px",
    )
    slot = f"Thu, 10:{15 + (v % 3) * 15} AM"
    img_uri = _make_svg("wellness_rings", pal, v, width=640, height=400)
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">Patient care portal — Suite {201 + v}</div>
        <h1>Clear appointments &amp; lab records</h1>
        <p>Review upcoming visits, read plain-language care notes, and message your primary clinician directly.</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Book Visit</button>
          <a href="#care" class="pc-btn-secondary">View Labs</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Care plan milestone overview">
      </div>
    </section>
    <div id="care">
      {_cards_html([
          (f"Next Slot — {slot}", "Annual Preventive Check", "30-minute in-clinic or video consultation with zero wait-room paperwork."),
          ("Updated Today", "Metabolic Panel", "All biomarkers inside reference range; clinician summary attached."),
          ("Active Refill", "Prescription Schedule", "Two-click pharmacy transfer with clear dosage reminders."),
      ])}
    </div>
    """
    return _wrap_document(
        title="Linden Care Portal",
        pal=pal,
        brand="Linden",
        nav_links=("Visits", "Labs", "Care"),
        body_html=body,
        footer_note="Linden Health — Encrypted clinical records accessible anytime.",
    )


def _tpl_climate_telemetry(v: int) -> str:
    pal = _Palette(
        "#f6f8fa", "#ffffff", "#eaf0f5", "#0f2027", "#3d525c", "#115e59", "#ffffff", "#cfdbe3",
        font_display="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    temp = 13.4 + (v % 5) * 0.6
    img_uri = _make_svg("line_telemetry", pal, v, width=640, height=400)
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">Watershed telemetry network</div>
        <h1>Coastal air &amp; soil sensor grid</h1>
        <p>Continuous fifteen-minute telemetry from 42 solar-powered weather stations with calibrated drift checks.</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Download NetCDF</button>
          <a href="#stations" class="pc-btn-secondary">Station Map</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Multi-station temperature and moisture line chart">
      </div>
    </section>
    <section class="pc-kpi-row">
      <div class="pc-kpi"><div class="pc-kpi-label">Mean Surface Temp</div><div class="pc-kpi-val">{temp:.1f} C</div></div>
      <div class="pc-kpi"><div class="pc-kpi-label">Soil Moisture</div><div class="pc-kpi-val">{38 + v}%</div></div>
      <div class="pc-kpi"><div class="pc-kpi-label">Active Stations</div><div class="pc-kpi-val">42 / 42</div></div>
    </section>
    <div id="stations">
      {_cards_html([
          ("Station N-04", "North Ridge Meadow", f"Wind 11 km/h NW, solar voltage 13.2V, battery 98%."),
          ("Station C-11", "Estuary Marsh Basin", f"Salinity 24.1 PSU, tide rising, zero packet loss."),
          ("Station S-19", "Redwood Creek Floor", f"Humidity 78%, canopy sensor calibrated 4 days ago."),
      ])}
    </div>
    """
    return _wrap_document(
        title="Fjord Climate Telemetry",
        pal=pal,
        brand="Fjord",
        nav_links=("Grid", "Series", "Alerts"),
        body_html=body,
        footer_note="Fjord Environmental Network — Open scientific dataset CC-BY-4.0.",
    )


def _tpl_logistics_fleet(v: int) -> str:
    pal = _Palette(
        "#f8f9f7", "#ffffff", "#ecefe9", "#18201b", "#46524a", "#1f4e5f", "#ffffff", "#d2d9d0",
        font_display="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    active = 18 + v
    return _render_landing_split(
        title="Helix Freight Dispatch",
        pal=pal,
        brand="Helix",
        nav=("Routes", "Fleet", "Docs"),
        eyebrow=f"{active} active corridors",
        h1="Regional freight & cold-chain dispatch",
        lead="Monitor on-time dock arrivals, trailer temperature bounds, and customs manifests in a single view.",
        cta_label="Export Manifest",
        secondary_label="Dispatch Rules",
        svg_kind="route_map",
        img_alt="Regional freight route corridor map with three checkpoints",
        cards=[
            (f"RT-{210 + v}", "Pacific Rail Transfer", "On schedule — 14 pallets cleared inspection at Bay 4."),
            (f"RT-{314 + v}", "Midwest Cold Express", "3.4 C steady cabin load — ETA 16:40 local time."),
            (f"RT-{428 + v}", "Atlantic Port Feeder", "Manifest verified — customs release stamped ahead of dock."),
        ],
        footer_note="Helix Logistics — Live GPS telemetry refreshed every 60 seconds.",
        v=v,
    )


def _tpl_editorial_newsletter(v: int) -> str:
    pal = _Palette(
        "#fcfaf5", "#ffffff", "#f3ede0", "#171412", "#4a433d", "#7c2d12", "#ffffff", "#dfd5c3",
        radius="6px",
    )
    issue = 48 + v
    extra_css = """
    blockquote.pc-quote {
      margin: 22px 0;
      padding: 18px 22px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      font-family: var(--font-display);
      font-size: 20px;
      line-height: 1.45;
      color: var(--ink);
    }
    """
    return _render_landing_split(
        title=f"Folio Quarterly — Issue {issue}",
        pal=pal,
        brand="Folio",
        nav=("Essays", "Archive", "About"),
        eyebrow=f"Issue No. {issue} — Autumn Print & Web",
        h1="Tools that age with quiet dignity",
        lead="An independent journal examining industrial craft, durable software architecture, and humane urban spaces.",
        cta_label="Subscribe Free",
        secondary_label="Read Essay",
        svg_kind="studio_plate",
        img_alt="Folio quarterly print issue geometric plate illustration",
        mid_html='<blockquote class="pc-quote">"Good instruments recede from view the moment your hands understand their weight."</blockquote>',
        cards=[
            ("Essay — 12 min", "The Quiet Revival of Paper Manuals", "Why physical field guides still outperform modal tooltips in critical work."),
            ("Interview — 8 min", "Type Foundries & Optical Sizing", "How subtle ink traps rescue small labels on high-density displays."),
            ("Field Note — 6 min", "Repairable Transit Signage", "Modular enamel boards that have survived sixty winters intact."),
        ],
        footer_note="Folio Press — Reader-supported essays delivered every Sunday.",
        v=v,
        extra_css=extra_css,
    )


def _tpl_education_course(v: int) -> str:
    pal = _Palette(
        "#f9f8fc", "#ffffff", "#efedf6", "#181624", "#49455c", "#3730a3", "#ffffff", "#d8d4e6",
    )
    pct = 55 + (v % 5) * 8
    img_uri = _make_svg("studio_plate", pal, v, width=640, height=400)
    extra_css = """
    .pc-progress-track {
      width: 100%;
      height: 12px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
      margin: 14px 0 6px;
    }
    .pc-progress-fill {
      height: 100%;
      background: var(--accent);
      border-radius: 999px;
    }
    """
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">Module 3 of 6 — Cohort {1 + v} — {pct}% complete</div>
        <h1>Visual systems &amp; layout geometry</h1>
        <p>Build responsive typography scales, resilient grid tracks, and verified accessibility checks from first principles.</p>
        <div class="pc-progress-track" role="progressbar" aria-valuenow="{pct}" aria-valuemin="0" aria-valuemax="100">
          <div class="pc-progress-fill" style="width: {pct}%;"></div>
        </div>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Continue Lesson</button>
          <a href="#syllabus" class="pc-btn-secondary">Syllabus</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Course module layout diagram">
      </div>
    </section>
    <div id="syllabus">
      {_cards_html([
          ("Lesson 3.1 — Done", "Fluid Grid Proportions", "Balancing readable measure with clean column cadence across breakpoints."),
          ("Lesson 3.2 — Next", "Luminance & Contrast Math", "Alpha-blended sRGB contrast calculations for layered surfaces."),
          ("Lesson 3.3 — Lab", "Automated Visual Tests", "Writing deterministic browser checks that catch regressions early."),
      ])}
    </div>
    """
    return _wrap_document(
        title="Coda Curriculum — Layout Systems",
        pal=pal,
        brand="Coda",
        nav_links=("Courses", "Labs", "Notes"),
        body_html=body,
        footer_note="Coda Open Curriculum — Self-paced interactive workshops.",
        extra_css=extra_css,
    )


def _tpl_architecture_studio(v: int) -> str:
    pal = _Palette(
        "#f7f7f5", "#ffffff", "#ecece8", "#121212", "#474745", "#121212", "#ffffff", "#d4d4ce",
        radius="4px",
        font_display="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    year = 2024 + (v % 3)
    return _render_landing_split(
        title="Basel Studio — Architecture",
        pal=pal,
        brand="Basel",
        nav=("Works", "Studio", "Press"),
        eyebrow=f"Selected commission — {year}",
        h1="Timber civic library & reading courtyard",
        lead="Cross-laminated spruce structure organized on a strict 1.2-meter structural bay for abundant northern daylight.",
        cta_label="Inquire Studio",
        secondary_label="Drawings",
        svg_kind="arch_elevation",
        img_alt="Swiss architectural elevation drawing of timber civic library",
        cards=[
            ("Area", "2,480 sq m", "Two public reading halls linked by an acoustic garden loggia."),
            ("Structure", "Local Spruce CLT", "Demountable steel connectors minimize embodied carbon by 44%."),
            ("Climate", "Passive Stack Vent", "Operable clerestory louvers cool the atrium without mechanical chillers."),
        ],
        footer_note="Basel Architectural Practice — Zurich & Portland.",
        v=v,
    )


def _tpl_bakery_preorder(v: int) -> str:
    pal = _Palette(
        "#faf6ee", "#ffffff", "#f0e7d6", "#231a14", "#54453a", "#9a3412", "#ffffff", "#dfd1bc",
        radius="10px",
    )
    pickup = f"Saturday, 08:{30 + (v % 3) * 10} AM — Bake #{14 + v}"
    return _render_landing_split(
        title="Crumb Hearth — Weekend Preorder",
        pal=pal,
        brand="Crumb",
        nav=("Loaves", "Flour", "Pickup"),
        eyebrow=f"Next bake — {pickup}",
        h1="Naturally leavened country loaves",
        lead="Stone-milled heritage wheat fermented 30 hours in cool cedar boxes and baked directly on hearth stone.",
        cta_label="Preorder Loaf",
        secondary_label="Bake Schedule",
        svg_kind="sourdough",
        img_alt="Scored artisan sourdough country boule on parchment",
        cards=[
            (f"${11.00 + (v % 4) * 0.5:.2f}", "Country Miche", "70% high-extraction wheat, 20% whole spelt, blistered caramelized crust."),
            ("$12.50", "Toasted Sesame", "Rolled in golden and black sesame seeds with tender open crumb."),
            ("$9.50", "Seeded Rye Tin", "Dense Nordic-style pan loaf with sunflower, flax, and cracked rye."),
        ],
        footer_note="Crumb Hearth Bakery — Milled fresh each Wednesday morning.",
        v=v,
    )


def _tpl_podcast_studio(v: int) -> str:
    pal = _Palette(
        "#f7f6f9", "#ffffff", "#eceaf2", "#181523", "#49445a", "#6d2859", "#ffffff", "#d8d3e4",
        radius="12px",
    )
    ep = 112 + v
    img_uri = _make_svg("waveform", pal, v, width=640, height=400)
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">Episode {ep} — 44 min</div>
        <h1>Designing interfaces that respect attention</h1>
        <p>A candid conversation on typography, tactile audio feedback, and removing dashboard clutter in modern tools.</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Play Episode</button>
          <a href="#chapters" class="pc-btn-secondary">Transcript</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Audio episode waveform player">
      </div>
    </section>
    <div id="chapters">
      {_cards_html([
          ("00:00 - 14:20", "Chapter 1: Optical Rhythm", "Why strict mathematical spacing sometimes needs visual correction."),
          ("14:20 - 31:05", "Chapter 2: Local-First Speed", "Cutting interaction latency below 100 milliseconds changes creative flow."),
          ("31:05 - 44:10", "Chapter 3: Listener Questions", "Auditing color contrast across dark and sunlit mobile screens."),
      ])}
    </div>
    """
    return _wrap_document(
        title=f"Sonor Studio — Episode {ep}",
        pal=pal,
        brand="Sonor",
        nav_links=("Shows", "Notes", "RSS"),
        body_html=body,
        footer_note="Sonor Audio — Ad-free episodes with full verbatim transcripts.",
    )


# ---------------------------------------------------------------------------
# 6 Hard Clean Negative Families (Zero False-Positive Calibration)
# ---------------------------------------------------------------------------


def _tpl_hardneg_dark_terminal(v: int) -> str:
    # Intentional obsidian CLI/observability surface (>= 7:1 contrast, ZERO neon glow!)
    pal = _Palette(
        bg="#0c0e12",
        surface="#131720",
        surface_alt="#1a202c",
        ink="#e6edf3",
        muted="#a7b4c6",
        accent="#34d399",
        accent_ink="#061a14",
        border="#2b3445",
        radius="8px",
        font_display="ui-monospace, 'Liberation Mono', 'DejaVu Sans Mono', monospace",
        font_body="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    p95 = 18 + (v % 5) * 3
    img_uri = _make_svg("terminal_hist", pal, v, width=640, height=400)
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">cluster: prod-eu-west — nominal</div>
        <h1>Real-time worker trace console</h1>
        <p>Deterministic latency histograms and structured kernel logs streamed over local unix sockets with zero sampling loss.</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Stream Logs</button>
          <a href="#nodes" class="pc-btn-secondary">Inspect Queue</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Obsidian worker latency histogram">
      </div>
    </section>
    <pre class="pc-code"><code>[ok] worker-01 ready  p50=9.4ms  p95={p95}.2ms  rss={304 + v * 4}MiB
[ok] worker-02 ready  p50=9.8ms  p95={p95 + 1}.0ms  rss={300 + v * 4}MiB
[ok] route-guard active: 0 external requests permitted</code></pre>
    <div id="nodes">
      {_cards_html([
          ("Node 01", "Queue Depth: 0", "Zero dropped spans across the last 24 hours of continuous load."),
          ("Node 02", f"P95: {p95}.2 ms", "Warm page reuse avoids cold Chromium bootstrap overhead."),
          ("Node 03", "Memory: 1.2 GiB", "Predictable flat RSS profile with automatic worker recycling."),
      ])}
    </div>
    """
    return _wrap_document(
        title="Obsid CLI Observability",
        pal=pal,
        brand="Obsid",
        nav_links=("Logs", "Nodes", "Traces"),
        body_html=body,
        footer_note="Obsid Telemetry — High-contrast obsidian console mode.",
    )


def _tpl_hardneg_dense_fin_grid(v: int) -> str:
    # Intentional dense institutional trading grid with tabular-nums & td ellipsis!
    pal = _Palette(
        bg="#f8fafc",
        surface="#ffffff",
        surface_alt="#edf2f7",
        ink="#0f172a",
        muted="#475569",
        accent="#0f4c5c",
        accent_ink="#ffffff",
        border="#cbd5e1",
        radius="6px",
        font_display="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    img_uri = _make_svg("bar_chart", pal, v, width=640, height=400)
    extra_css = """
    table.pc-fin-grid th, table.pc-fin-grid td {
      padding: 10px 12px;
      font-size: 13.5px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    table.pc-fin-grid td.num, table.pc-fin-grid th.num {
      text-align: right;
      font-variant-numeric: tabular-nums;
    }
    """
    rows = [
        ("UST-2Y", "US Treasury 2-Year Note Benchmark Series", f"{99.42 + v * 0.03:.2f}", "+0.14%"),
        ("IG-CORP", "Investment Grade Municipal Infrastructure Bond", f"{101.85 - v * 0.04:.2f}", "+0.08%"),
        ("NORD-EQ", "Nordic Industrial Robotics Equity Index", f"{248.10 + v * 0.65:.2f}", "+1.22%"),
        ("EUR-CASH", "Eurozone Overnight Liquidity Reserve Fund", f"{100.04 + v * 0.01:.2f}", "+0.02%"),
    ]
    tr_html = "".join(
        f'<tr><td><strong>{t}</strong></td><td title="{escape(desc)}">{escape(desc)}</td>'
        f'<td class="num">{px}</td><td class="num">{chg}</td></tr>'
        for t, desc, px, chg in rows
    )
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">Institutional desk — T+1 settlement</div>
        <h1>Multi-asset position blotter</h1>
        <p>Compact tabular pricing grid with aligned decimals and single-line instrument truncation for rapid desk scanning.</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Export Positions</button>
          <a href="#blotter" class="pc-btn-secondary">Risk Limits</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Sector allocation breakdown chart">
      </div>
    </section>
    <div id="blotter" class="pc-table-wrap">
      <table class="pc-table pc-fin-grid">
        <thead>
          <tr>
            <th style="width: 22%;">Ticker</th>
            <th style="width: 42%;">Instrument</th>
            <th class="num" style="width: 18%;">Mark</th>
            <th class="num" style="width: 18%;">Day</th>
          </tr>
        </thead>
        <tbody>{tr_html}</tbody>
      </table>
    </div>
    {_cards_html([
        ("NAV", f"${142.8 + v * 1.1:.1f}M", "Intraday mark-to-market across four custodial accounts."),
        ("Duration", "2.45 yrs", "Weighted fixed-income sensitivity strictly inside mandate band."),
        ("Liquidity", "94.2% T+1", "Immediate cash buffer exceeds quarterly redemption stress floor."),
    ])}
    """
    return _wrap_document(
        title="Meridian Institutional Grid",
        pal=pal,
        brand="Meridian",
        nav_links=("Desk", "Risk", "Audit"),
        body_html=body,
        footer_note="Meridian Capital Operations — Tabular precision mode.",
        extra_css=extra_css,
    )


def _tpl_hardneg_editorial_serif(v: int) -> str:
    # Dramatic 64px display serif headline with tight display tracking on H1 ONLY;
    # body stays 16px / 1.55 / 0em on a structured 2-column broadsheet layout.
    pal = _Palette(
        bg="#f9f6ef",
        surface="#ffffff",
        surface_alt="#efe9dc",
        ink="#141210",
        muted="#464038",
        accent="#141210",
        accent_ink="#ffffff",
        border="#cfc5b3",
        radius="4px",
        font_display="Georgia, 'Liberation Serif', 'Times New Roman', serif",
    )
    extra_css = """
    h1.pc-broadsheet-h1 {
      font-size: 64px;
      line-height: 1.04;
      letter-spacing: -0.03em;
      margin: 0 0 18px;
    }
    .pc-broadsheet-cols {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 28px;
      padding: 22px 0;
      border-top: 2px solid var(--ink);
      border-bottom: 1px solid var(--border);
      margin-bottom: 28px;
    }
    @media (max-width: 768px) {
      h1.pc-broadsheet-h1 {
        font-size: 36px;
        line-height: 1.08;
        letter-spacing: -0.02em;
      }
      .pc-broadsheet-cols {
        grid-template-columns: 1fr;
        gap: 16px;
      }
    }
    """
    edition = 190 + v
    img_uri = _make_svg("arch_elevation", pal, v, width=640, height=400)
    body = f"""
    <section>
      <div class="pc-eyebrow">The Architecture Review — Edition {edition}</div>
      <h1 class="pc-broadsheet-h1">Granite, Light &amp; Civic Permanence</h1>
      <div class="pc-broadsheet-cols">
        <div>
          <p>Public halls built with thick thermal mass and generous daylight apertures outlast stylistic cycles by centuries. Craft begins where ornament ends.</p>
          <div class="pc-actions">
            <button type="button" class="pc-btn-primary" data-primary-cta="true">Read Full Monograph</button>
            <a href="#essays" class="pc-btn-secondary">Print Edition</a>
          </div>
        </div>
        <div>
          <p>In this seasonal dossier, three structural engineers examine stone joinery, acoustic plaster vaults, and timber trusses engineered for hundred-year service.</p>
          <p>Photographed on medium-format film across northern maritime towns without artificial lighting.</p>
        </div>
      </div>
      <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Broadsheet architectural section plate">
    </section>
    <div id="essays">
      {_cards_html([
          ("Part I", "Daylight Ratios", "Measuring window-to-floor proportions across twelve historic reading rooms."),
          ("Part II", "Load-Bearing Stone", "Dry-stacked masonry assemblies that flex safely across freeze cycles."),
          ("Part III", "Acoustic Calm", "How lime plaster and timber baffles quiet echoes in grand halls."),
      ])}
    </div>
    """
    return _wrap_document(
        title="Gazette Broadsheet",
        pal=pal,
        brand="Gazette",
        nav_links=("Issue", "Books", "Index"),
        body_html=body,
        footer_note="The Civic Gazette — Set in classic serif broadsheet measure.",
        extra_css=extra_css,
    )


def _tpl_hardneg_vivid_luxury(v: int) -> str:
    # Bold monochromatic deep burgundy/crimson palette (#3b0a18) with ivory ink (#fdf2f4)
    # and champagne accent (#f4c49c), >= 8:1 contrast everywhere, zero slop!
    pal = _Palette(
        bg="#3b0a18",
        surface="#4b1021",
        surface_alt="#591529",
        ink="#fdf2f4",
        muted="#f2cdd6",
        accent="#f4c49c",
        accent_ink="#2b0711",
        border="#78283f",
        radius="10px",
        font_display="Georgia, 'Liberation Serif', 'Times New Roman', serif",
    )
    harvest = 2022 + (v % 4)
    return _render_landing_split(
        title=f"Velour Cellars — Vintage {harvest}",
        pal=pal,
        brand="Velour",
        nav=("Cellar", "Tasting", "Salon"),
        eyebrow=f"Single-vineyard allocation — {harvest}",
        h1="Velvet depth bottled from high limestone slopes",
        lead="Hand-harvested at dawn in small crates and aged twenty-two months in seasoned French oak barrels.",
        cta_label="Request Allocation",
        secondary_label="Tasting Notes",
        svg_kind="luxury_arch",
        img_alt="Deep burgundy and champagne arched cellar emblem",
        cards=[
            ("Terroir", "Chalk & Iron Clay", "Cool evening winds preserve natural acidity across dry summer weeks."),
            ("Cellaring", "22 Months Neutral Oak", "Fine-grained tannin frame built to evolve gracefully over fifteen years."),
            ("Release", f"{420 + v * 15} Numbered Cases", "Shipped in temperature-controlled wood cases each November."),
        ],
        footer_note="Maison Velour — Private cellar releases by seasonal registry.",
        v=v,
    )


def _tpl_hardneg_code_diff(v: int) -> str:
    # High-contrast dark code review diff workspace with clean green/red line gutters.
    pal = _Palette(
        bg="#11151c",
        surface="#171d27",
        surface_alt="#1f2735",
        ink="#edf2f7",
        muted="#b6c2d4",
        accent="#34d399",
        accent_ink="#062016",
        border="#2f3b4f",
        radius="8px",
        font_display="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    pr_num = 842 + v
    img_uri = _make_svg("diff_summary", pal, v, width=640, height=400)
    extra_css = """
    .pc-diff-box {
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow-x: auto;
      background: var(--surface);
      margin: 20px 0;
      font-family: var(--font-mono);
      font-size: 13.5px;
      line-height: 1.6;
    }
    .pc-diff-line {
      display: grid;
      grid-template-columns: 44px minmax(0, 1fr);
      padding: 3px 12px;
      white-space: pre;
    }
    .pc-diff-del { background: #3b171d; color: #fecaca; }
    .pc-diff-add { background: #123123; color: #bbf7d0; }
    .pc-diff-ctx { background: var(--surface); color: var(--ink); }
    """
    body = f"""
    <section class="pc-hero-split">
      <div>
        <div class="pc-eyebrow">Pull Request #{pr_num} — 2 files changed</div>
        <h1>Enforce offline route guard on worker respawn</h1>
        <p>Re-attaches the strict network block handler whenever a Chromium context recovers from a page crash.</p>
        <div class="pc-actions">
          <button type="button" class="pc-btn-primary" data-primary-cta="true">Approve PR</button>
          <a href="#diff" class="pc-btn-secondary">View Checks</a>
        </div>
      </div>
      <div>
        <img class="pc-visual" src="{img_uri}" width="640" height="400" alt="Pull request line additions and deletions chart">
      </div>
    </section>
    <section id="diff" class="pc-diff-box" aria-label="Code diff">
      <div class="pc-diff-line pc-diff-ctx"><span> 84</span><span>def _create_viewport(self, viewport: str) -&gt; None:</span></div>
      <div class="pc-diff-line pc-diff-del"><span>-85</span><span>    page = self.browser.new_page(viewport=spec)</span></div>
      <div class="pc-diff-line pc-diff-add"><span>+85</span><span>    ctx = self.browser.new_context(viewport=spec)</span></div>
      <div class="pc-diff-line pc-diff-add"><span>+86</span><span>    ctx.route("**/*", _offline_route_guard)</span></div>
      <div class="pc-diff-line pc-diff-add"><span>+87</span><span>    page = ctx.new_page()</span></div>
    </section>
    {_cards_html([
        ("Unit Tests", "42 / 42 Passing", "Verified crash recovery and offline blocking across all 4 workers."),
        ("Static Typing", "0 Warnings", "Strict type annotations verified across pool and runtime modules."),
        ("Coverage", "96.4% Lines", "Covers timeout recycle, page close recovery, and clean teardown."),
    ])}
    """
    return _wrap_document(
        title=f"Patch Review — PR #{pr_num}",
        pal=pal,
        brand="Patch",
        nav_links=("Diff", "Checks", "Files"),
        body_html=body,
        footer_note="Patch Code Review — Deterministic CI gates verified.",
        extra_css=extra_css,
    )


def _tpl_hardneg_compact_mobile_finance(v: int) -> str:
    # Compact dark-slate mobile portfolio app with 48x48px bottom tabs, sparkline SVG, high-contrast KPIs.
    pal = _Palette(
        bg="#0f1720",
        surface="#172230",
        surface_alt="#202e40",
        ink="#f1f5f9",
        muted="#b6c6d9",
        accent="#38bdf8",
        accent_ink="#081c29",
        border="#30435a",
        radius="14px",
        font_display="-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif",
    )
    total = 84_620 + v * 1_450
    img_uri = _make_svg("sparkline", pal, v, width=640, height=240)
    extra_css = """
    main.pc-main { max-width: 760px; padding-bottom: 112px; }
    footer.pc-footer { max-width: 760px; padding-bottom: 112px; }
    .pc-bottom-nav {
      position: fixed;
      left: 0;
      right: 0;
      bottom: 0;
      z-index: 30;
      background: var(--surface);
      border-top: 1px solid var(--border);
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      padding: 8px 12px;
      gap: 6px;
    }
    .pc-bottom-nav a {
      min-height: 52px;
      min-width: 52px;
      display: flex;
      align-items: center;
      justify-content: center;
      text-decoration: none;
      font-size: 13px;
      font-weight: 700;
      color: var(--ink);
      border-radius: 10px;
    }
    .pc-bottom-nav a.is-current {
      background: var(--accent);
      color: var(--accent-ink);
    }
    """
    body = f"""
    <section>
      <div class="pc-eyebrow">Portfolio balance — tabular live view</div>
      <h1>${total:,.2f}</h1>
      <p>+$1,{240 + v * 35} (+1.5%) over the past 30 days across index equities and short-term treasury bills.</p>
      <div class="pc-actions">
        <button type="button" class="pc-btn-primary" data-primary-cta="true">Rebalance Now</button>
        <a href="#holdings" class="pc-btn-secondary">Deposit</a>
      </div>
      <div style="margin-top: 20px;">
        <img class="pc-visual" src="{img_uri}" width="640" height="240" alt="30-day portfolio sparkline performance">
      </div>
    </section>
    <div id="holdings">
      {_cards_html([
          ("58% Weight", "Global Index Fund", f"${int(total * 0.58):,} — 0.04% expense ratio, automatic dividend reinvest."),
          ("28% Weight", "Treasury Bill Ladder", f"${int(total * 0.28):,} — 4.90% annualized yield maturing monthly."),
          ("14% Weight", "Cash Sweep Reserve", f"${int(total * 0.14):,} — Instant settlement liquidity with zero lockup."),
      ])}
    </div>
    """
    bottom_nav = """
    <div class="pc-bottom-nav" role="tablist" aria-label="Portfolio tabs">
      <a href="#top" role="tab" class="is-current">Home</a>
      <a href="#holdings" role="tab">Assets</a>
      <a href="#holdings" role="tab">Orders</a>
      <a href="#holdings" role="tab">Vault</a>
    </div>
    """
    return _wrap_document(
        title="Vault Mobile Portfolio",
        pal=pal,
        brand="Vault",
        nav_links=("Home", "Assets", "Cash"),
        body_html=body,
        footer_note="Vault Portfolio — Compact dark-slate financial view.",
        extra_css=extra_css,
        after_footer_html=bottom_nav,
    )


# ---------------------------------------------------------------------------
# Registry & Public Helpers
# ---------------------------------------------------------------------------

TEMPLATE_FAMILIES: tuple[TemplateFamily, ...] = (
    # 18 Standard Clean Craft Families
    TemplateFamily(
        family_id="synth_saas_pricing",
        domain="saas",
        is_hard_negative=False,
        palette_mode="warm_light",
        archetype="landing_page",
        title="Warm Alabaster SaaS Pricing",
        description="Warm paper SaaS hero and pricing grid with amber accents.",
        render_fn=_tpl_saas_pricing,
    ),
    TemplateFamily(
        family_id="synth_ecom_pdp",
        domain="ecommerce",
        is_hard_negative=False,
        palette_mode="warm_light",
        archetype="ecommerce_pdp",
        title="Minimal Ceramics E-Commerce PDP",
        description="Clean stoneware product page with size picker and studio SVG.",
        render_fn=_tpl_ecom_pdp,
    ),
    TemplateFamily(
        family_id="synth_fintech_ledger",
        domain="fintech",
        is_hard_negative=False,
        palette_mode="light",
        archetype="dashboard",
        title="Sunlit Treasury Ledger",
        description="Clean invoice and treasury workspace with KPI strip and ledger rows.",
        render_fn=_tpl_fintech_ledger,
    ),
    TemplateFamily(
        family_id="synth_dev_docs",
        domain="developer_tools",
        is_hard_negative=False,
        palette_mode="light",
        archetype="docs",
        title="API Documentation Workspace",
        description="Two-column developer docs with sidebar nav and code sample.",
        render_fn=_tpl_dev_docs,
    ),
    TemplateFamily(
        family_id="synth_mobile_consumer",
        domain="consumer_wellness",
        is_hard_negative=False,
        palette_mode="light",
        archetype="mobile_app",
        title="Calm Mobile Habit App",
        description="Mobile-first habit app with 48px+ bottom tabs and generous clearance.",
        render_fn=_tpl_mobile_consumer,
    ),
    TemplateFamily(
        family_id="synth_analytics_dash",
        domain="analytics",
        is_hard_negative=False,
        palette_mode="light",
        archetype="dashboard",
        title="Crisp Product Analytics Dashboard",
        description="SaaS telemetry dashboard with inline SVG bar chart and metric tiles.",
        render_fn=_tpl_analytics_dash,
    ),
    TemplateFamily(
        family_id="synth_settings_forms",
        domain="workspace_settings",
        is_hard_negative=False,
        palette_mode="light",
        archetype="settings",
        title="Account & Billing Settings Workspace",
        description="Aligned accessible form workspace with sidebar nav and save CTA.",
        render_fn=_tpl_settings_forms,
    ),
    TemplateFamily(
        family_id="synth_hardware_showcase",
        domain="hardware",
        is_hard_negative=False,
        palette_mode="light",
        archetype="landing_page",
        title="Industrial Hardware Launch Page",
        description="Matte aluminum acoustic monitor launch page with editorial copy.",
        render_fn=_tpl_hardware_showcase,
    ),
    TemplateFamily(
        family_id="synth_hospitality_booking",
        domain="hospitality",
        is_hard_negative=False,
        palette_mode="warm_light",
        archetype="landing_page",
        title="Boutique Coastal Hotel Booking",
        description="Coastal hotel hero with date/guest selector bar and architectural SVG.",
        render_fn=_tpl_hospitality_booking,
    ),
    TemplateFamily(
        family_id="synth_community_forum",
        domain="community",
        is_hard_negative=False,
        palette_mode="light",
        archetype="web_app",
        title="Engineering Discussion Forum",
        description="Calm engineering discussion feed with filter tabs and thread cards.",
        render_fn=_tpl_community_forum,
    ),
    TemplateFamily(
        family_id="synth_clinical_portal",
        domain="healthcare",
        is_hard_negative=False,
        palette_mode="light",
        archetype="web_app",
        title="Serene Clinical Care Portal",
        description="Appointment and lab care portal with calm teal hierarchy.",
        render_fn=_tpl_clinical_portal,
    ),
    TemplateFamily(
        family_id="synth_climate_telemetry",
        domain="climate",
        is_hard_negative=False,
        palette_mode="light",
        archetype="dashboard",
        title="Environmental Sensor Telemetry",
        description="Watershed sensor dashboard with multi-series SVG line chart.",
        render_fn=_tpl_climate_telemetry,
    ),
    TemplateFamily(
        family_id="synth_logistics_fleet",
        domain="logistics",
        is_hard_negative=False,
        palette_mode="light",
        archetype="dashboard",
        title="Freight Route & Fleet Dispatch",
        description="Cold-chain route map overview with structured corridor cards.",
        render_fn=_tpl_logistics_fleet,
    ),
    TemplateFamily(
        family_id="synth_editorial_newsletter",
        domain="media",
        is_hard_negative=False,
        palette_mode="warm_light",
        archetype="editorial",
        title="Literary Magazine Issue Cover",
        description="Warm editorial essay cover with display serif and pull quote.",
        render_fn=_tpl_editorial_newsletter,
    ),
    TemplateFamily(
        family_id="synth_education_course",
        domain="education",
        is_hard_negative=False,
        palette_mode="light",
        archetype="web_app",
        title="Interactive Course Syllabus",
        description="Course module overview with progress bar and lesson cards.",
        render_fn=_tpl_education_course,
    ),
    TemplateFamily(
        family_id="synth_architecture_studio",
        domain="architecture",
        is_hard_negative=False,
        palette_mode="light",
        archetype="editorial",
        title="Swiss Grid Architecture Portfolio",
        description="Swiss typographic studio portfolio with SVG architectural elevation.",
        render_fn=_tpl_architecture_studio,
    ),
    TemplateFamily(
        family_id="synth_bakery_preorder",
        domain="food_retail",
        is_hard_negative=False,
        palette_mode="warm_light",
        archetype="landing_page",
        title="Artisan Sourdough Preorder",
        description="Warm parchment bakery storefront with terracotta CTA and loaf cards.",
        render_fn=_tpl_bakery_preorder,
    ),
    TemplateFamily(
        family_id="synth_podcast_studio",
        domain="audio_media",
        is_hard_negative=False,
        palette_mode="light",
        archetype="web_app",
        title="Audio Episode Library",
        description="Clean podcast player page with inline SVG waveform and chapters.",
        render_fn=_tpl_podcast_studio,
    ),
    # 6 Hard Clean Negative Families
    TemplateFamily(
        family_id="synth_hardneg_dark_terminal",
        domain="observability",
        is_hard_negative=True,
        palette_mode="dark",
        archetype="dashboard",
        title="High-Contrast Obsidian Terminal",
        description="Dark observability console with emerald accents and zero neon glow.",
        render_fn=_tpl_hardneg_dark_terminal,
    ),
    TemplateFamily(
        family_id="synth_hardneg_dense_fin_grid",
        domain="institutional_finance",
        is_hard_negative=True,
        palette_mode="light",
        archetype="data_grid",
        title="Dense Institutional Financial Grid",
        description="Tabular-nums portfolio blotter with intentional td ellipsis.",
        render_fn=_tpl_hardneg_dense_fin_grid,
    ),
    TemplateFamily(
        family_id="synth_hardneg_editorial_serif",
        domain="publishing",
        is_hard_negative=True,
        palette_mode="warm_light",
        archetype="editorial",
        title="Dramatic Editorial Broadsheet",
        description="64px tight-tracked display serif headline paired with neutral body prose.",
        render_fn=_tpl_hardneg_editorial_serif,
    ),
    TemplateFamily(
        family_id="synth_hardneg_vivid_luxury",
        domain="luxury_editorial",
        is_hard_negative=True,
        palette_mode="vivid",
        archetype="landing_page",
        title="Monochromatic Deep Burgundy Luxury",
        description="Saturated crimson-burgundy palette with champagne accent and >=8:1 contrast.",
        render_fn=_tpl_hardneg_vivid_luxury,
    ),
    TemplateFamily(
        family_id="synth_hardneg_code_diff",
        domain="developer_tools",
        is_hard_negative=True,
        palette_mode="dark",
        archetype="web_app",
        title="High-Contrast Code Review Diff",
        description="Dark code review diff view with green/red line gutters.",
        render_fn=_tpl_hardneg_code_diff,
    ),
    TemplateFamily(
        family_id="synth_hardneg_compact_mobile_finance",
        domain="mobile_finance",
        is_hard_negative=True,
        palette_mode="dark",
        archetype="mobile_app",
        title="Compact Dark-Slate Mobile Portfolio",
        description="Dark-slate mobile finance app with 48px+ bottom tabs and sparkline.",
        render_fn=_tpl_hardneg_compact_mobile_finance,
    ),
)

TEMPLATE_MAP: dict[str, TemplateFamily] = {
    fam.family_id: fam for fam in TEMPLATE_FAMILIES
}

STANDARD_FAMILIES: tuple[TemplateFamily, ...] = tuple(
    fam for fam in TEMPLATE_FAMILIES if not fam.is_hard_negative
)

HARD_NEGATIVE_FAMILIES: tuple[TemplateFamily, ...] = tuple(
    fam for fam in TEMPLATE_FAMILIES if fam.is_hard_negative
)


def get_template(family_id: str) -> TemplateFamily:
    """Look up a ``TemplateFamily`` by its canonical ``family_id``."""
    fam = TEMPLATE_MAP.get(family_id)
    if fam is None:
        raise KeyError(f"Unknown template family_id: {family_id!r}")
    return fam


def list_templates(include_hard_negatives: bool = True) -> list[TemplateFamily]:
    """Return all registered template families, optionally excluding hard negatives."""
    if include_hard_negatives:
        return list(TEMPLATE_FAMILIES)
    return list(STANDARD_FAMILIES)


def render_template(family_id: str, seed_variant: int = 0) -> str:
    """Render deterministic standalone HTML for ``family_id`` and ``seed_variant``."""
    return get_template(family_id).render_html(seed_variant=seed_variant)
