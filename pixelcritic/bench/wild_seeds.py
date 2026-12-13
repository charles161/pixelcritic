# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Open-source realistic & responsive-stress HTML wild UI seed library (12 families).

Provides 12 Apache-2.0 multi-domain realistic web UI layouts exhibiting organic
real-world layout, accessibility, responsive, and visual-craft bugs across
desktop (1440x900) and mobile (390x844) viewports. Every family supports at
least 20 distinct deterministic variants (held-out bench families support 50
visually distinct layout/theme variants) and renders completely offline with
inline SVG visuals and system font stacks.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from html import escape
from typing import Callable


@dataclass(frozen=True)
class WildSeedFamily:
    """Metadata and deterministic HTML renderer for one open-source wild UI family."""

    family_id: str
    domain: str
    archetype: str
    title: str
    description: str
    expected_categories: tuple[str, ...]
    render_fn: Callable[[int], str] = field(repr=False)
    num_variants: int = 20

    def render_html(self, variant: int = 0) -> str:
        """Render deterministic standalone HTML for ``variant``."""
        return self.render_fn(abs(int(variant)) % self.num_variants)


@dataclass(frozen=True)
class _WildPalette:
    bg: str
    surface: str
    surface_alt: str
    ink: str
    muted: str
    low_contrast: str
    accent: str
    accent_ink: str
    border: str
    font_head: str
    font_body: str
    is_dark: bool = False


_LIGHT_PALETTES: tuple[_WildPalette, ...] = (
    _WildPalette(
        bg="#f8f7f4",
        surface="#ffffff",
        surface_alt="#efede6",
        ink="#171717",
        muted="#4a4a46",
        low_contrast="#cbc8be",
        accent="#14532d",
        accent_ink="#ffffff",
        border="#dad6ca",
        font_head="Georgia, 'Liberation Serif', serif",
        font_body="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
    ),
    _WildPalette(
        bg="#f4f6f8",
        surface="#ffffff",
        surface_alt="#e7ecf1",
        ink="#0f172a",
        muted="#475569",
        low_contrast="#c4ced8",
        accent="#0f4c5c",
        accent_ink="#ffffff",
        border="#cbd5e1",
        font_head="-apple-system, BlinkMacSystemFont, 'DejaVu Sans', sans-serif",
        font_body="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
    ),
    _WildPalette(
        bg="#faf5ef",
        surface="#fffdf9",
        surface_alt="#f1e6d8",
        ink="#231810",
        muted="#5b4636",
        low_contrast="#d4c4b4",
        accent="#9a3412",
        accent_ink="#ffffff",
        border="#dfd0be",
        font_head="Georgia, 'Times New Roman', serif",
        font_body="'Liberation Sans', 'DejaVu Sans', sans-serif",
    ),
    _WildPalette(
        bg="#f5f6f2",
        surface="#ffffff",
        surface_alt="#e8ece2",
        ink="#1a241b",
        muted="#48574a",
        low_contrast="#c5cec3",
        accent="#365314",
        accent_ink="#ffffff",
        border="#cfd7c8",
        font_head="Georgia, 'Liberation Serif', serif",
        font_body="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
    ),
    _WildPalette(
        bg="#f7f5f7",
        surface="#ffffff",
        surface_alt="#ece7ed",
        ink="#1f1622",
        muted="#55455a",
        low_contrast="#cfc4d2",
        accent="#7c2d12",
        accent_ink="#ffffff",
        border="#d9d0dc",
        font_head="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
        font_body="-apple-system, BlinkMacSystemFont, 'DejaVu Sans', sans-serif",
    ),
    _WildPalette(
        bg="#f2f7f6",
        surface="#ffffff",
        surface_alt="#e1eeec",
        ink="#0f2321",
        muted="#3d5754",
        low_contrast="#bfd2cf",
        accent="#115e59",
        accent_ink="#ffffff",
        border="#c7dbd8",
        font_head="Georgia, 'Liberation Serif', serif",
        font_body="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
    ),
    _WildPalette(
        bg="#fbf8f1",
        surface="#ffffff",
        surface_alt="#f2ead9",
        ink="#241e14",
        muted="#5b503e",
        low_contrast="#d7ccb8",
        accent="#78350f",
        accent_ink="#ffffff",
        border="#e2d6bf",
        font_head="Georgia, 'Times New Roman', serif",
        font_body="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
    ),
    _WildPalette(
        bg="#f5f5f4",
        surface="#ffffff",
        surface_alt="#e7e5e4",
        ink="#1c1917",
        muted="#44403c",
        low_contrast="#c7c3bf",
        accent="#292524",
        accent_ink="#ffffff",
        border="#d6d3d1",
        font_head="-apple-system, BlinkMacSystemFont, 'DejaVu Sans', sans-serif",
        font_body="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
    ),
)

_DARK_PALETTES: tuple[_WildPalette, ...] = (
    _WildPalette(
        bg="#111418",
        surface="#1a1f26",
        surface_alt="#232a34",
        ink="#f1f5f9",
        muted="#cbd5e1",
        low_contrast="#343e4c",
        accent="#10b981",
        accent_ink="#041c14",
        border="#2e3744",
        font_head="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
        font_body="-apple-system, BlinkMacSystemFont, 'DejaVu Sans', sans-serif",
        is_dark=True,
    ),
    _WildPalette(
        bg="#141210",
        surface="#1f1c19",
        surface_alt="#2a2520",
        ink="#f5f0e8",
        muted="#d6ccc0",
        low_contrast="#3f3831",
        accent="#f59e0b",
        accent_ink="#1f1302",
        border="#3a332c",
        font_head="Georgia, 'Liberation Serif', serif",
        font_body="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
        is_dark=True,
    ),
    _WildPalette(
        bg="#0f1716",
        surface="#162220",
        surface_alt="#1e2e2b",
        ink="#ecfdf5",
        muted="#b7ddd3",
        low_contrast="#2d443f",
        accent="#2dd4bf",
        accent_ink="#05211d",
        border="#2b3f3b",
        font_head="-apple-system, BlinkMacSystemFont, 'DejaVu Sans', sans-serif",
        font_body="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
        is_dark=True,
    ),
    _WildPalette(
        bg="#16141a",
        surface="#201d26",
        surface_alt="#2b2733",
        ink="#f4f2f7",
        muted="#cfc8db",
        low_contrast="#403a4c",
        accent="#fb923c",
        accent_ink="#1c0d03",
        border="#383244",
        font_head="-apple-system, BlinkMacSystemFont, 'Liberation Sans', sans-serif",
        font_body="-apple-system, BlinkMacSystemFont, 'DejaVu Sans', sans-serif",
        is_dark=True,
    ),
)

_ALL_PALETTES: tuple[_WildPalette, ...] = _LIGHT_PALETTES + _DARK_PALETTES


def _svg_uri(svg: str) -> str:
    raw = base64.b64encode(svg.strip().encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{raw}"


def _chart_svg(pal: _WildPalette, v: int, kind: str = "bars") -> str:
    """Create distinct offline inline SVG charts/illustrations parameterized by variant."""
    bg = pal.surface_alt
    fg = pal.ink
    acc = pal.accent
    bd = pal.border
    if kind == "line":
        pts = [(48 + i * 76, 300 - ((v * 37 + i * 53 + (i % 3) * 31) % 210)) for i in range(8)]
        poly = " ".join(f"{x},{y}" for x, y in pts)
        area = f"48,330 {poly} {pts[-1][0]},330"
        circles = "".join(
            f'<circle cx="{x}" cy="{y}" r="6" fill="{pal.surface}" stroke="{acc}" stroke-width="3"/>'
            for x, y in pts
        )
        grid = "".join(
            f'<line x1="40" y1="{y}" x2="600" y2="{y}" stroke="{bd}" stroke-width="1.2"/>'
            for y in (72, 136, 200, 264, 330)
        )
        inner = (
            f'<rect x="16" y="16" width="608" height="368" rx="14" fill="{pal.surface}" stroke="{bd}" stroke-width="1.5"/>'
            f"{grid}"
            f'<polygon points="{area}" fill="{acc}" opacity="0.24"/>'
            f'<polyline points="{poly}" fill="none" stroke="{acc}" stroke-width="4" stroke-linejoin="round"/>'
            f"{circles}"
        )
    elif kind == "photo":
        cx = 140 + (v * 53) % 360
        cy = 110 + (v * 31) % 120
        sky = pal.ink if v % 2 == 0 else bg
        hill_a = acc if v % 3 == 0 else fg
        inner = (
            f'<rect x="0" y="0" width="640" height="240" fill="{sky}" opacity="0.88"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{40 + (v % 5) * 10}" fill="{acc}" opacity="0.92"/>'
            f'<path d="M 0 250 L {120 + (v * 17) % 100} 150 L 330 238 L {440 + (v * 19) % 90} 140 L 640 242 L 640 400 L 0 400 Z" fill="{hill_a}" opacity="0.48"/>'
            f'<path d="M 0 302 L 210 218 L 410 288 L 640 212 L 640 400 L 0 400 Z" fill="{fg}" opacity="0.65"/>'
            f'<rect x="44" y="316" width="{160 + (v * 23) % 140}" height="18" rx="9" fill="{pal.surface}" opacity="0.92"/>'
        )
    elif kind == "rings":
        cx = 220 + (v % 3) * 90
        r1 = 96 + (v % 4) * 12
        inner = (
            f'<rect x="18" y="18" width="604" height="364" rx="16" fill="{pal.surface}" stroke="{bd}" stroke-width="1.5"/>'
            f'<circle cx="{cx}" cy="200" r="{r1}" fill="none" stroke="{bd}" stroke-width="22"/>'
            f'<circle cx="{cx}" cy="200" r="{r1}" fill="none" stroke="{acc}" stroke-width="22" '
            f'stroke-dasharray="{220 + (v * 43) % 340} 700" stroke-linecap="round"/>'
            f'<circle cx="{cx}" cy="200" r="{r1 - 44}" fill="{fg}" opacity="0.16"/>'
            f'<rect x="430" y="96" width="144" height="24" rx="6" fill="{fg}" opacity="0.72"/>'
            f'<rect x="430" y="142" width="112" height="18" rx="6" fill="{acc}" opacity="0.82"/>'
            f'<rect x="430" y="182" width="132" height="18" rx="6" fill="{bd}"/>'
            f'<rect x="430" y="222" width="96" height="18" rx="6" fill="{fg}" opacity="0.4"/>'
        )
    elif kind == "blocks":
        tiles = []
        for r in range(3):
            for c in range(4):
                x = 46 + c * 140
                y = 52 + r * 102
                strong = ((r * 4 + c + v) % 3) == 0
                fill = acc if ((r * 4 + c + v) % 5) == 0 else (fg if strong else pal.surface)
                op = "0.88" if strong or ((r * 4 + c + v) % 5) == 0 else "1.0"
                tiles.append(
                    f'<rect x="{x}" y="{y}" width="122" height="84" rx="10" fill="{fill}" opacity="{op}" stroke="{bd}" stroke-width="1.5"/>'
                )
        inner = (
            f'<rect x="16" y="16" width="608" height="368" rx="14" fill="{bg}" stroke="{bd}" stroke-width="1.5"/>'
            + "".join(tiles)
        )
    elif kind == "grid_map":
        nodes = [
            (88 + (i % 4) * 148, 96 + (i // 4) * 146 + ((v * 3 + i) % 3) * 18)
            for i in range(8)
        ]
        lines = "".join(
            f'<line x1="{nodes[i][0]}" y1="{nodes[i][1]}" x2="{nodes[(i + 1) % 8][0]}" y2="{nodes[(i + 1) % 8][1]}" '
            f'stroke="{acc if i % 2 == 0 else fg}" stroke-width="3.5" opacity="0.75"/>'
            for i in range(7)
        )
        dots = "".join(
            f'<circle cx="{x}" cy="{y}" r="{18 if idx == v % 8 else 11}" '
            f'fill="{acc if idx == v % 8 else fg}" opacity="{0.95 if idx == v % 8 else 0.55}"/>'
            for idx, (x, y) in enumerate(nodes)
        )
        inner = (
            f'<rect x="18" y="18" width="604" height="364" rx="14" fill="{pal.surface}" stroke="{bd}" stroke-width="1.5"/>'
            f"{lines}{dots}"
        )
    else:
        bars = "".join(
            f'<rect x="{52 + i * 68}" y="{328 - (64 + ((v * 41 + i * 53) % 210))}" '
            f'width="44" height="{64 + ((v * 41 + i * 53) % 210)}" rx="6" '
            f'fill="{acc if (i + v) % 4 == 0 else fg}" opacity="{0.94 if (i + v) % 4 == 0 else 0.25 + (i % 3) * 0.18:.2f}"/>'
            for i in range(8)
        )
        inner = (
            f'<rect x="18" y="18" width="604" height="364" rx="14" fill="{pal.surface}" stroke="{bd}" stroke-width="1.5"/>'
            f'<line x1="44" y1="328" x2="596" y2="328" stroke="{bd}" stroke-width="2"/>'
            f"{bars}"
        )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="400" viewBox="0 0 640 400" role="img">'
        f'<rect width="640" height="400" fill="{bg}"/>{inner}</svg>'
    )
    return _svg_uri(svg)


def _doc_shell(
    *,
    title: str,
    css: str,
    body_html: str,
    lock_mobile_scale: bool = False,
) -> str:
    vp_meta = (
        "width=device-width, initial-scale=1, minimum-scale=1"
        if lock_mobile_scale
        else "width=device-width, initial-scale=1"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="{vp_meta}">
  <title>{escape(title)}</title>
  <style>
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; -webkit-font-smoothing: antialiased; }}
{css}
  </style>
</head>
<body>
{body_html}
</body>
</html>
"""


def _common_clean_css(pal: _WildPalette) -> str:
    return f"""
body {{
  background: {pal.bg};
  color: {pal.ink};
  font-family: {pal.font_body};
  font-size: 16px;
  line-height: 1.55;
}}
header.ws-top {{
  background: {pal.surface};
  border-bottom: 1px solid {pal.border};
}}
.ws-top-inner {{
  max-width: 1180px;
  margin: 0 auto;
  padding: 12px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}}
.ws-logo {{
  font-family: {pal.font_head};
  font-size: 20px;
  font-weight: 700;
  color: {pal.ink};
  text-decoration: none;
  white-space: nowrap;
  min-height: 44px;
  min-width: 44px;
  display: inline-flex;
  align-items: center;
}}
header.ws-top nav {{
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: nowrap;
}}
header.ws-top nav a {{
  color: {pal.ink};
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
main.ws-shell {{
  max-width: 1180px;
  margin: 0 auto;
  padding: 28px 24px 56px;
}}
h1 {{
  font-family: {pal.font_head};
  font-size: 40px;
  line-height: 1.14;
  margin: 0 0 12px;
  color: {pal.ink};
}}
h2 {{
  font-family: {pal.font_head};
  font-size: 24px;
  line-height: 1.24;
  margin: 0 0 10px;
  color: {pal.ink};
}}
h3 {{
  font-family: {pal.font_body};
  font-size: 18px;
  line-height: 1.3;
  margin: 0 0 8px;
  color: {pal.ink};
}}
p {{
  margin: 0 0 12px;
  font-size: 16px;
  line-height: 1.55;
  color: {pal.muted};
}}
.ws-cta {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 48px;
  min-width: 48px;
  padding: 12px 22px;
  border-radius: 10px;
  border: 1px solid {pal.accent};
  background: {pal.accent};
  color: {pal.accent_ink};
  font-size: 15px;
  font-weight: 700;
  text-decoration: none;
  cursor: pointer;
  white-space: nowrap;
}}
.ws-btn-ghost {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 48px;
  min-width: 48px;
  padding: 12px 18px;
  border-radius: 10px;
  border: 1px solid {pal.border};
  background: {pal.surface};
  color: {pal.ink};
  font-size: 15px;
  font-weight: 600;
  text-decoration: none;
  cursor: pointer;
  white-space: nowrap;
}}
.ws-row {{
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}}
.ws-split {{
  display: grid;
  grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
  gap: 28px;
  align-items: center;
}}
.ws-split-rev {{
  display: grid;
  grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.1fr);
  gap: 28px;
  align-items: center;
}}
.ws-split-rev .ws-accent-band {{ margin-bottom: 0; }}
.ws-banner {{
  background: {pal.ink};
  color: {pal.bg};
  border-radius: 14px;
  padding: 28px;
  margin-bottom: 22px;
}}
.ws-banner h1, .ws-banner p {{ color: {pal.bg}; }}
.ws-accent-band {{
  background: {pal.surface_alt};
  border: 1px solid {pal.border};
  border-radius: 14px;
  padding: 24px;
  margin-bottom: 20px;
}}
.ws-center-hero {{
  text-align: center;
  max-width: 780px;
  margin: 0 auto 24px;
}}
.ws-center-hero .ws-row {{ justify-content: center; }}
.ws-grid-3 {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 20px;
  margin-top: 22px;
}}
.ws-grid-2 {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 22px;
  margin-top: 22px;
}}
.ws-panel {{
  background: {pal.surface};
  border: 1px solid {pal.border};
  border-radius: 12px;
  padding: 22px;
}}
img.ws-img {{
  display: block;
  width: 100%;
  height: auto;
  border-radius: 10px;
  border: 1px solid {pal.border};
}}
@media (max-width: 768px) {{
  .ws-top-inner {{ padding: 8px 12px; gap: 8px; }}
  .ws-logo {{ font-size: 16px; }}
  header.ws-top nav {{ gap: 4px; }}
  header.ws-top nav a {{ font-size: 13px; padding: 0 8px; }}
  main.ws-shell {{ padding: 18px 16px 44px; }}
  h1 {{ font-size: 28px; }}
  .ws-grid-3, .ws-grid-2, .ws-split, .ws-split-rev {{ grid-template-columns: minmax(0, 1fr); gap: 16px; }}
  .ws-banner {{ padding: 20px; }}
}}
"""


# ---------------------------------------------------------------------------
# Held-Out Bench Wild Family 1: Legacy Pricing Matrix & Responsive Stress
# ---------------------------------------------------------------------------

_PRICING_DOMAINS: tuple[tuple[str, str, str, str], ...] = (
    ("QuarryDB", "Predictable cluster pricing for analytical teams", "$49", "Dedicated NVMe replicas"),
    ("VerveMail", "Transactional email tiers without per-seat surprises", "$39", "Instant DKIM rotation"),
    ("KestrelCI", "Parallel build runners priced by active compute minute", "$64", "Ephemeral Linux workers"),
    ("LoomGrid", "Edge CDN routing plans for media-heavy storefronts", "$55", "Global cache purge API"),
    ("CairnAuth", "Enterprise SSO and passkey billing for B2B apps", "$79", "SCIM directory sync"),
    ("BrambleLog", "Structured log retention priced by indexed gigabyte", "$45", "Cold archive replay"),
    ("SableQueue", "Durable job queues with guaranteed replay windows", "$35", "Dead-letter inspection"),
    ("TrellisAPI", "Rate-limited gateway plans for partner ecosystems", "$89", "Per-tenant quotas"),
    ("OchreDocs", "Versioned technical manuals for distributed teams", "$29", "Static search indexes"),
    ("FjordTrace", "Distributed tracing with tail-sampling included", "$72", "OpenTelemetry ingest"),
    ("AlderPay", "Usage metering and invoice plans for API products", "$95", "Multi-currency ledgers"),
    ("MarrowML", "Batch embedding pipelines on reserved CPU clusters", "$58", "Deterministic snapshots"),
    ("LindenSync", "Conflict-free offline sync for field tablets", "$44", "Delta compression"),
    ("BasaltVault", "Hardware-backed secret management by environment", "$68", "Short-lived leases"),
    ("WrenSearch", "Typo-tolerant catalog search for specialty retail", "$52", "Synonym dictionaries"),
    ("ThistleForms", "Encrypted intake forms with audit trails", "$34", "Zero-retention export"),
    ("CorbelFlags", "Feature rollouts and kill switches at sub-ms latency", "$41", "Local SDK rulesets"),
    ("KiteMetrics", "Privacy-first product funnels without third-party scripts", "$28", "SQL cohort exports"),
    ("GroveBackup", "Point-in-time database snapshots across three regions", "$62", "Automated restore drills"),
    ("AnvilDeploy", "Zero-downtime container releases on bare-metal nodes", "$84", "Blue-green rollbacks"),
    ("CobaltDNS", "Anycast DNS steering priced by million queries", "$32", "DNSSEC automation"),
    ("SpruceStream", "Kafka-compatible event topics with cold storage tiering", "$76", "Schema registry"),
    ("BerylCache", "In-memory key-value shards with active replication", "$48", "Sub-millisecond reads"),
    ("FlintBilling", "Subscription proration and dunning for SaaS finance", "$67", "Tax invoice exports"),
    ("MarlCompute", "Spot batch compute pools for genomic workloads", "$92", "Checkpointed workers"),
    ("VesperVault", "Encrypted document rooms for legal diligence", "$54", "Watermarked viewing"),
    ("OspreyEdge", "Serverless WebAssembly workers across 120 PoPs", "$38", "Zero cold starts"),
    ("CedarMail", "Marketing newsletter infrastructure for publishers", "$46", "Dedicated IP pools"),
    ("KodaGraph", "Managed property graph clusters for fraud analysis", "$88", "Snapshot branching"),
    ("SlateAudit", "Continuous SOC-2 evidence collection for cloud fleets", "$74", "Automated drift alerts"),
)


def _wild_legacy_pricing_matrix(v: int) -> str:
    mode = v % 5
    layout = (v // 5) % 6
    # Mode 4 requires warm light palette so #2563eb default blue CTA genuinely clashes
    if mode == 4:
        pal = _LIGHT_PALETTES[(v * 3 + 2) % len(_LIGHT_PALETTES)]
        # Guarantee non-blue light surface for mode 4
        if pal.bg == "#f4f6f8":
            pal = _LIGHT_PALETTES[2]
    else:
        pal = _ALL_PALETTES[(v * 7 + layout * 3) % len(_ALL_PALETTES)]

    brand, headline, price, feature = _PRICING_DOMAINS[v % len(_PRICING_DOMAINS)]
    svg_kinds = ("bars", "line", "rings", "blocks", "grid_map", "photo")
    chart = _chart_svg(pal, v + layout * 5, kind=svg_kinds[(v + layout) % len(svg_kinds)])

    extra_css = ""
    lock_mobile = False
    nav_html = '<a href="#plans">Plans</a><a href="#compare">Compare</a><a href="#faq">FAQ</a>'
    billing_note_cls = "ws-note"
    matrix_cls = "ws-matrix"
    tier2_cls = "ws-panel ws-tier-mid"
    tier1_cls = "ws-panel ws-tier-first"
    cta_cls = "ws-cta"
    h1_cls = "ws-h1"

    # Low-contrast color computed against banner bg if layout == 2 (inverted banner)
    note_low_col = "#363636" if (layout == 2 and not pal.is_dark) else (
        "#d4d4d8" if (layout == 2 and pal.is_dark) else pal.low_contrast
    )

    if mode == 0:
        lock_mobile = True
        extra_css = f"""
.ws-matrix {{ width: 1560px; min-width: 1560px; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 20px; margin-top: 20px; }}
.ws-note {{ color: {note_low_col}; font-size: 14px; margin-top: 12px; }}
@media (max-width: 768px) {{
  .ws-matrix {{ width: 680px; min-width: 680px; grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  .ws-toggle-btn {{ width: 28px; height: 28px; min-width: 28px; min-height: 28px; padding: 2px; font-size: 11px; }}
}}
"""
    elif mode == 1:
        extra_css = f"""
.ws-tier-first {{ padding: 2px; }}
.ws-note {{ color: {note_low_col}; font-size: 14px; margin-top: 10px; }}
@media (max-width: 768px) {{
  .ws-toggle-btn {{ width: 28px; height: 28px; min-width: 28px; min-height: 28px; padding: 2px 4px; font-size: 11px; }}
}}
"""
    elif mode == 2:
        extra_css = """
.ws-tier-tag {
  display: inline-block;
  max-width: 64px;
  overflow: hidden;
  white-space: nowrap;
  font-size: 13px;
  font-weight: 700;
  padding: 4px 8px;
  border-radius: 6px;
  background: #e2e8f0;
  color: #0f172a;
}
.ws-tier-mid { margin-top: 24px; }
@media (max-width: 768px) {
  .ws-tier-mid { margin-top: 0px; }
  .ws-toggle-btn { width: 30px; height: 30px; min-width: 30px; min-height: 30px; padding: 2px; font-size: 11px; }
}
"""
    elif mode == 3:
        nav_html = '<a href="#plans">Plans</a><a href="#docs">Docs</a><a href="#faq">FAQ</a>'
        extra_css = """
header.ws-top nav { flex-wrap: wrap; max-width: 108px; }
h1.ws-h1 { font-size: 17px; font-weight: 400; line-height: 1.45; }
"""
    else:
        extra_css = """
.ws-tier-first {
  box-shadow: 0 0 34px rgba(139, 92, 246, 0.7);
  border-left: 6px solid #8b5cf6;
  border-radius: 12px;
}
.ws-cta {
  background-color: #2563eb;
  color: #ffffff;
  border-color: #2563eb;
}
"""

    tier_tag = (
        '<div class="ws-tier-tag">Recommended Enterprise Scale</div>'
        if mode == 2
        else '<div class="ws-meta">Annual billing</div>'
    )
    hero_copy = f"""
    <h1 class="{h1_cls}">{escape(headline)}</h1>
    <p>Transparent infrastructure pricing built for engineering teams scaling past prototype workloads.</p>
    <div class="ws-row">
      <a class="{cta_cls}" data-primary-cta="true" href="#plans">Start trial</a>
      <button class="ws-btn-ghost ws-toggle-btn" type="button">Monthly</button>
    </div>
    <p class="{billing_note_cls}">Volume discounts apply automatically above 10TB monthly usage.</p>
"""
    chart_block = f'<img class="ws-img" src="{chart}" alt="{escape(brand)} capacity chart" width="640" height="400">'
    tiers_section = f"""
  <section class="ws-grid-3 {matrix_cls}" id="plans" aria-label="Pricing tiers">
    <article class="{tier1_cls}">
      {tier_tag}
      <h2>Starter</h2>
      <p><strong>{escape(price)} / mo</strong> including {escape(feature)} and daily snapshots.</p>
    </article>
    <article class="{tier2_cls}">
      <div class="ws-meta">Most chosen</div>
      <h2>Growth</h2>
      <p><strong>${129 + (v % 7) * 10} / mo</strong> with multi-region failover, audit exports, and priority queue slots.</p>
    </article>
    <article class="ws-panel">
      <div class="ws-meta">Custom SLA</div>
      <h2>Dedicated</h2>
      <p><strong>${340 + (v % 6) * 25} / mo</strong> with single-tenant hardware isolation and private peering links.</p>
    </article>
  </section>
"""

    if layout == 0:
        main_inner = f'<section class="ws-hero">{hero_copy}</section>{tiers_section}<section style="margin-top:24px;">{chart_block}</section>'
    elif layout == 1:
        main_inner = f'<section class="ws-split"><div>{hero_copy}</div><div>{chart_block}</div></section>{tiers_section}'
    elif layout == 2:
        main_inner = f'<section class="ws-banner">{hero_copy}</section>{tiers_section}<section style="margin-top:24px;">{chart_block}</section>'
    elif layout == 3:
        main_inner = f'<section class="ws-split-rev"><div>{chart_block}</div><div class="ws-accent-band">{hero_copy}</div></section>{tiers_section}'
    elif layout == 4:
        main_inner = f'<section class="ws-center-hero">{hero_copy}</section>{tiers_section}<section style="margin-top:24px;">{chart_block}</section>'
    else:
        main_inner = f'<section class="ws-accent-band">{hero_copy}</section>{tiers_section}<section style="margin-top:24px;">{chart_block}</section>'

    body = f"""
<header class="ws-top">
  <div class="ws-top-inner">
    <a class="ws-logo" href="#top">{escape(brand)}</a>
    <nav aria-label="Pricing navigation">{nav_html}</nav>
  </div>
</header>
<main class="ws-shell" id="top">
  {main_inner}
</main>
"""
    return _doc_shell(
        title=f"{brand} Pricing",
        css=_common_clean_css(pal) + extra_css,
        body_html=body,
        lock_mobile_scale=lock_mobile,
    )


# ---------------------------------------------------------------------------
# Held-Out Bench Wild Family 2: Operations Dashboard with Sticky & Layout Stress
# ---------------------------------------------------------------------------

_DASHBOARD_DOMAINS: tuple[tuple[str, str, str, str], ...] = (
    ("Helios Ops", "Regional grid frequency & substation load", "99.98%", "142 ms"),
    ("Portside Dispatch", "Container yard gate throughput and rail slots", "94.2%", "18 min"),
    ("SignalDeck", "Payment processor latency by acquiring bank", "99.94%", "87 ms"),
    ("Strata Fleet", "Cold-chain trailer temperature telemetry", "98.6%", "2.1 C"),
    ("Meridian SOC", "Identity token anomalies across production zones", "0.02%", "41 ms"),
    ("Canopy Hydro", "Reservoir intake flow and turbine output", "96.4%", "610 MW"),
    ("Aether Fab", "Cleanroom particulate sensor compliance", "99.7%", "0.4 ppm"),
    ("Kiln Robotics", "Assembly cell cycle times and torque drift", "97.9%", "1.8 s"),
    ("Harbor Ledger", "Real-time settlement clearing windows", "99.99%", "230 ms"),
    ("Vantage Rail", "Trackside signaling health across corridors", "99.4%", "12 s"),
    ("Cinder Cloud", "GPU worker utilization and thermal headroom", "91.8%", "62 C"),
    ("Solstice Grid", "Battery storage state-of-charge forecasts", "88.5%", "340 MWh"),
    ("Pebble Health", "Diagnostic lab queue turnaround monitor", "95.3%", "26 min"),
    ("Tidewater Cargo", "Vessel berth scheduling and crane readiness", "93.1%", "4.2 hr"),
    ("Opal Telecom", "Fiber backhaul packet loss and jitter", "99.97%", "3.4 ms"),
    ("Boreal Air", "Runway de-icing bay turnaround telemetry", "96.8%", "11 min"),
    ("Redwood Supply", "Warehouse pick accuracy and pallet backlog", "98.9%", "142/hr"),
    ("Quartz Energy", "Subsurface pressure gauges across test wells", "99.1%", "412 bar"),
    ("Juniper Transit", "Bus rapid transit headway adherence", "92.4%", "4.5 min"),
    ("Lumen Bio", "Bioreactor dissolved oxygen stability", "99.5%", "7.1 pH"),
    ("Granite Mesh", "Ingress proxy error budgets by edge pop", "99.96%", "19 ms"),
    ("Tamarack Wind", "Offshore turbine pitch angle and output", "95.8%", "480 MW"),
    ("Kestrel Flight", "Cargo drone corridor weather clearances", "98.2%", "6 min"),
    ("Vellum Archive", "Tape library verify passes and bit-rot scans", "99.99%", "1.2 TB/h"),
    ("Silt Water", "Municipal aquifer recharge flow telemetry", "97.1%", "820 L/s"),
    ("Bison Rail", "Locomotive fuel burn across mountain grades", "93.7%", "14.2 L/km"),
    ("Nacre Optics", "Satellite downlink lock stability monitor", "99.3%", "28 dB"),
    ("Alder Mill", "Sawmill optical grading yield and moisture", "96.2%", "11.4%"),
    ("Cairn Seismic", "Borehole tiltmeter telemetry across ridge", "99.8%", "0.3 mm"),
    ("Drift Marine", "Autonomous buoy salinity and wave height", "97.6%", "1.9 m"),
)


def _wild_dashboard_sticky_occlude(v: int) -> str:
    mode = v % 5
    layout = (v // 5) % 6
    pal = _ALL_PALETTES[(v * 5 + layout * 2 + 1) % len(_ALL_PALETTES)]
    brand, headline, metric_a, metric_b = _DASHBOARD_DOMAINS[v % len(_DASHBOARD_DOMAINS)]
    svg_kinds = ("line", "grid_map", "bars", "photo", "rings", "blocks")
    chart = _chart_svg(pal, v * 3 + layout + 7, kind=svg_kinds[(v + layout) % len(svg_kinds)])

    extra_css = ""
    if mode == 0:
        extra_css = """
header.ws-top {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  z-index: 950;
}
main.ws-shell {
  padding-top: 8px;
  margin-top: 0px;
}
@media (max-width: 768px) {
  .ws-filter-btn { width: 28px; height: 28px; min-width: 28px; min-height: 28px; padding: 2px; font-size: 11px; }
}
"""
    elif mode == 1:
        extra_css = f"""
img.ws-chart-media {{
  width: 100%;
  height: 92px;
  object-fit: fill;
}}
.ws-kpi-sub {{
  color: {pal.low_contrast};
  font-size: 14px;
}}
"""
    elif mode == 2:
        extra_css = """
.ws-kpi-card-a { padding: 2px; }
.ws-overlap-note {
  margin-top: -42px;
  position: relative;
  background: #fef3c7;
  color: #451a03;
  border: 1px solid #d97706;
  border-radius: 8px;
  padding: 10px 14px;
}
"""
    elif mode == 3:
        # Keep simple top layout for mode 3 so CTA fold-cut geometry stays exact across all variants
        layout = 0 if layout in (1, 3, 5) else layout
        lead_low = "#363636" if (layout == 2 and not pal.is_dark) else (
            "#d4d4d8" if (layout == 2 and pal.is_dark) else pal.low_contrast
        )
        mt_desk = 640 if layout == 2 else 688
        mt_mob = 560 if layout == 2 else 604
        extra_css = f"""
.ws-dash-actions {{ margin-top: {mt_desk}px; }}
.ws-lead-copy {{ color: {lead_low}; }}
@media (max-width: 768px) {{
  .ws-dash-actions {{ margin-top: {mt_mob}px; }}
}}
"""
    else:
        line_col = "rgba(96, 165, 250, 0.42)" if pal.is_dark else "rgba(37, 99, 235, 0.36)"
        extra_css = f"""
main.ws-shell {{
  background-image: linear-gradient(to right, {line_col} 2px, transparent 2px),
    linear-gradient(to bottom, {line_col} 2px, transparent 2px);
  background-size: 16px 16px;
}}
.ws-status-clip {{
  display: inline-block;
  max-width: 74px;
  overflow: hidden;
  white-space: nowrap;
  padding: 4px 8px;
  border-radius: 6px;
  border: 1px solid {pal.border};
  background: {pal.surface};
  color: {pal.ink};
  font-size: 13px;
  font-weight: 600;
}}
"""

    overlap_banner = (
        '<div class="ws-overlap-note">Incident digest: east-2 ingestion spike resolved 4 minutes ago.</div>'
        if mode == 2
        else ""
    )
    status_pill = (
        '<span class="ws-status-clip">Telemetry stream synchronized</span>'
        if mode == 4
        else '<span style="font-size:14px;font-weight:600;">Window: Last 24h</span>'
    )
    hero_inner = f"""
    <h1>{escape(headline)}</h1>
    <p class="ws-lead-copy">Live operational readings aggregated from regional collector nodes without sampling delay.</p>
    {overlap_banner}
    <div class="ws-row ws-dash-actions" style="margin-bottom: 18px;">
      <button class="ws-cta" data-primary-cta="true" type="button">Export report</button>
      <button class="ws-btn-ghost ws-filter-btn" type="button">Filter</button>
      {status_pill}
    </div>
"""
    kpi_grid = f"""
  <section class="ws-grid-3" aria-label="Key metrics">
    <article class="ws-panel ws-kpi-card-a">
      <div class="ws-kpi-sub">Service uptime</div>
      <h2>{escape(metric_a)}</h2>
      <p>Rolling 30-day availability across primary zones.</p>
    </article>
    <article class="ws-panel ws-kpi-card-b">
      <div class="ws-kpi-sub">Median latency</div>
      <h2>{escape(metric_b)}</h2>
      <p>End-to-end processing time at the edge collector.</p>
    </article>
    <article class="ws-panel">
      <div class="ws-kpi-sub">Active collectors</div>
      <h2>{42 + v * 3}</h2>
      <p>Healthy telemetry agents reporting within SLA.</p>
    </article>
  </section>
"""
    chart_section = f'<section style="margin-top: 22px;"><img class="ws-img ws-chart-media" src="{chart}" alt="{escape(brand)} telemetry chart" width="640" height="400"></section>'

    if layout == 0:
        main_inner = f'<section id="overview">{hero_inner}</section>{kpi_grid}{chart_section}'
    elif layout == 1:
        main_inner = f'<section class="ws-split" id="overview"><div>{hero_inner}</div><div><img class="ws-img ws-chart-media" src="{chart}" alt="{escape(brand)} telemetry chart" width="640" height="400"></div></section>{kpi_grid}'
    elif layout == 2:
        main_inner = f'<section class="ws-banner" id="overview">{hero_inner}</section>{kpi_grid}{chart_section}'
    elif layout == 3:
        main_inner = f'<section class="ws-split-rev" id="overview"><div><img class="ws-img ws-chart-media" src="{chart}" alt="{escape(brand)} telemetry chart" width="640" height="400"></div><div class="ws-accent-band">{hero_inner}</div></section>{kpi_grid}'
    elif layout == 4:
        main_inner = f'<section class="ws-center-hero" id="overview">{hero_inner}</section>{kpi_grid}{chart_section}'
    else:
        main_inner = f'<section class="ws-accent-band" id="overview">{hero_inner}</section>{chart_section}{kpi_grid}'

    body = f"""
<header class="ws-top">
  <div class="ws-top-inner">
    <a class="ws-logo" href="#top">{escape(brand)}</a>
    <nav aria-label="Dashboard navigation">
      <a href="#overview">Overview</a>
      <a href="#alerts">Alerts</a>
      <a href="#reports">Reports</a>
    </nav>
  </div>
</header>
<main class="ws-shell" id="top">
  {main_inner}
</main>
"""
    return _doc_shell(
        title=f"{brand} Console",
        css=_common_clean_css(pal) + extra_css,
        body_html=body,
    )


# ---------------------------------------------------------------------------
# 10 Train-ONLY Open-Source Wild Families (Strictly Disjoint from Bench)
# ---------------------------------------------------------------------------

def _wild_checkout_form_cramped(v: int) -> str:
    pal = _LIGHT_PALETTES[(v + 1) % len(_LIGHT_PALETTES)]
    stores = ("Kino Ceramics", "Loom Linen", "Bramble Tea", "Alder Goods", "Cedar Craft")
    store = f"{stores[v % len(stores)]} #{v + 1}"
    extra = f"""
.ws-checkout-card {{ padding: 3px; }}
.ws-promo-chip {{ display: inline-block; max-width: 72px; overflow: hidden; white-space: nowrap; font-size: 13px; }}
.ws-tax-hint {{ color: {pal.low_contrast}; font-size: 14px; }}
@media (max-width: 768px) {{
  .ws-qty-btn {{ width: 26px; height: 26px; min-width: 26px; min-height: 26px; padding: 2px; font-size: 11px; }}
}}
"""
    body = f"""
<header class="ws-top"><div class="ws-top-inner"><a class="ws-logo" href="#top">{escape(store)}</a>
<nav><a href="#bag">Bag</a><a href="#ship">Shipping</a><a href="#help">Help</a></nav></div></header>
<main class="ws-shell" id="top">
  <h1>Complete your order</h1>
  <p>Express dispatch ships Monday through Friday with tracked parcel delivery.</p>
  <section class="ws-grid-2">
    <article class="ws-panel ws-checkout-card">
      <h2>Shipping details</h2>
      <p class="ws-tax-hint">Estimated duties and regional taxes calculated before payment.</p>
      <div class="ws-row">
        <button class="ws-cta" data-primary-cta="true" type="button">Place order</button>
        <button class="ws-btn-ghost ws-qty-btn" type="button">+1</button>
        <span class="ws-promo-chip">AUTUMN-SHIPPING-CREDIT</span>
      </div>
    </article>
    <article class="ws-panel">
      <h2>Order summary</h2>
      <p>Stoneware Pitcher Set x {1 + (v % 3)} &mdash; ${84 + v * 6}.00</p>
    </article>
  </section>
</main>
"""
    return _doc_shell(title=f"{store} Checkout", css=_common_clean_css(pal) + extra, body_html=body)


def _wild_editorial_blog_header(v: int) -> str:
    pal = _LIGHT_PALETTES[(v + 2) % len(_LIGHT_PALETTES)]
    pubs = ("Northbound Review", "Civic Fieldnotes", "Fieldwork Weekly", "Paper & Brick")
    pub = f"{pubs[v % len(pubs)]} Issue {14 + v}"
    extra = f"""
header.ws-top nav {{ flex-wrap: wrap; max-width: 108px; }}
h1 {{ font-size: 18px; font-weight: 400; line-height: 1.4; }}
.ws-byline {{ color: {pal.low_contrast}; font-size: 14px; }}
"""
    body = f"""
<header class="ws-top"><div class="ws-top-inner"><a class="ws-logo" href="#top">{escape(pub)}</a>
<nav><a href="#essays">Essays</a><a href="#books">Books</a><a href="#archive">Archive</a></nav></div></header>
<main class="ws-shell" id="top">
  <h1>Why public libraries remain our most resilient civic infrastructure</h1>
  <p class="ws-byline">Published Autumn 2026 &middot; 9 minute read</p>
  <p>Across mid-sized coastal towns, quiet reading rooms double as workshops, archives, and neighborhood cooling centers.</p>
  <div class="ws-row"><a class="ws-cta" data-primary-cta="true" href="#read">Read full essay</a></div>
</main>
"""
    return _doc_shell(title=pub, css=_common_clean_css(pal) + extra, body_html=body)


def _wild_marketing_hero_clipped(v: int) -> str:
    pal = _LIGHT_PALETTES[(v + 4) % len(_LIGHT_PALETTES)]
    names = ("Solis Audio", "Kestrel Camera", "Cinder Bike", "Sable Desk")
    name = f"{names[v % len(names)]} Series {v + 1}"
    extra = f"""
.ws-pill-clip {{ display: inline-block; max-width: 68px; overflow: hidden; white-space: nowrap; font-size: 13px; }}
.ws-sub-low {{ color: {pal.low_contrast}; font-size: 15px; }}
.ws-hero-actions {{ margin-top: 688px; }}
@media (max-width: 768px) {{ .ws-hero-actions {{ margin-top: 604px; }} }}
"""
    body = f"""
<header class="ws-top"><div class="ws-top-inner"><a class="ws-logo" href="#top">{escape(name)}</a>
<nav><a href="#specs">Specs</a><a href="#gallery">Gallery</a><a href="#order">Order</a></nav></div></header>
<main class="ws-shell" id="top">
  <span class="ws-pill-clip">Hand-assembled limited edition batch</span>
  <h1>Precision tools built to outlast software cycles</h1>
  <p class="ws-sub-low">Machined aluminum enclosure with field-replaceable switches and five-year warranty.</p>
  <div class="ws-row ws-hero-actions"><a class="ws-cta" data-primary-cta="true" href="#order">Reserve batch</a></div>
</main>
"""
    return _doc_shell(title=name, css=_common_clean_css(pal) + extra, body_html=body)


def _wild_onboarding_cards_ragged(v: int) -> str:
    pal = _LIGHT_PALETTES[(v + 5) % len(_LIGHT_PALETTES)]
    apps = ("Canopy Workspace", "Harbor Notes", "Trellis CRM", "Fjord Tasks")
    app = f"{apps[v % len(apps)]} Setup {v + 1}"
    extra = """
.ws-step-2 { margin-top: 22px; }
.ws-step-1 { padding: 3px; }
@media (max-width: 768px) {
  .ws-step-2 { margin-top: 0px; }
  .ws-skip-btn { width: 28px; height: 28px; min-width: 28px; min-height: 28px; padding: 2px; font-size: 11px; }
}
"""
    body = f"""
<header class="ws-top"><div class="ws-top-inner"><a class="ws-logo" href="#top">{escape(app)}</a>
<nav><a href="#steps">Steps</a><a href="#team">Team</a><a href="#docs">Docs</a></nav></div></header>
<main class="ws-shell" id="top">
  <h1>Configure your workspace in three steps</h1>
  <p>Connect your repository, invite reviewers, and pick notification quiet hours.</p>
  <div class="ws-row">
    <button class="ws-cta" data-primary-cta="true" type="button">Continue setup</button>
    <button class="ws-btn-ghost ws-skip-btn" type="button">Skip</button>
  </div>
  <section class="ws-grid-3">
    <article class="ws-panel ws-step-1"><h3>1. Connect repo</h3><p>Sync pull requests and commit statuses securely.</p></article>
    <article class="ws-panel ws-step-2"><h3>2. Add teammates</h3><p>Assign default code owners for review queues.</p></article>
    <article class="ws-panel"><h3>3. Enable digests</h3><p>Receive one morning summary instead of noisy pings.</p></article>
  </section>
</main>
"""
    return _doc_shell(title=app, css=_common_clean_css(pal) + extra, body_html=body)


def _wild_ai_startup_slop_landing(v: int) -> str:
    pal = _LIGHT_PALETTES[2]
    names = ("HyperSynth", "OmniPulse", "NexusFlow", "QuantumDeck")
    name = f"{names[v % len(names)]} v{v + 2}"
    extra = """
.ws-slop-card {
  box-shadow: 0 0 36px rgba(139, 92, 246, 0.72);
  border-left: 6px solid #8b5cf6;
  border-radius: 14px;
}
.ws-cta { background-color: #2563eb; color: #ffffff; border-color: #2563eb; }
"""
    body = f"""
<header class="ws-top"><div class="ws-top-inner"><a class="ws-logo" href="#top">{escape(name)}</a>
<nav><a href="#features">Features</a><a href="#pricing">Pricing</a><a href="#docs">Docs</a></nav></div></header>
<main class="ws-shell" id="top">
  <h1>Automate multi-step workflows across every team</h1>
  <p>Connect structured records, approvals, and scheduled exports from one control plane.</p>
  <div class="ws-row"><button class="ws-cta" data-primary-cta="true" type="button">Launch workspace</button></div>
  <section class="ws-grid-3">
    <article class="ws-panel ws-slop-card"><h3>Live orchestration</h3><p>Event-driven pipelines with automatic retries.</p></article>
    <article class="ws-panel"><h3>Role permissions</h3><p>Granular audit logs for every workspace action.</p></article>
    <article class="ws-panel"><h3>Edge webhooks</h3><p>Signed payload verification with zero config.</p></article>
  </section>
</main>
"""
    return _doc_shell(title=name, css=_common_clean_css(pal) + extra, body_html=body)


def _wild_docs_sidebar_overflow(v: int) -> str:
    pal = _LIGHT_PALETTES[(v + 6) % len(_LIGHT_PALETTES)]
    sdks = ("Quartz SDK", "Basalt RPC", "Linden CLI", "Marrow ORM")
    sdk = f"{sdks[v % len(sdks)]} Reference v{v + 1}"
    extra = """
.ws-code-wide {
  width: 1580px;
  min-width: 1580px;
  padding: 3px;
  background: #0f172a;
  color: #f8fafc;
  border-radius: 8px;
  font-family: ui-monospace, 'Liberation Mono', monospace;
  font-size: 14px;
}
.ws-callout-overlap { margin-top: -38px; background: #fef9c3; color: #422006; padding: 10px 14px; border-radius: 8px; }
@media (max-width: 768px) { .ws-code-wide { width: 640px; min-width: 640px; } }
"""
    body = f"""
<header class="ws-top"><div class="ws-top-inner"><a class="ws-logo" href="#top">{escape(sdk)}</a>
<nav><a href="#guide">Guide</a><a href="#api">API</a><a href="#changelog">Changelog</a></nav></div></header>
<main class="ws-shell" id="top">
  <h1>Streaming batch ingestion endpoint</h1>
  <p>Authenticate requests with scoped bearer tokens and stream newline-delimited JSON batches.</p>
  <div class="ws-callout-overlap">Migration note: legacy v1 header names will be deprecated in Q4.</div>
  <div class="ws-row" style="margin: 16px 0;"><a class="ws-cta" data-primary-cta="true" href="#api">Copy example</a></div>
  <article class="ws-code-wide">POST /v2/streams/ingest Authorization: Bearer token_live_example_payload_batch_size_500</article>
</main>
"""
    return _doc_shell(title=sdk, css=_common_clean_css(pal) + extra, body_html=body, lock_mobile_scale=True)


def _wild_media_gallery_distorted(v: int) -> str:
    pal = _LIGHT_PALETTES[(v + 7) % len(_LIGHT_PALETTES)]
    img = _chart_svg(pal, v + 3, kind="photo")
    extra = f"""
img.ws-stretched {{ width: 100%; height: 96px; object-fit: fill; }}
.ws-caption-low {{ color: {pal.low_contrast}; font-size: 14px; }}
"""
    body = f"""
<header class="ws-top"><div class="ws-top-inner"><a class="ws-logo" href="#top">Atelier Archive {v + 1}</a>
<nav><a href="#works">Works</a><a href="#exhibitions">Shows</a><a href="#visit">Visit</a></nav></div></header>
<main class="ws-shell" id="top">
  <h1>Architectural monographs &amp; coastal studies</h1>
  <p class="ws-caption-low">Photographic plates digitized from medium-format negatives collected between 1978 and 2024.</p>
  <div class="ws-row" style="margin-bottom: 18px;"><a class="ws-cta" data-primary-cta="true" href="#works">Browse catalog</a></div>
  <section class="ws-grid-2">
    <article class="ws-panel"><img class="ws-img ws-stretched" src="{img}" alt="Study plate A" width="640" height="400"><h3>Pavilion Elevation</h3></article>
    <article class="ws-panel"><img class="ws-img" src="{img}" alt="Study plate B" width="640" height="400"><h3>Courtyard Section</h3></article>
  </section>
</main>
"""
    return _doc_shell(title=f"Atelier Archive {v + 1}", css=_common_clean_css(pal) + extra, body_html=body)


def _wild_travel_booking_bar(v: int) -> str:
    pal = _LIGHT_PALETTES[v % len(_LIGHT_PALETTES)]
    extra = """
header.ws-top nav { flex-wrap: wrap; max-width: 108px; }
.ws-search-strip { width: 1540px; min-width: 1540px; display: flex; gap: 12px; }
@media (max-width: 768px) {
  .ws-search-strip { width: 620px; min-width: 620px; }
  .ws-step-btn { width: 26px; height: 26px; min-width: 26px; min-height: 26px; padding: 2px; font-size: 11px; }
}
"""
    body = f"""
<header class="ws-top"><div class="ws-top-inner"><a class="ws-logo" href="#top">Wayfare Rail {v + 1}</a>
<nav><a href="#routes">Routes</a><a href="#passes">Passes</a><a href="#help">Help</a></nav></div></header>
<main class="ws-shell" id="top">
  <h1>Direct coastal sleeper trains across Europe</h1>
  <p>Book private cabins, bicycle spaces, and flexible return tickets with instant seat maps.</p>
  <div class="ws-search-strip" style="margin-top: 16px;">
    <button class="ws-cta" data-primary-cta="true" type="button">Search trains</button>
    <button class="ws-btn-ghost ws-step-btn" type="button">+1</button>
  </div>
</main>
"""
    return _doc_shell(title=f"Wayfare Rail {v + 1}", css=_common_clean_css(pal) + extra, body_html=body, lock_mobile_scale=True)


def _wild_fintech_wallet_mobile(v: int) -> str:
    pal = _DARK_PALETTES[(v + 1) % len(_DARK_PALETTES)]
    extra = """
.ws-prose-crushed { font-size: 11px; line-height: 1.05; letter-spacing: -0.03em; }
.ws-bottom-dock {
  position: fixed;
  left: 0;
  right: 0;
  bottom: 0;
  height: 76px;
  z-index: 950;
  background: #0b0f14;
  border-top: 1px solid #334155;
  display: flex;
  align-items: center;
  justify-content: space-around;
}
.ws-bottom-dock a { color: #f8fafc; text-decoration: none; min-width: 48px; min-height: 48px; display: inline-flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 600; }
@media (max-width: 768px) {
  .ws-quick-btn { width: 28px; height: 28px; min-width: 28px; min-height: 28px; padding: 2px; font-size: 11px; }
}
"""
    body = f"""
<header class="ws-top"><div class="ws-top-inner"><a class="ws-logo" href="#top">MintVault {v + 1}</a>
<nav><a href="#home">Home</a><a href="#cards">Cards</a><a href="#vault">Vault</a></nav></div></header>
<main class="ws-shell" id="top">
  <h1>Treasury balance: ${42 + v},840.00</h1>
  <p class="ws-prose-crushed">Instant settlement transfers settle within seconds across supported regional clearing rails.</p>
  <div class="ws-row">
    <button class="ws-cta" data-primary-cta="true" type="button">Send funds</button>
    <button class="ws-btn-ghost ws-quick-btn" type="button">QR</button>
  </div>
</main>
<nav class="ws-bottom-dock" aria-label="Bottom tabs"><a href="#home">Home</a><a href="#cards">Cards</a><a href="#vault">Vault</a></nav>
"""
    return _doc_shell(title=f"MintVault {v + 1}", css=_common_clean_css(pal) + extra, body_html=body)


def _wild_blueprint_saas_panel(v: int) -> str:
    pal = _LIGHT_PALETTES[6]
    extra = """
main.ws-shell {
  background-image: linear-gradient(to right, rgba(37, 99, 235, 0.35) 2px, transparent 2px),
    linear-gradient(to bottom, rgba(37, 99, 235, 0.35) 2px, transparent 2px);
  background-size: 16px 16px;
}
.ws-black-slab {
  background-color: #000000;
  color: #ffffff;
  border-radius: 0px;
  border: 1px solid #000000;
}
.ws-black-slab h3, .ws-black-slab p { color: #ffffff; }
.ws-clip-label { display: inline-block; max-width: 68px; overflow: hidden; white-space: nowrap; font-size: 13px; }
"""
    body = f"""
<header class="ws-top"><div class="ws-top-inner"><a class="ws-logo" href="#top">Cadence CAD {v + 1}</a>
<nav><a href="#parts">Parts</a><a href="#sim">Simulate</a><a href="#export">Export</a></nav></div></header>
<main class="ws-shell" id="top">
  <h1>Parametric enclosure generator for hardware labs</h1>
  <p>Export fabrication-ready STEP and DXF packages with automated tolerance checks.</p>
  <div class="ws-row" style="margin-bottom: 18px;">
    <button class="ws-cta" data-primary-cta="true" type="button">Generate assembly</button>
    <span class="ws-clip-label">ISO-2768-mK tolerance verified</span>
  </div>
  <section class="ws-grid-2">
    <article class="ws-panel ws-black-slab"><h3>Thermal enclosure</h3><p>Passive convection ribs sized for 35W continuous load.</p></article>
    <article class="ws-panel"><h3>Fastener BOM</h3><p>Standard M3 stainless hardware across every panel seam.</p></article>
  </section>
</main>
"""
    return _doc_shell(title=f"Cadence CAD {v + 1}", css=_common_clean_css(pal) + extra, body_html=body)


# ---------------------------------------------------------------------------
# Registry & Disjoint Split Declarations
# ---------------------------------------------------------------------------

WILD_SEED_FAMILIES: tuple[WildSeedFamily, ...] = (
    # Held-out Bench ONLY (2 families, 60 visually diverse layout/theme variants each)
    WildSeedFamily(
        family_id="wild_oss_legacy_pricing_matrix",
        domain="saas_pricing",
        archetype="pricing_page",
        title="Legacy SaaS Pricing Matrix",
        description="Multi-tier pricing matrix exhibiting responsive overflow, contrast, clipping, nav wrap, and slop stress.",
        expected_categories=(
            "horizontal_overflow",
            "wcag_contrast_fail",
            "touch_target_under_44px",
            "cramped_spacing_or_dead_void",
            "text_clipping_truncation",
            "baseline_grid_misalignment",
            "nav_wrap_break",
            "typography_hierarchy_collapse",
            "ai_slop_card_or_badge_confetti",
            "material_or_palette_clash",
        ),
        render_fn=_wild_legacy_pricing_matrix,
        num_variants=60,
    ),
    WildSeedFamily(
        family_id="wild_oss_dashboard_sticky_occlude",
        domain="operations_dashboard",
        archetype="dashboard",
        title="Operations Dashboard with Sticky & Layout Stress",
        description="Real-time console layouts exhibiting sticky occlusion, distorted charts, overlap, CTA fold cuts, and blueprint clashes.",
        expected_categories=(
            "z_index_occlusion",
            "touch_target_under_44px",
            "broken_or_unmatted_image",
            "wcag_contrast_fail",
            "element_overlap_collision",
            "cramped_spacing_or_dead_void",
            "viewport_cta_below_fold_or_cut",
            "material_or_palette_clash",
            "text_clipping_truncation",
        ),
        render_fn=_wild_dashboard_sticky_occlude,
        num_variants=60,
    ),
    # Train ONLY (10 families)
    WildSeedFamily(
        family_id="wild_oss_checkout_form_cramped",
        domain="ecommerce",
        archetype="checkout",
        title="Cramped E-Commerce Checkout Form",
        description="Dense order form with cramped padding, clipped promo badges, low-contrast hints, and small mobile steppers.",
        expected_categories=("cramped_spacing_or_dead_void", "text_clipping_truncation", "wcag_contrast_fail", "touch_target_under_44px"),
        render_fn=_wild_checkout_form_cramped,
    ),
    WildSeedFamily(
        family_id="wild_oss_editorial_blog_header",
        domain="publishing",
        archetype="editorial",
        title="Dense Editorial Publication Header",
        description="Multi-link publication header with nav wrapping, flattened headline scale, and faded byline contrast.",
        expected_categories=("nav_wrap_break", "typography_hierarchy_collapse", "wcag_contrast_fail"),
        render_fn=_wild_editorial_blog_header,
    ),
    WildSeedFamily(
        family_id="wild_oss_marketing_hero_clipped",
        domain="hardware_marketing",
        archetype="landing_page",
        title="Product Hero with Clipped Badge & Fold Cut",
        description="Marketing hero with clipped badge text, washed-out subtitle, and primary CTA pushed to viewport bottom edge.",
        expected_categories=("text_clipping_truncation", "wcag_contrast_fail", "viewport_cta_below_fold_or_cut"),
        render_fn=_wild_marketing_hero_clipped,
    ),
    WildSeedFamily(
        family_id="wild_oss_onboarding_cards_ragged",
        domain="saas_onboarding",
        archetype="web_app",
        title="Onboarding Card Stack with Ragged Alignment",
        description="Three-step setup grid with misaligned card tops, cramped step padding, and tiny mobile skip buttons.",
        expected_categories=("baseline_grid_misalignment", "cramped_spacing_or_dead_void", "touch_target_under_44px"),
        render_fn=_wild_onboarding_cards_ragged,
    ),
    WildSeedFamily(
        family_id="wild_oss_ai_startup_slop_landing",
        domain="ai_saas",
        archetype="landing_page",
        title="AI Startup Slop Landing Page",
        description="Generic neon-glow startup page with thick purple border stripes and clashing default blue CTA.",
        expected_categories=("ai_slop_card_or_badge_confetti", "material_or_palette_clash"),
        render_fn=_wild_ai_startup_slop_landing,
    ),
    WildSeedFamily(
        family_id="wild_oss_docs_sidebar_overflow",
        domain="developer_docs",
        archetype="documentation",
        title="Developer API Reference Overflow",
        description="Rigid wide code sample overflowing viewports paired with an overlapping migration callout.",
        expected_categories=("horizontal_overflow", "element_overlap_collision", "cramped_spacing_or_dead_void"),
        render_fn=_wild_docs_sidebar_overflow,
    ),
    WildSeedFamily(
        family_id="wild_oss_media_gallery_distorted",
        domain="portfolio_media",
        archetype="editorial",
        title="Editorial Portfolio with Distorted Media",
        description="Monograph showcase with stretched aspect-ratio preview image and low-contrast caption copy.",
        expected_categories=("broken_or_unmatted_image", "wcag_contrast_fail"),
        render_fn=_wild_media_gallery_distorted,
    ),
    WildSeedFamily(
        family_id="wild_oss_travel_booking_bar",
        domain="travel_booking",
        archetype="web_app",
        title="Rail & Travel Search Bar Stress",
        description="Dense booking bar overflowing narrow viewports with wrapped navigation and tiny stepper controls.",
        expected_categories=("horizontal_overflow", "nav_wrap_break", "touch_target_under_44px"),
        render_fn=_wild_travel_booking_bar,
    ),
    WildSeedFamily(
        family_id="wild_oss_fintech_wallet_mobile",
        domain="mobile_fintech",
        archetype="mobile_app",
        title="Mobile Fintech Wallet Screen",
        description="Dark mobile balance screen with crushed prose typography and undersized quick-action button.",
        expected_categories=("typography_hierarchy_collapse", "touch_target_under_44px"),
        render_fn=_wild_fintech_wallet_mobile,
    ),
    WildSeedFamily(
        family_id="wild_oss_blueprint_saas_panel",
        domain="cad_saas",
        archetype="landing_page",
        title="Technical Blueprint SaaS Showcase",
        description="Warm technical landing page disrupted by tiled blueprint grid backdrop, jet-black slab, and clipped badge.",
        expected_categories=("material_or_palette_clash", "text_clipping_truncation"),
        render_fn=_wild_blueprint_saas_panel,
    ),
)

WILD_SEED_MAP: dict[str, WildSeedFamily] = {
    fam.family_id: fam for fam in WILD_SEED_FAMILIES
}

BENCH_WILD_FAMILY_IDS: tuple[str, ...] = (
    "wild_oss_legacy_pricing_matrix",
    "wild_oss_dashboard_sticky_occlude",
)

TRAIN_WILD_FAMILY_IDS: tuple[str, ...] = tuple(
    fam.family_id for fam in WILD_SEED_FAMILIES if fam.family_id not in set(BENCH_WILD_FAMILY_IDS)
)

assert len(WILD_SEED_FAMILIES) == 12
assert len(BENCH_WILD_FAMILY_IDS) == 2
assert len(TRAIN_WILD_FAMILY_IDS) == 10
assert set(BENCH_WILD_FAMILY_IDS).isdisjoint(TRAIN_WILD_FAMILY_IDS)


def get_wild_seed(family_id: str) -> WildSeedFamily:
    """Look up a ``WildSeedFamily`` by its canonical ``family_id``."""
    fam = WILD_SEED_MAP.get(family_id)
    if fam is None:
        raise KeyError(f"Unknown wild seed family_id: {family_id!r}")
    return fam


def list_wild_seeds() -> list[WildSeedFamily]:
    """Return all 12 registered open-source wild seed families."""
    return list(WILD_SEED_FAMILIES)


def render_wild_seed(family_id: str, variant: int = 0) -> str:
    """Render deterministic standalone HTML for ``family_id`` and ``variant``."""
    return get_wild_seed(family_id).render_html(variant=variant)


__all__ = [
    "BENCH_WILD_FAMILY_IDS",
    "TRAIN_WILD_FAMILY_IDS",
    "WILD_SEED_FAMILIES",
    "WILD_SEED_MAP",
    "WildSeedFamily",
    "get_wild_seed",
    "list_wild_seeds",
    "render_wild_seed",
]
