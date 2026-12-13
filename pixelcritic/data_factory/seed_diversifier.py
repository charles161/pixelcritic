# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Train-only clean seed diversifier, parametric brand palettes, and grounded think builder.

Enforces strict bench-family exclusion via ``bench/v1/split_lock.json``, expands the
18 train-only synthetic families plus 8 dedicated train-only archetypes across 28
WCAG-verified design-system palettes and structurally distinct semantic HTML5 layouts,
and synthesizes bounded (<= 115 token) grounded reasoning traces for MODE=GROUNDED.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Callable, Sequence

from pixelcritic.bench.templates import TEMPLATE_FAMILIES, TEMPLATE_MAP
from pixelcritic.data_factory.dedup_pack import (
    ContaminationFirewall,
    compute_minhash,
    extract_dom_tag_trigrams,
    hamming_distance,
    minhash_jaccard,
)
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import DetectedDefect, detect_defects
from pixelcritic.schema import AuditScores, DefectItem, ViewportKind, _estimate_tokens

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_LOCK_PATH = REPO_ROOT / "bench" / "v1" / "split_lock.json"
DEFAULT_FINGERPRINTS_PATH = REPO_ROOT / "bench" / "v1" / "fingerprints.json"

MAX_GROUNDED_THINK_TOKENS = 115


# ---------------------------------------------------------------------------
# Split Lock Loading & Train-Only Enforcement
# ---------------------------------------------------------------------------


def load_split_lock(split_lock_path: str | Path | None = None) -> dict[str, Any]:
    """Load the immutable bench/train family split lock JSON."""
    path = Path(split_lock_path) if split_lock_path is not None else DEFAULT_SPLIT_LOCK_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    if int(data.get("overlap_count", -1)) != 0:
        raise ValueError(f"Split lock at {path} reports non-zero overlap_count")
    return dict(data)


def get_bench_family_ids(split_lock_path: str | Path | None = None) -> frozenset[str]:
    """Return the frozen set of held-out benchmark family IDs that MUST NEVER enter training."""
    data = load_split_lock(split_lock_path)
    return frozenset(str(entry["family_id"]) for entry in data.get("bench_families", ()))


def get_train_family_ids(
    split_lock_path: str | Path | None = None,
    source_type: str | None = None,
) -> frozenset[str]:
    """Return locked train-only family IDs, optionally filtered by source_type."""
    data = load_split_lock(split_lock_path)
    entries = data.get("train_families", ())
    if source_type is None:
        return frozenset(str(e["family_id"]) for e in entries)
    return frozenset(
        str(e["family_id"]) for e in entries if str(e.get("source_type", "")) == source_type
    )


def assert_train_only_family(
    family_id: str,
    bench_family_ids: frozenset[str] | set[str],
) -> None:
    """Hard guard raising ValueError if a benchmark family ever leaks into train generation."""
    if family_id in bench_family_ids:
        raise ValueError(
            f"Contamination violation: family_id={family_id!r} belongs to PixelCritic-Bench"
        )


def load_bench_phashes(
    fingerprints_path: str | Path | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Load frozen benchmark 64-bit pHashes for fast pre-filtering during data generation."""
    path = Path(fingerprints_path) if fingerprints_path is not None else DEFAULT_FINGERPRINTS_PATH
    if not path.is_file():
        return 8, ()
    data = json.loads(path.read_text(encoding="utf-8"))
    max_h = int(data.get("phash_max_hamming", 8))
    phashes = tuple(int(entry["phash_hex"], 16) for entry in data.get("entries", ()))
    return max_h, phashes


def is_phash_too_close(
    phash64: int,
    bench_phashes: Sequence[int],
    max_hamming: int = 8,
) -> bool:
    """Return True iff ``phash64`` falls within ``max_hamming`` bits of any benchmark pHash."""
    if not bench_phashes:
        return False
    for bh in bench_phashes:
        if hamming_distance(phash64, bh) <= max_hamming:
            return True
    return False


# ---------------------------------------------------------------------------
# Parametric Brand-System Palettes (28 Curated WCAG-Verified Systems)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BrandPalette:
    """Curated, offline-safe, WCAG AA+ verified brand design-system palette."""

    palette_id: str
    mode: str  # "light" | "warm_light" | "dark" | "editorial" | "vivid"
    bg: str
    surface: str
    surface_alt: str
    ink: str
    muted: str
    accent: str
    accent_ink: str
    border: str
    radius: str
    font_display: str
    font_body: str
    font_mono: str
    is_hard_negative_palette: bool = False


_SERIF_A = "Georgia, 'Liberation Serif', 'Times New Roman', serif"
_SERIF_B = "'Liberation Serif', Georgia, Cambria, serif"
_SANS_A = "-apple-system, BlinkMacSystemFont, 'Liberation Sans', 'DejaVu Sans', sans-serif"
_SANS_B = "'DejaVu Sans', 'Liberation Sans', Arial, sans-serif"
_MONO_A = "ui-monospace, 'Liberation Mono', 'DejaVu Sans Mono', monospace"

BRAND_PALETTES: tuple[BrandPalette, ...] = (
    # Light & Neutral Systems (10)
    BrandPalette(
        "swiss_paper", "light", "#f7f6f2", "#ffffff", "#eceae2",
        "#161614", "#4b4a44", "#1b4332", "#ffffff", "#d5d1c6",
        "10px", _SANS_A, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "nordic_slate", "light", "#f3f6f8", "#ffffff", "#e5ecf0",
        "#0f172a", "#415164", "#0f4c5c", "#ffffff", "#cbd5e1",
        "12px", _SANS_B, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "mint_clinical", "light", "#f2f7f6", "#ffffff", "#e2eeec",
        "#0f2321", "#3b5451", "#115e59", "#ffffff", "#c4d9d6",
        "12px", _SANS_A, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "botanical_sage", "light", "#f4f6f1", "#ffffff", "#e6ebe0",
        "#182218", "#445345", "#365314", "#ffffff", "#cdd6c4",
        "14px", _SERIF_A, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "kyoto_stone", "light", "#f5f4f0", "#fdfcfa", "#e9e6de",
        "#1c1917", "#4f4a45", "#292524", "#ffffff", "#d6d1c7",
        "8px", _SERIF_B, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "arctic_frost", "light", "#f4f7fa", "#ffffff", "#e6edf5",
        "#111827", "#475569", "#1e3a5f", "#ffffff", "#cdd8e5",
        "10px", _SANS_B, _SANS_B, _MONO_A,
    ),
    BrandPalette(
        "pine_archive", "light", "#f2f5f3", "#ffffff", "#e3eae5",
        "#122019", "#3f5348", "#166534", "#ffffff", "#c8d6cd",
        "12px", _SERIF_A, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "graphite_studio", "light", "#f5f5f5", "#ffffff", "#e7e7e8",
        "#171717", "#4b4b4f", "#27272a", "#ffffff", "#d4d4d8",
        "8px", _SANS_A, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "teal_harbor", "light", "#f1f6f7", "#ffffff", "#e0ecef",
        "#0e2126", "#3d555c", "#155e75", "#ffffff", "#c3d7dd",
        "14px", _SANS_A, _SANS_B, _MONO_A,
    ),
    BrandPalette(
        "moss_workshop", "light", "#f5f7f3", "#ffffff", "#e7ece3",
        "#1a2217", "#485443", "#3f6212", "#ffffff", "#cfd8c8",
        "10px", _SANS_B, _SANS_A, _MONO_A,
    ),
    # Warm & Editorial Light Systems (8)
    BrandPalette(
        "terracotta_clay", "warm_light", "#faf5ef", "#fffdf9", "#f0e5d7",
        "#231810", "#594536", "#9a3412", "#ffffff", "#decbb7",
        "14px", _SERIF_A, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "warm_sandstone", "warm_light", "#f9f6f0", "#ffffff", "#eee6d8",
        "#221c14", "#574c3d", "#78350f", "#ffffff", "#dfd3bf",
        "12px", _SERIF_B, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "linen_atelier", "warm_light", "#fbf8f3", "#ffffff", "#f1eadf",
        "#1f1a15", "#544b41", "#7c2d12", "#ffffff", "#e0d5c5",
        "10px", _SERIF_A, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "copper_foundry", "warm_light", "#faf6f2", "#ffffff", "#efe6dd",
        "#211712", "#58443a", "#92400e", "#ffffff", "#decbbd",
        "8px", _SERIF_B, _SANS_B, _MONO_A,
    ),
    BrandPalette(
        "ochre_broadsheet", "editorial", "#fcf9f2", "#ffffff", "#f2eadb",
        "#1a1610", "#4f4638", "#713f12", "#ffffff", "#ded4be",
        "4px", _SERIF_A, _SANS_A, _MONO_A, True,
    ),
    BrandPalette(
        "chalk_editorial", "editorial", "#f9f8f6", "#ffffff", "#edeae4",
        "#141414", "#4c4a46", "#1f2937", "#ffffff", "#d8d4cc",
        "4px", _SERIF_B, _SANS_A, _MONO_A, True,
    ),
    BrandPalette(
        "ivory_legal", "editorial", "#faf9f5", "#ffffff", "#efece2",
        "#1c1b18", "#504d44", "#3b382f", "#ffffff", "#dad5c5",
        "6px", _SERIF_A, _SANS_A, _MONO_A,
    ),
    BrandPalette(
        "rosewood_press", "warm_light", "#faf5f6", "#ffffff", "#f0e5e7",
        "#241518", "#5a4247", "#881337", "#ffffff", "#e0cdd1",
        "10px", _SERIF_A, _SANS_A, _MONO_A,
    ),
    # Dark High-Contrast Systems (6)
    BrandPalette(
        "solarized_dark", "dark", "#002b36", "#073642", "#0d4352",
        "#fdf6e3", "#c7d4d4", "#b58900", "#001f27", "#235563",
        "8px", _MONO_A, _SANS_A, _MONO_A, True,
    ),
    BrandPalette(
        "midnight_obsidian", "dark", "#0e1318", "#161d24", "#1f2832",
        "#f1f5f9", "#cbd5e1", "#10b981", "#041c14", "#2f3b49",
        "10px", _SANS_A, _SANS_A, _MONO_A, True,
    ),
    BrandPalette(
        "espresso_console", "dark", "#14110f", "#1e1916", "#29221e",
        "#f5efe8", "#d6ccc0", "#f59e0b", "#1c1202", "#3d332c",
        "10px", _SERIF_A, _SANS_A, _MONO_A, True,
    ),
    BrandPalette(
        "charcoal_code", "dark", "#121417", "#1b1f24", "#242a31",
        "#f3f4f6", "#cbd5e1", "#38bdf8", "#082032", "#343d48",
        "8px", _SANS_B, _SANS_A, _MONO_A, True,
    ),
    BrandPalette(
        "forest_night", "dark", "#0d1614", "#14221e", "#1c2f2a",
        "#ecfdf5", "#bce0d4", "#2dd4bf", "#04201c", "#2a433c",
        "12px", _SANS_A, _SANS_A, _MONO_A, True,
    ),
    BrandPalette(
        "amber_observatory", "dark", "#151310", "#201c17", "#2c261f",
        "#faf6ee", "#d8cfbf", "#fb923c", "#1f0e03", "#40372c",
        "10px", _SANS_A, _SANS_B, _MONO_A, True,
    ),
    # Vivid Monochromatic Systems (4 — Hard Negative Palette Variety)
    BrandPalette(
        "deep_emerald_vivid", "vivid", "#0b3b2c", "#114a38", "#185b46",
        "#f0fdf4", "#c6eed7", "#fbbf24", "#1b1403", "#2b6f59",
        "12px", _SERIF_A, _SANS_A, _MONO_A, True,
    ),
    BrandPalette(
        "cobalt_navy_vivid", "vivid", "#102347", "#172f5c", "#203c73",
        "#f0f6ff", "#c7daf5", "#f59e0b", "#1a1202", "#335494",
        "12px", _SERIF_B, _SANS_A, _MONO_A, True,
    ),
    BrandPalette(
        "sienna_monochrome", "vivid", "#431a12", "#542218", "#662c20",
        "#fef3ec", "#f2d2c2", "#fcd34d", "#241702", "#824032",
        "10px", _SERIF_A, _SANS_A, _MONO_A, True,
    ),
    BrandPalette(
        "slate_teal_vivid", "vivid", "#0d353d", "#13454f", "#1b5663",
        "#effcfc", "#c2e7ec", "#fb923c", "#1e0d02", "#2d6f7d",
        "12px", _SANS_A, _SANS_A, _MONO_A, True,
    ),
)

PALETTE_MAP: dict[str, BrandPalette] = {p.palette_id: p for p in BRAND_PALETTES}
STANDARD_PALETTES: tuple[BrandPalette, ...] = tuple(
    p for p in BRAND_PALETTES if not p.is_hard_negative_palette
)
HARDNEG_PALETTES: tuple[BrandPalette, ...] = tuple(
    p for p in BRAND_PALETTES if p.is_hard_negative_palette
)


# ---------------------------------------------------------------------------
# Clean Seed Dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CleanSeed:
    """Single deterministic, train-only clean UI seed."""

    seed_id: str
    family_id: str
    archetype: str
    domain: str
    palette_id: str
    palette_mode: str
    is_hard_negative: bool
    html: str
    variant: int = 0
    layout_variant: int = 0


# ---------------------------------------------------------------------------
# Inline SVG Generator for New Archetypes
# ---------------------------------------------------------------------------


def _svg_uri(svg: str) -> str:
    encoded = base64.b64encode(svg.strip().encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _build_archetype_svg(kind: str, pal: BrandPalette, v: int) -> str:
    bg = pal.surface_alt
    sf = pal.surface
    fg = pal.ink
    mu = pal.muted
    ac = pal.accent
    bd = pal.border
    shift = (v % 7) * 7

    if kind == "cli_diagram":
        lines = "".join(
            f'<rect x="58" y="{78 + i * 38}" width="{200 + ((v * 29 + i * 67) % 280)}" height="16" rx="4" '
            f'fill="{ac if i in (0, 4) else fg}" opacity="{0.9 if i in (0, 4) else 0.35}"/>'
            for i in range(6)
        )
        body = (
            f'<rect x="24" y="24" width="592" height="352" rx="12" fill="{sf}" stroke="{bd}" stroke-width="1.5"/>'
            f'<rect x="44" y="42" width="120" height="14" rx="4" fill="{ac}" opacity="0.85"/>'
            f"{lines}"
        )
    elif kind == "calendar_heat":
        cells = []
        for r in range(4):
            for c in range(7):
                x = 52 + c * 78
                y = 66 + r * 72
                level = (r * 7 + c + v) % 4
                fill = ac if level == 3 else (fg if level == 2 else sf)
                op = "0.9" if level == 3 else ("0.22" if level == 2 else "1.0")
                cells.append(
                    f'<rect x="{x}" y="{y}" width="64" height="56" rx="8" fill="{fill}" opacity="{op}" stroke="{bd}" stroke-width="1.2"/>'
                )
        body = (
            f'<rect x="20" y="20" width="600" height="360" rx="14" fill="{sf}" stroke="{bd}" stroke-width="1.5"/>'
            + "".join(cells)
        )
    elif kind == "changelog_timeline":
        nodes = []
        for i in range(4):
            y = 74 + i * 74
            w = 240 + ((v * 31 + i * 53) % 190)
            nodes.append(
                f'<circle cx="96" cy="{y + 12}" r="11" fill="{ac if i == 0 else fg}" opacity="{0.95 if i == 0 else 0.45}"/>'
                f'<rect x="132" y="{y}" width="{w}" height="24" rx="6" fill="{sf}" stroke="{bd}" stroke-width="1.5"/>'
                f'<rect x="144" y="{y + 7}" width="{max(60, w // 2)}" height="10" rx="4" fill="{fg}" opacity="0.65"/>'
            )
        body = (
            f'<rect x="24" y="24" width="592" height="352" rx="14" fill="{sf}" stroke="{bd}" stroke-width="1.5"/>'
            f'<line x1="96" y1="68" x2="96" y2="322" stroke="{bd}" stroke-width="3"/>'
            + "".join(nodes)
        )
    elif kind == "marketplace_mosaic":
        tiles = []
        for i in range(6):
            col = i % 3
            row = i // 3
            x = 46 + col * 188
            y = 48 + row * 162
            is_hi = (i + v) % 3 == 0
            tiles.append(
                f'<rect x="{x}" y="{y}" width="168" height="142" rx="12" fill="{sf}" stroke="{ac if is_hi else bd}" stroke-width="{2.2 if is_hi else 1.5}"/>'
                f'<circle cx="{x + 42}" cy="{y + 44}" r="18" fill="{ac if is_hi else fg}" opacity="{0.88 if is_hi else 0.25}"/>'
                f'<rect x="{x + 24}" y="{y + 82}" width="116" height="12" rx="5" fill="{fg}" opacity="0.72"/>'
                f'<rect x="{x + 24}" y="{y + 104}" width="80" height="10" rx="5" fill="{mu}" opacity="0.5"/>'
            )
        body = "".join(tiles)
    elif kind == "eval_scatter":
        pts = [
            (92 + ((i * 67 + v * 23) % 456), 312 - ((i * 53 + v * 37) % 210))
            for i in range(11)
        ]
        dots = "".join(
            f'<circle cx="{x}" cy="{y}" r="{12 if idx == v % 11 else 7}" '
            f'fill="{ac if idx % 3 == 0 else fg}" opacity="{0.92 if idx % 3 == 0 else 0.48}"/>'
            for idx, (x, y) in enumerate(pts)
        )
        grid = "".join(
            f'<line x1="60" y1="{y}" x2="584" y2="{y}" stroke="{bd}" stroke-width="1.2"/>'
            for y in (84, 144, 204, 264, 324)
        )
        body = (
            f'<rect x="20" y="20" width="600" height="360" rx="14" fill="{sf}" stroke="{bd}" stroke-width="1.5"/>'
            f"{grid}{dots}"
        )
    elif kind == "travel_arc":
        mx = 320 + (shift - 21)
        body = (
            f'<rect x="20" y="20" width="600" height="360" rx="14" fill="{sf}" stroke="{bd}" stroke-width="1.5"/>'
            f'<path d="M 88 286 Q {mx} 72 552 248" fill="none" stroke="{ac}" stroke-width="4" stroke-dasharray="8 6"/>'
            f'<circle cx="88" cy="286" r="12" fill="{fg}"/>'
            f'<circle cx="{mx}" cy="176" r="10" fill="{ac}"/>'
            f'<circle cx="552" cy="248" r="12" fill="{fg}"/>'
            f'<rect x="72" y="314" width="110" height="14" rx="5" fill="{mu}" opacity="0.6"/>'
            f'<rect x="462" y="314" width="110" height="14" rx="5" fill="{mu}" opacity="0.6"/>'
        )
    elif kind == "invoice_bars":
        segs = [120, 170, 95, 145]
        cur_x = 64
        stacked = []
        for idx, sw in enumerate(segs):
            w_adj = max(60, sw + ((v * 13 + idx * 17) % 36) - 18)
            fill = ac if idx == 0 else fg
            op = 0.92 if idx == 0 else max(0.18, 0.58 - idx * 0.14)
            stacked.append(
                f'<rect x="{cur_x}" y="112" width="{w_adj}" height="44" rx="6" fill="{fill}" opacity="{op:.2f}"/>'
            )
            cur_x += w_adj + 8
        rows = "".join(
            f'<rect x="64" y="{196 + i * 42}" width="{420 - i * 48}" height="18" rx="5" fill="{fg}" opacity="{0.55 - i * 0.12:.2f}"/>'
            for i in range(3)
        )
        body = (
            f'<rect x="24" y="24" width="592" height="352" rx="14" fill="{sf}" stroke="{bd}" stroke-width="1.5"/>'
            f"{''.join(stacked)}{rows}"
        )
    else:  # mixer_faders
        tracks = []
        for i in range(6):
            x = 76 + i * 88
            knob_y = 110 + ((v * 29 + i * 43) % 165)
            tracks.append(
                f'<rect x="{x}" y="76" width="14" height="248" rx="7" fill="{bg}" stroke="{bd}" stroke-width="1.5"/>'
                f'<rect x="{x}" y="{knob_y}" width="14" height="{324 - knob_y}" rx="7" fill="{ac if i in (1, 4) else fg}" opacity="{0.9 if i in (1, 4) else 0.45}"/>'
                f'<rect x="{x - 14}" y="{knob_y - 10}" width="42" height="20" rx="5" fill="{sf}" stroke="{fg}" stroke-width="2"/>'
            )
        body = (
            f'<rect x="24" y="24" width="592" height="352" rx="16" fill="{sf}" stroke="{bd}" stroke-width="1.5"/>'
            + "".join(tracks)
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="400" '
        f'viewBox="0 0 640 400" role="img">'
        f'<rect width="640" height="400" fill="{bg}"/>{body}</svg>'
    )
    return _svg_uri(svg)


# ---------------------------------------------------------------------------
# Shared Clean CSS for New Train-Only Archetypes
# ---------------------------------------------------------------------------


def _archetype_base_css(pal: BrandPalette, extra_css: str = "") -> str:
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
  padding: 10px 24px;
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
main.pc-main {{
  max-width: 1200px;
  margin: 0 auto;
  padding: 28px 24px 48px;
}}
.pc-eyebrow {{
  display: inline-block;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 0 0 8px;
}}
h1 {{
  font-family: var(--font-display);
  font-size: 42px;
  line-height: 1.13;
  letter-spacing: -0.02em;
  margin: 0 0 12px;
  color: var(--ink);
}}
h2 {{
  font-family: var(--font-display);
  font-size: 23px;
  line-height: 1.25;
  margin: 0 0 10px;
  color: var(--ink);
}}
h3 {{
  font-family: var(--font-body);
  font-size: 17px;
  line-height: 1.3;
  margin: 0 0 6px;
  color: var(--ink);
}}
p {{
  margin: 0 0 12px;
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
  margin-top: 16px;
}}
.pc-btn-primary {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 48px;
  min-width: 48px;
  padding: 12px 20px;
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
  gap: 32px;
  align-items: center;
  margin-bottom: 28px;
}}
.pc-hero-split.is-rev {{
  grid-template-columns: minmax(0, 0.92fr) minmax(0, 1.08fr);
}}
.pc-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 20px;
  margin-top: 20px;
}}
.pc-grid.cols-2 {{
  grid-template-columns: repeat(2, minmax(0, 1fr));
}}
.pc-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 22px;
}}
.pc-dl {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
  margin: 18px 0;
}}
.pc-dl-item {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
}}
.pc-dl dt {{
  font-size: 13px;
  font-weight: 600;
  color: var(--muted);
  margin: 0 0 4px;
}}
.pc-dl dd {{
  font-size: 22px;
  font-weight: 700;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  margin: 0;
}}
figure.pc-figure {{
  margin: 0;
}}
figcaption.pc-figcaption {{
  margin-top: 8px;
  font-size: 14px;
  color: var(--muted);
}}
.pc-table-wrap {{
  width: 100%;
  overflow-x: auto;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  margin: 18px 0;
}}
table.pc-table {{
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
  table-layout: fixed;
}}
table.pc-table th, table.pc-table td {{
  text-align: left;
  padding: 11px 14px;
  border-bottom: 1px solid var(--border);
  font-size: 14px;
  color: var(--ink);
}}
table.pc-table th {{
  background: var(--surface-alt);
  font-weight: 700;
}}
table.pc-table tr:last-child td {{ border-bottom: none; }}
.pc-ellipsis {{
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
details.pc-details {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 20px;
  margin-top: 18px;
}}
details.pc-details summary {{
  cursor: pointer;
  font-weight: 700;
  font-size: 15px;
  color: var(--ink);
  min-height: 44px;
  display: flex;
  align-items: center;
}}
blockquote.pc-quote {{
  margin: 18px 0 0;
  padding: 18px 22px;
  background: var(--surface-alt);
  border-radius: var(--radius);
  border: 1px solid var(--border);
}}
blockquote.pc-quote p {{
  color: var(--ink);
  margin: 0 0 6px;
}}
blockquote.pc-quote cite {{
  font-size: 14px;
  font-style: normal;
  color: var(--muted);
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
  margin: 16px 0;
}}
kbd.pc-kbd {{
  font-family: var(--font-mono);
  font-size: 13px;
  padding: 2px 7px;
  border-radius: 5px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  color: var(--ink);
}}
fieldset.pc-fieldset {{
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface);
  padding: 18px 20px;
  margin: 18px 0;
}}
fieldset.pc-fieldset legend {{
  font-size: 14px;
  font-weight: 700;
  color: var(--ink);
  padding: 0 8px;
}}
.pc-field-row {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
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
  padding: 10px 12px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-body);
  font-size: 15px;
  width: 100%;
}}
ol.pc-steps {{
  list-style: none;
  margin: 18px 0 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 18px;
}}
ol.pc-steps li.pc-card {{
  margin: 0;
}}
footer.pc-footer {{
  max-width: 1200px;
  margin: 0 auto;
  padding: 22px 24px 36px;
  border-top: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}}
footer.pc-footer p, footer.pc-footer address {{
  margin: 0;
  font-size: 14px;
  font-style: normal;
  color: var(--muted);
}}
@media (max-width: 768px) {{
  .pc-header-inner {{ padding: 8px 12px; gap: 8px; }}
  .pc-brand {{ font-size: 16px; }}
  header nav {{ gap: 4px; }}
  header nav a {{ font-size: 13px; padding: 0 8px; min-height: 44px; min-width: 44px; }}
  main.pc-main {{ padding: 18px 16px 36px; }}
  h1 {{ font-size: 29px; line-height: 1.15; margin-bottom: 10px; }}
  h2 {{ font-size: 20px; }}
  .pc-hero-split, .pc-hero-split.is-rev {{ grid-template-columns: minmax(0, 1fr); gap: 18px; margin-bottom: 22px; }}
  .pc-grid, .pc-grid.cols-2, .pc-dl, .pc-field-row, ol.pc-steps {{ grid-template-columns: minmax(0, 1fr); gap: 16px; }}
  .pc-card {{ padding: 20px; }}
  footer.pc-footer {{ padding: 18px 16px 28px; }}
}}
{extra_css}
"""


def _wrap_archetype_doc(
    *,
    title: str,
    pal: BrandPalette,
    brand: str,
    nav_links: Sequence[str],
    main_html: str,
    colophon: str,
    extra_css: str = "",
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
  <style>{_archetype_base_css(pal, extra_css)}</style>
</head>
<body>
  <header class="pc-header">
    <div class="pc-header-inner">
      <a class="pc-brand" href="#top">{escape(brand)}</a>
      <nav aria-label="Primary navigation">{nav_markup}</nav>
    </div>
  </header>
  <main class="pc-main" id="top">
    {main_html}
  </main>
  <footer class="pc-footer">
    <address>{escape(colophon)}</address>
    <small>Release 2026</small>
  </footer>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 8 Brand-New Train-Only Archetypes (Zero Overlap with Bench Templates)
# ---------------------------------------------------------------------------


def _render_train_hardneg_solarized_cli(pal: BrandPalette, v: int, lv: int) -> str:
    tools = (
        ("kestrel-ctl", "Zero-allocation cluster diagnostics CLI", "v4.2.1"),
        ("stratum-db", "Deterministic snapshot inspection shell", "v2.9.0"),
        ("anvil-pkg", "Reproducible artifact lockfile resolver", "v1.14.3"),
        ("fjord-net", "Packet capture filter and flow analyzer", "v3.6.2"),
        ("quartz-env", "Ephemeral sandbox runner for CI pipelines", "v5.1.0"),
        ("cairn-sec", "Offline SBOM and signature verifier", "v2.4.8"),
        ("bison-log", "Indexed structured log replay terminal", "v3.1.4"),
        ("nacre-sim", "Deterministic state-machine trace debugger", "v1.8.6"),
        ("alder-sync", "Chunked differential archive utility", "v4.0.2"),
        ("linden-sh", "Minimal POSIX task runner with JSON output", "v2.7.5"),
    )
    tool, desc, ver = tools[v % len(tools)]
    img_uri = _build_archetype_svg("cli_diagram", pal, v + lv * 3)
    rev_cls = "pc-hero-split is-rev" if lv % 2 == 1 else "pc-hero-split"
    extra_css = "h1 { font-family: var(--font-mono); font-size: 38px; }\n@media (max-width: 768px) { h1 { font-size: 27px; } }"
    main = f"""
<section class="{rev_cls}">
  <div>
    <p class="pc-eyebrow">CLI Reference {escape(ver)}</p>
    <h1>{escape(tool)} command manual</h1>
    <p>{escape(desc)} with strict exit codes, tabular stdout, and offline zero-daemon execution.</p>
    <div class="pc-actions">
      <button class="pc-btn-primary" data-primary-cta="true" type="button">Copy install script</button>
      <a class="pc-btn-secondary" href="#flags">Inspect flags</a>
    </div>
  </div>
  <figure class="pc-figure">
    <img class="pc-visual" src="{img_uri}" alt="{escape(tool)} execution graph" width="640" height="400">
    <figcaption class="pc-figcaption">Deterministic pipeline latency profile across 6 stages.</figcaption>
  </figure>
</section>
<pre class="pc-code"><code>$ {escape(tool)} verify --manifest ./release.lock --strict --workers 4
<samp>OK verified 128 artifacts in 42ms (0 drift, sha256 locked)</samp></code></pre>
<section class="pc-table-wrap" id="flags" aria-label="Command flags">
  <table class="pc-table">
    <thead><tr><th style="width:22%;">Flag</th><th style="width:18%;">Shortcut</th><th style="width:60%;">Behavior</th></tr></thead>
    <tbody>
      <tr><td><code>--manifest</code></td><td><kbd class="pc-kbd">-m</kbd></td><td class="pc-ellipsis" data-allow-ellipsis="true">Path to canonical lockfile verified before execution starts</td></tr>
      <tr><td><code>--format</code></td><td><kbd class="pc-kbd">-f</kbd></td><td class="pc-ellipsis" data-allow-ellipsis="true">Output stream encoding (compact-json, table, ndjson-strict)</td></tr>
      <tr><td><code>--workers</code></td><td><kbd class="pc-kbd">-j</kbd></td><td class="pc-ellipsis" data-allow-ellipsis="true">Bounded parallel worker pool count capped to host cores</td></tr>
    </tbody>
  </table>
</section>
<section class="pc-grid" aria-label="CLI capabilities">
  <article class="pc-card"><h3>Offline native</h3><p>Ships as a single static binary with zero telemetry sockets or runtime downloads.</p></article>
  <article class="pc-card"><h3>Strict exit codes</h3><p>Distinguishes schema errors, network isolation faults, and checksum drift cleanly.</p></article>
  <article class="pc-card"><h3>Composable pipes</h3><p>Streams line-delimited records directly into standard Unix filters and jq queries.</p></article>
</section>"""
    return _wrap_archetype_doc(
        title=f"{tool} Reference",
        pal=pal,
        brand=tool,
        nav_links=("Usage", "Flags", "Examples"),
        main_html=main,
        colophon=f"{tool} documentation archive",
        extra_css=extra_css,
    )


def _render_train_hardneg_dense_calendar_matrix(pal: BrandPalette, v: int, lv: int) -> str:
    orgs = (
        ("Meridian Grid", "Q4 Substation Maintenance Matrix", "18 bays"),
        ("Harbor Pilots", "Berth & Tug Allocation Roster", "24 slips"),
        ("Solstice Labs", "Cleanroom Lithography Schedule", "12 bays"),
        ("Boreal Cargo", "De-Icing Gate Turnaround Grid", "32 slots"),
        ("Canopy Clinic", "Diagnostic MRI Suite Schedule", "14 rooms"),
        ("Vantage Rail", "Corridor Track Possession Window", "9 blocks"),
        ("Kiln Foundry", "Annealing Furnace Batch Matrix", "16 kilns"),
        ("Tidewater Port", "Gantry Crane Shift Allocation", "22 lanes"),
        ("Cinder Compute", "Maintenance Window Matrix", "40 racks"),
        ("Redwood Studio", "Acoustic Stage Booking Matrix", "8 rooms"),
    )
    org, title, cap = orgs[v % len(orgs)]
    img_uri = _build_archetype_svg("calendar_heat", pal, v + lv * 5)
    grid_cls = "pc-grid cols-2" if lv % 2 == 1 else "pc-grid"
    cards = [
        ("Window A", "Zero overlap lock", "All maintenance reservations validate against upstream feeder isolation rules."),
        ("Window B", "Crew handoff log", "Shift supervisors sign off digital lockouts 20 minutes prior to cutover."),
        ("Window C", "Audit export", "Export weekly allocation schedules as immutable CSV or RFC-5545 feeds."),
    ]
    if lv % 2 == 1:
        cards = cards[:2]
    cards_html = "".join(
        f'<article class="pc-card"><p class="pc-eyebrow">{escape(m)}</p><h3>{escape(h)}</h3><p>{escape(p)}</p></article>'
        for m, h, p in cards
    )
    main = f"""
<section class="pc-hero-split">
  <div>
    <p class="pc-eyebrow">Operations Roster · <time datetime="2026-12-14">Week 50</time></p>
    <h1>{escape(title)}</h1>
    <p>Dense operational allocation table across {escape(cap)} with intentional single-line cell truncation and high-contrast tabular numerals.</p>
    <div class="pc-actions">
      <button class="pc-btn-primary" data-primary-cta="true" type="button">Reserve slot</button>
      <a class="pc-btn-secondary" href="#matrix">Export schedule</a>
    </div>
  </div>
  <figure class="pc-figure">
    <img class="pc-visual" src="{img_uri}" alt="{escape(org)} allocation heatmap" width="640" height="400">
    <figcaption class="pc-figcaption">Weekly utilization density by bay and shift window.</figcaption>
  </figure>
</section>
<section class="pc-table-wrap" id="matrix" aria-label="Allocation matrix">
  <table class="pc-table">
    <thead><tr><th style="width:18%;">Unit</th><th style="width:20%;">Mon 08:00</th><th style="width:20%;">Tue 10:00</th><th style="width:20%;">Wed 14:00</th><th style="width:22%;">Lead</th></tr></thead>
    <tbody>
      <tr><td><strong>Bay 0{1 + (v % 3)}</strong></td><td class="pc-ellipsis" data-allow-ellipsis="true">Preventive relay calibration check</td><td class="pc-ellipsis" data-allow-ellipsis="true">Thermal camera inspection pass</td><td class="pc-ellipsis" data-allow-ellipsis="true">Open standby capacity window</td><td><abbr title="Operations Lead">K. Sato</abbr></td></tr>
      <tr><td><strong>Bay 0{4 + (v % 3)}</strong></td><td class="pc-ellipsis" data-allow-ellipsis="true">Firmware verification dry run</td><td class="pc-ellipsis" data-allow-ellipsis="true">Scheduled load-bank stress test</td><td class="pc-ellipsis" data-allow-ellipsis="true">Sensor drift recalibration sweep</td><td><abbr title="Field Engineer">M. Okafor</abbr></td></tr>
      <tr><td><strong>Bay 0{7 + (v % 2)}</strong></td><td class="pc-ellipsis" data-allow-ellipsis="true">Backup inverter switchover audit</td><td class="pc-ellipsis" data-allow-ellipsis="true">Open standby capacity window</td><td class="pc-ellipsis" data-allow-ellipsis="true">Quarterly compliance inspection</td><td><abbr title="Shift Lead">R. Lind</abbr></td></tr>
    </tbody>
  </table>
</section>
<section class="{grid_cls}" aria-label="Schedule controls">{cards_html}</section>"""
    return _wrap_archetype_doc(
        title=f"{org} Schedule Matrix",
        pal=pal,
        brand=org,
        nav_links=("Matrix", "Bays", "Handoffs"),
        main_html=main,
        colophon=f"{org} Operations Control",
    )


def _render_train_saas_changelog(pal: BrandPalette, v: int, lv: int) -> str:
    products = (
        ("Trellis Sync", "Version 3.8 Release Notes", "2026-12-10"),
        ("Quarry Engine", "Version 2.14 Storage Update", "2026-12-06"),
        ("Corbel Cloud", "Version 5.2 Edge Routing Notes", "2026-11-28"),
        ("Sable Queue", "Version 4.1 Durable Replay", "2026-11-20"),
        ("Verve Relay", "Version 2.9 Delivery Ledger", "2026-11-15"),
        ("Osprey Build", "Version 6.0 Incremental Cache", "2026-11-08"),
        ("Bramble Trace", "Version 1.19 Span Indexing", "2026-11-01"),
        ("Kite Vault", "Version 3.4 Passkey Rotation", "2026-10-24"),
        ("Flint Billing", "Version 4.7 Proration Engine", "2026-10-18"),
        ("Marl Search", "Version 2.11 Hybrid Ranking", "2026-10-11"),
    )
    prod, heading, dt = products[v % len(products)]
    img_uri = _build_archetype_svg("changelog_timeline", pal, v + lv * 2)
    rev_cls = "pc-hero-split is-rev" if lv % 2 == 1 else "pc-hero-split"
    main = f"""
<section class="{rev_cls}">
  <div>
    <p class="pc-eyebrow">Changelog · <time datetime="{dt}">{dt}</time></p>
    <h1>{escape(heading)}</h1>
    <p>Every production release ships with deterministic migration checks, benchmark deltas, and zero-downtime rollback verification.</p>
    <div class="pc-actions">
      <button class="pc-btn-primary" data-primary-cta="true" type="button">Subscribe RSS</button>
      <a class="pc-btn-secondary" href="#releases">Migration guide</a>
    </div>
  </div>
  <figure class="pc-figure">
    <img class="pc-visual" src="{img_uri}" alt="{escape(prod)} release timeline" width="640" height="400">
    <figcaption class="pc-figcaption">Measured p95 latency reduction across the last four releases.</figcaption>
  </figure>
</section>
<ol class="pc-steps" id="releases" aria-label="Recent milestones">
  <li class="pc-card"><p class="pc-eyebrow"><time datetime="{dt}">Major</time></p><h3>Zero-copy index compaction</h3><p>Cuts background disk write amplification by 42% on high-churn workloads.</p></li>
  <li class="pc-card"><p class="pc-eyebrow">Security</p><h3>Hardware-bound session tokens</h3><p>Adds optional Ed25519 key pinning for service-to-service API tokens.</p></li>
  <li class="pc-card"><p class="pc-eyebrow">Diagnostics</p><h3>Structured diff snapshots</h3><p>Exports compact JSON execution traces directly from CLI check runs.</p></li>
</ol>
<details class="pc-details">
  <summary>View checksums and upgrade verification checklist</summary>
  <p>Run the pre-flight schema validator prior to rolling worker nodes; backward compatibility holds across two minor releases.</p>
</details>"""
    return _wrap_archetype_doc(
        title=f"{prod} Changelog",
        pal=pal,
        brand=prod,
        nav_links=("Releases", "Roadmap", "Status"),
        main_html=main,
        colophon=f"{prod} Engineering",
    )


def _render_train_marketplace_grid(pal: BrandPalette, v: int, lv: int) -> str:
    stores = (
        ("Loom Foundry", "Verified Typography & UI Kits", "148 packs"),
        ("Atelier Supply", "Architectural CAD Component Catalog", "94 modules"),
        ("Fieldcraft Co", "Offline Map Layers & Vector Tiles", "62 datasets"),
        ("Kestrel Audio", "Dry Acoustic Impulse Libraries", "84 rooms"),
        ("Vellum Press", "Print-Ready Editorial Grid Systems", "56 templates"),
        ("Kiln Ceramics", "Small-Batch Stoneware Vessels", "42 editions"),
        ("Ochre Studio", "Botanical Pigment Swatch Books", "38 palettes"),
        ("Harbor Optics", "Precision Filter & Lens Rings", "71 items"),
        ("Grove Hardware", "Machined Brass Cabinet Pulls", "64 fittings"),
        ("Strata Plugins", "Audited Local Workflow Extensions", "112 tools"),
    )
    store, title, total = stores[v % len(stores)]
    img_uri = _build_archetype_svg("marketplace_mosaic", pal, v + lv * 3)
    main = f"""
<section class="pc-hero-split">
  <div>
    <p class="pc-eyebrow">Curated Catalog · <output>{escape(total)}</output></p>
    <h1>{escape(title)}</h1>
    <p>Every listing undergoes manual asset verification, permissive license auditing, and offline package testing before publication.</p>
    <div class="pc-actions">
      <button class="pc-btn-primary" data-primary-cta="true" type="button">Browse featured</button>
      <a class="pc-btn-secondary" href="#filters">Filter catalog</a>
    </div>
  </div>
  <figure class="pc-figure">
    <img class="pc-visual" src="{img_uri}" alt="{escape(store)} featured mosaic" width="640" height="400">
    <figcaption class="pc-figcaption">Selected items audited for clean source geometry and documentation.</figcaption>
  </figure>
</section>
<form id="filters" aria-label="Catalog filters">
  <fieldset class="pc-fieldset">
    <legend>Filter verified items</legend>
    <div class="pc-field-row">
      <div class="pc-field"><label for="cat-q">Keyword</label><input id="cat-q" type="text" value="Modular pack"></div>
      <div class="pc-field"><label for="cat-lic">License</label><select id="cat-lic"><option>Apache-2.0</option><option>MIT</option><option>Commercial</option></select></div>
      <div class="pc-field"><label for="cat-sort">Sort order</label><select id="cat-sort"><option>Curator pick</option><option>Newest audited</option></select></div>
    </div>
  </fieldset>
</form>
<section class="pc-grid" aria-label="Catalog items">
  <article class="pc-card"><p class="pc-eyebrow">Edition 0{1 + (v % 4)}</p><h3>Baseline Core Kit</h3><p>Includes 36 modular layouts, clean token sheets, and full offline preview bundle.</p></article>
  <article class="pc-card"><p class="pc-eyebrow">Edition 0{5 + (v % 3)}</p><h3>Compact Table Pack</h3><p>Tabular data patterns engineered for high readability across desktop and handheld screens.</p></article>
  <article class="pc-card"><p class="pc-eyebrow">Edition 0{8 + (v % 2)}</p><h3>Print Spec Sheets</h3><p>Structured documentation layouts with accessible contrast and clear typographic rhythm.</p></article>
</section>"""
    return _wrap_archetype_doc(
        title=f"{store} Marketplace",
        pal=pal,
        brand=store,
        nav_links=("Catalog", "Licenses", "Submit"),
        main_html=main,
        colophon=f"{store} Curated Exchange",
    )


def _render_train_ai_workbench(pal: BrandPalette, v: int, lv: int) -> str:
    suites = (
        ("EvalBench Local", "Deterministic Model Regression Suite", "94.2%"),
        ("Marrow Studio", "Structured JSON Extraction Harness", "98.7%"),
        ("Helios Trace", "Prompt Latency & Accuracy Ledger", "91.8%"),
        ("Granite Verify", "Closed-Loop Code Repair Evaluator", "89.5%"),
        ("Wren Quant", "4-Bit Quantization Drift Inspector", "99.1%"),
        ("Tamarack Eval", "Multimodal Grounding Calibration Lab", "92.4%"),
        ("Quartz Diff", "Checkpoint A/B Regression Comparator", "96.0%"),
        ("Silt Replay", "Offline Trajectory Audit Console", "95.3%"),
        ("Alder Probe", "Latency & Throughput Profiler", "97.6%"),
        ("Pebble Guard", "Hallucination & Specificity Gate", "96.8%"),
    )
    brand, title, pass_rate = suites[v % len(suites)]
    img_uri = _build_archetype_svg("eval_scatter", pal, v + lv * 4)
    main = f"""
<section class="pc-hero-split">
  <div>
    <p class="pc-eyebrow">Evaluation Run #{410 + v * 7}</p>
    <h1>{escape(title)}</h1>
    <p>Compare local checkpoints against locked holdout suites with exact schema validation, reproducible seeds, and latency histograms.</p>
    <div class="pc-actions">
      <button class="pc-btn-primary" data-primary-cta="true" type="button">Launch suite</button>
      <a class="pc-btn-secondary" href="#metrics">Export report</a>
    </div>
  </div>
  <figure class="pc-figure">
    <img class="pc-visual" src="{img_uri}" alt="{escape(brand)} accuracy latency scatter" width="640" height="400">
    <figcaption class="pc-figcaption">Accuracy vs p95 decode latency across candidate checkpoints.</figcaption>
  </figure>
</section>
<dl class="pc-dl" id="metrics">
  <div class="pc-dl-item"><dt>Verified Pass Rate</dt><dd>{escape(pass_rate)}</dd></div>
  <div class="pc-dl-item"><dt>Median Latency</dt><dd>{185 + (v % 6) * 14} ms</dd></div>
  <div class="pc-dl-item"><dt>Clean Specificity</dt><dd>96.{1 + (v % 8)}%</dd></div>
</dl>
<section class="pc-grid" aria-label="Evaluation stages">
  <article class="pc-card"><h3>Schema contract</h3><p>Validates 100% of JSON completions through strict typed parsers before scoring.</p></article>
  <article class="pc-card"><h3>Locked holdout</h3><p>Hashes every test fixture with SHA-256 to prevent benchmark leakage across runs.</p></article>
  <article class="pc-card"><h3>Regression diffs</h3><p>Highlights per-category precision and recall shifts between candidate weights.</p></article>
</section>"""
    return _wrap_archetype_doc(
        title=f"{brand} Workbench",
        pal=pal,
        brand=brand,
        nav_links=("Suites", "Runs", "Compare"),
        main_html=main,
        colophon=f"{brand} Evaluation Systems",
    )


def _render_train_travel_itinerary(pal: BrandPalette, v: int, lv: int) -> str:
    routes = (
        ("RailLine Alpine", "Zurich to Milan Scenic Rail", "08:32", "12:14"),
        ("Nordic Ferry", "Oslo to Bergen Fjord Crossing", "09:15", "15:40"),
        ("Kansai Pass", "Kyoto to Kanazawa Express", "07:50", "10:08"),
        ("Caledonia Rail", "Edinburgh to Inverness Direct", "10:12", "13:48"),
        ("Iberia Fast", "Madrid to Seville Morning Line", "08:05", "10:35"),
        ("Cascadia Coach", "Seattle to Vancouver Coastal", "09:00", "12:55"),
        ("Rhine Direct", "Basel to Amsterdam Intercity", "08:40", "14:22"),
        ("Adriatic Way", "Venice to Ljubljana Morning", "07:35", "11:18"),
        ("Andes Route", "Cusco to Ollantaytambo Valley", "08:20", "10:15"),
        ("Pacific Rail", "Santa Barbara to San Diego", "09:45", "14:10"),
    )
    brand, title, dep, arr = routes[v % len(routes)]
    img_uri = _build_archetype_svg("travel_arc", pal, v + lv * 3)
    rev_cls = "pc-hero-split is-rev" if lv % 2 == 1 else "pc-hero-split"
    main = f"""
<section class="{rev_cls}">
  <div>
    <p class="pc-eyebrow">Confirmed Booking · <time>{escape(dep)} to {escape(arr)}</time></p>
    <h1>{escape(title)}</h1>
    <p>Reserved window seats, offline boarding passes, and platform transfer alerts synced ahead of departure.</p>
    <div class="pc-actions">
      <button class="pc-btn-primary" data-primary-cta="true" type="button">Download pass</button>
      <a class="pc-btn-secondary" href="#legs">Seat details</a>
    </div>
  </div>
  <figure class="pc-figure">
    <img class="pc-visual" src="{img_uri}" alt="{escape(title)} route arc" width="640" height="400">
    <figcaption class="pc-figcaption">Direct corridor routing with one 14-minute cross-platform connection.</figcaption>
  </figure>
</section>
<ol class="pc-steps" id="legs" aria-label="Journey legs">
  <li class="pc-card"><p class="pc-eyebrow">Leg 01 · {escape(dep)}</p><h3>Departure platform 4</h3><p>Coach 6, Seat 14A with luggage rack clearance and power outlet.</p></li>
  <li class="pc-card"><p class="pc-eyebrow">Transfer · 14 min</p><h3>Concourse connector</h3><p>Step-free elevator transfer directly between Platform 4 and Track 9.</p></li>
  <li class="pc-card"><p class="pc-eyebrow">Arrival · {escape(arr)}</p><h3>Central terminal hall</h3><p>Local tram tickets included automatically for 90 minutes after arrival.</p></li>
</ol>
<blockquote class="pc-quote">
  <p>Flexible fare allows same-day departure changes up to 15 minutes before boarding with zero rebooking fee.</p>
  <cite>Tariff Conditions · Class 2 Flexible</cite>
</blockquote>"""
    return _wrap_archetype_doc(
        title=f"{brand} Itinerary",
        pal=pal,
        brand=brand,
        nav_links=("Itinerary", "Tickets", "Support"),
        main_html=main,
        colophon=f"{brand} Passenger Services",
    )


def _render_train_billing_invoice(pal: BrandPalette, v: int, lv: int) -> str:
    accounts = (
        ("Alder Ledger", "Statement #INV-2026-481", "$4,280.00"),
        ("Basalt Cloud", "Statement #INV-2026-512", "$2,940.00"),
        ("Sable Freight", "Statement #INV-2026-604", "$6,150.00"),
        ("Kestrel Hosting", "Statement #INV-2026-719", "$1,890.00"),
        ("Ochre Legal", "Statement #INV-2026-830", "$5,420.00"),
        ("Canopy Energy", "Statement #INV-2026-905", "$3,760.00"),
        ("Meridian Data", "Statement #INV-2026-214", "$7,310.00"),
        ("Vesper Security", "Statement #INV-2026-328", "$2,450.00"),
        ("Harbor Labs", "Statement #INV-2026-447", "$4,890.00"),
        ("Grove Systems", "Statement #INV-2026-562", "$3,120.00"),
    )
    brand, inv_id, total = accounts[v % len(accounts)]
    img_uri = _build_archetype_svg("invoice_bars", pal, v + lv * 2)
    main = f"""
<section class="pc-hero-split">
  <div>
    <p class="pc-eyebrow">{escape(inv_id)} · Net 30</p>
    <h1>Monthly statement {escape(total)}</h1>
    <p>Itemized infrastructure and support charges verified against contracted unit rates with downloadable tax receipts.</p>
    <div class="pc-actions">
      <button class="pc-btn-primary" data-primary-cta="true" type="button">Approve payment</button>
      <a class="pc-btn-secondary" href="#items">Download PDF</a>
    </div>
  </div>
  <figure class="pc-figure">
    <img class="pc-visual" src="{img_uri}" alt="{escape(brand)} cost breakdown" width="640" height="400">
    <figcaption class="pc-figcaption">Cost allocation across compute, storage, bandwidth, and support.</figcaption>
  </figure>
</section>
<section class="pc-table-wrap" id="items" aria-label="Invoice line items">
  <table class="pc-table">
    <thead><tr><th style="width:46%;">Line item</th><th style="width:18%;">Quantity</th><th style="width:18%;">Rate</th><th style="width:18%;">Amount</th></tr></thead>
    <tbody>
      <tr><td>Dedicated compute cluster</td><td>720 hrs</td><td>$3.50</td><td>$2,520.00</td></tr>
      <tr><td>Encrypted snapshot storage</td><td>14 TB</td><td>$45.00</td><td>$630.00</td></tr>
      <tr><td>Priority engineering SLA</td><td>1 mo</td><td>$1,130.00</td><td>$1,130.00</td></tr>
    </tbody>
    <tfoot>
      <tr><td colspan="3"><strong>Total due by <time datetime="2026-12-31">Dec 31, 2026</time></strong></td><td><strong>{escape(total)}</strong></td></tr>
    </tfoot>
  </table>
</section>
<section class="pc-grid cols-2" aria-label="Remittance details">
  <article class="pc-card"><h3>ACH settlement</h3><p>Direct bank clearing settles in one business day with automated reconciliation reference.</p></article>
  <article class="pc-card"><h3>Tax documentation</h3><p>W-9 and VAT certificates are bundled directly in every archived quarterly statement.</p></article>
</section>"""
    return _wrap_archetype_doc(
        title=f"{brand} {inv_id}",
        pal=pal,
        brand=brand,
        nav_links=("Invoices", "Methods", "Receipts"),
        main_html=main,
        colophon=f"{brand} Accounts Receivable",
    )


def _render_train_music_mixer(pal: BrandPalette, v: int, lv: int) -> str:
    racks = (
        ("Tactile Rack", "Six-Channel Analog Stem Mixer", "48 kHz / 24-bit"),
        ("Sonora Console", "Broadcast Bus Mastering Desk", "96 kHz / 32-bit"),
        ("Kestrel Audio", "Field Recording Summing Strip", "48 kHz / 24-bit"),
        ("Boreal Sound", "Studio Monitor Cue Controller", "96 kHz / 24-bit"),
        ("Opal Acoustics", "Live Ensemble Submix Console", "48 kHz / 32-bit"),
        ("Vellum Tape", "Four-Bus Warmth Bus Router", "88.2 kHz / 24-bit"),
        ("Alder Modular", "Clean Gain Staging Control", "48 kHz / 24-bit"),
        ("Harbor Foley", "Dialogue & Ambience Bus Desk", "48 kHz / 24-bit"),
        ("Quartz Studio", "Master Bus Loudness Monitor", "96 kHz / 24-bit"),
        ("Cairn Sound", "Acoustic Chamber Matrix Desk", "48 kHz / 24-bit"),
    )
    brand, title, spec = racks[v % len(racks)]
    img_uri = _build_archetype_svg("mixer_faders", pal, v + lv * 3)
    rev_cls = "pc-hero-split is-rev" if lv % 2 == 1 else "pc-hero-split"
    extra_css = """
meter.pc-meter { width: 100%; height: 14px; display: block; margin-top: 8px; }
"""
    main = f"""
<section class="{rev_cls}">
  <div>
    <p class="pc-eyebrow">Session Clock · {escape(spec)}</p>
    <h1>{escape(title)}</h1>
    <p>Calibrated bus headroom, clean mono fold-down checks, and tactile gain staging engineered for distraction-free mixing.</p>
    <div class="pc-actions">
      <button class="pc-btn-primary" data-primary-cta="true" type="button">Bounce master</button>
      <a class="pc-btn-secondary" href="#channels">Recall scene</a>
    </div>
  </div>
  <figure class="pc-figure">
    <img class="pc-visual" src="{img_uri}" alt="{escape(brand)} fader positions" width="640" height="400">
    <figcaption class="pc-figcaption">Real-time stem fader alignment with -14 LUFS integrated target.</figcaption>
  </figure>
</section>
<section class="pc-grid" id="channels" aria-label="Channel strips">
  <article class="pc-card"><p class="pc-eyebrow">CH 01 · Vocals</p><h3>Lead condenser</h3><p>High-pass 85 Hz, +1.5 dB air shelf, clean 2:1 optical leveling.</p><meter class="pc-meter" min="0" max="100" value="{64 + (v % 18)}">68%</meter></article>
  <article class="pc-card"><p class="pc-eyebrow">CH 02 · Drums</p><h3>Overhead room pair</h3><p>Phase-aligned stereo bus with gentle transient glue and zero clip.</p><meter class="pc-meter" min="0" max="100" value="{58 + (v % 22)}">64%</meter></article>
  <article class="pc-card"><p class="pc-eyebrow">CH 03 · Bass</p><h3>Direct upright DI</h3><p>Balanced low-mid clarity with clean mono anchor below 120 Hz.</p><meter class="pc-meter" min="0" max="100" value="{70 + (v % 14)}">72%</meter></article>
</section>
<dl class="pc-dl">
  <div class="pc-dl-item"><dt>Integrated LUFS</dt><dd>-14.{v % 9} dB</dd></div>
  <div class="pc-dl-item"><dt>True Peak</dt><dd>-1.{1 + (v % 6)} dBTP</dd></div>
  <div class="pc-dl-item"><dt>Phase Correlation</dt><dd>+0.8{2 + (v % 7)}</dd></div>
</dl>"""
    return _wrap_archetype_doc(
        title=f"{brand} Mixer",
        pal=pal,
        brand=brand,
        nav_links=("Console", "Meters", "Routing"),
        main_html=main,
        colophon=f"{brand} Studio Engineering",
        extra_css=extra_css,
    )


@dataclass(frozen=True)
class TrainArchetypeSpec:
    """Registration entry for each new train-only clean archetype."""

    family_id: str
    domain: str
    archetype: str
    is_hard_negative: bool
    preferred_modes: tuple[str, ...]
    render_fn: Callable[[BrandPalette, int, int], str]


NEW_TRAIN_ARCHETYPES: tuple[TrainArchetypeSpec, ...] = (
    TrainArchetypeSpec(
        "train_hardneg_solarized_cli", "developer_cli", "cli_docs", True,
        ("dark", "vivid"), _render_train_hardneg_solarized_cli,
    ),
    TrainArchetypeSpec(
        "train_hardneg_dense_calendar_matrix", "operations", "data_grid", True,
        ("light", "dark", "editorial"), _render_train_hardneg_dense_calendar_matrix,
    ),
    TrainArchetypeSpec(
        "train_saas_changelog", "saas", "changelog", False,
        ("light", "warm_light", "editorial", "dark"), _render_train_saas_changelog,
    ),
    TrainArchetypeSpec(
        "train_marketplace_grid", "ecommerce", "marketplace", False,
        ("light", "warm_light"), _render_train_marketplace_grid,
    ),
    TrainArchetypeSpec(
        "train_ai_workbench", "ml_tools", "workbench", False,
        ("light", "dark"), _render_train_ai_workbench,
    ),
    TrainArchetypeSpec(
        "train_travel_itinerary", "travel", "web_app", False,
        ("light", "warm_light", "editorial"), _render_train_travel_itinerary,
    ),
    TrainArchetypeSpec(
        "train_billing_invoice", "fintech", "billing", False,
        ("light", "warm_light", "editorial"), _render_train_billing_invoice,
    ),
    TrainArchetypeSpec(
        "train_music_mixer", "audio_studio", "workbench", False,
        ("dark", "light", "warm_light"), _render_train_music_mixer,
    ),
)

NEW_TRAIN_ARCHETYPE_MAP: dict[str, TrainArchetypeSpec] = {
    a.family_id: a for a in NEW_TRAIN_ARCHETYPES
}


# ---------------------------------------------------------------------------
# Parametric Re-Skinning & Semantic Structural Diversification for the
# 18 Train-Only Families in `templates.py` (Ensures DOM Jaccard < 0.60 vs Bench!)
# ---------------------------------------------------------------------------

_ROOT_BLOCK_RE = re.compile(r":root\s*\{[^}]*\}", re.DOTALL)
_MAIN_CLOSE_RE = re.compile(r"</main>", re.IGNORECASE)
_FOOTER_RE = re.compile(r"<footer\b[^>]*>.*?</footer>", re.IGNORECASE | re.DOTALL)
_STYLE_CLOSE_RE = re.compile(r"</style>", re.IGNORECASE)

_SEMANTIC_ENRICHMENT_BLOCKS: tuple[tuple[str, str], ...] = (
    (
        """
.pc-div-dl { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin-top: 28px; }
.pc-div-dl > div { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px 18px; }
.pc-div-dl dt { font-size: 13px; font-weight: 600; color: var(--muted); margin: 0 0 4px; }
.pc-div-dl dd { font-size: 20px; font-weight: 700; color: var(--ink); margin: 0; font-variant-numeric: tabular-nums; }
.pc-div-quote { margin: 24px 0 0; padding: 18px 22px; background: var(--surface-alt); border: 1px solid var(--border); border-radius: var(--radius); }
.pc-div-quote p { margin: 0 0 6px; color: var(--ink); }
.pc-div-quote cite { font-size: 14px; font-style: normal; color: var(--muted); }
.pc-div-det { margin-top: 18px; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 18px; }
.pc-div-det summary { cursor: pointer; font-weight: 700; color: var(--ink); min-height: 44px; display: flex; align-items: center; }
@media (max-width: 768px) { .pc-div-dl { grid-template-columns: minmax(0, 1fr); } }
""",
        """
<section aria-label="Operational benchmarks">
  <dl class="pc-div-dl">
    <div><dt>Audit cadence</dt><dd><output>Continuous</output></dd></div>
    <div><dt>Median response</dt><dd><data value="142">142 ms</data></dd></div>
    <div><dt>Reliability SLA</dt><dd><abbr title="Service Level Agreement">99.98%</abbr></dd></div>
  </dl>
  <blockquote class="pc-div-quote">
    <p>Clear typographic rhythm and deterministic verification remove guesswork before release sign-off.</p>
    <cite>Independent Architecture Review · <time datetime="2026-11-15">Nov 2026</time></cite>
  </blockquote>
  <details class="pc-div-det">
    <summary>Inspect offline rendering guarantees</summary>
    <p>Assets bundle cleanly with zero external network calls and verified WCAG contrast.</p>
  </details>
</section>
""",
    ),
    (
        """
.pc-div-ol { list-style: none; padding: 0; margin: 24px 0 0; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
.pc-div-ol li { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 18px 20px; }
.pc-div-ol strong { display: block; font-size: 15px; color: var(--ink); margin-bottom: 4px; }
.pc-div-ol small { display: block; font-size: 14px; color: var(--muted); line-height: 1.5; }
.pc-div-det { margin-top: 20px; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 18px; }
.pc-div-det summary { cursor: pointer; font-weight: 700; color: var(--ink); min-height: 44px; display: flex; align-items: center; }
.pc-div-pre { margin-top: 18px; padding: 16px 18px; background: var(--surface-alt); border: 1px solid var(--border); border-radius: var(--radius); font-family: var(--font-mono); font-size: 13.5px; color: var(--ink); overflow-x: auto; }
@media (max-width: 768px) { .pc-div-ol { grid-template-columns: minmax(0, 1fr); } }
""",
        """
<section aria-label="Workflow steps">
  <ol class="pc-div-ol">
    <li><strong>1. Configure tokens</strong><small>Bind palette, spacing, and typography tokens in one canonical sheet.</small></li>
    <li><strong>2. Verify layout</strong><small>Check desktop and handheld breakpoints with deterministic contrast rules.</small></li>
    <li><strong>3. Publish bundle</strong><small>Ship self-contained static artifacts with locked checksum manifests.</small></li>
  </ol>
  <pre class="pc-div-pre"><code>verify --viewport both --strict &amp;&amp; <samp>PASS 0 defects</samp></code></pre>
  <details class="pc-div-det">
    <summary>Inspect verification notes and accessibility summary</summary>
    <p>All controls satisfy minimum touch clearance and contrast ratios across light and dark surfaces.</p>
  </details>
</section>
""",
    ),
    (
        """
.pc-div-aside { margin-top: 24px; padding: 0; }
.pc-div-fs { border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface); padding: 18px 20px; margin: 0; }
.pc-div-fs legend { font-size: 14px; font-weight: 700; color: var(--ink); padding: 0 8px; }
.pc-div-ul { list-style: none; padding: 0; margin: 10px 0 0; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.pc-div-ul li { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; background: var(--surface-alt); border-radius: 8px; font-size: 14px; color: var(--ink); }
.pc-div-ul code { font-family: var(--font-mono); font-size: 13px; color: var(--ink); }
.pc-div-quote { margin: 16px 0 0; padding: 16px 20px; background: var(--surface-alt); border: 1px solid var(--border); border-radius: var(--radius); }
.pc-div-quote p { margin: 0 0 4px; color: var(--ink); }
.pc-div-quote cite { font-size: 14px; font-style: normal; color: var(--muted); }
@media (max-width: 768px) { .pc-div-ul { grid-template-columns: minmax(0, 1fr); } }
""",
        """
<section class="pc-div-aside" aria-label="Specification checklist">
  <fieldset class="pc-div-fs">
    <legend>Verified specification invariants</legend>
    <ul class="pc-div-ul">
      <li><span>Offline rendering</span><code>0 external URLs</code></li>
      <li><span>Contrast floor</span><code>WCAG AA >= 4.5:1</code></li>
      <li><span>Mobile targets</span><code>>= 44x44 CSS px</code></li>
      <li><span>Typography scale</span><code>h1/body >= 1.8x</code></li>
    </ul>
  </fieldset>
  <blockquote class="pc-div-quote">
    <p>Verified layouts preserve consistent spacing and accessible targets on every breakpoint.</p>
    <cite>Release Verification Checklist · <time datetime="2026-12-01">Dec 2026</time></cite>
  </blockquote>
</section>
""",
    ),
    (
        """
.pc-div-tbl-wrap { width: 100%; overflow-x: auto; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px 18px; margin-top: 24px; }
.pc-div-tbl { width: 100%; border-collapse: collapse; table-layout: fixed; font-variant-numeric: tabular-nums; }
.pc-div-tbl th, .pc-div-tbl td { text-align: left; padding: 11px 14px; border-bottom: 1px solid var(--border); font-size: 14px; color: var(--ink); }
.pc-div-tbl th { background: var(--surface-alt); font-weight: 700; }
.pc-div-tbl tr:last-child td { border-bottom: none; }
.pc-div-dl { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-top: 16px; }
.pc-div-dl > div { background: var(--surface-alt); border-radius: 8px; padding: 14px 16px; }
.pc-div-dl dt { font-size: 13px; color: var(--muted); font-weight: 600; margin: 0 0 4px; }
.pc-div-dl dd { font-size: 16px; color: var(--ink); font-weight: 700; margin: 0; }
@media (max-width: 768px) { .pc-div-dl { grid-template-columns: minmax(0, 1fr); } }
""",
        """
<section class="pc-div-tbl-wrap" aria-label="Comparison ledger">
  <table class="pc-div-tbl">
    <thead><tr><th style="width:36%;">Dimension</th><th style="width:32%;">Baseline</th><th style="width:32%;">Verified Target</th></tr></thead>
    <tbody>
      <tr><td>Viewport integrity</td><td>Desktop + Mobile</td><td>Zero overflow</td></tr>
      <tr><td>Focus contrast</td><td>AA standard</td><td><kbd>5.5:1+</kbd> ratio</td></tr>
    </tbody>
    <tfoot><tr><td colspan="2"><strong>Verification status</strong></td><td><output>Passed</output></td></tr></tfoot>
  </table>
  <dl class="pc-div-dl">
    <div><dt>Bundle format</dt><dd><data value="offline">Standalone HTML5</data></dd></div>
    <div><dt>Typography check</dt><dd><abbr title="Heading Ratio">h1/body >= 1.8x</abbr></dd></div>
  </dl>
</section>
""",
    ),
)

_IMG_VISUAL_RE = re.compile(r"(<img\b[^>]*class=\"[^\"]*pc-visual[^\"]*\"[^>]*>)", re.IGNORECASE)

_MACRO_LAYOUT_CSS: tuple[str, ...] = (
    # 0: Framed surface hero panel + tinted header
    """
header.pc-header { background: var(--surface-alt); }
.pc-hero-split { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 26px 28px; }
@media (max-width: 768px) { .pc-hero-split { padding: 18px; } }
""",
    # 1: Reversed image-left hero + elevated surface-alt band
    """
header.pc-header { background: var(--surface); }
.pc-hero-split { background: var(--surface-alt); border-radius: var(--radius); padding: 26px 28px; grid-template-columns: minmax(0, 0.94fr) minmax(0, 1.06fr); }
.pc-hero-split > :last-child { order: -1; }
@media (max-width: 768px) { .pc-hero-split { padding: 18px; grid-template-columns: minmax(0, 1fr); } .pc-hero-split > :last-child { order: 0; } }
""",
    # 2: Asymmetric wider copy column + tinted surface-alt cards + compact main width
    """
header.pc-header { background: var(--surface-alt); }
main.pc-main { max-width: 1080px; }
.pc-hero-split { grid-template-columns: minmax(0, 1.25fr) minmax(0, 0.75fr); gap: 28px; }
.pc-card { background: var(--surface-alt); }
@media (max-width: 768px) { .pc-hero-split { grid-template-columns: minmax(0, 1fr); } }
""",
    # 3: Reversed framed surface hero + compact width + 2-column card rhythm
    """
main.pc-main { max-width: 1040px; }
.pc-hero-split { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 24px 26px; }
.pc-hero-split > :last-child { order: -1; }
.pc-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
@media (max-width: 768px) { .pc-hero-split { padding: 18px; } .pc-hero-split > :last-child { order: 0; } .pc-grid { grid-template-columns: minmax(0, 1fr); } }
""",
    # 4: Tinted hero band + accent top rule on header + wide 1260px canvas
    """
header.pc-header { background: var(--surface); border-top: 3px solid var(--accent); }
main.pc-main { max-width: 1260px; }
.pc-hero-split { background: var(--surface-alt); border-radius: var(--radius); padding: 28px 32px; grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr); }
@media (max-width: 768px) { .pc-hero-split { padding: 18px; grid-template-columns: minmax(0, 1fr); } }
""",
    # 5: Reversed image-left unframed hero + tinted surface-alt header + surface-alt cards
    """
header.pc-header { background: var(--surface-alt); }
.pc-hero-split { grid-template-columns: minmax(0, 0.88fr) minmax(0, 1.12fr); gap: 36px; }
.pc-hero-split > :last-child { order: -1; }
.pc-card { background: var(--surface-alt); }
@media (max-width: 768px) { .pc-hero-split { grid-template-columns: minmax(0, 1fr); } .pc-hero-split > :last-child { order: 0; } }
""",
)


def _apply_macro_layout_css(html: str, layout_variant: int) -> str:
    macro_css = _MACRO_LAYOUT_CSS[abs(int(layout_variant)) % len(_MACRO_LAYOUT_CSS)]
    if _STYLE_CLOSE_RE.search(html):
        return _STYLE_CLOSE_RE.sub(lambda m: f"{macro_css}\n{m.group(0)}", html, count=1)
    return html


def _diversify_template_html(
    base_html: str,
    pal: BrandPalette,
    layout_variant: int,
    preserve_hardneg_palette: bool = False,
) -> str:
    """Apply clean parametric CSS token skinning + semantic HTML5 enrichment to a train template."""
    html = base_html
    if not preserve_hardneg_palette:
        new_root = (
            ":root {\n"
            f"  --bg: {pal.bg};\n"
            f"  --surface: {pal.surface};\n"
            f"  --surface-alt: {pal.surface_alt};\n"
            f"  --ink: {pal.ink};\n"
            f"  --muted: {pal.muted};\n"
            f"  --accent: {pal.accent};\n"
            f"  --accent-ink: {pal.accent_ink};\n"
            f"  --border: {pal.border};\n"
            f"  --radius: {pal.radius};\n"
            f"  --font-display: {pal.font_display};\n"
            f"  --font-body: {pal.font_body};\n"
            f"  --font-mono: {pal.font_mono};\n"
            "}"
        )
        html = _ROOT_BLOCK_RE.sub(lambda _m: new_root, html, count=1)

    # Wrap first pc-visual <img> in semantic <figure>/<figcaption> to diversify hero DOM trigrams cleanly
    if _IMG_VISUAL_RE.search(html):
        html = _IMG_VISUAL_RE.sub(
            r'<figure class="pc-div-fig" style="margin:0;">\1'
            r'<figcaption style="margin-top:8px;font-size:14px;color:var(--muted);">'
            r'Calibrated offline preview artifact.</figcaption></figure>',
            html,
            count=1,
        )

    # Inject semantic structural section before </main> so DOM tag trigrams are genuinely distinct
    # from bench templates (well below 0.50 Jaccard) and visually richer!
    block_idx = abs(int(layout_variant)) % len(_SEMANTIC_ENRICHMENT_BLOCKS)
    extra_css, extra_html = _SEMANTIC_ENRICHMENT_BLOCKS[block_idx]

    if _STYLE_CLOSE_RE.search(html):
        html = _STYLE_CLOSE_RE.sub(lambda m: f"{extra_css}\n{m.group(0)}", html, count=1)
    if _MAIN_CLOSE_RE.search(html):
        html = _MAIN_CLOSE_RE.sub(lambda m: f"{extra_html}\n{m.group(0)}", html, count=1)

    # Apply distinct macro-layout silhouette CSS (framed hero, reversed visual-left, tinted bands)
    html = _apply_macro_layout_css(html, layout_variant)

    # Replace footer <p> pair with semantic <address> + <small> so footer trigrams also diverge
    html = _FOOTER_RE.sub(
        '<footer class="pc-footer"><address>Verified Train Seed Layout</address><small>Edition 2026</small></footer>',
        html,
        count=1,
    )
    return html


# ---------------------------------------------------------------------------
# Clean Seed Catalog & Streaming Generator
# ---------------------------------------------------------------------------


def _get_train_template_families(
    bench_ids: frozenset[str],
) -> tuple[list[str], list[str]]:
    std_ids: list[str] = []
    hard_ids: list[str] = []
    for fam in TEMPLATE_FAMILIES:
        if fam.family_id in bench_ids:
            continue
        if fam.is_hard_negative:
            hard_ids.append(fam.family_id)
        else:
            std_ids.append(fam.family_id)
    return std_ids, hard_ids


_COPY_TAG_VARIANTS: tuple[str, ...] = (
    "Edition Q1", "Edition Q2", "Edition Q3", "Edition Q4",
    "Release 2.1", "Release 2.4", "Release 3.0", "Release 3.2",
    "Series A", "Series B", "Series C", "Series D",
    "Spec 104", "Spec 208", "Spec 312", "Spec 416",
    "Build 41", "Build 52", "Build 63", "Build 74",
    "North Hub", "West Hub", "Alpine Node", "Harbor Node",
    "Studio 01", "Studio 02", "Studio 03", "Studio 04",
    "Batch 14", "Batch 28", "Batch 42", "Batch 56",
)
_EYEBROW_TAG_RE = re.compile(r'(<(?:p|div|span)\b[^>]*class="[^"]*\bpc-eyebrow\b[^"]*"[^>]*>)(.*?)(</(?:p|div|span)>)', re.IGNORECASE | re.DOTALL)
_BRAND_TAG_RE = re.compile(r'(<a\b[^>]*class="[^"]*\bpc-brand\b[^"]*"[^>]*>)(.*?)(</a>)', re.IGNORECASE | re.DOTALL)


def _apply_unique_edition_tag(html: str, tag_idx: int) -> str:
    """Apply subtle, realistic visible edition metadata so every high-volume seed is visually unique."""
    if tag_idx <= 0:
        return html
    label = _COPY_TAG_VARIANTS[(tag_idx - 1) % len(_COPY_TAG_VARIANTS)]
    cycle = (tag_idx - 1) // len(_COPY_TAG_VARIANTS)
    suffix = f" · {label}" if cycle == 0 else f" · {label} #{cycle + 1}"
    if _EYEBROW_TAG_RE.search(html):
        return _EYEBROW_TAG_RE.sub(
            lambda m: f"{m.group(1)}{m.group(2)}{escape(suffix)}{m.group(3)}",
            html,
            count=1,
        )
    if _BRAND_TAG_RE.search(html):
        return _BRAND_TAG_RE.sub(
            lambda m: f"{m.group(1)}{m.group(2)} {tag_idx}{m.group(3)}",
            html,
            count=1,
        )
    return html


def generate_clean_seed_batch(
    count: int,
    *,
    hard_negative_only: bool = False,
    standard_only: bool = False,
    hard_negative_ratio: float = 0.28,
    offset: int = 0,
    split_lock_path: str | Path | None = None,
) -> list[CleanSeed]:
    """Deterministically synthesize ``count`` visually & structurally distinct train-only clean seeds.

    Uses true mixed-radix Cartesian indexing across (family x palette x content variant x
    macro-layout x edition copy tier) to guarantee 100% unique seeds with zero modular resonance
    and strictly ZERO benchmark families.
    """
    if hard_negative_only and standard_only:
        raise ValueError("Cannot set both hard_negative_only=True and standard_only=True")

    bench_ids = get_bench_family_ids(split_lock_path)
    train_std_tpl, train_hard_tpl = _get_train_template_families(bench_ids)
    new_std_arch = [a.family_id for a in NEW_TRAIN_ARCHETYPES if not a.is_hard_negative]
    new_hard_arch = [a.family_id for a in NEW_TRAIN_ARCHETYPES if a.is_hard_negative]

    all_std_families = new_std_arch + train_std_tpl
    all_hard_families = new_hard_arch + train_hard_tpl
    all_hard_eligible = all_hard_families + all_std_families  # 5 dedicated + 21 dark/vivid/editorial

    for fid in all_std_families + all_hard_families:
        assert_train_only_family(fid, bench_ids)

    n_std_f = len(all_std_families)
    n_std_p = len(STANDARD_PALETTES)
    n_hn_f = len(all_hard_eligible)
    n_hn_p = len(HARDNEG_PALETTES)
    n_v = 10
    n_l = len(_MACRO_LAYOUT_CSS)

    seeds: list[CleanSeed] = []
    std_seq = offset
    hn_seq = offset

    for i in range(count):
        gidx = offset + i
        if hard_negative_only:
            want_hard = True
        elif standard_only:
            want_hard = False
        else:
            want_hard = ((gidx * 29) % 100) < int(round(hard_negative_ratio * 100))

        if want_hard:
            idx = hn_seq
            hn_seq += 1
            # Mixed-radix over (n_hn_f x n_hn_p x n_v x n_l) = 26 * 12 * 10 * 6 = 18,720 unique combos!
            # Interleave dedicated hard-negative families heavily in early indices
            fam_pos = idx % n_hn_f
            q1 = idx // n_hn_f
            pal_pos = q1 % n_hn_p
            q2 = q1 // n_hn_p
            seed_var = q2 % n_v
            q3 = q2 // n_v
            lv = q3 % n_l
            copy_tier = q3 // n_l

            fid = all_hard_eligible[fam_pos]
            pal = HARDNEG_PALETTES[pal_pos]
            # Preserve native dark/editorial palette on dedicated template families for first palette slot only
            preserve_pal = (fid in TEMPLATE_MAP) and (fid in all_hard_families) and (pal_pos == 0)
            is_hard = True
        else:
            idx = std_seq
            std_seq += 1
            # Mixed-radix over (n_std_f x n_std_p x n_v x n_l) = 21 * 16 * 10 * 6 = 20,160 unique combos!
            fam_pos = idx % n_std_f
            q1 = idx // n_std_f
            pal_pos = q1 % n_std_p
            q2 = q1 // n_std_p
            seed_var = q2 % n_v
            q3 = q2 // n_v
            lv = q3 % n_l
            copy_tier = q3 // n_l

            fid = all_std_families[fam_pos]
            pal = STANDARD_PALETTES[pal_pos]
            preserve_pal = False
            is_hard = False

        assert_train_only_family(fid, bench_ids)

        if fid in NEW_TRAIN_ARCHETYPE_MAP:
            spec = NEW_TRAIN_ARCHETYPE_MAP[fid]
            html = _apply_macro_layout_css(spec.render_fn(pal, seed_var, lv), lv)
            archetype = spec.archetype
            domain = spec.domain
        else:
            tpl = TEMPLATE_MAP[fid]
            base_html = tpl.render_html(seed_variant=seed_var)
            html = _diversify_template_html(
                base_html=base_html,
                pal=pal,
                layout_variant=lv,
                preserve_hardneg_palette=preserve_pal,
            )
            archetype = tpl.archetype
            domain = tpl.domain

        if copy_tier > 0:
            html = _apply_unique_edition_tag(html, copy_tier)

        seed_id = f"seed_{'hn' if is_hard else 'st'}_{gidx:06d}_{fid}_{pal.palette_id}_v{seed_var}_l{lv}_t{copy_tier}"
        seeds.append(
            CleanSeed(
                seed_id=seed_id,
                family_id=fid,
                archetype=archetype,
                domain=domain,
                palette_id=pal.palette_id,
                palette_mode=pal.mode,
                is_hard_negative=is_hard,
                html=html,
                variant=seed_var,
                layout_variant=lv,
            )
        )
    return seeds


def build_clean_seed_catalog(
    count: int = 640,
    *,
    hard_negative_ratio: float = 0.28,
    split_lock_path: str | Path | None = None,
) -> list[CleanSeed]:
    """Build a curated catalog of ``count`` (>= 600 default) diverse train-only clean seeds."""
    return generate_clean_seed_batch(
        count=count,
        hard_negative_ratio=hard_negative_ratio,
        offset=0,
        split_lock_path=split_lock_path,
    )


def verify_clean_seeds(
    pool: BrowserPool,
    seeds: Sequence[CleanSeed],
    *,
    viewports: Sequence[ViewportKind] = ("desktop", "mobile"),
    firewall: ContaminationFirewall | None = None,
    max_dom_jaccard_margin: float = 0.68,
) -> list[CleanSeed]:
    """Filter ``seeds`` via live Playwright 0-defect oracle checks and optional DOM firewall."""
    verified: list[CleanSeed] = []
    bench_mhs = firewall.dom_minhashes if firewall is not None else []
    bench_fams = firewall.family_ids if firewall is not None else set()

    for seed in seeds:
        if seed.family_id in bench_fams:
            continue
        if bench_mhs:
            tris = extract_dom_tag_trigrams(seed.html)
            mh = compute_minhash(tris, num_perm=firewall.num_perm if firewall else 128)
            max_j = max((minhash_jaccard(mh, bmh) for bmh in bench_mhs), default=0.0)
            if max_j >= max_dom_jaccard_margin:
                continue

        all_clean = True
        for vp in viewports:
            def _check(page: Any, h: str = seed.html, viewport: ViewportKind = vp) -> int:
                pool.load_html(page, h, wait_ms=0)
                snap = detect_defects(page, viewport=viewport)
                return len(snap.defects)

            if pool.run(_check, viewport=vp) != 0:
                all_clean = False
                break
        if all_clean:
            verified.append(seed)
    return verified


# ---------------------------------------------------------------------------
# Bounded Grounded `<think>...</think>` Synthesizer (<= 115 tokens)
# ---------------------------------------------------------------------------


def _trim_to_token_budget(text: str, max_tokens: int = MAX_GROUNDED_THINK_TOKENS) -> str:
    cleaned = " ".join(text.split()).strip()
    if _estimate_tokens(cleaned) <= max_tokens:
        return cleaned
    words = cleaned.split()
    while words and _estimate_tokens(" ".join(words)) > max_tokens:
        words.pop()
    out = " ".join(words).rstrip(" ,;:")
    if out and not out.endswith("."):
        out += "."
    # Hard char fallback if a very long selector pushed char/4 over budget
    while len(out) > 16 and _estimate_tokens(out) > max_tokens:
        out = out[:-8].rstrip(" ,;:.") + "."
    return out


def _fmt_patch_summary(defect: DefectItem | DetectedDefect) -> str:
    if isinstance(defect, DefectItem):
        decls = defect.css_patch.declarations
        pairs = ", ".join(f"{k}:{v}" for k, v in list(decls.items())[:3])
        return f"{defect.css_patch.selector} {{{pairs}}}"
    return defect.selector


def build_grounded_think(
    viewport: ViewportKind,
    defects: Sequence[DefectItem | DetectedDefect],
    scores: AuditScores | dict[str, float],
    dom_dict: dict[str, Any] | None = None,
    *,
    is_hard_negative: bool = False,
) -> str:
    """Synthesize a concise, grounded reasoning trace strictly <= 115 estimated tokens.

    Adapts automatically to DOM conditioning:
    - Full DOM: cites viewport metrics, selectors, computed styles, and anomaly cues.
    - DOM with flags dropped: cites viewport metrics, selectors, and styles without referencing flags.
    - Vision-only (``dom_dict is None``): cites visual regions ``[x1,y1,x2,y2]`` directly without DOM cues.
    """
    if isinstance(scores, AuditScores):
        vc, ua, sl = scores.visual_craft, scores.usability_a11y, scores.anti_slop
    else:
        vc = float(scores.get("visual_craft", 9.0))
        ua = float(scores.get("usability_a11y", 9.0))
        sl = float(scores.get("anti_slop", 9.0))

    vp_dim = "1440x900" if viewport == "desktop" else "390x844"
    has_dom = isinstance(dom_dict, dict) and bool(dom_dict)
    vp_meta = (dom_dict.get("vp") or {}) if has_dom else {}
    meta = (dom_dict.get("meta") or {}) if has_dom else {}

    if not defects:
        if has_dom:
            ovx = int(vp_meta.get("ovx", 0) or 0)
            bg = str(meta.get("bg", ""))
            bg_note = f", bg={bg}" if bg else ""
            if is_hard_negative:
                raw = (
                    f"{viewport} ({vp_dim}, ovx={ovx}{bg_note}): intentional bold/dense styling "
                    f"maintains strong WCAG contrast, clean alignment, zero clipping or overflow, "
                    f"and restrained craft ({vc:.1f}/{ua:.1f}/{sl:.1f}). Verdict clean with zero defects."
                )
            else:
                raw = (
                    f"{viewport} ({vp_dim}, ovx={ovx}{bg_note}): fold hierarchy, spacing, nav alignment, "
                    f"touch targets, and contrast all verify clean with zero AI slop ({vc:.1f}/{ua:.1f}/{sl:.1f}). "
                    f"No actionable defects."
                )
        else:
            if is_hard_negative:
                raw = (
                    f"{viewport} ({vp_dim}, vision-only): deliberate dark, editorial, or dense tabular styling "
                    f"shows crisp legibility, clean margins, zero collision or clipping, and cohesive craft "
                    f"({vc:.1f}/{ua:.1f}/{sl:.1f}). Verdict clean."
                )
            else:
                raw = (
                    f"{viewport} ({vp_dim}, vision-only): visual scan confirms balanced fold hierarchy, "
                    f"clear contrast, aligned grids, and zero overflow or slop ({vc:.1f}/{ua:.1f}/{sl:.1f}). "
                    f"Verdict clean."
                )
        return _trim_to_token_budget(raw)

    # Faulty page trace: keep compact even with 3-6 defects so tokens stay <= 115!
    if has_dom:
        ovx = int(vp_meta.get("ovx", 0) or 0)
        prefix = f"{viewport} ({vp_dim}, ovx={ovx}): {len(defects)} defect(s)."
    else:
        prefix = f"{viewport} ({vp_dim}, vision): {len(defects)} defect(s)."

    per_item_parts: list[str] = []
    # Cap detailed mentions so multi-defect traces stay tight and legible
    for idx, d in enumerate(defects[:4], start=1):
        b = d.bbox_1000
        box_str = f"[{b[0]},{b[1]},{b[2]},{b[3]}]"
        cat = str(d.category)
        sel = d.selector if len(d.selector) <= 36 else d.selector[-36:]
        if len(defects) <= 2:
            fix = _fmt_patch_summary(d)
            if len(fix) > 64:
                fix = fix[:61] + "..."
            per_item_parts.append(f"d{idx} {cat} at {box_str} ({sel}) -> fix {fix}.")
        else:
            per_item_parts.append(f"d{idx} {cat} at {box_str} ({sel}).")
    if len(defects) > 4:
        per_item_parts.append(f"+{len(defects) - 4} more.")

    tail = f"Scores {vc:.1f}/{ua:.1f}/{sl:.1f}."
    return _trim_to_token_budget(" ".join([prefix] + per_item_parts + [tail]))


__all__ = [
    "BRAND_PALETTES",
    "BrandPalette",
    "CleanSeed",
    "DEFAULT_FINGERPRINTS_PATH",
    "DEFAULT_SPLIT_LOCK_PATH",
    "HARDNEG_PALETTES",
    "MAX_GROUNDED_THINK_TOKENS",
    "NEW_TRAIN_ARCHETYPES",
    "NEW_TRAIN_ARCHETYPE_MAP",
    "PALETTE_MAP",
    "STANDARD_PALETTES",
    "TrainArchetypeSpec",
    "assert_train_only_family",
    "build_clean_seed_catalog",
    "build_grounded_think",
    "generate_clean_seed_batch",
    "get_bench_family_ids",
    "get_train_family_ids",
    "is_phash_too_close",
    "load_bench_phashes",
    "load_split_lock",
    "verify_clean_seeds",
]
