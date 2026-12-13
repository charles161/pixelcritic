# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Stream B wild & responsive-stress oracle mining factory (10,000 target samples).

Mines strictly train-only wild sources (enforced via ``bench/v1/split_lock.json``):
  1. Optional external HTML directory passed via ``--extra-seed-dir`` (anonymized via
     ``discover_external_families``, sanitized offline via ``sanitize_external_html``,
     and filtered to exclude every held-out benchmark family). Harvests both direct
     organic defects AND responsive-stress sweeps on clean external train pages.
  2. The 10 train-only open-source ``wild_oss_*`` families from ``wild_seeds.py``,
     expanded parametrically across brand palettes, domain copy, structural enrichments,
     and responsive-stress perturbations across desktop (1440x900) and mobile (390x844).

Every kept record runs blind through ``detect_defects`` -> ``synthesize_wild_fix_patches``
-> live ``verify_css_patches_on_page`` and is kept ONLY when:
  - ``1 <= len(defects) <= MAX_DEFECTS``
  - ``full_page_fixed == True``
  - ``anti_hack.passed == True``
  - ``len(new_regressions) == 0``
  - ``len(dom_json.encode('utf-8')) <= 2048``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from playwright.sync_api import Page

from pixelcritic.bench.build_bench import (
    _build_gt_output_from_defects,
    _clamp_score,
    discover_external_families,
    sanitize_external_html,
)
from pixelcritic.bench.wild_seeds import TRAIN_WILD_FAMILY_IDS, render_wild_seed
from pixelcritic.data_factory.dedup_pack import compute_phash64, phash_hex
from pixelcritic.data_factory.mutators import (
    compose_mutations,
    inspect_clean_dom,
    synthesize_wild_fix_patches,
)
from pixelcritic.data_factory.seed_diversifier import (
    BRAND_PALETTES,
    BrandPalette,
    DEFAULT_FINGERPRINTS_PATH,
    DEFAULT_SPLIT_LOCK_PATH,
    assert_train_only_family,
    get_bench_family_ids,
    is_phash_too_close,
    load_bench_phashes,
)
from pixelcritic.data_factory.stream_a_synth import (
    RawShardWriter,
    capture_pil_and_jpeg,
    fast_load_html,
)
from pixelcritic.dom_pruner import MAX_DOM_BYTES, extract_pruned_dom
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import DetectedDefect, PageSnapshot, detect_defects
from pixelcritic.oracle.verifier import VerificationResult, verify_css_patches_on_page
from pixelcritic.schema import MAX_DEFECTS, AuditScores, CSSPatch, PixelCriticOutput, ViewportKind
from pixelcritic.taxonomy import ALL_CATEGORIES, get_category_spec

_HEAD_CLOSE_RE = re.compile(r"</head>", re.IGNORECASE)
_MAIN_CLOSE_RE = re.compile(r"</main>", re.IGNORECASE)
_BODY_CLOSE_RE = re.compile(r"</body>", re.IGNORECASE)
_H1_CONTENT_RE = re.compile(r"(<h1\b[^>]*>)(.*?)(</h1>)", re.IGNORECASE | re.DOTALL)
_LOGO_CONTENT_RE = re.compile(r'(<a\b[^>]*class="[^"]*\bws-logo\b[^"]*"[^>]*>)(.*?)(</a>)', re.IGNORECASE | re.DOTALL)

_WILD_DOMAIN_SWAPS: tuple[tuple[str, str], ...] = (
    ("Alder Checkout", "Confirm regional freight & billing details"),
    ("Boreal Journal", "Field notes on distributed consensus systems"),
    ("Canopy Hardware", "Precision acoustic monitors for studio rooms"),
    ("Cairn Onboarding", "Connect your workspace repositories in minutes"),
    ("Flint Copilot", "Automated workflow orchestration for cloud fleets"),
    ("Fjord API Docs", "Versioned webhook reference and retry semantics"),
    ("Grove Monograph", "Archival architectural studies in timber and stone"),
    ("Harbor Rail", "Cross-border intercity fare schedule and passes"),
    ("Kestrel Treasury", "Multi-currency clearing balance and wire limits"),
    ("Kiln Parametric", "Fabrication-ready CNC enclosure specifications"),
    ("Linden Commerce", "Direct-to-workshop order confirmation summary"),
    ("Marl Dispatch", "Quarterly engineering review and incident essays"),
    ("Meridian Audio", "Calibrated reference preamps for mastering rooms"),
    ("Nacre Setup", "Configure team roles, SSO keys, and audit trails"),
    ("Ochre Agents", "Enterprise pipeline automation and telemetry suite"),
    ("Opal Reference", "Streaming query endpoints and rate limit headers"),
    ("Osprey Gallery", "Large-format photographic print editions 2026"),
    ("Pebble Transit", "Regional rail timetable and platform departures"),
    ("Quartz Wallet", "Treasury reserve overview and instant payouts"),
    ("Redwood CAD", "Tolerance-checked sheet metal assembly exports"),
    ("Sable Store", "Express checkout with automated VAT calculation"),
    ("Signal Press", "Monthly essays on resilient web architecture"),
    ("Silt Labs", "Compact benchtop oscilloscopes for field teams"),
    ("Solstice Start", "Three-step workspace initialization checklist"),
    ("Spruce Studio", "Real-time vector indexing and workflow triggers"),
    ("Strata SDK", "Typed client libraries and offline test fixtures"),
    ("Tamarack Folio", "Curated industrial design visual monographs"),
    ("Thistle Travel", "Express rail bookings and flexible seat changes"),
    ("Tidewater Pay", "Instant merchant settlement and ledger history"),
    ("Vantage Forge", "Parametric bracket generator for robotics kits"),
    ("Vellum Supply", "Checkout summary for wholesale studio materials"),
    ("Vesper Weekly", "Deep dives into local-first software design"),
    ("Wren Devices", "Low-power environmental telemetry sensor nodes"),
    ("Basalt Launch", "Interactive workspace onboarding and API tokens"),
    ("Corbel Cloud", "Unified telemetry dashboard for edge workloads"),
    ("Drift Docs", "Schema migration CLI guide and reference tables"),
)

_WILD_FOOTER_STRIPS: tuple[str, ...] = (
    "",
    '<aside style="margin-top:20px;padding:16px 20px;border:1px solid rgba(128,128,128,0.28);border-radius:10px;"><dl style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:0;"><div><dt style="font-size:13px;opacity:0.85;">Region</dt><dd style="margin:4px 0 0;font-weight:700;">US-East / EU-West</dd></div><div><dt style="font-size:13px;opacity:0.85;">Protocol</dt><dd style="margin:4px 0 0;font-weight:700;">HTTPS / TLS 1.3</dd></div><div><dt style="font-size:13px;opacity:0.85;">Status</dt><dd style="margin:4px 0 0;font-weight:700;">Operational</dd></div></dl></aside>',
    '<details style="margin-top:20px;padding:14px 18px;border:1px solid rgba(128,128,128,0.28);border-radius:10px;"><summary style="font-weight:700;min-height:44px;display:flex;align-items:center;">Inspect compatibility and audit notes</summary><p style="margin:8px 0 0;">Verified offline layout snapshot for responsive QA inspection.</p></details>',
    '<blockquote style="margin:20px 0 0;padding:16px 20px;border:1px solid rgba(128,128,128,0.28);border-radius:10px;"><p style="margin:0 0 6px;">Layout snapshot captured across desktop and mobile responsive breakpoints.</p><cite style="font-size:13px;font-style:normal;">QA Audit Log · 2026</cite></blockquote>',
)


@dataclass(frozen=True)
class StreamBConfig:
    """Configuration for Stream B wild & responsive-stress oracle mining."""

    target_count: int = 10_000
    extra_seed_dir: Path | None = None
    max_external_stress_per_clean: int = 14
    shard_size: int = 1000
    seed: int = 202
    num_workers: int = 4
    split_lock_path: Path = DEFAULT_SPLIT_LOCK_PATH
    fingerprints_path: Path = DEFAULT_FINGERPRINTS_PATH


def _inject_before_head_close(html: str, style_block: str) -> str:
    tag = f'<style data-pixelcritic-wild-var="1">\n{style_block}\n</style>'
    if _HEAD_CLOSE_RE.search(html):
        return _HEAD_CLOSE_RE.sub(lambda m: f"{tag}\n{m.group(0)}", html, count=1)
    return f"{tag}\n{html}"


def _inject_before_main_close(html: str, snippet: str) -> str:
    if not snippet:
        return html
    if _MAIN_CLOSE_RE.search(html):
        return _MAIN_CLOSE_RE.sub(lambda m: f"{snippet}\n{m.group(0)}", html, count=1)
    if _BODY_CLOSE_RE.search(html):
        return _BODY_CLOSE_RE.sub(lambda m: f"{snippet}\n{m.group(0)}", html, count=1)
    return html + snippet


def _expand_wild_oss_html(
    family_id: str,
    expansion_idx: int,
) -> str:
    """Create a rich parametric variation of a train-only ``wild_oss_*`` page."""
    base_v = expansion_idx % 20
    html = render_wild_seed(family_id, variant=base_v)
    tier = expansion_idx // 20

    # Pick compatible palette (keep light palette for families with warm-surface/blackslab/blue-cta clash)
    light_only = family_id in (
        "wild_oss_ai_startup_slop_landing",
        "wild_oss_blueprint_saas_panel",
    )
    dark_only = family_id == "wild_oss_fintech_wallet_mobile"

    if light_only:
        cands = [p for p in BRAND_PALETTES if p.mode in ("light", "warm_light", "editorial")]
    elif dark_only:
        cands = [p for p in BRAND_PALETTES if p.mode in ("dark", "vivid")]
    else:
        # Keep light palettes for light-native wild seeds so native low-contrast hex stays low-contrast!
        cands = [p for p in BRAND_PALETTES if p.mode in ("light", "warm_light", "editorial")]

    pal: BrandPalette = cands[(tier * 7 + base_v) % len(cands)]
    brand, headline = _WILD_DOMAIN_SWAPS[(tier * 13 + base_v * 3) % len(_WILD_DOMAIN_SWAPS)]
    brand_tagged = f"{brand} v{tier + 1}.{base_v}"
    headline_tagged = f"{headline} ({2026 + (tier % 3)} Q{(tier + base_v) % 4 + 1})" if tier >= 18 else headline

    if tier > 0 or base_v >= 4:
        html = _LOGO_CONTENT_RE.sub(lambda m: f"{m.group(1)}{escape(brand_tagged)}{m.group(3)}", html, count=1)
        if tier % 2 == 1 or tier >= 18 or base_v % 3 == 1:
            html = _H1_CONTENT_RE.sub(lambda m: f"{m.group(1)}{escape(headline_tagged)}{m.group(3)}", html, count=1)

    # Distinct macro-layout silhouettes so wild_oss_* pages never collide with bench pHashes!
    macro_idx = (expansion_idx + hash(family_id)) % 5
    max_w_map = (1040, 1260, 980, 1140, 1220)
    shell_bg_rule = (
        f"main.ws-shell > section:first-of-type, main.ws-shell > div:first-of-type {{ background-color: {pal.surface_alt}; border-radius: {pal.radius}; padding: 22px 24px; margin-bottom: 18px; }}"
        if macro_idx in (0, 2, 4) and family_id not in ("wild_oss_blueprint_saas_panel", "wild_oss_marketing_hero_clipped")
        else ""
    )
    rev_split_rule = (
        ".ws-split > :last-child { order: -1; }"
        if macro_idx in (1, 3)
        else ""
    )
    header_tint = pal.surface_alt if macro_idx % 2 == 0 else pal.surface

    skin_css = f"""
body {{
  background-color: {pal.bg};
  color: {pal.ink};
  font-family: {pal.font_body};
}}
header.ws-top {{
  background-color: {header_tint};
  border-bottom-color: {pal.border};
  border-top: {3 if macro_idx in (1, 4) else 0}px solid {pal.accent};
}}
main.ws-shell {{
  max-width: {max_w_map[macro_idx]}px;
}}
.ws-logo, header.ws-top nav a {{
  color: {pal.ink};
}}
.ws-panel:not(.ws-black-slab) {{
  background-color: {pal.surface};
  border-color: {pal.border};
  border-radius: {pal.radius};
}}
{shell_bg_rule}
{rev_split_rule}
"""
    if family_id != "wild_oss_ai_startup_slop_landing":
        skin_css += f"""
.ws-cta {{
  background-color: {pal.accent};
  color: {pal.accent_ink};
  border-color: {pal.accent};
}}
"""

    html = _inject_before_head_close(html, skin_css)
    strip = _WILD_FOOTER_STRIPS[(tier + base_v) % len(_WILD_FOOTER_STRIPS)]
    html = _inject_before_main_close(html, strip)
    return html


def _refine_wild_patches_if_needed(
    page: Page,
    viewport: ViewportKind,
    snap: PageSnapshot,
    patches: Sequence[CSSPatch],
    scores: AuditScores,
) -> tuple[PixelCriticOutput, VerificationResult] | None:
    """Build GT output and verify live patches, with clean single-selector wild fallbacks."""
    gt_out = _build_gt_output_from_defects(defects=snap.defects, patches=patches, scores=scores)
    if gt_out is None:
        return None

    target_cats = sorted({d.category for d in gt_out.defects})
    gt_patches = [d.css_patch for d in gt_out.defects]
    ver = verify_css_patches_on_page(
        page=page,
        patches=gt_patches,
        viewport=viewport,
        before_snapshot=snap,
        target_categories=target_cats,
    )
    if ver.full_page_fixed and ver.anti_hack.passed and len(ver.new_regressions) == 0:
        return gt_out, ver

    # Fallback 1: single-defect page where synthesizer produced alternate parent/child patches
    if len(snap.defects) == 1 and len(patches) > 1:
        for alt_patch in patches:
            if alt_patch == gt_patches[0]:
                continue
            alt_gt = _build_gt_output_from_defects(
                defects=snap.defects, patches=[alt_patch], scores=scores
            )
            if alt_gt is None:
                continue
            alt_ver = verify_css_patches_on_page(
                page=page,
                patches=[alt_patch],
                viewport=viewport,
                before_snapshot=snap,
                target_categories=target_cats,
            )
            if alt_ver.full_page_fixed and alt_ver.anti_hack.passed and len(alt_ver.new_regressions) == 0:
                return alt_gt, alt_ver

    # Fallback 2: #blackslab patch causing white-on-white contrast regression -> use dark slate surface
    has_blackslab = any(
        d.category == "material_or_palette_clash" and d.element_signature.endswith("#blackslab")
        for d in snap.defects
    )
    if has_blackslab:
        patched_list: list[CSSPatch] = []
        for p in patches:
            if p.declarations.get("background-color") == "#ffffff" and "border-radius" in p.declarations:
                patched_list.append(
                    CSSPatch(
                        selector=p.selector,
                        declarations={
                            "background-color": "#1e293b",
                            "border-radius": "12px",
                            "border": "1px solid #475569",
                        },
                    )
                )
            else:
                patched_list.append(p)
        alt_gt = _build_gt_output_from_defects(
            defects=snap.defects, patches=patched_list, scores=scores
        )
        if alt_gt is not None:
            alt_ver = verify_css_patches_on_page(
                page=page,
                patches=[d.css_patch for d in alt_gt.defects],
                viewport=viewport,
                before_snapshot=snap,
                target_categories=target_cats,
            )
            if alt_ver.full_page_fixed and alt_ver.anti_hack.passed and len(alt_ver.new_regressions) == 0:
                return alt_gt, alt_ver

    return None


def _mine_wild_page_on_worker(
    page: Page,
    *,
    html: str,
    family_id: str,
    sub_bucket: str,
    viewport: ViewportKind,
    case_id: str,
    timeout_ms: int,
    jpeg_quality: int,
    bench_phashes: Sequence[int] = (),
    phash_max_hamming: int = 8,
) -> tuple[str, dict[str, Any] | None]:
    """Evaluate a single wild candidate blindly on a warm page.

    Returns ``("clean", None)``, ``("buggy", record)``, or ``("skip", None)``.
    """
    try:
        fast_load_html(page, html, timeout_ms=timeout_ms)
        snap = detect_defects(page, viewport=viewport)
    except Exception:
        return "skip", None

    if len(snap.defects) == 0:
        return "clean", None
    if len(snap.defects) > MAX_DEFECTS:
        return "skip", None

    try:
        patches = synthesize_wild_fix_patches(page, viewport, snap.defects)
    except Exception:
        return "skip", None
    if not patches:
        return "skip", None

    scores = AuditScores(
        visual_craft=_clamp_score(snap.scores.get("visual_craft", 6.5)),
        usability_a11y=_clamp_score(snap.scores.get("usability_a11y", 6.0)),
        anti_slop=_clamp_score(snap.scores.get("anti_slop", 7.5)),
    )
    verified_pair = _refine_wild_patches_if_needed(page, viewport, snap, patches, scores)
    if verified_pair is None:
        return "skip", None
    gt_out, _ver = verified_pair

    try:
        _, model_jpeg = capture_pil_and_jpeg(page, viewport=viewport, quality=jpeg_quality)
        _, dom_json = extract_pruned_dom(
            page, viewport_kind=viewport, max_bytes=MAX_DOM_BYTES, drop_flags=False
        )
    except Exception:
        return "skip", None

    if len(dom_json.encode("utf-8")) > MAX_DOM_BYTES:
        return "skip", None

    ph_int = compute_phash64(model_jpeg)
    if bench_phashes and is_phash_too_close(ph_int, bench_phashes, phash_max_hamming):
        return "skip", None

    cats = sorted({d.category for d in gt_out.defects})
    rec = {
        "case_id": case_id,
        "stream": "stream_b",
        "sub_bucket": sub_bucket,
        "family_id": family_id,
        "viewport": viewport,
        "html": html,
        "image_bytes": model_jpeg,
        "dom_full_json": dom_json,
        "gt_output_json": gt_out.model_dump_json(),
        "verdict": gt_out.verdict,
        "categories": cats,
        "is_hard_negative": False,
        "gt_scores_json": json.dumps(gt_out.scores.model_dump(), separators=(",", ":")),
        "phash64_hex": phash_hex(ph_int),
        "roundtrip_verified": True,
    }
    return "buggy", rec


def _mine_external_clean_stress_batch(
    pool: BrowserPool,
    clean_ext_items: Sequence[tuple[str, str, ViewportKind]],
    *,
    max_per_clean: int,
    start_seq: int,
    rng_seed: int,
    bench_phashes: Sequence[int] = (),
    phash_max_hamming: int = 8,
) -> list[dict[str, Any]]:
    """Run responsive-stress perturbations on real clean external HTML pages and mine blind."""
    rng = random.Random(rng_seed)
    out: list[dict[str, Any]] = []
    seq = start_seq

    # Group by viewport so we use warm viewport pages cleanly
    by_vp: dict[ViewportKind, list[tuple[str, str]]] = {"desktop": [], "mobile": []}
    for fid, html, vp in clean_ext_items:
        by_vp[vp].append((fid, html))

    for vp in ("desktop", "mobile"):
        items = by_vp[vp]
        if not items:
            continue
        eligible_cats = [c for c in ALL_CATEGORIES if vp in get_category_spec(c).viewports]

        def _worker(chunk: Sequence[tuple[str, str]], base_seq: int) -> list[dict[str, Any]]:
            def _fn(page: Page) -> list[dict[str, Any]]:
                local_recs: list[dict[str, Any]] = []
                lseq = base_seq
                for fid, base_html in chunk:
                    try:
                        fast_load_html(page, base_html, timeout_ms=pool.timeout_ms)
                        if len(detect_defects(page, viewport=vp).defects) != 0:
                            continue
                        dom_info = inspect_clean_dom(page, viewport=vp)
                    except Exception:
                        continue

                    chosen_cats = [
                        eligible_cats[(lseq + j * 3) % len(eligible_cats)]
                        for j in range(max_per_clean)
                    ]
                    for j, cat in enumerate(chosen_cats):
                        try:
                            spec = compose_mutations(
                                clean_html=base_html,
                                categories=(cat,),
                                viewport=vp,
                                variant=j % 3,
                                dom_info=dom_info,
                            )
                        except Exception:
                            continue
                        kind, rec = _mine_wild_page_on_worker(
                            page,
                            html=spec.mutated_html,
                            family_id=fid,
                            sub_bucket="wild_external_stress",
                            viewport=vp,
                            case_id=f"sb_ext_s_{lseq:06d}",
                            timeout_ms=pool.timeout_ms,
                            jpeg_quality=pool.jpeg_quality,
                            bench_phashes=bench_phashes,
                            phash_max_hamming=phash_max_hamming,
                        )
                        lseq += 1
                        if kind == "buggy" and rec is not None:
                            local_recs.append(rec)
                return local_recs

            return pool.run(_fn, viewport=vp)

        # Split items across pool workers
        chunk_sz = max(1, (len(items) + pool.num_workers - 1) // pool.num_workers)
        chunks = [items[i : i + chunk_sz] for i in range(0, len(items), chunk_sz)]
        with ThreadPoolExecutor(max_workers=pool.num_workers) as ex:
            futs = []
            for ch in chunks:
                futs.append(ex.submit(_worker, ch, seq))
                seq += len(ch) * max_per_clean + 1
            for fut in as_completed(futs):
                out.extend(fut.result())

    rng.shuffle(out)
    return out


def run_stream_b(
    out_dir: str | Path,
    cfg: StreamBConfig | None = None,
    *,
    pool: BrowserPool | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Stream B wild & responsive-stress oracle mining with chunked Parquet resume."""
    config = cfg or StreamBConfig()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    state_path = out_path / "stream_b_state.json"

    if state_path.is_file():
        prev = json.loads(state_path.read_text(encoding="utf-8"))
        if prev.get("completed") and int(prev.get("total_written", 0)) >= config.target_count:
            if verbose:
                print(
                    f"[stream_b] Resuming: already completed ({prev['total_written']} records).",
                    flush=True,
                )
            return prev

    bench_ids = get_bench_family_ids(config.split_lock_path)
    phash_max_h, bench_phashes = load_bench_phashes(config.fingerprints_path)
    train_wild_fams = [fid for fid in TRAIN_WILD_FAMILY_IDS if fid not in bench_ids]
    for fid in train_wild_fams:
        assert_train_only_family(fid, bench_ids)

    writer = RawShardWriter(out_path, prefix="stream_b", shard_size=config.shard_size)
    existing_buckets: Counter[str] = Counter()
    existing_cats: Counter[str] = Counter()
    seen_img_hashes: set[str] = set()
    for p in writer.shard_paths:
        tbl = pq.read_table(p, columns=["sub_bucket", "categories", "image_bytes"])
        for sb, cats, img_b in zip(
            tbl["sub_bucket"].to_pylist(),
            tbl["categories"].to_pylist(),
            tbl["image_bytes"].to_pylist(),
        ):
            existing_buckets[str(sb)] += 1
            for c in cats or ():
                existing_cats[str(c)] += 1
            if img_b:
                seen_img_hashes.add(hashlib.sha256(img_b).hexdigest())

    remaining = max(0, config.target_count - writer.total_written)
    seq_cursor = writer.total_written + 1
    t0 = time.perf_counter()

    owns_pool = pool is None
    active_pool = pool if pool is not None else BrowserPool(num_workers=config.num_workers, timeout_ms=6000)

    def _accept_records(recs: Sequence[dict[str, Any]]) -> int:
        nonlocal remaining
        added = 0
        for rec in recs:
            if remaining <= 0:
                break
            ih = hashlib.sha256(rec["image_bytes"]).hexdigest()
            if ih in seen_img_hashes:
                continue
            seen_img_hashes.add(ih)
            writer.add(rec)
            existing_buckets[rec["sub_bucket"]] += 1
            for c in rec["categories"]:
                existing_cats[c] += 1
            remaining -= 1
            added += 1
        return added

    try:
        # -------------------------------------------------------------------
        # Stage B1: Real External Train Families (if --extra-seed-dir passed)
        # -------------------------------------------------------------------
        if remaining > 0 and config.extra_seed_dir is not None and config.extra_seed_dir.is_dir():
            ext_fams = [
                fam
                for fam in discover_external_families(config.extra_seed_dir)
                if fam.family_id not in bench_ids
            ]
            ext_tasks: list[tuple[str, str, ViewportKind, int]] = []
            for fam in ext_fams:
                assert_train_only_family(fam.family_id, bench_ids)
                for html_path in fam.html_files:
                    try:
                        raw_html = html_path.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    sanitized = sanitize_external_html(raw_html)
                    for vp in ("desktop", "mobile"):
                        ext_tasks.append((fam.family_id, sanitized, vp, seq_cursor))
                        seq_cursor += 1

            clean_ext_pool: list[tuple[str, str, ViewportKind]] = []
            # Run direct mining in batches grouped by viewport
            for vp in ("desktop", "mobile"):
                if remaining <= 0:
                    break
                vp_items = [(fid, h, s_id) for fid, h, v, s_id in ext_tasks if v == vp]
                batch_sz = 12
                batches = [vp_items[i : i + batch_sz] for i in range(0, len(vp_items), batch_sz)]

                def _mine_ext_batch(
                    batch: Sequence[tuple[str, str, int]], viewport: ViewportKind = vp
                ) -> tuple[list[dict[str, Any]], list[tuple[str, str, ViewportKind]]]:
                    def _fn(page: Page) -> tuple[list[dict[str, Any]], list[tuple[str, str, ViewportKind]]]:
                        buggy: list[dict[str, Any]] = []
                        clean_found: list[tuple[str, str, ViewportKind]] = []
                        for fid, h, s_id in batch:
                            kind, rec = _mine_wild_page_on_worker(
                                page,
                                html=h,
                                family_id=fid,
                                sub_bucket="wild_external",
                                viewport=viewport,
                                case_id=f"sb_ext_{s_id:06d}",
                                timeout_ms=active_pool.timeout_ms,
                                jpeg_quality=active_pool.jpeg_quality,
                                bench_phashes=bench_phashes,
                                phash_max_hamming=phash_max_h,
                            )
                            if kind == "buggy" and rec is not None:
                                buggy.append(rec)
                            elif kind == "clean":
                                clean_found.append((fid, h, viewport))
                        return buggy, clean_found

                    return active_pool.run(_fn, viewport=viewport)

                with ThreadPoolExecutor(max_workers=config.num_workers) as ex:
                    for fut in as_completed([ex.submit(_mine_ext_batch, b) for b in batches]):
                        buggy, clean_found = fut.result()
                        _accept_records(buggy)
                        clean_ext_pool.extend(clean_found)

            if verbose:
                print(
                    f"[stream_b][ext direct] harvested={writer.total_written + len(writer._buf)}, "
                    f"clean_ext_bases={len(clean_ext_pool)}, remaining={remaining}",
                    flush=True,
                )

            # Stress-sweep clean external apps to harvest real-DOM multi-framework bugs
            if remaining > 0 and clean_ext_pool and config.max_external_stress_per_clean > 0:
                stress_cap = min(
                    config.max_external_stress_per_clean,
                    max(2, remaining // max(1, len(clean_ext_pool))),
                )
                stress_recs = _mine_external_clean_stress_batch(
                    active_pool,
                    clean_ext_pool,
                    max_per_clean=stress_cap,
                    start_seq=seq_cursor,
                    rng_seed=config.seed,
                    bench_phashes=bench_phashes,
                    phash_max_hamming=phash_max_h,
                )
                seq_cursor += len(clean_ext_pool) * stress_cap + 10
                _accept_records(stress_recs)
                if verbose:
                    print(
                        f"[stream_b][ext stress] total={writer.total_written + len(writer._buf)}/{config.target_count} "
                        f"(remaining={remaining})",
                        flush=True,
                    )

        # -------------------------------------------------------------------
        # Stage B2: Parametric Train-Only `wild_oss_*` Expansion Mining
        # -------------------------------------------------------------------
        exp_cursor = 0
        # Exclude families with consistently zero wild_oss verification yield only AFTER letting all try
        # (remember 9/10 pass including our #blackslab slate refinement!)
        batch_sz = 16
        wave_size = max(4, config.num_workers * 4)

        while remaining > 0:
            # Generate a bounded wave of candidate (family_id, exp_idx, viewport) tasks
            wave_tasks: dict[ViewportKind, list[tuple[str, int, int]]] = {"desktop": [], "mobile": []}
            want_cands = max(wave_size * batch_sz, int(remaining * 1.35))
            # Cap single outer iteration to keep memory & responsiveness tight
            want_cands = min(want_cands, wave_size * batch_sz * 2)

            for _ in range(want_cands):
                fid = train_wild_fams[exp_cursor % len(train_wild_fams)]
                vp: ViewportKind = "desktop" if (exp_cursor % 5) < 3 else "mobile"
                if fid == "wild_oss_fintech_wallet_mobile":
                    vp = "mobile" if (exp_cursor % 4) < 3 else "desktop"
                local_exp = exp_cursor // len(train_wild_fams)
                wave_tasks[vp].append((fid, local_exp, seq_cursor))
                seq_cursor += 1
                exp_cursor += 1

            def _mine_oss_batch(
                batch: Sequence[tuple[str, int, int]], viewport: ViewportKind
            ) -> list[dict[str, Any]]:
                def _fn(page: Page) -> list[dict[str, Any]]:
                    recs: list[dict[str, Any]] = []
                    for fid, e_idx, s_id in batch:
                        html = _expand_wild_oss_html(fid, e_idx)
                        kind, rec = _mine_wild_page_on_worker(
                            page,
                            html=html,
                            family_id=fid,
                            sub_bucket="wild_oss",
                            viewport=viewport,
                            case_id=f"sb_oss_{s_id:06d}",
                            timeout_ms=active_pool.timeout_ms,
                            jpeg_quality=active_pool.jpeg_quality,
                            bench_phashes=bench_phashes,
                            phash_max_hamming=phash_max_h,
                        )
                        if kind == "buggy" and rec is not None:
                            recs.append(rec)
                    return recs

                return active_pool.run(_fn, viewport=viewport)

            work_batches: list[tuple[list[tuple[str, int, int]], ViewportKind]] = []
            for vp in ("desktop", "mobile"):
                items = wave_tasks[vp]
                for i in range(0, len(items), batch_sz):
                    work_batches.append((items[i : i + batch_sz], vp))

            added_wave = 0
            with ThreadPoolExecutor(max_workers=config.num_workers) as ex:
                futs = [ex.submit(_mine_oss_batch, b, vp) for b, vp in work_batches]
                for fut in as_completed(futs):
                    added_wave += _accept_records(fut.result())

            if verbose:
                elapsed = max(0.01, time.perf_counter() - t0)
                written_now = writer.total_written + len(writer._buf)
                print(
                    f"[stream_b][wild_oss] {written_now}/{config.target_count} "
                    f"({written_now / elapsed:.1f} rec/s, wave+{added_wave}, rem={remaining})",
                    flush=True,
                )

            if added_wave == 0:
                break

        writer.flush()
    finally:
        if owns_pool:
            active_pool.close()

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "stream": "stream_b",
        "completed": True,
        "total_written": writer.total_written,
        "shard_count": len(writer.shard_paths),
        "shard_files": [p.name for p in writer.shard_paths],
        "bucket_counts": dict(sorted(existing_buckets.items())),
        "category_counts": dict(sorted(existing_cats.items())),
        "elapsed_sec": elapsed_s,
    }
    tmp_state = state_path.with_suffix(".json.tmp")
    tmp_state.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_state, state_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PixelCritic Stream B Wild & Responsive-Stress Oracle Miner")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for raw Stream B Parquet shards")
    parser.add_argument("--target", type=int, default=10_000, help="Target verified wild samples")
    parser.add_argument("--extra-seed-dir", type=Path, default=None, help="Optional external HTML projects directory")
    parser.add_argument("--workers", type=int, default=4, help="Playwright worker count")
    parser.add_argument("--shard-size", type=int, default=1000, help="Records per Parquet shard")
    parser.add_argument("--seed", type=int, default=202, help="Deterministic RNG seed")
    args = parser.parse_args(argv)

    cfg = StreamBConfig(
        target_count=args.target,
        extra_seed_dir=args.extra_seed_dir,
        num_workers=args.workers,
        shard_size=args.shard_size,
        seed=args.seed,
    )
    summary = run_stream_b(args.out_dir, cfg=cfg, verbose=True)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "StreamBConfig",
    "run_stream_b",
]
