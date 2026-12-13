# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""TDD integration & unit tests for Phase 2 3-Stream Data Factory & Parquet Packer."""

from __future__ import annotations

import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from pixelcritic.bench.templates import render_template
from pixelcritic.data_factory.dedup_pack import (
    ContaminationFirewall,
    compute_minhash,
    extract_dom_tag_trigrams,
    minhash_jaccard,
)
from pixelcritic.data_factory.mutators import _contrast_ratio, _parse_rgb
from pixelcritic.data_factory.pack_dataset import (
    GRPO_PARQUET_SCHEMA,
    SFT_PARQUET_SCHEMA,
    FastContaminationChecker,
    PackConfig,
    build_and_pack_dataset,
    pack_raw_shards,
)
from pixelcritic.data_factory.seed_diversifier import (
    BRAND_PALETTES,
    DEFAULT_FINGERPRINTS_PATH,
    DEFAULT_SPLIT_LOCK_PATH,
    MAX_GROUNDED_THINK_TOKENS,
    NEW_TRAIN_ARCHETYPES,
    assert_train_only_family,
    build_clean_seed_catalog,
    build_grounded_think,
    get_bench_family_ids,
)
from pixelcritic.data_factory.stream_a_synth import (
    RAW_RECORD_SCHEMA,
    StreamAConfig,
    fast_bbox_mae_arrays,
    run_stream_a,
)
from pixelcritic.data_factory.stream_b_mine import StreamBConfig
from pixelcritic.data_factory.stream_c_taste import StreamCConfig
from pixelcritic.dom_pruner import MAX_DOM_BYTES
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.runtime.annotate import compute_bbox_mae
from pixelcritic.schema import (
    AuditScores,
    CSSPatch,
    DefectItem,
    PixelCriticOutput,
    _estimate_tokens,
    parse_model_output,
)

_PERSONAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+"
)
_EXT_URL_RE = re.compile(r"https?://", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Seed Diversifier, Palettes, Split-Lock Disjointness & Grounded Think
# ---------------------------------------------------------------------------


def test_seed_diversifier_catalog_palettes_and_firewall_disjointness() -> None:
    bench_ids = get_bench_family_ids(DEFAULT_SPLIT_LOCK_PATH)
    assert len(bench_ids) == 13
    assert len(BRAND_PALETTES) >= 24
    assert len(NEW_TRAIN_ARCHETYPES) == 8

    # Guard raises on every bench family
    for bfid in bench_ids:
        with pytest.raises(ValueError, match="Contamination violation"):
            assert_train_only_family(bfid, bench_ids)

    # Every BrandPalette satisfies WCAG AA+ contrast invariants
    for pal in BRAND_PALETTES:
        bg = _parse_rgb(pal.bg)
        sf = _parse_rgb(pal.surface)
        ink = _parse_rgb(pal.ink)
        muted = _parse_rgb(pal.muted)
        acc = _parse_rgb(pal.accent)
        acc_ink = _parse_rgb(pal.accent_ink)
        assert _contrast_ratio(ink, bg) >= 7.0, f"{pal.palette_id} ink/bg low contrast"
        assert _contrast_ratio(ink, sf) >= 7.0, f"{pal.palette_id} ink/surface low contrast"
        assert _contrast_ratio(muted, bg) >= 4.5, f"{pal.palette_id} muted/bg low contrast"
        assert _contrast_ratio(muted, sf) >= 4.5, f"{pal.palette_id} muted/surface low contrast"
        assert _contrast_ratio(acc_ink, acc) >= 4.5, f"{pal.palette_id} accent contrast"

    catalog = build_clean_seed_catalog(count=640)
    assert len(catalog) == 640
    assert len({s.seed_id for s in catalog}) == 640
    assert all(s.family_id not in bench_ids for s in catalog)

    unique_fams = {s.family_id for s in catalog}
    assert len(unique_fams) == 26  # 18 train templates + 8 new train archetypes
    assert sum(1 for s in catalog if s.is_hard_negative) >= 150

    fw = ContaminationFirewall.load_fingerprints(DEFAULT_FINGERPRINTS_PATH)
    # Check 1 sample per family for offline hygiene and DOM Jaccard < 0.68 vs Bench
    checked_fams: set[str] = set()
    for s in catalog:
        if s.family_id in checked_fams:
            continue
        checked_fams.add(s.family_id)
        assert "<!doctype html>" in s.html.lower()
        assert not _PERSONAL_PATH_RE.search(s.html)
        assert not _EXT_URL_RE.search(s.html)
        mh = compute_minhash(extract_dom_tag_trigrams(s.html), num_perm=fw.num_perm)
        max_j = max(minhash_jaccard(mh, bmh) for bmh in fw.dom_minhashes)
        assert max_j < 0.68, f"Train family {s.family_id} DOM Jaccard too close to bench: {max_j:.3f}"


def test_build_grounded_think_bounds_and_parse_compatibility() -> None:
    clean_scores = AuditScores(visual_craft=9.2, usability_a11y=9.5, anti_slop=9.4)
    clean_out = PixelCriticOutput(verdict="clean", scores=clean_scores, defects=[])
    sample_dom = {"vp": {"k": "desktop", "w": 1440, "h": 900, "ovx": 0}, "meta": {"bg": "#f7f6f2"}, "els": []}

    for dom_arg in (sample_dom, None):
        for is_hn in (False, True):
            think = build_grounded_think("desktop", [], clean_scores, dom_arg, is_hard_negative=is_hn)
            assert 10 <= _estimate_tokens(think) <= MAX_GROUNDED_THINK_TOKENS
            raw = f"<think>{think}</think>\n{clean_out.model_dump_json()}"
            parsed = parse_model_output(raw, mode="GROUNDED")
            assert parsed.ok and not parsed.think_over_budget and not parsed.think_leaked

    # Worst-case 6 defects with long selectors still stays strictly <= 115 tokens
    defects = [
        DefectItem(
            id=f"d{i}",
            category="wcag_contrast_fail",
            severity="critical",
            viewport="mobile",
            bbox_1000=(20, 40 + i * 100, 920, 90 + i * 100),
            selector=f"main.pc-main > section:nth-of-type(2) > article.pc-card:nth-of-type({i}) > p.subtitle-text",
            explanation="Low contrast text failing WCAG AA 4.5:1.",
            css_patch=CSSPatch(
                selector=f"article.pc-card:nth-of-type({i}) > p",
                declarations={"color": "#111827", "background-color": "#ffffff"},
            ),
        )
        for i in range(1, 7)
    ]
    faulty_scores = AuditScores(visual_craft=4.5, usability_a11y=3.2, anti_slop=8.0)
    faulty_out = PixelCriticOutput.from_unsorted(scores=faulty_scores, defects=defects)
    for dom_arg in (sample_dom, None):
        think = build_grounded_think("mobile", faulty_out.defects, faulty_scores, dom_arg)
        assert _estimate_tokens(think) <= MAX_GROUNDED_THINK_TOKENS
        parsed = parse_model_output(f"<think>{think}</think>\n{faulty_out.model_dump_json()}", mode="GROUNDED")
        assert parsed.ok and not parsed.think_over_budget and not parsed.think_leaked


# ---------------------------------------------------------------------------
# 2. Fast MAE & Fast Contamination Checker Equivalence
# ---------------------------------------------------------------------------


def test_fast_bbox_mae_matches_canonical_compute_bbox_mae() -> None:
    rng = np.random.default_rng(7)
    arr_a = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
    arr_b = arr_a.copy()
    arr_b[40:120, 80:220, :] = np.clip(arr_b[40:120, 80:220, :].astype(np.int16) + 35, 0, 255).astype(np.uint8)

    buf_a, buf_b = io.BytesIO(), io.BytesIO()
    Image.fromarray(arr_a, mode="RGB").save(buf_a, format="PNG")
    Image.fromarray(arr_b, mode="RGB").save(buf_b, format="PNG")

    bbox = (250, 200, 688, 600)
    expected = compute_bbox_mae(buf_a.getvalue(), buf_b.getvalue(), bbox)
    actual = fast_bbox_mae_arrays(arr_a.astype(np.float32), arr_b.astype(np.float32), bbox)
    assert abs(actual - expected) < 1e-4


def test_fast_contamination_checker_rejects_bench_and_matches_firewall() -> None:
    fw = ContaminationFirewall.load_fingerprints(DEFAULT_FINGERPRINTS_PATH)
    checker = FastContaminationChecker(fw)

    # 1. Exact bench family ID rejection
    res_fam = checker.check("synth_saas_pricing", 0, "<html><body><main><p>hello</p></main></body></html>")
    assert res_fam.contaminated and "family_id_match" in res_fam.reasons

    # 2. Exact bench pHash rejection (Hamming distance 0 and 4 <= 8)
    bench_ph = fw.phashes[0]
    res_ph0 = checker.check("train_safe_family", bench_ph, "<html><body><main><p>hello</p></main></body></html>")
    res_ph4 = checker.check("train_safe_family", bench_ph ^ 0b101101, "<html><body><main><p>hello</p></main></body></html>")
    assert res_ph0.contaminated and "phash_too_close" in res_ph0.reasons
    assert res_ph4.contaminated and "phash_too_close" in res_ph4.reasons

    # 3. Exact bench DOM skeleton rejection (synth_saas_pricing HTML under fake train family name)
    bench_html = render_template("synth_saas_pricing", 0)
    res_dom = checker.check("train_spoofed_family", 0, bench_html)
    canon_dom = fw.check_candidate("train_spoofed_family", 0, bench_html)
    assert res_dom.contaminated and "dom_jaccard_too_high" in res_dom.reasons
    assert res_dom.contaminated == canon_dom.contaminated
    assert abs(res_dom.max_dom_jaccard - canon_dom.max_dom_jaccard) < 1e-5


# ---------------------------------------------------------------------------
# 3. Mini End-to-End 3-Stream Factory, Contamination Rejection & Parquet Pack
# ---------------------------------------------------------------------------


def test_mini_end_to_end_factory_conditioning_firewall_and_parquet(tmp_path: Path) -> None:
    # Create a tiny synthetic external seed directory with one buggy wild HTML page
    ext_dir = tmp_path / "ext_seeds"
    proj_dir = ext_dir / "suite-v1-harbor-mini-test"
    proj_dir.mkdir(parents=True)
    (proj_dir / "index.html").write_text(
        """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Harbor Mini</title>
<style>
body { margin: 0; background: #f8f7f4; color: #171717; font-family: sans-serif; font-size: 16px; line-height: 1.55; }
main { max-width: 960px; margin: 0 auto; padding: 28px 24px; }
h1 { font-size: 40px; margin: 0 0 12px; }
p.low-note { color: #d6d3cb; font-size: 15px; }
.cta { display: inline-flex; min-height: 48px; min-width: 48px; padding: 12px 20px; background: #14532d; color: #fff; text-decoration: none; border-radius: 8px; }
</style></head>
<body><main>
  <h1>Harbor dispatch monitor</h1>
  <p class="low-note">Live schedule status updates every minute across active coastal berths.</p>
  <a class="cta" data-primary-cta="true" href="#go">Open console</a>
</main></body></html>""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "dataset_mini"
    raw_dir = tmp_path / "raw_mini"

    # Generate ~44 samples across Stream A (20), Stream B (12), Stream C (12)
    sa_cfg = StreamAConfig(
        single_defect_target=8,
        multi_2_target=4,
        multi_3_target=2,
        clean_standard_target=4,
        clean_hard_neg_target=2,
        mutations_per_seed=7,
        shard_size=25,
        num_workers=2,
        seed=11,
    )
    sb_cfg = StreamBConfig(
        target_count=12,
        extra_seed_dir=ext_dir,
        max_external_stress_per_clean=2,
        shard_size=25,
        num_workers=2,
        seed=22,
    )
    sc_cfg = StreamCConfig(
        clean_anchor_target=4,
        single_slop_target=4,
        dual_slop_target=2,
        triple_slop_target=2,
        shard_size=25,
        num_workers=2,
        seed=33,
    )
    p_cfg = PackConfig(
        grpo_total_target=16,
        enforce_full_gates=False,
        seed=44,
    )

    stats = build_and_pack_dataset(
        out_dir=out_dir,
        extra_seed_dir=ext_dir,
        raw_dir=raw_dir,
        stream_a_cfg=sa_cfg,
        stream_b_cfg=sb_cfg,
        stream_c_cfg=sc_cfg,
        pack_cfg=p_cfg,
        num_workers=2,
        keep_raw=True,
        verbose=False,
    )

    assert stats["total_samples"] >= 36
    assert stats["contamination_hits_in_packed"] == 0
    assert stats["max_dom_bytes"] <= MAX_DOM_BYTES
    assert stats["faulty_roundtrip_rate"] == 1.0
    assert set(stats["stream_counts"].keys()) == {"stream_a", "stream_b", "stream_c"}

    # Check conditioning ratios roughly match 60/40 FAST/GROUNDED and 50/15/35 DOM
    n = stats["total_samples"]
    fast_ratio = stats["mode_counts"]["FAST"] / n
    drop_ratio = stats["dom_mode_counts"]["drop_flags"] / n
    vis_ratio = stats["dom_mode_counts"]["vision_only"] / n
    full_ratio = stats["dom_mode_counts"]["full"] / n
    assert 0.50 <= fast_ratio <= 0.70, f"Unexpected FAST ratio: {fast_ratio:.3f}"
    assert 0.40 <= drop_ratio <= 0.60, f"Unexpected drop_flags ratio: {drop_ratio:.3f}"
    assert 0.08 <= vis_ratio <= 0.24, f"Unexpected vision_only ratio: {vis_ratio:.3f}"
    assert 0.25 <= full_ratio <= 0.45, f"Unexpected full DOM ratio: {full_ratio:.3f}"

    # Read back SFT Parquet shard and validate EVERY single row
    sft_files = sorted((out_dir / "sft_shards").glob("train_*.parquet"))
    assert len(sft_files) >= 1
    sft_tbl = pq.read_table(sft_files[0])
    assert sft_tbl.schema == SFT_PARQUET_SCHEMA
    rows = sft_tbl.to_pylist()
    assert len(rows) == stats["total_samples"]

    for row in rows:
        assert row["roundtrip_verified"] is True
        im = Image.open(io.BytesIO(row["image_bytes"]))
        if row["viewport"] == "desktop":
            assert im.size == (896, 560)
        else:
            assert im.size == (392, 840)

        if row["dom_mode"] == "vision_only":
            assert row["dom_json"] is None
        else:
            assert isinstance(row["dom_json"], str)
            assert len(row["dom_json"].encode("utf-8")) <= MAX_DOM_BYTES
            dom_obj = json.loads(row["dom_json"])
            if row["dom_mode"] == "drop_flags":
                for el in dom_obj.get("els", []):
                    assert "f" not in el, "drop_flags leaked anomaly flags 'f'"

        parsed = parse_model_output(row["assistant_text"], mode=row["mode"])
        assert parsed.ok, f"Invalid assistant_text on {row['case_id']}: {parsed.error}"
        assert not parsed.think_leaked
        assert not parsed.think_over_budget

    # Read back GRPO Parquet pool and validate schema + full HTML
    grpo_file = out_dir / "grpo_pool" / "grpo_prompts.parquet"
    assert grpo_file.is_file()
    grpo_tbl = pq.read_table(grpo_file)
    assert grpo_tbl.schema == GRPO_PARQUET_SCHEMA
    grpo_rows = grpo_tbl.to_pylist()
    assert len(grpo_rows) == 16
    for grow in grpo_rows:
        assert "<!doctype html>" in grow["html"].lower() or "<html" in grow["html"].lower()
        gt_obj = PixelCriticOutput.model_validate_json(grow["gt_output_json"])
        assert gt_obj.verdict == grow["verdict"]
        assert grow["grpo_bucket"]

    # Inject 3 synthetic contaminated rows into a raw shard and verify firewall drops ALL 3!
    fw = ContaminationFirewall.load_fingerprints(DEFAULT_FINGERPRINTS_PATH)
    raw_shards = sorted(
        list((raw_dir / "stream_a").glob("stream_a_part_*.parquet"))
        + list((raw_dir / "stream_b").glob("stream_b_part_*.parquet"))
        + list((raw_dir / "stream_c").glob("stream_c_part_*.parquet"))
    )
    sample_raw = pq.read_table(raw_shards[0]).to_pylist()[0]

    def _make_poisoned(tag: str, fam_id: str, ph_hex: str, html_str: str) -> dict[str, object]:
        rec = dict(sample_raw)
        rec["case_id"] = f"poison_{tag}"
        rec["family_id"] = fam_id
        rec["phash64_hex"] = ph_hex
        rec["html"] = html_str
        # Unique image bytes so dedup doesn't mask contamination check
        rec["image_bytes"] = sample_raw["image_bytes"] + tag.encode("ascii")
        return rec

    poison_rows = [
        _make_poisoned("fam", "synth_saas_pricing", "0000000000000001", "<html><body><main><p>x</p></main></body></html>"),
        _make_poisoned("phash", "train_safe_poison", f"{fw.phashes[0]:016x}", "<html><body><main><p>y</p></main></body></html>"),
        _make_poisoned("dom", "train_safe_dom", "0000000000000002", render_template("synth_saas_pricing", 0)),
    ]
    poison_path = raw_dir / "poison_part_0000.parquet"
    cols = {f.name: [r[f.name] for r in poison_rows] for f in RAW_RECORD_SCHEMA}
    pq.write_table(pa.Table.from_pydict(cols, schema=RAW_RECORD_SCHEMA), poison_path)

    out_dir_2 = tmp_path / "dataset_poison_test"
    stats_2 = pack_raw_shards(
        raw_shards + [poison_path],
        out_dir=out_dir_2,
        cfg=PackConfig(grpo_total_target=10, enforce_full_gates=False, seed=44),
        verbose=False,
    )
    assert stats_2["dropped"]["contamination"] >= 3
    assert stats_2["contamination_hits_in_packed"] == 0
    assert stats_2["total_samples"] == stats["total_samples"]


def test_stream_a_resume_is_idempotent(tmp_path: Path) -> None:
    cfg = StreamAConfig(
        single_defect_target=4,
        multi_2_target=0,
        multi_3_target=0,
        clean_standard_target=2,
        clean_hard_neg_target=0,
        mutations_per_seed=4,
        shard_size=10,
        num_workers=2,
        seed=99,
    )
    with BrowserPool(num_workers=2) as pool:
        s1 = run_stream_a(tmp_path, cfg=cfg, pool=pool, verbose=False)
        s2 = run_stream_a(tmp_path, cfg=cfg, pool=pool, verbose=False)
    assert s1["completed"] is True
    assert s1["total_written"] == 6
    assert s2["total_written"] == 6
    assert s1["shard_files"] == s2["shard_files"]


def test_seed_diversifier_no_modular_resonance_high_volume_unique() -> None:
    from pixelcritic.data_factory.seed_diversifier import generate_clean_seed_batch

    std_seeds = generate_clean_seed_batch(10_000, standard_only=True, offset=0)
    hn_seeds = generate_clean_seed_batch(5_000, hard_negative_only=True, offset=0)
    assert len({s.html for s in std_seeds}) == 10_000
    assert len({s.html for s in hn_seeds}) == 5_000


def test_balance_clean_ratio_enforces_20_to_25_percent_window() -> None:
    import random
    from pixelcritic.data_factory.pack_dataset import _RowMeta, _balance_clean_ratio

    rng = random.Random(123)
    # 40% clean -> trimmed cleanly into [20%, 25%] while keeping hard negatives prioritized
    rows = [
        _RowMeta(0, i, "stream_a", "clean_hard_neg", "f", "desktop", "clean", (), True, 1000)
        for i in range(10)
    ] + [
        _RowMeta(0, 10 + i, "stream_a", "clean_standard", "f", "desktop", "clean", (), False, 1000)
        for i in range(30)
    ] + [
        _RowMeta(0, 40 + i, "stream_a", "single_defect", "f", "desktop", "broken", ("wcag_contrast_fail",), False, 1000)
        for i in range(60)
    ]
    balanced = _balance_clean_ratio(rows, min_clean_ratio=0.20, max_clean_ratio=0.25, rng=rng)
    clean_n = sum(1 for r in balanced if r.verdict == "clean")
    hard_n = sum(1 for r in balanced if r.verdict == "clean" and r.is_hard_negative)
    ratio = clean_n / len(balanced)
    assert 0.20 <= ratio <= 0.25, f"Expected ratio in [0.20, 0.25], got {ratio:.4f}"
    assert hard_n == 10, "Hard negatives should be preserved during standard-clean trimming"
