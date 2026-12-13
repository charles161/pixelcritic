# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Verification suite for PixelCritic-Bench v1.0 builder, split lock, freeze, and wild seeds."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from PIL import Image

from pixelcritic.bench.build_bench import (
    BENCH_SYNTH_FAMILY_IDS,
    BENCH_SYNTH_HARDNEG_IDS,
    BENCH_SYNTH_STANDARD_IDS,
    anonymize_external_topic,
    build_split_lock,
    discover_external_families,
    normalize_external_topic,
    sanitize_external_html,
)
from pixelcritic.bench.evaluate import (
    evaluate_predictions,
    load_bench_manifest,
)
from pixelcritic.bench.templates import TEMPLATE_FAMILIES
from pixelcritic.bench.wild_seeds import (
    BENCH_WILD_FAMILY_IDS,
    TRAIN_WILD_FAMILY_IDS,
    WILD_SEED_FAMILIES,
    render_wild_seed,
)
from pixelcritic.data_factory.dedup_pack import (
    ContaminationFirewall,
    hamming_distance,
)
from pixelcritic.data_factory.mutators import synthesize_wild_fix_patches
from pixelcritic.dom_pruner import MAX_DOM_BYTES
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import detect_defects
from pixelcritic.oracle.verifier import verify_css_patches_on_page
from pixelcritic.runtime.backends import InferenceResponse
from pixelcritic.schema import PixelCriticOutput
from pixelcritic.taxonomy import CRAFT_CATEGORIES, STRUCTURAL_CATEGORIES

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_V1_DIR = REPO_ROOT / "bench" / "v1"
MANIFEST_PATH = BENCH_V1_DIR / "manifest.json"
SPLIT_LOCK_PATH = BENCH_V1_DIR / "split_lock.json"
FINGERPRINTS_PATH = BENCH_V1_DIR / "fingerprints.json"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "bench_v1"

_PERSONAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+"
)
_EXTERNAL_URL_RE = re.compile(r"https?://", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Open-Source Wild Seed Library (`wild_seeds.py`)
# ---------------------------------------------------------------------------


def test_wild_seeds_registry_and_offline_hygiene() -> None:
    assert len(WILD_SEED_FAMILIES) == 12
    ids = [f.family_id for f in WILD_SEED_FAMILIES]
    assert len(ids) == len(set(ids))
    assert len(BENCH_WILD_FAMILY_IDS) == 2
    assert len(TRAIN_WILD_FAMILY_IDS) == 10
    assert set(BENCH_WILD_FAMILY_IDS).isdisjoint(TRAIN_WILD_FAMILY_IDS)
    assert set(BENCH_WILD_FAMILY_IDS) | set(TRAIN_WILD_FAMILY_IDS) == set(ids)

    for fam in WILD_SEED_FAMILIES:
        for variant in (0, 1, 7, 14, 19):
            html = fam.render_html(variant)
            assert "<!doctype html>" in html.lower()
            assert not _PERSONAL_PATH_RE.search(html), f"Personal path in {fam.family_id}"
            assert not _EXTERNAL_URL_RE.search(html), f"External URL in {fam.family_id}"


def test_bench_wild_seeds_pass_live_playwright_roundtrip() -> None:
    with BrowserPool(num_workers=2, timeout_ms=5000) as pool:
        for fid in BENCH_WILD_FAMILY_IDS:
            for variant in range(5):
                html = render_wild_seed(fid, variant)
                for vp in ("desktop", "mobile"):

                    def _check(page, h=html, viewport=vp):
                        pool.load_html(page, h, wait_ms=15)
                        snap = detect_defects(page, viewport=viewport)
                        assert len(snap.defects) >= 1, f"{fid} v={variant} [{viewport}] had 0 defects"
                        patches = synthesize_wild_fix_patches(page, viewport, snap.defects)
                        ver = verify_css_patches_on_page(
                            page=page,
                            patches=patches,
                            viewport=viewport,
                            before_snapshot=snap,
                            target_categories=sorted({d.category for d in snap.defects}),
                        )
                        return ver

                    ver = pool.run(_check, viewport=vp)
                    assert ver.full_page_fixed, f"{fid} v={variant} [{vp}] failed full_page_fixed"
                    assert ver.anti_hack.passed, f"{fid} v={variant} [{vp}] anti_hack={ver.anti_hack.violations}"
                    assert len(ver.new_regressions) == 0


# ---------------------------------------------------------------------------
# 2. Topic Normalization, Anonymization, Sanitization & Split Lock Unit Tests
# ---------------------------------------------------------------------------


def test_external_topic_normalization_and_anonymization() -> None:
    variants = (
        "runner-v10-alpine-map",
        "runner-v12-heldout-alpine-map",
        "runner-v13-fresh5-alpine-map",
        "runner-v15-fresh5-live-alpine-map-r2",
        "runner-blind-alpine-map",
        "runner-v12-heldout-smart-alpine-map",
    )
    normalized = {normalize_external_topic(name) for name in variants}
    assert normalized == {"alpine-map"}

    fam_id = anonymize_external_topic("alpine-map")
    assert re.fullmatch(r"wild_ext_[0-9a-f]{10}", fam_id)
    assert "alpine" not in fam_id


def test_discover_external_families_excludes_private_and_merges_versions(tmp_path: Path) -> None:
    sample_html = "<!doctype html><html><body><h1>Demo</h1></body></html>"
    dirs = [
        "build-a-private-mobile-app",
        "design-a-personal-journal",
        "dr-example-clinic-app",
        "client-internal-portal",
        "sample-health-android",
        "suite-v10-harbor-ledger",
        "suite-v12-heldout-harbor-ledger",
        "suite-v6-exp-forecast",
        "suite-v12-heldout-coastal-forecast",
        "suite-v7-optics-blind",
        "suite-v8-empty-no-html",
    ]
    for name in dirs:
        d = tmp_path / name
        d.mkdir()
        if "empty" not in name:
            (d / "index.html").write_text(sample_html, encoding="utf-8")

    discovered = discover_external_families(tmp_path)
    # Only harbor-ledger (2 dirs), forecast+coastal-forecast (2 dirs), and optics (1 dir) remain!
    assert len(discovered) == 3
    total_files = sum(len(f.html_files) for f in discovered)
    assert total_files == 5
    for fam in discovered:
        assert re.fullmatch(r"wild_ext_[0-9a-f]{10}", fam.family_id)
        for path in fam.html_files:
            assert "private" not in path.parent.name
            assert "dr-" not in path.parent.name
            assert "android" not in path.parent.name


def test_sanitize_external_html_strips_network_and_paths() -> None:
    fake_mac = "/" + "Users" + "/alice/work/app/.env"
    fake_unix = "/" + "home" + "/bob/project"
    dirty = f"""<!doctype html>
<html>
<head>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">
  <script src="https://cdn.example.com/lib.js"></script>
  <script>
    const gl = canvas.getContext('webgl');
    fetch('https://api.example.com/data');
  </script>
  <script>
    const tick = () => requestAnimationFrame(tick);
    setInterval(() => {{}}, 16);
    window.__ok = true;
  </script>
</head>
<body>
  <img src="https://example.com/hero.png" alt="Hero">
  <p>Config at {fake_mac} and {fake_unix}</p>
</body>
</html>"""
    clean = sanitize_external_html(dirty)
    assert "https://fonts.googleapis.com" not in clean
    assert "cdn.example.com" not in clean
    assert "api.example.com" not in clean
    assert "https://example.com/hero.png" not in clean
    assert "data:image/svg+xml;base64," in clean
    assert "requestAnimationFrame(" not in clean
    assert "setInterval(" not in clean
    assert "window.__ok = true;" in clean
    assert not _PERSONAL_PATH_RE.search(clean)


def test_build_split_lock_is_deterministic_and_disjoint(tmp_path: Path) -> None:
    for i in range(10):
        d = tmp_path / f"suite-v12-topic-{i:02d}"
        d.mkdir()
        (d / "page.html").write_text("<html><body><h1>Hi</h1></body></html>", encoding="utf-8")

    lock_a = build_split_lock(extra_seed_dir=tmp_path)
    lock_b = build_split_lock(extra_seed_dir=tmp_path)

    assert lock_a.overlap_count == 0
    assert lock_a.split_lock_sha256 == lock_b.split_lock_sha256
    assert len(lock_a.bench_families) + len(lock_a.train_families) == len(TEMPLATE_FAMILIES) + len(WILD_SEED_FAMILIES) + 10
    assert set(BENCH_SYNTH_FAMILY_IDS).issubset(lock_a.bench_family_ids)
    assert set(BENCH_WILD_FAMILY_IDS).issubset(lock_a.bench_family_ids)
    assert "topic-" not in json.dumps(lock_a.to_dict())


# ---------------------------------------------------------------------------
# 3. Frozen 500-Case PixelCritic-Bench v1.0 Integrity & Stratification Gates
# ---------------------------------------------------------------------------


def test_frozen_split_lock_integrity() -> None:
    assert SPLIT_LOCK_PATH.is_file(), f"Missing {SPLIT_LOCK_PATH}"
    raw_text = SPLIT_LOCK_PATH.read_text(encoding="utf-8")
    assert not _PERSONAL_PATH_RE.search(raw_text)

    data = json.loads(raw_text)
    assert data["overlap_count"] == 0
    bench_fams = data["bench_families"]
    train_fams = data["train_families"]
    bench_ids = {f["family_id"] for f in bench_fams}
    train_ids = {f["family_id"] for f in train_fams}
    assert bench_ids.isdisjoint(train_ids)
    assert len(bench_ids) == data["bench_family_count"]
    assert len(train_ids) == data["train_family_count"]
    assert 0.14 <= data["bench_ratio"] <= 0.20

    # Verify canonical SHA-256 of split lock
    canonical = {"bench_families": bench_fams, "train_families": train_fams}
    expected_sha = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert data["split_lock_sha256"] == expected_sha

    # Synthetic & wild_oss exact counts
    synth_bench = [f for f in bench_fams if f["source_type"] == "synthetic"]
    synth_train = [f for f in train_fams if f["source_type"] == "synthetic"]
    wild_bench = [f for f in bench_fams if f["source_type"] == "wild_oss"]
    wild_train = [f for f in train_fams if f["source_type"] == "wild_oss"]
    assert len(synth_bench) == 6
    assert len(synth_train) == 18
    assert len(wild_bench) == 2
    assert len(wild_train) == 10


def test_frozen_manifest_500_cases_hashes_and_stratification() -> None:
    assert MANIFEST_PATH.is_file(), f"Missing {MANIFEST_PATH}"
    raw_text = MANIFEST_PATH.read_text(encoding="utf-8")
    assert not _PERSONAL_PATH_RE.search(raw_text)

    manifest = json.loads(raw_text)
    split_lock = json.loads(SPLIT_LOCK_PATH.read_text(encoding="utf-8"))
    bench_ids = {f["family_id"] for f in split_lock["bench_families"]}
    train_ids = {f["family_id"] for f in split_lock["train_families"]}

    assert manifest["split_lock_sha256"] == split_lock["split_lock_sha256"]
    assert not Path(manifest["artifacts_root"]).is_absolute()
    assert manifest["total_cases"] == 500
    assert manifest["partition_counts"] == {"P1": 250, "P2": 125, "P3": 75, "P4": 50}

    # Verify load_bench_manifest loads all 500 cases AND passes 500/500 SHA-256 verification!
    loaded_cases = load_bench_manifest(MANIFEST_PATH, verify_hashes=True)
    assert len(loaded_cases) == 500

    raw_cases = manifest["cases"]
    assert len(raw_cases) == 500
    expected_cases_sha = hashlib.sha256(
        json.dumps(raw_cases, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert manifest["manifest_cases_sha256"] == expected_cases_sha

    # Global per-case invariants
    for raw_c, bc in zip(raw_cases, loaded_cases):
        assert raw_c["family_id"] in bench_ids
        assert raw_c["family_id"] not in train_ids
        assert raw_c["dom_bytes"] <= MAX_DOM_BYTES
        assert bc.dom_json is not None
        assert len(bc.dom_json.encode("utf-8")) <= MAX_DOM_BYTES
        PixelCriticOutput.model_validate(raw_c["gt_output"])

    # --- P1 checks (250 cases) ---
    p1 = [c for c in raw_cases if c["partition"] == "P1"]
    assert len(p1) == 250
    assert sum(1 for c in p1 if c["viewport"] == "desktop") == 150
    assert sum(1 for c in p1 if c["viewport"] == "mobile") == 100
    p1_primary = Counter(c["primary_category"] for c in p1)
    assert set(p1_primary.keys()) == set(STRUCTURAL_CATEGORIES)
    assert all(cnt == 25 for cnt in p1_primary.values())
    assert all(
        c["viewport"] == "mobile"
        for c in p1
        if c["primary_category"] == "touch_target_under_44px"
    )
    p1_single = [c for c in p1 if len({d["category"] for d in c["gt_output"]["defects"]}) == 1]
    p1_multi = [c for c in p1 if len({d["category"] for d in c["gt_output"]["defects"]}) >= 2]
    assert len(p1_single) == 160
    assert len(p1_multi) == 90
    assert all(c["roundtrip_verified"] and c["full_page_fixed"] for c in p1)
    assert all(all(mae > 3.5 for mae in c["bbox_maes"].values()) for c in p1)

    # --- P2 checks (125 cases) ---
    p2 = [c for c in raw_cases if c["partition"] == "P2"]
    assert len(p2) == 125
    assert all(c["roundtrip_verified"] and c["full_page_fixed"] for c in p2)
    p2_desktop = sum(1 for c in p2 if c["viewport"] == "desktop")
    p2_mobile = sum(1 for c in p2 if c["viewport"] == "mobile")
    assert 60 <= p2_desktop <= 80
    assert 45 <= p2_mobile <= 65
    p2_cats = {d["category"] for c in p2 for d in c["gt_output"]["defects"]}
    assert len(p2_cats) >= 10
    p2_phashes = [int(c["phash64_hex"], 16) for c in p2]
    for i in range(len(p2_phashes)):
        for j in range(i + 1, len(p2_phashes)):
            assert hamming_distance(p2_phashes[i], p2_phashes[j]) > 8

    # --- P3 checks (75 cases: 50 standard + 25 hard negatives) ---
    p3 = [c for c in raw_cases if c["partition"] == "P3"]
    assert len(p3) == 75
    p3_std = [c for c in p3 if not c["is_hard_negative"]]
    p3_hard = [c for c in p3 if c["is_hard_negative"]]
    assert len(p3_std) == 50
    assert len(p3_hard) == 25
    assert all(c["family_id"] in set(BENCH_SYNTH_HARDNEG_IDS) for c in p3_hard)
    for c in p3_std:
        assert c["gt_output"]["verdict"] == "clean"
        assert c["gt_output"]["defects"] == []
        sc = c["gt_output"]["scores"]
        assert min(sc["visual_craft"], sc["usability_a11y"], sc["anti_slop"]) >= 8.5
    for c in p3_hard:
        assert c["gt_output"]["verdict"] == "clean"
        assert c["gt_output"]["defects"] == []
        sc = c["gt_output"]["scores"]
        assert min(sc["visual_craft"], sc["usability_a11y"], sc["anti_slop"]) >= 9.0

    # --- P4 checks (50 cases = 25 matched pairs) ---
    p4 = [c for c in raw_cases if c["partition"] == "P4"]
    assert len(p4) == 50
    pairs: dict[str, list[dict]] = defaultdict(list)
    for c in p4:
        assert c["taste_pair_id"] is not None
        pairs[c["taste_pair_id"]].append(c)
    assert len(pairs) == 25
    p4_craft_cats: set[str] = set()
    twin_tastes: list[float] = []
    for pair_id, items in pairs.items():
        assert len(items) == 2, f"{pair_id} does not have 2 cases"
        cleans = [x for x in items if x["gt_output"]["verdict"] == "clean"]
        twins = [x for x in items if len(x["gt_output"]["defects"]) > 0]
        assert len(cleans) == 1 and len(twins) == 1
        anchor, twin = cleans[0], twins[0]
        assert 9.0 <= anchor["taste_rank_target"] <= 9.6
        assert 4.0 <= twin["taste_rank_target"] <= 7.2
        assert anchor["taste_rank_target"] > twin["taste_rank_target"] + 1.5
        assert twin["roundtrip_verified"] and twin["full_page_fixed"]
        assert all(mae > 3.5 for mae in twin["bbox_maes"].values())
        p4_craft_cats.update(d["category"] for d in twin["gt_output"]["defects"])
        twin_tastes.append(twin["taste_rank_target"])
    assert p4_craft_cats == set(CRAFT_CATEGORIES)
    assert min(twin_tastes) <= 4.5 and max(twin_tastes) >= 6.8


def test_frozen_contamination_firewall_and_spot_checks() -> None:
    assert FINGERPRINTS_PATH.is_file(), f"Missing {FINGERPRINTS_PATH}"
    raw_fp = FINGERPRINTS_PATH.read_text(encoding="utf-8")
    assert not _PERSONAL_PATH_RE.search(raw_fp)

    fw = ContaminationFirewall.load_fingerprints(FINGERPRINTS_PATH)
    split_lock = json.loads(SPLIT_LOCK_PATH.read_text(encoding="utf-8"))
    bench_ids = {f["family_id"] for f in split_lock["bench_families"]}

    assert bench_ids.issubset(fw.family_ids)
    assert len(fw.phashes) == 500
    assert len(fw.dom_minhashes) == 500
    assert all(len(mh) == 128 for mh in fw.dom_minhashes)
    assert all(tri is None for tri in fw.dom_trigrams)

    # Confirm firewall blocks a bench family & exact bench pHash
    res_block = fw.check_candidate(
        family_id=BENCH_SYNTH_STANDARD_IDS[0],
        phash64=fw.phashes[0],
        html="<html><body><div>unrelated</div></body></html>",
    )
    assert res_block.contaminated
    assert "family_id_match" in res_block.reasons
    assert "phash_too_close" in res_block.reasons

    # Confirm 12 annotated PNG spot-checks exist and decode cleanly
    spot_dir = ARTIFACTS_DIR / "spot_checks"
    pngs = sorted(spot_dir.glob("*_annotated.png"))
    assert len(pngs) == 12
    for png in pngs:
        with Image.open(png) as img:
            w, h = img.size
            assert (w, h) in ((896, 560), (392, 840))


def test_oracle_replay_passes_evaluate_predictions_end_to_end() -> None:
    """Confirm GT outputs achieve perfect 1.0 scores through the live Playwright eval harness."""
    cases = load_bench_manifest(MANIFEST_PATH, verify_hashes=False)
    by_part: dict[str, list] = defaultdict(list)
    for c in cases:
        by_part[c.partition].append(c)

    # Stratified 16-case live Playwright slice: 4 P1 + 4 P2 + 4 P3 + 4 P4 (2 matched pairs)
    sample = (
        by_part["P1"][:4]
        + by_part["P2"][:4]
        + by_part["P3"][:2]
        + [c for c in by_part["P3"] if c.is_hard_negative][:2]
        + by_part["P4"][:4]
    )
    responses = [
        InferenceResponse(
            case_id=c.case_id,
            raw_text=c.gt_output.model_dump_json(),
            latency_ms=10.0,
            cost_usd=0.0,
            model_id="oracle-gt",
        )
        for c in sample
    ]
    summary, _ = evaluate_predictions(
        cases=sample,
        responses=responses,
        mode="FAST",
        verify_playwright=True,
        playwright_workers=2,
        runtime_label="oracle",
    )
    assert summary.valid_json_rate == 1.0
    assert summary.defect_f1_macro == 1.0
    assert summary.defect_f1_micro == 1.0
    assert summary.bbox_map_50 == 1.0
    assert summary.clean_specificity == 1.0
    assert summary.hard_negative_specificity == 1.0
    assert summary.playwright_fix_pass_at_1 == 1.0
    assert summary.full_page_fix_at_1 == 1.0
    assert summary.anti_hack_violation_rate == 0.0
    assert summary.taste_pairwise_accuracy == 1.0
    assert summary.taste_spearman_rho >= 0.99
