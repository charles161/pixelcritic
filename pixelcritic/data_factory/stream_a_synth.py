# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Stream A controlled fault-injection + clean negative generator (40,000 target samples).

Caches clean seed DOM inspection and clean pixels per warm worker page to emit K=12..16
verified single/multi-defect mutations back-to-back, enforcing:
  1. 0 baseline defects on clean seed,
  2. All target defect categories triggered (<= 6 total, valid PixelCriticOutput),
  3. Per-target-category bbox RGB MAE > 3.5 vs clean baseline,
  4. Live Playwright `verify_css_patches_on_page` passes with `full_page_fixed=True`,
     `anti_hack.passed=True`, and `len(new_regressions) == 0`,
  5. Hard-verified pruned DOM `<= 2,048` UTF-8 bytes,
  6. Bounded memory via chunked Parquet shard flushing with atomic resume support.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from playwright.sync_api import Page

from pixelcritic.bench.build_bench import _build_gt_output_from_defects, _clamp_score
from pixelcritic.data_factory.dedup_pack import compute_phash64, phash_hex
from pixelcritic.data_factory.mutators import (
    ORTHOGONAL_GROUPS,
    compose_mutations,
    inspect_clean_dom,
    sample_compatible_combinations,
)
from pixelcritic.data_factory.seed_diversifier import (
    CleanSeed,
    DEFAULT_FINGERPRINTS_PATH,
    DEFAULT_SPLIT_LOCK_PATH,
    assert_train_only_family,
    generate_clean_seed_batch,
    get_bench_family_ids,
    is_phash_too_close,
    load_bench_phashes,
)
from pixelcritic.dom_pruner import MAX_DOM_BYTES, extract_pruned_dom
from pixelcritic.oracle.browser_pool import VIEWPORT_SPECS, BrowserPool
from pixelcritic.oracle.detector import DetectedDefect, detect_defects
from pixelcritic.oracle.verifier import verify_css_patches_on_page
from pixelcritic.schema import MAX_DEFECTS, AuditScores, PixelCriticOutput, ViewportKind
from pixelcritic.taxonomy import ALL_CATEGORIES, get_category_spec

try:
    _LANCZOS = Image.Resampling.LANCZOS
except AttributeError:  # pragma: no cover
    _LANCZOS = Image.LANCZOS  # type: ignore[attr-defined]


RAW_RECORD_SCHEMA = pa.schema(
    [
        ("case_id", pa.string()),
        ("stream", pa.string()),
        ("sub_bucket", pa.string()),
        ("family_id", pa.string()),
        ("viewport", pa.string()),
        ("html", pa.string()),
        ("image_bytes", pa.binary()),
        ("dom_full_json", pa.string()),
        ("gt_output_json", pa.string()),
        ("verdict", pa.string()),
        ("categories", pa.list_(pa.string())),
        ("is_hard_negative", pa.bool_()),
        ("gt_scores_json", pa.string()),
        ("phash64_hex", pa.string()),
        ("roundtrip_verified", pa.bool_()),
    ]
)

_FAST_SETTLE_JS = r"""
async () => {
  if (!document.querySelector('style[data-pixelcritic-internal="freeze"]')) {
    const s = document.createElement('style');
    s.setAttribute('data-pixelcritic-internal', 'freeze');
    s.textContent =
      '*, *::before, *::after { transition-duration: 0s !important; ' +
      'animation-duration: 0s !important; animation-delay: 0s !important; ' +
      'scroll-behavior: auto !important; }';
    (document.head || document.documentElement).appendChild(s);
  }
  window.scrollTo(0, 0);
  await new Promise(resolve => requestAnimationFrame(() => resolve()));
}
"""


def fast_load_html(page: Page, html: str, timeout_ms: int = 5000) -> None:
    """Fast deterministic offline HTML load onto a warm worker page."""
    page.set_content(html, wait_until="domcontentloaded", timeout=timeout_ms)
    page.evaluate(_FAST_SETTLE_JS)


def fast_bbox_mae_arrays(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    bbox_1000: tuple[int, int, int, int] | Sequence[int],
) -> float:
    """Compute exact 0..255 RGB MAE inside bbox_1000 on pre-decoded float32 HxWx3 arrays."""
    h, w = arr_a.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_1000)
    px1 = max(0, min(w - 1, int(round(x1 / 1000.0 * w))))
    py1 = max(0, min(h - 1, int(round(y1 / 1000.0 * h))))
    px2 = max(px1 + 1, min(w, int(round(x2 / 1000.0 * w))))
    py2 = max(py1 + 1, min(h, int(round(y2 / 1000.0 * h))))
    return float(np.mean(np.abs(arr_a[py1:py2, px1:px2] - arr_b[py1:py2, px1:px2])))


def pil_to_model_jpeg(pil_rgb: Image.Image, viewport: ViewportKind, quality: int = 82) -> bytes:
    """Resize a PIL RGB image to canonical model resolution and encode JPEG."""
    spec = VIEWPORT_SPECS[viewport]
    target = (int(spec["model_width"]), int(spec["model_height"]))
    resized = pil_rgb.resize(target, _LANCZOS) if pil_rgb.size != target else pil_rgb
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def capture_pil_and_jpeg(
    page: Page,
    viewport: ViewportKind,
    quality: int = 82,
) -> tuple[Image.Image, bytes]:
    """Capture above-the-fold screenshot once, returning decoded PIL RGB and model JPEG bytes."""
    raw = page.screenshot(type="jpeg", quality=92, full_page=False)
    pil_rgb = Image.open(io.BytesIO(raw)).convert("RGB")
    model_jpeg = pil_to_model_jpeg(pil_rgb, viewport=viewport, quality=quality)
    return pil_rgb, model_jpeg


class RawShardWriter:
    """Memory-bounded streaming Parquet shard writer with atomic commit and resume."""

    def __init__(
        self,
        out_dir: Path,
        prefix: str,
        shard_size: int = 1000,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_size = max(1, int(shard_size))
        self._buf: list[dict[str, Any]] = []
        self.shard_paths: list[Path] = sorted(self.out_dir.glob(f"{self.prefix}_part_*.parquet"))
        self.total_written = 0
        for p in self.shard_paths:
            self.total_written += pq.ParquetFile(p).metadata.num_rows
        self._next_idx = len(self.shard_paths)

    def add(self, record: dict[str, Any]) -> None:
        self._buf.append(record)
        if len(self._buf) >= self.shard_size:
            self.flush()

    def add_many(self, records: Sequence[dict[str, Any]]) -> None:
        for rec in records:
            self.add(rec)

    def flush(self) -> Path | None:
        if not self._buf:
            return None
        columns: dict[str, list[Any]] = {field.name: [] for field in RAW_RECORD_SCHEMA}
        for rec in self._buf:
            for field in RAW_RECORD_SCHEMA:
                columns[field.name].append(rec[field.name])
        table = pa.Table.from_pydict(columns, schema=RAW_RECORD_SCHEMA)
        dest = self.out_dir / f"{self.prefix}_part_{self._next_idx:04d}.parquet"
        tmp = dest.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="zstd", compression_level=3)
        os.replace(tmp, dest)
        self.shard_paths.append(dest)
        self.total_written += len(self._buf)
        self._next_idx += 1
        self._buf.clear()
        return dest


@dataclass(frozen=True)
class StreamAConfig:
    """Configuration for Stream A synthetic fault-injection + clean negative generation."""

    single_defect_target: int = 18_000
    multi_2_target: int = 8_000
    multi_3_target: int = 4_000
    clean_standard_target: int = 7_000
    clean_hard_neg_target: int = 3_000
    mutations_per_seed: int = 14
    min_bbox_mae: float = 3.5
    shard_size: int = 1000
    seed: int = 101
    num_workers: int = 4
    split_lock_path: Path = DEFAULT_SPLIT_LOCK_PATH
    fingerprints_path: Path = DEFAULT_FINGERPRINTS_PATH

    @property
    def total_faulty_target(self) -> int:
        return self.single_defect_target + self.multi_2_target + self.multi_3_target

    @property
    def total_clean_target(self) -> int:
        return self.clean_standard_target + self.clean_hard_neg_target

    @property
    def total_target(self) -> int:
        return self.total_faulty_target + self.total_clean_target


@dataclass(frozen=True)
class _FaultJob:
    sub_bucket: str
    categories: tuple[str, ...]
    viewport: ViewportKind
    variant: int


def _sample_balanced_multi_combos(
    count: int,
    num_defects: int,
    viewport: ViewportKind,
    rng: random.Random,
) -> list[tuple[str, ...]]:
    """Sample orthogonal multi-defect combinations, weighting mobile touch_target cleanly."""
    if count <= 0:
        return []
    if viewport == "desktop":
        return sample_compatible_combinations(
            count=count,
            num_defects=num_defects,
            viewport="desktop",
            seed=rng.randint(0, 10_000_000),
        )

    # On mobile, ensure touch_target_under_44px gets ~32% participation in multi-defect combos
    eligible_groups: list[tuple[str, list[str]]] = []
    for grp, cats in ORTHOGONAL_GROUPS.items():
        valid = [c for c in cats if viewport in get_category_spec(c).viewports]
        if valid:
            eligible_groups.append((grp, valid))

    other_groups = [(g, cs) for g, cs in eligible_groups if g != "controls_fold"]
    out: list[tuple[str, ...]] = []
    for idx in range(count):
        if idx % 3 == 0:
            chosen_others = rng.sample(other_groups, k=num_defects - 1)
            combo = ("touch_target_under_44px",) + tuple(rng.choice(cs) for _, cs in chosen_others)
            out.append(combo)
        else:
            chosen = rng.sample(eligible_groups, k=num_defects)
            out.append(tuple(rng.choice(cs) for _, cs in chosen))
    return out


def _plan_fault_jobs(cfg: StreamAConfig) -> dict[ViewportKind, list[_FaultJob]]:
    """Create balanced single-, 2-, and 3-defect mutation plans partitioned by viewport."""
    rng = random.Random(cfg.seed)
    jobs: dict[ViewportKind, list[_FaultJob]] = {"desktop": [], "mobile": []}

    # 1. Single-defect balanced across all 14 classes
    if cfg.single_defect_target > 0:
        base_per_cat = cfg.single_defect_target // len(ALL_CATEGORIES)
        rem = cfg.single_defect_target % len(ALL_CATEGORIES)
        for cat_idx, cat in enumerate(ALL_CATEGORIES):
            n_cat = base_per_cat + (1 if cat_idx < rem else 0)
            spec = get_category_spec(cat)
            if spec.viewports == ("mobile",):
                for j in range(n_cat):
                    jobs["mobile"].append(_FaultJob("single_defect", (cat,), "mobile", j % 3))
            else:
                n_desk = int(round(n_cat * 0.60))
                n_mob = n_cat - n_desk
                for j in range(n_desk):
                    jobs["desktop"].append(_FaultJob("single_defect", (cat,), "desktop", j % 3))
                for j in range(n_mob):
                    jobs["mobile"].append(_FaultJob("single_defect", (cat,), "mobile", j % 3))

    # 2. Multi-defect (2-defect and 3-defect)
    for num_d, target, bucket in (
        (2, cfg.multi_2_target, "multi_2"),
        (3, cfg.multi_3_target, "multi_3"),
    ):
        if target <= 0:
            continue
        n_desk = int(round(target * 0.60))
        n_mob = target - n_desk
        for j, combo in enumerate(_sample_balanced_multi_combos(n_desk, num_d, "desktop", rng)):
            jobs["desktop"].append(_FaultJob(bucket, combo, "desktop", j % 3))
        for j, combo in enumerate(_sample_balanced_multi_combos(n_mob, num_d, "mobile", rng)):
            jobs["mobile"].append(_FaultJob(bucket, combo, "mobile", j % 3))

    rng.shuffle(jobs["desktop"])
    rng.shuffle(jobs["mobile"])
    return jobs


def _run_warm_seed_bundle(
    pool: BrowserPool,
    clean_seed: CleanSeed,
    viewport: ViewportKind,
    bundle_jobs: Sequence[_FaultJob],
    *,
    min_bbox_mae: float,
    case_prefix: str,
    start_seq: int,
    bench_phashes: Sequence[int] = (),
    phash_max_hamming: int = 8,
) -> tuple[list[dict[str, Any]], list[_FaultJob]]:
    """Run K fault mutations on ONE warm worker page caching clean pixels & DOM info once."""

    def _fn(page: Page) -> tuple[list[dict[str, Any]], list[_FaultJob]]:
        fast_load_html(page, clean_seed.html, timeout_ms=pool.timeout_ms)
        clean_snap = detect_defects(page, viewport=viewport)
        if len(clean_snap.defects) != 0:
            return [], list(bundle_jobs)

        clean_pil, clean_jpeg = capture_pil_and_jpeg(page, viewport=viewport, quality=pool.jpeg_quality)
        if bench_phashes and is_phash_too_close(compute_phash64(clean_jpeg), bench_phashes, phash_max_hamming):
            return [], list(bundle_jobs)
        clean_arr = np.asarray(clean_pil, dtype=np.float32)
        dom_info = inspect_clean_dom(page, viewport=viewport)

        produced: list[dict[str, Any]] = []
        failed: list[_FaultJob] = []

        for local_idx, job in enumerate(bundle_jobs):
            success_rec: dict[str, Any] | None = None
            # Try up to 2 variants if first variant fails verification on this seed
            for retry in range(2):
                mut_var = (job.variant + retry) % 3
                try:
                    spec = compose_mutations(
                        clean_html=clean_seed.html,
                        categories=job.categories,
                        viewport=viewport,
                        variant=mut_var,
                        dom_info=dom_info,
                    )
                except Exception:
                    continue

                try:
                    fast_load_html(page, spec.mutated_html, timeout_ms=pool.timeout_ms)
                    mut_snap = detect_defects(
                        page,
                        viewport=viewport,
                        extra_selectors=spec.target_selectors,
                    )
                except Exception:
                    continue

                if not mut_snap.defects or len(mut_snap.defects) > MAX_DEFECTS:
                    continue

                defects_by_cat: dict[str, list[DetectedDefect]] = defaultdict(list)
                for d in mut_snap.defects:
                    defects_by_cat[d.category].append(d)
                if any(c not in defects_by_cat for c in job.categories):
                    continue

                try:
                    mut_pil, model_jpeg = capture_pil_and_jpeg(
                        page, viewport=viewport, quality=pool.jpeg_quality
                    )
                except Exception:
                    continue

                mut_arr = np.asarray(mut_pil, dtype=np.float32)
                if mut_arr.shape != clean_arr.shape:
                    continue

                mae_ok = True
                for c in job.categories:
                    min_cat_mae = min(
                        fast_bbox_mae_arrays(clean_arr, mut_arr, d.bbox_1000)
                        for d in defects_by_cat[c]
                    )
                    if min_cat_mae <= min_bbox_mae:
                        mae_ok = False
                        break
                if not mae_ok:
                    continue

                scores = AuditScores(
                    visual_craft=_clamp_score(mut_snap.scores.get("visual_craft", 6.0)),
                    usability_a11y=_clamp_score(mut_snap.scores.get("usability_a11y", 5.5)),
                    anti_slop=_clamp_score(mut_snap.scores.get("anti_slop", 8.0)),
                )
                gt_out = _build_gt_output_from_defects(
                    defects=mut_snap.defects,
                    patches=spec.inverse_patches,
                    scores=scores,
                    patch_categories=spec.patch_categories,
                )
                if gt_out is None:
                    continue

                gt_patches = [d.css_patch for d in gt_out.defects]
                target_cats = sorted({d.category for d in gt_out.defects})
                ver = verify_css_patches_on_page(
                    page=page,
                    patches=gt_patches,
                    viewport=viewport,
                    before_snapshot=mut_snap,
                    target_categories=target_cats,
                )
                if not (ver.full_page_fixed and ver.anti_hack.passed and len(ver.new_regressions) == 0):
                    continue

                _, dom_json = extract_pruned_dom(
                    page, viewport_kind=viewport, max_bytes=MAX_DOM_BYTES, drop_flags=False
                )
                if len(dom_json.encode("utf-8")) > MAX_DOM_BYTES:
                    continue

                ph_int = compute_phash64(model_jpeg)
                if bench_phashes and is_phash_too_close(ph_int, bench_phashes, phash_max_hamming):
                    continue
                ph_hex = phash_hex(ph_int)
                case_id = f"{case_prefix}_{start_seq + local_idx:06d}"
                success_rec = {
                    "case_id": case_id,
                    "stream": "stream_a",
                    "sub_bucket": job.sub_bucket,
                    "family_id": clean_seed.family_id,
                    "viewport": viewport,
                    "html": spec.mutated_html,
                    "image_bytes": model_jpeg,
                    "dom_full_json": dom_json,
                    "gt_output_json": gt_out.model_dump_json(),
                    "verdict": gt_out.verdict,
                    "categories": target_cats,
                    "is_hard_negative": clean_seed.is_hard_negative,
                    "gt_scores_json": json.dumps(gt_out.scores.model_dump(), separators=(",", ":")),
                    "phash64_hex": ph_hex,
                    "roundtrip_verified": True,
                }
                break

            if success_rec is not None:
                produced.append(success_rec)
            else:
                failed.append(job)

        return produced, failed

    return pool.run(_fn, viewport=viewport)


def _run_clean_batch(
    pool: BrowserPool,
    seeds: Sequence[CleanSeed],
    viewport: ViewportKind,
    *,
    sub_bucket: str,
    case_prefix: str,
    start_seq: int,
    bench_phashes: Sequence[int] = (),
    phash_max_hamming: int = 8,
) -> list[dict[str, Any]]:
    """Render and live-verify a batch of clean zero-defect negatives on ONE warm worker page."""

    def _fn(page: Page) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for idx, s in enumerate(seeds):
            try:
                fast_load_html(page, s.html, timeout_ms=pool.timeout_ms)
                snap = detect_defects(page, viewport=viewport)
                if len(snap.defects) != 0:
                    continue
                _, model_jpeg = capture_pil_and_jpeg(
                    page, viewport=viewport, quality=pool.jpeg_quality
                )
                ph_int = compute_phash64(model_jpeg)
                if bench_phashes and is_phash_too_close(ph_int, bench_phashes, phash_max_hamming):
                    continue
                _, dom_json = extract_pruned_dom(
                    page, viewport_kind=viewport, max_bytes=MAX_DOM_BYTES, drop_flags=False
                )
            except Exception:
                continue

            if len(dom_json.encode("utf-8")) > MAX_DOM_BYTES:
                continue

            seq = start_seq + idx
            if s.is_hard_negative:
                vc = _clamp_score(9.0 + (seq % 7) * 0.1, 8.9, 9.7)
                ua = _clamp_score(9.1 + ((seq + 2) % 7) * 0.1, 9.0, 9.8)
                sl = _clamp_score(9.0 + ((seq + 4) % 7) * 0.1, 8.9, 9.7)
            else:
                vc = _clamp_score(8.7 + (seq % 9) * 0.1, 8.5, 9.6)
                ua = _clamp_score(8.9 + ((seq + 3) % 8) * 0.1, 8.7, 9.7)
                sl = _clamp_score(8.8 + ((seq + 5) % 8) * 0.1, 8.6, 9.6)

            gt_out = PixelCriticOutput(
                verdict="clean",
                scores=AuditScores(visual_craft=vc, usability_a11y=ua, anti_slop=sl),
                defects=[],
            )
            records.append(
                {
                    "case_id": f"{case_prefix}_{seq:06d}",
                    "stream": "stream_a",
                    "sub_bucket": sub_bucket,
                    "family_id": s.family_id,
                    "viewport": viewport,
                    "html": s.html,
                    "image_bytes": model_jpeg,
                    "dom_full_json": dom_json,
                    "gt_output_json": gt_out.model_dump_json(),
                    "verdict": "clean",
                    "categories": [],
                    "is_hard_negative": s.is_hard_negative,
                    "gt_scores_json": json.dumps(gt_out.scores.model_dump(), separators=(",", ":")),
                    "phash64_hex": phash_hex(ph_int),
                    "roundtrip_verified": True,
                }
            )
        return records

    return pool.run(_fn, viewport=viewport)


def run_stream_a(
    out_dir: str | Path,
    cfg: StreamAConfig | None = None,
    *,
    pool: BrowserPool | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Stream A generation, writing chunked Parquet shards with atomic resume."""
    config = cfg or StreamAConfig()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    state_path = out_path / "stream_a_state.json"

    if state_path.is_file():
        prev = json.loads(state_path.read_text(encoding="utf-8"))
        if prev.get("completed") and int(prev.get("total_written", 0)) >= config.total_target:
            if verbose:
                print(
                    f"[stream_a] Resuming: already completed ({prev['total_written']} records).",
                    flush=True,
                )
            return prev

    bench_ids = get_bench_family_ids(config.split_lock_path)
    phash_max_h, bench_phashes = load_bench_phashes(config.fingerprints_path)
    writer = RawShardWriter(out_path, prefix="stream_a", shard_size=config.shard_size)

    # Track counts already on disk if resuming a partial run
    existing_buckets: Counter[str] = Counter()
    existing_cats: Counter[str] = Counter()
    for p in writer.shard_paths:
        tbl = pq.read_table(p, columns=["sub_bucket", "categories"])
        for sb, cats in zip(tbl["sub_bucket"].to_pylist(), tbl["categories"].to_pylist()):
            existing_buckets[str(sb)] += 1
            for c in cats or ():
                existing_cats[str(c)] += 1

    t0 = time.perf_counter()
    owns_pool = pool is None
    active_pool = pool if pool is not None else BrowserPool(num_workers=config.num_workers, timeout_ms=6000)

    try:
        # -------------------------------------------------------------------
        # Part 1: Faulty Single & Multi-Defect Verified Samples
        # -------------------------------------------------------------------
        rem_single = max(0, config.single_defect_target - existing_buckets["single_defect"])
        rem_m2 = max(0, config.multi_2_target - existing_buckets["multi_2"])
        rem_m3 = max(0, config.multi_3_target - existing_buckets["multi_3"])
        rem_fault_cfg = StreamAConfig(
            single_defect_target=rem_single,
            multi_2_target=rem_m2,
            multi_3_target=rem_m3,
            clean_standard_target=0,
            clean_hard_neg_target=0,
            mutations_per_seed=config.mutations_per_seed,
            min_bbox_mae=config.min_bbox_mae,
            shard_size=config.shard_size,
            seed=config.seed + writer.total_written,
            num_workers=config.num_workers,
            split_lock_path=config.split_lock_path,
        )
        pending_jobs = _plan_fault_jobs(rem_fault_cfg)
        seq_cursor = writer.total_written + 1
        seed_offset = 0
        max_rounds = 6

        for round_idx in range(max_rounds):
            total_left = len(pending_jobs["desktop"]) + len(pending_jobs["mobile"])
            if total_left == 0:
                break

            bundles: list[tuple[CleanSeed, ViewportKind, list[_FaultJob], int]] = []
            k = max(1, config.mutations_per_seed)
            for vp in ("desktop", "mobile"):
                vp_jobs = pending_jobs[vp]
                if not vp_jobs:
                    continue
                n_bundles = (len(vp_jobs) + k - 1) // k
                # Draw fresh clean seeds (15% hard neg + 85% standard so faulty bugs cover all palettes!)
                batch_seeds = generate_clean_seed_batch(
                    count=n_bundles,
                    hard_negative_ratio=0.15,
                    offset=seed_offset,
                    split_lock_path=config.split_lock_path,
                )
                seed_offset += n_bundles
                for b_idx in range(n_bundles):
                    cs = batch_seeds[b_idx]
                    assert_train_only_family(cs.family_id, bench_ids)
                    chunk = vp_jobs[b_idx * k : (b_idx + 1) * k]
                    bundles.append((cs, vp, chunk, seq_cursor))
                    seq_cursor += len(chunk)

            next_pending: dict[ViewportKind, list[_FaultJob]] = {"desktop": [], "mobile": []}
            # Process in bounded waves of 4 * num_workers futures to keep peak RAM tiny
            wave_size = max(4, config.num_workers * 4)
            with ThreadPoolExecutor(max_workers=config.num_workers) as ex:
                for w_start in range(0, len(bundles), wave_size):
                    wave = bundles[w_start : w_start + wave_size]
                    futs = {
                        ex.submit(
                            _run_warm_seed_bundle,
                            active_pool,
                            cs,
                            vp,
                            chunk,
                            min_bbox_mae=config.min_bbox_mae,
                            case_prefix=f"sa_f_r{round_idx}",
                            start_seq=s_seq,
                            bench_phashes=bench_phashes,
                            phash_max_hamming=phash_max_h,
                        ): vp
                        for cs, vp, chunk, s_seq in wave
                    }
                    for fut in as_completed(futs):
                        vp = futs[fut]
                        produced, failed = fut.result()
                        for rec in produced:
                            existing_buckets[rec["sub_bucket"]] += 1
                            for c in rec["categories"]:
                                existing_cats[c] += 1
                        writer.add_many(produced)
                        next_pending[vp].extend(failed)

                    if verbose:
                        elapsed = max(0.01, time.perf_counter() - t0)
                        written_now = writer.total_written + len(writer._buf)
                        rate = written_now / elapsed
                        print(
                            f"[stream_a][fault r{round_idx}] {written_now}/{config.total_target} "
                            f"({rate:.1f} rec/s, failed_retry={len(next_pending['desktop']) + len(next_pending['mobile'])})",
                            flush=True,
                        )

            pending_jobs = next_pending

        # -------------------------------------------------------------------
        # Part 2: Clean Zero-Defect Negatives (Standard + Hard Negatives)
        # -------------------------------------------------------------------
        for is_hard, target, bucket, desk_frac, seed_base_offset in (
            (False, config.clean_standard_target, "clean_standard", 0.60, 100_000),
            (True, config.clean_hard_neg_target, "clean_hard_neg", 0.55, 200_000),
        ):
            rem = max(0, target - existing_buckets[bucket])
            if rem == 0:
                continue
            local_offset = seed_base_offset + existing_buckets[bucket] * 2
            batch_sz = 20

            for attempt in range(4):
                if rem <= 0:
                    break
                # Generate slightly more (1.05x) to absorb any rare clean failure on first pass
                gen_n = rem if attempt == 0 else int(rem * 1.15) + 4
                n_desk = int(round(gen_n * desk_frac))
                n_mob = gen_n - n_desk

                clean_seeds = generate_clean_seed_batch(
                    count=gen_n,
                    hard_negative_only=is_hard,
                    standard_only=not is_hard,
                    offset=local_offset,
                    split_lock_path=config.split_lock_path,
                )
                local_offset += gen_n
                for cs in clean_seeds:
                    assert_train_only_family(cs.family_id, bench_ids)

                work_items: list[tuple[list[CleanSeed], ViewportKind, int]] = []
                desk_seeds = clean_seeds[:n_desk]
                mob_seeds = clean_seeds[n_desk:]
                for i in range(0, len(desk_seeds), batch_sz):
                    chunk = desk_seeds[i : i + batch_sz]
                    work_items.append((chunk, "desktop", seq_cursor))
                    seq_cursor += len(chunk)
                for i in range(0, len(mob_seeds), batch_sz):
                    chunk = mob_seeds[i : i + batch_sz]
                    work_items.append((chunk, "mobile", seq_cursor))
                    seq_cursor += len(chunk)

                wave_size = max(4, config.num_workers * 4)
                with ThreadPoolExecutor(max_workers=config.num_workers) as ex:
                    for w_start in range(0, len(work_items), wave_size):
                        if rem <= 0:
                            break
                        wave = work_items[w_start : w_start + wave_size]
                        futs = [
                            ex.submit(
                                _run_clean_batch,
                                active_pool,
                                chunk,
                                vp,
                                sub_bucket=bucket,
                                case_prefix=f"sa_c_{'hn' if is_hard else 'st'}",
                                start_seq=s_seq,
                                bench_phashes=bench_phashes,
                                phash_max_hamming=phash_max_h,
                            )
                            for chunk, vp, s_seq in wave
                        ]
                        for fut in as_completed(futs):
                            recs = fut.result()
                            if rem <= 0:
                                continue
                            keep = recs[:rem]
                            writer.add_many(keep)
                            existing_buckets[bucket] += len(keep)
                            rem -= len(keep)

                        if verbose:
                            elapsed = max(0.01, time.perf_counter() - t0)
                            written_now = writer.total_written + len(writer._buf)
                            print(
                                f"[stream_a][{bucket}] {written_now}/{config.total_target} "
                                f"({written_now / elapsed:.1f} rec/s, rem={rem})",
                                flush=True,
                            )

        writer.flush()
    finally:
        if owns_pool:
            active_pool.close()

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "stream": "stream_a",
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
    parser = argparse.ArgumentParser(description="PixelCritic Stream A Controlled Fault-Injection Factory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for raw Stream A Parquet shards")
    parser.add_argument("--single", type=int, default=18_000, help="Single-defect target count")
    parser.add_argument("--multi2", type=int, default=8_000, help="2-defect target count")
    parser.add_argument("--multi3", type=int, default=4_000, help="3-defect target count")
    parser.add_argument("--clean-std", type=int, default=7_000, help="Standard clean negative target count")
    parser.add_argument("--clean-hard", type=int, default=3_000, help="Hard clean negative target count")
    parser.add_argument("--workers", type=int, default=4, help="Playwright worker count")
    parser.add_argument("--shard-size", type=int, default=1000, help="Records per Parquet shard")
    parser.add_argument("--seed", type=int, default=101, help="Deterministic RNG seed")
    args = parser.parse_args(argv)

    cfg = StreamAConfig(
        single_defect_target=args.single,
        multi_2_target=args.multi2,
        multi_3_target=args.multi3,
        clean_standard_target=args.clean_std,
        clean_hard_neg_target=args.clean_hard,
        num_workers=args.workers,
        shard_size=args.shard_size,
        seed=args.seed,
    )
    summary = run_stream_a(args.out_dir, cfg=cfg, verbose=True)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "RAW_RECORD_SCHEMA",
    "RawShardWriter",
    "StreamAConfig",
    "capture_pil_and_jpeg",
    "fast_bbox_mae_arrays",
    "fast_load_html",
    "pil_to_model_jpeg",
    "run_stream_a",
]
