# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Stream C calibrated craft & anti-slop twins generator (8,000 target samples).

Produces matched high-craft clean anchors (8.8..9.6) and controlled single-, dual-,
and triple-slop degraded twins spanning all 4 Group-B craft/anti-slop classes across
the calibrated 3.2..7.4 score spectrum:
  - ``ai_slop_card_or_badge_confetti``
  - ``typography_hierarchy_collapse``
  - ``cramped_spacing_or_dead_void``
  - ``material_or_palette_clash``

Every degraded twin is 100% live Playwright round-trip verified (``full_page_fixed=True``,
per-category ``bbox_mae > 3.5``, ``anti_hack.passed=True``, ``0`` regressions, pruned DOM
``<= 2,048`` UTF-8 bytes).
"""

from __future__ import annotations

import argparse
import itertools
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
import pyarrow.parquet as pq
from playwright.sync_api import Page

from pixelcritic.bench.build_bench import _build_gt_output_from_defects, _clamp_score
from pixelcritic.data_factory.dedup_pack import compute_phash64, phash_hex
from pixelcritic.data_factory.mutators import compose_mutations, inspect_clean_dom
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
from pixelcritic.data_factory.stream_a_synth import (
    RawShardWriter,
    capture_pil_and_jpeg,
    fast_bbox_mae_arrays,
    fast_load_html,
)
from pixelcritic.dom_pruner import MAX_DOM_BYTES, extract_pruned_dom
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import DetectedDefect, detect_defects
from pixelcritic.oracle.verifier import verify_css_patches_on_page
from pixelcritic.schema import MAX_DEFECTS, AuditScores, PixelCriticOutput, ViewportKind
from pixelcritic.taxonomy import CRAFT_CATEGORIES

_SINGLE_SLOP_COMBOS: tuple[tuple[str, ...], ...] = tuple((c,) for c in CRAFT_CATEGORIES)
_DUAL_SLOP_COMBOS: tuple[tuple[str, ...], ...] = tuple(itertools.combinations(CRAFT_CATEGORIES, 2))
_TRIPLE_SLOP_COMBOS: tuple[tuple[str, ...], ...] = tuple(itertools.combinations(CRAFT_CATEGORIES, 3))


@dataclass(frozen=True)
class StreamCConfig:
    """Configuration for Stream C calibrated craft & anti-slop twin generation."""

    clean_anchor_target: int = 3_000
    single_slop_target: int = 2_200
    dual_slop_target: int = 1_600
    triple_slop_target: int = 1_200
    min_bbox_mae: float = 3.5
    shard_size: int = 1000
    seed: int = 303
    num_workers: int = 4
    split_lock_path: Path = DEFAULT_SPLIT_LOCK_PATH
    fingerprints_path: Path = DEFAULT_FINGERPRINTS_PATH

    @property
    def total_slop_target(self) -> int:
        return self.single_slop_target + self.dual_slop_target + self.triple_slop_target

    @property
    def total_target(self) -> int:
        return self.clean_anchor_target + self.total_slop_target


@dataclass(frozen=True)
class _SlopJob:
    sub_bucket: str
    categories: tuple[str, ...]
    viewport: ViewportKind
    variant: int
    target_scores: AuditScores


def _calibrated_slop_scores(tier: int, seq: int, categories: Sequence[str]) -> AuditScores:
    """Generate smooth, realistic calibrated scores matching tier (1, 2, or 3 craft faults)."""
    cats = set(categories)
    if tier == 1:
        # Composite taste smoothly spans [6.0, 7.4]
        base = 6.0 + (seq % 15) * 0.1
        slop_bias = -0.5 if ("ai_slop_card_or_badge_confetti" in cats or "material_or_palette_clash" in cats) else 0.2
        craft = _clamp_score(base - slop_bias * 0.5, 5.8, 7.6)
        anti = _clamp_score(base + slop_bias * 0.5, 5.6, 7.6)
        a11y = _clamp_score(base + 0.9, 6.8, 8.6)
    elif tier == 2:
        # Composite taste smoothly spans [4.6, 5.9]
        base = 4.6 + (seq % 14) * 0.1
        slop_bias = -0.4 if "ai_slop_card_or_badge_confetti" in cats else 0.1
        craft = _clamp_score(base - slop_bias * 0.4, 4.3, 6.2)
        anti = _clamp_score(base + slop_bias * 0.4, 4.2, 6.1)
        a11y = _clamp_score(base + 1.1, 5.6, 7.4)
    else:
        # Severe 3-slop: composite taste smoothly spans [3.2, 4.5]
        base = 3.2 + (seq % 14) * 0.1
        craft = _clamp_score(base + 0.1, 3.0, 4.7)
        anti = _clamp_score(base - 0.1, 3.0, 4.6)
        a11y = _clamp_score(base + 1.2, 4.4, 6.2)
    return AuditScores(visual_craft=craft, usability_a11y=a11y, anti_slop=anti)


def _plan_slop_jobs(cfg: StreamCConfig) -> dict[ViewportKind, list[_SlopJob]]:
    rng = random.Random(cfg.seed)
    jobs: dict[ViewportKind, list[_SlopJob]] = {"desktop": [], "mobile": []}
    seq = 0

    for tier, target, combos, bucket in (
        (1, cfg.single_slop_target, _SINGLE_SLOP_COMBOS, "taste_slop_1"),
        (2, cfg.dual_slop_target, _DUAL_SLOP_COMBOS, "taste_slop_2"),
        (3, cfg.triple_slop_target, _TRIPLE_SLOP_COMBOS, "taste_slop_3"),
    ):
        for i in range(target):
            combo = combos[i % len(combos)]
            vp: ViewportKind = "desktop" if (i % 5) < 3 else "mobile"
            scores = _calibrated_slop_scores(tier, seq, combo)
            jobs[vp].append(_SlopJob(bucket, combo, vp, i % 3, scores))
            seq += 1

    rng.shuffle(jobs["desktop"])
    rng.shuffle(jobs["mobile"])
    return jobs


def _run_taste_seed_bundle(
    pool: BrowserPool,
    clean_seed: CleanSeed,
    viewport: ViewportKind,
    *,
    emit_clean_anchor: bool,
    slop_jobs: Sequence[_SlopJob],
    min_bbox_mae: float,
    start_seq: int,
    bench_phashes: Sequence[int] = (),
    phash_max_hamming: int = 8,
) -> tuple[list[dict[str, Any]], list[_SlopJob], bool]:
    """Load ONE clean seed on a warm worker, emit optional clean anchor + K calibrated slop twins."""

    def _fn(page: Page) -> tuple[list[dict[str, Any]], list[_SlopJob], bool]:
        fast_load_html(page, clean_seed.html, timeout_ms=pool.timeout_ms)
        clean_snap = detect_defects(page, viewport=viewport)
        if len(clean_snap.defects) != 0:
            return [], list(slop_jobs), False

        clean_pil, clean_jpeg = capture_pil_and_jpeg(
            page, viewport=viewport, quality=pool.jpeg_quality
        )
        clean_ph = compute_phash64(clean_jpeg)
        if bench_phashes and is_phash_too_close(clean_ph, bench_phashes, phash_max_hamming):
            return [], list(slop_jobs), False
        clean_arr = np.asarray(clean_pil, dtype=np.float32)
        dom_info = inspect_clean_dom(page, viewport=viewport)

        produced: list[dict[str, Any]] = []
        anchor_emitted = False

        if emit_clean_anchor:
            _, clean_dom_json = extract_pruned_dom(
                page, viewport_kind=viewport, max_bytes=MAX_DOM_BYTES, drop_flags=False
            )
            if len(clean_dom_json.encode("utf-8")) <= MAX_DOM_BYTES:
                # Smooth high-craft anchor scores across [8.8, 9.6]
                step = (start_seq % 9) * 0.1
                vc = _clamp_score(8.8 + step, 8.8, 9.6)
                ua = _clamp_score(8.9 + ((start_seq + 2) % 8) * 0.1, 8.9, 9.7)
                sl = _clamp_score(8.8 + ((start_seq + 4) % 9) * 0.1, 8.8, 9.6)
                anchor_gt = PixelCriticOutput(
                    verdict="clean",
                    scores=AuditScores(visual_craft=vc, usability_a11y=ua, anti_slop=sl),
                    defects=[],
                )
                produced.append(
                    {
                        "case_id": f"sc_anc_{start_seq:06d}",
                        "stream": "stream_c",
                        "sub_bucket": "taste_clean_anchor",
                        "family_id": clean_seed.family_id,
                        "viewport": viewport,
                        "html": clean_seed.html,
                        "image_bytes": clean_jpeg,
                        "dom_full_json": clean_dom_json,
                        "gt_output_json": anchor_gt.model_dump_json(),
                        "verdict": "clean",
                        "categories": [],
                        "is_hard_negative": clean_seed.is_hard_negative,
                        "gt_scores_json": json.dumps(anchor_gt.scores.model_dump(), separators=(",", ":")),
                        "phash64_hex": phash_hex(clean_ph),
                        "roundtrip_verified": True,
                    }
                )
                anchor_emitted = True

        failed: list[_SlopJob] = []
        for idx, job in enumerate(slop_jobs):
            rec: dict[str, Any] | None = None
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
                # Ensure all target craft categories fired (and no unexpected non-craft bugs crept in)
                if any(c not in defects_by_cat for c in job.categories):
                    continue
                if not set(defects_by_cat.keys()).issubset(set(CRAFT_CATEGORIES)):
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

                gt_out = _build_gt_output_from_defects(
                    defects=mut_snap.defects,
                    patches=spec.inverse_patches,
                    scores=job.target_scores,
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

                rec = {
                    "case_id": f"sc_slp_{start_seq + idx + 1:06d}",
                    "stream": "stream_c",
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
                    "phash64_hex": phash_hex(ph_int),
                    "roundtrip_verified": True,
                }
                break

            if rec is not None:
                produced.append(rec)
            else:
                failed.append(job)

        return produced, failed, anchor_emitted

    return pool.run(_fn, viewport=viewport)


def run_stream_c(
    out_dir: str | Path,
    cfg: StreamCConfig | None = None,
    *,
    pool: BrowserPool | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Stream C calibrated craft & anti-slop twin generation with Parquet resume."""
    config = cfg or StreamCConfig()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    state_path = out_path / "stream_c_state.json"

    if state_path.is_file():
        prev = json.loads(state_path.read_text(encoding="utf-8"))
        if prev.get("completed") and int(prev.get("total_written", 0)) >= config.total_target:
            if verbose:
                print(
                    f"[stream_c] Resuming: already completed ({prev['total_written']} records).",
                    flush=True,
                )
            return prev

    bench_ids = get_bench_family_ids(config.split_lock_path)
    phash_max_h, bench_phashes = load_bench_phashes(config.fingerprints_path)
    writer = RawShardWriter(out_path, prefix="stream_c", shard_size=config.shard_size)

    existing_buckets: Counter[str] = Counter()
    existing_cats: Counter[str] = Counter()
    for p in writer.shard_paths:
        tbl = pq.read_table(p, columns=["sub_bucket", "categories"])
        for sb, cats in zip(tbl["sub_bucket"].to_pylist(), tbl["categories"].to_pylist()):
            existing_buckets[str(sb)] += 1
            for c in cats or ():
                existing_cats[str(c)] += 1

    rem_anchors = max(0, config.clean_anchor_target - existing_buckets["taste_clean_anchor"])
    rem_s1 = max(0, config.single_slop_target - existing_buckets["taste_slop_1"])
    rem_s2 = max(0, config.dual_slop_target - existing_buckets["taste_slop_2"])
    rem_s3 = max(0, config.triple_slop_target - existing_buckets["taste_slop_3"])

    rem_cfg = StreamCConfig(
        clean_anchor_target=rem_anchors,
        single_slop_target=rem_s1,
        dual_slop_target=rem_s2,
        triple_slop_target=rem_s3,
        min_bbox_mae=config.min_bbox_mae,
        shard_size=config.shard_size,
        seed=config.seed + writer.total_written,
        num_workers=config.num_workers,
        split_lock_path=config.split_lock_path,
    )
    pending_jobs = _plan_slop_jobs(rem_cfg)
    seq_cursor = writer.total_written + 1
    seed_offset = 400_000 + writer.total_written
    t0 = time.perf_counter()

    owns_pool = pool is None
    active_pool = pool if pool is not None else BrowserPool(num_workers=config.num_workers, timeout_ms=6000)

    try:
        # Pair anchors + slop twins efficiently on warm seeds (1 anchor + 2 slop twins per seed!)
        for round_idx in range(6):
            total_slop_left = len(pending_jobs["desktop"]) + len(pending_jobs["mobile"])
            if total_slop_left == 0 and rem_anchors <= 0:
                break

            bundles: list[tuple[CleanSeed, ViewportKind, bool, list[_SlopJob], int]] = []
            # Decide desktop vs mobile split for remaining anchors
            desk_anc = int(round(rem_anchors * 0.60))
            mob_anc = rem_anchors - desk_anc
            anc_budget: dict[ViewportKind, int] = {"desktop": desk_anc, "mobile": mob_anc}

            for vp in ("desktop", "mobile"):
                vp_jobs = pending_jobs[vp]
                vp_anc = anc_budget[vp]
                # Aim for ~2 slop twins per warm seed (or 1 anchor + 0..2 slop twins)
                n_slop_bundles = (len(vp_jobs) + 1) // 2 if vp_jobs else 0
                n_bundles = max(n_slop_bundles, vp_anc)
                if n_bundles == 0:
                    continue

                # Use 25% hard-negative ratio so Stream C anchors also cover bold/dark craft!
                batch_seeds = generate_clean_seed_batch(
                    count=n_bundles,
                    hard_negative_ratio=0.25,
                    offset=seed_offset,
                    split_lock_path=config.split_lock_path,
                )
                seed_offset += n_bundles

                job_pos = 0
                for b_idx in range(n_bundles):
                    cs = batch_seeds[b_idx]
                    assert_train_only_family(cs.family_id, bench_ids)
                    want_anc = b_idx < vp_anc
                    # Distribute slop jobs evenly across bundles
                    rem_bundles_vp = n_bundles - b_idx
                    rem_jobs_vp = len(vp_jobs) - job_pos
                    take = (rem_jobs_vp + rem_bundles_vp - 1) // rem_bundles_vp if rem_jobs_vp > 0 else 0
                    chunk = vp_jobs[job_pos : job_pos + take]
                    job_pos += take
                    bundles.append((cs, vp, want_anc, chunk, seq_cursor))
                    seq_cursor += len(chunk) + 1

            next_pending: dict[ViewportKind, list[_SlopJob]] = {"desktop": [], "mobile": []}
            wave_size = max(4, config.num_workers * 4)
            with ThreadPoolExecutor(max_workers=config.num_workers) as ex:
                for w_start in range(0, len(bundles), wave_size):
                    wave = bundles[w_start : w_start + wave_size]
                    futs = {
                        ex.submit(
                            _run_taste_seed_bundle,
                            active_pool,
                            cs,
                            vp,
                            emit_clean_anchor=want_anc,
                            slop_jobs=chunk,
                            min_bbox_mae=config.min_bbox_mae,
                            start_seq=s_seq,
                            bench_phashes=bench_phashes,
                            phash_max_hamming=phash_max_h,
                        ): vp
                        for cs, vp, want_anc, chunk, s_seq in wave
                    }
                    for fut in as_completed(futs):
                        vp = futs[fut]
                        produced, failed, anchor_ok = fut.result()
                        if anchor_ok and rem_anchors > 0:
                            rem_anchors -= 1
                        for rec in produced:
                            existing_buckets[rec["sub_bucket"]] += 1
                            for c in rec["categories"]:
                                existing_cats[c] += 1
                        writer.add_many(produced)
                        next_pending[vp].extend(failed)

                    if verbose:
                        elapsed = max(0.01, time.perf_counter() - t0)
                        written_now = writer.total_written + len(writer._buf)
                        print(
                            f"[stream_c][r{round_idx}] {written_now}/{config.total_target} "
                            f"({written_now / elapsed:.1f} rec/s, rem_anc={rem_anchors}, "
                            f"failed_retry={len(next_pending['desktop']) + len(next_pending['mobile'])})",
                            flush=True,
                        )

            pending_jobs = next_pending

        writer.flush()
    finally:
        if owns_pool:
            active_pool.close()

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "stream": "stream_c",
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
    parser = argparse.ArgumentParser(description="PixelCritic Stream C Calibrated Craft & Anti-Slop Twins")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for raw Stream C Parquet shards")
    parser.add_argument("--anchors", type=int, default=3_000, help="Clean craft anchor count")
    parser.add_argument("--slop1", type=int, default=2_200, help="Single-slop twin count")
    parser.add_argument("--slop2", type=int, default=1_600, help="Dual-slop twin count")
    parser.add_argument("--slop3", type=int, default=1_200, help="Triple-slop twin count")
    parser.add_argument("--workers", type=int, default=4, help="Playwright worker count")
    parser.add_argument("--shard-size", type=int, default=1000, help="Records per Parquet shard")
    parser.add_argument("--seed", type=int, default=303, help="Deterministic RNG seed")
    args = parser.parse_args(argv)

    cfg = StreamCConfig(
        clean_anchor_target=args.anchors,
        single_slop_target=args.slop1,
        dual_slop_target=args.slop2,
        triple_slop_target=args.slop3,
        num_workers=args.workers,
        shard_size=args.shard_size,
        seed=args.seed,
    )
    summary = run_stream_c(args.out_dir, cfg=cfg, verbose=True)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "StreamCConfig",
    "run_stream_c",
]
