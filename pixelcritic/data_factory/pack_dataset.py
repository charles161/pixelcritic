# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""End-to-end Phase 2 orchestrator: 3-stream generation, contamination firewall,
conditioning, deduplication, ~500 MB Parquet SFT sharding, and 8K GRPO RLVR pool.

Enforces all Phase 2 Hard Gates:
  - >= 50,000 deduplicated verified SFT samples
  - >= 2,000 samples per every one of the 14 canonical defect categories
  - 20.0% - 25.0% clean zero-defect negatives (>= 10,000 incl. >= 2,500 hard negatives)
  - 100% live Playwright round-trip verified faulty samples
  - 0 contamination hits vs locked PixelCritic-Bench v1.0 fingerprints
  - max(dom_bytes) <= 2,048 UTF-8 bytes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pixelcritic.data_factory.dedup_pack import (
    ContaminationCheckResult,
    ContaminationFirewall,
    compute_minhash,
    extract_dom_tag_trigrams,
    hamming_distance,
)
from pixelcritic.data_factory.seed_diversifier import (
    DEFAULT_FINGERPRINTS_PATH,
    DEFAULT_SPLIT_LOCK_PATH,
    build_grounded_think,
)
from pixelcritic.data_factory.stream_a_synth import StreamAConfig, run_stream_a
from pixelcritic.data_factory.stream_b_mine import StreamBConfig, run_stream_b
from pixelcritic.data_factory.stream_c_taste import StreamCConfig, run_stream_c
from pixelcritic.dom_pruner import MAX_DOM_BYTES, prune_dom_payload, serialize_dom_context
from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.schema import PixelCriticOutput, parse_model_output
from pixelcritic.taxonomy import ALL_CATEGORIES

SFT_PARQUET_SCHEMA = pa.schema(
    [
        ("case_id", pa.string()),
        ("stream", pa.string()),
        ("family_id", pa.string()),
        ("viewport", pa.string()),
        ("mode", pa.string()),
        ("dom_mode", pa.string()),
        ("image_bytes", pa.binary()),
        ("dom_json", pa.string()),
        ("assistant_text", pa.string()),
        ("verdict", pa.string()),
        ("categories", pa.list_(pa.string())),
        ("is_hard_negative", pa.bool_()),
        ("gt_scores_json", pa.string()),
        ("phash64_hex", pa.string()),
        ("roundtrip_verified", pa.bool_()),
    ]
)

GRPO_PARQUET_SCHEMA = pa.schema(
    list(SFT_PARQUET_SCHEMA)
    + [
        ("html", pa.string()),
        ("gt_output_json", pa.string()),
        ("grpo_bucket", pa.string()),
    ]
)

_STYLE_SCRIPT_STRIP_RE = re.compile(
    r"<(?:style|script|noscript|template)\b[^>]*>.*?</(?:style|script|noscript|template)>",
    re.IGNORECASE | re.DOTALL,
)
_TAG_NAME_RE = re.compile(r"<\s*([a-zA-Z][a-zA-Z0-9:-]*)\b")


def _fast_dom_skeleton_key(html: str) -> str:
    """Fast deterministic key over HTML tag sequence for caching exact MinHash signatures."""
    stripped = _STYLE_SCRIPT_STRIP_RE.sub("", html)
    tags = ",".join(m.group(1).lower() for m in _TAG_NAME_RE.finditer(stripped))
    return hashlib.blake2b(tags.encode("ascii", errors="ignore"), digest_size=16).hexdigest()


class FastContaminationChecker:
    """Vectorized exact wrapper around ``ContaminationFirewall`` for 50K+ packing."""

    def __init__(self, firewall: ContaminationFirewall) -> None:
        self.firewall = firewall
        self.family_ids = set(firewall.family_ids)
        self.phash_max_hamming = int(firewall.phash_max_hamming)
        self.dom_max_jaccard = float(firewall.dom_max_jaccard)
        self.num_perm = int(firewall.num_perm)
        self.phashes = list(firewall.phashes)
        self._has_exact_trigrams = any(t is not None for t in firewall.dom_trigrams)
        if firewall.dom_minhashes and not self._has_exact_trigrams:
            self._bench_mh_matrix: np.ndarray | None = np.asarray(
                firewall.dom_minhashes, dtype=np.uint64
            )
        else:
            self._bench_mh_matrix = None
        # Cache max DOM Jaccard by tag-skeleton hash so identical DOM skeletons evaluate in O(1)
        self._dom_cache: dict[str, float] = {}

    def check(self, family_id: str, phash64: int, html: str) -> ContaminationCheckResult:
        """Exact contamination decision matching ``ContaminationFirewall.check_candidate``."""
        if self._has_exact_trigrams or self._bench_mh_matrix is None:
            return self.firewall.check_candidate(family_id, phash64, html)

        reasons: list[str] = []
        matched_family: str | None = None
        if family_id in self.family_ids:
            reasons.append("family_id_match")
            matched_family = family_id

        min_hamming: int | None = None
        if self.phashes:
            min_hamming = min(hamming_distance(phash64, bh) for bh in self.phashes)
            if min_hamming <= self.phash_max_hamming:
                reasons.append("phash_too_close")

        skel_key = _fast_dom_skeleton_key(html)
        max_j = self._dom_cache.get(skel_key)
        if max_j is None:
            trigrams = extract_dom_tag_trigrams(html)
            if not trigrams:
                max_j = 0.0
            else:
                cand_mh = np.asarray(
                    compute_minhash(trigrams, num_perm=self.num_perm), dtype=np.uint64
                )
                sims = np.mean(self._bench_mh_matrix == cand_mh[None, :], axis=1)
                max_j = float(np.max(sims)) if sims.size > 0 else 0.0
            if len(self._dom_cache) < 250_000:
                self._dom_cache[skel_key] = max_j

        if max_j >= self.dom_max_jaccard:
            reasons.append("dom_jaccard_too_high")

        # Cross-check borderline cases directly with canonical firewall.check_candidate
        if (
            not reasons
            and (
                (min_hamming is not None and min_hamming <= self.phash_max_hamming + 1)
                or max_j >= self.dom_max_jaccard - 0.02
            )
        ):
            return self.firewall.check_candidate(family_id, phash64, html)

        return ContaminationCheckResult(
            contaminated=bool(reasons),
            reasons=tuple(reasons),
            matched_family_id=matched_family,
            min_phash_hamming=min_hamming,
            max_dom_jaccard=round(max_j, 6),
        )


def _assign_conditioning(idx: int) -> tuple[str, str]:
    """Deterministically assign (mode, dom_mode) matching 60/40 FAST/GROUNDED and 50/15/35 DOM."""
    # Exact orthogonal 100-cycle: 60% FAST / 40% GROUNDED across EVERY dom_mode bucket!
    mode = "FAST" if ((idx + (idx // 20)) % 5) < 3 else "GROUNDED"
    slot = (idx * 7) % 20
    if slot < 10:
        dom_mode = "drop_flags"
    elif slot < 13:
        dom_mode = "vision_only"
    else:
        dom_mode = "full"
    return mode, dom_mode


def _condition_record(
    *,
    viewport: str,
    dom_full_json: str,
    gt_output_json: str,
    is_hard_negative: bool,
    mode: str,
    dom_mode: str,
) -> tuple[str | None, str, int]:
    """Apply DOM dropout & FAST/GROUNDED formatting, returning (dom_json, assistant_text, dom_bytes)."""
    raw_dom = json.loads(dom_full_json)
    if dom_mode == "vision_only":
        final_dom_dict: dict[str, Any] | None = None
        final_dom_json: str | None = None
        dom_bytes = 0
    elif dom_mode == "drop_flags":
        final_dom_dict = prune_dom_payload(raw_dom, max_bytes=MAX_DOM_BYTES, drop_flags=True)
        final_dom_json = serialize_dom_context(final_dom_dict)
        dom_bytes = len(final_dom_json.encode("utf-8"))
    else:
        final_dom_dict = prune_dom_payload(raw_dom, max_bytes=MAX_DOM_BYTES, drop_flags=False)
        final_dom_json = serialize_dom_context(final_dom_dict)
        dom_bytes = len(final_dom_json.encode("utf-8"))

    if dom_bytes > MAX_DOM_BYTES:
        raise ValueError(f"Conditioned DOM exceeded {MAX_DOM_BYTES} bytes ({dom_bytes})")

    gt_output = PixelCriticOutput.model_validate_json(gt_output_json)
    canonical_json = gt_output.model_dump_json()

    if mode == "FAST":
        assistant_text = canonical_json
    else:
        think = build_grounded_think(
            viewport=viewport,  # type: ignore[arg-type]
            defects=gt_output.defects,
            scores=gt_output.scores,
            dom_dict=final_dom_dict,
            is_hard_negative=is_hard_negative,
        )
        assistant_text = f"<think>{think}</think>\n{canonical_json}"

    parsed = parse_model_output(assistant_text, mode=mode)  # type: ignore[arg-type]
    if not parsed.ok or parsed.think_leaked or parsed.think_over_budget:
        raise ValueError(
            f"Conditioned assistant_text failed strict parse check: "
            f"ok={parsed.ok}, leaked={parsed.think_leaked}, over={parsed.think_over_budget}, err={parsed.error}"
        )

    return final_dom_json, assistant_text, dom_bytes


@dataclass
class _RowMeta:
    shard_idx: int
    row_idx: int
    stream: str
    sub_bucket: str
    family_id: str
    viewport: str
    verdict: str
    categories: tuple[str, ...]
    is_hard_negative: bool
    image_bytes_len: int
    mode: str = "FAST"
    dom_mode: str = "full"
    sft_shard_id: int = 0
    grpo_bucket: str | None = None


@dataclass(frozen=True)
class PackConfig:
    """Configuration for dataset packing, firewall filtering, and GRPO pool selection."""

    fingerprints_path: Path = DEFAULT_FINGERPRINTS_PATH
    split_lock_path: Path = DEFAULT_SPLIT_LOCK_PATH
    target_shard_bytes: int = 480 * 1024 * 1024  # ~480-500 MB per Parquet shard
    grpo_total_target: int = 8_000
    grpo_stream_a_multi: int = 3_500
    grpo_stream_b_wild: int = 2_000
    grpo_clean_hard_neg: int = 800
    grpo_clean_standard: int = 700
    grpo_stream_c_slop: int = 1_000
    enforce_full_gates: bool = True
    seed: int = 2026


def _balance_clean_ratio(
    kept: list[_RowMeta],
    *,
    min_clean_ratio: float = 0.20,
    max_clean_ratio: float = 0.25,
    rng: random.Random,
) -> list[_RowMeta]:
    """Ensure clean zero-defect share sits cleanly inside [min_clean_ratio, max_clean_ratio]."""
    if not kept:
        return kept
    clean_rows = [r for r in kept if r.verdict == "clean"]
    faulty_rows = [r for r in kept if r.verdict != "clean"]
    total = len(kept)
    ratio = len(clean_rows) / total

    if min_clean_ratio <= ratio <= max_clean_ratio:
        return kept

    target_ratio = 0.225
    if ratio > max_clean_ratio and faulty_rows:
        max_clean = int(len(faulty_rows) * target_ratio / (1.0 - target_ratio))
        hard_clean = [r for r in clean_rows if r.is_hard_negative]
        std_clean = [r for r in clean_rows if not r.is_hard_negative]
        rng.shuffle(std_clean)
        if len(hard_clean) >= max_clean:
            rng.shuffle(hard_clean)
            chosen_clean = hard_clean[:max_clean]
        else:
            chosen_clean = hard_clean + std_clean[: max(0, max_clean - len(hard_clean))]
        return faulty_rows + chosen_clean

    if ratio < min_clean_ratio and clean_rows:
        max_faulty = int(len(clean_rows) * (1.0 - target_ratio) / target_ratio)
        if max_faulty < len(faulty_rows):
            # Trim excess faulty from highest-frequency classes first so rare classes stay intact
            cat_counts: Counter[str] = Counter()
            for r in faulty_rows:
                for c in r.categories:
                    cat_counts[c] += 1
            order = list(faulty_rows)
            rng.shuffle(order)
            order.sort(
                key=lambda r: min((cat_counts[c] for c in r.categories), default=0),
                reverse=True,
            )
            trimmed_faulty: list[_RowMeta] = []
            to_drop = len(faulty_rows) - max_faulty
            dropped = 0
            for r in order:
                if dropped < to_drop and all(cat_counts[c] > 2100 for c in r.categories):
                    for c in r.categories:
                        cat_counts[c] -= 1
                    dropped += 1
                    continue
                trimmed_faulty.append(r)
            return trimmed_faulty + clean_rows

    return kept


def _select_grpo_pool(
    rows: list[_RowMeta],
    cfg: PackConfig,
    rng: random.Random,
) -> dict[tuple[int, int], str]:
    """Select curated 8,000-prompt (or scaled) Stage-2 GRPO RLVR pool."""
    if cfg.grpo_total_target <= 0 or not rows:
        return {}

    # Scale bucket targets cleanly if grpo_total_target != 8000 (e.g. unit tests)
    scale = cfg.grpo_total_target / 8000.0
    t_multi = min(cfg.grpo_total_target, max(1 if cfg.grpo_stream_a_multi else 0, round(cfg.grpo_stream_a_multi * scale)))
    t_wild = min(cfg.grpo_total_target, max(1 if cfg.grpo_stream_b_wild else 0, round(cfg.grpo_stream_b_wild * scale)))
    t_hard = min(cfg.grpo_total_target, max(1 if cfg.grpo_clean_hard_neg else 0, round(cfg.grpo_clean_hard_neg * scale)))
    t_std = min(cfg.grpo_total_target, max(1 if cfg.grpo_clean_standard else 0, round(cfg.grpo_clean_standard * scale)))
    t_slop = min(cfg.grpo_total_target, max(1 if cfg.grpo_stream_c_slop else 0, round(cfg.grpo_stream_c_slop * scale)))

    # If using exact default 8,000, use exact blueprint integers
    if cfg.grpo_total_target == 8_000:
        t_multi = cfg.grpo_stream_a_multi
        t_wild = cfg.grpo_stream_b_wild
        t_hard = cfg.grpo_clean_hard_neg
        t_std = cfg.grpo_clean_standard
        t_slop = cfg.grpo_stream_c_slop

    cands_multi = [
        r for r in rows if r.stream == "stream_a" and r.sub_bucket in ("multi_2", "multi_3")
    ]
    cands_wild = [r for r in rows if r.stream == "stream_b" and r.verdict != "clean"]
    cands_hard = [r for r in rows if r.verdict == "clean" and r.is_hard_negative]
    cands_std = [r for r in rows if r.verdict == "clean" and not r.is_hard_negative]
    cands_slop = [r for r in rows if r.stream == "stream_c" and r.verdict != "clean"]

    for lst in (cands_multi, cands_wild, cands_hard, cands_std, cands_slop):
        rng.shuffle(lst)

    selected: dict[tuple[int, int], str] = {}

    def _take(pool_list: list[_RowMeta], limit: int, bucket_name: str) -> None:
        taken = 0
        for r in pool_list:
            if taken >= limit or len(selected) >= cfg.grpo_total_target:
                break
            key = (r.shard_idx, r.row_idx)
            if key in selected:
                continue
            selected[key] = bucket_name
            r.grpo_bucket = bucket_name
            taken += 1

    _take(cands_multi, t_multi, "stream_a_multi")
    _take(cands_wild, t_wild, "stream_b_wild")
    _take(cands_hard, t_hard, "clean_hard_neg")
    _take(cands_std, t_std, "clean_standard")
    _take(cands_slop, t_slop, "stream_c_slop")

    # Backfill from remaining faulty rows if any bucket came up short in tiny test runs
    if len(selected) < min(cfg.grpo_total_target, len(rows)):
        leftovers = [r for r in rows if (r.shard_idx, r.row_idx) not in selected]
        rng.shuffle(leftovers)
        for r in leftovers:
            if len(selected) >= cfg.grpo_total_target:
                break
            key = (r.shard_idx, r.row_idx)
            bname = "clean_standard" if r.verdict == "clean" else f"{r.stream}_extra"
            selected[key] = bname
            r.grpo_bucket = bname

    return selected


def pack_raw_shards(
    raw_shard_paths: Sequence[Path],
    out_dir: str | Path,
    cfg: PackConfig | None = None,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run firewall, dedup, conditioning, SFT Parquet sharding, GRPO pool, and gate checks."""
    config = cfg or PackConfig()
    out_path = Path(out_dir)
    sft_dir = out_path / "sft_shards"
    grpo_dir = out_path / "grpo_pool"
    sft_dir.mkdir(parents=True, exist_ok=True)
    grpo_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale packed shards in out_dir before writing fresh atomic outputs
    for stale in list(sft_dir.glob("train_*.parquet*")) + list(grpo_dir.glob("grpo_prompts.parquet*")):
        stale.unlink(missing_ok=True)

    t0 = time.perf_counter()
    firewall = ContaminationFirewall.load_fingerprints(config.fingerprints_path)
    checker = FastContaminationChecker(firewall)
    rng = random.Random(config.seed)

    raw_paths = [Path(p) for p in raw_shard_paths]
    if not raw_paths:
        raise ValueError("No raw Parquet shards provided to pack_raw_shards")

    # -----------------------------------------------------------------------
    # Pass 1: Lightweight Metadata + Contamination Firewall + Exact Dedup
    # -----------------------------------------------------------------------
    total_raw_rows = 0
    dropped_unverified = 0
    dropped_dom_over = 0
    dropped_duplicate_img = 0
    dropped_contamination = 0
    contamination_reasons: Counter[str] = Counter()
    seen_img_sha: set[str] = set()
    kept_meta: list[_RowMeta] = []

    meta_cols = [
        "stream",
        "sub_bucket",
        "family_id",
        "viewport",
        "html",
        "image_bytes",
        "dom_full_json",
        "verdict",
        "categories",
        "is_hard_negative",
        "phash64_hex",
        "roundtrip_verified",
    ]

    for s_idx, spath in enumerate(raw_paths):
        pf = pq.ParquetFile(spath)
        row_offset = 0
        for batch in pf.iter_batches(batch_size=500, columns=meta_cols):
            d = batch.to_pydict()
            n_rows = len(d["stream"])
            for j in range(n_rows):
                total_raw_rows += 1
                row_idx = row_offset + j

                if not bool(d["roundtrip_verified"][j]):
                    dropped_unverified += 1
                    continue

                dom_full = str(d["dom_full_json"][j] or "")
                if len(dom_full.encode("utf-8")) > MAX_DOM_BYTES:
                    dropped_dom_over += 1
                    continue

                img_bytes: bytes = d["image_bytes"][j]
                img_sha = hashlib.sha256(img_bytes).hexdigest()
                if img_sha in seen_img_sha:
                    dropped_duplicate_img += 1
                    continue

                fam_id = str(d["family_id"][j])
                ph_int = int(str(d["phash64_hex"][j]), 16)
                html_str = str(d["html"][j])

                fw_res = checker.check(fam_id, ph_int, html_str)
                if fw_res.contaminated:
                    dropped_contamination += 1
                    for rsn in fw_res.reasons:
                        contamination_reasons[rsn] += 1
                    continue

                seen_img_sha.add(img_sha)
                cats = tuple(str(c) for c in (d["categories"][j] or ()))
                kept_meta.append(
                    _RowMeta(
                        shard_idx=s_idx,
                        row_idx=row_idx,
                        stream=str(d["stream"][j]),
                        sub_bucket=str(d["sub_bucket"][j]),
                        family_id=fam_id,
                        viewport=str(d["viewport"][j]),
                        verdict=str(d["verdict"][j]),
                        categories=cats,
                        is_hard_negative=bool(d["is_hard_negative"][j]),
                        image_bytes_len=len(img_bytes),
                    )
                )
            row_offset += n_rows

    if verbose:
        print(
            f"[pack] Pass 1 scanned {total_raw_rows} raw rows -> kept={len(kept_meta)} "
            f"(contam_drop={dropped_contamination}, dup_drop={dropped_duplicate_img}, "
            f"unver_drop={dropped_unverified}) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # Balance clean-negative ratio into [20%, 25%] when enforcing full gates
    if config.enforce_full_gates:
        kept_meta = _balance_clean_ratio(
            kept_meta,
            min_clean_ratio=0.20,
            max_clean_ratio=0.25,
            rng=rng,
        )

    # Shuffle kept rows deterministically across streams before assigning conditioning & SFT shards
    rng.shuffle(kept_meta)

    est_total_bytes = sum(r.image_bytes_len + 1800 for r in kept_meta)
    num_sft_shards = max(1, (est_total_bytes + config.target_shard_bytes - 1) // config.target_shard_bytes)
    for pos, r in enumerate(kept_meta):
        mode, dom_mode = _assign_conditioning(pos)
        r.mode = mode
        r.dom_mode = dom_mode
        r.sft_shard_id = pos % num_sft_shards

    # Select curated 8,000-prompt GRPO RLVR pool
    grpo_selected = _select_grpo_pool(kept_meta, config, rng)

    # Build fast per-input-shard lookup map: shard_idx -> {row_idx: _RowMeta}
    lookup_by_shard: dict[int, dict[int, _RowMeta]] = {}
    for r in kept_meta:
        lookup_by_shard.setdefault(r.shard_idx, {})[r.row_idx] = r

    # -----------------------------------------------------------------------
    # Pass 2: Streaming Conditioned Write into SFT Shards & GRPO Pool
    # -----------------------------------------------------------------------
    sft_tmp_paths = [sft_dir / f"train_{i:03d}.parquet.tmp" for i in range(num_sft_shards)]
    sft_final_paths = [sft_dir / f"train_{i:03d}.parquet" for i in range(num_sft_shards)]
    sft_writers = [
        pq.ParquetWriter(p, SFT_PARQUET_SCHEMA, compression="zstd", compression_level=3)
        for p in sft_tmp_paths
    ]
    sft_buffers: list[list[dict[str, Any]]] = [[] for _ in range(num_sft_shards)]

    grpo_tmp_path = grpo_dir / "grpo_prompts.parquet.tmp"
    grpo_final_path = grpo_dir / "grpo_prompts.parquet"
    grpo_writer = pq.ParquetWriter(
        grpo_tmp_path, GRPO_PARQUET_SCHEMA, compression="zstd", compression_level=3
    )
    grpo_buffer: list[dict[str, Any]] = []

    def _flush_buffer(writer: pq.ParquetWriter, buf: list[dict[str, Any]], schema: pa.Schema) -> None:
        if not buf:
            return
        cols = {field.name: [row[field.name] for row in buf] for field in schema}
        writer.write_table(pa.Table.from_pydict(cols, schema=schema))
        buf.clear()

    # Exact final statistics accumulated during Pass 2
    stream_counts: Counter[str] = Counter()
    viewport_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    dom_mode_counts: Counter[str] = Counter()
    verdict_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    grpo_bucket_counts: Counter[str] = Counter()
    clean_count = 0
    hard_neg_clean_count = 0
    faulty_count = 0
    faulty_verified_count = 0
    max_dom_bytes_seen = 0
    seen_conditioned_keys: set[tuple[str, str, str]] = set()
    total_packed = 0
    total_grpo_packed = 0

    try:
        for s_idx, spath in enumerate(raw_paths):
            wanted = lookup_by_shard.get(s_idx)
            if not wanted:
                continue
            pf = pq.ParquetFile(spath)
            row_offset = 0
            for batch in pf.iter_batches(batch_size=500):
                d = batch.to_pydict()
                n_rows = len(d["case_id"])
                for j in range(n_rows):
                    meta = wanted.get(row_offset + j)
                    if meta is None:
                        continue

                    img_bytes: bytes = d["image_bytes"][j]
                    img_sha = hashlib.sha256(img_bytes).hexdigest()
                    cond_key = (img_sha, meta.mode, meta.dom_mode)
                    if cond_key in seen_conditioned_keys:
                        continue
                    seen_conditioned_keys.add(cond_key)

                    dom_json, assistant_text, dom_bytes = _condition_record(
                        viewport=meta.viewport,
                        dom_full_json=str(d["dom_full_json"][j]),
                        gt_output_json=str(d["gt_output_json"][j]),
                        is_hard_negative=meta.is_hard_negative,
                        mode=meta.mode,
                        dom_mode=meta.dom_mode,
                    )
                    max_dom_bytes_seen = max(max_dom_bytes_seen, dom_bytes)

                    sft_row = {
                        "case_id": str(d["case_id"][j]),
                        "stream": meta.stream,
                        "family_id": meta.family_id,
                        "viewport": meta.viewport,
                        "mode": meta.mode,
                        "dom_mode": meta.dom_mode,
                        "image_bytes": img_bytes,
                        "dom_json": dom_json,
                        "assistant_text": assistant_text,
                        "verdict": meta.verdict,
                        "categories": list(meta.categories),
                        "is_hard_negative": meta.is_hard_negative,
                        "gt_scores_json": str(d["gt_scores_json"][j]),
                        "phash64_hex": str(d["phash64_hex"][j]),
                        "roundtrip_verified": True,
                    }

                    sid = meta.sft_shard_id
                    sft_buffers[sid].append(sft_row)
                    if len(sft_buffers[sid]) >= 1000:
                        _flush_buffer(sft_writers[sid], sft_buffers[sid], SFT_PARQUET_SCHEMA)

                    # Update verified stats
                    total_packed += 1
                    stream_counts[meta.stream] += 1
                    viewport_counts[meta.viewport] += 1
                    mode_counts[meta.mode] += 1
                    dom_mode_counts[meta.dom_mode] += 1
                    verdict_counts[meta.verdict] += 1
                    if meta.verdict == "clean":
                        clean_count += 1
                        if meta.is_hard_negative:
                            hard_neg_clean_count += 1
                    else:
                        faulty_count += 1
                        faulty_verified_count += 1
                        for c in meta.categories:
                            category_counts[c] += 1

                    # Emit to GRPO pool if selected
                    g_bucket = grpo_selected.get((s_idx, row_offset + j))
                    if g_bucket is not None:
                        grpo_row = dict(sft_row)
                        grpo_row["html"] = str(d["html"][j])
                        grpo_row["gt_output_json"] = str(d["gt_output_json"][j])
                        grpo_row["grpo_bucket"] = g_bucket
                        grpo_buffer.append(grpo_row)
                        grpo_bucket_counts[g_bucket] += 1
                        total_grpo_packed += 1
                        if len(grpo_buffer) >= 1000:
                            _flush_buffer(grpo_writer, grpo_buffer, GRPO_PARQUET_SCHEMA)

                row_offset += n_rows

        for sid in range(num_sft_shards):
            _flush_buffer(sft_writers[sid], sft_buffers[sid], SFT_PARQUET_SCHEMA)
        _flush_buffer(grpo_writer, grpo_buffer, GRPO_PARQUET_SCHEMA)
    finally:
        for w in sft_writers:
            w.close()
        grpo_writer.close()

    # Atomically commit shards
    shard_infos: list[dict[str, Any]] = []
    total_sft_bytes = 0
    for tmp_p, fin_p in zip(sft_tmp_paths, sft_final_paths):
        os.replace(tmp_p, fin_p)
        sz = fin_p.stat().st_size
        nrows = pq.ParquetFile(fin_p).metadata.num_rows
        total_sft_bytes += sz
        shard_infos.append({"file": fin_p.name, "rows": nrows, "bytes": sz})

    os.replace(grpo_tmp_path, grpo_final_path)
    grpo_bytes = grpo_final_path.stat().st_size
    grpo_rows_readback = pq.ParquetFile(grpo_final_path).metadata.num_rows

    # -----------------------------------------------------------------------
    # Post-Pack Independent Contamination & Gate Audit
    # -----------------------------------------------------------------------
    packed_contam_hits = 0
    bench_fams = firewall.family_ids
    for fin_p in sft_final_paths:
        tbl = pq.read_table(fin_p, columns=["family_id", "phash64_hex"])
        for fid, ph_hex in zip(tbl["family_id"].to_pylist(), tbl["phash64_hex"].to_pylist()):
            if fid in bench_fams:
                packed_contam_hits += 1
            elif firewall.phashes:
                ph_i = int(ph_hex, 16)
                if min(hamming_distance(ph_i, bh) for bh in firewall.phashes) <= firewall.phash_max_hamming:
                    packed_contam_hits += 1

    # Also verify 0 DOM-Jaccard/pHash/family hits on GRPO pool (which contains full HTML!)
    grpo_tbl = pq.read_table(grpo_final_path, columns=["family_id", "phash64_hex", "html"])
    for fid, ph_hex, h_str in zip(
        grpo_tbl["family_id"].to_pylist(),
        grpo_tbl["phash64_hex"].to_pylist(),
        grpo_tbl["html"].to_pylist(),
    ):
        if checker.check(str(fid), int(str(ph_hex), 16), str(h_str)).contaminated:
            packed_contam_hits += 1

    assert packed_contam_hits == 0, f"Contamination leaked into packed shards: {packed_contam_hits}"
    assert max_dom_bytes_seen <= MAX_DOM_BYTES, f"max_dom_bytes exceeded 2048: {max_dom_bytes_seen}"

    clean_ratio = (clean_count / total_packed) if total_packed else 0.0
    per_class_full = {cat: int(category_counts.get(cat, 0)) for cat in ALL_CATEGORIES}
    min_class_count = min(per_class_full.values()) if per_class_full else 0

    gates = {
        "total_samples_ge_50000": total_packed >= 50_000,
        "all_14_classes_ge_2000": min_class_count >= 2_000,
        "clean_ratio_20_to_25_pct": (0.20 <= clean_ratio <= 0.25) and (clean_count >= 10_000),
        "hard_negatives_ge_2500": hard_neg_clean_count >= 2_500,
        "faulty_roundtrip_100_pct": faulty_count == faulty_verified_count,
        "zero_contamination": packed_contam_hits == 0,
        "max_dom_le_2048": max_dom_bytes_seen <= MAX_DOM_BYTES,
    }

    stats: dict[str, Any] = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_raw_rows": total_raw_rows,
        "total_samples": total_packed,
        "dropped": {
            "contamination": dropped_contamination,
            "contamination_reasons": dict(sorted(contamination_reasons.items())),
            "duplicate_image": dropped_duplicate_img,
            "unverified": dropped_unverified,
            "dom_over_2048": dropped_dom_over,
        },
        "contamination_hits_in_packed": packed_contam_hits,
        "max_dom_bytes": max_dom_bytes_seen,
        "clean_count": clean_count,
        "clean_ratio": round(clean_ratio, 4),
        "hard_negative_clean_count": hard_neg_clean_count,
        "faulty_count": faulty_count,
        "faulty_roundtrip_verified_count": faulty_verified_count,
        "faulty_roundtrip_rate": round(faulty_verified_count / faulty_count, 4) if faulty_count else 1.0,
        "stream_counts": dict(sorted(stream_counts.items())),
        "viewport_counts": dict(sorted(viewport_counts.items())),
        "mode_counts": dict(sorted(mode_counts.items())),
        "dom_mode_counts": dict(sorted(dom_mode_counts.items())),
        "verdict_counts": dict(sorted(verdict_counts.items())),
        "per_class_counts": per_class_full,
        "min_class_count": min_class_count,
        "sft_shards": shard_infos,
        "sft_total_bytes": total_sft_bytes,
        "grpo_pool": {
            "file": grpo_final_path.name,
            "rows": grpo_rows_readback,
            "bytes": grpo_bytes,
            "bucket_counts": dict(sorted(grpo_bucket_counts.items())),
        },
        "total_disk_bytes": total_sft_bytes + grpo_bytes,
        "phase2_gates": gates,
        "all_phase2_gates_passed": all(gates.values()),
        "pack_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    stats_path = out_path / "dataset_stats.json"
    tmp_stats = stats_path.with_suffix(".json.tmp")
    tmp_stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_stats, stats_path)

    if config.enforce_full_gates and not stats["all_phase2_gates_passed"]:
        failed_gates = [k for k, v in gates.items() if not v]
        raise RuntimeError(f"Phase 2 Hard Gate(s) FAILED: {failed_gates} (see {stats_path})")

    return stats


def build_and_pack_dataset(
    out_dir: str | Path,
    *,
    extra_seed_dir: Path | None = None,
    raw_dir: Path | None = None,
    stream_a_cfg: StreamAConfig | None = None,
    stream_b_cfg: StreamBConfig | None = None,
    stream_c_cfg: StreamCConfig | None = None,
    pack_cfg: PackConfig | None = None,
    num_workers: int = 4,
    skip_generate: bool = False,
    keep_raw: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all 3 streams (with a shared 4-worker BrowserPool) and pack final Parquet artifacts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_root = Path(raw_dir) if raw_dir is not None else (out_path / "_raw_tmp")
    raw_a = raw_root / "stream_a"
    raw_b = raw_root / "stream_b"
    raw_c = raw_root / "stream_c"

    t_all = time.perf_counter()
    stream_summaries: dict[str, Any] = {}

    if not skip_generate:
        sa_cfg = stream_a_cfg or StreamAConfig(num_workers=num_workers)
        sb_cfg = stream_b_cfg or StreamBConfig(extra_seed_dir=extra_seed_dir, num_workers=num_workers)
        sc_cfg = stream_c_cfg or StreamCConfig(num_workers=num_workers)

        with BrowserPool(num_workers=num_workers, timeout_ms=6000) as pool:
            if verbose:
                print(
                    f"[factory] Starting 3-stream build (workers={num_workers}, "
                    f"targets A={sa_cfg.total_target}, B={sb_cfg.target_count}, C={sc_cfg.total_target})",
                    flush=True,
                )
            stream_summaries["stream_a"] = run_stream_a(raw_a, cfg=sa_cfg, pool=pool, verbose=verbose)
            stream_summaries["stream_b"] = run_stream_b(raw_b, cfg=sb_cfg, pool=pool, verbose=verbose)
            stream_summaries["stream_c"] = run_stream_c(raw_c, cfg=sc_cfg, pool=pool, verbose=verbose)

    raw_shards = sorted(
        list(raw_a.glob("stream_a_part_*.parquet"))
        + list(raw_b.glob("stream_b_part_*.parquet"))
        + list(raw_c.glob("stream_c_part_*.parquet"))
    )

    stats = pack_raw_shards(raw_shards, out_dir=out_path, cfg=pack_cfg, verbose=verbose)
    stats["stream_summaries"] = stream_summaries
    stats["total_wall_sec"] = round(time.perf_counter() - t_all, 2)

    stats_path = out_path / "dataset_stats.json"
    tmp_stats = stats_path.with_suffix(".json.tmp")
    tmp_stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_stats, stats_path)

    if not keep_raw and raw_root.exists() and raw_dir is None:
        shutil.rmtree(raw_root, ignore_errors=True)

    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="PixelCritic Phase 2 3-Stream Data Factory & Parquet Packer"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dataset directory (e.g. artifacts/dataset_v1)")
    parser.add_argument("--extra-seed-dir", type=Path, default=None, help="Optional external HTML seed directory for Stream B")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Optional custom directory for raw intermediate shards")
    parser.add_argument("--workers", type=int, default=4, help="Persistent Playwright worker count")
    parser.add_argument("--shard-size", type=int, default=1000, help="Raw intermediate shard size")
    parser.add_argument("--skip-generate", action="store_true", help="Pack existing raw shards only")
    parser.add_argument("--keep-raw", action="store_true", help="Retain intermediate raw shards after packing")
    parser.add_argument("--stream-a-single", type=int, default=18_000)
    parser.add_argument("--stream-a-multi2", type=int, default=8_000)
    parser.add_argument("--stream-a-multi3", type=int, default=4_000)
    parser.add_argument("--stream-a-clean-std", type=int, default=7_000)
    parser.add_argument("--stream-a-clean-hard", type=int, default=3_000)
    parser.add_argument("--stream-b-target", type=int, default=10_000)
    parser.add_argument("--stream-c-anchors", type=int, default=3_000)
    parser.add_argument("--stream-c-slop1", type=int, default=2_200)
    parser.add_argument("--stream-c-slop2", type=int, default=1_600)
    parser.add_argument("--stream-c-slop3", type=int, default=1_200)
    parser.add_argument("--grpo-target", type=int, default=8_000)
    parser.add_argument("--no-enforce-full-gates", action="store_true", help="Disable 50K full-gate assertions for mini/debug runs")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    sa_cfg = StreamAConfig(
        single_defect_target=args.stream_a_single,
        multi_2_target=args.stream_a_multi2,
        multi_3_target=args.stream_a_multi3,
        clean_standard_target=args.stream_a_clean_std,
        clean_hard_neg_target=args.stream_a_clean_hard,
        shard_size=args.shard_size,
        num_workers=args.workers,
        seed=args.seed + 101,
    )
    sb_cfg = StreamBConfig(
        target_count=args.stream_b_target,
        extra_seed_dir=args.extra_seed_dir,
        shard_size=args.shard_size,
        num_workers=args.workers,
        seed=args.seed + 202,
    )
    sc_cfg = StreamCConfig(
        clean_anchor_target=args.stream_c_anchors,
        single_slop_target=args.stream_c_slop1,
        dual_slop_target=args.stream_c_slop2,
        triple_slop_target=args.stream_c_slop3,
        shard_size=args.shard_size,
        num_workers=args.workers,
        seed=args.seed + 303,
    )
    p_cfg = PackConfig(
        grpo_total_target=args.grpo_target,
        enforce_full_gates=not args.no_enforce_full_gates,
        seed=args.seed,
    )

    stats = build_and_pack_dataset(
        out_dir=args.out_dir,
        extra_seed_dir=args.extra_seed_dir,
        raw_dir=args.raw_dir,
        stream_a_cfg=sa_cfg,
        stream_b_cfg=sb_cfg,
        stream_c_cfg=sc_cfg,
        pack_cfg=p_cfg,
        num_workers=args.workers,
        skip_generate=args.skip_generate,
        keep_raw=args.keep_raw,
        verbose=True,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FastContaminationChecker",
    "GRPO_PARQUET_SCHEMA",
    "PackConfig",
    "SFT_PARQUET_SCHEMA",
    "build_and_pack_dataset",
    "pack_raw_shards",
]
