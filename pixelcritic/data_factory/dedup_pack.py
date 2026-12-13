"""Perceptual hashing (64-bit pHash), DOM trigram MinHash, and ContaminationFirewall."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from bs4 import BeautifulSoup, Tag
from PIL import Image

_MERSENNE_PRIME = (1 << 61) - 1
_STRIP_DOM_TAGS = frozenset({"script", "style", "noscript", "template"})
_SKIP_DOM_TAGS = frozenset({"br", "wbr", "meta", "link", "title", "head", "html"})


@lru_cache(maxsize=1)
def _dct32_matrix() -> np.ndarray:
    """Return the orthonormal 32x32 Type-II DCT basis matrix."""
    n = 32
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    basis = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    scale = np.full((n, 1), np.sqrt(2.0 / n), dtype=np.float64)
    scale[0, 0] = np.sqrt(1.0 / n)
    return scale * basis


def _load_image(image_or_bytes: Image.Image | bytes | bytearray | Path | str) -> Image.Image:
    if isinstance(image_or_bytes, Image.Image):
        return image_or_bytes
    if isinstance(image_or_bytes, (bytes, bytearray)):
        return Image.open(io.BytesIO(image_or_bytes))
    if isinstance(image_or_bytes, (str, Path)):
        return Image.open(image_or_bytes)
    raise TypeError(f"Unsupported image input type: {type(image_or_bytes).__name__}")


def compute_phash64(image_or_bytes: Image.Image | bytes | bytearray | Path | str) -> int:
    """Compute a 64-bit DCT perceptual hash (32x32 grayscale -> 2D DCT -> 8x8 excluding DC)."""
    img = _load_image(image_or_bytes).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(img, dtype=np.float64)
    dct_mat = _dct32_matrix()
    dct2 = dct_mat @ pixels @ dct_mat.T

    low = dct2[:8, :8].reshape(-1)
    ac = low[1:]  # Exclude DC component at (0, 0) for brightness-shift invariance.
    median = float(np.median(ac))

    bits = 0
    for idx in range(1, 64):
        if low[idx] > median:
            bits |= 1 << idx
    return bits


def phash_hex(h: int) -> str:
    """Format a 64-bit pHash integer as a 16-character lowercase hex string."""
    if not isinstance(h, int) or isinstance(h, bool) or not (0 <= h < (1 << 64)):
        raise ValueError(f"pHash must be an unsigned 64-bit integer, got {h!r}")
    return f"{h:016x}"


def hamming_distance(a: int, b: int) -> int:
    """Return the bitwise Hamming distance between two 64-bit integer hashes."""
    if (
        isinstance(a, bool)
        or isinstance(b, bool)
        or not isinstance(a, int)
        or not isinstance(b, int)
        or a < 0
        or b < 0
    ):
        raise ValueError("Hashes must be non-negative integers")
    return (a ^ b).bit_count()


def extract_dom_tag_trigrams(html: str) -> set[str]:
    """Extract normalized DOM tag trigrams (e.g. 'div>h1>p') stripping text/attrs/script/style."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(_STRIP_DOM_TAGS):
        tag.decompose()

    root: Tag | BeautifulSoup = soup.body if soup.body is not None else soup
    tags: list[str] = []
    for node in root.descendants:
        if isinstance(node, Tag):
            name = node.name.lower()
            if name not in _SKIP_DOM_TAGS:
                tags.append(name)

    if len(tags) == 0:
        return set()
    if len(tags) == 1:
        return {tags[0]}
    if len(tags) == 2:
        return {f"{tags[0]}>{tags[1]}"}
    return {f"{tags[i]}>{tags[i + 1]}>{tags[i + 2]}" for i in range(len(tags) - 2)}


@lru_cache(maxsize=8)
def _minhash_params(num_perm: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Generate platform-independent deterministic universal-hashing parameters mod 2^61-1."""
    if num_perm <= 0:
        raise ValueError(f"num_perm must be positive, got {num_perm}")
    a_list: list[int] = []
    b_list: list[int] = []
    for i in range(num_perm):
        digest = hashlib.sha256(f"pixelcritic-minhash-v1-{i}".encode("ascii")).digest()
        a_raw = int.from_bytes(digest[:8], "big") % (_MERSENNE_PRIME - 1) + 1
        b_raw = int.from_bytes(digest[8:16], "big") % _MERSENNE_PRIME
        a_list.append(a_raw)
        b_list.append(b_raw)
    return tuple(a_list), tuple(b_list)


def compute_minhash(trigrams: set[str], num_perm: int = 128) -> tuple[int, ...]:
    """Compute a deterministic MinHash signature of length num_perm for a trigram set."""
    a_params, b_params = _minhash_params(num_perm)
    if not trigrams:
        return tuple(_MERSENNE_PRIME for _ in range(num_perm))

    hashed = [
        int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "big")
        % _MERSENNE_PRIME
        for g in sorted(trigrams)
    ]

    sig: list[int] = []
    p = _MERSENNE_PRIME
    for a, b in zip(a_params, b_params):
        min_val = p
        for h in hashed:
            val = (a * h + b) % p
            if val < min_val:
                min_val = val
        sig.append(min_val)
    return tuple(sig)


def minhash_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """Estimate Jaccard similarity from two equal-length MinHash signatures."""
    if len(sig_a) != len(sig_b) or len(sig_a) == 0:
        raise ValueError("MinHash signatures must be non-empty and of equal length")
    if all(x == _MERSENNE_PRIME for x in sig_a) or all(y == _MERSENNE_PRIME for y in sig_b):
        return 0.0
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / len(sig_a)


def exact_jaccard(set_a: set[str], set_b: set[str]) -> float:
    """Compute exact Jaccard similarity between two trigram sets."""
    if not set_a or not set_b:
        return 0.0
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return len(set_a & set_b) / union


@dataclass(frozen=True)
class ContaminationCheckResult:
    """Decision record from ContaminationFirewall.check_candidate."""

    contaminated: bool
    reasons: tuple[str, ...]
    matched_family_id: str | None
    min_phash_hamming: int | None
    max_dom_jaccard: float


class ContaminationFirewall:
    """Zero-contamination firewall separating PixelCritic-Bench from training corpora."""

    def __init__(
        self,
        *,
        phash_max_hamming: int = 8,
        dom_max_jaccard: float = 0.70,
        num_perm: int = 128,
    ) -> None:
        self.phash_max_hamming = phash_max_hamming
        self.dom_max_jaccard = dom_max_jaccard
        self.num_perm = num_perm

        self.family_ids: set[str] = set()
        self.phashes: list[int] = []
        self.dom_trigrams: list[set[str] | None] = []
        self.dom_minhashes: list[tuple[int, ...]] = []

    def add_bench_item(
        self,
        family_id: str,
        phash64: int,
        html: str | None = None,
        *,
        dom_trigrams: set[str] | None = None,
        dom_minhash: Sequence[int] | None = None,
    ) -> None:
        """Register a held-out benchmark artifact in the firewall."""
        self.family_ids.add(family_id)
        self.phashes.append(int(phash64))

        trigrams: set[str] | None = set(dom_trigrams) if dom_trigrams is not None else None
        if trigrams is None and html is not None:
            trigrams = extract_dom_tag_trigrams(html)

        if dom_minhash is not None:
            mh = tuple(int(x) for x in dom_minhash)
        elif trigrams is not None:
            mh = compute_minhash(trigrams, num_perm=self.num_perm)
        else:
            mh = compute_minhash(set(), num_perm=self.num_perm)

        self.dom_trigrams.append(trigrams)
        self.dom_minhashes.append(mh)

    def check_candidate(
        self,
        family_id: str,
        phash64: int,
        html: str,
    ) -> ContaminationCheckResult:
        """Reject candidate if family_id matches, pHash Hamming <= 8, or DOM Jaccard >= 0.70."""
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

        cand_trigrams = extract_dom_tag_trigrams(html)
        cand_mh = compute_minhash(cand_trigrams, num_perm=self.num_perm)

        max_jaccard = 0.0
        for b_trigrams, b_mh in zip(self.dom_trigrams, self.dom_minhashes):
            if b_trigrams is not None:
                sim = exact_jaccard(cand_trigrams, b_trigrams)
            else:
                sim = minhash_jaccard(cand_mh, b_mh)
            if sim > max_jaccard:
                max_jaccard = sim

        if max_jaccard >= self.dom_max_jaccard:
            reasons.append("dom_jaccard_too_high")

        return ContaminationCheckResult(
            contaminated=bool(reasons),
            reasons=tuple(reasons),
            matched_family_id=matched_family,
            min_phash_hamming=min_hamming,
            max_dom_jaccard=round(max_jaccard, 6),
        )

    def save_fingerprints(self, path: str | Path) -> None:
        """Persist benchmark fingerprints to a portable JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": 1,
            "phash_max_hamming": self.phash_max_hamming,
            "dom_max_jaccard": self.dom_max_jaccard,
            "num_perm": self.num_perm,
            "family_ids": sorted(self.family_ids),
            "entries": [
                {
                    "phash_hex": phash_hex(ph),
                    "dom_minhash": list(mh),
                    "dom_trigrams": sorted(tri) if tri is not None else None,
                }
                for ph, mh, tri in zip(self.phashes, self.dom_minhashes, self.dom_trigrams)
            ],
        }
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_fingerprints(cls, path: str | Path) -> ContaminationFirewall:
        """Load a persisted ContaminationFirewall from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        fw = cls(
            phash_max_hamming=int(data.get("phash_max_hamming", 8)),
            dom_max_jaccard=float(data.get("dom_max_jaccard", 0.70)),
            num_perm=int(data.get("num_perm", 128)),
        )
        fw.family_ids = set(data.get("family_ids", []))
        for entry in data.get("entries", []):
            fw.phashes.append(int(entry["phash_hex"], 16))
            fw.dom_minhashes.append(tuple(int(x) for x in entry["dom_minhash"]))
            raw_tri = entry.get("dom_trigrams")
            fw.dom_trigrams.append(set(raw_tri) if raw_tri is not None else None)
        return fw


__all__ = [
    "ContaminationCheckResult",
    "ContaminationFirewall",
    "compute_minhash",
    "compute_phash64",
    "exact_jaccard",
    "extract_dom_tag_trigrams",
    "hamming_distance",
    "minhash_jaccard",
    "phash_hex",
]
