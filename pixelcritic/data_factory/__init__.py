"""PixelCritic synthetic & mined data factory utilities."""

from pixelcritic.data_factory.dedup_pack import (
    ContaminationCheckResult,
    ContaminationFirewall,
    compute_minhash,
    compute_phash64,
    exact_jaccard,
    extract_dom_tag_trigrams,
    hamming_distance,
    minhash_jaccard,
    phash_hex,
)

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
