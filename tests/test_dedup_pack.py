"""Tests for 64-bit pHash, DOM trigram MinHash, and ContaminationFirewall."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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


def _make_ui_mockup_image() -> Image.Image:
    """Create a rich, high-structure synthetic UI screenshot."""
    img = Image.new("RGB", (320, 200), color=(248, 246, 240))
    draw = ImageDraw.Draw(img)
    # Header bar
    draw.rectangle([0, 0, 319, 32], fill=(20, 24, 38))
    draw.rectangle([16, 8, 90, 24], fill=(245, 245, 245))
    draw.rectangle([250, 7, 305, 25], fill=(16, 120, 110))
    # Hero split
    draw.rectangle([20, 50, 150, 90], fill=(30, 35, 50))
    draw.rectangle([20, 102, 130, 116], fill=(110, 115, 130))
    draw.rectangle([180, 48, 300, 150], fill=(45, 95, 165))
    draw.ellipse([210, 70, 270, 130], fill=(235, 175, 65))
    # Footer cards
    for i in range(3):
        x0 = 20 + i * 96
        draw.rectangle([x0, 162, x0 + 82, 192], fill=(225, 222, 215))
    return img


def _make_unrelated_image() -> Image.Image:
    """Create a structurally unrelated high-frequency diagonal/checkerboard pattern."""
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[0:200, 0:320]
    wave = (
        127.5
        + 60.0 * np.sin(xx * 0.09 + yy * 0.04)
        + 50.0 * np.cos(yy * 0.11 - xx * 0.03)
        + rng.normal(0, 12, size=(200, 320))
    )
    arr = np.clip(wave, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, np.roll(arr, 40, axis=1), 255 - arr], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def test_phash64_identical_perturbed_vs_unrelated() -> None:
    base = _make_ui_mockup_image()
    h_base = compute_phash64(base)
    assert isinstance(h_base, int)
    assert 0 <= h_base < (1 << 64)
    assert len(phash_hex(h_base)) == 16

    # Raw JPEG bytes input must yield near-identical hash (Hamming <= 8).
    buf = io.BytesIO()
    base.save(buf, format="JPEG", quality=80)
    h_jpeg = compute_phash64(buf.getvalue())
    assert hamming_distance(h_base, h_jpeg) <= 4

    # Slight blur + brightness shift must stay within Hamming <= 8.
    perturbed = base.filter(ImageFilter.GaussianBlur(radius=0.8))
    arr = np.clip(np.asarray(perturbed, dtype=np.int16) + 12, 0, 255).astype(np.uint8)
    h_pert = compute_phash64(Image.fromarray(arr))
    assert hamming_distance(h_base, h_pert) <= 8

    # Unrelated image must have large Hamming distance (> 15).
    unrelated = _make_unrelated_image()
    h_unrel = compute_phash64(unrelated)
    assert hamming_distance(h_base, h_unrel) > 15


def test_dom_tag_trigrams_and_minhash_jaccard() -> None:
    html_a = """
    <html><head><style>.x { color: red; }</style><script>var x = 1;</script></head>
    <body>
      <header><nav><a href="/">Home</a><a href="/docs">Docs</a></nav></header>
      <main><section><h1>Title A</h1><p>Paragraph A</p><button>Go</button></section>
      <section><ul><li>One</li><li>Two</li><li>Three</li></ul></section></main>
      <footer><p>Copyright</p></footer>
    </body></html>
    """
    # Same structure with totally different text, attributes, classes, and inline script/style.
    html_near = """
    <html><head><style>body { background: #000; }</style><script>console.log('hi')</script></head>
    <body>
      <header class="top"><nav id="n"><a href="/a">Start</a><a href="/b">Pricing</a></nav></header>
      <main data-x="1"><section><h1>Different Heading</h1><p>Other copy</p><button class="b">Buy</button></section>
      <section><ul><li>Four</li><li>Five</li><li>Six</li></ul></section></main>
      <footer><p>Legal</p></footer>
    </body></html>
    """
    html_distinct = """
    <html><body>
      <aside><form><fieldset><legend>Filters</legend><label><input type="checkbox" /></label>
      <select><option>A</option><option>B</option></select></fieldset>
      <table><thead><tr><th>Col1</th><th>Col2</th></tr></thead>
      <tbody><tr><td>1</td><td>2</td></tr><tr><td>3</td><td>4</td></tr></tbody></table>
      </form></aside>
    </body></html>
    """

    tri_a = extract_dom_tag_trigrams(html_a)
    tri_near = extract_dom_tag_trigrams(html_near)
    tri_dist = extract_dom_tag_trigrams(html_distinct)

    assert "section>h1>p" in tri_a
    assert tri_a == tri_near
    assert exact_jaccard(tri_a, tri_near) == 1.0
    assert exact_jaccard(tri_a, tri_dist) < 0.25

    mh_a = compute_minhash(tri_a, num_perm=128)
    mh_near = compute_minhash(tri_near, num_perm=128)
    mh_dist = compute_minhash(tri_dist, num_perm=128)

    assert len(mh_a) == 128
    assert minhash_jaccard(mh_a, mh_near) == 1.0
    assert minhash_jaccard(mh_a, mh_dist) < 0.30


def test_contamination_firewall_and_persistence(tmp_path: Path) -> None:
    bench_img = _make_ui_mockup_image()
    bench_hash = compute_phash64(bench_img)
    bench_html = (
        "<html><body><header><nav><a>A</a><a>B</a></nav></header>"
        "<main><article><h1>Bench</h1><p>Copy</p><button>CTA</button></article></main>"
        "<footer><small>End</small></footer></body></html>"
    )

    fw = ContaminationFirewall()
    fw.add_bench_item(family_id="bench-family-01", phash64=bench_hash, html=bench_html)

    # Save & reload round-trip.
    fp_path = tmp_path / "bench_fingerprints.json"
    fw.save_fingerprints(fp_path)
    loaded = ContaminationFirewall.load_fingerprints(fp_path)

    # 1. Family ID collision rejected even with unrelated image & HTML.
    unrelated_hash = compute_phash64(_make_unrelated_image())
    distinct_html = (
        "<html><body><aside><form><table><thead><tr><th>K</th></tr></thead>"
        "<tbody><tr><td>V</td></tr></tbody></table></form></aside></body></html>"
    )
    res_fam = loaded.check_candidate("bench-family-01", unrelated_hash, distinct_html)
    assert isinstance(res_fam, ContaminationCheckResult)
    assert res_fam.contaminated is True
    assert "family_id_match" in res_fam.reasons

    # 2. Near-identical screenshot pHash (Hamming <= 8) rejected even with new family & HTML.
    close_hash = bench_hash ^ 0b10101  # Hamming distance 3
    res_phash = loaded.check_candidate("train-family-02", close_hash, distinct_html)
    assert res_phash.contaminated is True
    assert "phash_too_close" in res_phash.reasons
    assert res_phash.min_phash_hamming == 3

    # 3. Identical/near-duplicate DOM structure (Jaccard >= 0.70) rejected even with new family & image.
    res_dom = loaded.check_candidate("train-family-03", unrelated_hash, bench_html)
    assert res_dom.contaminated is True
    assert "dom_jaccard_too_high" in res_dom.reasons
    assert res_dom.max_dom_jaccard >= 0.70

    # 4. Completely disjoint train candidate passes cleanly.
    res_ok = loaded.check_candidate("train-family-99", unrelated_hash, distinct_html)
    assert res_ok.contaminated is False
    assert res_ok.reasons == ()
    assert res_ok.min_phash_hamming is not None and res_ok.min_phash_hamming > 8
    assert res_ok.max_dom_jaccard < 0.70

    # 5. MinHash-only fallback (when dom_trigrams is None) still catches near-duplicate DOM.
    fw_mh_only = ContaminationFirewall()
    fw_mh_only.add_bench_item(
        family_id="bench-mh-only",
        phash64=bench_hash,
        dom_minhash=compute_minhash(extract_dom_tag_trigrams(bench_html)),
    )
    res_mh = fw_mh_only.check_candidate("train-family-mh", unrelated_hash, bench_html)
    assert res_mh.contaminated is True
    assert "dom_jaccard_too_high" in res_mh.reasons

    # 6. File path and RGBA image inputs work cleanly in compute_phash64.
    img_path = tmp_path / "sample.png"
    bench_img.convert("RGBA").save(img_path, format="PNG")
    assert hamming_distance(bench_hash, compute_phash64(img_path)) == 0

    # 7. Edge-case HTML trigrams (empty, 1-tag, 2-tag).
    assert extract_dom_tag_trigrams("") == set()
    assert extract_dom_tag_trigrams("<p>Solo</p>") == {"p"}
    assert extract_dom_tag_trigrams("<div><p>Pair</p></div>") == {"div>p"}
