# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

from __future__ import annotations

import io
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pixelcritic.runtime.annotate import (
    SEVERITY_COLORS,
    annotate_image,
    compute_bbox_mae,
)


def _make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (width, height), rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _SeverityEnum(str, Enum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


@dataclass
class _MockDefect:
    id: str
    category: str
    severity: _SeverityEnum
    bbox_1000: tuple[int, int, int, int]
    viewport: str = "desktop"


def test_annotate_draws_severity_boxes_for_dicts_and_objects(tmp_path: Path) -> None:
    base = _make_solid_png(896, 560, (245, 245, 245))
    defects = [
        {
            "id": "d1",
            "category": "wcag_contrast_fail",
            "severity": "critical",
            "viewport": "desktop",
            "bbox_1000": [100, 150, 350, 300],
        },
        _MockDefect(
            id="d2",
            category="text_clipping_truncation",
            severity=_SeverityEnum.MAJOR,
            bbox_1000=(450, 200, 750, 380),
            viewport="desktop",
        ),
        {
            "id": "d3",
            "category": "baseline_grid_misalignment",
            "severity": "minor",
            "viewport": "desktop",
            "bbox_1000": [120, 420, 420, 520],
        },
    ]

    out_file = tmp_path / "nested" / "annotated.png"
    annotated_bytes = annotate_image(base, defects, output_path=out_file)

    assert out_file.exists()
    assert out_file.read_bytes() == annotated_bytes

    annotated = Image.open(io.BytesIO(annotated_bytes))
    assert annotated.format == "PNG"
    assert annotated.size == (896, 560)

    # Check exact border color presence near each drawn box's top border.
    arr = np.asarray(annotated.convert("RGB"))

    def _has_rgb_near(rgb_hex: str, x1_n: int, y1_n: int, x2_n: int, y2_n: int) -> bool:
        target = np.array(
            [int(rgb_hex[1:3], 16), int(rgb_hex[3:5], 16), int(rgb_hex[5:7], 16)],
            dtype=np.int16,
        )
        px1 = max(0, int(round(x1_n / 1000 * 896)) - 4)
        py1 = max(0, int(round(y1_n / 1000 * 560)) - 4)
        px2 = min(896, int(round(x2_n / 1000 * 896)) + 4)
        py2 = min(560, int(round(y2_n / 1000 * 560)) + 4)
        patch = arr[py1:py2, px1:px2].astype(np.int16)
        dist = np.abs(patch - target).max(axis=-1)
        return bool((dist <= 4).any())

    assert _has_rgb_near(SEVERITY_COLORS["critical"], 100, 150, 350, 300)
    assert _has_rgb_near(SEVERITY_COLORS["major"], 450, 200, 750, 380)
    assert _has_rgb_near(SEVERITY_COLORS["minor"], 120, 420, 420, 520)


def test_annotate_clamps_labels_at_top_and_right_edges() -> None:
    base = _make_solid_png(400, 300, (255, 255, 255))
    edge_defects = [
        # Touches very top-left edge: label above would be y < 0, must clamp inside canvas.
        {
            "id": "d1",
            "category": "horizontal_overflow",
            "severity": "critical",
            "bbox_1000": [0, 0, 120, 80],
        },
        # Touches far right-top edge: long label must shift left so it never clips off-canvas.
        {
            "id": "d2",
            "category": "viewport_cta_below_fold_or_cut",
            "severity": "major",
            "bbox_1000": [920, 0, 1000, 100],
        },
        # Touches far bottom-right edge.
        {
            "id": "d3",
            "category": "ai_slop_card_or_badge_confetti",
            "severity": "minor",
            "bbox_1000": [880, 900, 1000, 1000],
        },
    ]

    result_bytes = annotate_image(base, edge_defects)
    img = Image.open(io.BytesIO(result_bytes)).convert("RGB")
    assert img.size == (400, 300)

    arr = np.asarray(img)
    # Top-left box region (0..48, 0..24) must have red pixels drawn inside canvas.
    top_left_nonwhite = (arr[0:60, 0:220] < 240).any(axis=-1).sum()
    assert top_left_nonwhite > 100

    # Right-edge label pill must have shifted leftward so the orange pill occupies
    # pixels strictly inside x < 400 (including pixels left of x=368 where box begins).
    orange = np.array([0xEA, 0x58, 0x0C], dtype=np.int16)
    top_strip = arr[0:50, 150:368].astype(np.int16)
    orange_shifted_left = (np.abs(top_strip - orange).max(axis=-1) <= 6).sum()
    assert orange_shifted_left > 80


def test_annotate_viewport_filter_and_empty_defects() -> None:
    base = _make_solid_png(392, 840, (240, 244, 248))
    defects = [
        {
            "id": "d1",
            "category": "horizontal_overflow",
            "severity": "critical",
            "viewport": "desktop",
            "bbox_1000": [100, 100, 500, 300],
        },
        {
            "id": "d2",
            "category": "touch_target_under_44px",
            "severity": "major",
            "viewport": "mobile",
            "bbox_1000": [100, 500, 400, 620],
        },
    ]

    # Filtering for mobile must NOT draw the desktop defect box at y=100..300.
    mobile_out = annotate_image(base, defects, viewport_filter="mobile")
    assert compute_bbox_mae(base, mobile_out, (100, 100, 500, 300)) == 0.0
    assert compute_bbox_mae(base, mobile_out, (100, 500, 400, 620)) > 2.0

    # Empty defects produces byte-faithful visual content.
    clean_out = annotate_image(base, [])
    assert compute_bbox_mae(base, clean_out, (0, 0, 1000, 1000)) == 0.0


def test_compute_bbox_mae_exactness_and_validation() -> None:
    img_a = _make_solid_png(400, 400, (10, 20, 30))
    assert compute_bbox_mae(img_a, img_a, (0, 0, 1000, 1000)) == 0.0
    assert compute_bbox_mae(img_a, img_a, (250, 250, 750, 750)) == 0.0

    # Paint a bright white patch ONLY in [250..750, 250..750] (pixel [100..300, 100..300]).
    canvas = Image.new("RGB", (400, 400), (10, 20, 30))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([100, 100, 299, 299], fill=(210, 220, 230))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    img_b = buf.getvalue()

    # Exact delta in every channel is +200.0 inside [250..750, 250..750].
    mae_inside = compute_bbox_mae(img_a, img_b, (250, 250, 750, 750))
    assert mae_inside == pytest.approx(200.0, abs=0.5)
    assert mae_inside > 20.0

    # Outside the mutated region must remain exact 0.0.
    mae_outside = compute_bbox_mae(img_a, img_b, (0, 0, 200, 200))
    assert mae_outside == 0.0

    # Validation errors on illegal bboxes or mismatched sizes.
    with pytest.raises(ValueError):
        compute_bbox_mae(img_a, img_b, (500, 100, 400, 300))
    with pytest.raises(ValueError):
        compute_bbox_mae(img_a, img_b, (-10, 0, 200, 200))
    with pytest.raises(ValueError):
        compute_bbox_mae(img_a, img_b, (0, 0, 1001, 200))

    other_size = _make_solid_png(200, 200, (10, 20, 30))
    with pytest.raises(ValueError):
        compute_bbox_mae(img_a, other_size, (0, 0, 500, 500))
