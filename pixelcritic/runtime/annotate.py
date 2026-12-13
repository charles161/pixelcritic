# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Bounding-box screenshot annotation and region pixel-MAE verification."""

from __future__ import annotations

import io
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SEVERITY_COLORS: dict[str, str] = {
    "critical": "#dc2626",
    "major": "#ea580c",
    "minor": "#ca8a04",
}

_FALLBACK_COLOR = "#ea580c"

_CANDIDATE_FONTS: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {hex_color!r}")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
    )


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    channels = []
    for c in rgb:
        s = c / 255.0
        channels.append(s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _pick_pill_text_color(bg_rgb: tuple[int, int, int]) -> tuple[int, int, int, int]:
    bg_lum = _relative_luminance(bg_rgb)
    white_lum = 1.0
    dark_rgb = (17, 24, 39)
    dark_lum = _relative_luminance(dark_rgb)
    contrast_white = (white_lum + 0.05) / (bg_lum + 0.05)
    contrast_dark = (bg_lum + 0.05) / (dark_lum + 0.05)
    if contrast_white >= contrast_dark:
        return (255, 255, 255, 255)
    return (dark_rgb[0], dark_rgb[1], dark_rgb[2], 255)


def _load_label_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in _CANDIDATE_FONTS:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _unwrap_enum(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _get_field(defect: dict[str, Any] | Any, key: str, default: Any = None) -> Any:
    if isinstance(defect, dict):
        raw = defect.get(key, default)
    else:
        raw = getattr(defect, key, default)
    return _unwrap_enum(raw)


def _validate_bbox_1000(bbox_1000: Sequence[int | float]) -> tuple[float, float, float, float]:
    if len(bbox_1000) != 4:
        raise ValueError(f"bbox_1000 must have 4 coordinates, got {len(bbox_1000)}")
    x1, y1, x2, y2 = (float(v) for v in bbox_1000)
    if not (0.0 <= x1 < x2 <= 1000.0 and 0.0 <= y1 < y2 <= 1000.0):
        raise ValueError(
            f"bbox_1000 must satisfy 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000; got {bbox_1000!r}"
        )
    return x1, y1, x2, y2


def _norm_bbox_to_pixels(
    bbox_1000: Sequence[int | float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = _validate_bbox_1000(bbox_1000)
    px1 = max(0, min(width - 1, int(round(x1 / 1000.0 * width))))
    py1 = max(0, min(height - 1, int(round(y1 / 1000.0 * height))))
    px2 = max(px1 + 1, min(width, int(round(x2 / 1000.0 * width))))
    py2 = max(py1 + 1, min(height, int(round(y2 / 1000.0 * height))))
    return px1, py1, px2, py2


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def annotate_image(
    image_bytes: bytes,
    defects: Sequence[dict[str, Any] | Any],
    output_path: str | Path | None = None,
    viewport_filter: str | None = None,
) -> bytes:
    """Draw severity-coded bounding boxes and clamped label pills on a screenshot.

    Args:
        image_bytes: Input PNG, JPEG, or WebP screenshot bytes.
        defects: Sequence of defect dicts or objects exposing ``bbox_1000``,
            ``category``, ``severity``, ``id``, and optional ``viewport``.
        output_path: Optional filesystem path to write the annotated PNG bytes.
        viewport_filter: If set, skips defects whose explicit ``viewport`` does
            not match this value.

    Returns:
        PNG-encoded bytes of the annotated image with identical ``(W, H)``.
    """
    base = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    width, height = base.size

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    fill_draw = ImageDraw.Draw(overlay)

    font_size = max(11, min(15, int(round(height * 0.022))))
    font = _load_label_font(font_size)
    border_w = 3 if min(width, height) >= 320 else 2
    pad_x = 6
    pad_y = 3

    filtered: list[tuple[int, dict[str, Any] | Any]] = []
    for idx, defect in enumerate(defects, start=1):
        vp = _get_field(defect, "viewport", None)
        if viewport_filter is not None and vp is not None and str(vp) != viewport_filter:
            continue
        filtered.append((idx, defect))

    # First pass: draw translucent region fills and crisp borders.
    parsed_items: list[tuple[tuple[int, int, int, int], tuple[int, int, int], str]] = []
    for idx, defect in filtered:
        raw_bbox = _get_field(defect, "bbox_1000", None)
        if raw_bbox is None:
            continue
        px1, py1, px2, py2 = _norm_bbox_to_pixels(raw_bbox, width, height)
        severity = str(_get_field(defect, "severity", "major") or "major").lower()
        color_hex = SEVERITY_COLORS.get(severity, _FALLBACK_COLOR)
        rgb = _hex_to_rgb(color_hex)

        defect_id = str(_get_field(defect, "id", f"d{idx}") or f"d{idx}")
        category = str(_get_field(defect, "category", "defect") or "defect")
        label = f"{defect_id}: {category}"

        rx2 = max(px1, min(width - 1, px2 - 1))
        ry2 = max(py1, min(height - 1, py2 - 1))

        fill_draw.rectangle([px1, py1, rx2, ry2], fill=(rgb[0], rgb[1], rgb[2], 32))
        parsed_items.append(((px1, py1, rx2, ry2), rgb, label))

    composed = Image.alpha_composite(base, overlay)
    draw = ImageDraw.Draw(composed)

    for (px1, py1, rx2, ry2), rgb, _ in parsed_items:
        # Subtle high-contrast outer hairline so borders pop on any surface.
        outer_x1 = max(0, px1 - 1)
        outer_y1 = max(0, py1 - 1)
        outer_x2 = min(width - 1, rx2 + 1)
        outer_y2 = min(height - 1, ry2 + 1)
        draw.rectangle([outer_x1, outer_y1, outer_x2, outer_y2], outline=(15, 23, 42, 180), width=1)
        draw.rectangle([px1, py1, rx2, ry2], outline=(rgb[0], rgb[1], rgb[2], 255), width=border_w)

    # Second pass: draw legible label pills clamped strictly inside [0, width) x [0, height).
    placed_pills: list[tuple[int, int, int, int]] = []
    for (px1, py1, rx2, ry2), rgb, label in parsed_items:
        text_to_draw = label
        tb = draw.textbbox((0, 0), text_to_draw, font=font)
        text_w = tb[2] - tb[0]
        text_h = tb[3] - tb[1]

        # Truncate gracefully if an extremely narrow image cannot fit the full label.
        max_text_w = max(8, width - 2 * pad_x - 2)
        if text_w > max_text_w:
            while len(text_to_draw) > 4:
                text_to_draw = text_to_draw[:-2] + "…"
                tb = draw.textbbox((0, 0), text_to_draw, font=font)
                text_w = tb[2] - tb[0]
                text_h = tb[3] - tb[1]
                if text_w <= max_text_w:
                    break

        pill_w = min(width, text_w + 2 * pad_x)
        pill_h = min(height, text_h + 2 * pad_y)

        # Prefer above the box; flip inside the top of the box if near y=0.
        pref_y = py1 - pill_h - 2
        if pref_y < 0:
            pref_y = py1 + 2

        pill_x1 = max(0, min(width - pill_w, px1))
        pill_y1 = max(0, min(height - pill_h, pref_y))
        candidate = (pill_x1, pill_y1, pill_x1 + pill_w, pill_y1 + pill_h)

        # Nudge vertically if overlapping a previously placed label pill.
        for _ in range(6):
            if not any(_rects_overlap(candidate, prev) for prev in placed_pills):
                break
            next_y = candidate[3] + 2
            if next_y + pill_h <= height:
                pill_y1 = next_y
            else:
                alt_y = max(0, candidate[1] - pill_h - 2)
                if alt_y == candidate[1]:
                    break
                pill_y1 = alt_y
            candidate = (pill_x1, pill_y1, pill_x1 + pill_w, pill_y1 + pill_h)

        placed_pills.append(candidate)
        pill_rect = [
            candidate[0],
            candidate[1],
            max(candidate[0], candidate[2] - 1),
            max(candidate[1], candidate[3] - 1),
        ]
        draw.rounded_rectangle(
            pill_rect,
            radius=4,
            fill=(rgb[0], rgb[1], rgb[2], 245),
            outline=(15, 23, 42, 160),
            width=1,
        )
        text_color = _pick_pill_text_color(rgb)
        text_x = candidate[0] + pad_x - tb[0]
        text_y = candidate[1] + pad_y - tb[1]
        draw.text((text_x, text_y), text_to_draw, fill=text_color, font=font)

    out_rgb = composed.convert("RGB")
    buf = io.BytesIO()
    out_rgb.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(png_bytes)

    return png_bytes


def compute_bbox_mae(
    img_a_bytes: bytes,
    img_b_bytes: bytes,
    bbox_1000: tuple[int, int, int, int] | Sequence[int],
) -> float:
    """Compute Mean Absolute Error (0..255 RGB scale) inside a normalized ``bbox_1000`` crop.

    Used to confirm synthetic fault mutations visibly change rendered pixels
    (e.g. ``MAE > 3.5``) inside the target bounding box.
    """
    _validate_bbox_1000(bbox_1000)
    img_a = Image.open(io.BytesIO(img_a_bytes)).convert("RGB")
    img_b = Image.open(io.BytesIO(img_b_bytes)).convert("RGB")

    if img_a.size != img_b.size:
        raise ValueError(
            f"Image dimensions must match for bbox MAE comparison; got {img_a.size} vs {img_b.size}"
        )

    width, height = img_a.size
    px1, py1, px2, py2 = _norm_bbox_to_pixels(bbox_1000, width, height)

    crop_a = np.asarray(img_a.crop((px1, py1, px2, py2)), dtype=np.float32)
    crop_b = np.asarray(img_b.crop((px1, py1, px2, py2)), dtype=np.float32)
    return float(np.mean(np.abs(crop_a - crop_b)))
