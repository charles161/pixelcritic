"""Exact 14-class PixelCritic defect and anti-slop taxonomy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

Severity = Literal["critical", "major", "minor"]
CategoryGroup = Literal["structural_a11y", "craft_anti_slop"]
ViewportScope = Literal["desktop", "mobile"]

SEVERITY_RANK: dict[Severity, int] = {
    "critical": 0,
    "major": 1,
    "minor": 2,
}


class DefectCategory(str, Enum):
    """Canonical 14 defect classes (10 structural/a11y + 4 craft/anti-slop)."""

    # Group A: Deterministic Structural & Accessibility (10 classes)
    HORIZONTAL_OVERFLOW = "horizontal_overflow"
    TEXT_CLIPPING_TRUNCATION = "text_clipping_truncation"
    ELEMENT_OVERLAP_COLLISION = "element_overlap_collision"
    WCAG_CONTRAST_FAIL = "wcag_contrast_fail"
    TOUCH_TARGET_UNDER_44PX = "touch_target_under_44px"
    NAV_WRAP_BREAK = "nav_wrap_break"
    Z_INDEX_OCCLUSION = "z_index_occlusion"
    BROKEN_OR_UNMATTED_IMAGE = "broken_or_unmatted_image"
    BASELINE_GRID_MISALIGNMENT = "baseline_grid_misalignment"
    VIEWPORT_CTA_BELOW_FOLD_OR_CUT = "viewport_cta_below_fold_or_cut"

    # Group B: Calibrated Craft & Anti-Slop (4 classes)
    AI_SLOP_CARD_OR_BADGE_CONFETTI = "ai_slop_card_or_badge_confetti"
    TYPOGRAPHY_HIERARCHY_COLLAPSE = "typography_hierarchy_collapse"
    CRAMPED_SPACING_OR_DEAD_VOID = "cramped_spacing_or_dead_void"
    MATERIAL_OR_PALETTE_CLASH = "material_or_palette_clash"


DefectCategoryLiteral = Literal[
    "horizontal_overflow",
    "text_clipping_truncation",
    "element_overlap_collision",
    "wcag_contrast_fail",
    "touch_target_under_44px",
    "nav_wrap_break",
    "z_index_occlusion",
    "broken_or_unmatted_image",
    "baseline_grid_misalignment",
    "viewport_cta_below_fold_or_cut",
    "ai_slop_card_or_badge_confetti",
    "typography_hierarchy_collapse",
    "cramped_spacing_or_dead_void",
    "material_or_palette_clash",
]


@dataclass(frozen=True)
class CategorySpec:
    """Immutable metadata for a single PixelCritic defect category."""

    id: DefectCategoryLiteral
    group: CategoryGroup
    default_severity: Severity
    viewports: tuple[ViewportScope, ...]
    forma_gates: tuple[str, ...]
    allows_decorative_hide: bool = False
    description: str = ""


_SPECS: tuple[CategorySpec, ...] = (
    # Group A: structural_a11y (10 classes)
    CategorySpec(
        id="horizontal_overflow",
        group="structural_a11y",
        default_severity="critical",
        viewports=("desktop", "mobile"),
        forma_gates=("horizontal_overflow",),
        allows_decorative_hide=False,
        description=(
            "Document scrollWidth exceeds viewport width with one or more visible "
            "elements extending beyond the right viewport boundary."
        ),
    ),
    CategorySpec(
        id="text_clipping_truncation",
        group="structural_a11y",
        default_severity="major",
        viewports=("desktop", "mobile"),
        forma_gates=("text_clipping", "overflow_clip_truncation"),
        allows_decorative_hide=False,
        description=(
            "Visible text block, heading, button, or input is unintentionally clipped "
            "by overflow:hidden/clip with scrollWidth or scrollHeight exceeding client bounds."
        ),
    ),
    CategorySpec(
        id="element_overlap_collision",
        group="structural_a11y",
        default_severity="critical",
        viewports=("desktop", "mobile"),
        forma_gates=("element_overlap", "sibling_collision"),
        allows_decorative_hide=False,
        description=(
            "Two visible non-ancestor content elements intersect significantly (>12% of "
            "smaller area and >=8px on both axes), causing unreadable collision."
        ),
    ),
    CategorySpec(
        id="wcag_contrast_fail",
        group="structural_a11y",
        default_severity="critical",
        viewports=("desktop", "mobile"),
        forma_gates=("wcag_contrast_aa",),
        allows_decorative_hide=False,
        description=(
            "Alpha-blended foreground-to-background contrast ratio falls below WCAG AA "
            "thresholds (4.5:1 for normal text or 3.0:1 for large text)."
        ),
    ),
    CategorySpec(
        id="touch_target_under_44px",
        group="structural_a11y",
        default_severity="major",
        viewports=("mobile",),
        forma_gates=("mobile_touch_target_size",),
        allows_decorative_hide=False,
        description=(
            "Mobile-primary interactive control (button, link, input, tab) has rendered "
            "width or height below the 44x44px WCAG 2.5.5 / Apple HIG touch target floor."
        ),
    ),
    CategorySpec(
        id="nav_wrap_break",
        group="structural_a11y",
        default_severity="major",
        viewports=("desktop", "mobile"),
        forma_gates=("nav_single_row", "nav_pill_no_wrap"),
        allows_decorative_hide=False,
        description=(
            "Top navigation bar or tab strip wraps unintentionally onto multiple rows, "
            "breaks short pill labels across lines, or inflates nav height excessively."
        ),
    ),
    CategorySpec(
        id="z_index_occlusion",
        group="structural_a11y",
        default_severity="critical",
        viewports=("desktop", "mobile"),
        forma_gates=("sticky_header_occlusion", "fixed_bar_clearance"),
        allows_decorative_hide=False,
        description=(
            "A fixed, sticky, or high z-index overlay occludes interactive controls or "
            "primary content so hit-testing hits the occluder instead of the target."
        ),
    ),
    CategorySpec(
        id="broken_or_unmatted_image",
        group="structural_a11y",
        default_severity="critical",
        viewports=("desktop", "mobile"),
        forma_gates=("broken_images", "image_aspect_ratio", "unmatted_cutout_seam"),
        allows_decorative_hide=False,
        description=(
            "Visible image fails to load (naturalWidth == 0), renders with severe aspect "
            "distortion (>35%), or displays an unmatted solid box seam on a contrasting surface."
        ),
    ),
    CategorySpec(
        id="baseline_grid_misalignment",
        group="structural_a11y",
        default_severity="minor",
        viewports=("desktop", "mobile"),
        forma_gates=("baseline_alignment", "icon_label_vertical_center"),
        allows_decorative_hide=False,
        description=(
            "Sibling cards, form controls, nav items, or icon-label pairs drift off "
            "their shared baseline or alignment axis by a noticeable ragged offset."
        ),
    ),
    CategorySpec(
        id="viewport_cta_below_fold_or_cut",
        group="structural_a11y",
        default_severity="major",
        viewports=("desktop", "mobile"),
        forma_gates=("hero_cta_above_fold",),
        allows_decorative_hide=False,
        description=(
            "Primary hero call-to-action or mobile primary action bar is sliced across "
            "the viewport fold boundary or pushed completely below the fold."
        ),
    ),
    # Group B: craft_anti_slop (4 classes)
    CategorySpec(
        id="ai_slop_card_or_badge_confetti",
        group="craft_anti_slop",
        default_severity="major",
        viewports=("desktop", "mobile"),
        forma_gates=(
            "neon_glow_spam",
            "purple_ai_gradient",
            "emoji_card_boilerplate",
            "ai_micro_label_confetti",
            "nested_card_depth",
            "accent_border_stripe",
            "boxed_button_soup",
        ),
        allows_decorative_hide=True,
        description=(
            "Generic AI-slop visual clutter including neon purple glow halos, decorative "
            "micro-label badge confetti, thick colored left accent stripes, or nested card soup."
        ),
    ),
    CategorySpec(
        id="typography_hierarchy_collapse",
        group="craft_anti_slop",
        default_severity="major",
        viewports=("desktop", "mobile"),
        forma_gates=(
            "heading_body_scale",
            "body_font_size",
            "body_line_height",
            "font_family_cap",
            "type_scale_consistency",
            "cramped_body_tracking",
            "ai_mono_caps_addiction",
        ),
        allows_decorative_hide=False,
        description=(
            "Collapsed heading-to-body scale, unreadable body font size or line-height, "
            "cramped negative body tracking, or clashing multi-font sprawl."
        ),
    ),
    CategorySpec(
        id="cramped_spacing_or_dead_void",
        group="craft_anti_slop",
        default_severity="major",
        viewports=("desktop", "mobile"),
        forma_gates=("container_padding_floor", "above_fold_density_balance"),
        allows_decorative_hide=False,
        description=(
            "Suffocated container padding/gaps causing cramped density, or an unmotivated "
            "dead vertical void (>48% fold height) pushing core content apart."
        ),
    ),
    CategorySpec(
        id="material_or_palette_clash",
        group="craft_anti_slop",
        default_severity="major",
        viewports=("desktop", "mobile"),
        forma_gates=(
            "material_register_clash",
            "no_default_blue_cta_clash",
            "no_overdark_photo_scrim",
            "no_blueprint_grid_slop",
            "neumorphic_emboss_slop",
        ),
        allows_decorative_hide=False,
        description=(
            "Clashing surface materials or palette registers such as unframed black slabs "
            "on warm paper, default blue CTAs on earth palettes, heavy dark scrims, or blueprint grids."
        ),
    ),
)

TAXONOMY: dict[str, CategorySpec] = {spec.id: spec for spec in _SPECS}
ALL_CATEGORIES: tuple[str, ...] = tuple(spec.id for spec in _SPECS)
STRUCTURAL_CATEGORIES: tuple[str, ...] = tuple(
    spec.id for spec in _SPECS if spec.group == "structural_a11y"
)
CRAFT_CATEGORIES: tuple[str, ...] = tuple(
    spec.id for spec in _SPECS if spec.group == "craft_anti_slop"
)

# Enforce compile-time structural invariants on module import.
assert len(ALL_CATEGORIES) == 14
assert len(STRUCTURAL_CATEGORIES) == 10
assert len(CRAFT_CATEGORIES) == 4
assert tuple(c.value for c in DefectCategory) == ALL_CATEGORIES


def get_category_spec(category: str | DefectCategory) -> CategorySpec:
    """Return the immutable CategorySpec for a category ID or enum member."""
    key = category.value if isinstance(category, DefectCategory) else category
    if key not in TAXONOMY:
        raise KeyError(f"Unknown PixelCritic defect category: {category!r}")
    return TAXONOMY[key]


def is_valid_category(category: str) -> bool:
    """Return True iff the string is one of the 14 canonical defect categories."""
    return category in TAXONOMY


def allows_decorative_hide(category: str | DefectCategory) -> bool:
    """Return True iff the category permits hiding purely decorative slop elements."""
    return get_category_spec(category).allows_decorative_hide


__all__ = [
    "ALL_CATEGORIES",
    "CRAFT_CATEGORIES",
    "CategoryGroup",
    "CategorySpec",
    "DefectCategory",
    "DefectCategoryLiteral",
    "SEVERITY_RANK",
    "STRUCTURAL_CATEGORIES",
    "Severity",
    "TAXONOMY",
    "ViewportScope",
    "allows_decorative_hide",
    "get_category_spec",
    "is_valid_category",
]
