"""Tests for the 14-class PixelCritic defect & anti-slop taxonomy."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import get_args

import pytest

import pixelcritic
from pixelcritic.taxonomy import (
    ALL_CATEGORIES,
    CRAFT_CATEGORIES,
    SEVERITY_RANK,
    STRUCTURAL_CATEGORIES,
    TAXONOMY,
    CategorySpec,
    DefectCategory,
    DefectCategoryLiteral,
    Severity,
    allows_decorative_hide,
    get_category_spec,
    is_valid_category,
)

EXPECTED_STRUCTURAL = (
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
)

EXPECTED_CRAFT = (
    "ai_slop_card_or_badge_confetti",
    "typography_hierarchy_collapse",
    "cramped_spacing_or_dead_void",
    "material_or_palette_clash",
)

EXPECTED_DEFAULT_SEVERITIES = {
    "horizontal_overflow": "critical",
    "text_clipping_truncation": "major",
    "element_overlap_collision": "critical",
    "wcag_contrast_fail": "critical",
    "touch_target_under_44px": "major",
    "nav_wrap_break": "major",
    "z_index_occlusion": "critical",
    "broken_or_unmatted_image": "critical",
    "baseline_grid_misalignment": "minor",
    "viewport_cta_below_fold_or_cut": "major",
    "ai_slop_card_or_badge_confetti": "major",
    "typography_hierarchy_collapse": "major",
    "cramped_spacing_or_dead_void": "major",
    "material_or_palette_clash": "major",
}


def test_package_version_exported() -> None:
    assert pixelcritic.__version__ == "0.1.0"


def test_exact_14_categories_and_group_split() -> None:
    assert len(ALL_CATEGORIES) == 14
    assert len(STRUCTURAL_CATEGORIES) == 10
    assert len(CRAFT_CATEGORIES) == 4
    assert STRUCTURAL_CATEGORIES == EXPECTED_STRUCTURAL
    assert CRAFT_CATEGORIES == EXPECTED_CRAFT
    assert ALL_CATEGORIES == EXPECTED_STRUCTURAL + EXPECTED_CRAFT
    assert len(set(ALL_CATEGORIES)) == 14


def test_enum_and_literal_match_taxonomy_keys() -> None:
    enum_values = tuple(c.value for c in DefectCategory)
    literal_values = get_args(DefectCategoryLiteral)
    assert enum_values == ALL_CATEGORIES
    assert literal_values == ALL_CATEGORIES
    assert tuple(TAXONOMY.keys()) == ALL_CATEGORIES


def test_severity_rank_ordering() -> None:
    assert get_args(Severity) == ("critical", "major", "minor")
    assert SEVERITY_RANK == {"critical": 0, "major": 1, "minor": 2}
    assert SEVERITY_RANK["critical"] < SEVERITY_RANK["major"] < SEVERITY_RANK["minor"]


def test_category_specs_metadata_and_immutability() -> None:
    for cat_id, expected_sev in EXPECTED_DEFAULT_SEVERITIES.items():
        spec = TAXONOMY[cat_id]
        assert isinstance(spec, CategorySpec)
        assert spec.id == cat_id
        assert spec.default_severity == expected_sev
        assert spec.description.strip() != ""
        assert len(spec.viewports) >= 1
        assert all(vp in ("desktop", "mobile") for vp in spec.viewports)
        assert isinstance(spec.forma_gates, tuple)

        if cat_id in EXPECTED_STRUCTURAL:
            assert spec.group == "structural_a11y"
        else:
            assert spec.group == "craft_anti_slop"

    # Touch target is mobile-primary.
    assert TAXONOMY["touch_target_under_44px"].viewports == ("mobile",)

    # Only ai_slop_card_or_badge_confetti permits decorative hiding.
    for cat_id in ALL_CATEGORIES:
        expected_hide = cat_id == "ai_slop_card_or_badge_confetti"
        assert TAXONOMY[cat_id].allows_decorative_hide is expected_hide
        assert allows_decorative_hide(cat_id) is expected_hide

    # CategorySpec must be frozen.
    with pytest.raises(FrozenInstanceError):
        TAXONOMY["horizontal_overflow"].default_severity = "minor"  # type: ignore[misc]


def test_taxonomy_helpers() -> None:
    assert is_valid_category("wcag_contrast_fail") is True
    assert is_valid_category("not_a_category") is False
    spec = get_category_spec(DefectCategory.WCAG_CONTRAST_FAIL)
    assert spec.id == "wcag_contrast_fail"
    assert get_category_spec("wcag_contrast_fail") == spec
    with pytest.raises(KeyError):
        get_category_spec("unknown_bug")
