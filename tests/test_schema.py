"""Tests for strict Pydantic v2 PixelCritic I/O schema, parser, and GBNF grammar."""

from __future__ import annotations

import json
import re

import pytest
from pydantic import ValidationError

from pixelcritic.schema import (
    AuditScores,
    CSSPatch,
    DefectItem,
    ParsedModelResponse,
    PixelCriticOutput,
    build_gbnf_grammar,
    parse_model_output,
)
from pixelcritic.taxonomy import ALL_CATEGORIES


def _make_defect(
    *,
    defect_id: str = "d1",
    category: str = "wcag_contrast_fail",
    severity: str = "critical",
    viewport: str = "desktop",
    bbox: tuple[int, int, int, int] = (100, 20, 300, 60),
    selector: str = "header > nav > a.cta-btn",
    explanation: str = "CTA text contrast 2.48:1 fails WCAG AA 4.5:1.",
    patch_selector: str | None = None,
    declarations: dict[str, str] | None = None,
) -> DefectItem:
    return DefectItem(
        id=defect_id,
        category=category,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        viewport=viewport,  # type: ignore[arg-type]
        bbox_1000=bbox,
        selector=selector,
        explanation=explanation,
        css_patch=CSSPatch(
            selector=patch_selector or selector,
            declarations=declarations or {"color": "#ffffff", "background-color": "#111827"},
        ),
    )


class TestCSSPatch:
    def test_valid_css_patch_and_rule_rendering(self) -> None:
        patch = CSSPatch(
            selector=" header > nav > a.cta-btn ",
            declarations={"color": " #ffffff ", "background-color": "#111827"},
        )
        assert patch.selector == "header > nav > a.cta-btn"
        assert patch.declarations == {"color": "#ffffff", "background-color": "#111827"}
        assert patch.to_css_rule(important=True) == (
            "header > nav > a.cta-btn { color: #ffffff !important; "
            "background-color: #111827 !important; }"
        )
        assert patch.to_css_rule(important=False) == (
            "header > nav > a.cta-btn { color: #ffffff; background-color: #111827; }"
        )

    def test_to_css_rule_does_not_duplicate_important(self) -> None:
        patch = CSSPatch(
            selector=".cta-btn",
            declarations={"color": "#ffffff !important"},
        )
        assert patch.to_css_rule(important=True) == ".cta-btn { color: #ffffff !important; }"

    def test_scoped_selectors_with_body_or_html_ancestor_allowed(self) -> None:
        patch = CSSPatch(
            selector="body > main.hero h1",
            declarations={"font-size": "48px"},
        )
        assert patch.selector == "body > main.hero h1"

        patch2 = CSSPatch(
            selector='[data-testid="hero-cta"]',
            declarations={"min-height": "44px"},
        )
        assert patch2.selector == '[data-testid="hero-cta"]'

    @pytest.mark.parametrize(
        "bad_selector",
        [
            "",
            "   ",
            "*",
            "html",
            "HTML",
            "body",
            ":root",
            "html, *",
            "body *",
            "body > *",
            "html > *",
            "*, *",
            "html, body",
            ".card, *",
            ".card, body",
            "@import url(x)",
            "a { color: red }",
            "a } body {",
            "a; color: red",
            "a[href='javascript:alert(1)']",
            "a url(https://evil.example/x.css)",
            "a url(http://evil.example/x.css)",
            "div expression(alert(1))",
            "div <script>alert(1)</script>",
            "div </style>",
        ],
    )
    def test_rejects_global_wipeout_and_unsafe_selectors(self, bad_selector: str) -> None:
        with pytest.raises(ValidationError):
            CSSPatch(selector=bad_selector, declarations={"color": "#111111"})

    @pytest.mark.parametrize(
        "bad_decls",
        [
            {},  # empty
            {f"prop-{i}": "1px" for i in range(7)},  # > 6 declarations
            {"123invalid": "1px"},  # invalid CSS property name
            {"color; background": "#000"},  # invalid CSS property name
            {"color": ""},  # empty value
            {"color": "   "},  # whitespace value
            {"background": "url(https://evil.example/a.png)"},
            {"background": "url( 'http://evil.example/a.png' )"},
            {"background": "url(/**/https://evil.example/a.png)"},
            {"width": "expression(alert(1))"},
            {"width": "expr/**/ession(1)"},
            {"content": "@import url(a.css)"},
            {"background": "javascript:alert(1)"},
            {"color": "#fff </style><script>x</script>"},
            {"color": "#fff; display: none"},
            {"color": "#fff } .x { color: red"},
        ],
    )
    def test_rejects_invalid_or_unsafe_declarations(self, bad_decls: dict[str, str]) -> None:
        with pytest.raises(ValidationError):
            CSSPatch(selector=".hero-title", declarations=bad_decls)

    def test_allows_css_custom_properties_and_up_to_six_declarations(self) -> None:
        patch = CSSPatch(
            selector=".card",
            declarations={
                "--card-gap": "20px",
                "padding": "24px",
                "gap": "16px",
                "color": "#111827",
                "background-color": "#ffffff",
                "max-width": "100%",
            },
        )
        assert len(patch.declarations) == 6

    def test_rejects_case_insensitive_duplicate_standard_css_properties(self) -> None:
        with pytest.raises(ValidationError):
            CSSPatch(
                selector=".hero-title",
                declarations={"color": "#111111", "COLOR": "#222222"},
            )
        # CSS custom properties are case-sensitive per spec.
        patch = CSSPatch(
            selector=".hero-title",
            declarations={"--Accent": "#111111", "--accent": "#222222"},
        )
        assert len(patch.declarations) == 2


class TestDefectItem:
    def test_valid_defect_item(self) -> None:
        item = _make_defect()
        assert item.id == "d1"
        assert item.bbox_1000 == (100, 20, 300, 60)

    @pytest.mark.parametrize("bad_id", ["d0", "d7", "1", "defect1", ""])
    def test_rejects_invalid_defect_ids(self, bad_id: str) -> None:
        with pytest.raises(ValidationError):
            _make_defect(defect_id=bad_id)

    @pytest.mark.parametrize(
        "bad_bbox",
        [
            (-1, 0, 100, 100),
            (0, -1, 100, 100),
            (0, 0, 1001, 100),
            (0, 0, 100, 1001),
            (100, 10, 100, 50),  # x1 == x2
            (200, 10, 100, 50),  # x1 > x2
            (10, 50, 100, 50),  # y1 == y2
            (10, 80, 100, 50),  # y1 > y2
        ],
    )
    def test_rejects_invalid_bbox_1000(self, bad_bbox: tuple[int, int, int, int]) -> None:
        with pytest.raises(ValidationError):
            _make_defect(bbox=bad_bbox)

    def test_rejects_empty_or_overlong_explanation(self) -> None:
        with pytest.raises(ValidationError):
            _make_defect(explanation="   ")
        with pytest.raises(ValidationError):
            _make_defect(explanation="x" * 401)

    @pytest.mark.parametrize(
        "vanish_decl",
        [
            {"display": "none"},
            {"display": "NONE !important"},
            {"visibility": "hidden"},
            {"visibility": "collapse"},
            {"opacity": "0"},
            {"opacity": "0.0"},
            {"opacity": "0.14"},
            {"opacity": ".1"},
            {"opacity": "10%"},
        ],
    )
    def test_rejects_vanishing_patch_on_non_slop_categories(
        self, vanish_decl: dict[str, str]
    ) -> None:
        with pytest.raises(ValidationError):
            _make_defect(category="horizontal_overflow", declarations=vanish_decl)

    def test_allows_decorative_hide_only_for_ai_slop_confetti(self) -> None:
        slop = _make_defect(
            category="ai_slop_card_or_badge_confetti",
            severity="major",
            declarations={"display": "none"},
        )
        assert slop.css_patch.declarations == {"display": "none"}

        # Non-vanishing opacity >= 0.15 is permitted for regular categories.
        regular = _make_defect(
            category="material_or_palette_clash",
            severity="major",
            declarations={"opacity": "0.85"},
        )
        assert regular.css_patch.declarations["opacity"] == "0.85"


class TestAuditScoresAndOutput:
    def test_scores_bounds_rounding_and_composite(self) -> None:
        s = AuditScores(visual_craft=8.24, usability_a11y=9.6, anti_slop=9.0)
        assert s.visual_craft == 8.2
        assert s.usability_a11y == 9.6
        assert s.anti_slop == 9.0
        assert s.composite_taste() == pytest.approx(8.6)

        with pytest.raises(ValidationError):
            AuditScores(visual_craft=-0.1, usability_a11y=8.0, anti_slop=8.0)
        with pytest.raises(ValidationError):
            AuditScores(visual_craft=10.1, usability_a11y=8.0, anti_slop=8.0)

    def test_verdict_consistency_rules(self) -> None:
        high = AuditScores(visual_craft=9.0, usability_a11y=9.5, anti_slop=9.2)
        low_craft = AuditScores(visual_craft=7.4, usability_a11y=9.0, anti_slop=8.5)

        # Clean: 0 defects + all scores >= 7.5
        clean = PixelCriticOutput(verdict="clean", scores=high, defects=[])
        assert clean.verdict == "clean"

        # 0 defects + any score < 7.5 => must be needs_polish
        with pytest.raises(ValidationError):
            PixelCriticOutput(verdict="clean", scores=low_craft, defects=[])
        polish_zero = PixelCriticOutput(verdict="needs_polish", scores=low_craft, defects=[])
        assert polish_zero.verdict == "needs_polish"

        # 1 minor or 2 major with 0 critical => needs_polish
        d_maj1 = _make_defect(defect_id="d1", severity="major", bbox=(10, 10, 100, 40))
        d_maj2 = _make_defect(defect_id="d2", severity="major", bbox=(10, 60, 100, 90))
        polish_two = PixelCriticOutput(verdict="needs_polish", scores=high, defects=[d_maj1, d_maj2])
        assert polish_two.verdict == "needs_polish"
        with pytest.raises(ValidationError):
            PixelCriticOutput(verdict="broken", scores=high, defects=[d_maj1, d_maj2])

        # 3 major => broken
        d_maj3 = _make_defect(defect_id="d3", severity="major", bbox=(10, 120, 100, 150))
        broken_3maj = PixelCriticOutput(
            verdict="broken", scores=high, defects=[d_maj1, d_maj2, d_maj3]
        )
        assert broken_3maj.verdict == "broken"
        with pytest.raises(ValidationError):
            PixelCriticOutput(
                verdict="needs_polish", scores=high, defects=[d_maj1, d_maj2, d_maj3]
            )

        # Any critical => broken
        d_crit = _make_defect(defect_id="d1", severity="critical", bbox=(10, 10, 100, 40))
        broken_crit = PixelCriticOutput(verdict="broken", scores=high, defects=[d_crit])
        assert broken_crit.verdict == "broken"
        with pytest.raises(ValidationError):
            PixelCriticOutput(verdict="needs_polish", scores=high, defects=[d_crit])

    def test_strict_defect_ordering_and_max_6_cap(self) -> None:
        scores = AuditScores(visual_craft=6.5, usability_a11y=5.0, anti_slop=8.0)
        d_crit = _make_defect(defect_id="d1", severity="critical", bbox=(200, 50, 400, 100))
        d_maj_top = _make_defect(defect_id="d2", severity="major", bbox=(300, 20, 500, 60))
        d_maj_low = _make_defect(defect_id="d3", severity="major", bbox=(50, 100, 200, 140))

        # Wrong severity ordering rejected
        with pytest.raises(ValidationError):
            PixelCriticOutput(verdict="broken", scores=scores, defects=[d_maj_top, d_crit])

        # Wrong y ordering within same severity rejected
        with pytest.raises(ValidationError):
            PixelCriticOutput(verdict="needs_polish", scores=scores, defects=[d_maj_low, d_maj_top])

        # Wrong x ordering at identical y rejected
        d_maj_right = _make_defect(defect_id="d1", severity="major", bbox=(400, 20, 500, 60))
        d_maj_left = _make_defect(defect_id="d2", severity="major", bbox=(100, 20, 200, 60))
        with pytest.raises(ValidationError):
            PixelCriticOutput(
                verdict="needs_polish", scores=scores, defects=[d_maj_right, d_maj_left]
            )

        # > 6 defects rejected
        seven = [
            _make_defect(defect_id=f"d{(i % 6) + 1}", severity="minor", bbox=(10, i * 20, 100, i * 20 + 10))
            for i in range(7)
        ]
        with pytest.raises(ValidationError):
            PixelCriticOutput(verdict="needs_polish", scores=scores, defects=seven)

    def test_from_unsorted_sorts_reindexes_and_infers_verdict(self) -> None:
        scores = AuditScores(visual_craft=7.0, usability_a11y=5.5, anti_slop=8.0)
        unsorted = [
            _make_defect(defect_id="d3", severity="minor", bbox=(10, 200, 100, 250)),
            _make_defect(defect_id="d2", severity="major", bbox=(300, 50, 400, 80)),
            _make_defect(defect_id="d1", severity="critical", bbox=(50, 300, 200, 350)),
            _make_defect(defect_id="d4", severity="major", bbox=(100, 50, 200, 80)),
        ]
        out = PixelCriticOutput.from_unsorted(scores=scores, defects=unsorted)
        assert out.verdict == "broken"
        assert [d.id for d in out.defects] == ["d1", "d2", "d3", "d4"]
        assert [d.severity for d in out.defects] == ["critical", "major", "major", "minor"]
        assert out.defects[1].bbox_1000 == (100, 50, 200, 80)
        assert out.defects[2].bbox_1000 == (300, 50, 400, 80)


class TestParseModelOutput:
    def test_fast_mode_clean_json(self) -> None:
        raw = json.dumps(
            {
                "verdict": "clean",
                "scores": {"visual_craft": 9.2, "usability_a11y": 9.6, "anti_slop": 9.5},
                "defects": [],
            }
        )
        res = parse_model_output(raw, mode="FAST")
        assert isinstance(res, ParsedModelResponse)
        assert res.ok is True
        assert res.output is not None
        assert res.output.verdict == "clean"
        assert res.think_leaked is False
        assert res.think_text is None
        assert res.think_tokens_est == 0
        assert res.think_over_budget is False

    def test_fast_mode_detects_think_leak(self) -> None:
        payload = json.dumps(
            {
                "verdict": "clean",
                "scores": {"visual_craft": 9.0, "usability_a11y": 9.0, "anti_slop": 9.0},
                "defects": [],
            }
        )
        res = parse_model_output(f"<think>Looks clean overall.</think>\n{payload}", mode="FAST")
        assert res.ok is True
        assert res.think_leaked is True
        assert res.think_text == "Looks clean overall."
        assert res.output is not None and res.output.verdict == "clean"

    def test_grounded_mode_tracks_think_budget(self) -> None:
        payload = json.dumps(
            {
                "verdict": "clean",
                "scores": {"visual_craft": 8.5, "usability_a11y": 9.0, "anti_slop": 8.8},
                "defects": [],
            }
        )
        short_think = "Hero hierarchy and contrast ratios exceed 7:1; zero overflow detected."
        res_ok = parse_model_output(f"<think>{short_think}</think>\n{payload}", mode="GROUNDED")
        assert res_ok.ok is True
        assert res_ok.think_leaked is False
        assert res_ok.think_text == short_think
        assert 0 < res_ok.think_tokens_est <= 140
        assert res_ok.think_over_budget is False

        long_think = " ".join(["token"] * 160)
        res_over = parse_model_output(f"<think>{long_think}</think>\n{payload}", mode="GROUNDED")
        assert res_over.ok is True
        assert res_over.think_tokens_est > 140
        assert res_over.think_over_budget is True

        # GROUNDED mode allows optional omitted or empty <think> block.
        res_no_think = parse_model_output(payload, mode="GROUNDED")
        assert res_no_think.ok is True
        assert res_no_think.think_text is None
        assert res_no_think.think_tokens_est == 0
        assert res_no_think.think_over_budget is False

        res_empty_think = parse_model_output(f"<think>  </think>\n{payload}", mode="GROUNDED")
        assert res_empty_think.ok is True
        assert res_empty_think.think_tokens_est == 0
        assert res_empty_think.think_over_budget is False

    def test_invalid_json_or_prose_fails(self) -> None:
        bad = parse_model_output("Sure! Here is the JSON: {}", mode="FAST")
        assert bad.ok is False
        assert bad.output is None
        assert bad.error is not None

        unclosed = parse_model_output("<think>forgot to close", mode="GROUNDED")
        assert unclosed.ok is False
        assert unclosed.output is None


class TestGBNFGrammar:
    def test_gbnf_grammar_is_well_formed_and_complete(self) -> None:
        grammar = build_gbnf_grammar()
        assert isinstance(grammar, str) and len(grammar) > 200

        rules: dict[str, str] = {}
        for line in grammar.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            assert "::=" in stripped, f"Malformed GBNF line: {stripped}"
            lhs, rhs = stripped.split("::=", 1)
            lhs = lhs.strip()
            assert re.fullmatch(r"[a-zA-Z0-9_-]+", lhs), f"Invalid rule name: {lhs}"
            rules[lhs] = rhs.strip()

        assert "root" in rules
        assert "verdict" in rules
        assert "scores" in rules
        assert "defects" in rules
        assert "category" in rules
        assert "css-patch" in rules

        # Every category must appear in the category rule.
        for cat in ALL_CATEGORIES:
            assert f'\\"{cat}\\"' in rules["category"], f"Missing category in GBNF: {cat}"

        # Every referenced non-terminal identifier outside quoted literals/char classes must be defined.
        for lhs, rhs in rules.items():
            # Remove quoted strings and character classes [...]
            cleaned = re.sub(r'"(?:\\.|[^"\\])*"', " ", rhs)
            cleaned = re.sub(r"\[(?:\\.|[^\]\\])*\]", " ", cleaned)
            refs = re.findall(r"\b[a-zA-Z][a-zA-Z0-9_-]*\b", cleaned)
            for ref in refs:
                assert ref in rules, f"Undefined GBNF non-terminal '{ref}' referenced in '{lhs}'"
