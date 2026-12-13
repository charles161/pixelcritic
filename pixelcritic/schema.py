"""Strict Pydantic v2 I/O schema, model response parser, and GBNF grammar builder."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import tinycss2
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pixelcritic.taxonomy import (
    ALL_CATEGORIES,
    SEVERITY_RANK,
    DefectCategoryLiteral,
    Severity,
    allows_decorative_hide,
)

ViewportKind = Literal["desktop", "mobile"]
Verdict = Literal["clean", "needs_polish", "broken"]
AuditMode = Literal["FAST", "GROUNDED"]

MAX_DEFECTS = 6
MAX_DECLARATIONS = 6
MAX_EXPLANATION_CHARS = 400
GROUNDED_THINK_TOKEN_BUDGET = 140

_CSS_PROP_RE = re.compile(r"^[a-zA-Z_-][a-zA-Z0-9_-]*$")
_DEFECT_ID_RE = re.compile(r"^d[1-6]$")
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_IMPORTANT_SUFFIX_RE = re.compile(r"\s*!important\s*$", re.IGNORECASE)

_FORBIDDEN_CSS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("@import", re.compile(r"@import\b", re.IGNORECASE)),
    ("external url()", re.compile(r"url\s*\(\s*['\"]?\s*https?:", re.IGNORECASE)),
    ("expression()", re.compile(r"expression\s*\(", re.IGNORECASE)),
    ("javascript:", re.compile(r"javascript\s*:", re.IGNORECASE)),
    ("<script", re.compile(r"<\s*script\b", re.IGNORECASE)),
    ("</style", re.compile(r"<\s*/\s*style\b", re.IGNORECASE)),
)

_GLOBAL_WIPEOUT_TOKENS = frozenset({"*", "html", "body", ":root"})
_COMBINATORS = frozenset({">", "+", "~"})

_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL | re.IGNORECASE)
_ANY_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


def _strip_css_comments(text: str) -> str:
    return _CSS_COMMENT_RE.sub("", text)


def _check_forbidden_css_content(text: str, *, field_label: str) -> None:
    for candidate in (text, _strip_css_comments(text)):
        for label, pattern in _FORBIDDEN_CSS_PATTERNS:
            if pattern.search(candidate):
                raise ValueError(f"{field_label} contains forbidden construct ({label})")


def _split_top_level_selector_list(selector: str) -> list[str]:
    """Split a CSS selector list by commas outside parentheses, brackets, and quotes."""
    parts: list[str] = []
    buf: list[str] = []
    paren_depth = 0
    bracket_depth = 0
    quote: str | None = None
    escaped = False

    for ch in selector:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch == "(":
            paren_depth += 1
            buf.append(ch)
            continue
        if ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                raise ValueError("CSS selector has unmatched ')'")
            buf.append(ch)
            continue
        if ch == "[":
            bracket_depth += 1
            buf.append(ch)
            continue
        if ch == "]":
            bracket_depth -= 1
            if bracket_depth < 0:
                raise ValueError("CSS selector has unmatched ']'")
            buf.append(ch)
            continue
        if ch == "," and paren_depth == 0 and bracket_depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)

    if quote is not None or paren_depth != 0 or bracket_depth != 0:
        raise ValueError("CSS selector has unclosed quotes, parentheses, or brackets")

    parts.append("".join(buf).strip())
    return parts


def _is_global_wipeout_branch(branch: str) -> bool:
    """Return True if a single selector branch targets only global wipeout roots/wildcards."""
    normalized = _strip_css_comments(branch).strip().lower()
    if not normalized:
        return True
    # Pad combinators so `body>*` tokenizes cleanly into `["body", ">", "*"]`.
    spaced = re.sub(r"([>+~])", r" \1 ", normalized)
    tokens = [tok for tok in spaced.split() if tok not in _COMBINATORS]
    if not tokens:
        return True
    return all(tok in _GLOBAL_WIPEOUT_TOKENS for tok in tokens)


def _is_vanishing_declaration(prop: str, value: str) -> bool:
    """Return True if a CSS declaration hides or makes an element invisible."""
    norm_prop = prop.strip().lower()
    norm_val = _IMPORTANT_SUFFIX_RE.sub("", _strip_css_comments(value)).strip().lower()

    if norm_prop == "display" and norm_val == "none":
        return True
    if norm_prop == "visibility" and norm_val in {"hidden", "collapse"}:
        return True
    if norm_prop == "opacity":
        try:
            if norm_val.endswith("%"):
                alpha = float(norm_val[:-1].strip()) / 100.0
            else:
                alpha = float(norm_val)
        except ValueError:
            return False
        if math.isfinite(alpha) and alpha < 0.15:
            return True
    return False


class CSSPatch(BaseModel):
    """Minimal, selector-grounded CSS repair rule."""

    model_config = ConfigDict(extra="forbid")

    selector: str
    declarations: dict[str, str]

    @field_validator("selector")
    @classmethod
    def _validate_selector(cls, value: str) -> str:
        sel = value.strip()
        if not sel:
            raise ValueError("CSS patch selector must be non-empty")

        for forbidden_char in ("{", "}", ";"):
            if forbidden_char in sel:
                raise ValueError(f"CSS patch selector must not contain '{forbidden_char}'")

        _check_forbidden_css_content(sel, field_label="CSS patch selector")

        tokens = tinycss2.parse_component_value_list(sel, skip_comments=True)
        for tok in tokens:
            if tok.type == "error":
                raise ValueError(f"Invalid CSS selector syntax: {tok.message}")

        branches = _split_top_level_selector_list(sel)
        if not branches or any(not b for b in branches):
            raise ValueError("CSS patch selector contains an empty branch")

        for branch in branches:
            if _is_global_wipeout_branch(branch):
                raise ValueError(
                    f"CSS patch selector {sel!r} targets global wipeout branch {branch!r}"
                )

        return sel

    @field_validator("declarations")
    @classmethod
    def _validate_declarations(cls, value: dict[str, str]) -> dict[str, str]:
        if not isinstance(value, dict):
            raise ValueError("declarations must be a dict[str, str]")
        if not (1 <= len(value) <= MAX_DECLARATIONS):
            raise ValueError(f"declarations must contain between 1 and {MAX_DECLARATIONS} entries")

        cleaned: dict[str, str] = {}
        seen_keys: set[str] = set()
        for raw_prop, raw_val in value.items():
            if not isinstance(raw_prop, str) or not isinstance(raw_val, str):
                raise ValueError("CSS declaration keys and values must be strings")
            prop = raw_prop.strip()
            val = raw_val.strip()

            if not _CSS_PROP_RE.fullmatch(prop):
                raise ValueError(f"Invalid CSS property name: {raw_prop!r}")
            dedup_key = prop if prop.startswith("--") else prop.lower()
            if dedup_key in seen_keys:
                raise ValueError(f"Duplicate CSS property after normalization: {prop!r}")
            seen_keys.add(dedup_key)
            if not val:
                raise ValueError(f"CSS declaration value for {prop!r} must be non-empty")
            for forbidden_char in ("{", "}", ";"):
                if forbidden_char in val:
                    raise ValueError(
                        f"CSS declaration value for {prop!r} must not contain '{forbidden_char}'"
                    )

            _check_forbidden_css_content(val, field_label=f"CSS declaration '{prop}'")
            cleaned[prop] = val

        return cleaned

    def to_css_rule(self, important: bool = True) -> str:
        """Render the patch as a standalone CSS rule suitable for style-tag injection."""
        parts: list[str] = []
        for prop, val in self.declarations.items():
            base_val = _IMPORTANT_SUFFIX_RE.sub("", val).strip()
            if important:
                parts.append(f"{prop}: {base_val} !important;")
            else:
                parts.append(f"{prop}: {base_val};")
        return f"{self.selector} {{ {' '.join(parts)} }}"


class DefectItem(BaseModel):
    """Single localized UI defect with selector-grounded CSS repair."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: DefectCategoryLiteral
    severity: Severity
    viewport: ViewportKind
    bbox_1000: tuple[int, int, int, int]
    selector: str
    explanation: str
    css_patch: CSSPatch

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not _DEFECT_ID_RE.fullmatch(value):
            raise ValueError(f"Defect id must match ^d[1-6]$, got {value!r}")
        return value

    @field_validator("bbox_1000", mode="before")
    @classmethod
    def _validate_bbox_raw(cls, value: Any) -> tuple[int, int, int, int]:
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValueError("bbox_1000 must be a 4-element integer sequence [x1, y1, x2, y2]")
        coords: list[int] = []
        for c in value:
            if isinstance(c, bool) or not isinstance(c, int):
                raise ValueError(f"bbox_1000 coordinates must be integers, got {c!r}")
            coords.append(c)
        x1, y1, x2, y2 = coords
        if not (0 <= x1 < x2 <= 1000):
            raise ValueError(f"Invalid horizontal bbox bounds: x1={x1}, x2={x2}")
        if not (0 <= y1 < y2 <= 1000):
            raise ValueError(f"Invalid vertical bbox bounds: y1={y1}, y2={y2}")
        return (x1, y1, x2, y2)

    @field_validator("selector")
    @classmethod
    def _validate_defect_selector(cls, value: str) -> str:
        sel = value.strip()
        if not sel:
            raise ValueError("Defect selector must be non-empty")
        return sel

    @field_validator("explanation")
    @classmethod
    def _validate_explanation(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("Defect explanation must be non-empty")
        if len(text) > MAX_EXPLANATION_CHARS:
            raise ValueError(
                f"Defect explanation exceeds {MAX_EXPLANATION_CHARS} characters ({len(text)})"
            )
        return text

    @model_validator(mode="after")
    def _reject_vanishing_patch(self) -> DefectItem:
        if not allows_decorative_hide(self.category):
            for prop, val in self.css_patch.declarations.items():
                if _is_vanishing_declaration(prop, val):
                    raise ValueError(
                        f"Vanishing CSS declaration '{prop}: {val}' is forbidden for category "
                        f"'{self.category}' (only allowed for 'ai_slop_card_or_badge_confetti')"
                    )
        return self


class AuditScores(BaseModel):
    """Calibrated 0.0-10.0 quality scores rounded to 1 decimal place."""

    model_config = ConfigDict(extra="forbid")

    visual_craft: float
    usability_a11y: float
    anti_slop: float

    @field_validator("visual_craft", "usability_a11y", "anti_slop", mode="before")
    @classmethod
    def _validate_score(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Score must be a finite number in [0.0, 10.0], got {value!r}")
        num = float(value)
        if not math.isfinite(num) or not (0.0 <= num <= 10.0):
            raise ValueError(f"Score must be in [0.0, 10.0], got {num}")
        return round(num, 1)

    def composite_taste(self) -> float:
        """Composite aesthetic taste score: 0.5 * visual_craft + 0.5 * anti_slop."""
        return round(0.5 * self.visual_craft + 0.5 * self.anti_slop, 2)


def _defect_sort_key(defect: DefectItem) -> tuple[int, int, int]:
    return (SEVERITY_RANK[defect.severity], defect.bbox_1000[1], defect.bbox_1000[0])


class PixelCriticOutput(BaseModel):
    """Canonical strict wire output of a PixelCritic visual audit."""

    model_config = ConfigDict(extra="forbid")

    verdict: Verdict
    scores: AuditScores
    defects: list[DefectItem] = Field(default_factory=list, max_length=MAX_DEFECTS)

    @classmethod
    def infer_verdict(
        cls, scores: AuditScores, defects: Sequence[DefectItem]
    ) -> Verdict:
        """Deterministically infer the canonical verdict from scores and defects."""
        if len(defects) == 0:
            if (
                scores.visual_craft >= 7.5
                and scores.usability_a11y >= 7.5
                and scores.anti_slop >= 7.5
            ):
                return "clean"
            return "needs_polish"

        critical_count = sum(1 for d in defects if d.severity == "critical")
        major_count = sum(1 for d in defects if d.severity == "major")
        if critical_count >= 1 or major_count >= 3:
            return "broken"
        return "needs_polish"

    @classmethod
    def from_unsorted(
        cls,
        scores: AuditScores | dict[str, Any],
        defects: Sequence[DefectItem | dict[str, Any]],
        verdict: Verdict | None = None,
    ) -> PixelCriticOutput:
        """Sort defects canonically, assign sequential d1..dN IDs, and infer verdict if omitted."""
        if len(defects) > MAX_DEFECTS:
            raise ValueError(f"At most {MAX_DEFECTS} defects are allowed, got {len(defects)}")

        scores_obj = (
            scores if isinstance(scores, AuditScores) else AuditScores.model_validate(scores)
        )

        validated: list[DefectItem] = []
        for item in defects:
            if isinstance(item, DefectItem):
                validated.append(item)
            elif isinstance(item, dict):
                payload = dict(item)
                payload.setdefault("id", "d1")
                validated.append(DefectItem.model_validate(payload))
            else:
                raise TypeError(f"Expected DefectItem or dict, got {type(item).__name__}")

        sorted_items = sorted(validated, key=_defect_sort_key)
        reindexed = [
            item.model_copy(update={"id": f"d{idx}"})
            for idx, item in enumerate(sorted_items, start=1)
        ]
        resolved_verdict = verdict if verdict is not None else cls.infer_verdict(scores_obj, reindexed)
        return cls(verdict=resolved_verdict, scores=scores_obj, defects=reindexed)

    @model_validator(mode="after")
    def _validate_invariants(self) -> PixelCriticOutput:
        # 1. Unique defect IDs.
        ids = [d.id for d in self.defects]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate defect IDs are not allowed: {ids}")

        # 2. Strict defect ordering by (SEVERITY_RANK, y1, x1).
        keys = [_defect_sort_key(d) for d in self.defects]
        if keys != sorted(keys):
            raise ValueError(
                "Defects must be strictly sorted by (SEVERITY_RANK[severity], bbox_1000[1], bbox_1000[0])"
            )

        # 3. Strict verdict consistency.
        expected_verdict = self.infer_verdict(self.scores, self.defects)
        if self.verdict != expected_verdict:
            raise ValueError(
                f"Inconsistent verdict {self.verdict!r}: expected {expected_verdict!r} "
                f"for {len(self.defects)} defect(s) and scores={self.scores.model_dump()}"
            )

        return self


@dataclass(frozen=True)
class ParsedModelResponse:
    """Structured result of parsing raw VLM output in FAST or GROUNDED mode."""

    ok: bool
    output: PixelCriticOutput | None
    mode: AuditMode
    think_text: str | None = None
    think_leaked: bool = False
    think_tokens_est: int = 0
    think_over_budget: bool = False
    raw_json: str | None = None
    error: str | None = None


def _estimate_tokens(text: str | None) -> int:
    if not text or not text.strip():
        return 0
    stripped = text.strip()
    words = len(stripped.split())
    chars_est = (len(stripped) + 3) // 4
    return max(words, chars_est)


def parse_model_output(raw_text: str, mode: AuditMode = "FAST") -> ParsedModelResponse:
    """Parse raw VLM text in FAST (strict JSON) or GROUNDED (<think> + JSON) mode."""
    if mode not in ("FAST", "GROUNDED"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    text = raw_text.strip()
    think_text: str | None = None
    think_leaked = False
    json_part = text

    has_any_think_tag = bool(_ANY_THINK_TAG_RE.search(text))
    match = _THINK_BLOCK_RE.match(text)

    if mode == "FAST":
        if has_any_think_tag:
            think_leaked = True
            if match is not None:
                think_text = match.group(1).strip()
                json_part = match.group(2).strip()
            else:
                return ParsedModelResponse(
                    ok=False,
                    output=None,
                    mode=mode,
                    think_leaked=True,
                    error="Unclosed or malformed <think> block leaked in FAST mode",
                )
    else:  # GROUNDED
        if match is not None:
            think_text = match.group(1).strip()
            json_part = match.group(2).strip()
        elif has_any_think_tag:
            return ParsedModelResponse(
                ok=False,
                output=None,
                mode=mode,
                error="Unclosed or malformed <think> block in GROUNDED mode",
            )

    think_tokens_est = _estimate_tokens(think_text)
    think_over_budget = think_tokens_est > GROUNDED_THINK_TOKEN_BUDGET

    if not json_part or not json_part.startswith("{") or not json_part.endswith("}"):
        return ParsedModelResponse(
            ok=False,
            output=None,
            mode=mode,
            think_text=think_text,
            think_leaked=think_leaked,
            think_tokens_est=think_tokens_est,
            think_over_budget=think_over_budget,
            raw_json=json_part or None,
            error="Response payload must be a strict JSON object without surrounding prose",
        )

    try:
        parsed_obj = json.loads(json_part)
    except json.JSONDecodeError as exc:
        return ParsedModelResponse(
            ok=False,
            output=None,
            mode=mode,
            think_text=think_text,
            think_leaked=think_leaked,
            think_tokens_est=think_tokens_est,
            think_over_budget=think_over_budget,
            raw_json=json_part,
            error=f"JSON decode error: {exc}",
        )

    if not isinstance(parsed_obj, dict):
        return ParsedModelResponse(
            ok=False,
            output=None,
            mode=mode,
            think_text=think_text,
            think_leaked=think_leaked,
            think_tokens_est=think_tokens_est,
            think_over_budget=think_over_budget,
            raw_json=json_part,
            error="Top-level JSON value must be an object",
        )

    try:
        output = PixelCriticOutput.model_validate(parsed_obj)
    except Exception as exc:  # noqa: BLE001
        return ParsedModelResponse(
            ok=False,
            output=None,
            mode=mode,
            think_text=think_text,
            think_leaked=think_leaked,
            think_tokens_est=think_tokens_est,
            think_over_budget=think_over_budget,
            raw_json=json_part,
            error=f"Schema validation error: {exc}",
        )

    return ParsedModelResponse(
        ok=True,
        output=output,
        mode=mode,
        think_text=think_text,
        think_leaked=think_leaked,
        think_tokens_est=think_tokens_est,
        think_over_budget=think_over_budget,
        raw_json=json_part,
        error=None,
    )


def build_gbnf_grammar() -> str:
    """Build a llama.cpp-compatible GBNF grammar matching PixelCriticOutput."""
    categories_alt = " | ".join(f'"\\"{cat}\\""' for cat in ALL_CATEGORIES)

    lines = [
        "# PixelCritic strict JSON output grammar for llama.cpp constrained decoding",
        (
            'root ::= ws "{" ws "\\"verdict\\"" ws ":" ws verdict ws "," ws '
            '"\\"scores\\"" ws ":" ws scores ws "," ws '
            '"\\"defects\\"" ws ":" ws defects ws "}" ws'
        ),
        'verdict ::= "\\"clean\\"" | "\\"needs_polish\\"" | "\\"broken\\""',
        (
            'scores ::= "{" ws "\\"visual_craft\\"" ws ":" ws score-num ws "," ws '
            '"\\"usability_a11y\\"" ws ":" ws score-num ws "," ws '
            '"\\"anti_slop\\"" ws ":" ws score-num ws "}"'
        ),
        'score-num ::= ("10" (".0")?) | ([0-9] ("." [0-9])?)',
        (
            'defects ::= "[" ws (defect '
            '(ws "," ws defect '
            '(ws "," ws defect '
            '(ws "," ws defect '
            '(ws "," ws defect '
            '(ws "," ws defect)?)?)?)?)?)? ws "]"'
        ),
        (
            'defect ::= "{" ws "\\"id\\"" ws ":" ws defect-id ws "," ws '
            '"\\"category\\"" ws ":" ws category ws "," ws '
            '"\\"severity\\"" ws ":" ws severity ws "," ws '
            '"\\"viewport\\"" ws ":" ws viewport ws "," ws '
            '"\\"bbox_1000\\"" ws ":" ws bbox-1000 ws "," ws '
            '"\\"selector\\"" ws ":" ws non-empty-string ws "," ws '
            '"\\"explanation\\"" ws ":" ws non-empty-string ws "," ws '
            '"\\"css_patch\\"" ws ":" ws css-patch ws "}"'
        ),
        'defect-id ::= "\\"d" [1-6] "\\""',
        f"category ::= {categories_alt}",
        'severity ::= "\\"critical\\"" | "\\"major\\"" | "\\"minor\\""',
        'viewport ::= "\\"desktop\\"" | "\\"mobile\\""',
        (
            'bbox-1000 ::= "[" ws coord-1000 ws "," ws coord-1000 ws "," ws '
            'coord-1000 ws "," ws coord-1000 ws "]"'
        ),
        'coord-1000 ::= "1000" | ([1-9] [0-9] [0-9]) | ([1-9] [0-9]) | [0-9]',
        (
            'css-patch ::= "{" ws "\\"selector\\"" ws ":" ws non-empty-string ws "," ws '
            '"\\"declarations\\"" ws ":" ws css-declarations ws "}"'
        ),
        (
            'css-declarations ::= "{" ws css-decl '
            '(ws "," ws css-decl '
            '(ws "," ws css-decl '
            '(ws "," ws css-decl '
            '(ws "," ws css-decl '
            '(ws "," ws css-decl)?)?)?)?)? ws "}"'
        ),
        'css-decl ::= css-prop ws ":" ws non-empty-string',
        'css-prop ::= "\\"" [a-zA-Z_-] [a-zA-Z0-9_-]* "\\""',
        'non-empty-string ::= "\\"" json-char+ "\\""',
        (
            'json-char ::= [^"\\\\\\x7F\\x00-\\x1F] | '
            '"\\\\" (["\\\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])'
        ),
        "ws ::= [ \\t\\n\\r]*",
    ]
    return "\n".join(lines) + "\n"


__all__ = [
    "AuditMode",
    "AuditScores",
    "CSSPatch",
    "DefectItem",
    "GROUNDED_THINK_TOKEN_BUDGET",
    "MAX_DECLARATIONS",
    "MAX_DEFECTS",
    "MAX_EXPLANATION_CHARS",
    "ParsedModelResponse",
    "PixelCriticOutput",
    "Verdict",
    "ViewportKind",
    "build_gbnf_grammar",
    "parse_model_output",
]
