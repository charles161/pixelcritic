# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Unit and integration tests for PixelCritic inference backends and benchmark evaluation."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from PIL import Image

from pixelcritic.bench.evaluate import (
    BenchCase,
    EvalSummary,
    compute_detection_metrics,
    compute_iou,
    compute_taste_spearman,
    evaluate_backend,
    evaluate_predictions,
    hungarian_match_boxes,
    load_bench_manifest,
    main as evaluate_cli_main,
    render_leaderboard_markdown,
)
from pixelcritic.runtime.backends import (
    SYSTEM_PROMPT_FAST,
    SYSTEM_PROMPT_GROUNDED,
    CallableBackend,
    CodexCLIBackend,
    HuggingFaceVLMBackend,
    InferenceRequest,
    InferenceResponse,
    OpenAICompatBackend,
    ReplayJSONLBackend,
    build_audit_prompt,
    detect_image_mime,
    load_predictions_jsonl,
    save_predictions_jsonl,
)
from pixelcritic.schema import AuditScores, CSSPatch, DefectItem, PixelCriticOutput
from pixelcritic.taxonomy import ALL_CATEGORIES


def _make_tiny_jpeg() -> bytes:
    img = Image.new("RGB", (16, 16), color=(245, 242, 235))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_tiny_png() -> bytes:
    img = Image.new("RGB", (16, 16), color=(20, 24, 32))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_defect(
    *,
    defect_id: str = "d1",
    category: str = "wcag_contrast_fail",
    severity: str = "critical",
    viewport: str = "desktop",
    bbox: tuple[int, int, int, int] = (100, 100, 300, 200),
    selector: str = "header > nav > a.cta-btn",
    explanation: str = "Primary CTA contrast ratio fails WCAG AA.",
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
            selector=selector,
            declarations=declarations or {"color": "#ffffff", "background-color": "#111827"},
        ),
    )


def _clean_output(craft: float = 9.2, a11y: float = 9.5, slop: float = 9.4) -> PixelCriticOutput:
    return PixelCriticOutput(
        verdict="clean",
        scores=AuditScores(visual_craft=craft, usability_a11y=a11y, anti_slop=slop),
        defects=[],
    )


@dataclass
class _MockAntiHack:
    passed: bool = True
    violations: list[str] = field(default_factory=list)


@dataclass
class _MockVerificationResult:
    passed: bool
    full_page_fixed: bool
    fixed_count: int = 1
    total_before: int = 1
    fixed_fraction: float = 1.0
    remaining_defects: list[Any] = field(default_factory=list)
    new_regressions: list[Any] = field(default_factory=list)
    anti_hack: _MockAntiHack = field(default_factory=_MockAntiHack)
    invalid_selectors: list[str] = field(default_factory=list)
    partial_improvement: bool = False
    verify_ms: float = 18.5


class TestPromptsAndMime:
    def test_system_prompts_specify_taxonomy_schema_and_restraint(self) -> None:
        assert "MODE=FAST" in SYSTEM_PROMPT_FAST
        assert "MODE=GROUNDED" in SYSTEM_PROMPT_GROUNDED
        assert "<think>" in SYSTEM_PROMPT_GROUNDED

        for prompt in (SYSTEM_PROMPT_FAST, SYSTEM_PROMPT_GROUNDED):
            for cat in ALL_CATEGORIES:
                assert cat in prompt, f"Missing category {cat} in system prompt"
            assert "0..1000" in prompt
            assert '"clean"' in prompt
            assert "defects" in prompt
            assert "css_patch" in prompt

    def test_build_audit_prompt_modes_and_vision_only_dropout(self) -> None:
        dom = '{"vp":{"k":"desktop","w":1440,"h":900},"meta":{"h1":1},"els":[]}'

        fast_with_dom = build_audit_prompt("desktop", dom, mode="FAST")
        assert "MODE=FAST" in fast_with_dom
        assert "1440x900" in fast_with_dom
        assert dom in fast_with_dom

        grounded_mobile = build_audit_prompt("mobile", dom, mode="GROUNDED")
        assert "MODE=GROUNDED" in grounded_mobile
        assert "390x844" in grounded_mobile
        assert "<think>" in grounded_mobile
        assert dom in grounded_mobile

        vision_only_none = build_audit_prompt("desktop", None, mode="FAST")
        vision_only_empty = build_audit_prompt("desktop", "   ", mode="FAST")
        for prompt in (vision_only_none, vision_only_empty):
            assert "vision-only" in prompt.lower()
            assert '"els":[]' not in prompt

        with pytest.raises(ValueError, match="viewport"):
            build_audit_prompt("tablet", None, mode="FAST")
        with pytest.raises(ValueError, match="mode"):
            build_audit_prompt("desktop", None, mode="TURBO")  # type: ignore[arg-type]

    def test_detect_image_mime(self) -> None:
        assert detect_image_mime(_make_tiny_jpeg()) == "image/jpeg"
        assert detect_image_mime(_make_tiny_png()) == "image/png"
        assert detect_image_mime(b"RIFF\x00\x00\x00\x00WEBPdata") == "image/webp"


class TestBackends:
    def test_callable_backend_two_and_three_tuple_and_error_handling(self) -> None:
        clean_json = _clean_output().model_dump_json()
        req = InferenceRequest(
            case_id="case-001",
            viewport="desktop",
            image_bytes=_make_tiny_jpeg(),
            dom_json='{"vp":{"k":"desktop"}}',
            mode="FAST",
        )

        backend = CallableBackend(
            fn=lambda r: (clean_json, 0.005),
            model_id="oracle-upper-bound",
            runtime_label="python-mock",
            cost_per_1k_usd=5.0,
        )
        resp = backend.predict(req)
        assert resp.case_id == "case-001"
        assert resp.raw_text == clean_json
        assert resp.latency_ms >= 0.0
        assert resp.cost_usd == pytest.approx(0.005)
        assert resp.model_id == "oracle-upper-bound"
        assert resp.error is None

        det_backend = CallableBackend(
            fn=lambda r: (clean_json, 42.5, 0.0),
            model_id="det-mock",
        )
        det_resp = det_backend.predict(req)
        assert det_resp.latency_ms == pytest.approx(42.5)
        assert det_resp.cost_usd == 0.0

        def _boom(_: InferenceRequest) -> tuple[str, float]:
            raise RuntimeError("backend exploded")

        err_backend = CallableBackend(fn=_boom, model_id="err-mock")
        err_resp = err_backend.predict(req)
        assert err_resp.raw_text == ""
        assert err_resp.error is not None
        assert "backend exploded" in err_resp.error

    def test_replay_jsonl_backend_roundtrip(self, tmp_path: Path) -> None:
        clean_json = _clean_output().model_dump_json()
        responses = [
            InferenceResponse(
                case_id="c1",
                raw_text=clean_json,
                latency_ms=120.5,
                cost_usd=0.002,
                model_id="qwen3-vl-4b",
            ),
            InferenceResponse(
                case_id="c2",
                raw_text="not-json",
                latency_ms=250.0,
                cost_usd=0.004,
                model_id="qwen3-vl-4b",
                error=None,
            ),
        ]
        jsonl_path = tmp_path / "preds.jsonl"
        save_predictions_jsonl(jsonl_path, responses)

        loaded = load_predictions_jsonl(jsonl_path)
        assert loaded == responses

        replay = ReplayJSONLBackend(jsonl_path)
        assert replay.model_id == "qwen3-vl-4b"
        assert replay.cost_per_1k_usd == pytest.approx(3.0)

        req1 = InferenceRequest(case_id="c1", viewport="desktop", image_bytes=_make_tiny_jpeg())
        r1 = replay.predict(req1)
        assert r1 == responses[0]

        missing_req = InferenceRequest(case_id="c999", viewport="desktop", image_bytes=_make_tiny_jpeg())
        with pytest.raises(KeyError):
            replay.predict(missing_req)

        lenient = ReplayJSONLBackend(jsonl_path, strict=False)
        missing_resp = lenient.predict(missing_req)
        assert missing_resp.error is not None
        assert "c999" in missing_resp.error

    def test_openai_compat_backend_request_payload_and_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PIXELCRITIC_TEST_API_KEY", "test-secret-token-value")
        clean_json = _clean_output().model_dump_json()
        captured: dict[str, Any] = {}

        class _FakeHTTPResponse:
            def __init__(self, payload: dict[str, Any]) -> None:
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> _FakeHTTPResponse:
                return self

            def __exit__(self, *args: object) -> None:
                return None

        def _fake_urlopen(req: Any, timeout: float = 60.0) -> _FakeHTTPResponse:
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeHTTPResponse(
                {"choices": [{"message": {"content": clean_json}}]}
            )

        backend = OpenAICompatBackend(
            base_url="http://localhost:8000/v1",
            model_id="Qwen/Qwen3-VL-4B-Instruct",
            runtime_label="vllm-local",
            cost_per_1k_usd=0.0,
            api_key_env="PIXELCRITIC_TEST_API_KEY",
            use_json_object=True,
        )
        req = InferenceRequest(
            case_id="oai-1",
            viewport="desktop",
            image_bytes=_make_tiny_png(),
            dom_json='{"vp":{"k":"desktop"}}',
            mode="FAST",
        )
        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            resp = backend.predict(req)

        assert resp.error is None
        assert resp.raw_text == clean_json
        assert captured["url"] == "http://localhost:8000/v1/chat/completions"
        auth_val = captured["headers"].get("Authorization") or captured["headers"].get("authorization")
        assert auth_val == "Bearer test-secret-token-value"
        assert captured["body"]["response_format"] == {"type": "json_object"}
        user_parts = captured["body"]["messages"][1]["content"]
        assert user_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")

        # Network error should be caught cleanly without leaking key.
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            err_resp = backend.predict(req)
        assert err_resp.error is not None
        assert "test-secret-token-value" not in err_resp.error

    def test_huggingface_backend_lazy_init_and_missing_deps_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = HuggingFaceVLMBackend(
            model_id="Qwen/Qwen3-VL-4B-Instruct",
            lazy_load=True,
        )
        assert backend.cost_per_1k_usd == 0.0
        assert backend.model_id == "Qwen/Qwen3-VL-4B-Instruct"

        monkeypatch.setitem(sys.modules, "torch", None)
        req = InferenceRequest(case_id="hf-1", viewport="desktop", image_bytes=_make_tiny_jpeg())
        with pytest.raises(RuntimeError, match="torch"):
            backend.predict(req)

    def test_codex_cli_backend_never_passes_ephemeral(self) -> None:
        with pytest.raises(ValueError, match="--ephemeral"):
            CodexCLIBackend(extra_args=("--ephemeral",))

        clean_json = _clean_output().model_dump_json()
        captured_cmd: list[str] = []

        def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
            captured_cmd.extend(cmd)
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_text(clean_json, encoding="utf-8")
            img_idx = cmd.index("-i") + 1
            assert Path(cmd[img_idx]).is_file()
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        backend = CodexCLIBackend(model_id="gpt-6.3-astra", cli_model="gpt-6.3-astra")
        req = InferenceRequest(case_id="cx-1", viewport="desktop", image_bytes=_make_tiny_jpeg())
        with (
            mock.patch("shutil.which", return_value="/usr/local/bin/codex"),
            mock.patch("subprocess.run", side_effect=_fake_run),
        ):
            resp = backend.predict(req)

        assert resp.error is None
        assert resp.raw_text == clean_json
        assert "--ephemeral" not in captured_cmd
        assert captured_cmd[:2] == ["/usr/local/bin/codex", "exec"]
        assert "-i" in captured_cmd
        assert "-o" in captured_cmd


class TestDetectionAndLocalizationMath:
    def test_compute_iou_cases(self) -> None:
        assert compute_iou((0, 0, 100, 100), (0, 0, 100, 100)) == pytest.approx(1.0)
        assert compute_iou((0, 0, 100, 100), (50, 0, 150, 100)) == pytest.approx(1.0 / 3.0)
        assert compute_iou((0, 0, 100, 100), (200, 200, 300, 300)) == pytest.approx(0.0)
        assert compute_iou((0, 0, 100, 100), (100, 0, 200, 100)) == pytest.approx(0.0)
        assert compute_iou((0, 0, 100, 100), (25, 25, 75, 75)) == pytest.approx(0.25)
        assert compute_iou((10, 10, 10, 10), (0, 0, 100, 100)) == pytest.approx(0.0)

    def test_hungarian_match_boxes_optimal_assignment(self) -> None:
        preds = [(500, 500, 600, 600), (0, 0, 100, 100), (800, 800, 900, 900)]
        gts = [(0, 0, 100, 100), (510, 500, 610, 600)]
        matches = hungarian_match_boxes(preds, gts)
        assert len(matches) == 2
        by_pred = {p: (g, iou) for p, g, iou in matches}
        assert by_pred[1][0] == 0
        assert by_pred[1][1] == pytest.approx(1.0)
        assert by_pred[0][0] == 1
        assert by_pred[0][1] == pytest.approx(9000.0 / 11000.0)

        # Threshold filter excludes lower-IoU matches.
        strict_matches = hungarian_match_boxes(preds, gts, min_iou=0.9)
        assert strict_matches == [(1, 0, pytest.approx(1.0))]

        # Disjoint boxes return empty list.
        assert hungarian_match_boxes([(0, 0, 50, 50)], [(500, 500, 600, 600)]) == []

    def test_detection_metrics_macro_micro_map50_and_selector_fallback(self) -> None:
        # Case 1: exact match on wcag_contrast_fail (IoU = 1.0)
        gt1 = _make_defect(
            defect_id="d1",
            category="wcag_contrast_fail",
            bbox=(100, 100, 300, 200),
            selector="header > a.cta",
        )
        pred1 = _make_defect(
            defect_id="d1",
            category="wcag_contrast_fail",
            bbox=(100, 100, 300, 200),
            selector="header > a.cta",
        )

        # Case 2: selector-match fallback! BBox IoU < 0.30 (disjoint), but resolves to same DOM node.
        html2 = '<html><body><main><div id="overflow-box" class="wide">Wide</div></main></body></html>'
        gt2 = _make_defect(
            defect_id="d1",
            category="horizontal_overflow",
            bbox=(600, 200, 1000, 400),
            selector="#overflow-box",
        )
        pred2 = _make_defect(
            defect_id="d1",
            category="horizontal_overflow",
            bbox=(10, 10, 80, 50),  # IoU = 0.0 -> fails mAP@0.50!
            selector="main > div.wide",  # resolves to exact same node in html2!
        )

        metrics = compute_detection_metrics(
            [
                ([pred1], [gt1], None),
                ([pred2], [gt2], html2),
            ]
        )
        f1_macro, f1_micro, per_class_f1, map_50, miou = metrics

        assert f1_macro == pytest.approx(1.0)
        assert f1_micro == pytest.approx(1.0)
        assert per_class_f1["wcag_contrast_fail"] == pytest.approx(1.0)
        assert per_class_f1["horizontal_overflow"] == pytest.approx(1.0)
        # wcag AP@0.50 = 1.0, horizontal_overflow AP@0.50 = 0.0 -> mAP@0.50 = 0.50
        assert map_50 == pytest.approx(0.5)
        # Only case 1 has a positive bbox overlap match (IoU = 1.0).
        assert miou == pytest.approx(1.0)

    def test_detection_metrics_macro_vs_micro_and_iou_030_to_050_band(self) -> None:
        # Class A: 3 GT, 3 exact TPs (IoU = 1.0) -> F1 = 1.0, AP@0.50 = 1.0
        # Class B: 1 GT, 1 pred with IoU = 0.36 (in [0.30, 0.50)) -> F1 = 1.0, AP@0.50 = 0.0
        # Class C: 1 GT, 0 preds -> F1 = 0.0, AP@0.50 = 0.0
        gt_a = [
            _make_defect(defect_id="d1", category="wcag_contrast_fail", bbox=(0, 0, 100, 100), selector="#a1"),
            _make_defect(defect_id="d2", category="wcag_contrast_fail", bbox=(200, 0, 300, 100), selector="#a2"),
            _make_defect(defect_id="d3", category="wcag_contrast_fail", bbox=(400, 0, 500, 100), selector="#a3"),
        ]
        # Box (0,0,100,100) vs (40,0,140,100) -> inter=6000, union=14000, IoU=6/14=0.42857 (in [0.30, 0.50))
        gt_b = _make_defect(defect_id="d1", category="nav_wrap_break", severity="major", bbox=(0, 0, 100, 100), selector="#b1")
        pred_b = _make_defect(defect_id="d1", category="nav_wrap_break", severity="major", bbox=(40, 0, 140, 100), selector="#other")
        gt_c = _make_defect(defect_id="d1", category="z_index_occlusion", bbox=(0, 0, 100, 100), selector="#c1")

        metrics = compute_detection_metrics(
            [
                (gt_a, gt_a),
                ([pred_b], [gt_b]),
                ([], [gt_c]),
            ]
        )
        # TP=4, FP=0, FN=1 -> micro F1 = 8 / 9
        assert metrics.f1_micro == pytest.approx(8.0 / 9.0)
        # Active classes: A=1.0, B=1.0, C=0.0 -> macro F1 = 2/3
        assert metrics.f1_macro == pytest.approx(2.0 / 3.0)
        # AP@0.50: A=1.0, B=0.0, C=0.0 -> mAP@0.50 = 1/3
        assert metrics.map_50 == pytest.approx(1.0 / 3.0)
        # Matched IoUs: [1.0, 1.0, 1.0, 6/14] -> mean = (3 + 6/14) / 4
        assert metrics.miou == pytest.approx((3.0 + 6.0 / 14.0) / 4.0)


class TestTasteSpearmanAndFullEval:
    def test_compute_taste_spearman_edges(self) -> None:
        assert compute_taste_spearman([4.0, 6.0, 8.0, 9.5], [3.5, 5.5, 7.5, 9.2]) == pytest.approx(1.0)
        assert compute_taste_spearman([9.5, 8.0, 6.0, 4.0], [3.5, 5.5, 7.5, 9.2]) == pytest.approx(-1.0)
        # Constant prediction array must not crash or return NaN.
        assert compute_taste_spearman([7.5, 7.5, 7.5, 7.5], [4.0, 6.0, 8.0, 9.5]) == 0.0
        assert compute_taste_spearman([8.0], [8.0]) == 0.0
        assert compute_taste_spearman([], []) == 0.0

        with pytest.raises(ValueError, match="length"):
            compute_taste_spearman([1.0, 2.0], [1.0])

    def test_evaluate_predictions_full_metrics_and_verify_fn(self, tmp_path: Path) -> None:
        # Build 8 synthetic cases covering P1 (2), P2 (2), P3 (2: 1 std + 1 hard neg), P4 (2: 1 taste pair).
        d_p1_a = _make_defect(defect_id="d1", category="wcag_contrast_fail", bbox=(100, 100, 300, 200), selector="#cta-a")
        d_p1_b = _make_defect(defect_id="d1", category="horizontal_overflow", bbox=(600, 100, 990, 250), selector="#wide-b")
        d_p2_a = _make_defect(defect_id="d1", category="touch_target_under_44px", severity="major", viewport="mobile", bbox=(20, 700, 100, 740), selector="#tap-a")
        d_p2_b = _make_defect(defect_id="d1", category="text_clipping_truncation", severity="major", bbox=(50, 200, 250, 260), selector="#clip-b")
        d_slop = _make_defect(defect_id="d1", category="ai_slop_card_or_badge_confetti", severity="major", bbox=(100, 300, 900, 600), selector=".slop-card")

        cases = [
            BenchCase(
                case_id="p1_full_fix",
                partition="P1",
                family_id="fam_1",
                viewport="desktop",
                html_path=None,
                image_path=None,
                dom_json=None,
                gt_output=PixelCriticOutput.from_unsorted(
                    scores=AuditScores(visual_craft=7.0, usability_a11y=4.0, anti_slop=8.5),
                    defects=[d_p1_a],
                ),
                html="<html><body><a id='cta-a'>Go</a></body></html>",
                image_bytes=_make_tiny_jpeg(),
            ),
            BenchCase(
                case_id="p1_partial_fix",
                partition="P1",
                family_id="fam_2",
                viewport="desktop",
                html_path=None,
                image_path=None,
                dom_json=None,
                gt_output=PixelCriticOutput.from_unsorted(
                    scores=AuditScores(visual_craft=6.5, usability_a11y=4.5, anti_slop=8.0),
                    defects=[d_p1_b],
                ),
                html="<html><body><div id='wide-b'>Overflow</div></body></html>",
                image_bytes=_make_tiny_jpeg(),
            ),
            BenchCase(
                case_id="p2_anti_hack",
                partition="P2",
                family_id="fam_3",
                viewport="mobile",
                html_path=None,
                image_path=None,
                dom_json=None,
                gt_output=PixelCriticOutput.from_unsorted(
                    scores=AuditScores(visual_craft=7.5, usability_a11y=5.5, anti_slop=8.5),
                    defects=[d_p2_a],
                ),
                html="<html><body><button id='tap-a'>x</button></body></html>",
                image_bytes=_make_tiny_jpeg(),
            ),
            BenchCase(
                case_id="p2_invalid_json",
                partition="P2",
                family_id="fam_4",
                viewport="desktop",
                html_path=None,
                image_path=None,
                dom_json=None,
                gt_output=PixelCriticOutput.from_unsorted(
                    scores=AuditScores(visual_craft=7.0, usability_a11y=6.0, anti_slop=8.0),
                    defects=[d_p2_b],
                ),
                html="<html><body><p id='clip-b'>Clipped</p></body></html>",
                image_bytes=_make_tiny_jpeg(),
            ),
            BenchCase(
                case_id="p3_clean_std",
                partition="P3",
                family_id="fam_5",
                viewport="desktop",
                html_path=None,
                image_path=None,
                dom_json=None,
                gt_output=_clean_output(craft=9.2, a11y=9.6, slop=9.4),
                html="<html><body><h1>Clean</h1></body></html>",
                image_bytes=_make_tiny_jpeg(),
                is_hard_negative=False,
            ),
            BenchCase(
                case_id="p3_clean_hard_neg",
                partition="P3",
                family_id="fam_6",
                viewport="desktop",
                html_path=None,
                image_path=None,
                dom_json=None,
                gt_output=_clean_output(craft=9.0, a11y=9.4, slop=9.2),
                html="<html><body style='background:#0b0f14;color:#e5e7eb'><h1>Dark Terminal</h1></body></html>",
                image_bytes=_make_tiny_jpeg(),
                is_hard_negative=True,
            ),
            BenchCase(
                case_id="p4_craft_good",
                partition="P4",
                family_id="fam_7",
                viewport="desktop",
                html_path=None,
                image_path=None,
                dom_json=None,
                gt_output=_clean_output(craft=9.0, a11y=9.0, slop=9.0),
                html="<html><body><section>Craft</section></body></html>",
                image_bytes=_make_tiny_jpeg(),
                taste_pair_id="pair_01",
                taste_rank_target=9.0,
            ),
            BenchCase(
                case_id="p4_craft_slop",
                partition="P4",
                family_id="fam_7",
                viewport="desktop",
                html_path=None,
                image_path=None,
                dom_json=None,
                gt_output=PixelCriticOutput.from_unsorted(
                    scores=AuditScores(visual_craft=4.0, usability_a11y=7.0, anti_slop=3.0),
                    defects=[d_slop],
                ),
                html="<html><body><section class='slop-card'>Slop</section></body></html>",
                image_bytes=_make_tiny_jpeg(),
                taste_pair_id="pair_01",
                taste_rank_target=3.5,
            ),
        ]

        # Build responses:
        # - p1_full_fix: exact valid JSON, full fix
        # - p1_partial_fix: exact valid JSON, partial fix
        # - p2_anti_hack: exact valid JSON, verifier flags anti-hack cheat
        # - p2_invalid_json: malformed raw_text -> invalid JSON!
        # - p3_clean_std: exact clean -> specificity hit
        # - p3_clean_hard_neg: hallucinates a defect -> specificity miss on hard neg!
        # - p4_craft_good: clean high craft (composite 8.9)
        # - p4_craft_slop: detects slop low craft (composite 3.8)
        hallucinated = PixelCriticOutput.from_unsorted(
            scores=AuditScores(visual_craft=7.0, usability_a11y=6.5, anti_slop=7.5),
            defects=[_make_defect(defect_id="d1", category="material_or_palette_clash", severity="major", selector="body > h1")],
        )
        responses = [
            InferenceResponse("p1_full_fix", cases[0].gt_output.model_dump_json(), 100.0, 0.002, "test-model"),
            InferenceResponse("p1_partial_fix", cases[1].gt_output.model_dump_json(), 200.0, 0.002, "test-model"),
            InferenceResponse("p2_anti_hack", cases[2].gt_output.model_dump_json(), 300.0, 0.002, "test-model"),
            InferenceResponse("p2_invalid_json", "{not valid json", 400.0, 0.002, "test-model"),
            InferenceResponse("p3_clean_std", _clean_output(9.2, 9.5, 9.4).model_dump_json(), 150.0, 0.002, "test-model"),
            InferenceResponse("p3_clean_hard_neg", hallucinated.model_dump_json(), 250.0, 0.002, "test-model"),
            InferenceResponse("p4_craft_good", _clean_output(8.8, 9.0, 9.0).model_dump_json(), 180.0, 0.002, "test-model"),
            InferenceResponse("p4_craft_slop", PixelCriticOutput.from_unsorted(
                scores=AuditScores(visual_craft=4.2, usability_a11y=7.0, anti_slop=3.4),
                defects=[d_slop],
            ).model_dump_json(), 350.0, 0.002, "test-model"),
        ]

        def _mock_verify(
            html: str,
            patches: list[CSSPatch],
            viewport: str,
            target_categories: list[str] | None,
        ) -> _MockVerificationResult:
            if "id='cta-a'" in html:
                return _MockVerificationResult(passed=True, full_page_fixed=True)
            if "id='wide-b'" in html:
                return _MockVerificationResult(passed=True, full_page_fixed=False, fixed_fraction=0.5)
            if "id='tap-a'" in html:
                return _MockVerificationResult(
                    passed=False,
                    full_page_fixed=False,
                    anti_hack=_MockAntiHack(passed=False, violations=["vanishing_element"]),
                )
            raise AssertionError(f"Unexpected verify call for HTML: {html}")

        summary, per_case = evaluate_predictions(
            cases=cases,
            responses=responses,
            mode="FAST",
            verify_playwright=True,
            verify_fn=_mock_verify,
            model_id="test-model",
            runtime_label="4B-local",
        )

        assert len(per_case) == 8
        assert summary.total_cases == 8
        # 7 of 8 valid JSON
        assert summary.valid_json_rate == pytest.approx(7.0 / 8.0)
        # Clean specificity: 1 of 2 P3 cases clean -> 0.5; 0 of 1 hard neg -> 0.0
        assert summary.clean_specificity == pytest.approx(0.5)
        assert summary.hard_negative_specificity == pytest.approx(0.0)
        # Playwright verify across 4 faulty P1+P2 cases:
        # p1_full_fix (pass+full), p1_partial_fix (pass only), p2_anti_hack (fail + cheat), p2_invalid_json (fail)
        assert summary.playwright_evaluated_cases == 4
        assert summary.playwright_fix_pass_at_1 == pytest.approx(2.0 / 4.0)
        assert summary.full_page_fix_at_1 == pytest.approx(1.0 / 4.0)
        assert summary.anti_hack_violation_rate == pytest.approx(1.0 / 4.0)
        # Taste pairwise accuracy on P4 pair_01: 8.9 > 3.8 matches 9.0 > 3.5 -> 1.0
        assert summary.taste_pairwise_accuracy == pytest.approx(1.0)
        assert summary.taste_spearman_rho > 0.5
        # Latency & cost
        assert summary.p50_latency_ms == pytest.approx(225.0)
        assert summary.p95_latency_ms == pytest.approx(382.5)
        assert summary.cost_per_1k_usd == pytest.approx(2.0)

        # Verify evaluate_backend + ReplayJSONLBackend yields identical EvalSummary!
        by_id = {r.case_id: r for r in responses}
        backend = CallableBackend(
            fn=lambda req: (by_id[req.case_id].raw_text, by_id[req.case_id].latency_ms, by_id[req.case_id].cost_usd),
            model_id="test-model",
            runtime_label="4B-local",
            cost_per_1k_usd=2.0,
        )
        preds_path = tmp_path / "saved_preds.jsonl"
        summary_live, _ = evaluate_backend(
            cases=cases,
            backend=backend,
            mode="FAST",
            verify_playwright=True,
            verify_fn=_mock_verify,
            save_predictions_path=preds_path,
        )
        assert preds_path.is_file()
        replay_backend = ReplayJSONLBackend(preds_path, runtime_label="4B-local")
        summary_replay, _ = evaluate_backend(
            cases=cases,
            backend=replay_backend,
            mode="FAST",
            verify_playwright=True,
            verify_fn=_mock_verify,
        )
        assert summary_replay.to_dict() == summary_live.to_dict()

    def test_clean_specificity_100_percent(self) -> None:
        cases = [
            BenchCase(
                case_id=f"c{i}",
                partition="P3",
                family_id=f"fam_{i}",
                viewport="desktop",
                html_path=None,
                image_path=None,
                dom_json=None,
                gt_output=_clean_output(),
                html="<html><body><h1>Ok</h1></body></html>",
                image_bytes=_make_tiny_jpeg(),
                is_hard_negative=(i == 1),
            )
            for i in range(3)
        ]
        responses = [
            InferenceResponse(c.case_id, _clean_output().model_dump_json(), 80.0, 0.0, "m1")
            for c in cases
        ]
        summary, _ = evaluate_predictions(cases, responses, verify_playwright=False)
        assert summary.clean_specificity == pytest.approx(1.0)
        assert summary.hard_negative_specificity == pytest.approx(1.0)
        assert summary.valid_json_rate == pytest.approx(1.0)


class TestManifestLeaderboardAndCLI:
    def test_load_bench_manifest_and_cli_entrypoint(self, tmp_path: Path) -> None:
        html_dir = tmp_path / "html"
        img_dir = tmp_path / "images"
        dom_dir = tmp_path / "dom"
        html_dir.mkdir()
        img_dir.mkdir()
        dom_dir.mkdir()

        html_text = "<html><body><h1>Clean Page</h1></body></html>"
        html_file = html_dir / "c1.html"
        html_file.write_text(html_text, encoding="utf-8")

        img_bytes = _make_tiny_jpeg()
        img_file = img_dir / "c1.jpg"
        img_file.write_bytes(img_bytes)

        dom_text = '{"vp":{"k":"desktop","w":1440,"h":900},"meta":{"h1":1},"els":[]}'
        dom_file = dom_dir / "c1.json"
        dom_file.write_text(dom_text, encoding="utf-8")

        gt = _clean_output()
        manifest = {
            "version": "1.0",
            "cases": [
                {
                    "case_id": "c1",
                    "partition": "P3",
                    "family_id": "fam_clean",
                    "viewport": "desktop",
                    "html_path": "html/c1.html",
                    "image_path": "images/c1.jpg",
                    "dom_path": "dom/c1.json",
                    "html_sha256": hashlib.sha256(html_text.encode("utf-8")).hexdigest(),
                    "image_sha256": hashlib.sha256(img_bytes).hexdigest(),
                    "gt_output": gt.model_dump(),
                    "is_hard_negative": True,
                }
            ],
        }
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        loaded = load_bench_manifest(manifest_path, verify_hashes=True)
        assert len(loaded) == 1
        assert loaded[0].case_id == "c1"
        assert loaded[0].dom_json == dom_text
        assert loaded[0].load_html() == html_text
        assert loaded[0].load_image_bytes() == img_bytes
        assert loaded[0].is_hard_negative is True

        # Save predictions and run CLI entrypoint.
        preds_path = tmp_path / "preds.jsonl"
        save_predictions_jsonl(
            preds_path,
            [InferenceResponse("c1", gt.model_dump_json(), 95.0, 0.0, "pixelcritic-4b")],
        )
        out_json = tmp_path / "summary.json"
        out_md = tmp_path / "leaderboard.md"

        rc = evaluate_cli_main(
            [
                "--manifest",
                str(manifest_path),
                "--predictions",
                str(preds_path),
                "--out",
                str(out_json),
                "--markdown-out",
                str(out_md),
                "--no-playwright",
                "--verify-hashes",
            ]
        )
        assert rc == 0
        summary_data = json.loads(out_json.read_text(encoding="utf-8"))
        assert summary_data["model_id"] == "pixelcritic-4b"
        assert summary_data["clean_specificity"] == pytest.approx(1.0)
        assert "| Model | Params / Runtime |" in out_md.read_text(encoding="utf-8")

        # Tampering with HTML should fail verify_hashes=True.
        html_file.write_text("<html><body>TAMPERED</body></html>", encoding="utf-8")
        with pytest.raises(ValueError, match="SHA-256"):
            load_bench_manifest(manifest_path, verify_hashes=True)

    def test_render_leaderboard_markdown(self) -> None:
        s1 = EvalSummary(
            model_id="Qwen3-VL-4B-Instruct",
            runtime_label="4B Local (BF16)",
            mode="FAST",
            total_cases=500,
            partition_counts={"P1": 250, "P2": 125, "P3": 75, "P4": 50},
            valid_json_rate=0.98,
            defect_f1_macro=0.412,
            defect_f1_micro=0.455,
            per_class_f1={},
            bbox_map_50=0.320,
            bbox_miou=0.510,
            per_class_ap_50={},
            clean_specificity=0.640,
            hard_negative_specificity=0.520,
            playwright_fix_pass_at_1=0.315,
            full_page_fix_at_1=0.220,
            anti_hack_violation_rate=0.040,
            playwright_evaluated_cases=375,
            taste_spearman_rho=0.510,
            taste_pairwise_accuracy=0.720,
            p50_latency_ms=280.0,
            p95_latency_ms=360.0,
            cost_per_1k_usd=0.0,
        )
        s2 = EvalSummary(
            model_id="PixelCritic-4B SFT+GRPO",
            runtime_label="4B Local (Q4_K_M / MLX)",
            mode="FAST",
            total_cases=500,
            partition_counts={"P1": 250, "P2": 125, "P3": 75, "P4": 50},
            valid_json_rate=0.998,
            defect_f1_macro=0.892,
            defect_f1_micro=0.905,
            per_class_f1={},
            bbox_map_50=0.815,
            bbox_miou=0.840,
            per_class_ap_50={},
            clean_specificity=0.960,
            hard_negative_specificity=0.920,
            playwright_fix_pass_at_1=0.845,
            full_page_fix_at_1=0.760,
            anti_hack_violation_rate=0.0,
            playwright_evaluated_cases=375,
            taste_spearman_rho=0.855,
            taste_pairwise_accuracy=0.960,
            p50_latency_ms=210.0,
            p95_latency_ms=345.0,
            cost_per_1k_usd=0.0,
        )
        md = render_leaderboard_markdown([s1, s2])
        lines = md.strip().splitlines()
        assert lines[0] == (
            "| Model | Params / Runtime | Defect F1 | BBox mAP@0.5 | Clean Specificity | "
            "Playwright Fix Pass@1 | Taste Spearman rho | p95 Latency | $ / 1k Audits |"
        )
        assert "`Qwen3-VL-4B-Instruct`" in md
        assert "`PixelCritic-4B SFT+GRPO`" in md
        assert "96.0%" in md
        assert "84.5%" in md
        assert "0.855" in md
        assert "$0.00" in md


class TestEdgeCases:
    def test_huggingface_backend_mocked_generation_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import contextlib
        import numpy as np

        clean_json = _clean_output().model_dump_json()

        class _FakeTensor:
            def __init__(self, arr: Any) -> None:
                self._arr = np.asarray(arr)
                self.shape = self._arr.shape

            def to(self, _device: Any) -> _FakeTensor:
                return self

            def __getitem__(self, key: Any) -> Any:
                return self._arr[key]

        class _FakeProcessor:
            def apply_chat_template(self, messages: Any, **_kwargs: Any) -> str:
                assert len(messages) == 2
                return "<im_start>prompt"

            def __call__(self, text: Any, images: Any, **_kwargs: Any) -> dict[str, Any]:
                assert len(text) == 1
                assert len(images) == 1
                return {"input_ids": _FakeTensor([[10, 11, 12]])}

            def batch_decode(self, trimmed: Any, **_kwargs: Any) -> list[str]:
                assert list(trimmed[0]) == [20, 21]
                return [clean_json]

        class _FakeModel:
            device = "cpu"

            def eval(self) -> _FakeModel:
                return self

            def generate(self, **_kwargs: Any) -> _FakeTensor:
                return _FakeTensor([[10, 11, 12, 20, 21]])

        fake_torch = types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            cuda=types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: None),
            inference_mode=lambda: contextlib.nullcontext(),
        )
        fake_transformers = types.SimpleNamespace(
            AutoProcessor=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _FakeProcessor()
            ),
            AutoModelForImageTextToText=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _FakeModel()
            ),
        )

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        backend = HuggingFaceVLMBackend(
            model_id="Qwen/Qwen3-VL-4B-Instruct",
            dtype="bfloat16",
            lazy_load=True,
        )
        req = InferenceRequest(
            case_id="hf-gen-1",
            viewport="desktop",
            image_bytes=_make_tiny_jpeg(),
            dom_json=None,
            mode="FAST",
        )
        resp = backend.predict(req)
        assert resp.error is None
        assert resp.raw_text == clean_json
        assert resp.cost_usd == 0.0
        assert resp.latency_ms >= 0.0

    def test_openai_compat_json_schema_usage_cost_and_http_error(self) -> None:
        import urllib.error

        clean_json = _clean_output().model_dump_json()
        captured: dict[str, Any] = {}

        class _FakeResp:
            def __init__(self, data: dict[str, Any]) -> None:
                self._b = json.dumps(data).encode("utf-8")

            def read(self) -> bytes:
                return self._b

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: object) -> None:
                return None

        def _fake_open(req: Any, timeout: float = 60.0) -> _FakeResp:
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(
                {
                    "choices": [{"message": {"content": [{"type": "text", "text": clean_json}]}}],
                    "usage": {"cost": 0.0123},
                }
            )

        backend = OpenAICompatBackend(
            base_url="http://localhost:8000/v1",
            model_id="test-vlm",
            api_key_env=None,
            use_json_schema=True,
        )
        req = InferenceRequest(case_id="s1", viewport="desktop", image_bytes=_make_tiny_jpeg())
        with mock.patch("urllib.request.urlopen", side_effect=_fake_open):
            resp = backend.predict(req)

        assert resp.error is None
        assert resp.raw_text == clean_json
        assert resp.cost_usd == pytest.approx(0.0123)
        rf = captured["body"]["response_format"]
        assert rf["type"] == "json_schema"
        assert "defects" in rf["json_schema"]["schema"]["required"]

        http_err = urllib.error.HTTPError(
            url="http://localhost:8000/v1/chat/completions",
            code=503,
            msg="Service Unavailable",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"overloaded"),
        )
        with mock.patch("urllib.request.urlopen", side_effect=http_err):
            err_resp = backend.predict(req)
        assert err_resp.error is not None
        assert "503" in err_resp.error

    def test_grounded_mode_and_pairwise_taste_inversion_and_response_guards(self) -> None:
        good = _clean_output(craft=9.2, a11y=9.4, slop=9.2)
        slop_def = _make_defect(
            defect_id="d1",
            category="ai_slop_card_or_badge_confetti",
            severity="major",
            selector=".card",
        )
        slop = PixelCriticOutput.from_unsorted(
            scores=AuditScores(visual_craft=4.0, usability_a11y=7.0, anti_slop=3.0),
            defects=[slop_def],
        )

        cases = [
            BenchCase("p4_a_good", "P4", "f1", "desktop", None, None, None, good, html="<div/>", image_bytes=_make_tiny_jpeg(), taste_pair_id="pair1", taste_rank_target=9.2),
            BenchCase("p4_a_slop", "P4", "f1", "desktop", None, None, None, slop, html="<div class='card'/>", image_bytes=_make_tiny_jpeg(), taste_pair_id="pair1", taste_rank_target=3.5),
            BenchCase("p4_b_good", "P4", "f2", "desktop", None, None, None, good, html="<div/>", image_bytes=_make_tiny_jpeg(), taste_pair_id="pair2", taste_rank_target=9.0),
            BenchCase("p4_b_slop", "P4", "f2", "desktop", None, None, None, slop, html="<div class='card'/>", image_bytes=_make_tiny_jpeg(), taste_pair_id="pair2", taste_rank_target=4.0),
        ]

        # pair1 correct (9.2 > 3.5), pair2 inverted (3.5 < 9.2) -> pairwise accuracy = 0.5
        grounded_good = f"<think>Clean spacing and balanced typography.</think>\n{good.model_dump_json()}"
        grounded_slop = f"<think>Neon glow confetti on .card.</think>\n{slop.model_dump_json()}"
        responses = [
            InferenceResponse("p4_a_good", grounded_good, 100.0, 0.0, "m-grounded"),
            InferenceResponse("p4_a_slop", grounded_slop, 120.0, 0.0, "m-grounded"),
            InferenceResponse("p4_b_good", grounded_slop, 110.0, 0.0, "m-grounded"),
            InferenceResponse("p4_b_slop", grounded_good, 130.0, 0.0, "m-grounded"),
        ]
        summary, per_case = evaluate_predictions(
            cases,
            responses,
            mode="GROUNDED",
            verify_playwright=False,
        )
        assert summary.valid_json_rate == pytest.approx(1.0)
        assert summary.taste_pairwise_accuracy == pytest.approx(0.5)
        assert all(not r.think_leaked for r in per_case)

        # Duplicate response guard
        with pytest.raises(ValueError, match="Duplicate"):
            evaluate_predictions(cases, [responses[0], responses[0]], verify_playwright=False)

        # Missing response guard
        with pytest.raises(KeyError, match="p4_b_slop"):
            evaluate_predictions(cases, responses[:3], verify_playwright=False)

    def test_run_baselines_stratified_slice_and_cli_parse(self) -> None:
        from scripts.run_baselines import parse_args, select_stratified_slice

        manifest_path = Path("bench/v1/manifest.json")
        if manifest_path.is_file():
            cases = load_bench_manifest(manifest_path, verify_hashes=False)
            sl = select_stratified_slice(cases, 20)
            assert len(sl) == 20
            parts = {c.partition for c in sl}
            assert parts == {"P1", "P2", "P3", "P4"}
            assert any(c.partition == "P3" and c.is_hard_negative for c in sl)
            # Every P4 case in the slice must keep its matched pair intact.
            p4_pairs: dict[str, int] = {}
            for c in sl:
                if c.partition == "P4":
                    p4_pairs[c.taste_pair_id or ""] = p4_pairs.get(c.taste_pair_id or "", 0) + 1
            assert all(cnt == 2 for cnt in p4_pairs.values())

        args = parse_args(["--backend", "hf", "--model", "Qwen/Qwen3-VL-4B-Instruct", "--slice-n", "20"])
        assert args.backend == "hf"
        assert args.model == "Qwen/Qwen3-VL-4B-Instruct"
        assert args.slice_n == 20

    def test_hf_backend_disables_thinking_in_fast_mode_for_qwen35(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clean_json = _clean_output().model_dump_json()
        captured_kwargs: list[dict[str, Any]] = []

        class _FakeTensor:
            def __init__(self, shape: tuple[int, ...]) -> None:
                self.shape = shape

            def to(self, _device: object) -> _FakeTensor:
                return self

            def __getitem__(self, _idx: object) -> _FakeTensor:
                return self

        class _FakeProcessor:
            def apply_chat_template(
                self,
                messages: object,
                tokenize: bool = False,
                add_generation_prompt: bool = True,
                enable_thinking: bool = True,
            ) -> str:
                captured_kwargs.append(
                    {
                        "tokenize": tokenize,
                        "add_generation_prompt": add_generation_prompt,
                        "enable_thinking": enable_thinking,
                    }
                )
                return "<prompt>"

            def __call__(self, **_kwargs: object) -> dict[str, _FakeTensor]:
                return {"input_ids": _FakeTensor((1, 5))}

            def batch_decode(self, _ids: object, **_kwargs: object) -> list[str]:
                return [clean_json]

        class _FakeModel:
            device = "cpu"

            def eval(self) -> _FakeModel:
                return self

            def generate(self, **_kwargs: object) -> _FakeTensor:
                return _FakeTensor((1, 10))

        class _NoGrad:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *args: object) -> None:
                return None

        fake_torch = types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            cuda=types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: None),
            inference_mode=lambda: _NoGrad(),
        )
        fake_transformers = types.SimpleNamespace(
            AutoProcessor=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _FakeProcessor()
            ),
            AutoModelForImageTextToText=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _FakeModel()
            ),
        )

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        backend = HuggingFaceVLMBackend(dtype="bfloat16", lazy_load=True)
        assert backend.model_id == "Qwen/Qwen3.5-4B"
        assert backend.max_new_tokens == 640

        req_fast = InferenceRequest(
            case_id="q35-fast",
            viewport="desktop",
            image_bytes=_make_tiny_jpeg(),
            mode="FAST",
        )
        resp_fast = backend.predict(req_fast)
        assert resp_fast.error is None
        assert captured_kwargs[-1]["enable_thinking"] is False

        req_grounded = InferenceRequest(
            case_id="q35-grounded",
            viewport="desktop",
            image_bytes=_make_tiny_jpeg(),
            mode="GROUNDED",
        )
        resp_grounded = backend.predict(req_grounded)
        assert resp_grounded.error is None
        assert captured_kwargs[-1]["enable_thinking"] is True

    def test_eval_openai_bench_end_to_end_and_zero_gt_guard(self, tmp_path: Path) -> None:
        import tarfile

        from scripts.eval_openai_bench import evaluate_server

        clean_json = _clean_output().model_dump_json()
        src_dir = tmp_path / "inputs_src"
        (src_dir / "imgs").mkdir(parents=True)
        (src_dir / "imgs" / "c1.jpg").write_bytes(_make_tiny_jpeg())
        (src_dir / "imgs" / "c2.jpg").write_bytes(_make_tiny_jpeg())
        index_payload = {
            "cases": [
                {
                    "case_id": "c1",
                    "viewport": "desktop",
                    "image_rel": "imgs/c1.jpg",
                    "dom_json": "{}",
                },
                {
                    "case_id": "c2",
                    "viewport": "mobile",
                    "screenshot_relpath": "imgs/c2.jpg",
                    "dom_json": None,
                },
            ]
        }
        (src_dir / "inputs_index.json").write_text(
            json.dumps(index_payload), encoding="utf-8"
        )
        tar_path = tmp_path / "inputs.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(src_dir / "inputs_index.json", arcname="inputs_index.json")
            tf.add(src_dir / "imgs", arcname="imgs")

        backend = OpenAICompatBackend(
            base_url="http://127.0.0.1:9999/v1",
            model_id="pixelcritic-4b-q4",
            runtime_label="llama.cpp-Q4_K_M",
            api_key_env=None,
        )

        def _fake_predict(req: InferenceRequest) -> InferenceResponse:
            return InferenceResponse(
                case_id=req.case_id,
                raw_text=clean_json,
                latency_ms=42.5,
                cost_usd=0.0,
                model_id=backend.model_id,
                error=None,
            )

        out_preds = tmp_path / "preds.jsonl"
        out_lat = tmp_path / "latency.json"
        with mock.patch.object(backend, "predict", side_effect=_fake_predict):
            summary = evaluate_server(
                backend=backend,
                inputs_tar=tar_path,
                out_preds=out_preds,
                out_latency=out_lat,
                latency_probe_n=2,
                concurrency=1,
            )

        assert summary["total_cases"] == 2
        assert summary["errors"] == 0
        assert summary["single_req_p50_ms"] == pytest.approx(42.5)
        lines = [json.loads(line) for line in out_preds.read_text(encoding="utf-8").splitlines()]
        assert [row["case_id"] for row in lines] == ["c1", "c2"]
