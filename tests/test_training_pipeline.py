# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Comprehensive tests for Phase 3/4 SFT, GSPO+DAPO RLVR, and merge/export pipeline."""

from __future__ import annotations

import io
import json
import math
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from pixelcritic.oracle.browser_pool import BrowserPool
from pixelcritic.oracle.detector import detect_defects
from pixelcritic.runtime.backends import build_audit_prompt, system_prompt_for_mode
from pixelcritic.training.data_utils import (
    IGNORE_INDEX,
    GRPOPromptRecord,
    ParquetSFTSamples,
    apply_chat_template_compat,
    atomic_mirror_checkpoint,
    build_sft_messages,
    compute_cosine_lr,
    compute_prompt_length_verified,
    find_latest_checkpoint,
    load_grpo_prompts,
    load_training_config,
    mask_assistant_labels,
    prune_old_checkpoints,
    resolve_lora_target_modules,
)
from pixelcritic.training.merge_and_export import (
    build_gguf_export_commands,
    parse_quant_list,
    resolve_llama_cpp_tools,
)
from pixelcritic.training.train_grpo import (
    GRPOConfig,
    _build_completion_mask_torch,
    _compute_completion_logprobs,
    _slice_vlm_inputs,
    build_arg_parser as build_grpo_parser,
    compute_group_advantages,
    compute_gspo_dapo_loss,
    compute_gspo_dapo_loss_torch,
    score_prompt_rollouts,
)
from pixelcritic.training.train_sft import (
    SFTConfig,
    build_arg_parser as build_sft_parser,
    collate_sft_batch,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


def _make_jpeg_bytes(width: int = 64, height: int = 40, color: tuple[int, int, int] = (240, 238, 232)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def _make_clean_assistant_json() -> str:
    return json.dumps(
        {
            "verdict": "clean",
            "scores": {"visual_craft": 9.3, "usability_a11y": 9.5, "anti_slop": 9.4},
            "defects": [],
        }
    )


def _write_sft_shards(base_dir: Path, num_shards: int = 3, rows_per_shard: int = 6) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    img_bytes = _make_jpeg_bytes()
    clean_json = _make_clean_assistant_json()
    for shard_idx in range(num_shards):
        rows: list[dict[str, Any]] = []
        for local_idx in range(rows_per_shard):
            global_idx = shard_idx * rows_per_shard + local_idx
            mode = "FAST" if global_idx % 2 == 0 else "GROUNDED"
            dom_mode = ("full", "no_flags", "vision_only")[global_idx % 3]
            dom_json = None if dom_mode == "vision_only" else '{"vp":{"k":"desktop"}}'
            assistant_text = (
                clean_json
                if mode == "FAST"
                else f"<think>Verified fold alignment and contrast.</think>\n{clean_json}"
            )
            rows.append(
                {
                    "case_id": f"case_{global_idx:04d}",
                    "stream": "stream_a" if shard_idx < 2 else "stream_b",
                    "family_id": f"fam_{shard_idx}",
                    "viewport": "desktop" if global_idx % 2 == 0 else "mobile",
                    "mode": mode,
                    "dom_mode": dom_mode,
                    "dom_json": dom_json,
                    "image_bytes": img_bytes,
                    "assistant_text": assistant_text,
                    "verdict": "clean",
                    "categories": [],
                    "is_hard_negative": bool(global_idx % 4 == 0),
                    "gt_scores_json": json.dumps(
                        {"visual_craft": 9.3, "usability_a11y": 9.5, "anti_slop": 9.4}
                    ),
                    "phash64_hex": f"{global_idx:016x}",
                    "roundtrip_verified": True,
                }
            )
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, base_dir / f"shard_{shard_idx:03d}.parquet", row_group_size=3)


def _write_grpo_shard(path: Path, html: str, gt_output_json: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img_bytes = _make_jpeg_bytes()
    rows = [
        {
            "case_id": "grpo_0001",
            "stream": "stream_a",
            "family_id": "fam_a",
            "viewport": "desktop",
            "mode": "FAST",
            "dom_mode": "full",
            "dom_json": '{"vp":{"k":"desktop"}}',
            "image_bytes": img_bytes,
            "assistant_text": gt_output_json,
            "verdict": "broken",
            "categories": ["wcag_contrast_fail"],
            "is_hard_negative": False,
            "gt_scores_json": json.dumps(
                {"visual_craft": 7.5, "usability_a11y": 4.0, "anti_slop": 9.0}
            ),
            "phash64_hex": "0000000000000001",
            "roundtrip_verified": True,
            "html": html,
            "gt_output_json": gt_output_json,
        },
        {
            "case_id": "grpo_0002",
            "stream": "stream_a",
            "family_id": "fam_b",
            "viewport": "mobile",
            "mode": "GROUNDED",
            "dom_mode": "vision_only",
            "dom_json": None,
            "image_bytes": img_bytes,
            "assistant_text": _make_clean_assistant_json(),
            "verdict": "clean",
            "categories": [],
            "is_hard_negative": True,
            "gt_scores_json": json.dumps(
                {"visual_craft": 9.3, "usability_a11y": 9.5, "anti_slop": 9.4}
            ),
            "phash64_hex": "0000000000000002",
            "roundtrip_verified": True,
            "html": "<html><body><main><h1>Clean</h1></main></body></html>",
            "gt_output_json": _make_clean_assistant_json(),
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)


# ---------------------------------------------------------------------------
# 1. YAML Config Validation Tests (All 4 Configs)
# ---------------------------------------------------------------------------


def test_all_four_yaml_configs_load_and_validate() -> None:
    sft_4b = load_training_config(CONFIGS_DIR / "sft_qwen3vl_4b.yaml")
    assert sft_4b["stage"] == "sft"
    assert sft_4b["model_id"] == "Qwen/Qwen3-VL-4B-Instruct"
    assert sft_4b["lora"]["r"] == 32
    assert sft_4b["lora"]["lora_alpha"] == 64
    assert sft_4b["lora"]["lora_dropout"] == pytest.approx(0.05)
    assert sft_4b["lora"]["freeze_vision_encoder"] is True
    assert sft_4b["lora"]["train_projector"] is True
    assert sft_4b["max_seq_len"] >= 3584
    assert sft_4b["training"]["learning_rate"] == pytest.approx(1.5e-4)
    assert sft_4b["training"]["epochs"] == 2
    assert sft_4b["training"]["effective_batch_size"] == 32
    assert sft_4b["training"]["save_steps"] == 250

    sft_35 = load_training_config(CONFIGS_DIR / "sft_qwen35_4b.yaml")
    assert sft_35["stage"] == "sft"
    assert sft_35["model_id"] == "Qwen/Qwen3.5-4B"
    assert sft_35["enable_thinking_in_fast"] is False
    # Apples-to-apples Phase 3A bake-off parity with Qwen3-VL-4B
    assert sft_35["max_seq_len"] >= 3584
    assert sft_35["lora"]["r"] == sft_4b["lora"]["r"]
    assert sft_35["lora"]["lora_alpha"] == sft_4b["lora"]["lora_alpha"]
    assert sft_35["training"]["learning_rate"] == pytest.approx(sft_4b["training"]["learning_rate"])
    assert sft_35["training"]["effective_batch_size"] == sft_4b["training"]["effective_batch_size"]

    sft_2b = load_training_config(CONFIGS_DIR / "sft_qwen3vl_2b.yaml")
    assert sft_2b["stage"] == "sft"
    assert sft_2b["model_id"] == "Qwen/Qwen3-VL-2B-Instruct"
    assert sft_2b["max_seq_len"] >= 3584
    assert sft_2b["lora"]["r"] == 32
    assert sft_2b["lora"]["lora_alpha"] == 64
    assert sft_2b["training"]["learning_rate"] == pytest.approx(2.0e-4)
    assert sft_2b["training"]["epochs"] == 2
    assert sft_2b["training"]["effective_batch_size"] == 32

    grpo_4b = load_training_config(CONFIGS_DIR / "grpo_qwen3vl_4b.yaml")
    assert grpo_4b["stage"] == "grpo"
    assert grpo_4b["model_id"] == "Qwen/Qwen3-VL-4B-Instruct"
    g = grpo_4b["grpo"]
    assert g["group_size"] == 4
    assert g["auto_group_size_80gb"] == 8
    assert g["learning_rate"] == pytest.approx(5.0e-6)
    assert g["kl_beta"] == pytest.approx(0.02)
    assert g["clip_low"] == pytest.approx(0.20)
    assert g["clip_high"] == pytest.approx(0.28)
    assert g["temperature"] == pytest.approx(0.85)
    assert g["top_p"] == pytest.approx(0.95)
    assert grpo_4b["max_prompt_len"] >= 2816
    assert g["max_new_tokens"] >= 640
    assert g["save_steps"] == 50
    assert g["max_steps"] == 400


def test_invalid_yaml_config_raises(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("stage: unknown\nmodel_id: Qwen/Qwen3-VL-4B-Instruct\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stage"):
        load_training_config(bad_cfg)


def test_cli_overrides_into_sft_and_grpo_configs() -> None:
    sft_yaml = load_training_config(CONFIGS_DIR / "sft_qwen3vl_4b.yaml")
    sft_args = build_sft_parser().parse_args(
        [
            "--data-dir",
            "data/sft",
            "--output-dir",
            "out/sft",
            "--max-samples",
            "2000",
            "--batch-size",
            "4",
            "--lr",
            "1e-4",
            "--save-steps",
            "100",
            "--resume",
        ]
    )
    resolved = SFTConfig.from_yaml_and_args(sft_yaml, sft_args)
    assert resolved.max_samples == 2000
    assert resolved.per_device_batch_size == 4
    assert resolved.grad_accum_steps == 8  # effective_batch_size=32 / batch_size=4
    assert resolved.learning_rate == pytest.approx(1e-4)
    assert resolved.save_steps == 100
    assert resolved.resume is True

    # Cosine LR warmup + decay check
    assert compute_cosine_lr(0, 100, 1e-4, warmup_steps=10) == pytest.approx(1e-5)
    assert compute_cosine_lr(9, 100, 1e-4, warmup_steps=10) == pytest.approx(1e-4)
    assert compute_cosine_lr(100, 100, 1e-4, warmup_steps=10, min_lr_ratio=0.05) == pytest.approx(
        5e-6
    )


# ---------------------------------------------------------------------------
# 2. Parquet SFT & GRPO Dataset Loader Tests
# ---------------------------------------------------------------------------


def test_parquet_sft_samples_lazy_sharding_determinism_and_max_samples(tmp_path: Path) -> None:
    shard_dir = tmp_path / "sft_shards"
    _write_sft_shards(shard_dir, num_shards=3, rows_per_shard=6)

    ds_full_a = ParquetSFTSamples(shard_dir, seed=7, shuffle=True, strict_schema=True)
    ds_full_b = ParquetSFTSamples(shard_dir, seed=7, shuffle=True, strict_schema=True)
    assert len(ds_full_a) == 18
    assert len(ds_full_a.shard_paths) == 3
    ids_a = [ds_full_a[i]["case_id"] for i in range(len(ds_full_a))]
    ids_b = [ds_full_b[i]["case_id"] for i in range(len(ds_full_b))]
    assert ids_a == ids_b
    assert len(set(ids_a)) == 18

    # Bounded row-group cache never exceeds max_cached_row_groups
    assert len(ds_full_a._reader._rg_cache) <= 2

    # max_samples samples uniformly across shards (not just shard 0)
    ds_sub = ParquetSFTSamples(shard_dir, max_samples=8, seed=123, shuffle=True)
    assert len(ds_sub) == 8
    families = {ds_sub[i]["family_id"] for i in range(len(ds_sub))}
    assert len(families) >= 2

    # Epoch-ordered iteration covers every element once
    ep0 = ds_sub.ordered_indices_for_epoch(0)
    ep1 = ds_sub.ordered_indices_for_epoch(1)
    assert sorted(ep0) == list(range(8))
    assert sorted(ep1) == list(range(8))


def test_load_grpo_prompts_and_ground_truth_conversion(tmp_path: Path) -> None:
    gt_json = json.dumps(
        {
            "verdict": "broken",
            "scores": {"visual_craft": 7.5, "usability_a11y": 4.0, "anti_slop": 9.0},
            "defects": [
                {
                    "id": "d1",
                    "category": "wcag_contrast_fail",
                    "severity": "critical",
                    "viewport": "desktop",
                    "bbox_1000": [100, 100, 300, 160],
                    "selector": "#cta",
                    "explanation": "Low contrast button text.",
                    "css_patch": {"selector": "#cta", "declarations": {"color": "#111111"}},
                }
            ],
        }
    )
    parquet_path = tmp_path / "grpo_prompts.parquet"
    _write_grpo_shard(parquet_path, "<html><body><button id='cta'>Go</button></body></html>", gt_json)

    prompts = load_grpo_prompts(parquet_path, shuffle=False)
    assert len(prompts) == 2
    rec0 = prompts[0]
    assert isinstance(rec0, GRPOPromptRecord)
    gt0 = rec0.to_ground_truth_record()
    assert gt0.viewport == "desktop"
    assert len(gt0.defects) == 1
    assert gt0.scores["usability_a11y"] == pytest.approx(4.0)

    rec1 = prompts[1]
    gt1 = rec1.to_ground_truth_record()
    assert gt1.viewport == "mobile"
    assert len(gt1.defects) == 0


# ---------------------------------------------------------------------------
# 3. Multimodal Chat Formatting & Assistant-Only Label Masking
# ---------------------------------------------------------------------------


def test_build_sft_messages_fast_grounded_and_vision_only() -> None:
    img_bytes = _make_jpeg_bytes()
    clean_json = _make_clean_assistant_json()

    # FAST with full DOM
    row_fast = {
        "viewport": "desktop",
        "mode": "FAST",
        "dom_mode": "full",
        "dom_json": '{"vp":{"k":"desktop","w":1440,"h":900}}',
        "image_bytes": img_bytes,
        "assistant_text": clean_json,
    }
    msgs_fast = build_sft_messages(row_fast)
    assert [m["role"] for m in msgs_fast] == ["system", "user", "assistant"]
    assert msgs_fast[0]["content"][0]["text"] == system_prompt_for_mode("FAST")
    assert isinstance(msgs_fast[1]["content"][0]["image"], Image.Image)
    assert msgs_fast[1]["content"][1]["text"] == build_audit_prompt(
        "desktop", row_fast["dom_json"], mode="FAST"
    )
    assert msgs_fast[2]["content"][0]["text"] == clean_json

    # GROUNDED with think + JSON
    grounded_ans = f"<think>No defects visible.</think>\n{clean_json}"
    row_grounded = {
        "viewport": "mobile",
        "mode": "GROUNDED",
        "dom_mode": "no_flags",
        "dom_json": '{"vp":{"k":"mobile","w":390,"h":844}}',
        "image_bytes": img_bytes,
        "assistant_text": grounded_ans,
    }
    msgs_grounded = build_sft_messages(row_grounded)
    assert msgs_grounded[0]["content"][0]["text"] == system_prompt_for_mode("GROUNDED")
    assert msgs_grounded[1]["content"][1]["text"] == build_audit_prompt(
        "mobile", row_grounded["dom_json"], mode="GROUNDED"
    )
    assert msgs_grounded[2]["content"][0]["text"] == grounded_ans

    # Vision-only (dom_json=None and dom_mode='vision_only' overriding stray dom_json)
    row_vision_only = {
        "viewport": "desktop",
        "mode": "FAST",
        "dom_mode": "vision_only",
        "dom_json": None,
        "image_bytes": img_bytes,
        "assistant_text": clean_json,
    }
    msgs_vo = build_sft_messages(row_vision_only, include_assistant=False)
    assert [m["role"] for m in msgs_vo] == ["system", "user"]
    assert "PRUNED_DOM_JSON: NONE (vision-only audit)" in msgs_vo[1]["content"][1]["text"]
    assert msgs_vo[1]["content"][1]["text"] == build_audit_prompt("desktop", None, mode="FAST")


def test_apply_chat_template_compat_handles_qwen35_and_legacy_processors() -> None:
    calls: list[dict[str, Any]] = []

    class Qwen35ProcessorStub:
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
        ) -> str:
            calls.append({"enable_thinking": enable_thinking, "gen": add_generation_prompt})
            return f"think={enable_thinking}"

    class LegacyProcessorStub:
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
        ) -> str:
            return "legacy_ok"

    out_fast = apply_chat_template_compat(
        Qwen35ProcessorStub(), [], add_generation_prompt=True, mode="FAST"
    )
    assert out_fast == "think=False"
    assert calls[-1]["enable_thinking"] is False

    out_legacy = apply_chat_template_compat(
        LegacyProcessorStub(), [], add_generation_prompt=True, mode="FAST"
    )
    assert out_legacy == "legacy_ok"


def test_mask_assistant_labels_and_boundary_verification() -> None:
    # Simulated Qwen3-VL / Qwen3.5 sequence:
    # [sys... (10,11), <|im_start|>=151644, assistant=77091, \n=198, completion=(501,502,151645), pad=0,0]
    header = [151644, 77091, 198]
    prompt_a = [10, 11, 12, *header]  # len = 6
    full_a = [*prompt_a, 501, 502, 151645, 0, 0]

    prompt_b = [20, 21, *header]  # len = 5
    full_b = [*prompt_b, 601, 602, 603, 151645, 0, 0]

    len_a = compute_prompt_length_verified(full_a[:9], prompt_a, assistant_header_ids=header)
    len_b = compute_prompt_length_verified(full_b[:9], prompt_b, assistant_header_ids=header)
    assert len_a == 6
    assert len_b == 5

    # Pure Python list
    labels_py = mask_assistant_labels([full_a, full_b], [len_a, len_b], pad_token_id=0)
    assert labels_py[0] == [
        IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX,
        501, 502, 151645,
        IGNORE_INDEX, IGNORE_INDEX,
    ]
    assert labels_py[1] == [
        IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX,
        601, 602, 603, 151645,
        IGNORE_INDEX, IGNORE_INDEX,
    ]

    # NumPy ndarray
    arr = np.asarray([full_a, full_b], dtype=np.int64)
    labels_np = mask_assistant_labels(arr, [len_a, len_b], pad_token_id=0)
    assert isinstance(labels_np, np.ndarray)
    assert labels_np.tolist() == labels_py

    # Left-padded 1D sequence
    left_padded = [0, 0, *prompt_b, 701, 702, 151645]
    labels_left = mask_assistant_labels(left_padded, len_b, pad_token_id=0)
    assert labels_left == [IGNORE_INDEX] * 7 + [701, 702, 151645]

    # PyTorch Tensor parity (if torch installed)
    torch = pytest.importorskip("torch")
    t_ids = torch.tensor([full_a, full_b], dtype=torch.long)
    t_labels = mask_assistant_labels(t_ids, [len_a, len_b], pad_token_id=0)
    assert isinstance(t_labels, torch.Tensor)
    assert t_labels.tolist() == labels_py

    # Divergent prompt must raise ValueError
    with pytest.raises(ValueError, match="diverges"):
        compute_prompt_length_verified([1, 2, 3, 4, 5, 6], [9, 9, 9, 9])


# ---------------------------------------------------------------------------
# 4. Dynamic LoRA Target Resolution (Mock + Real Qwen3-VL / Qwen3.5 Trees)
# ---------------------------------------------------------------------------


class _MockLinear:
    def __init__(self, in_f: int = 16, out_f: int = 16) -> None:
        self.in_features = in_f
        self.out_features = out_f


class _MockNonLinear:
    pass


class _MockVLMModel:
    def __init__(self, modules: list[tuple[str, Any]]) -> None:
        self._modules = modules

    def named_modules(self) -> list[tuple[str, Any]]:
        return list(self._modules)


def test_resolve_lora_target_modules_qwen3vl_and_qwen35_mocks() -> None:
    mock_model = _MockVLMModel(
        [
            ("", _MockNonLinear()),
            # Frozen vision encoder backbone (MUST be excluded — even linear_fc1/2 & q_proj!)
            ("model.visual.patch_embed.proj", _MockLinear()),
            ("model.visual.blocks.0.attn.qkv", _MockLinear()),
            ("model.visual.blocks.0.attn.proj", _MockLinear()),
            ("model.visual.blocks.0.mlp.linear_fc1", _MockLinear()),
            ("model.visual.blocks.0.mlp.linear_fc2", _MockLinear()),
            ("vision_tower.encoder.layers.0.self_attn.q_proj", _MockLinear()),
            # Multimodal mergers / projectors (MUST be included!)
            ("model.visual.merger.linear_fc1", _MockLinear()),
            ("model.visual.merger.linear_fc2", _MockLinear()),
            ("model.visual.deepstack_merger_list.0.linear_fc1", _MockLinear()),
            ("multi_modal_projector.linear_1", _MockLinear()),
            # LLM full-attention + MLP + Qwen3.5 linear_attn (MUST be included!)
            ("model.language_model.layers.0.self_attn.q_proj", _MockLinear()),
            ("model.language_model.layers.0.self_attn.k_proj", _MockLinear()),
            ("model.language_model.layers.0.self_attn.v_proj", _MockLinear()),
            ("model.language_model.layers.0.self_attn.o_proj", _MockLinear()),
            ("model.language_model.layers.0.mlp.gate_proj", _MockLinear()),
            ("model.language_model.layers.0.mlp.up_proj", _MockLinear()),
            ("model.language_model.layers.0.mlp.down_proj", _MockLinear()),
            ("model.language_model.layers.1.linear_attn.in_proj_qkv", _MockLinear()),
            ("model.language_model.layers.1.linear_attn.in_proj_z", _MockLinear()),
            ("model.language_model.layers.1.linear_attn.in_proj_b", _MockLinear()),
            ("model.language_model.layers.1.linear_attn.in_proj_a", _MockLinear()),
            ("model.language_model.layers.1.linear_attn.out_proj", _MockLinear()),
            # Output head (MUST be excluded!)
            ("lm_head", _MockLinear()),
        ]
    )

    targets = resolve_lora_target_modules(
        mock_model, train_projector=True, freeze_vision_encoder=True
    )
    target_set = set(targets)

    # All LLM + Qwen3.5 linear_attn + projector layers included
    for expected in (
        "model.visual.merger.linear_fc1",
        "model.visual.merger.linear_fc2",
        "model.visual.deepstack_merger_list.0.linear_fc1",
        "multi_modal_projector.linear_1",
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.k_proj",
        "model.language_model.layers.0.self_attn.v_proj",
        "model.language_model.layers.0.self_attn.o_proj",
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.1.linear_attn.in_proj_qkv",
        "model.language_model.layers.1.linear_attn.in_proj_z",
        "model.language_model.layers.1.linear_attn.in_proj_b",
        "model.language_model.layers.1.linear_attn.in_proj_a",
        "model.language_model.layers.1.linear_attn.out_proj",
    ):
        assert expected in target_set, f"Missing expected LoRA target: {expected}"

    # Vision encoder blocks, patch_embed, vision_tower, and lm_head strictly excluded
    for forbidden in (
        "model.visual.patch_embed.proj",
        "model.visual.blocks.0.attn.qkv",
        "model.visual.blocks.0.attn.proj",
        "model.visual.blocks.0.mlp.linear_fc1",
        "model.visual.blocks.0.mlp.linear_fc2",
        "vision_tower.encoder.layers.0.self_attn.q_proj",
        "lm_head",
    ):
        assert forbidden not in target_set, f"Frozen/excluded module leaked into LoRA: {forbidden}"


# ---------------------------------------------------------------------------
# 5. GSPO + DAPO Math Verification (Asymmetric Clipping, Zero-Var Skip, Torch Parity)
# ---------------------------------------------------------------------------


def test_gspo_dapo_asymmetric_clipping_and_zero_variance_skip() -> None:
    # A. Zero-variance group -> DAPO dynamic sampling skips cleanly
    adv_zero, skipped_zero = compute_group_advantages([0.75, 0.75, 0.75, 0.75])
    assert skipped_zero is True
    assert adv_zero == [0.0, 0.0, 0.0, 0.0]

    res_skip = compute_gspo_dapo_loss(
        logp_theta=[-1.0, -1.0, -1.0, -1.0],
        logp_old=[-1.0, -1.0, -1.0, -1.0],
        logp_ref=[-1.0, -1.0, -1.0, -1.0],
        rewards=[0.5, 0.5, 0.5, 0.5],
    )
    assert res_skip.skipped is True
    assert res_skip.loss == 0.0

    # B. Exact asymmetric DAPO bounds [1 - 0.20, 1 + 0.28] = [0.80, 1.28]
    # Rewards [1.0, 0.0] -> advantages [+1.0, -1.0] (up to 1e-6 eps)
    # Test 1: ratio = 1.25 for A > 0 (inside (1.20, 1.28)) -> NOT clipped under DAPO!
    log_125 = math.log(1.25)
    res_unclipped = compute_gspo_dapo_loss(
        logp_theta=[-1.0 + log_125, -1.0],
        logp_old=[-1.0, -1.0],
        logp_ref=[-1.0 + log_125, -1.0],
        rewards=[1.0, 0.0],
        clip_low=0.20,
        clip_high=0.28,
        kl_beta=0.0,
    )
    assert res_unclipped.skipped is False
    assert res_unclipped.ratios[0] == pytest.approx(1.25, rel=1e-5)
    assert res_unclipped.clipped_ratios[0] == pytest.approx(1.25, rel=1e-5)
    assert res_unclipped.clip_fraction == pytest.approx(0.0)

    # Test 2: ratio = 1.50 for A > 0 -> clipped at 1.28 (NOT 1.20!); ratio = 0.60 for A < 0 -> clipped at 0.80!
    log_150 = math.log(1.50)
    log_060 = math.log(0.60)
    res_clipped = compute_gspo_dapo_loss(
        logp_theta=[-1.0 + log_150, -1.0 + log_060],
        logp_old=[-1.0, -1.0],
        logp_ref=[-1.0 + log_150, -1.0 + log_060],  # KL = 0
        rewards=[1.0, 0.0],
        clip_low=0.20,
        clip_high=0.28,
        kl_beta=0.02,
    )
    assert res_clipped.ratios[0] == pytest.approx(1.50, rel=1e-5)
    assert res_clipped.clipped_ratios[0] == pytest.approx(1.28, rel=1e-5)
    assert res_clipped.ratios[1] == pytest.approx(0.60, rel=1e-5)
    assert res_clipped.clipped_ratios[1] == pytest.approx(0.80, rel=1e-5)
    assert res_clipped.clip_fraction == pytest.approx(1.0)
    assert res_clipped.kl == pytest.approx(0.0, abs=1e-9)
    # min(1.50*A0, 1.28*A0) = 1.28*A0; min(0.60*A1, 0.80*A1) = 0.80*A1 (since A1 < 0!)
    expected_surr = 0.5 * (1.28 * res_clipped.advantages[0] + 0.80 * res_clipped.advantages[1])
    assert res_clipped.policy_loss == pytest.approx(-expected_surr, rel=1e-5)


def test_gspo_dapo_torch_matches_numpy_and_backpropagates() -> None:
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(7)
    logp_old_np = -rng.uniform(0.5, 2.5, size=(4, 6))
    logp_theta_np = logp_old_np + rng.uniform(-0.35, 0.35, size=(4, 6))
    logp_ref_np = logp_old_np - 0.1
    mask_np = np.array(
        [
            [1, 1, 1, 1, 1, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    rewards = [0.95, 0.40, 0.15, 0.0]

    np_res = compute_gspo_dapo_loss(
        logp_theta=logp_theta_np,
        logp_old=logp_old_np,
        logp_ref=logp_ref_np,
        rewards=rewards,
        completion_mask=mask_np,
        clip_low=0.20,
        clip_high=0.28,
        kl_beta=0.02,
    )

    t_theta = torch.tensor(logp_theta_np, dtype=torch.float32, requires_grad=True)
    t_old = torch.tensor(logp_old_np, dtype=torch.float32)
    t_ref = torch.tensor(logp_ref_np, dtype=torch.float32)
    t_mask = torch.tensor(mask_np, dtype=torch.float32)

    t_loss, t_stats = compute_gspo_dapo_loss_torch(
        token_logp_theta=t_theta,
        token_logp_old=t_old,
        token_logp_ref=t_ref,
        completion_mask=t_mask,
        rewards=rewards,
        clip_low=0.20,
        clip_high=0.28,
        kl_beta=0.02,
    )
    assert t_stats["skipped"] is False
    assert t_stats["loss"] == pytest.approx(np_res.loss, rel=1e-5, abs=1e-6)
    assert t_stats["policy_loss"] == pytest.approx(np_res.policy_loss, rel=1e-5, abs=1e-6)
    assert t_stats["kl"] == pytest.approx(np_res.kl, rel=1e-5, abs=1e-6)
    assert t_stats["kl"] > 0.0

    t_loss.backward()
    assert t_theta.grad is not None
    assert torch.isfinite(t_theta.grad).all()
    # Masked-out padding positions MUST receive strictly zero gradient!
    assert float(t_theta.grad[t_mask == 0].abs().max().item()) == 0.0
    assert float(t_theta.grad[t_mask == 1].abs().max().item()) > 0.0


# ---------------------------------------------------------------------------
# 6. Live Playwright Reward-Server Bridge Test
# ---------------------------------------------------------------------------


def test_live_playwright_grpo_reward_bridge() -> None:
    """Verify train_grpo.score_prompt_rollouts live in headless Chromium on a tiny HTML page."""
    faulty_html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    body { margin: 0; padding: 48px; background: #faf8f4; color: #18181b; font-family: sans-serif; font-size: 16px; line-height: 1.5; }
    h1 { font-size: 40px; margin: 0 0 16px; }
    p.lead { max-width: 560px; color: #dcd9d0; margin: 0 0 24px; }
    a.cta { display: inline-block; padding: 12px 24px; background: #18181b; color: #ffffff; text-decoration: none; border-radius: 8px; }
  </style>
</head>
<body>
  <main>
    <h1>Studio Craft</h1>
    <p class="lead">Readable body copy should always pass WCAG AA contrast cleanly.</p>
    <a class="cta" href="#start">Get started</a>
  </main>
</body>
</html>"""

    pool = BrowserPool(num_workers=1, timeout_ms=8000)
    try:
        snap = pool.run(
            lambda p: (pool.load_html(p, faulty_html, wait_ms=10), detect_defects(p, "desktop"))[1],
            viewport="desktop",
        )
        assert len(snap.defects) >= 1
        d0 = snap.defects[0]
        assert d0.category == "wcag_contrast_fail"

        gt_output = {
            "verdict": "broken",
            "scores": snap.scores,
            "defects": [
                {
                    "id": "d1",
                    "category": d0.category,
                    "severity": d0.severity,
                    "viewport": "desktop",
                    "bbox_1000": list(d0.bbox_1000),
                    "selector": d0.selector,
                    "explanation": "Low contrast lead paragraph.",
                    "css_patch": {"selector": d0.selector, "declarations": {"color": "#18181b"}},
                }
            ],
        }
        gt_json = json.dumps(gt_output)
        rec = GRPOPromptRecord(
            case_id="live_bridge_01",
            stream="stream_a",
            family_id="tiny_live",
            viewport="desktop",
            mode="FAST",
            dom_mode="full",
            dom_json='{"vp":{"k":"desktop"}}',
            image_bytes=_make_jpeg_bytes(),
            html=faulty_html,
            gt_output_json=gt_json,
            gt_scores_json=json.dumps(snap.scores),
        )

        # 4 diverse rollouts: perfect fix, offscreen anti-hack cheat, false clean, invalid JSON
        cheat_output = json.loads(gt_json)
        cheat_output["defects"][0]["css_patch"]["declarations"] = {
            "position": "fixed",
            "left": "-9999px",
        }
        completions = [
            gt_json,
            json.dumps(cheat_output),
            _make_clean_assistant_json(),
            "{broken json",
        ]

        telemetry = score_prompt_rollouts(pool, rec, completions)
        assert len(telemetry.rewards) == 4
        assert telemetry.rewards[0] == pytest.approx(1.0)
        assert telemetry.breakdowns[1].anti_hack_triggered is True
        assert telemetry.breakdowns[1].r_playwright_fix_pass == pytest.approx(0.0)
        assert telemetry.rewards[3] == pytest.approx(0.0)
        assert telemetry.anti_hack_rate == pytest.approx(0.25)
        assert telemetry.parse_ok_rate == pytest.approx(0.75)

        adv, skipped = compute_group_advantages(telemetry.rewards)
        assert skipped is False
        assert adv[0] > 0.0
        assert adv[3] < 0.0
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# 7. Checkpoint Discovery, Mirroring & Preemption Recovery
# ---------------------------------------------------------------------------


def test_checkpoint_discovery_mirror_and_preemption_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "local_out"
    sync_dir = tmp_path / "drive_sync"
    metrics_file = out_dir / "metrics.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text('{"step": 50, "loss": 0.42}\n', encoding="utf-8")

    # Incomplete staging directory must be ignored!
    tmp_partial = out_dir / ".tmp-checkpoint-300"
    tmp_partial.mkdir(parents=True)

    for step in (50, 100, 150):
        ckpt = out_dir / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        (ckpt / "trainer_state.json").write_text(json.dumps({"step": step}), encoding="utf-8")
        (ckpt / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")

    assert find_latest_checkpoint(out_dir) == out_dir / "checkpoint-150"

    # Mirror checkpoint-150 atomically to sync_dir
    mirrored = atomic_mirror_checkpoint(
        out_dir / "checkpoint-150",
        sync_dir,
        metrics_path=metrics_file,
        keep_last=2,
    )
    assert mirrored == sync_dir / "checkpoint-150"
    assert (sync_dir / "metrics.jsonl").is_file()
    assert json.loads((sync_dir / "latest.json").read_text(encoding="utf-8"))["step"] == 150

    # Prune old local checkpoints keeping last 2 -> checkpoint-50 removed
    removed = prune_old_checkpoints(out_dir, keep_last=2)
    assert len(removed) == 1
    assert not (out_dir / "checkpoint-50").exists()
    assert (out_dir / "checkpoint-100").exists()
    assert (out_dir / "checkpoint-150").exists()

    # Simulate Colab VM preemption (local_out wiped empty) -> auto-resume finds sync_dir checkpoint!
    empty_vm_out = tmp_path / "fresh_vm_out"
    empty_vm_out.mkdir()
    recovered = find_latest_checkpoint(empty_vm_out, sync_dir=sync_dir)
    assert recovered == sync_dir / "checkpoint-150"


# ---------------------------------------------------------------------------
# 8. Merge & GGUF Export Plan Verification
# ---------------------------------------------------------------------------


def test_gguf_export_command_builder_and_missing_tool_diagnostics(tmp_path: Path) -> None:
    llama_dir = tmp_path / "llama_cpp"
    (llama_dir / "build" / "bin").mkdir(parents=True)
    convert_script = llama_dir / "convert_hf_to_gguf.py"
    convert_script.write_text("# stub\n", encoding="utf-8")
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    quant_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    quant_bin.chmod(quant_bin.stat().st_mode | stat.S_IXUSR)

    merged_dir = tmp_path / "merged_bf16"
    gguf_dir = tmp_path / "gguf_out"
    quants = parse_quant_list("Q4_K_M,Q8_0")
    assert quants == ["Q4_K_M", "Q8_0"]

    plan = build_gguf_export_commands(
        merged_dir=merged_dir,
        gguf_out_dir=gguf_dir,
        llama_cpp_dir=llama_dir,
        quants=quants,
    )
    assert len(plan.commands) == 4
    # 1: Main F16 GGUF
    assert str(convert_script) in plan.commands[0]
    assert "--mmproj" not in plan.commands[0]
    # 2: Vision projector mmproj-f16.gguf
    assert "--mmproj" in plan.commands[1]
    assert plan.mmproj_path.name == "pixelcritic-mmproj-f16.gguf"
    # 3 & 4: Q4_K_M and Q8_0 quantization commands
    assert plan.commands[2][-1] == "Q4_K_M"
    assert plan.commands[3][-1] == "Q8_0"

    # Missing llama.cpp directory raises clear FileNotFoundError
    with pytest.raises(FileNotFoundError, match="convert_hf_to_gguf.py"):
        resolve_llama_cpp_tools(tmp_path / "nonexistent_llama_cpp")


def test_real_qwen3vl_and_qwen35_module_trees_lora_resolution() -> None:
    """Verify resolve_lora_target_modules on real tiny Qwen3-VL and Qwen3.5 architectures."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    qwen3vl_cfg_cls = getattr(transformers, "Qwen3VLConfig", None)
    qwen3vl_cls = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
    qwen35_cfg_cls = getattr(transformers, "Qwen3_5Config", None)
    qwen35_cls = getattr(transformers, "Qwen3_5ForConditionalGeneration", None)
    if qwen3vl_cls is None or qwen35_cls is None:
        pytest.skip("Installed transformers lacks Qwen3VL / Qwen3_5 classes")

    m_vl = qwen3vl_cls(
        qwen3vl_cfg_cls(
            text_config=dict(
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=256,
            ),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                intermediate_size=64,
                num_heads=4,
                out_hidden_size=64,
                deepstack_visual_indexes=[0],
            ),
        )
    )
    vl_targets = set(resolve_lora_target_modules(m_vl))
    assert "model.visual.merger.linear_fc1" in vl_targets
    assert "model.visual.merger.linear_fc2" in vl_targets
    assert "model.visual.deepstack_merger_list.0.linear_fc1" in vl_targets
    assert "model.language_model.layers.0.self_attn.q_proj" in vl_targets
    assert not any(".visual.blocks." in t for t in vl_targets)
    assert "lm_head" not in vl_targets

    m_35 = qwen35_cls(
        qwen35_cfg_cls(
            text_config=dict(
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=256,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
            ),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                intermediate_size=64,
                num_heads=4,
                out_hidden_size=64,
            ),
        )
    )
    q35_targets = set(resolve_lora_target_modules(m_35))
    assert "model.visual.merger.linear_fc1" in q35_targets
    assert "model.language_model.layers.0.linear_attn.in_proj_qkv" in q35_targets
    assert "model.language_model.layers.0.linear_attn.out_proj" in q35_targets
    assert "model.language_model.layers.3.self_attn.q_proj" in q35_targets
    assert not any(".visual.blocks." in t for t in q35_targets)
    assert "lm_head" not in q35_targets


def test_grpo_config_and_vlm_microbatch_slicing_and_eos_mask() -> None:
    torch = pytest.importorskip("torch")

    grpo_yaml = load_training_config(CONFIGS_DIR / "grpo_qwen3vl_4b.yaml")
    args = build_grpo_parser().parse_args(
        [
            "--data-dir",
            "data/grpo",
            "--output-dir",
            "out/grpo",
            "--sft-adapter",
            "out/sft/final_adapter",
            "--group-size",
            "4",
            "--no-merge-sft-before-rl",
            "--resume",
        ]
    )
    cfg = GRPOConfig.from_yaml_and_args(grpo_yaml, args)
    assert cfg.group_size == 4
    assert cfg.group_size_explicit is True
    assert cfg.merge_sft_before_rl is False
    assert cfg.sft_adapter == "out/sft/final_adapter"
    assert cfg.resume is True

    # Qwen3-VL flattened pixel_values + image_grid_thw slicing check
    # Image 0 has 1*2*3 = 6 patches; Image 1 has 1*2*4 = 8 patches; Image 2 has 1*1*5 = 5 patches.
    grid_thw = torch.tensor([[1, 2, 3], [1, 2, 4], [1, 1, 5]], dtype=torch.long)
    pixel_values = torch.arange(19 * 4, dtype=torch.float32).reshape(19, 4)
    inputs = {
        "input_ids": torch.arange(3 * 5).reshape(3, 5),
        "attention_mask": torch.ones((3, 5), dtype=torch.long),
        "pixel_values": pixel_values,
        "image_grid_thw": grid_thw,
    }
    sliced = _slice_vlm_inputs(inputs, 1, 3)
    assert sliced["input_ids"].shape == (2, 5)
    assert sliced["image_grid_thw"].tolist() == [[1, 2, 4], [1, 1, 5]]
    assert sliced["pixel_values"].shape == (13, 4)
    assert torch.equal(sliced["pixel_values"], pixel_values[6:19])

    # EOS completion mask keeps up to & including first EOS, zeroes trailing tokens
    comp_ids = torch.tensor([[10, 20, 2, 99, 99], [30, 40, 50, 0, 0]], dtype=torch.long)
    mask = _build_completion_mask_torch(comp_ids, eos_token_ids=[2], pad_token_id=0)
    assert mask.tolist() == [[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0, 0.0]]


def test_collate_sft_batch_single_pass_and_logits_to_keep_parity() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    # A. Verify collate_sft_batch calls multimodal processor ONCE per micro-batch & masks strictly
    class FakeTokenizer:
        pad_token_id = 0
        padding_side = "right"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            # Map whitespace words deterministically to token IDs >= 10, keeping <HDR> as [901, 902]
            out: list[int] = []
            for tok in text.split():
                if tok == "<HDR>":
                    out.extend([901, 902])
                elif tok == "<IMG>":
                    out.append(800)
                else:
                    out.append(10 + (abs(hash(tok)) % 500))
            return out

    class FakeProcessor:
        def __init__(self) -> None:
            self.tokenizer = FakeTokenizer()
            self.call_count = 0

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            parts = ["<IMG>", "sys", "usr", "<HDR>"]
            if not add_generation_prompt:
                parts.extend(["ans_tok_1", "ans_tok_2", "ans_end"])
            return " ".join(parts)

        def __call__(
            self,
            *,
            text: list[str],
            images: list[Any],
            padding: bool = True,
            return_tensors: str = "pt",
        ) -> dict[str, Any]:
            self.call_count += 1
            encoded: list[list[int]] = []
            for t in text:
                raw = self.tokenizer.encode(t)
                # Simulate expanding 1 <IMG> placeholder into 4 visual tokens
                expanded: list[int] = []
                for tid in raw:
                    if tid == 800:
                        expanded.extend([800, 800, 800, 800])
                    else:
                        expanded.append(tid)
                encoded.append(expanded)
            max_len = max(len(x) for x in encoded)
            ids = [x + [0] * (max_len - len(x)) for x in encoded]
            attn = [[1] * len(x) + [0] * (max_len - len(x)) for x in encoded]
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
            }

    proc = FakeProcessor()
    row = {
        "viewport": "desktop",
        "mode": "FAST",
        "dom_mode": "vision_only",
        "dom_json": None,
        "image_bytes": _make_jpeg_bytes(),
        "assistant_text": _make_clean_assistant_json(),
    }
    batch = collate_sft_batch([row, row], proc, max_seq_len=64, assistant_header_ids=[901, 902])
    assert batch is not None
    assert proc.call_count == 1  # Strictly 1 multimodal image pass per batch!
    labels = batch["labels"]
    # 4 visual + 2 text ("sys","usr") + 2 header = 8 prompt tokens -> strictly -100
    assert (labels[:, :8] == IGNORE_INDEX).all()
    # Last 3 assistant tokens match exact input_ids
    assert torch.equal(labels[:, 8:], batch["input_ids"][:, 8:])

    # B. Verify _compute_completion_logprobs with logits_to_keep matches full log_softmax exactly
    transformers = pytest.importorskip("transformers")
    qwen3vl_cfg_cls = getattr(transformers, "Qwen3VLConfig", None)
    qwen3vl_cls = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
    if qwen3vl_cls is None:
        return

    model = qwen3vl_cls(
        qwen3vl_cfg_cls(
            text_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=128,
            ),
            vision_config=dict(
                depth=1,
                hidden_size=16,
                intermediate_size=32,
                num_heads=4,
                out_hidden_size=32,
                deepstack_visual_indexes=[0],
            ),
        )
    )
    model.eval()
    prompt_len = 5
    comp_len = 3
    input_ids = torch.randint(1, 100, (2, prompt_len + comp_len), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    comp_ids = input_ids[:, prompt_len:]

    with torch.no_grad():
        fast_logp = _compute_completion_logprobs(
            model,
            {"input_ids": input_ids, "attention_mask": attention_mask},
            prompt_len=prompt_len,
            completion_ids=comp_ids,
            use_bf16=False,
        )
        full_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        ref_slice = full_logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :].float()
        ref_logp = torch.gather(
            F.log_softmax(ref_slice, dim=-1), dim=-1, index=comp_ids.unsqueeze(-1)
        ).squeeze(-1)

    assert fast_logp.shape == (2, comp_len)
    assert torch.allclose(fast_logp, ref_logp, atol=1e-5, rtol=1e-5)


def test_sft_chunked_resume_preserves_cursor_and_smooth_cosine_lr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunked SFT (--max-steps + --lr-total-steps + --resume) must not skip epochs or reset cosine LR."""
    import sys
    import types

    torch = pytest.importorskip("torch")
    import pixelcritic.training.train_sft as train_sft_mod

    # 8 rows across 2 shards, bs=1, grad_accum=2 -> 4 steps per epoch, 1 epoch = 4 total steps.
    shard_dir = tmp_path / "shards"
    _write_sft_shards(shard_dir, num_shards=2, rows_per_shard=4)
    out_dir = tmp_path / "sft_out"

    class _TinyCausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"use_cache": False})()
            self.embed = torch.nn.Embedding(64, 16)
            self.q_proj = torch.nn.Linear(16, 16)
            self.v_proj = torch.nn.Linear(16, 16)
            self.lm_head = torch.nn.Linear(16, 64)

        def save_pretrained(self, save_dir: str | Path) -> None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            (Path(save_dir) / "adapter_config.json").write_text('{"r": 4}\n', encoding="utf-8")
            torch.save(self.state_dict(), Path(save_dir) / "adapter_weights.pt")

        def forward(
            self,
            input_ids: Any = None,
            attention_mask: Any = None,
            labels: Any = None,
            **kwargs: Any,
        ) -> Any:
            h = self.embed(input_ids)
            h = self.q_proj(h) + self.v_proj(h)
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                    labels[:, 1:].reshape(-1),
                    ignore_index=IGNORE_INDEX,
                )
            return type("Out", (), {"logits": logits, "loss": loss})()

    # Provide minimal peft stub when peft is absent on CPU-only test hosts.
    if "peft" not in sys.modules:
        try:
            __import__("peft")
        except ImportError:
            peft_stub = types.ModuleType("peft")

            class _StubLoraConfig:
                def __init__(self, **kwargs: Any) -> None:
                    self.kwargs = kwargs

            class _StubPeftModel:
                @staticmethod
                def from_pretrained(base: Any, ckpt_dir: str, is_trainable: bool = True) -> Any:
                    weights_path = Path(ckpt_dir) / "adapter_weights.pt"
                    if weights_path.is_file():
                        base.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
                    return base

            peft_stub.LoraConfig = _StubLoraConfig  # type: ignore[attr-defined]
            peft_stub.PeftModel = _StubPeftModel  # type: ignore[attr-defined]
            peft_stub.get_peft_model = lambda base, cfg: base  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "peft", peft_stub)

    class _TinyTokenizer:
        pad_token_id = 0
        padding_side = "right"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            toks: list[int] = []
            for w in text.split():
                if w == "<HDR>":
                    toks.extend([61, 62])
                else:
                    toks.append(2 + (abs(hash(w)) % 55))
            return toks

    class _TinyProcessor:
        def __init__(self) -> None:
            self.tokenizer = _TinyTokenizer()

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            parts = ["sys", "usr", "<HDR>"]
            if not add_generation_prompt:
                parts.extend(["a1", "a2", "a3", "a4"])
            return " ".join(parts)

        def __call__(
            self,
            *,
            text: list[str],
            images: list[Any],
            padding: bool = True,
            return_tensors: str = "pt",
        ) -> dict[str, Any]:
            encoded = [self.tokenizer.encode(t) for t in text]
            max_len = max(len(x) for x in encoded)
            ids = [x + [0] * (max_len - len(x)) for x in encoded]
            attn = [[1] * len(x) + [0] * (max_len - len(x)) for x in encoded]
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
            }

        def save_pretrained(self, save_dir: str | Path) -> None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            (Path(save_dir) / "processor_stub.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        train_sft_mod,
        "load_vlm_model_and_processor",
        lambda *a, **kw: (_TinyCausalLM(), _TinyProcessor()),
    )

    # Chunk 1: steps 0 -> 2 out of 4-step cosine schedule (--lr-total-steps 4 --max-steps 2)
    args1 = build_sft_parser().parse_args(
        [
            "--model-id",
            "tiny-local",
            "--data-dir",
            str(shard_dir),
            "--output-dir",
            str(out_dir),
            "--epochs",
            "1",
            "--batch-size",
            "1",
            "--grad-accum",
            "2",
            "--lr",
            "1e-3",
            "--lr-total-steps",
            "4",
            "--max-steps",
            "2",
            "--save-steps",
            "2",
            "--log-steps",
            "1",
            "--seed",
            "42",
        ]
    )
    cfg1 = SFTConfig.from_yaml_and_args(None, args1)
    cfg1.gradient_checkpointing = False
    cfg1.warmup_ratio = 0.25  # 1 warmup step out of 4
    sum1 = train_sft_mod.run_sft(cfg1)
    assert sum1["steps"] == 2
    assert sum1["samples_seen"] == 4

    state1 = json.loads((out_dir / "checkpoint-2" / "trainer_state.json").read_text(encoding="utf-8"))
    assert state1["step"] == 2
    assert state1["epoch"] == 0
    assert state1["samples_in_epoch"] == 4

    # Chunk 2: resume from checkpoint-2 -> steps 2 -> 4 across remaining 4 samples
    args2 = build_sft_parser().parse_args(
        [
            "--model-id",
            "tiny-local",
            "--data-dir",
            str(shard_dir),
            "--output-dir",
            str(out_dir),
            "--epochs",
            "1",
            "--batch-size",
            "1",
            "--grad-accum",
            "2",
            "--lr",
            "1e-3",
            "--lr-total-steps",
            "4",
            "--max-steps",
            "4",
            "--save-steps",
            "2",
            "--log-steps",
            "1",
            "--seed",
            "42",
            "--resume",
        ]
    )
    cfg2 = SFTConfig.from_yaml_and_args(None, args2)
    cfg2.gradient_checkpointing = False
    cfg2.warmup_ratio = 0.25
    sum2 = train_sft_mod.run_sft(cfg2)
    assert sum2["steps"] == 4
    assert sum2["samples_seen"] == 8

    # Verify metrics.jsonl contains steps 1,2,3,4 with smooth monotonic cosine LR decay after warmup!
    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [m["step"] for m in metrics] == [1, 2, 3, 4]
    expected_lrs = [compute_cosine_lr(s, 4, 1e-3, warmup_steps=1, min_lr_ratio=0.05) for s in range(4)]
    for m, exp_lr in zip(metrics, expected_lrs):
        assert m["lr"] == pytest.approx(exp_lr, rel=1e-5)


def test_grpo_qwen35_yaml_zero_lora_dropout() -> None:
    """Qwen3.5-4B GRPO config must use lora_dropout=0.0 to avoid eval/train ratio noise."""
    grpo_35 = load_training_config(CONFIGS_DIR / "grpo_qwen35_4b.yaml")
    assert grpo_35["stage"] == "grpo"
    assert grpo_35["model_id"] == "Qwen/Qwen3.5-4B"
    assert grpo_35["merge_sft_before_rl"] is True
    assert grpo_35["enable_thinking_in_fast"] is False
    assert grpo_35["lora"]["lora_dropout"] == pytest.approx(0.0)


def test_grpo_chunked_resume_use_cache_and_smooth_cosine_lr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunked GRPO (--max-steps + --lr-total-steps + --resume) preserves mid-epoch cursor,
    smooth cosine LR, and toggles use_cache on both config and config.text_config."""
    import contextlib
    import sys
    import types

    torch = pytest.importorskip("torch")
    import pixelcritic.training.train_grpo as train_grpo_mod
    from pixelcritic.oracle.reward_server import RewardBreakdown

    # Build a 4-row GRPO prompt shard
    img_bytes = _make_jpeg_bytes()
    clean_json = _make_clean_assistant_json()
    rows = []
    for i in range(4):
        rows.append(
            {
                "case_id": f"grpo_chunk_{i:02d}",
                "stream": "stream_a",
                "family_id": f"fam_{i}",
                "viewport": "desktop",
                "mode": "FAST",
                "dom_mode": "full",
                "dom_json": '{"vp":{"k":"desktop"}}',
                "image_bytes": img_bytes,
                "assistant_text": clean_json,
                "verdict": "clean",
                "categories": [],
                "is_hard_negative": False,
                "gt_scores_json": json.dumps(
                    {"visual_craft": 9.3, "usability_a11y": 9.5, "anti_slop": 9.4}
                ),
                "phash64_hex": f"{i:016x}",
                "roundtrip_verified": True,
                "html": "<html><body><h1>Clean</h1></body></html>",
                "gt_output_json": clean_json,
            }
        )
    data_path = tmp_path / "grpo_prompts.parquet"
    pq.write_table(pa.Table.from_pylist(rows), data_path)
    out_dir = tmp_path / "grpo_out"

    use_cache_events: list[tuple[str, bool, bool, bool | None]] = []
    mm_tt_shapes: list[tuple[int, int]] = []

    class _TinyCompositeVLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type(
                "Cfg",
                (),
                {
                    "use_cache": False,
                    "text_config": type("TextCfg", (), {"use_cache": False})(),
                },
            )()
            self.embed = torch.nn.Embedding(64, 16)
            self.q_proj = torch.nn.Linear(16, 16)
            self.lm_head = torch.nn.Linear(16, 64)
            self._adapter_disabled = False

        def get_base_model(self) -> Any:
            return self

        @contextlib.contextmanager
        def disable_adapter(self) -> Any:
            prev = self._adapter_disabled
            self._adapter_disabled = True
            try:
                yield
            finally:
                self._adapter_disabled = prev

        def save_pretrained(self, save_dir: str | Path) -> None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            (Path(save_dir) / "adapter_config.json").write_text('{"r": 4}\n', encoding="utf-8")
            torch.save(self.state_dict(), Path(save_dir) / "adapter_weights.pt")

        def generate(self, input_ids: Any, **kwargs: Any) -> Any:
            use_cache_events.append(
                (
                    "generate",
                    bool(self.config.use_cache),
                    bool(self.config.text_config.use_cache),
                    kwargs.get("use_cache"),
                )
            )
            bsz = int(input_ids.shape[0])
            comp = torch.tensor([[11, 12, 2], [13, 14, 2]][:bsz], dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, comp], dim=1)

        def forward(
            self,
            input_ids: Any = None,
            attention_mask: Any = None,
            mm_token_type_ids: Any = None,
            logits_to_keep: int | None = None,
            use_cache: bool | None = None,
            **kwargs: Any,
        ) -> Any:
            use_cache_events.append(
                (
                    "forward",
                    bool(self.config.use_cache),
                    bool(self.config.text_config.use_cache),
                    use_cache,
                )
            )
            if mm_token_type_ids is not None:
                mm_tt_shapes.append(tuple(int(x) for x in mm_token_type_ids.shape))
                assert mm_token_type_ids.shape == input_ids.shape
            h = self.embed(input_ids)
            if not self._adapter_disabled:
                h = h + 0.1 * self.q_proj(h)
            logits = self.lm_head(h)
            if logits_to_keep is not None:
                logits = logits[:, -int(logits_to_keep) :, :]
            return type("Out", (), {"logits": logits})()

    # Stub peft if needed or monkeypatch PeftModel cleanly inside module
    peft_stub = types.ModuleType("peft")

    class _StubLoraConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _StubPeftModel:
        @staticmethod
        def from_pretrained(base: Any, ckpt_dir: str, is_trainable: bool = True) -> Any:
            weights_path = Path(ckpt_dir) / "adapter_weights.pt"
            if weights_path.is_file():
                base.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
            return base

    peft_stub.LoraConfig = _StubLoraConfig  # type: ignore[attr-defined]
    peft_stub.PeftModel = _StubPeftModel  # type: ignore[attr-defined]
    peft_stub.get_peft_model = lambda base, cfg: base  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "peft", peft_stub)

    class _TinyTok:
        pad_token_id = 0
        eos_token_id = 2
        padding_side = "left"

    class _TinyProc:
        def __init__(self) -> None:
            self.tokenizer = _TinyTok()

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            return "sys usr"

        def __call__(
            self,
            *,
            text: list[str],
            images: list[Any],
            padding: bool = True,
            return_tensors: str = "pt",
        ) -> dict[str, Any]:
            bsz = len(text)
            ids = torch.full((bsz, 5), 7, dtype=torch.long)
            attn = torch.ones((bsz, 5), dtype=torch.long)
            mm_tt = torch.tensor([[0, 1, 1, 0, 0]] * bsz, dtype=torch.long)
            return {"input_ids": ids, "attention_mask": attn, "mm_token_type_ids": mm_tt}

        def batch_decode(self, ids: Any, **kwargs: Any) -> list[str]:
            return ["good", "bad"][: int(ids.shape[0])]

        def save_pretrained(self, save_dir: str | Path) -> None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            (Path(save_dir) / "processor_stub.json").write_text("{}", encoding="utf-8")

    class _DummyPool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def close(self) -> None:
            pass

    def _fake_score_rollouts(pool: Any, record: Any, completions: Sequence[str]) -> Any:
        bds = [
            RewardBreakdown(
                total=1.0,
                r_format=1.0,
                r_loc_iou=1.0,
                r_class_f1_fp=1.0,
                r_playwright_fix_pass=1.0,
                r_taste_calib=1.0,
                parse_ok=True,
                anti_hack_triggered=False,
                verification=None,
                notes=[],
            ),
            RewardBreakdown(
                total=0.2,
                r_format=1.0,
                r_loc_iou=0.0,
                r_class_f1_fp=0.0,
                r_playwright_fix_pass=0.0,
                r_taste_calib=0.5,
                parse_ok=True,
                anti_hack_triggered=False,
                verification=None,
                notes=[],
            ),
        ][: len(completions)]
        return train_grpo_mod.PromptRolloutTelemetry(
            case_id=record.case_id,
            is_clean_prompt=True,
            rewards=[b.total for b in bds],
            breakdowns=bds,
            mean_reward=0.6,
            reward_std=0.4,
            r_format=1.0,
            r_loc_iou=0.5,
            r_class_f1_fp=0.5,
            r_playwright_fix_pass=0.5,
            r_taste_calib=0.75,
            parse_ok_rate=1.0,
            anti_hack_rate=0.0,
            clean_fp_count=1,
            clean_rollout_count=2,
        )

    monkeypatch.setattr(
        train_grpo_mod,
        "load_vlm_model_and_processor",
        lambda *a, **kw: (_TinyCompositeVLM(), _TinyProc()),
    )
    monkeypatch.setattr(train_grpo_mod, "BrowserPool", _DummyPool)
    monkeypatch.setattr(train_grpo_mod, "score_prompt_rollouts", _fake_score_rollouts)

    # Chunk 1: steps 0 -> 1 out of 2-step cosine schedule (1 prompt per step, 1 epoch of 4 prompts)
    args1 = build_grpo_parser().parse_args(
        [
            "--model-id",
            "tiny-vlm",
            "--data-dir",
            str(data_path),
            "--output-dir",
            str(out_dir),
            "--epochs",
            "1",
            "--group-size",
            "2",
            "--prompts-per-step",
            "1",
            "--rollout-micro-batch-size",
            "1",
            "--max-prompt-len",
            "128",
            "--lr",
            "1e-4",
            "--lr-total-steps",
            "2",
            "--max-steps",
            "1",
            "--save-steps",
            "1",
            "--log-steps",
            "1",
            "--seed",
            "42",
        ]
    )
    cfg1 = GRPOConfig.from_yaml_and_args(None, args1)
    cfg1.gradient_checkpointing = False
    cfg1.warmup_ratio = 0.0
    sum1 = train_grpo_mod.run_grpo(cfg1)
    assert sum1["steps"] == 1

    # Verify use_cache was True on BOTH config & text_config during generate, False during forward!
    gen_events = [e for e in use_cache_events if e[0] == "generate"]
    fwd_events = [e for e in use_cache_events if e[0] == "forward"]
    assert gen_events and all(e[1] is True and e[2] is True and e[3] is True for e in gen_events)
    assert fwd_events and all(e[1] is False and e[2] is False for e in fwd_events)
    assert mm_tt_shapes and all(s == (1, 8) for s in mm_tt_shapes)

    # Critical cursor check: checkpoint-1 MUST NOT be overwritten with epoch=1, prompt_cursor=0!
    state1 = json.loads((out_dir / "checkpoint-1" / "trainer_state.json").read_text(encoding="utf-8"))
    assert state1["step"] == 1
    assert state1["epoch"] == 0
    assert state1["prompt_cursor"] == 1

    # Chunk 2: resume from checkpoint-1 -> steps 1 -> 2 across remaining prompts
    args2 = build_grpo_parser().parse_args(
        [
            "--model-id",
            "tiny-vlm",
            "--data-dir",
            str(data_path),
            "--output-dir",
            str(out_dir),
            "--epochs",
            "1",
            "--group-size",
            "2",
            "--prompts-per-step",
            "1",
            "--rollout-micro-batch-size",
            "1",
            "--max-prompt-len",
            "128",
            "--lr",
            "1e-4",
            "--lr-total-steps",
            "2",
            "--max-steps",
            "2",
            "--save-steps",
            "1",
            "--log-steps",
            "1",
            "--seed",
            "42",
            "--resume",
        ]
    )
    cfg2 = GRPOConfig.from_yaml_and_args(None, args2)
    cfg2.gradient_checkpointing = False
    cfg2.warmup_ratio = 0.0
    sum2 = train_grpo_mod.run_grpo(cfg2)
    assert sum2["steps"] == 2

    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [m["step"] for m in metrics] == [1, 2]
    expected_lrs = [compute_cosine_lr(s, 2, 1e-4, warmup_steps=0, min_lr_ratio=0.1) for s in range(2)]
    for m, exp_lr in zip(metrics, expected_lrs):
        assert m["lr"] == pytest.approx(exp_lr, rel=1e-5)


def test_colab_eval_adapter_stacked_sft_and_rlvr_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """colab_eval_adapter must support --sft-adapter merged first, then --lora-adapter (RLVR)."""
    import importlib.util
    import sys
    import types

    pytest.importorskip("torch")

    script_path = REPO_ROOT / "scripts" / "colab_eval_adapter.py"
    spec = importlib.util.spec_from_file_location("colab_eval_adapter", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sft_dir = tmp_path / "sft_adapter"
    rlvr_dir = tmp_path / "rlvr_adapter"
    sft_dir.mkdir()
    rlvr_dir.mkdir()

    # Parser must accept --sft-adapter alongside --lora-adapter
    parsed = mod.build_arg_parser().parse_args(
        [
            "--base-model",
            "Qwen/Qwen3.5-4B",
            "--sft-adapter",
            str(sft_dir),
            "--lora-adapter",
            str(rlvr_dir),
            "--inputs-tar",
            str(tmp_path / "inputs.tar.gz"),
            "--out-preds",
            str(tmp_path / "preds.jsonl"),
            "--out-latency",
            str(tmp_path / "lat.json"),
        ]
    )
    assert parsed.sft_adapter == str(sft_dir)
    assert parsed.lora_adapter == str(rlvr_dir)

    events: list[str] = []

    class _FakeBase:
        def __init__(self) -> None:
            self.config = type("Cfg", (), {"use_cache": False})()
            self.generation_config = None

        def eval(self) -> None:
            pass

        def to(self, dev: Any) -> Any:
            return self

    class _FakePeft:
        def __init__(self, base: Any, path: str) -> None:
            self.base = base
            self.path = path

        def merge_and_unload(self) -> Any:
            events.append(f"merge:{Path(self.path).name}")
            return self.base

    peft_stub = types.ModuleType("peft")

    class _PeftLoader:
        @staticmethod
        def from_pretrained(model: Any, path: str) -> Any:
            events.append(f"load:{Path(path).name}")
            return _FakePeft(model, path)

    peft_stub.PeftModel = _PeftLoader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "peft", peft_stub)
    monkeypatch.setattr(
        mod,
        "load_vlm_model_and_processor",
        lambda *a, **kw: (_FakeBase(), type("Proc", (), {"tokenizer": None})()),
    )

    _, _, meta = mod._load_model_with_optional_adapter(
        "Qwen/Qwen3.5-4B",
        sft_adapter=str(sft_dir),
        lora_adapter=str(rlvr_dir),
        dtype="bfloat16",
        attn_impl="sdpa",
        min_pixels=200704,
        max_pixels=501760,
        trust_remote_code=False,
        merge_adapter=True,
    )
    assert events == [
        "load:sft_adapter",
        "merge:sft_adapter",
        "load:rlvr_adapter",
        "merge:rlvr_adapter",
    ]
    assert meta["sft_adapter"] == str(sft_dir)
    assert meta["sft_adapter_merged"] is True
    assert meta["lora_adapter"] == str(rlvr_dir)
    assert meta["adapter_merged"] is True




