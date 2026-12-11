"""Unit tests for PEFT LoRA distiller and SHA-addressed adapter metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skill_lora_bench.distill import (
    AdapterMetadata,
    DistillConfig,
    compute_adapter_id,
    distill_skill_adapter,
)
from skill_lora_bench.models import ModelRef, SchemaValidationError
from skill_lora_bench.trajectories import TrajectorySample, write_trajectories_jsonl

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def _write_sample_dataset(path: Path) -> Path:
    samples = [
        TrajectorySample(
            case_id="case-1",
            seed=11,
            minimal_system_prompt="Be concise.",
            user_prompt="Inspect PR #1",
            teacher_completion="Run github_pr_checks on PR #1.",
            expected_skills=("github-ci-triage",),
            passed=True,
            corpus_hash="d" * 64,
        )
    ]
    return write_trajectories_jsonl(samples, path)


def test_distill_dry_run_creates_deterministic_peft_and_meta_schemas(tmp_path: Path) -> None:
    dataset_path = _write_sample_dataset(tmp_path / "trajectories.jsonl")
    out_dir = tmp_path / "adapters"

    config = DistillConfig(
        base_model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        dataset_path=dataset_path,
        output_dir=out_dir,
        corpus_hash="d" * 64,
        lora_r=8,
        lora_alpha=16,
        seed=11,
        dry_run=True,
    )
    meta1 = distill_skill_adapter(config)
    meta2 = distill_skill_adapter(config)

    assert meta1.adapter_id == compute_adapter_id(config)
    assert meta1 == meta2
    assert meta1.dry_run is True
    assert meta1.num_samples == 1
    assert len(meta1.artifact_sha256) == 64

    adapter_dir = Path(meta1.adapter_dir)
    peft_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert peft_cfg["peft_type"] == "LORA"
    assert peft_cfg["r"] == 8
    assert peft_cfg["lora_alpha"] == 16
    assert peft_cfg["revision"] == VALID_SHA

    meta_raw = json.loads((adapter_dir / "adapter_meta.json").read_text(encoding="utf-8"))
    reloaded = AdapterMetadata.from_dict(meta_raw)
    assert reloaded == meta1


def test_distill_validation_rejects_unpinned_model_and_invalid_hyperparams(tmp_path: Path) -> None:
    dataset_path = _write_sample_dataset(tmp_path / "trajectories.jsonl")
    bad_model = DistillConfig(
        base_model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision="main"),
        dataset_path=dataset_path,
        output_dir=tmp_path / "adapters",
        corpus_hash="d" * 64,
        dry_run=True,
    )
    with pytest.raises(ValueError, match="40-character lowercase hex commit SHA"):
        distill_skill_adapter(bad_model)

    bad_rank = DistillConfig(
        base_model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        dataset_path=dataset_path,
        output_dir=tmp_path / "adapters",
        corpus_hash="d" * 64,
        lora_r=0,
        dry_run=True,
    )
    with pytest.raises(SchemaValidationError, match="lora_r"):
        distill_skill_adapter(bad_rank)
