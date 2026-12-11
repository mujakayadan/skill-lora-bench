"""Unit tests for Stage-2 TRL MT-GRPO trainer and SEAL failure replay batches."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skill_lora_bench.distill import DistillConfig, distill_skill_adapter
from skill_lora_bench.models import EvalCase, ModelRef, RoutingMetrics, SchemaValidationError
from skill_lora_bench.rl_train import (
    RLAdapterMetadata,
    RLTrainConfig,
    SEALReplaySample,
    build_seal_replay_batch,
    compute_rl_adapter_id,
    train_rl_orchestrator,
)
from skill_lora_bench.rollout import RolloutTrajectory
from skill_lora_bench.trajectories import TrajectorySample, write_trajectories_jsonl

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def _make_sft_adapter_dir(tmp_path: Path) -> tuple[Path, Path]:
    dataset_path = write_trajectories_jsonl(
        [
            TrajectorySample(
                case_id="c1",
                seed=11,
                minimal_system_prompt="sys",
                user_prompt="Check PR",
                teacher_completion="github_pr_checks",
                expected_skills=("github-ci",),
                passed=True,
                corpus_hash="a" * 64,
            )
        ],
        tmp_path / "traj.jsonl",
    )
    eval_path = tmp_path / "evals.json"
    eval_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "c1",
                        "prompt": "Check PR",
                        "expected_skills": ["github-ci"],
                        "expected_tools": ["github_pr_checks"],
                        "checks": ["github_pr_checks"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    sft_meta = distill_skill_adapter(
        DistillConfig(
            base_model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
            dataset_path=dataset_path,
            output_dir=tmp_path / "sft_adapters",
            corpus_hash="a" * 64,
            dry_run=True,
        )
    )
    return Path(sft_meta.adapter_dir), eval_path


def test_build_seal_replay_batch_extracts_failed_rollouts() -> None:
    case_fail = EvalCase(
        case_id="c-fail",
        prompt="Inspect AWS alarm",
        expected_skills=("aws-incident",),
        expected_tools=("aws_cloudwatch_alarms",),
        checks=("aws_cloudwatch_alarms", "ecs"),
    )
    case_pass = EvalCase(
        case_id="c-pass",
        prompt="Inspect PR",
        expected_skills=("github-ci",),
        expected_tools=("github_pr_checks",),
        checks=("github_pr_checks",),
    )
    routing = RoutingMetrics((), (), 1.0, 1.0, 1.0, 1.0)
    trajectories = [
        RolloutTrajectory(
            case_id="c-fail",
            seed=11,
            turns=(),
            final_answer="checked ecs only",
            passed=False,
            total_reward=0.0,
            exploration_diversity=0.5,
            total_input_tokens=50,
            total_output_tokens=10,
            total_ttft_ms=5.0,
            total_latency_ms=10.0,
            routing=routing,
        ),
        RolloutTrajectory(
            case_id="c-pass",
            seed=11,
            turns=(),
            final_answer="github_pr_checks ok",
            passed=True,
            total_reward=1.5,
            exploration_diversity=1.0,
            total_input_tokens=40,
            total_output_tokens=10,
            total_ttft_ms=5.0,
            total_latency_ms=10.0,
            routing=routing,
        ),
    ]
    seal_batch = build_seal_replay_batch(
        trajectories,
        {"c-fail": case_fail, "c-pass": case_pass},
    )
    assert len(seal_batch) == 1
    assert seal_batch[0].case_id == "c-fail"
    assert seal_batch[0].missing_checks == ("aws_cloudwatch_alarms",)
    assert "aws_cloudwatch_alarms" in seal_batch[0].diagnostic_prompt
    reloaded = SEALReplaySample.from_dict(seal_batch[0].to_dict())
    assert reloaded == seal_batch[0]


def test_train_rl_orchestrator_dry_run_validates_mt_grpo_and_seal_replay(tmp_path: Path) -> None:
    sft_dir, eval_path = _make_sft_adapter_dir(tmp_path)
    seal_samples = [
        SEALReplaySample(
            case_id="c1",
            failed_answer="wrong",
            missing_checks=("github_pr_checks",),
            diagnostic_prompt="Check PR and include github_pr_checks.",
            target_correction="Run github_pr_checks.",
        )
    ]
    config = RLTrainConfig(
        base_model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        sft_adapter_dir=sft_dir,
        eval_path=eval_path,
        output_dir=tmp_path / "rl_adapters",
        corpus_hash="a" * 64,
        group_size=4,
        max_turns=3,
        exploration_bonus_weight=0.3,
        redundant_retry_penalty=0.2,
        seal_replay_ratio=0.25,
        dry_run=True,
    )
    meta = train_rl_orchestrator(config, seal_samples=seal_samples)
    assert meta.dry_run is True
    assert meta.seal_replay_count == 1
    assert len(meta.artifact_sha256) == 64
    assert meta.adapter_id == compute_rl_adapter_id(config, sft_dir.name)

    out_dir = Path(meta.adapter_dir)
    rl_cfg = json.loads((out_dir / "rl_config.json").read_text(encoding="utf-8"))
    assert rl_cfg["trainer"] == "MT-GRPO"
    assert rl_cfg["seal_replay_count"] == 1
    assert (out_dir / "seal_replay.jsonl").is_file()

    reloaded = RLAdapterMetadata.from_dict(
        json.loads((out_dir / "rl_adapter_meta.json").read_text(encoding="utf-8"))
    )
    assert reloaded == meta


def test_rl_train_validation_rejects_missing_sft_adapter_and_bad_group_size(tmp_path: Path) -> None:
    _, eval_path = _make_sft_adapter_dir(tmp_path)
    bad = RLTrainConfig(
        base_model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        sft_adapter_dir=tmp_path / "missing-sft",
        eval_path=eval_path,
        output_dir=tmp_path / "rl_out",
        corpus_hash="a" * 64,
        dry_run=True,
    )
    with pytest.raises(SchemaValidationError, match="sft_adapter_dir"):
        train_rl_orchestrator(bad)

    bad_group = RLTrainConfig(
        base_model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        sft_adapter_dir=tmp_path,
        eval_path=eval_path,
        output_dir=tmp_path / "rl_out",
        corpus_hash="a" * 64,
        group_size=1,
        dry_run=True,
    )
    with pytest.raises(SchemaValidationError, match="group_size"):
        train_rl_orchestrator(bad_group)
