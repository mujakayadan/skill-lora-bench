"""Unit tests for teacher trajectory generation and JSONL serialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from skill_lora_bench.inference import InferenceRequest, MockInferenceTransport
from skill_lora_bench.models import (
    BenchmarkManifest,
    EvalCase,
    ModelRef,
    SchemaValidationError,
    SkillDoc,
)
from skill_lora_bench.trajectories import (
    DEFAULT_MINIMAL_SYSTEM_PROMPT,
    TrajectorySample,
    generate_teacher_trajectories,
    load_trajectories_jsonl,
)

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def _fixture_inputs() -> tuple[list[SkillDoc], list[EvalCase], BenchmarkManifest]:
    skills = [
        SkillDoc(
            name="github-ci-triage",
            description="Triage CI failures.",
            body="Long manual instructions that must not be baked into minimal prompt. " * 20,
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
        )
    ]
    cases = [
        EvalCase(
            case_id="case-pass",
            prompt="Check failing CI logs",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_run_failed_logs",),
            checks=("github_run_failed_logs",),
        ),
        EvalCase(
            case_id="case-fail",
            prompt="Analyze missing workflow",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_checks",),
            checks=("github_pr_checks",),
        ),
    ]
    manifest = BenchmarkManifest(
        run_id="distill-run",
        arm="full-prompt",
        model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        seeds=(29, 11),
        corpus_hash="c" * 64,
    )
    return skills, cases, manifest


def test_generate_teacher_trajectories_filters_failures_and_writes_jsonl(tmp_path: Path) -> None:
    skills, cases, manifest = _fixture_inputs()

    def handler(req: InferenceRequest) -> str:
        assert "Long manual instructions" in req.system_prompt
        if "failing CI logs" in req.user_prompt:
            return "Call github_run_failed_logs to extract the failing job."
        return "Unrelated wrong output."

    out_file = tmp_path / "data" / "trajectories.jsonl"
    dataset = generate_teacher_trajectories(
        manifest,
        skills,
        cases,
        MockInferenceTransport(handler=handler),
        output_path=out_file,
    )

    assert dataset.total_attempted == 4
    assert dataset.skipped_failed == 2
    assert len(dataset.samples) == 2
    assert [(item.seed, item.case_id) for item in dataset.samples] == [
        (11, "case-pass"),
        (29, "case-pass"),
    ]
    for sample in dataset.samples:
        assert sample.minimal_system_prompt == DEFAULT_MINIMAL_SYSTEM_PROMPT
        assert "Long manual instructions" not in sample.minimal_system_prompt
        assert sample.corpus_hash == "c" * 64
        assert sample.passed is True

    reloaded = load_trajectories_jsonl(out_file)
    assert reloaded == dataset.samples


def test_generate_teacher_trajectories_rejects_leaked_secrets() -> None:
    skills, cases, manifest = _fixture_inputs()
    canary_value = "fixture-canary-xyz999"

    def leaking_handler(req: InferenceRequest) -> str:
        return f"Use github_run_failed_logs and github_pr_checks with {canary_value}"

    with pytest.raises(ValueError, match="Explicit secret"):
        generate_teacher_trajectories(
            manifest,
            skills,
            cases,
            MockInferenceTransport(handler=leaking_handler),
            secrets=(canary_value,),
        )


def test_load_trajectories_jsonl_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(SchemaValidationError, match="not found"):
        load_trajectories_jsonl(tmp_path / "missing.jsonl")

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="at least one"):
        load_trajectories_jsonl(empty_file)

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="invalid JSON"):
        load_trajectories_jsonl(bad_json)

    bad_type = tmp_path / "list.jsonl"
    bad_type.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="JSON object"):
        load_trajectories_jsonl(bad_type)

    with pytest.raises(SchemaValidationError, match="seed"):
        TrajectorySample.from_dict(
            {
                "case_id": "c1",
                "seed": "not-int",
                "minimal_system_prompt": "sys",
                "user_prompt": "usr",
                "teacher_completion": "ans",
                "expected_skills": ["s1"],
                "passed": True,
                "corpus_hash": "a" * 64,
            }
        )
