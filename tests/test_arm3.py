"""Unit tests for Arm 3 (moe-lora-sft) runner with vLLM adapter selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skill_lora_bench.arm1 import run_arm1
from skill_lora_bench.arm2 import run_arm2
from skill_lora_bench.arm3 import run_arm3
from skill_lora_bench.inference import InferenceRequest, MockInferenceTransport
from skill_lora_bench.models import (
    BenchmarkManifest,
    EvalCase,
    ModelRef,
    RunTrace,
    SchemaValidationError,
    SkillDoc,
)
from skill_lora_bench.router_client import MockExpert, MockRouterClient

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def test_arm3_routes_to_lora_adapter_and_reduces_tokens_vs_arm1_and_arm2(tmp_path: Path) -> None:
    skills = [
        SkillDoc(
            name="github-ci-triage",
            description="Diagnose failing CI checks.",
            body=("Inspect failing logs with github_run_failed_logs. " + ("detail " * 80)),
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
        ),
        SkillDoc(
            name="vercel-deploy-triage",
            description="Diagnose failed Vercel preview builds.",
            body=("Inspect build logs with vercel_deployment_build_logs. " + ("detail " * 80)),
            plugin="ops-vercel",
            relative_path="ops-vercel/SKILL.md",
            content_sha256="b" * 64,
        ),
    ]
    tool_schemas: list[dict[str, object]] = [
        {"name": "github_run_failed_logs", "description": "Get failed GitHub run logs"},
        {"name": "vercel_deployment_build_logs", "description": "Get Vercel build logs"},
        {"name": "litemcp_hook_test", "description": "Hook diagnostic tool"},
    ]
    cases = [
        EvalCase(
            case_id="case-ci",
            prompt="Diagnose failing GitHub CI checks",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_run_failed_logs",),
            checks=("github_run_failed_logs",),
        )
    ]
    router = MockRouterClient(
        experts=[
            MockExpert(
                skill_name="github-ci-triage",
                description="Diagnose failing GitHub CI checks",
                tools=("github_run_failed_logs", "litemcp_hook_test"),
                tool_schemas=(tool_schemas[0], tool_schemas[2]),
            ),
            MockExpert(
                skill_name="vercel-deploy-triage",
                description="Diagnose Vercel preview build logs",
                tools=("vercel_deployment_build_logs",),
                tool_schemas=(tool_schemas[1],),
            ),
        ],
        latency_ms=1.75,
    )

    seen_models: list[str] = []
    seen_arm3_prompts: list[str] = []

    def handler(req: InferenceRequest) -> str:
        seen_models.append(req.model)
        if "distilled Skill LoRA" in req.system_prompt:
            seen_arm3_prompts.append(req.system_prompt)
        return "Run github_run_failed_logs to inspect the failure."

    client = MockInferenceTransport(handler=handler)
    adapter_id = "skill-lora-abc123def456"

    m1 = BenchmarkManifest(
        run_id="cmp",
        arm="full-prompt",
        model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        seeds=(11, 29),
        corpus_hash="c" * 64,
    )
    m2 = BenchmarkManifest(
        run_id="cmp",
        arm="moe-prompt",
        model=m1.model,
        seeds=(11, 29),
        corpus_hash="c" * 64,
        top_k_experts=1,
        router_threshold=0.1,
    )
    m3 = BenchmarkManifest(
        run_id="cmp",
        arm="moe-lora-sft",
        model=ModelRef(
            model_id="Qwen/Qwen3-8B-Instruct",
            revision=VALID_SHA,
            adapter_id=adapter_id,
        ),
        seeds=(11, 29),
        corpus_hash="c" * 64,
        top_k_experts=1,
        router_threshold=0.1,
    )

    arm1_traces = run_arm1(m1, skills, cases, client, tool_schemas=tool_schemas)
    arm2_traces = run_arm2(m2, skills, cases, router, client, tool_schemas=tool_schemas)
    arm3_dir = tmp_path / "arm3"
    arm3_traces = run_arm3(
        m3,
        skills,
        cases,
        router,
        client,
        tool_schemas=tool_schemas,
        output_dir=arm3_dir,
    )

    assert len(arm3_traces) == 2
    assert all(trace.arm == "moe-lora-sft" for trace in arm3_traces)
    assert all(trace.model_id == adapter_id for trace in arm3_traces)
    assert seen_models[-2:] == [adapter_id, adapter_id]

    for prompt in seen_arm3_prompts:
        assert "Inspect failing logs" not in prompt
        assert "github_run_failed_logs" in prompt
        assert "litemcp_hook_test" not in prompt

    for t1, t2, t3 in zip(arm1_traces, arm2_traces, arm3_traces, strict=True):
        assert t3.input_tokens < t2.input_tokens < t1.input_tokens
        assert t3.routing is not None
        assert t3.routing.routing_recall == 1.0

    written = json.loads((arm3_dir / "traces.json").read_text(encoding="utf-8"))
    assert [RunTrace.from_dict(item) for item in written] == arm3_traces


def test_arm3_requires_adapter_id() -> None:
    manifest = BenchmarkManifest(
        run_id="missing-adapter",
        arm="moe-lora-sft",
        model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="c" * 64,
    )
    with pytest.raises(SchemaValidationError, match="adapter_id"):
        run_arm3(manifest, (), (), MockRouterClient(), MockInferenceTransport())


def test_arm3_hybrid_keeps_routed_schemas_while_promptless_omits_them() -> None:
    skills = [
        SkillDoc(
            name="github-ci-triage",
            description="Inspect failing CI checks.",
            body="Detailed instructions baked into adapter weights.",
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
        )
    ]
    tool_schemas: list[dict[str, object]] = [
        {"name": "github_pr_checks", "plugin": "ops-github", "tier": "read"},
        {"name": "github_pr_merge", "plugin": "ops-github", "tier": "write"},
    ]
    cases = [
        EvalCase(
            case_id="case-read",
            prompt="Check PR checks read-only",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_checks",),
            checks=("github_pr_checks",),
            metadata={"plugin": "ops-github", "tier": "read"},
        )
    ]
    router = MockRouterClient(
        experts=[
            MockExpert(
                skill_name="ops-github-read",
                description="Check PR checks read-only",
                tools=("github_pr_checks",),
                tool_schemas=(tool_schemas[0],),
            )
        ]
    )
    prompts: list[str] = []

    def handler(req: InferenceRequest) -> str:
        prompts.append(req.system_prompt)
        return "github_pr_checks"

    manifest = BenchmarkManifest(
        run_id="hybrid-cmp",
        arm="moe-lora-hybrid",
        model=ModelRef(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            revision=VALID_SHA,
            adapter_id="skill-lora-abc123",
        ),
        seeds=(11,),
        corpus_hash="d" * 64,
        top_k_experts=1,
        router_threshold=0.1,
    )
    hybrid = run_arm3(
        manifest,
        skills,
        cases,
        router,
        MockInferenceTransport(handler=handler),
        tool_schemas=tool_schemas,
        include_tool_schemas=True,
        arm_name="moe-lora-hybrid",
    )
    promptless = run_arm3(
        manifest,
        skills,
        cases,
        router,
        MockInferenceTransport(handler=handler),
        tool_schemas=tool_schemas,
        include_tool_schemas=False,
        arm_name="moe-lora-sft",
    )
    assert hybrid[0].arm == "moe-lora-hybrid"
    assert promptless[0].arm == "moe-lora-sft"
    assert "github_pr_checks" in prompts[0]
    assert "Detailed instructions" not in prompts[0]
    assert "github_pr_checks" not in prompts[1]
