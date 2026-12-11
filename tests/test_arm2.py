"""Unit tests for Arm 2 (moe-prompt) runner and routing metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skill_lora_bench.arm1 import run_arm1
from skill_lora_bench.arm2 import compute_routing_metrics, run_arm2
from skill_lora_bench.inference import InferenceRequest, MockInferenceTransport
from skill_lora_bench.models import BenchmarkManifest, EvalCase, ModelRef, RunTrace, SkillDoc
from skill_lora_bench.router_client import MockExpert, MockRouterClient

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def test_compute_routing_metrics_exact_and_edge_cases() -> None:
    exact = compute_routing_metrics(
        selected_experts=("github-pr", "vercel-deploy"),
        selected_tools=("gh_pr_view",),
        expected_skills=("github-pr", "vercel-deploy"),
        expected_tools=("gh_pr_view",),
        latency_ms=3.5,
    )
    assert exact.routing_precision == 1.0
    assert exact.routing_recall == 1.0
    assert exact.routing_f1 == 1.0
    assert exact.router_latency_ms == 3.5

    partial = compute_routing_metrics(
        selected_experts=("github-pr", "stripe-billing"),
        selected_tools=("gh_pr_view",),
        expected_skills=("github-pr", "vercel-deploy"),
        expected_tools=(),
        latency_ms=2.0,
    )
    # expected = {(skill, github-pr), (skill, vercel-deploy)} (2)
    # selected = {(skill, github-pr), (skill, stripe-billing), (tool, gh_pr_view)} (3)
    # tp = 1 => precision = 1/3, recall = 1/2, f1 = 2*(1/3)*(1/2)/(5/6) = 0.4
    assert partial.routing_precision == pytest.approx(1.0 / 3.0)
    assert partial.routing_recall == pytest.approx(0.5)
    assert partial.routing_f1 == pytest.approx(0.4)

    both_empty = compute_routing_metrics((), (), (), (), latency_ms=1.0)
    assert both_empty.routing_precision == 1.0
    assert both_empty.routing_recall == 1.0
    assert both_empty.routing_f1 == 1.0

    one_empty = compute_routing_metrics(("extra",), (), (), (), latency_ms=1.0)
    assert one_empty.routing_precision == 0.0
    assert one_empty.routing_recall == 0.0
    assert one_empty.routing_f1 == 0.0


def test_arm2_reduces_tokens_excludes_hooks_and_records_metrics(tmp_path: Path) -> None:
    skills = [
        SkillDoc(
            name="github-pr",
            description="Create and inspect GitHub pull requests.",
            body=(
                "Run gh pr checks before merging.\n"
                "Always enforce deterministic litemcp hooks outside the prompt."
            ),
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
            tags=("github", "pr"),
        ),
        SkillDoc(
            name="vercel-deploy",
            description="Inspect Vercel deployments and build logs.",
            body="Check vercel logs when deployment fails. " + ("x " * 120),
            plugin="ops-vercel",
            relative_path="ops-vercel/SKILL.md",
            content_sha256="b" * 64,
            tags=("vercel", "deploy"),
        ),
        SkillDoc(
            name="stripe-billing",
            description="Inspect Stripe invoices and subscriptions.",
            body="Query stripe invoices list for billing state. " + ("y " * 120),
            plugin="ops-stripe",
            relative_path="ops-stripe/SKILL.md",
            content_sha256="c" * 64,
            tags=("stripe", "billing"),
        ),
        SkillDoc(
            name="litemcp-hooks",
            description="Deterministic OS lifecycle guards.",
            body="Never bypass block-no-verify or protected-paths hooks.",
            plugin="litemcp-hooks",
            relative_path="litemcp-hooks/SKILL.md",
            content_sha256="d" * 64,
            tags=("litemcp-hooks",),
        ),
    ]
    tool_schemas: list[dict[str, object]] = [
        {"name": "gh_pr_checks", "description": "Check PR status"},
        {"name": "vercel_logs", "description": "Inspect build logs"},
        {"name": "stripe_invoices", "description": "List Stripe invoices"},
        {"name": "litemcp_hook_test", "description": "Test deterministic hooks"},
    ]
    cases = [
        EvalCase(
            case_id="case-pr",
            prompt="Check GitHub pull requests status",
            expected_skills=("github-pr",),
            expected_tools=("gh_pr_checks",),
            checks=("gh pr checks",),
        ),
        EvalCase(
            case_id="case-vercel",
            prompt="Check Vercel deployment build logs",
            expected_skills=("vercel-deploy",),
            expected_tools=("vercel_logs",),
            checks=("vercel logs",),
        ),
    ]

    router = MockRouterClient(
        experts=[
            MockExpert(
                skill_name="github-pr",
                description="GitHub pull requests status checks",
                tools=("gh_pr_checks", "litemcp_hook_test"),
                tool_schemas=(tool_schemas[0], tool_schemas[3]),
            ),
            MockExpert(
                skill_name="vercel-deploy",
                description="Vercel deployment build logs",
                tools=("vercel_logs",),
                tool_schemas=(tool_schemas[1],),
            ),
            MockExpert(
                skill_name="stripe-billing",
                description="Stripe invoices billing",
                tools=("stripe_invoices",),
                tool_schemas=(tool_schemas[2],),
            ),
            MockExpert(
                skill_name="litemcp-hooks",
                description="GitHub pull requests Vercel deployment deterministic hooks",
                tools=("litemcp_hook_test",),
                tool_schemas=(tool_schemas[3],),
            ),
        ],
        latency_ms=2.25,
    )

    seen_arm2_prompts: list[str] = []

    def handler(req: InferenceRequest) -> str:
        if "routed active skills" in req.system_prompt:
            seen_arm2_prompts.append(req.system_prompt)
        if "pull requests" in req.user_prompt.lower():
            return "Run gh pr checks before merging."
        return "Inspect vercel logs for build status."

    client = MockInferenceTransport(handler=handler)
    model_ref = ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA)
    arm1_manifest = BenchmarkManifest(
        run_id="run-cmp",
        arm="full-prompt",
        model=model_ref,
        seeds=(11, 29),
        corpus_hash="e" * 64,
    )
    arm2_manifest = BenchmarkManifest(
        run_id="run-cmp",
        arm="moe-prompt",
        model=model_ref,
        seeds=(11, 29),
        corpus_hash="e" * 64,
        top_k_experts=1,
        top_k_tools=4,
        router_threshold=0.2,
    )

    arm1_traces = run_arm1(arm1_manifest, skills, cases, client, tool_schemas=tool_schemas)
    arm2_dir = tmp_path / "arm2"
    arm2_traces = run_arm2(
        arm2_manifest,
        skills,
        cases,
        router,
        client,
        tool_schemas=tool_schemas,
        output_dir=arm2_dir,
    )

    assert len(arm2_traces) == 4
    assert all(trace.arm == "moe-prompt" for trace in arm2_traces)
    assert all(trace.passed for trace in arm2_traces)

    for trace1, trace2 in zip(arm1_traces, arm2_traces, strict=True):
        assert trace2.input_tokens < trace1.input_tokens
        assert trace2.routing is not None
        assert trace2.routing.router_latency_ms == 2.25
        assert trace2.routing.routing_recall == 1.0
        if trace2.case_id == "case-pr":
            assert trace2.routing.routing_precision == pytest.approx(2.0 / 3.0)
            assert trace2.routing.routing_f1 == pytest.approx(0.8)
        else:
            assert trace2.routing.routing_precision == 1.0
            assert trace2.routing.routing_f1 == 1.0

    for prompt in seen_arm2_prompts:
        assert "litemcp hooks" not in prompt.lower()
        assert "block-no-verify" not in prompt
        assert "litemcp_hook_test" not in prompt

    written = json.loads((arm2_dir / "traces.json").read_text(encoding="utf-8"))
    assert [RunTrace.from_dict(item) for item in written] == arm2_traces


def test_arm2_rejects_unpinned_model_revision() -> None:
    manifest = BenchmarkManifest(
        run_id="bad-arm2",
        arm="moe-prompt",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision="latest"),
        seeds=(11,),
        corpus_hash="f" * 64,
    )
    with pytest.raises(ValueError, match="40-character lowercase hex commit SHA"):
        run_arm2(manifest, (), (), MockRouterClient(), MockInferenceTransport())


def test_arm2_filters_explicit_hook_skill_and_uses_fallback_tool_schemas() -> None:
    skills = [
        SkillDoc(
            name="github-pr",
            description="Inspect PRs.",
            body="Use gh pr view.",
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
        ),
        SkillDoc(
            name="litemcp-hooks",
            description="Deterministic hooks.",
            body="Do not include this block-no-verify text.",
            plugin="litemcp-hooks",
            relative_path="litemcp-hooks/SKILL.md",
            content_sha256="b" * 64,
        ),
    ]
    cases = [
        EvalCase(
            case_id="case-hook-filter",
            prompt="Inspect PR",
            expected_skills=("github-pr",),
            expected_tools=("gh_pr_view",),
        )
    ]
    tool_schemas: list[dict[str, object]] = [
        {"function": {"name": "gh_pr_view", "description": "View PR"}},
        {"name": "litemcp_hook_guard", "description": "Hook tool"},
    ]
    router = MockRouterClient(
        experts=[
            MockExpert(
                skill_name="github-pr",
                description="Inspect PR",
                tools=("gh_pr_view",),
            ),
            MockExpert(
                skill_name="litemcp-hooks",
                description="Inspect PR",
                tools=("litemcp_hook_guard",),
            ),
        ]
    )
    prompts: list[str] = []

    def handler(req: InferenceRequest) -> str:
        prompts.append(req.system_prompt)
        return "gh pr view ok"

    manifest = BenchmarkManifest(
        run_id="run-hook-filter",
        arm="moe-prompt",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="c" * 64,
        top_k_experts=2,
        router_threshold=0.1,
    )
    traces = run_arm2(
        manifest,
        skills,
        cases,
        router,
        MockInferenceTransport(handler=handler),
        tool_schemas=tool_schemas,
    )
    assert len(traces) == 1
    assert "gh_pr_view" in prompts[0]
    assert "litemcp_hook_guard" not in prompts[0]
    assert "block-no-verify" not in prompts[0]


def test_arm2_matches_plugin_prefix_experts() -> None:
    skills = [
        SkillDoc(
            name="github-pr-delivery",
            description="Open and merge PRs.",
            body="Always open draft PRs targeting dev.",
            plugin="ops-github",
            relative_path="plugins/ops-github/skills/github-pr-delivery/SKILL.md",
            content_sha256="a" * 64,
        )
    ]
    cases = [
        EvalCase(
            case_id="case-plugin-prefix",
            prompt="Open PR targeting dev",
            expected_skills=("github-pr-delivery",),
            expected_tools=("github_pr_create",),
        )
    ]
    router = MockRouterClient(
        experts=[
            MockExpert(
                skill_name="ops-github-write",
                description="Open PR targeting dev",
                tools=("github_pr_create",),
            )
        ]
    )
    prompts: list[str] = []

    def handler(req: InferenceRequest) -> str:
        prompts.append(req.system_prompt)
        return "draft PR targeting dev"

    manifest = BenchmarkManifest(
        run_id="run-plugin-prefix",
        arm="moe-prompt",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="d" * 64,
        top_k_experts=1,
        router_threshold=0.1,
    )
    traces = run_arm2(manifest, skills, cases, router, MockInferenceTransport(handler=handler))
    assert len(traces) == 1
    assert "github-pr-delivery" in prompts[0]


def test_arm2_plugin_normalized_f1_and_policy_tier_gating() -> None:
    skills = [
        SkillDoc(
            name="github-ci-triage",
            description="Inspect failing CI checks.",
            body="Use github_pr_checks.",
            plugin="ops-github",
            relative_path="plugins/ops-github/skills/github-ci-triage/SKILL.md",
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
    # Sparse-index style router returns server IDs without embedded tools.
    router = MockRouterClient(
        experts=[
            MockExpert(
                skill_name="ops-github-read",
                description="Check PR checks read-only",
                tools=(),
            )
        ]
    )
    prompts: list[str] = []

    def handler(req: InferenceRequest) -> str:
        prompts.append(req.system_prompt)
        return "Use github_pr_checks."

    manifest = BenchmarkManifest(
        run_id="run-norm",
        arm="moe-prompt",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="e" * 64,
        top_k_experts=1,
        router_threshold=0.1,
    )
    traces = run_arm2(
        manifest,
        skills,
        cases,
        router,
        MockInferenceTransport(handler=handler),
        tool_schemas=tool_schemas,
    )
    assert len(traces) == 1
    assert "github_pr_checks" in prompts[0]
    assert "github_pr_merge" not in prompts[0]
    assert traces[0].routing is not None
    assert traces[0].routing.routing_f1 == 1.0
    assert traces[0].routing.policy_violation is False
