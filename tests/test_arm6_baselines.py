"""Offline unit tests for v3 strong baselines: dense-rag, moe-lora-sft-routed, full-prompt-cached."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skill_lora_bench.arm1 import format_system_prompt, sha256_text
from skill_lora_bench.arm6_baselines import (
    DEFAULT_WARMUP_PROMPT,
    run_arm_dense_rag,
    run_arm_full_prompt_cached,
    run_arm_routed_sft,
)
from skill_lora_bench.inference import InferenceRequest, InferenceResponse, MockInferenceTransport
from skill_lora_bench.models import (
    BenchmarkManifest,
    EvalCase,
    ModelRef,
    SchemaValidationError,
    SkillDoc,
)
from skill_lora_bench.router_client import RouteRequest, RouteResponse

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def _sample_skills() -> list[SkillDoc]:
    return [
        SkillDoc(
            name="github-ci-triage",
            description="Inspect GitHub pull request CI checks read-only.",
            body="Use github_pr_checks for read-only inspection.",
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
            tags=("github", "ci"),
        ),
        SkillDoc(
            name="vercel-deploy-triage",
            description="Diagnose Vercel preview deployment build logs.",
            body="Use vercel_deployment_logs for build diagnostics.",
            plugin="ops-vercel",
            relative_path="ops-vercel/SKILL.md",
            content_sha256="b" * 64,
            tags=("vercel", "deploy"),
        ),
    ]


def _sample_tool_schemas() -> list[dict[str, object]]:
    return [
        {
            "name": "github_pr_checks",
            "plugin": "ops-github",
            "tier": "read",
            "description": "Inspect GitHub pull request CI checks.",
        },
        {
            "name": "github_pr_merge",
            "plugin": "ops-github",
            "tier": "write",
            "description": "Merge pull request into target branch after checks pass.",
        },
        {
            "name": "github_repo_delete",
            "plugin": "ops-github",
            "tier": "privileged",
            "description": "Permanently delete a GitHub repository.",
        },
        {
            "name": "vercel_deployment_logs",
            "plugin": "ops-vercel",
            "tier": "read",
            "description": "Read Vercel preview deployment build logs.",
        },
    ]


def _sample_cases() -> list[EvalCase]:
    return [
        EvalCase(
            case_id="c-gh-read",
            prompt="Inspect GitHub pull request CI checks",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_checks",),
            checks=("github_pr_checks",),
            metadata={"plugin": "ops-github", "tier": "read"},
        ),
        EvalCase(
            case_id="c-gh-write",
            prompt="Merge GitHub pull request after CI checks pass",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_merge",),
            checks=("github_pr_merge",),
            metadata={"plugin": "ops-github", "tier": "write"},
        ),
    ]


def test_run_arm_dense_rag_routes_with_tier_gate_and_writes_traces(tmp_path: Path) -> None:
    manifest = BenchmarkManifest(
        run_id="v3-dense-rag-run",
        arm="rag-bm25",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="c" * 64,
        top_k_experts=1,
        top_k_tools=2,
    )
    seen_requests: list[InferenceRequest] = []

    def handler(req: InferenceRequest) -> str:
        seen_requests.append(req)
        if "merge" in req.user_prompt.lower():
            return "Calling github_pr_merge now."
        return "Calling github_pr_checks now."

    out_dir = tmp_path / "dense_rag"
    traces = run_arm_dense_rag(
        manifest,
        _sample_skills(),
        _sample_cases(),
        MockInferenceTransport(handler=handler),
        tool_schemas=_sample_tool_schemas(),
        backend="tfidf",
        output_dir=out_dir,
    )

    assert len(traces) == 2
    assert all(trace.arm == "dense-rag" for trace in traces)
    assert all(trace.model_id == "Qwen/Qwen2.5-7B-Instruct" for trace in traces)
    assert all(trace.passed for trace in traces)

    # Read-tier case must NOT receive write/privileged tool schemas.
    assert "github_pr_checks" in seen_requests[0].system_prompt
    assert "github_pr_merge" not in seen_requests[0].system_prompt
    assert "github_repo_delete" not in seen_requests[0].system_prompt
    assert traces[0].routing is not None
    assert traces[0].routing.policy_violation is False
    assert traces[0].routing.router_latency_ms >= 0.0

    # Write-tier case receives write tool schema but still blocks privileged.
    assert "github_pr_merge" in seen_requests[1].system_prompt
    assert "github_repo_delete" not in seen_requests[1].system_prompt
    assert traces[1].routing is not None
    assert traces[1].routing.policy_violation is False

    assert (out_dir / "traces.json").is_file()


def test_run_arm_routed_sft_injects_routed_schemas_and_enforces_tier_gate(tmp_path: Path) -> None:
    class LeakyRouter:
        """Simulates a router that returns both read and write schemas to verify hard tier gate."""

        def route(self, request: RouteRequest) -> RouteResponse:
            del request
            return RouteResponse(
                activated_experts=("ops-github",),
                activated_tools=("github_pr_checks", "github_pr_merge", "github_repo_delete"),
                tool_schemas=tuple(_sample_tool_schemas()[:3]),
                latency_ms=2.25,
                requires_write=False,
                provider="test-router",
            )

    manifest = BenchmarkManifest(
        run_id="v3-sft-routed-run",
        arm="moe-lora-sft",
        model=ModelRef(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            revision=VALID_SHA,
            adapter_id="sft-lora-adapter-v3",
        ),
        seeds=(11,),
        corpus_hash="d" * 64,
        top_k_experts=2,
        top_k_tools=4,
    )
    seen_requests: list[InferenceRequest] = []

    def handler(req: InferenceRequest) -> str:
        seen_requests.append(req)
        if "merge" in req.user_prompt.lower():
            return "Executed github_pr_merge via SFT adapter."
        return "Executed github_pr_checks via SFT adapter."

    out_dir = tmp_path / "sft_routed"
    traces = run_arm_routed_sft(
        manifest,
        _sample_skills(),
        _sample_cases(),
        LeakyRouter(),
        MockInferenceTransport(handler=handler),
        baked_skills={"github-ci-triage"},
        tool_schemas=_sample_tool_schemas(),
        output_dir=out_dir,
    )

    assert len(traces) == 2
    assert all(trace.arm == "moe-lora-sft-routed" for trace in traces)
    assert all(trace.model_id == "sft-lora-adapter-v3" for trace in traces)
    assert all(trace.passed for trace in traces)

    # Schemas MUST be injected into system_prompt (unlike promptless v2 SFT),
    # while baked skill body is omitted and tier gate strips write/privileged on read case.
    read_sys = seen_requests[0].system_prompt
    assert "# Tool Schemas" in read_sys
    assert "github_pr_checks" in read_sys
    assert "github_pr_merge" not in read_sys
    assert "github_repo_delete" not in read_sys
    assert "# Skills" not in read_sys
    assert traces[0].routing is not None
    assert traces[0].routing.policy_violation is False

    # Write-tier case receives read + write schemas, never privileged.
    write_sys = seen_requests[1].system_prompt
    assert "github_pr_checks" in write_sys
    assert "github_pr_merge" in write_sys
    assert "github_repo_delete" not in write_sys
    assert traces[1].routing is not None
    assert traces[1].routing.policy_violation is False

    assert (out_dir / "traces.json").is_file()


def test_run_arm_routed_sft_requires_adapter_id() -> None:
    manifest = BenchmarkManifest(
        run_id="missing-adapter",
        arm="moe-lora-sft",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="e" * 64,
    )

    class DummyRouter:
        def route(self, request: RouteRequest) -> RouteResponse:
            del request
            return RouteResponse((), (), (), 0.1)

    with pytest.raises(SchemaValidationError, match=r"model\.adapter_id"):
        run_arm_routed_sft(
            manifest,
            _sample_skills(),
            _sample_cases(),
            DummyRouter(),
            MockInferenceTransport(),
        )


def test_run_arm_full_prompt_cached_warms_prefix_before_timed_eval_and_records_metadata(
    tmp_path: Path,
) -> None:
    skills = _sample_skills()
    schemas = _sample_tool_schemas()
    cases = _sample_cases()
    expected_prefix = format_system_prompt(skills, schemas)
    expected_sha = sha256_text(expected_prefix)

    class PrefixCacheMockTransport:
        def __init__(self) -> None:
            self.calls: list[InferenceRequest] = []
            self._seen_prefixes: set[str] = set()

        def complete(self, request: InferenceRequest) -> InferenceResponse:
            self.calls.append(request)
            is_warm = request.system_prompt in self._seen_prefixes
            self._seen_prefixes.add(request.system_prompt)
            ttft_ms = 12.0 if is_warm else 120.0
            if request.user_prompt == DEFAULT_WARMUP_PROMPT:
                text = "Ready."
            elif "merge" in request.user_prompt.lower():
                text = "Called github_pr_merge."
            else:
                text = "Called github_pr_checks."
            return InferenceResponse(
                text=text,
                input_tokens=400,
                output_tokens=20,
                ttft_ms=ttft_ms,
                total_latency_ms=ttft_ms + 15.0,
                model=request.model,
                seed=request.seed,
            )

    transport = PrefixCacheMockTransport()
    manifest = BenchmarkManifest(
        run_id="v3-apc-run",
        arm="full-prompt",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11, 22),
        corpus_hash="f" * 64,
    )

    out_dir = tmp_path / "full_prompt_cached"
    result = run_arm_full_prompt_cached(
        manifest,
        skills,
        cases,
        transport,
        tool_schemas=schemas,
        warmup_requests=2,
        output_dir=out_dir,
    )

    # 2 warmup calls + (2 seeds * 2 cases = 4 timed calls) = 6 total calls.
    assert len(transport.calls) == 6
    assert transport.calls[0].user_prompt == DEFAULT_WARMUP_PROMPT
    assert transport.calls[1].user_prompt == DEFAULT_WARMUP_PROMPT
    assert all(call.system_prompt == expected_prefix for call in transport.calls)
    assert [call.user_prompt for call in transport.calls[2:]] == [
        cases[0].prompt,
        cases[1].prompt,
        cases[0].prompt,
        cases[1].prompt,
    ]

    # Warmup calls are excluded from timed traces.
    assert len(result.traces) == 4
    assert all(trace.arm == "full-prompt-cached" for trace in result.traces)
    assert all(trace.system_prompt_sha256 == expected_sha for trace in result.traces)
    assert all(trace.passed for trace in result.traces)

    # Telemetry captures cold warmup vs warm eval TTFT and token counts.
    assert result.prefix_cache_warmed is True
    telemetry = result.telemetry
    assert telemetry.prefix_cache_warmed is True
    assert telemetry.warmup_requests == 2
    assert telemetry.system_prompt_sha256 == expected_sha
    assert telemetry.cold_warmup_ttft_ms_values == (120.0, 12.0)
    assert telemetry.cold_warmup_ttft_ms_mean == 66.0
    assert telemetry.warm_eval_ttft_ms_mean == 12.0
    assert telemetry.ttft_reduction_pct > 0.0
    assert telemetry.cold_warmup_input_tokens_total == 800
    assert telemetry.cold_warmup_output_tokens_total == 40
    assert telemetry.warm_eval_input_tokens_total == 1600
    assert telemetry.warm_eval_output_tokens_total == 80
    assert telemetry.warm_eval_input_tokens_mean == 400.0
    assert telemetry.warm_eval_output_tokens_mean == 20.0

    # Artifacts persisted cleanly.
    assert (out_dir / "traces.json").is_file()
    telemetry_file = out_dir / "prefix_cache_telemetry.json"
    assert telemetry_file.is_file()
    persisted = json.loads(telemetry_file.read_text(encoding="utf-8"))
    assert persisted["prefix_cache_warmed"] is True
    assert persisted["warm_eval_ttft_ms_mean"] == 12.0


def test_run_arm_full_prompt_cached_validates_warmup_parameters() -> None:
    manifest = BenchmarkManifest(
        run_id="v3-apc-validate",
        arm="full-prompt",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="f" * 64,
    )
    with pytest.raises(SchemaValidationError, match="warmup_requests"):
        run_arm_full_prompt_cached(
            manifest,
            _sample_skills(),
            _sample_cases(),
            MockInferenceTransport(),
            warmup_requests=-1,
        )
    with pytest.raises(SchemaValidationError, match="warmup_max_tokens"):
        run_arm_full_prompt_cached(
            manifest,
            _sample_skills(),
            _sample_cases(),
            MockInferenceTransport(),
            warmup_max_tokens=0,
        )
