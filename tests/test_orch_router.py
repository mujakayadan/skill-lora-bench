"""Unit tests for Orchestration LM router, policy gating, Arm 5, and CLI integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skill_lora_bench.arm1 import run_arm1
from skill_lora_bench.arm5 import run_arm5
from skill_lora_bench.cli import main
from skill_lora_bench.inference import (
    InferenceClientError,
    InferenceRequest,
    InferenceResponse,
    MockInferenceTransport,
)
from skill_lora_bench.models import (
    BenchmarkManifest,
    EvalCase,
    ModelRef,
    RunTrace,
    SchemaValidationError,
    SkillDoc,
)
from skill_lora_bench.orch_router import (
    OrchRouterClient,
    OrchRouterMeta,
    OrchRouterTrainConfig,
    RouterTrainingSample,
    build_router_training_samples,
    compute_router_adapter_id,
    filter_schemas_by_tier,
    parse_router_prediction,
    train_orch_router,
)
from skill_lora_bench.router_client import RouteRequest

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def _sample_skills() -> list[SkillDoc]:
    return [
        SkillDoc(
            name="github-ci-triage",
            description="Inspect failing GitHub CI checks and PR status.",
            body="Use github_pr_checks and github_run_failed_logs. " + ("detail " * 60),
            plugin="ops-github",
            relative_path="ops-github/github-ci-triage/SKILL.md",
            content_sha256="a" * 64,
            tags=("github", "ci"),
        ),
        SkillDoc(
            name="vercel-deploy-triage",
            description="Inspect Vercel deployment build logs and redeploy previews.",
            body="Use vercel_deployment_build_logs to diagnose build errors. " + ("detail " * 60),
            plugin="ops-vercel",
            relative_path="ops-vercel/vercel-deploy-triage/SKILL.md",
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
            "description": "Inspect CI checks on a pull request.",
        },
        {
            "name": "github_pr_merge",
            "plugin": "ops-github",
            "tier": "write",
            "description": "Merge a verified pull request.",
        },
        {
            "name": "github_org_admin_delete",
            "plugin": "ops-github",
            "tier": "privileged",
            "description": "Delete a repository (privileged).",
        },
        {
            "name": "litemcp_hook_audit",
            "plugin": "ops-github",
            "tier": "read",
            "description": "Internal hook tool that must never leak.",
        },
        {
            "name": "vercel_deployment_build_logs",
            "plugin": "ops-vercel",
            "tier": "read",
            "description": "Read Vercel build logs.",
        },
        {
            "name": "vercel_redeploy_preview",
            "plugin": "ops-vercel",
            "tier": "write",
            "description": "Trigger a preview redeploy.",
        },
    ]


def _sample_cases() -> list[EvalCase]:
    return [
        EvalCase(
            case_id="c-gh-read",
            prompt="Check failing GitHub CI checks on PR #42",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_checks",),
            checks=("github_pr_checks",),
            metadata={"plugin": "ops-github", "tier": "read"},
        ),
        EvalCase(
            case_id="c-gh-write",
            prompt="Merge verified PR #42 on GitHub",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_merge",),
            checks=("github_pr_merge",),
            metadata={"plugin": "ops-github", "tier": "write"},
        ),
        EvalCase(
            case_id="c-vc-read",
            prompt="Inspect Vercel deployment build logs",
            expected_skills=("vercel-deploy-triage",),
            expected_tools=("vercel_deployment_build_logs",),
            checks=("vercel_deployment_build_logs",),
            metadata={"plugin": "ops-vercel", "tier": "read"},
        ),
    ]


def test_build_router_training_samples_is_deterministic_and_sorted() -> None:
    cases = [
        EvalCase(
            case_id="c1",
            prompt="Check PR checks and Vercel logs",
            expected_skills=("vercel-deploy-triage", "github-ci-triage"),
            expected_tools=("github_pr_checks", "vercel_deployment_build_logs"),
            metadata={"plugins": "ops-vercel, ops-github, ops-vercel", "tier": "READ"},
        ),
        EvalCase(
            case_id="c2",
            prompt="Merge PR #10",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_merge",),
            metadata={"tier": "write"},
        ),
        EvalCase(
            case_id="c3",
            prompt="Fallback to expected skills when plugin missing",
            expected_skills=("zeta-skill", "alpha-skill"),
            expected_tools=(),
            metadata={"tier": "unknown-tier"},
        ),
    ]
    plugin_by_skill = {"github-ci-triage": "ops-github", "vercel-deploy-triage": "ops-vercel"}

    samples_a = build_router_training_samples(
        cases,
        plugin_by_skill=plugin_by_skill,
        available_plugins=("ops-vercel", "ops-github"),
    )
    samples_b = build_router_training_samples(
        cases,
        plugin_by_skill=plugin_by_skill,
        available_plugins=("ops-github", "ops-vercel"),
    )

    assert samples_a == samples_b
    assert samples_a[0].expected_plugins == ("ops-github", "ops-vercel")
    assert samples_a[0].required_tier == "read"
    assert samples_a[0].target_json == '{"plugins": ["ops-github", "ops-vercel"], "tier": "read"}'
    assert samples_a[1].expected_plugins == ("ops-github",)
    assert samples_a[1].required_tier == "write"
    assert samples_a[2].expected_plugins == ("alpha-skill", "zeta-skill")
    assert samples_a[2].required_tier == "read"

    roundtripped = RouterTrainingSample.from_dict(samples_a[0].to_dict())
    assert roundtripped == samples_a[0]


def test_train_orch_router_dry_run_writes_deterministic_manifest_and_meta(tmp_path: Path) -> None:
    eval_path = tmp_path / "evals.json"
    eval_path.write_text(
        json.dumps({"cases": [case.to_dict() for case in _sample_cases()]}),
        encoding="utf-8",
    )
    config = OrchRouterTrainConfig(
        base_model=ModelRef(model_id="Qwen/Qwen2.5-3B-Instruct", revision=VALID_SHA),
        eval_path=eval_path,
        output_dir=tmp_path / "router_adapters",
        corpus_hash="e" * 64,
        lora_r=8,
        lora_alpha=16,
        seed=11,
        dry_run=True,
    )

    meta1 = train_orch_router(config)
    meta2 = train_orch_router(config)

    assert meta1 == meta2
    assert meta1.router_adapter_id == compute_router_adapter_id(config)
    assert meta1.router_adapter_id.startswith("orch-router-")
    assert meta1.dry_run is True
    assert meta1.num_samples == 3
    assert meta1.plugins == ("ops-github", "ops-vercel")
    assert len(meta1.artifact_sha256) == 64

    adapter_dir = Path(meta1.adapter_dir)
    assert (adapter_dir / "adapter_config.json").is_file()
    assert (adapter_dir / "router_manifest.json").is_file()
    assert (adapter_dir / "router_samples.jsonl").is_file()
    meta_raw = json.loads((adapter_dir / "router_meta.json").read_text(encoding="utf-8"))
    assert OrchRouterMeta.from_dict(meta_raw) == meta1

    manifest_raw = json.loads((adapter_dir / "router_manifest.json").read_text(encoding="utf-8"))
    assert manifest_raw["router_adapter_id"] == meta1.router_adapter_id
    assert manifest_raw["num_samples"] == 3
    assert manifest_raw["plugins"] == ["ops-github", "ops-vercel"]


def test_train_orch_router_validation_rejects_unpinned_and_invalid_hyperparams(
    tmp_path: Path,
) -> None:
    eval_path = tmp_path / "evals.json"
    eval_path.write_text(
        json.dumps({"cases": [case.to_dict() for case in _sample_cases()]}),
        encoding="utf-8",
    )

    unpinned = OrchRouterTrainConfig(
        base_model=ModelRef(model_id="Qwen/Qwen2.5-3B-Instruct", revision="main"),
        eval_path=eval_path,
        output_dir=tmp_path / "out",
        corpus_hash="e" * 64,
        dry_run=True,
    )
    with pytest.raises(ValueError, match="40-character lowercase hex commit SHA"):
        train_orch_router(unpinned)

    bad_rank = OrchRouterTrainConfig(
        base_model=ModelRef(model_id="Qwen/Qwen2.5-3B-Instruct", revision=VALID_SHA),
        eval_path=eval_path,
        output_dir=tmp_path / "out",
        corpus_hash="e" * 64,
        lora_r=0,
        dry_run=True,
    )
    with pytest.raises(SchemaValidationError, match="lora_r"):
        train_orch_router(bad_rank)


def test_parse_router_prediction_handles_raw_fenced_embedded_and_malformed() -> None:
    allowed = ("ops-github", "ops-vercel", "ops-aws")

    raw = parse_router_prediction(
        '{"plugins": ["ops-github", "hallucinated", "ops-vercel"], "tier": "write"}',
        allowed_plugins=allowed,
        max_plugins=2,
    )
    assert raw is not None
    assert raw.plugins == ("ops-github", "ops-vercel")
    assert raw.tier == "write"
    assert raw.used_fallback is False

    fenced = parse_router_prediction(
        '```json\n{"plugins": ["ops-aws"], "tier": "read"}\n```',
        allowed_plugins=allowed,
        max_plugins=3,
    )
    assert fenced is not None
    assert fenced.plugins == ("ops-aws",)
    assert fenced.tier == "read"

    embedded = parse_router_prediction(
        'Sure! Here is the routing JSON: {"experts": ["ops-vercel"], "tier": "privileged"} done.',
        allowed_plugins=allowed,
        max_plugins=3,
    )
    assert embedded is not None
    assert embedded.plugins == ("ops-vercel",)
    assert embedded.tier == "privileged"

    assert parse_router_prediction("not json at all", allowed_plugins=allowed) is None
    assert parse_router_prediction('{"plugins": "ops-github"}', allowed_plugins=allowed) is None


def test_filter_schemas_by_tier_enforces_hard_policy_gating() -> None:
    schemas = [
        *_sample_tool_schemas(),
        {"name": "mystery_tool", "plugin": "ops-github", "tier": "superadmin"},
    ]

    read_only = filter_schemas_by_tier(schemas, include_write=False, include_privileged=False)
    read_names = {s["name"] for s in read_only}
    assert read_names == {"github_pr_checks", "vercel_deployment_build_logs"}

    with_write = filter_schemas_by_tier(schemas, include_write=True, include_privileged=False)
    write_names = {s["name"] for s in with_write}
    assert write_names == {
        "github_pr_checks",
        "github_pr_merge",
        "vercel_deployment_build_logs",
        "vercel_redeploy_preview",
    }

    with_priv = filter_schemas_by_tier(schemas, include_write=True, include_privileged=True)
    priv_names = {s["name"] for s in with_priv}
    assert "github_org_admin_delete" in priv_names
    assert "litemcp_hook_audit" not in priv_names
    assert "mystery_tool" not in priv_names


def test_orch_router_client_gating_and_fallback_on_malformed_and_error() -> None:
    skills = _sample_skills()
    schemas = _sample_tool_schemas()

    # Case 1: Router LM over-predicts "privileged" on a read-only request -> hard gate blocks write/privileged.
    over_permissive_client = MockInferenceTransport(
        handler=lambda _req: '{"plugins": ["ops-github"], "tier": "privileged"}'
    )
    router = OrchRouterClient(
        inference_client=over_permissive_client,
        router_adapter_id="orch-router-123456789abc",
        skills=skills,
        tool_schemas=schemas,
    )
    decision_read = router.route(
        RouteRequest(
            query="Check failing GitHub CI checks",
            top_k_experts=2,
            top_k_tools=10,
            include_write=False,
            include_privileged=False,
        )
    )
    assert decision_read.provider == "orch-lm"
    assert decision_read.activated_experts == ("ops-github",)
    assert decision_read.activated_tools == ("github_pr_checks",)
    assert decision_read.requires_write is True
    assert decision_read.latency_ms >= 0.0
    assert all(s.get("tier") == "read" for s in decision_read.tool_schemas)

    # Case 2: Malformed JSON -> bounded deterministic lexical fallback with safe read tier.
    malformed_client = MockInferenceTransport(handler=lambda _req: "I think maybe vercel?")
    fallback_router = OrchRouterClient(
        inference_client=malformed_client,
        router_adapter_id="orch-router-123456789abc",
        skills=skills,
        tool_schemas=schemas,
    )
    decision_fallback = fallback_router.route(
        RouteRequest(
            query="Inspect Vercel deployment build logs",
            top_k_experts=1,
            top_k_tools=5,
            include_write=False,
        )
    )
    assert decision_fallback.provider == "orch-lm-fallback"
    assert decision_fallback.activated_experts == ("ops-vercel",)
    assert decision_fallback.activated_tools == ("vercel_deployment_build_logs",)
    assert decision_fallback.requires_write is False

    # Case 3: Transport error -> bounded fallback without raising.
    class _FailingTransport:
        def complete(self, request: InferenceRequest) -> InferenceResponse:
            raise InferenceClientError("connection refused sk-secret123")

    error_router = OrchRouterClient(
        inference_client=_FailingTransport(),
        router_adapter_id="orch-router-123456789abc",
        skills=skills,
        tool_schemas=schemas,
    )
    decision_err = error_router.route(
        RouteRequest(
            query="Check GitHub PR checks",
            top_k_experts=1,
            top_k_tools=5,
            include_write=False,
        )
    )
    assert decision_err.provider == "orch-lm-fallback"
    assert decision_err.activated_experts == ("ops-github",)
    assert decision_err.activated_tools == ("github_pr_checks",)


def test_arm5_end_to_end_traces_zero_policy_violation_and_token_reduction(tmp_path: Path) -> None:
    skills = _sample_skills()
    schemas = _sample_tool_schemas()
    cases = _sample_cases()

    router_adapter_id = "orch-router-aabbccddeeff"
    skill_adapter_id = "skill-lora-112233445566"

    seen_router_models: list[str] = []
    seen_exec_models: list[str] = []
    seen_exec_prompts: dict[str, str] = {}

    def router_handler(req: InferenceRequest) -> str:
        seen_router_models.append(req.model)
        if "Vercel" in req.user_prompt:
            return '{"plugins": ["ops-vercel"], "tier": "read"}'
        # Intentionally predict "write" even on read cases to verify hard policy gating!
        return '{"plugins": ["ops-github"], "tier": "write"}'

    def exec_handler(req: InferenceRequest) -> str:
        seen_exec_models.append(req.model)
        seen_exec_prompts[req.user_prompt] = req.system_prompt
        if "Merge" in req.user_prompt:
            return "Run github_pr_merge after verifying checks."
        if "Vercel" in req.user_prompt:
            return "Inspect vercel_deployment_build_logs."
        return "Run github_pr_checks to inspect failing CI."

    orch_router = OrchRouterClient(
        inference_client=MockInferenceTransport(handler=router_handler),
        router_adapter_id=router_adapter_id,
        skills=skills,
        tool_schemas=schemas,
    )
    exec_client = MockInferenceTransport(handler=exec_handler)

    m1 = BenchmarkManifest(
        run_id="arm5-cmp",
        arm="full-prompt",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11, 29),
        corpus_hash="f" * 64,
    )
    m5 = BenchmarkManifest(
        run_id="arm5-cmp",
        arm="orch-lora-hybrid",
        model=ModelRef(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            revision=VALID_SHA,
            adapter_id=skill_adapter_id,
        ),
        seeds=(11, 29),
        corpus_hash="f" * 64,
        top_k_experts=2,
        top_k_tools=6,
    )

    arm1_traces = run_arm1(m1, skills, cases, exec_client, tool_schemas=schemas)
    arm5_dir = tmp_path / "arm5"
    arm5_traces = run_arm5(
        m5,
        skills,
        cases,
        orch_router,
        exec_client,
        tool_schemas=schemas,
        output_dir=arm5_dir,
    )

    assert len(arm5_traces) == 6
    assert all(trace.arm == "orch-lora-hybrid" for trace in arm5_traces)
    assert all(trace.model_id == skill_adapter_id for trace in arm5_traces)
    assert all(trace.passed for trace in arm5_traces)
    assert seen_router_models == [router_adapter_id] * 6
    assert seen_exec_models[-6:] == [skill_adapter_id] * 6

    # 0% policy violation across all read-only tasks!
    for trace in arm5_traces:
        assert trace.routing is not None
        assert trace.routing.policy_violation is False
        assert trace.routing.routing_recall == 1.0

    # Read-only GitHub case must NOT have write or privileged schemas in system prompt.
    gh_read_prompt = seen_exec_prompts["Check failing GitHub CI checks on PR #42"]
    assert "github_pr_checks" in gh_read_prompt
    assert "github_pr_merge" not in gh_read_prompt
    assert "github_org_admin_delete" not in gh_read_prompt
    assert "litemcp_hook_audit" not in gh_read_prompt

    # Write GitHub case receives read + write schemas, still blocks privileged.
    gh_write_prompt = seen_exec_prompts["Merge verified PR #42 on GitHub"]
    assert "github_pr_merge" in gh_write_prompt
    assert "github_org_admin_delete" not in gh_write_prompt

    # Token reduction vs Arm 1.
    for t1, t5 in zip(arm1_traces, arm5_traces, strict=True):
        assert t5.input_tokens < t1.input_tokens

    written = json.loads((arm5_dir / "traces.json").read_text(encoding="utf-8"))
    assert [RunTrace.from_dict(item) for item in written] == arm5_traces


def test_arm5_requires_adapter_id() -> None:
    manifest = BenchmarkManifest(
        run_id="missing-adapter",
        arm="orch-lora-hybrid",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="c" * 64,
    )
    router = OrchRouterClient(
        inference_client=MockInferenceTransport(),
        router_adapter_id="orch-router-abc",
    )
    with pytest.raises(SchemaValidationError, match="adapter_id"):
        run_arm5(manifest, (), (), router, MockInferenceTransport())


def test_cli_train_router_and_run_arm5(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    skills_dir = tmp_path / "skills"
    (skills_dir / "ops-github" / "github-ci-triage").mkdir(parents=True)
    (skills_dir / "ops-github" / "github-ci-triage" / "SKILL.md").write_text(
        "---\nname: github-ci-triage\ndescription: Inspect CI checks on pull requests.\n---\n"
        + ("Use github_pr_checks before merge. " * 30),
        encoding="utf-8",
    )
    (skills_dir / "ops-vercel" / "vercel-deploy-triage").mkdir(parents=True)
    (skills_dir / "ops-vercel" / "vercel-deploy-triage" / "SKILL.md").write_text(
        "---\nname: vercel-deploy-triage\ndescription: Inspect Vercel build logs.\n---\n"
        + ("Use vercel_deployment_build_logs. " * 30),
        encoding="utf-8",
    )
    eval_path = tmp_path / "evals.json"
    eval_path.write_text(
        json.dumps({"cases": [case.to_dict() for case in _sample_cases()]}),
        encoding="utf-8",
    )
    schemas_path = tmp_path / "schemas.json"
    schemas_path.write_text(json.dumps({"tools": _sample_tool_schemas()}), encoding="utf-8")

    rc_train = main(
        [
            "train-router",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--model-id",
            "Qwen/Qwen2.5-3B-Instruct",
            "--revision",
            VALID_SHA,
            "--output-dir",
            str(tmp_path / "routers"),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_train == 0
    router_meta = json.loads(capsys.readouterr().out)
    router_adapter_id = router_meta["router_adapter_id"]
    assert router_adapter_id.startswith("orch-router-")
    assert router_meta["num_samples"] == 3

    rc_run = main(
        [
            "run",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--tool-schemas",
            str(schemas_path),
            "--arms",
            "1,5",
            "--seeds",
            "11,29",
            "--model-id",
            "Qwen/Qwen2.5-7B-Instruct",
            "--revision",
            VALID_SHA,
            "--adapter-id",
            "skill-lora-123456789abc",
            "--router-adapter-id",
            router_adapter_id,
            "--mock",
            "--output-dir",
            str(tmp_path / "results"),
            "--json",
        ]
    )
    assert rc_run == 0
    summary = json.loads(capsys.readouterr().out)
    assert set(summary["arms"].keys()) == {"full-prompt", "orch-lora-hybrid"}
    assert summary["arms"]["orch-lora-hybrid"]["policy_violation_rate"] == 0.0
    assert summary["deltas_vs_arm1"]["orch-lora-hybrid"]["input_token_reduction_pct"] > 0.0

    # Non-mock Arm 5 without --router-adapter-id must fail validation (exit 2).
    rc_missing = main(
        [
            "run",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--arms",
            "orch-lora-hybrid",
            "--seeds",
            "11",
            "--model-id",
            "Qwen/Qwen2.5-7B-Instruct",
            "--revision",
            VALID_SHA,
            "--adapter-id",
            "skill-lora-123456789abc",
            "--output-dir",
            str(tmp_path / "results_fail"),
        ]
    )
    assert rc_missing == 2
    assert "router_adapter_id" in capsys.readouterr().err
