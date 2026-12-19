"""Offline deterministic unit tests for the multi-label classifier router and clf-lora-hybrid."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from skill_lora_bench.arm1 import run_arm1
from skill_lora_bench.classifier_router import (
    CalibrationResult,
    ClassifierRouterClient,
    ClassifierRouterConfig,
    ClassifierRouteResponse,
    ClassifierRouterMeta,
    ClassifierTrainingSample,
    MultiLabelPluginClassifier,
    build_classifier_training_samples,
    calibrate_threshold,
    run_arm_classifier_hybrid,
    select_plugins_from_probabilities,
    train_classifier_router,
)
from skill_lora_bench.inference import InferenceRequest, MockInferenceTransport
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
            description="Inspect failing GitHub CI checks and pull request status.",
            body="Use github_pr_checks and github_pr_merge. " + ("detail " * 60),
            plugin="ops-github",
            relative_path="ops-github/github-ci-triage/SKILL.md",
            content_sha256="a" * 64,
            tags=("github", "ci", "pr"),
        ),
        SkillDoc(
            name="vercel-deploy-triage",
            description="Inspect Vercel deployment build logs and preview deployments.",
            body="Use vercel_deployment_build_logs to diagnose build errors. " + ("detail " * 60),
            plugin="ops-vercel",
            relative_path="ops-vercel/vercel-deploy-triage/SKILL.md",
            content_sha256="b" * 64,
            tags=("vercel", "deploy", "build"),
        ),
        SkillDoc(
            name="postgres-query-triage",
            description="Inspect Postgres slow queries, locks, and table bloat.",
            body="Use postgres_slow_queries to analyze database latency. " + ("detail " * 60),
            plugin="ops-postgres",
            relative_path="ops-postgres/postgres-query-triage/SKILL.md",
            content_sha256="c" * 64,
            tags=("postgres", "sql", "database"),
        ),
        SkillDoc(
            name="aws-cloudwatch-triage",
            description="Inspect AWS CloudWatch alarms, Lambda logs, and ECS health.",
            body="Use aws_cloudwatch_alarms to investigate AWS incidents. " + ("detail " * 60),
            plugin="ops-aws",
            relative_path="ops-aws/aws-cloudwatch-triage/SKILL.md",
            content_sha256="d" * 64,
            tags=("aws", "cloudwatch", "lambda"),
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
            "description": "Read Vercel deployment build logs.",
        },
        {
            "name": "vercel_redeploy_preview",
            "plugin": "ops-vercel",
            "tier": "write",
            "description": "Trigger a Vercel preview redeploy.",
        },
        {
            "name": "postgres_slow_queries",
            "plugin": "ops-postgres",
            "tier": "read",
            "description": "List slow Postgres SQL queries.",
        },
        {
            "name": "postgres_terminate_backend",
            "plugin": "ops-postgres",
            "tier": "write",
            "description": "Terminate a stuck Postgres backend.",
        },
        {
            "name": "aws_cloudwatch_alarms",
            "plugin": "ops-aws",
            "tier": "read",
            "description": "List active AWS CloudWatch alarms.",
        },
    ]


def _synthetic_train_cases() -> list[EvalCase]:
    raw: list[tuple[str, str, tuple[str, ...], tuple[str, ...], str, str]] = [
        # Single-plugin: ops-github
        (
            "tr-gh-1",
            "Check failing GitHub CI checks on pull request #42",
            ("github-ci-triage",),
            ("github_pr_checks",),
            "ops-github",
            "read",
        ),
        (
            "tr-gh-2",
            "Inspect GitHub Actions workflow failure logs for PR #88",
            ("github-ci-triage",),
            ("github_pr_checks",),
            "ops-github",
            "read",
        ),
        (
            "tr-gh-3",
            "Merge verified GitHub pull request #105 after CI passes",
            ("github-ci-triage",),
            ("github_pr_merge",),
            "ops-github",
            "write",
        ),
        (
            "tr-gh-4",
            "Review GitHub PR status checks and branch protection errors",
            ("github-ci-triage",),
            ("github_pr_checks",),
            "ops-github",
            "read",
        ),
        # Single-plugin: ops-vercel
        (
            "tr-vc-1",
            "Inspect Vercel deployment build logs for preview failure",
            ("vercel-deploy-triage",),
            ("vercel_deployment_build_logs",),
            "ops-vercel",
            "read",
        ),
        (
            "tr-vc-2",
            "Diagnose broken Next.js bundle in Vercel production deploy",
            ("vercel-deploy-triage",),
            ("vercel_deployment_build_logs",),
            "ops-vercel",
            "read",
        ),
        (
            "tr-vc-3",
            "Redeploy Vercel preview environment after env var fix",
            ("vercel-deploy-triage",),
            ("vercel_redeploy_preview",),
            "ops-vercel",
            "write",
        ),
        (
            "tr-vc-4",
            "Check Vercel build output and edge function errors",
            ("vercel-deploy-triage",),
            ("vercel_deployment_build_logs",),
            "ops-vercel",
            "read",
        ),
        # Single-plugin: ops-postgres
        (
            "tr-pg-1",
            "Find slow Postgres SQL queries causing high database CPU",
            ("postgres-query-triage",),
            ("postgres_slow_queries",),
            "ops-postgres",
            "read",
        ),
        (
            "tr-pg-2",
            "Inspect Postgres lock contention and pg_stat_activity",
            ("postgres-query-triage",),
            ("postgres_slow_queries",),
            "ops-postgres",
            "read",
        ),
        (
            "tr-pg-3",
            "Analyze Postgres query latency and missing index scans",
            ("postgres-query-triage",),
            ("postgres_slow_queries",),
            "ops-postgres",
            "read",
        ),
        (
            "tr-pg-4",
            "Terminate idle Postgres transaction blocking table vacuum",
            ("postgres-query-triage",),
            ("postgres_terminate_backend",),
            "ops-postgres",
            "write",
        ),
        # Single-plugin: ops-aws
        (
            "tr-aws-1",
            "List active AWS CloudWatch alarms for Lambda timeouts",
            ("aws-cloudwatch-triage",),
            ("aws_cloudwatch_alarms",),
            "ops-aws",
            "read",
        ),
        (
            "tr-aws-2",
            "Check AWS ECS service health and CloudWatch error metrics",
            ("aws-cloudwatch-triage",),
            ("aws_cloudwatch_alarms",),
            "ops-aws",
            "read",
        ),
        (
            "tr-aws-3",
            "Investigate AWS CloudWatch alarm spike on API Gateway",
            ("aws-cloudwatch-triage",),
            ("aws_cloudwatch_alarms",),
            "ops-aws",
            "read",
        ),
        (
            "tr-aws-4",
            "Review AWS Lambda CloudWatch logs for 502 errors",
            ("aws-cloudwatch-triage",),
            ("aws_cloudwatch_alarms",),
            "ops-aws",
            "read",
        ),
        # Multi-plugin composite cases
        (
            "tr-comp-1",
            "Check failing GitHub PR CI checks and inspect Vercel preview build logs",
            ("github-ci-triage", "vercel-deploy-triage"),
            ("github_pr_checks", "vercel_deployment_build_logs"),
            "ops-github,ops-vercel",
            "read",
        ),
        (
            "tr-comp-2",
            "Verify GitHub pull request checks then redeploy Vercel preview",
            ("github-ci-triage", "vercel-deploy-triage"),
            ("github_pr_checks", "vercel_redeploy_preview"),
            "ops-github,ops-vercel",
            "write",
        ),
        (
            "tr-comp-3",
            "Correlate AWS CloudWatch latency alarms with Postgres slow SQL queries",
            ("aws-cloudwatch-triage", "postgres-query-triage"),
            ("aws_cloudwatch_alarms", "postgres_slow_queries"),
            "ops-aws,ops-postgres",
            "read",
        ),
        (
            "tr-comp-4",
            "Investigate Vercel deploy errors and Postgres database slow queries",
            ("vercel-deploy-triage", "postgres-query-triage"),
            ("vercel_deployment_build_logs", "postgres_slow_queries"),
            "ops-vercel,ops-postgres",
            "read",
        ),
        (
            "tr-comp-5",
            "Triage GitHub PR failure, Vercel build logs, and AWS CloudWatch alarms",
            ("github-ci-triage", "vercel-deploy-triage", "aws-cloudwatch-triage"),
            ("github_pr_checks", "vercel_deployment_build_logs", "aws_cloudwatch_alarms"),
            "ops-github,ops-vercel,ops-aws",
            "read",
        ),
    ]
    return [
        EvalCase(
            case_id=cid,
            prompt=prompt,
            expected_skills=skills,
            expected_tools=tools,
            checks=tools,
            metadata={
                "plugins": plugins,
                "tier": tier,
                "category": "composite" if "," in plugins else "single",
            },
        )
        for cid, prompt, skills, tools, plugins, tier in raw
    ]


def _synthetic_val_cases() -> list[EvalCase]:
    return [
        EvalCase(
            case_id="val-gh-1",
            prompt="Inspect GitHub CI status checks on pull request #200",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_checks",),
            checks=("github_pr_checks",),
            metadata={"plugins": "ops-github", "tier": "read", "category": "single"},
        ),
        EvalCase(
            case_id="val-vc-1",
            prompt="Read Vercel deployment build logs for failed preview",
            expected_skills=("vercel-deploy-triage",),
            expected_tools=("vercel_deployment_build_logs",),
            checks=("vercel_deployment_build_logs",),
            metadata={"plugins": "ops-vercel", "tier": "read", "category": "single"},
        ),
        EvalCase(
            case_id="val-pg-1",
            prompt="Analyze slow Postgres SQL queries and database locks",
            expected_skills=("postgres-query-triage",),
            expected_tools=("postgres_slow_queries",),
            checks=("postgres_slow_queries",),
            metadata={"plugins": "ops-postgres", "tier": "read", "category": "single"},
        ),
        EvalCase(
            case_id="val-aws-1",
            prompt="Check AWS CloudWatch alarms for Lambda errors",
            expected_skills=("aws-cloudwatch-triage",),
            expected_tools=("aws_cloudwatch_alarms",),
            checks=("aws_cloudwatch_alarms",),
            metadata={"plugins": "ops-aws", "tier": "read", "category": "single"},
        ),
        EvalCase(
            case_id="val-comp-gh-vc",
            prompt="Check GitHub PR CI checks and Vercel deployment build logs together",
            expected_skills=("github-ci-triage", "vercel-deploy-triage"),
            expected_tools=("github_pr_checks", "vercel_deployment_build_logs"),
            checks=("github_pr_checks", "vercel_deployment_build_logs"),
            metadata={"plugins": "ops-github,ops-vercel", "tier": "read", "category": "composite"},
        ),
        EvalCase(
            case_id="val-comp-aws-pg",
            prompt="Investigate AWS CloudWatch alarm caused by slow Postgres database queries",
            expected_skills=("aws-cloudwatch-triage", "postgres-query-triage"),
            expected_tools=("aws_cloudwatch_alarms", "postgres_slow_queries"),
            checks=("aws_cloudwatch_alarms", "postgres_slow_queries"),
            metadata={"plugins": "ops-aws,ops-postgres", "tier": "read", "category": "composite"},
        ),
        EvalCase(
            case_id="val-comp-write",
            prompt="Merge GitHub pull request #42 after verifying checks",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_merge",),
            checks=("github_pr_merge",),
            metadata={"plugins": "ops-github", "tier": "write", "category": "single"},
        ),
    ]


def test_build_classifier_training_samples_roundtrip() -> None:
    cases = _synthetic_val_cases()
    samples = build_classifier_training_samples(cases)
    assert len(samples) == len(cases)
    comp = next(s for s in samples if s.case_id == "val-comp-gh-vc")
    assert comp.expected_plugins == ("ops-github", "ops-vercel")
    assert comp.is_composite is True
    assert comp.required_tier == "read"
    assert ClassifierTrainingSample.from_dict(comp.to_dict()) == comp


def test_select_plugins_safety_floor_and_max_cap() -> None:
    probs = {
        "ops-github": 0.12,
        "ops-vercel": 0.08,
        "ops-postgres": 0.04,
    }
    selected, used_floor = select_plugins_from_probabilities(
        probs,
        threshold=0.5,
        min_plugins=1,
        max_plugins=2,
    )
    assert selected == ("ops-github",)
    assert used_floor is True

    high_probs = {
        "ops-github": 0.91,
        "ops-vercel": 0.85,
        "ops-postgres": 0.72,
        "ops-aws": 0.65,
    }
    capped, used_floor_high = select_plugins_from_probabilities(
        high_probs,
        threshold=0.5,
        min_plugins=1,
        max_plugins=2,
    )
    assert capped == ("ops-github", "ops-vercel")
    assert used_floor_high is False


def test_calibrate_threshold_targets_composite_recall() -> None:
    val_samples = [
        ClassifierTrainingSample(
            case_id="s1",
            query="github",
            expected_plugins=("ops-github",),
            is_composite=False,
        ),
        ClassifierTrainingSample(
            case_id="c1",
            query="github + vercel",
            expected_plugins=("ops-github", "ops-vercel"),
            is_composite=True,
        ),
    ]
    # Secondary plugin in composite task has prob 0.34; default 0.5 would miss it.
    val_probs = [
        {"ops-github": 0.90, "ops-vercel": 0.10, "ops-aws": 0.05},
        {"ops-github": 0.88, "ops-vercel": 0.34, "ops-aws": 0.08},
    ]
    cal = calibrate_threshold(
        val_probs,
        val_samples,
        target_recall=0.95,
        min_plugins=1,
        max_plugins=3,
    )
    assert cal.threshold <= 0.34
    assert cal.val_composite_recall == 1.0
    assert cal.val_micro_recall == 1.0
    assert cal.val_micro_precision == 1.0
    assert CalibrationResult.from_dict(cal.to_dict()) == cal


def test_linear_classifier_training_composite_recall_latency_and_save_load(
    tmp_path: Path,
) -> None:
    train_cases = _synthetic_train_cases()
    val_cases = _synthetic_val_cases()
    config = ClassifierRouterConfig(
        backend="linear",
        min_plugins=1,
        max_plugins=3,
        target_recall=0.95,
        seed=11,
    )

    artifact_dir_a = tmp_path / "clf_a"
    artifact_dir_b = tmp_path / "clf_b"
    clf_a, meta_a = train_classifier_router(
        train_cases,
        val_cases=val_cases,
        config=config,
        output_dir=artifact_dir_a,
    )
    _clf_b, meta_b = train_classifier_router(
        train_cases,
        val_cases=val_cases,
        config=config,
        output_dir=artifact_dir_b,
    )

    assert meta_a is not None
    assert meta_b is not None
    assert meta_a.artifact_sha256 == meta_b.artifact_sha256
    assert meta_a.router_id == meta_b.router_id
    assert meta_a.router_id.startswith("clf-linear-")
    assert meta_a.labels == ("ops-aws", "ops-github", "ops-postgres", "ops-vercel")
    assert meta_a.calibration.val_composite_recall >= 0.95
    assert meta_a.calibration.val_micro_recall >= 0.95

    # Verify required saved artifact files and meta roundtrip.
    for fname in (
        "classifier_config.json",
        "label_map.json",
        "calibration.json",
        "linear_weights.json",
        "classifier_meta.json",
    ):
        assert (artifact_dir_a / fname).is_file()
    loaded_meta = ClassifierRouterMeta.from_dict(
        json.loads((artifact_dir_a / "classifier_meta.json").read_text(encoding="utf-8"))
    )
    assert loaded_meta == meta_a

    # Reload from disk and verify exact roundtrip predictions and sub-10ms latency.
    reloaded_clf = MultiLabelPluginClassifier.load(artifact_dir_a)
    assert reloaded_clf.labels == clf_a.labels
    assert reloaded_clf.calibrated_threshold == clf_a.calibrated_threshold

    router = ClassifierRouterClient.from_dir(
        artifact_dir_a,
        skills=_sample_skills(),
        tool_schemas=_sample_tool_schemas(),
    )

    # Check direct string query routing, keyword query routing, and RouteRequest routing.
    resp_str = router.route(
        "Check failing GitHub PR CI checks and Vercel deployment build logs",
        include_write=False,
    )
    assert isinstance(resp_str, ClassifierRouteResponse)
    assert isinstance(resp_str, RouteResponse)
    assert resp_str.provider == "clf-linear"
    assert set(resp_str.selected_plugins) >= {"ops-github", "ops-vercel"}
    assert resp_str.activated_experts == resp_str.selected_plugins
    assert resp_str.router_latency_ms == resp_str.latency_ms
    assert 0.0 <= resp_str.router_latency_ms < 10.0
    assert set(resp_str.probabilities.keys()) == set(clf_a.labels)
    assert all(0.0 <= p <= 1.0 for p in resp_str.probabilities.values())
    # Read-only gate: no write/privileged/hook tools leaked.
    assert "github_pr_checks" in resp_str.activated_tools
    assert "vercel_deployment_build_logs" in resp_str.activated_tools
    assert "github_pr_merge" not in resp_str.activated_tools
    assert "github_org_admin_delete" not in resp_str.activated_tools
    assert "litemcp_hook_audit" not in resp_str.activated_tools

    # Verify save/load probabilities match pre-save classifier within serialization rounding.
    probs_orig = clf_a.predict_probabilities(
        "Check failing GitHub PR CI checks and Vercel deployment build logs"
    )
    for label in clf_a.labels:
        assert abs(probs_orig[label] - resp_str.probabilities[label]) < 1e-6

    # Verify keyword `query=` and `RouteRequest` forms both work and stay < 10 ms.
    resp_kw = router.route(query="Analyze slow Postgres SQL queries and AWS CloudWatch alarms")
    assert set(resp_kw.selected_plugins) >= {"ops-postgres", "ops-aws"}
    assert resp_kw.router_latency_ms < 10.0

    resp_req = router.route(
        RouteRequest(
            query="Merge GitHub pull request #42 after verifying checks",
            top_k_experts=3,
            top_k_tools=10,
            include_write=True,
            include_privileged=False,
        )
    )
    assert "ops-github" in resp_req.selected_plugins
    assert "github_pr_merge" in resp_req.activated_tools
    assert "github_org_admin_delete" not in resp_req.activated_tools
    assert resp_req.router_latency_ms < 10.0


def test_run_arm_classifier_hybrid_end_to_end_and_policy_gating(tmp_path: Path) -> None:
    skills = _sample_skills()
    schemas = _sample_tool_schemas()
    train_cases = _synthetic_train_cases()
    eval_cases = _synthetic_val_cases()

    clf, _ = train_classifier_router(
        train_cases,
        val_cases=eval_cases,
        config=ClassifierRouterConfig(
            backend="linear",
            min_plugins=1,
            max_plugins=3,
            target_recall=0.95,
            seed=11,
        ),
    )
    router = ClassifierRouterClient(clf, skills=skills, tool_schemas=schemas)

    skill_adapter_id = "skill-lora-998877665544"
    seen_models: list[str] = []
    seen_prompts: dict[str, str] = {}

    def exec_handler(req: InferenceRequest) -> str:
        seen_models.append(req.model)
        seen_prompts[req.user_prompt] = req.system_prompt
        parts: list[str] = []
        if "Merge" in req.user_prompt:
            parts.append("github_pr_merge")
        elif "GitHub" in req.user_prompt:
            parts.append("github_pr_checks")
        if "Vercel" in req.user_prompt:
            parts.append("vercel_deployment_build_logs")
        if "Postgres" in req.user_prompt:
            parts.append("postgres_slow_queries")
        if "AWS" in req.user_prompt:
            parts.append("aws_cloudwatch_alarms")
        return "Run " + " and ".join(parts)

    exec_client = MockInferenceTransport(handler=exec_handler)

    m1 = BenchmarkManifest(
        run_id="clf-cmp",
        arm="full-prompt",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="f" * 64,
    )
    m_clf = BenchmarkManifest(
        run_id="clf-cmp",
        arm="orch-lora-hybrid",
        model=ModelRef(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            revision=VALID_SHA,
            adapter_id=skill_adapter_id,
        ),
        seeds=(11,),
        corpus_hash="f" * 64,
        top_k_experts=3,
        top_k_tools=8,
    )

    arm1_traces = run_arm1(m1, skills, eval_cases, exec_client, tool_schemas=schemas)
    out_dir = tmp_path / "clf_hybrid"
    clf_traces = run_arm_classifier_hybrid(
        m_clf,
        skills,
        eval_cases,
        router,
        exec_client,
        tool_schemas=schemas,
        output_dir=out_dir,
    )

    assert len(clf_traces) == len(eval_cases)
    assert all(trace.arm == "clf-lora-hybrid" for trace in clf_traces)
    assert all(trace.model_id == skill_adapter_id for trace in clf_traces)
    assert all(trace.passed for trace in clf_traces)
    assert seen_models[-len(eval_cases) :] == [skill_adapter_id] * len(eval_cases)

    # Zero policy violation, sub-10ms router latency, high composite recall.
    composite_recalls: list[float] = []
    for case, trace in zip(eval_cases, clf_traces, strict=True):
        assert trace.routing is not None
        assert trace.routing.policy_violation is False
        assert 0.0 <= trace.routing.router_latency_ms < 10.0
        if case.metadata.get("category") == "composite":
            composite_recalls.append(trace.routing.routing_recall)
    assert composite_recalls
    assert min(composite_recalls) >= 0.95

    # Read-only composite prompt includes both read schemas and excludes write/privileged/hook.
    comp_prompt = seen_prompts[
        "Check GitHub PR CI checks and Vercel deployment build logs together"
    ]
    assert "github_pr_checks" in comp_prompt
    assert "vercel_deployment_build_logs" in comp_prompt
    assert "github_pr_merge" not in comp_prompt
    assert "github_org_admin_delete" not in comp_prompt
    assert "litemcp_hook_audit" not in comp_prompt

    # Write prompt includes write schema but still blocks privileged.
    write_prompt = seen_prompts["Merge GitHub pull request #42 after verifying checks"]
    assert "github_pr_merge" in write_prompt
    assert "github_org_admin_delete" not in write_prompt

    # Token reduction vs Arm 1 full-prompt.
    for t1, t_clf in zip(arm1_traces, clf_traces, strict=True):
        assert t_clf.input_tokens < t1.input_tokens

    written = json.loads((out_dir / "traces.json").read_text(encoding="utf-8"))
    assert len(written) == len(eval_cases)
    assert all(item["arm"] == "clf-lora-hybrid" for item in written)


def test_run_arm_classifier_hybrid_requires_adapter_id() -> None:
    clf, _ = train_classifier_router(_synthetic_train_cases())
    router = ClassifierRouterClient(clf)
    manifest = BenchmarkManifest(
        run_id="missing-adapter",
        arm="orch-lora-hybrid",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="c" * 64,
    )
    with pytest.raises(SchemaValidationError, match="adapter_id"):
        run_arm_classifier_hybrid(manifest, (), (), router, MockInferenceTransport())


def test_config_validation_and_encoder_backend_missing_gpu_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(SchemaValidationError, match="min_plugins"):
        ClassifierRouterConfig(min_plugins=4, max_plugins=2).validate()

    with pytest.raises(SchemaValidationError, match="target_recall"):
        ClassifierRouterConfig(target_recall=1.5).validate()

    with pytest.raises(ValueError, match="40-character lowercase hex commit SHA"):
        ClassifierRouterConfig(
            backend="encoder",
            encoder_model_id="BAAI/bge-small-en-v1.5",
            encoder_revision="main",
        ).validate()

    real_import = importlib.import_module

    def _missing_gpu(name: str, package: str | None = None) -> object:
        if name in {"torch", "transformers"}:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_gpu)
    with pytest.raises(RuntimeError, match="uv sync --extra gpu"):
        train_classifier_router(
            _synthetic_train_cases()[:4],
            config=ClassifierRouterConfig(
                backend="encoder",
                encoder_model_id="BAAI/bge-small-en-v1.5",
            ),
        )
