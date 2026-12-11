"""Unit tests for Okapi BM25 challenger arm (rag-bm25) and policy-violation detection."""

from __future__ import annotations

from pathlib import Path

from skill_lora_bench.inference import InferenceRequest, MockInferenceTransport
from skill_lora_bench.metrics import aggregate_runs
from skill_lora_bench.models import BenchmarkManifest, EvalCase, ModelRef, SkillDoc
from skill_lora_bench.rag_bm25 import BM25Index, run_rag_bm25

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def test_bm25_index_ranks_relevant_documents_first() -> None:
    idx = BM25Index(
        [
            ("ops-github", "Inspect pull requests, CI workflows, and failed logs."),
            ("ops-vercel", "Diagnose Vercel preview deployment build logs."),
            ("ops-aws", "Review AWS ECS service alarms and CloudWatch metrics."),
        ]
    )
    results = idx.search("failed CI pull request workflow", top_k=2)
    assert results
    assert results[0][0] == "ops-github"
    assert idx.search("", top_k=2) == []
    assert BM25Index(()).search("anything", top_k=2) == []


def test_run_rag_bm25_retrieves_skills_flags_write_policy_leak_and_aggregates(
    tmp_path: Path,
) -> None:
    skills = [
        SkillDoc(
            name="github-ci-triage",
            description="Inspect GitHub pull request CI checks read-only.",
            body="Use github_pr_checks for read-only inspection.",
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
        ),
        SkillDoc(
            name="vercel-deploy-triage",
            description="Inspect Vercel deployment logs.",
            body="Use vercel_deployment_build_logs.",
            plugin="ops-vercel",
            relative_path="ops-vercel/SKILL.md",
            content_sha256="b" * 64,
        ),
    ]
    tool_schemas: list[dict[str, object]] = [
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
            "description": "Merge pull request into target branch after checks.",
        },
    ]
    cases = [
        EvalCase(
            case_id="c-read",
            prompt="Inspect GitHub pull request CI checks",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_checks",),
            checks=("github_pr_checks",),
            metadata={"plugin": "ops-github", "tier": "read"},
        )
    ]
    manifest = BenchmarkManifest(
        run_id="bm25-run",
        arm="rag-bm25",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="c" * 64,
        top_k_experts=1,
        top_k_tools=2,
    )

    def handler(req: InferenceRequest) -> str:
        return f"Called github_pr_checks under {req.model}"

    out_dir = tmp_path / "bm25"
    traces = run_rag_bm25(
        manifest,
        skills,
        cases,
        MockInferenceTransport(handler=handler),
        tool_schemas=tool_schemas,
        output_dir=out_dir,
    )
    assert len(traces) == 1
    assert traces[0].arm == "rag-bm25"
    assert traces[0].passed is True
    assert traces[0].routing is not None
    assert traces[0].routing.policy_violation is True
    assert (out_dir / "traces.json").is_file()

    summary = aggregate_runs(traces)
    assert summary.arms["rag-bm25"].policy_violation_rate == 1.0
