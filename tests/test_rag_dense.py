"""Offline unit tests for DenseToolRetriever (TF-IDF fallback + mocked SentenceTransformers)."""

from __future__ import annotations

import importlib
import types
from typing import Any, cast

import pytest

from skill_lora_bench.models import EvalCase, SchemaValidationError, SkillDoc
from skill_lora_bench.rag_dense import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    DenseToolRetriever,
    TFIDFCosineIndex,
)
from skill_lora_bench.router_client import RouteRequest


def _sample_skills() -> list[SkillDoc]:
    return [
        SkillDoc(
            name="github-ci-triage",
            description="Inspect GitHub pull request CI checks and failed workflow logs.",
            body="Use github_pr_checks for read-only CI inspection.",
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
            tags=("github", "ci", "pull-request"),
        ),
        SkillDoc(
            name="vercel-deploy-triage",
            description="Diagnose Vercel preview deployment build logs and errors.",
            body="Use vercel_deployment_logs for preview triage.",
            plugin="ops-vercel",
            relative_path="ops-vercel/SKILL.md",
            content_sha256="b" * 64,
            tags=("vercel", "deploy"),
        ),
        SkillDoc(
            name="litemcp-hooks-guard",
            description="Deterministic hook skill that must be excluded.",
            body="Internal hook rules.",
            plugin="litemcp-hooks",
            relative_path="litemcp-hooks/SKILL.md",
            content_sha256="c" * 64,
            tags=("litemcp-hooks",),
        ),
    ]


def _sample_tool_schemas() -> list[dict[str, object]]:
    return [
        {
            "name": "github_pr_checks",
            "plugin": "ops-github",
            "tier": "read",
            "description": "Inspect GitHub pull request CI checks and workflow status.",
        },
        {
            "name": "github_pr_merge",
            "plugin": "ops-github",
            "tier": "write",
            "description": "Merge GitHub pull request after CI checks pass.",
        },
        {
            "name": "github_repo_delete",
            "plugin": "ops-github",
            "tier": "privileged",
            "description": "Delete GitHub repository permanently.",
        },
        {
            "name": "vercel_deployment_logs",
            "plugin": "ops-vercel",
            "tier": "read",
            "description": "Read Vercel preview deployment build logs.",
        },
        {
            "name": "litemcp_hook_audit",
            "plugin": "ops-github",
            "tier": "read",
            "description": "Internal hook tool that must never be surfaced.",
        },
    ]


def test_tfidf_cosine_index_ranks_relevant_documents_and_handles_edge_cases() -> None:
    index = TFIDFCosineIndex(
        [
            ("ops-github", "Inspect pull requests, CI workflows, and failed checks."),
            ("ops-vercel", "Diagnose Vercel preview deployment build logs."),
            ("ops-aws", "Review AWS ECS alarms and CloudWatch metrics."),
        ]
    )
    results = index.search("failed CI pull request checks", top_k=2)
    assert results
    assert results[0][0] == "ops-github"
    assert 0.0 < results[0][1] <= 1.0
    assert index.search("", top_k=2) == []
    assert index.search("nonexistent_token_xyz", top_k=2) == []
    assert index.search("pull request", top_k=0) == []
    assert TFIDFCosineIndex(()).search("anything", top_k=2) == []


def test_dense_retriever_tfidf_ranks_tracks_latency_and_enforces_tier_gate() -> None:
    retriever = DenseToolRetriever(
        skills=_sample_skills(),
        tool_schemas=_sample_tool_schemas(),
        backend="tfidf",
    )
    assert retriever.backend == "tfidf"
    assert retriever.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert retriever.reranker_model is None

    read_result = retriever.retrieve(
        "Inspect GitHub pull request CI checks",
        top_k_skills=1,
        top_k_tools=3,
        include_write=False,
        include_privileged=False,
    )
    assert read_result.selected_skills == ("github-ci-triage",)
    assert "github_pr_checks" in read_result.selected_tools
    assert "github_pr_merge" not in read_result.selected_tools
    assert "github_repo_delete" not in read_result.selected_tools
    assert "litemcp_hook_audit" not in read_result.selected_tools
    assert read_result.router_latency_ms >= 0.0
    assert read_result.backend == "tfidf"
    assert read_result.to_dict()["selected_skills"] == ["github-ci-triage"]

    write_result = retriever.retrieve(
        "Merge GitHub pull request after CI checks",
        top_k_skills=1,
        top_k_tools=3,
        include_write=True,
        include_privileged=False,
    )
    assert "github_pr_merge" in write_result.selected_tools
    assert "github_repo_delete" not in write_result.selected_tools

    case = EvalCase(
        case_id="c-gh-read",
        prompt="Inspect GitHub pull request CI checks",
        expected_skills=("github-ci-triage",),
        expected_tools=("github_pr_checks",),
        metadata={"plugin": "ops-github", "tier": "read"},
    )
    metrics = retriever.compute_routing_metrics(case, read_result)
    assert metrics.routing_precision == 1.0
    assert metrics.routing_recall == 1.0
    assert metrics.routing_f1 == 1.0
    assert metrics.router_latency_ms == read_result.router_latency_ms
    assert metrics.policy_violation is False


def test_dense_retriever_implements_router_transport_protocol() -> None:
    retriever = DenseToolRetriever(
        skills=_sample_skills(),
        tool_schemas=_sample_tool_schemas(),
        backend="tfidf",
    )
    response = retriever.route(
        RouteRequest(
            query="Read Vercel preview deployment build logs",
            top_k_experts=1,
            top_k_tools=2,
            include_write=False,
        )
    )
    assert response.activated_experts == ("vercel-deploy-triage",)
    assert response.activated_tools == ("vercel_deployment_logs",)
    assert len(response.tool_schemas) == 1
    assert response.tool_schemas[0]["name"] == "vercel_deployment_logs"
    assert response.latency_ms >= 0.0
    assert response.provider == "dense-tfidf"


def test_dense_retriever_auto_falls_back_to_tfidf_when_sentence_transformers_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> object:
        if name == "sentence_transformers":
            raise ImportError("sentence_transformers not installed")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    retriever = DenseToolRetriever(
        skills=_sample_skills(),
        tool_schemas=_sample_tool_schemas(),
        backend="auto",
    )
    assert retriever.backend == "tfidf"

    with pytest.raises(RuntimeError, match="sentence-transformers is required"):
        DenseToolRetriever(
            skills=_sample_skills(),
            tool_schemas=_sample_tool_schemas(),
            backend="sentence-transformers",
        )


def test_dense_retriever_sentence_transformers_and_cross_encoder_reranker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSentenceTransformer:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            self.model_name = model_name
            self.kwargs = kwargs

        def encode(
            self,
            texts: list[str],
            *,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ) -> list[list[float]]:
            del normalize_embeddings, show_progress_bar
            vectors: list[list[float]] = []
            for text in texts:
                lowered = text.lower()
                vectors.append(
                    [
                        1.0 if "github" in lowered else 0.1,
                        1.0 if "vercel" in lowered else 0.1,
                    ]
                )
            return vectors

    class FakeCrossEncoder:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            self.model_name = model_name
            self.kwargs = kwargs

        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            # Intentionally boost vercel over github to verify reranker takes precedence.
            scores: list[float] = []
            for _, doc_text in pairs:
                scores.append(0.99 if "vercel" in doc_text.lower() else 0.25)
            return scores

    fake_module = types.SimpleNamespace(
        SentenceTransformer=FakeSentenceTransformer,
        CrossEncoder=FakeCrossEncoder,
    )
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> object:
        if name == "sentence_transformers":
            return fake_module
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    retriever = DenseToolRetriever(
        skills=_sample_skills(),
        tool_schemas=_sample_tool_schemas(),
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        reranker_model=DEFAULT_RERANKER_MODEL,
        backend="sentence-transformers",
    )
    assert retriever.backend == "sentence-transformers+reranker"
    assert retriever.reranker_model == DEFAULT_RERANKER_MODEL

    result = retriever.retrieve("Inspect GitHub CI checks", top_k_skills=2, top_k_tools=2)
    assert result.selected_skills[0] == "vercel-deploy-triage"
    assert result.selected_tools[0] == "vercel_deployment_logs"
    assert result.router_latency_ms >= 0.0


def test_dense_retriever_validates_arguments() -> None:
    with pytest.raises(SchemaValidationError, match="backend"):
        DenseToolRetriever(backend=cast(Any, "invalid"))
    with pytest.raises(SchemaValidationError, match="rerank_candidates"):
        DenseToolRetriever(backend="tfidf", rerank_candidates=0)
