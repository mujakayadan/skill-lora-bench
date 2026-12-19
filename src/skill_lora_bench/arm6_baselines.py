"""Strong v3 harness baselines: ``dense-rag``, ``moe-lora-sft-routed``, and ``full-prompt-cached``."""

from __future__ import annotations

import statistics
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from skill_lora_bench.arm1 import evaluate_response, format_system_prompt, sha256_text, write_traces
from skill_lora_bench.arm2 import (
    _select_skills_and_schemas,
    compute_routing_metrics,
    has_policy_violation,
    selected_tool_names,
)
from skill_lora_bench.inference import InferenceRequest, InferenceTransport
from skill_lora_bench.models import (
    ArmName,
    BenchmarkManifest,
    EvalCase,
    RunTrace,
    SchemaValidationError,
    SkillDoc,
    to_json,
)
from skill_lora_bench.orch_router import filter_schemas_by_tier
from skill_lora_bench.rag_dense import (
    DEFAULT_EMBEDDING_MODEL,
    DenseToolRetriever,
    RetrieverBackend,
)
from skill_lora_bench.router_client import RouteRequest, RouterTransport
from skill_lora_bench.security import validate_model_ref

BaselineArmName = Literal["dense-rag", "moe-lora-sft-routed", "full-prompt-cached"]
DEFAULT_WARMUP_PROMPT = "Acknowledge the active skills and tool schemas."


def _case_tier_flags(case: EvalCase) -> tuple[bool, bool]:
    tier = case.metadata.get("tier", "read").strip().lower()
    include_write = tier in {"write", "privileged"}
    include_privileged = tier == "privileged"
    return include_write, include_privileged


def run_arm_dense_rag(
    manifest: BenchmarkManifest,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    client: InferenceTransport,
    *,
    tool_schemas: Sequence[dict[str, object]] = (),
    retriever: DenseToolRetriever | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    reranker_model: str | None = None,
    backend: RetrieverBackend = "auto",
    output_dir: Path | None = None,
) -> list[RunTrace]:
    """Execute ``dense-rag``: base model + ``DenseToolRetriever`` top-k schemas + tier gate."""
    validate_model_ref(manifest.model)
    arm = cast(ArmName, "dense-rag")

    active_retriever = (
        retriever
        if retriever is not None
        else DenseToolRetriever(
            skills=skills,
            tool_schemas=tool_schemas,
            embedding_model=embedding_model,
            reranker_model=reranker_model,
            backend=backend,
        )
    )
    traces: list[RunTrace] = []

    for seed in manifest.seeds:
        for case in cases:
            include_write, include_privileged = _case_tier_flags(case)
            retrieval = active_retriever.retrieve(
                case.prompt,
                top_k_skills=manifest.top_k_experts,
                top_k_tools=manifest.top_k_tools,
                include_write=include_write,
                include_privileged=include_privileged,
                apply_tier_gate=True,
            )
            selected_skills = active_retriever.get_skills(retrieval.selected_skills)
            candidate_schemas = active_retriever.get_schemas(retrieval.selected_tools)
            selected_schemas = filter_schemas_by_tier(
                candidate_schemas,
                include_write=include_write,
                include_privileged=include_privileged,
            )[: manifest.top_k_tools]

            system_prompt = format_system_prompt(
                selected_skills,
                selected_schemas,
                header="Follow the dense-retrieved skills and tier-gated tool schemas below.",
            )
            system_prompt_sha256 = sha256_text(system_prompt)
            response = client.complete(
                InferenceRequest(
                    model=manifest.model.model_id,
                    system_prompt=system_prompt,
                    user_prompt=case.prompt,
                    seed=seed,
                    temperature=manifest.temperature,
                    max_tokens=manifest.max_tokens,
                )
            )
            routing_metrics = active_retriever.compute_routing_metrics(
                case,
                retrieval,
                selected_schemas=selected_schemas,
            )
            traces.append(
                RunTrace(
                    run_id=manifest.run_id,
                    arm=arm,
                    seed=seed,
                    case_id=case.case_id,
                    model_id=manifest.model.model_id,
                    revision=manifest.model.revision,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    ttft_ms=response.ttft_ms,
                    total_latency_ms=response.total_latency_ms,
                    response_text=response.text,
                    passed=evaluate_response(case, response.text),
                    routing=routing_metrics,
                    system_prompt_sha256=system_prompt_sha256,
                )
            )

    if output_dir is not None:
        write_traces(traces, output_dir)

    return traces


def run_arm_routed_sft(
    manifest: BenchmarkManifest,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    router: RouterTransport,
    client: InferenceTransport,
    *,
    baked_skills: Collection[str] | None = None,
    tool_schemas: Sequence[dict[str, object]] = (),
    output_dir: Path | None = None,
) -> list[RunTrace]:
    """Execute ``moe-lora-sft-routed``: SFT LoRA with routed tool schemas + deterministic tier gate.

    Mirrors the exact routed schema visibility and tier gating of ``moe-lora-rl`` / ``arm5``
    so Stage-1 SFT and Stage-2 GRPO are compared without the promptless SFT confound.
    """
    validate_model_ref(manifest.model)
    adapter_id = manifest.model.adapter_id
    if adapter_id is None or not adapter_id.strip():
        raise SchemaValidationError(
            "model.adapter_id",
            "must be set to a distilled SFT LoRA adapter identifier for moe-lora-sft-routed",
        )

    arm = cast(ArmName, "moe-lora-sft-routed")
    baked_set = set(baked_skills) if baked_skills is not None else None
    plugin_by_skill = {skill.name: skill.plugin for skill in skills}
    traces: list[RunTrace] = []

    for seed in manifest.seeds:
        for case in cases:
            include_write, include_privileged = _case_tier_flags(case)
            route_response = router.route(
                RouteRequest(
                    query=case.prompt,
                    top_k_experts=manifest.top_k_experts,
                    top_k_tools=manifest.top_k_tools,
                    threshold=manifest.router_threshold,
                    include_write=include_write,
                    include_privileged=include_privileged,
                )
            )
            selected_skills, candidate_schemas = _select_skills_and_schemas(
                route_response,
                skills,
                tool_schemas,
                include_write=include_write,
                top_k_tools=manifest.top_k_tools,
            )
            selected_schemas = filter_schemas_by_tier(
                candidate_schemas,
                include_write=include_write,
                include_privileged=include_privileged,
            )[: manifest.top_k_tools]

            if baked_set is None:
                unbaked_skills: list[SkillDoc] = []
            else:
                unbaked_skills = [
                    skill
                    for skill in selected_skills
                    if skill.name not in baked_set and skill.plugin not in baked_set
                ]

            system_prompt = format_system_prompt(
                unbaked_skills,
                selected_schemas,
                header=(
                    "Follow baked SFT adapter habits and the routed, tier-gated tool schemas below."
                ),
            )
            system_prompt_sha256 = sha256_text(system_prompt)
            response = client.complete(
                InferenceRequest(
                    model=adapter_id,
                    system_prompt=system_prompt,
                    user_prompt=case.prompt,
                    seed=seed,
                    temperature=manifest.temperature,
                    max_tokens=manifest.max_tokens,
                )
            )
            routing_metrics = compute_routing_metrics(
                selected_experts=route_response.activated_experts,
                selected_tools=selected_tool_names(route_response, selected_schemas),
                expected_skills=case.expected_skills,
                expected_tools=case.expected_tools,
                latency_ms=route_response.latency_ms,
                plugin_by_skill=plugin_by_skill,
                policy_violation=has_policy_violation(case, selected_schemas),
            )
            traces.append(
                RunTrace(
                    run_id=manifest.run_id,
                    arm=arm,
                    seed=seed,
                    case_id=case.case_id,
                    model_id=adapter_id,
                    revision=manifest.model.revision,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    ttft_ms=response.ttft_ms,
                    total_latency_ms=response.total_latency_ms,
                    response_text=response.text,
                    passed=evaluate_response(case, response.text),
                    routing=routing_metrics,
                    system_prompt_sha256=system_prompt_sha256,
                )
            )

    if output_dir is not None:
        write_traces(traces, output_dir)

    return traces


@dataclass(frozen=True)
class PrefixCacheTelemetry:
    """Cold warmup vs. warm evaluation telemetry for ``full-prompt-cached``."""

    prefix_cache_warmed: bool
    warmup_requests: int
    system_prompt_sha256: str
    cold_warmup_ttft_ms_values: tuple[float, ...]
    cold_warmup_ttft_ms_mean: float
    warm_eval_ttft_ms_mean: float
    ttft_reduction_pct: float
    cold_warmup_input_tokens_total: int
    cold_warmup_output_tokens_total: int
    warm_eval_input_tokens_total: int
    warm_eval_output_tokens_total: int
    warm_eval_input_tokens_mean: float
    warm_eval_output_tokens_mean: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "prefix_cache_warmed": self.prefix_cache_warmed,
            "warmup_requests": self.warmup_requests,
            "system_prompt_sha256": self.system_prompt_sha256,
            "cold_warmup_ttft_ms_values": list(self.cold_warmup_ttft_ms_values),
            "cold_warmup_ttft_ms_mean": self.cold_warmup_ttft_ms_mean,
            "warm_eval_ttft_ms_mean": self.warm_eval_ttft_ms_mean,
            "ttft_reduction_pct": self.ttft_reduction_pct,
            "cold_warmup_input_tokens_total": self.cold_warmup_input_tokens_total,
            "cold_warmup_output_tokens_total": self.cold_warmup_output_tokens_total,
            "warm_eval_input_tokens_total": self.warm_eval_input_tokens_total,
            "warm_eval_output_tokens_total": self.warm_eval_output_tokens_total,
            "warm_eval_input_tokens_mean": self.warm_eval_input_tokens_mean,
            "warm_eval_output_tokens_mean": self.warm_eval_output_tokens_mean,
        }


@dataclass(frozen=True)
class CachedFullPromptResult:
    """Timed evaluation traces and prefix-cache warmup telemetry for ``full-prompt-cached``."""

    traces: list[RunTrace]
    telemetry: PrefixCacheTelemetry

    @property
    def prefix_cache_warmed(self) -> bool:
        """Return whether the shared prefix cache warmup pass completed."""
        return self.telemetry.prefix_cache_warmed

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "traces": [trace.to_dict() for trace in self.traces],
            "telemetry": self.telemetry.to_dict(),
        }


def run_arm_full_prompt_cached(
    manifest: BenchmarkManifest,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    client: InferenceTransport,
    *,
    tool_schemas: Sequence[dict[str, object]] = (),
    warmup_requests: int = 2,
    warmup_prompt: str = DEFAULT_WARMUP_PROMPT,
    warmup_max_tokens: int = 16,
    output_dir: Path | None = None,
) -> CachedFullPromptResult:
    """Execute ``full-prompt-cached`` with a dedicated APC prefix warmup pass before timed eval."""
    validate_model_ref(manifest.model)
    if warmup_requests < 0:
        raise SchemaValidationError("warmup_requests", "must be >= 0")
    if warmup_max_tokens <= 0:
        raise SchemaValidationError("warmup_max_tokens", "must be > 0")

    system_prompt = format_system_prompt(skills, tool_schemas)
    system_prompt_sha256 = sha256_text(system_prompt)
    arm = cast(ArmName, "full-prompt-cached")

    warmup_seed = manifest.seeds[0] if manifest.seeds else 0
    cold_ttfts: list[float] = []
    cold_input_tokens = 0
    cold_output_tokens = 0

    for _ in range(warmup_requests):
        warmup_response = client.complete(
            InferenceRequest(
                model=manifest.model.model_id,
                system_prompt=system_prompt,
                user_prompt=warmup_prompt,
                seed=warmup_seed,
                temperature=manifest.temperature,
                max_tokens=warmup_max_tokens,
            )
        )
        cold_ttfts.append(warmup_response.ttft_ms)
        cold_input_tokens += warmup_response.input_tokens
        cold_output_tokens += warmup_response.output_tokens

    prefix_cache_warmed = warmup_requests > 0

    traces: list[RunTrace] = []
    for seed in manifest.seeds:
        for case in cases:
            response = client.complete(
                InferenceRequest(
                    model=manifest.model.model_id,
                    system_prompt=system_prompt,
                    user_prompt=case.prompt,
                    seed=seed,
                    temperature=manifest.temperature,
                    max_tokens=manifest.max_tokens,
                )
            )
            traces.append(
                RunTrace(
                    run_id=manifest.run_id,
                    arm=arm,
                    seed=seed,
                    case_id=case.case_id,
                    model_id=manifest.model.model_id,
                    revision=manifest.model.revision,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    ttft_ms=response.ttft_ms,
                    total_latency_ms=response.total_latency_ms,
                    response_text=response.text,
                    passed=evaluate_response(case, response.text),
                    routing=None,
                    system_prompt_sha256=system_prompt_sha256,
                )
            )

    cold_ttft_mean = round(statistics.mean(cold_ttfts), 3) if cold_ttfts else 0.0
    warm_ttft_mean = round(statistics.mean(trace.ttft_ms for trace in traces), 3) if traces else 0.0
    ttft_reduction_pct = (
        round(((cold_ttft_mean - warm_ttft_mean) / cold_ttft_mean) * 100.0, 3)
        if cold_ttft_mean > 0.0 and traces
        else 0.0
    )
    warm_input_total = sum(trace.input_tokens for trace in traces)
    warm_output_total = sum(trace.output_tokens for trace in traces)
    warm_input_mean = round(warm_input_total / len(traces), 3) if traces else 0.0
    warm_output_mean = round(warm_output_total / len(traces), 3) if traces else 0.0

    telemetry = PrefixCacheTelemetry(
        prefix_cache_warmed=prefix_cache_warmed,
        warmup_requests=warmup_requests,
        system_prompt_sha256=system_prompt_sha256,
        cold_warmup_ttft_ms_values=tuple(cold_ttfts),
        cold_warmup_ttft_ms_mean=cold_ttft_mean,
        warm_eval_ttft_ms_mean=warm_ttft_mean,
        ttft_reduction_pct=ttft_reduction_pct,
        cold_warmup_input_tokens_total=cold_input_tokens,
        cold_warmup_output_tokens_total=cold_output_tokens,
        warm_eval_input_tokens_total=warm_input_total,
        warm_eval_output_tokens_total=warm_output_total,
        warm_eval_input_tokens_mean=warm_input_mean,
        warm_eval_output_tokens_mean=warm_output_mean,
    )

    if output_dir is not None:
        write_traces(traces, output_dir)
        telemetry_path = output_dir / "prefix_cache_telemetry.json"
        telemetry_path.write_text(to_json(telemetry.to_dict(), indent=2) + "\n", encoding="utf-8")

    return CachedFullPromptResult(traces=traces, telemetry=telemetry)
