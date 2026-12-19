"""Arm 5 (orch-lora-hybrid) benchmark runner with Orchestration LM routing and LoRA execution."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path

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
)
from skill_lora_bench.orch_router import filter_schemas_by_tier
from skill_lora_bench.router_client import RouteRequest, RouterTransport
from skill_lora_bench.security import validate_model_ref


def run_arm5(
    manifest: BenchmarkManifest,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    router: RouterTransport,
    client: InferenceTransport,
    *,
    baked_skills: Collection[str] | None = None,
    tool_schemas: Sequence[dict[str, object]] = (),
    include_tool_schemas: bool = True,
    arm_name: ArmName = "orch-lora-hybrid",
    output_dir: Path | None = None,
) -> list[RunTrace]:
    """Execute Arm 5 (``orch-lora-hybrid``): Orchestration LM router + distilled LoRA adapter."""
    validate_model_ref(manifest.model)
    adapter_id = manifest.model.adapter_id
    if adapter_id is None or not adapter_id.strip():
        raise SchemaValidationError(
            "model.adapter_id",
            f"must be set to a distilled LoRA adapter identifier for {arm_name}",
        )

    baked_set = set(baked_skills) if baked_skills is not None else None
    plugin_by_skill = {skill.name: skill.plugin for skill in skills}
    traces: list[RunTrace] = []

    for seed in manifest.seeds:
        for case in cases:
            tier = case.metadata.get("tier", "read").strip().lower()
            include_write = tier in {"write", "privileged"}
            include_privileged = tier == "privileged"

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

            prompt_schemas = selected_schemas if include_tool_schemas else ()
            system_prompt = format_system_prompt(
                unbaked_skills,
                prompt_schemas,
                header=(
                    "Follow baked adapter habits and the active tool schemas below "
                    "(routed by Orchestration LM for hybrid Skill LoRA execution)."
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
                policy_violation=has_policy_violation(case, prompt_schemas),
            )
            traces.append(
                RunTrace(
                    run_id=manifest.run_id,
                    arm=arm_name,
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
