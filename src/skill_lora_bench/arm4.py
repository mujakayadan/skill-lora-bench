"""Arm 4 (moe-lora-rl) multi-turn RL orchestration runner."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path

from skill_lora_bench.arm1 import format_system_prompt, sha256_text, write_traces
from skill_lora_bench.arm2 import (
    _select_skills_and_schemas,
    compute_routing_metrics,
    has_policy_violation,
    selected_tool_names,
)
from skill_lora_bench.inference import InferenceTransport
from skill_lora_bench.models import (
    ArmName,
    BenchmarkManifest,
    EvalCase,
    RunTrace,
    SchemaValidationError,
    SkillDoc,
)
from skill_lora_bench.rollout import MultiTurnRolloutEnv, WorkerExecutor
from skill_lora_bench.router_client import RouteRequest, RouterTransport
from skill_lora_bench.security import validate_model_ref


def run_arm4(
    manifest: BenchmarkManifest,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    router: RouterTransport,
    client: InferenceTransport,
    *,
    baked_skills: Collection[str] | None = None,
    tool_schemas: Sequence[dict[str, object]] = (),
    include_tool_schemas: bool = True,
    max_turns: int = 3,
    max_worker_summary_chars: int = 240,
    worker_executor: WorkerExecutor | None = None,
    output_dir: Path | None = None,
) -> list[RunTrace]:
    """Execute Arm 4 (``moe-lora-rl``) over multi-turn rollouts with exploration tracking."""
    validate_model_ref(manifest.model)
    adapter_id = manifest.model.adapter_id
    if adapter_id is None or not adapter_id.strip():
        raise SchemaValidationError(
            "model.adapter_id",
            "must be set to a Stage-2 RL LoRA adapter identifier for Arm 4 (moe-lora-rl)",
        )

    arm: ArmName = "moe-lora-rl"
    baked_set = set(baked_skills) if baked_skills is not None else None
    plugin_by_skill = {skill.name: skill.plugin for skill in skills}
    env = MultiTurnRolloutEnv(
        router=router,
        client=client,
        max_turns=max_turns,
        max_worker_summary_chars=max_worker_summary_chars,
        worker_executor=worker_executor,
    )
    traces: list[RunTrace] = []

    for seed in manifest.seeds:
        for case in cases:
            include_write = case.metadata.get("tier", "").lower() == "write"
            route_response = router.route(
                RouteRequest(
                    query=case.prompt,
                    top_k_experts=manifest.top_k_experts,
                    top_k_tools=manifest.top_k_tools,
                    threshold=manifest.router_threshold,
                    include_write=include_write,
                )
            )
            selected_skills, selected_schemas = _select_skills_and_schemas(
                route_response,
                skills,
                tool_schemas,
                include_write=include_write,
                top_k_tools=manifest.top_k_tools,
            )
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
                    "Orchestrate non-redundant tool branches using compact worker summaries "
                    "and baked RL LoRA habits."
                ),
            )
            system_prompt_sha256 = sha256_text(system_prompt)
            routing_metrics = compute_routing_metrics(
                selected_experts=route_response.activated_experts,
                selected_tools=selected_tool_names(route_response, selected_schemas),
                expected_skills=case.expected_skills,
                expected_tools=case.expected_tools,
                latency_ms=route_response.latency_ms,
                plugin_by_skill=plugin_by_skill,
                policy_violation=has_policy_violation(case, prompt_schemas),
            )
            trajectory = env.run_episode(
                case=case,
                seed=seed,
                model_id=adapter_id,
                system_prompt=system_prompt,
                routing_metrics=routing_metrics,
                route_response=route_response,
                temperature=manifest.temperature,
                max_tokens=manifest.max_tokens,
                skills=selected_skills,
            )
            traces.append(
                RunTrace(
                    run_id=manifest.run_id,
                    arm=arm,
                    seed=seed,
                    case_id=case.case_id,
                    model_id=adapter_id,
                    revision=manifest.model.revision,
                    input_tokens=trajectory.total_input_tokens,
                    output_tokens=trajectory.total_output_tokens,
                    ttft_ms=trajectory.total_ttft_ms,
                    total_latency_ms=trajectory.total_latency_ms,
                    response_text=trajectory.final_answer,
                    passed=trajectory.passed,
                    routing=trajectory.routing,
                    system_prompt_sha256=system_prompt_sha256,
                    exploration_diversity=trajectory.exploration_diversity,
                )
            )

    if output_dir is not None:
        write_traces(traces, output_dir)

    return traces
