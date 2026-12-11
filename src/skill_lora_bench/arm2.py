"""Arm 2 (moe-prompt) benchmark runner, schema gating, and routing precision/recall/F1 metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from skill_lora_bench.arm1 import evaluate_response, format_system_prompt, sha256_text, write_traces
from skill_lora_bench.inference import InferenceRequest, InferenceTransport
from skill_lora_bench.models import (
    ArmName,
    BenchmarkManifest,
    EvalCase,
    RoutingMetrics,
    RunTrace,
    SkillDoc,
)
from skill_lora_bench.router_client import RouteRequest, RouteResponse, RouterTransport
from skill_lora_bench.security import validate_model_ref


def _normalize_selected_skill_targets(
    selected_experts: Sequence[str],
    expected_skills: Sequence[str],
    plugin_by_skill: Mapping[str, str] | None,
) -> set[tuple[str, str]]:
    if not plugin_by_skill:
        return {("skill", name) for name in selected_experts}

    known_skills = set(plugin_by_skill)
    targets: set[tuple[str, str]] = set()
    for expert in selected_experts:
        if expert in known_skills:
            targets.add(("skill", expert))
            continue
        matched_expected = [
            skill
            for skill in expected_skills
            if (plugin := plugin_by_skill.get(skill))
            and (expert == plugin or expert.startswith(f"{plugin}-"))
        ]
        if matched_expected:
            for skill in matched_expected:
                targets.add(("skill", skill))
        else:
            targets.add(("skill", expert))
    return targets


def compute_routing_metrics(
    selected_experts: Sequence[str],
    selected_tools: Sequence[str],
    expected_skills: Sequence[str],
    expected_tools: Sequence[str],
    latency_ms: float,
    *,
    plugin_by_skill: Mapping[str, str] | None = None,
    policy_violation: bool = False,
) -> RoutingMetrics:
    """Compute exact precision, recall, and F1 over expected vs. selected skills/tools."""
    expected_targets = {("skill", name) for name in expected_skills} | {
        ("tool", name) for name in expected_tools
    }
    selected_targets = _normalize_selected_skill_targets(
        selected_experts, expected_skills, plugin_by_skill
    ) | {("tool", name) for name in selected_tools}

    if not expected_targets and not selected_targets:
        precision = 1.0
        recall = 1.0
        f1 = 1.0
    elif not expected_targets or not selected_targets:
        precision = 0.0
        recall = 0.0
        f1 = 0.0
    else:
        true_positives = len(expected_targets & selected_targets)
        precision = true_positives / len(selected_targets)
        recall = true_positives / len(expected_targets)
        f1 = (
            (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        )

    return RoutingMetrics(
        selected_experts=tuple(selected_experts),
        selected_tools=tuple(selected_tools),
        routing_precision=precision,
        routing_recall=recall,
        routing_f1=f1,
        router_latency_ms=latency_ms,
        policy_violation=policy_violation,
    )


def has_policy_violation(
    case: EvalCase,
    selected_schemas: Sequence[Mapping[str, object]],
) -> bool:
    """Return True if a read-tier case was exposed to write or privileged tool schemas."""
    if case.metadata.get("tier", "").lower() != "read":
        return False
    return any(
        str(schema.get("tier", "read")).lower() in {"write", "privileged"}
        for schema in selected_schemas
    )


def _is_deterministic_hook_skill(skill: SkillDoc) -> bool:
    name = skill.name.lower()
    plugin = skill.plugin.lower()
    rel = skill.relative_path.lower()
    tags = {tag.lower() for tag in skill.tags}
    return (
        "litemcp-hook" in name
        or "litemcp_hook" in name
        or "litemcp hooks" in name
        or plugin in {"litemcp-hooks", "litemcp_hooks"}
        or "litemcp-hook" in rel
        or "litemcp-hooks" in tags
        or "deterministic-hooks" in tags
    )


def _strip_litemcp_hooks_lines(skill: SkillDoc) -> SkillDoc:
    if "litemcp hooks" not in skill.body.lower():
        return skill
    kept_lines = [line for line in skill.body.splitlines() if "litemcp hooks" not in line.lower()]
    return replace(skill, body="\n".join(kept_lines).strip())


def _schema_tool_name(schema: Mapping[str, object]) -> str | None:
    direct = schema.get("name")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    fn = schema.get("function")
    if isinstance(fn, Mapping):
        nested = fn.get("name")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return None


def _is_hook_tool_name(name: str | None) -> bool:
    if name is None:
        return False
    lowered = name.lower()
    return lowered.startswith(("litemcp_hook", "litemcp-hook", "hooks_"))


def _skill_matches_activated_experts(skill: SkillDoc, activated_experts: set[str]) -> bool:
    if skill.name in activated_experts or skill.plugin in activated_experts:
        return True
    plugin_prefix = f"{skill.plugin}-"
    return any(expert.startswith(plugin_prefix) for expert in activated_experts)


def _schema_matches_activated_experts(
    schema: Mapping[str, object],
    activated_experts: set[str],
    *,
    include_write: bool,
) -> bool:
    plugin = schema.get("plugin")
    if not isinstance(plugin, str) or not plugin.strip():
        return False
    plugin_name = plugin.strip()
    expert_match = plugin_name in activated_experts or any(
        expert.startswith(f"{plugin_name}-") for expert in activated_experts
    )
    if not expert_match:
        return False
    tier = str(schema.get("tier", "read")).lower()
    if tier == "privileged":
        return False
    return include_write or tier != "write"


def _select_skills_and_schemas(
    route_response: RouteResponse,
    skills: Sequence[SkillDoc],
    tool_schemas: Sequence[dict[str, object]],
    *,
    include_write: bool = False,
    top_k_tools: int | None = None,
) -> tuple[list[SkillDoc], list[dict[str, object]]]:
    activated_expert_set = set(route_response.activated_experts)
    activated_tool_set = set(route_response.activated_tools)

    selected_skills = [
        _strip_litemcp_hooks_lines(skill)
        for skill in skills
        if _skill_matches_activated_experts(skill, activated_expert_set)
        and not _is_deterministic_hook_skill(skill)
    ]

    candidate_schemas: Sequence[dict[str, object]]
    if route_response.tool_schemas:
        candidate_schemas = route_response.tool_schemas
    elif activated_tool_set:
        candidate_schemas = [
            schema for schema in tool_schemas if _schema_tool_name(schema) in activated_tool_set
        ]
    elif tool_schemas and activated_expert_set:
        candidate_schemas = [
            schema
            for schema in tool_schemas
            if _schema_matches_activated_experts(
                schema, activated_expert_set, include_write=include_write
            )
        ]
    else:
        candidate_schemas = ()

    selected_schemas = [
        schema for schema in candidate_schemas if not _is_hook_tool_name(_schema_tool_name(schema))
    ]
    if top_k_tools is not None and top_k_tools >= 0:
        selected_schemas = selected_schemas[:top_k_tools]
    return selected_skills, selected_schemas


def selected_tool_names(
    route_response: RouteResponse,
    selected_schemas: Sequence[Mapping[str, object]],
) -> tuple[str, ...]:
    """Return explicit router tool activations or fallback names from selected schemas."""
    if route_response.activated_tools:
        return route_response.activated_tools
    names: list[str] = []
    for schema in selected_schemas:
        name = _schema_tool_name(schema)
        if name is not None:
            names.append(name)
    return tuple(names)


def run_arm2(
    manifest: BenchmarkManifest,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    router: RouterTransport,
    client: InferenceTransport,
    tool_schemas: Sequence[dict[str, object]] = (),
    output_dir: Path | None = None,
) -> list[RunTrace]:
    """Execute Arm 2 (``moe-prompt``) with router gating and prompt reduction."""
    validate_model_ref(manifest.model)
    arm: ArmName = "moe-prompt"
    plugin_by_skill = {skill.name: skill.plugin for skill in skills}

    traces: list[RunTrace] = []
    for seed in manifest.seeds:
        for case in cases:
            include_write = case.metadata.get("tier", "").lower() == "write"
            route_request = RouteRequest(
                query=case.prompt,
                top_k_experts=manifest.top_k_experts,
                top_k_tools=manifest.top_k_tools,
                threshold=manifest.router_threshold,
                include_write=include_write,
            )
            route_response = router.route(route_request)

            selected_skills, selected_schemas = _select_skills_and_schemas(
                route_response,
                skills,
                tool_schemas,
                include_write=include_write,
                top_k_tools=manifest.top_k_tools,
            )
            system_prompt = format_system_prompt(
                selected_skills,
                selected_schemas,
                header="Follow the routed active skills and tool schemas below.",
            )
            system_prompt_sha256 = sha256_text(system_prompt)

            inference_request = InferenceRequest(
                model=manifest.model.model_id,
                system_prompt=system_prompt,
                user_prompt=case.prompt,
                seed=seed,
                temperature=manifest.temperature,
                max_tokens=manifest.max_tokens,
            )
            response = client.complete(inference_request)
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
