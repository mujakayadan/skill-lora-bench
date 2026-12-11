"""Arm 1 (full-prompt) benchmark runner and shared evaluation helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from skill_lora_bench.inference import InferenceRequest, InferenceTransport
from skill_lora_bench.models import (
    ArmName,
    BenchmarkManifest,
    EvalCase,
    RunTrace,
    SkillDoc,
    to_json,
)
from skill_lora_bench.security import validate_model_ref


def evaluate_response(case: EvalCase, response_text: str) -> bool:
    """Deterministically check whether ``response_text`` satisfies ``case`` criteria."""
    normalized = response_text.lower()
    if case.checks:
        return all(check.lower() in normalized for check in case.checks)
    if case.reference_answer.strip():
        return case.reference_answer.strip().lower() in normalized
    return bool(response_text.strip())


def format_system_prompt(
    skills: Sequence[SkillDoc],
    tool_schemas: Sequence[dict[str, object]] = (),
    *,
    header: str = "Follow the active skills and tool schemas below.",
) -> str:
    """Render deterministic system prompt text for skills and tool schemas."""
    sorted_skills = sorted(
        skills,
        key=lambda skill: (skill.plugin, skill.name, skill.relative_path),
    )
    sections: list[str] = [header]

    if sorted_skills:
        skill_blocks: list[str] = []
        for skill in sorted_skills:
            body_text = skill.body.strip()
            block = (
                f"## Skill: {skill.name} (plugin: {skill.plugin})\nDescription: {skill.description}"
            )
            if body_text:
                block = f"{block}\n{body_text}"
            skill_blocks.append(block)
        sections.append("# Skills\n" + "\n\n".join(skill_blocks))

    if tool_schemas:
        sections.append("# Tool Schemas\n" + to_json(list(tool_schemas), indent=2))

    return "\n\n".join(sections)


def sha256_text(text: str) -> str:
    """Return lowercase SHA-256 hex digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_traces(traces: Sequence[RunTrace], output_dir: Path) -> Path:
    """Write normalized deterministic JSON traces to ``output_dir/traces.json``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    traces_path = output_dir / "traces.json"
    traces_path.write_text(to_json(list(traces), indent=2) + "\n", encoding="utf-8")
    return traces_path


def run_arm1(
    manifest: BenchmarkManifest,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    client: InferenceTransport,
    tool_schemas: Sequence[dict[str, object]] = (),
    output_dir: Path | None = None,
) -> list[RunTrace]:
    """Execute Arm 1 (``full-prompt``) across all manifest seeds and eval cases."""
    validate_model_ref(manifest.model)

    system_prompt = format_system_prompt(skills, tool_schemas)
    system_prompt_sha256 = sha256_text(system_prompt)
    arm: ArmName = "full-prompt"

    traces: list[RunTrace] = []
    for seed in manifest.seeds:
        for case in cases:
            request = InferenceRequest(
                model=manifest.model.model_id,
                system_prompt=system_prompt,
                user_prompt=case.prompt,
                seed=seed,
                temperature=manifest.temperature,
                max_tokens=manifest.max_tokens,
            )
            response = client.complete(request)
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

    if output_dir is not None:
        write_traces(traces, output_dir)

    return traces
