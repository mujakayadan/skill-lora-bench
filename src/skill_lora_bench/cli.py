"""Command-line interface for prepare, distill, run, and report workflows."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from skill_lora_bench.arm1 import run_arm1, write_traces
from skill_lora_bench.arm2 import run_arm2
from skill_lora_bench.arm3 import run_arm3
from skill_lora_bench.arm4 import run_arm4
from skill_lora_bench.arm5 import run_arm5
from skill_lora_bench.corpus import compute_corpus_hash, load_eval_suite, load_skill_corpus
from skill_lora_bench.distill import DistillConfig, distill_skill_adapter
from skill_lora_bench.inference import (
    InferenceRequest,
    InferenceTransport,
    MockInferenceTransport,
    OpenAIInferenceClient,
)
from skill_lora_bench.metrics import aggregate_runs
from skill_lora_bench.models import (
    VALID_ARMS,
    ArmName,
    BenchmarkManifest,
    EvalCase,
    ModelRef,
    RunTrace,
    SchemaValidationError,
    SkillDoc,
    to_json,
)
from skill_lora_bench.orch_router import (
    OrchRouterClient,
    OrchRouterTrainConfig,
    build_router_training_samples,
    train_orch_router,
)
from skill_lora_bench.rag_bm25 import run_rag_bm25
from skill_lora_bench.report import render_markdown_report, write_report_artifacts
from skill_lora_bench.rl_train import RLTrainConfig, train_rl_orchestrator
from skill_lora_bench.router_client import (
    MockExpert,
    MockRouterClient,
    RouterClient,
    RouterTransport,
)
from skill_lora_bench.security import validate_model_ref
from skill_lora_bench.trajectories import generate_teacher_trajectories

_LOGGER = logging.getLogger("skill_lora_bench")

DEFAULT_MODEL_ID = "local/mock-model"
DEFAULT_REVISION = "local-dev"


def _parse_seeds(raw: str) -> tuple[int, ...]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise SchemaValidationError("seeds", "must provide at least one integer seed")
    seeds: list[int] = []
    for part in parts:
        try:
            seeds.append(int(part))
        except ValueError as exc:
            raise SchemaValidationError("seeds", f"invalid seed integer: {part!r}") from exc
    return tuple(seeds)


_ARM_SHORTHANDS: dict[str, ArmName] = {
    "1": "full-prompt",
    "1b": "rag-bm25",
    "2": "moe-prompt",
    "3": "moe-lora-sft",
    "3b": "moe-lora-hybrid",
    "4": "moe-lora-rl",
    "5": "orch-lora-hybrid",
}


def _parse_arms(raw: str) -> tuple[ArmName, ...]:
    parts = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not parts:
        raise SchemaValidationError(
            "arms",
            "must select at least one arm (1, 1b, 2, 3, 3b, 4, 5 or ArmName)",
        )
    arms: list[ArmName] = []
    valid_set = set(VALID_ARMS)
    for part in parts:
        resolved: ArmName | None = _ARM_SHORTHANDS.get(part)
        if resolved is None and part in valid_set:
            resolved = part  # type: ignore[assignment]
        if resolved is None:
            raise SchemaValidationError(
                "arms",
                f"unsupported arm {part!r}; expected one of 1, 1b, 2, 3, 3b, 4, 5 or {', '.join(VALID_ARMS)}",
            )
        if resolved not in arms:
            arms.append(resolved)
    return tuple(arms)


def _load_tool_schemas(raw_path: str | None) -> tuple[dict[str, object], ...]:
    if not raw_path:
        return ()
    path = Path(raw_path)
    if not path.is_file():
        raise SchemaValidationError("tool_schemas", f"tool schemas file not found: {path}")
    try:
        decoded: object = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaValidationError("tool_schemas", f"invalid JSON: {exc.msg}") from exc
    if isinstance(decoded, dict):
        decoded = decoded.get("tools")
    if not isinstance(decoded, list) or not all(isinstance(item, dict) for item in decoded):
        raise SchemaValidationError(
            "tool_schemas",
            'expected a JSON list of tool schema objects or {"tools": [...]}',
        )
    return tuple(decoded)


def _build_mock_router_from_skills(
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
) -> MockRouterClient:
    tools_by_skill: dict[str, set[str]] = defaultdict(set)
    for case in cases:
        for skill_name in case.expected_skills:
            tools_by_skill[skill_name].update(case.expected_tools)

    experts: list[MockExpert] = []
    for skill in skills:
        skill_tools = tuple(sorted(tools_by_skill.get(skill.name, set())))
        schemas: tuple[dict[str, object], ...] = tuple(
            {"name": tool, "description": f"Tool {tool} for {skill.name}"} for tool in skill_tools
        )
        experts.append(
            MockExpert(
                skill_name=skill.name,
                description=f"{skill.description} {' '.join(skill.tags)}",
                tools=skill_tools,
                tool_schemas=schemas,
            )
        )
    return MockRouterClient(experts=experts)


def _build_mock_inference(cases: Sequence[EvalCase]) -> MockInferenceTransport:
    cases_by_prompt = {case.prompt: case for case in cases}

    def handler(req: InferenceRequest) -> str:
        matched = cases_by_prompt.get(req.user_prompt)
        if matched is not None and matched.checks:
            return f"[{req.model}] " + "; ".join(matched.checks)
        if matched is not None and matched.reference_answer.strip():
            return f"[{req.model}] {matched.reference_answer}"
        return f"[{req.model}] ok"

    return MockInferenceTransport(handler=handler)


def _build_mock_orch_router_inference(
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
) -> MockInferenceTransport:
    plugin_by_skill = {skill.name: skill.plugin for skill in skills}
    samples = build_router_training_samples(cases, plugin_by_skill=plugin_by_skill)
    targets_by_prompt = {sample.user_prompt: sample.target_json for sample in samples}

    def handler(req: InferenceRequest) -> str:
        return targets_by_prompt.get(req.user_prompt, '{"plugins": [], "tier": "read"}')

    return MockInferenceTransport(handler=handler)


def _build_inference_client(
    *,
    use_mock: bool,
    vllm_url: str,
    cases: Sequence[EvalCase],
    timeout_s: float = 60.0,
    stream: bool = False,
) -> InferenceTransport:
    if use_mock:
        return _build_mock_inference(cases)
    return OpenAIInferenceClient(base_url=vllm_url, timeout_s=timeout_s, stream=stream)


def _build_router_client(
    *,
    use_mock: bool,
    router_url: str,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    timeout_s: float = 5.0,
) -> RouterTransport:
    if use_mock:
        return _build_mock_router_from_skills(skills, cases)
    return RouterClient(base_url=router_url, timeout_s=timeout_s)


def _load_traces_from_path(path: Path) -> list[RunTrace]:
    trace_files: list[Path]
    if path.is_dir():
        direct = path / "traces.json"
        trace_files = (
            [direct]
            if direct.is_file()
            else sorted(item for item in path.rglob("traces.json") if item.is_file())
        )
    elif path.is_file():
        trace_files = [path]
    else:
        raise SchemaValidationError("traces", f"trace path not found: {path}")

    if not trace_files:
        raise SchemaValidationError("traces", f"no traces.json files found under {path}")

    traces: list[RunTrace] = []
    for trace_file in trace_files:
        try:
            decoded: object = json.loads(trace_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(str(trace_file), f"invalid JSON: {exc.msg}") from exc
        if not isinstance(decoded, list):
            raise SchemaValidationError(str(trace_file), "must be a JSON list of traces")
        for item in decoded:
            traces.append(RunTrace.from_dict(item))
    return traces


def _cmd_prepare(args: argparse.Namespace) -> int:
    skills = load_skill_corpus(Path(args.skills_dir))
    cases = load_eval_suite(Path(args.evals))
    corpus_hash = compute_corpus_hash(skills, cases)
    model = ModelRef(
        model_id=args.model_id,
        revision=args.revision,
        is_local=bool(args.is_local),
    )
    validate_model_ref(model)

    manifest = BenchmarkManifest(
        run_id=args.run_id,
        arm="full-prompt",
        model=model,
        seeds=_parse_seeds(args.seeds),
        corpus_hash=corpus_hash,
    )
    payload: dict[str, object] = {
        "manifest": manifest.to_dict(),
        "num_skills": len(skills),
        "num_cases": len(cases),
        "corpus_hash": corpus_hash,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(to_json(payload, indent=2) + "\n", encoding="utf-8")

    _LOGGER.info(
        "Prepared corpus skills=%d cases=%d corpus_hash=%s",
        len(skills),
        len(cases),
        corpus_hash,
    )
    if args.json:
        sys.stdout.write(to_json(payload, indent=2) + "\n")
    else:
        sys.stdout.write(
            f"Prepared manifest at {output_path.as_posix()} "
            f"({len(skills)} skills, {len(cases)} cases, sha256={corpus_hash[:12]})\n"
        )
    return 0


def _cmd_distill(args: argparse.Namespace) -> int:
    skills = load_skill_corpus(Path(args.skills_dir))
    cases = load_eval_suite(Path(args.evals))
    corpus_hash = compute_corpus_hash(skills, cases)
    model = ModelRef(
        model_id=args.model_id,
        revision=args.revision,
        is_local=bool(args.is_local),
    )
    validate_model_ref(model)

    output_dir = Path(args.output_dir)
    tool_schemas = _load_tool_schemas(getattr(args, "tool_schemas", None))
    explicit_dataset = getattr(args, "dataset", None)
    dataset_path = (
        Path(explicit_dataset) if explicit_dataset else (output_dir / "trajectories.jsonl")
    )
    seeds = _parse_seeds(args.seeds)

    dataset_summary: dict[str, object]
    if explicit_dataset:
        dataset_summary = {"source": dataset_path.as_posix()}
    else:
        manifest = BenchmarkManifest(
            run_id=args.run_id,
            arm="moe-lora-sft",
            model=model,
            seeds=seeds,
            corpus_hash=corpus_hash,
        )
        teacher = _build_inference_client(
            use_mock=bool(args.mock),
            vllm_url=args.vllm_url,
            cases=cases,
        )
        dataset = generate_teacher_trajectories(
            manifest,
            skills,
            cases,
            teacher,
            tool_schemas=tool_schemas,
            output_path=dataset_path,
        )
        dataset_summary = dataset.to_dict()

    config = DistillConfig(
        base_model=model,
        dataset_path=dataset_path,
        output_dir=output_dir / "adapters",
        corpus_hash=corpus_hash,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        seed=seeds[0],
        dry_run=bool(args.dry_run),
    )
    meta = distill_skill_adapter(config)

    payload: dict[str, object] = {
        "dataset": dataset_summary,
        "adapter": meta.to_dict(),
    }
    if args.json:
        sys.stdout.write(to_json(payload, indent=2) + "\n")
    else:
        sys.stdout.write(
            f"Distilled adapter {meta.adapter_id} (dry_run={meta.dry_run}, "
            f"samples={meta.num_samples}, sha256={meta.artifact_sha256[:12]})\n"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    skills = load_skill_corpus(Path(args.skills_dir))
    cases = load_eval_suite(Path(args.evals))
    tool_schemas = _load_tool_schemas(getattr(args, "tool_schemas", None))
    corpus_hash = compute_corpus_hash(skills, cases)
    seeds = _parse_seeds(args.seeds)
    selected_arms = _parse_arms(args.arms)

    base_model = ModelRef(
        model_id=args.model_id,
        revision=args.revision,
        is_local=bool(args.is_local),
        adapter_id=args.adapter_id,
    )
    validate_model_ref(base_model)

    client = _build_inference_client(
        use_mock=bool(args.mock),
        vllm_url=args.vllm_url,
        cases=cases,
        stream=bool(getattr(args, "stream_ttft", False)),
    )
    router = _build_router_client(
        use_mock=bool(args.mock_router or args.mock),
        router_url=args.router_url,
        skills=skills,
        cases=cases,
    )

    output_dir = Path(args.output_dir)
    all_traces: list[RunTrace] = []

    if "full-prompt" in selected_arms:
        manifest_arm1 = BenchmarkManifest(
            run_id=args.run_id,
            arm="full-prompt",
            model=ModelRef(
                model_id=base_model.model_id,
                revision=base_model.revision,
                is_local=base_model.is_local,
            ),
            seeds=seeds,
            corpus_hash=corpus_hash,
            top_k_experts=args.top_k_experts,
            top_k_tools=args.top_k_tools,
            router_threshold=args.threshold,
        )
        all_traces.extend(run_arm1(manifest_arm1, skills, cases, client, tool_schemas=tool_schemas))

    if "rag-bm25" in selected_arms:
        manifest_bm25 = BenchmarkManifest(
            run_id=args.run_id,
            arm="rag-bm25",
            model=ModelRef(
                model_id=base_model.model_id,
                revision=base_model.revision,
                is_local=base_model.is_local,
            ),
            seeds=seeds,
            corpus_hash=corpus_hash,
            top_k_experts=args.top_k_experts,
            top_k_tools=args.top_k_tools,
            router_threshold=args.threshold,
        )
        all_traces.extend(
            run_rag_bm25(manifest_bm25, skills, cases, client, tool_schemas=tool_schemas)
        )

    if "moe-prompt" in selected_arms:
        manifest_arm2 = BenchmarkManifest(
            run_id=args.run_id,
            arm="moe-prompt",
            model=ModelRef(
                model_id=base_model.model_id,
                revision=base_model.revision,
                is_local=base_model.is_local,
            ),
            seeds=seeds,
            corpus_hash=corpus_hash,
            top_k_experts=args.top_k_experts,
            top_k_tools=args.top_k_tools,
            router_threshold=args.threshold,
        )
        all_traces.extend(
            run_arm2(manifest_arm2, skills, cases, router, client, tool_schemas=tool_schemas)
        )

    if "moe-lora-sft" in selected_arms:
        manifest_arm3 = BenchmarkManifest(
            run_id=args.run_id,
            arm="moe-lora-sft",
            model=base_model,
            seeds=seeds,
            corpus_hash=corpus_hash,
            top_k_experts=args.top_k_experts,
            top_k_tools=args.top_k_tools,
            router_threshold=args.threshold,
        )
        all_traces.extend(
            run_arm3(
                manifest_arm3,
                skills,
                cases,
                router,
                client,
                tool_schemas=tool_schemas,
                include_tool_schemas=False,
                disable_tier_gate=bool(getattr(args, "disable_tier_gate", False)),
                arm_name="moe-lora-sft",
            )
        )

    if "moe-lora-hybrid" in selected_arms:
        manifest_arm3b = BenchmarkManifest(
            run_id=args.run_id,
            arm="moe-lora-hybrid",
            model=base_model,
            seeds=seeds,
            corpus_hash=corpus_hash,
            top_k_experts=args.top_k_experts,
            top_k_tools=args.top_k_tools,
            router_threshold=args.threshold,
        )
        all_traces.extend(
            run_arm3(
                manifest_arm3b,
                skills,
                cases,
                router,
                client,
                tool_schemas=tool_schemas,
                include_tool_schemas=True,
                disable_tier_gate=bool(getattr(args, "disable_tier_gate", False)),
                arm_name="moe-lora-hybrid",
            )
        )

    if "moe-lora-rl" in selected_arms:
        rl_adapter_id = args.rl_adapter_id or base_model.adapter_id
        manifest_arm4 = BenchmarkManifest(
            run_id=args.run_id,
            arm="moe-lora-rl",
            model=ModelRef(
                model_id=base_model.model_id,
                revision=base_model.revision,
                is_local=base_model.is_local,
                adapter_id=rl_adapter_id,
            ),
            seeds=seeds,
            corpus_hash=corpus_hash,
            top_k_experts=args.top_k_experts,
            top_k_tools=args.top_k_tools,
            router_threshold=args.threshold,
        )
        all_traces.extend(
            run_arm4(
                manifest_arm4,
                skills,
                cases,
                router,
                client,
                tool_schemas=tool_schemas,
                max_turns=args.max_turns,
                max_worker_summary_chars=args.max_worker_summary_chars,
            )
        )

    if "orch-lora-hybrid" in selected_arms:
        raw_router_adapter = getattr(args, "router_adapter_id", None)
        if raw_router_adapter is None or not str(raw_router_adapter).strip():
            if args.mock:
                router_adapter_id = "orch-router-mock"
            else:
                raise SchemaValidationError(
                    "router_adapter_id",
                    "must be set to a trained Orchestration LM router adapter ID for orch-lora-hybrid",
                )
        else:
            router_adapter_id = str(raw_router_adapter).strip()

        orch_inference = _build_mock_orch_router_inference(skills, cases) if args.mock else client
        orch_router = OrchRouterClient(
            inference_client=orch_inference,
            router_adapter_id=router_adapter_id,
            skills=skills,
            tool_schemas=tool_schemas,
            seed=seeds[0],
        )
        manifest_arm5 = BenchmarkManifest(
            run_id=args.run_id,
            arm="orch-lora-hybrid",
            model=base_model,
            seeds=seeds,
            corpus_hash=corpus_hash,
            top_k_experts=args.top_k_experts,
            top_k_tools=args.top_k_tools,
            router_threshold=args.threshold,
        )
        all_traces.extend(
            run_arm5(
                manifest_arm5,
                skills,
                cases,
                orch_router,
                client,
                tool_schemas=tool_schemas,
            )
        )

    write_traces(all_traces, output_dir)
    summary = aggregate_runs(all_traces, run_id=args.run_id, corpus_hash=corpus_hash)
    summary_path, report_path = write_report_artifacts(summary, output_dir)

    if args.json:
        sys.stdout.write(to_json(summary.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(
            f"Completed arms={list(selected_arms)} traces={len(all_traces)} -> "
            f"{summary_path.as_posix()}, {report_path.as_posix()}\n"
        )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    traces = _load_traces_from_path(Path(args.traces))
    summary = aggregate_runs(
        traces,
        run_id=args.run_id or traces[0].run_id,
        max_pass_rate_drop=args.max_pass_rate_drop,
    )
    summary_path, report_path = write_report_artifacts(summary, Path(args.output_dir))

    if args.json:
        sys.stdout.write(to_json(summary.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(render_markdown_report(summary))
        _LOGGER.info(
            "Wrote scorecard artifacts %s and %s",
            summary_path.as_posix(),
            report_path.as_posix(),
        )

    if args.fail_on_regression and summary.regressions:
        return 1
    return 0


def _cmd_rl_train(args: argparse.Namespace) -> int:
    skills = load_skill_corpus(Path(args.skills_dir))
    eval_path = Path(args.evals)
    cases = load_eval_suite(eval_path)
    corpus_hash = compute_corpus_hash(skills, cases)
    model = ModelRef(
        model_id=args.model_id,
        revision=args.revision,
        is_local=bool(args.is_local),
    )
    validate_model_ref(model)

    config = RLTrainConfig(
        base_model=model,
        sft_adapter_dir=Path(args.sft_adapter_dir),
        eval_path=eval_path,
        output_dir=Path(args.output_dir),
        corpus_hash=corpus_hash,
        group_size=args.group_size,
        max_turns=args.max_turns,
        max_completion_length=args.max_completion_length,
        use_shaped_reward=bool(args.use_shaped_reward),
        exploration_bonus_weight=args.exploration_bonus_weight,
        redundant_retry_penalty=args.redundant_retry_penalty,
        seal_replay_ratio=args.seal_replay_ratio,
        num_steps=args.num_steps,
        seed=args.seed,
        dry_run=bool(args.dry_run),
    )
    meta = train_rl_orchestrator(config)
    if args.json:
        sys.stdout.write(to_json(meta.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(
            f"Trained RL adapter {meta.adapter_id} (dry_run={meta.dry_run}, "
            f"sha256={meta.artifact_sha256[:12]})\n"
        )
    return 0


def _cmd_train_router(args: argparse.Namespace) -> int:
    skills = load_skill_corpus(Path(args.skills_dir))
    eval_path = Path(args.evals)
    cases = load_eval_suite(eval_path)
    corpus_hash = compute_corpus_hash(skills, cases)
    model = ModelRef(
        model_id=args.model_id,
        revision=args.revision,
        is_local=bool(args.is_local),
    )
    validate_model_ref(model)

    config = OrchRouterTrainConfig(
        base_model=model,
        eval_path=eval_path,
        output_dir=Path(args.output_dir),
        corpus_hash=corpus_hash,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        seed=args.seed,
        dry_run=bool(args.dry_run),
    )
    plugin_by_skill = {skill.name: skill.plugin for skill in skills}
    meta = train_orch_router(config, cases=cases, plugin_by_skill=plugin_by_skill)
    if args.json:
        sys.stdout.write(to_json(meta.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(
            f"Trained router adapter {meta.router_adapter_id} (dry_run={meta.dry_run}, "
            f"samples={meta.num_samples}, sha256={meta.artifact_sha256[:12]})\n"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="skill-lora-bench",
        description="4-arm skill routing & context distillation benchmark CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_p = subparsers.add_parser("prepare", help="Validate corpus and emit run manifest.")
    prepare_p.add_argument(
        "--skills-dir", required=True, help="Root directory containing SKILL.md."
    )
    prepare_p.add_argument("--evals", required=True, help="Path to JSON/JSONL eval suite.")
    prepare_p.add_argument("--output", required=True, help="Output manifest JSON path.")
    prepare_p.add_argument("--run-id", default="bench-prepare", help="Run identifier.")
    prepare_p.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Pinned model ID.")
    prepare_p.add_argument("--revision", default=DEFAULT_REVISION, help="Pinned revision SHA.")
    prepare_p.add_argument("--is-local", action="store_true", help="Mark model ref as local.")
    prepare_p.add_argument("--seeds", default="11,29,47", help="Comma-separated integer seeds.")
    prepare_p.add_argument("--json", action="store_true", help="Emit JSON output to stdout.")
    prepare_p.set_defaults(func=_cmd_prepare)

    distill_p = subparsers.add_parser("distill", help="Generate teacher pairs & distill LoRA.")
    distill_p.add_argument(
        "--skills-dir", required=True, help="Root directory containing SKILL.md."
    )
    distill_p.add_argument("--evals", required=True, help="Path to JSON/JSONL eval suite.")
    distill_p.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Base Hugging Face ID.")
    distill_p.add_argument("--revision", default=DEFAULT_REVISION, help="40-char commit SHA.")
    distill_p.add_argument("--is-local", action="store_true", help="Mark model ref as local.")
    distill_p.add_argument("--output-dir", required=True, help="Artifact output directory.")
    distill_p.add_argument("--run-id", default="distill", help="Teacher rollout run identifier.")
    distill_p.add_argument("--vllm-url", default="http://127.0.0.1:8000", help="OpenAI base URL.")
    distill_p.add_argument("--mock", action="store_true", help="Use in-memory mock transport.")
    distill_p.add_argument("--dry-run", action="store_true", help="Validate without GPU training.")
    distill_p.add_argument("--seeds", default="11,29,47", help="Comma-separated integer seeds.")
    distill_p.add_argument("--lora-r", type=int, default=16, help="LoRA rank r.")
    distill_p.add_argument("--lora-alpha", type=int, default=32, help="LoRA scaling alpha.")
    distill_p.add_argument("--epochs", type=int, default=3, help="Number of SFT epochs.")
    distill_p.add_argument("--batch-size", type=int, default=4, help="SFT batch size.")
    distill_p.add_argument("--max-seq-length", type=int, default=2048, help="Max sequence length.")
    distill_p.add_argument("--dataset", default=None, help="Existing trajectories JSONL path.")
    distill_p.add_argument("--tool-schemas", default=None, help="Path to tool schemas JSON.")
    distill_p.add_argument("--json", action="store_true", help="Emit JSON output to stdout.")
    distill_p.set_defaults(func=_cmd_distill)

    run_p = subparsers.add_parser("run", help="Execute multi-seed benchmark across selected arms.")
    run_p.add_argument("--skills-dir", required=True, help="Root directory containing SKILL.md.")
    run_p.add_argument("--evals", required=True, help="Path to JSON/JSONL eval suite.")
    run_p.add_argument("--tool-schemas", default=None, help="Path to tool schemas JSON.")
    run_p.add_argument(
        "--arms",
        default="1,2",
        help="Comma-separated arms (1,1b,2,3,3b,4,5 or full-prompt/rag-bm25/moe-prompt/orch-lora-hybrid/...).",
    )
    run_p.add_argument("--seeds", default="11,29,47", help="Comma-separated integer seeds.")
    run_p.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Pinned model ID.")
    run_p.add_argument("--revision", default=DEFAULT_REVISION, help="Pinned 40-char commit SHA.")
    run_p.add_argument("--is-local", action="store_true", help="Mark model ref as local.")
    run_p.add_argument("--adapter-id", default=None, help="Distilled LoRA ID for Arm 3/3b/5.")
    run_p.add_argument("--rl-adapter-id", default=None, help="Stage-2 RL LoRA ID for Arm 4.")
    run_p.add_argument(
        "--router-adapter-id",
        default=None,
        help="Trained Orchestration LM router LoRA ID for Arm 5.",
    )
    run_p.add_argument(
        "--stream-ttft",
        action="store_true",
        help="Use SSE streaming to measure first-token TTFT accurately.",
    )
    run_p.add_argument(
        "--disable-tier-gate",
        action="store_true",
        help="Disable external router tier-filtering for Arm 3/3b to test model-level policy enforcement.",
    )
    run_p.add_argument("--max-turns", type=int, default=3, help="Max rollout turns for Arm 4.")
    run_p.add_argument(
        "--max-worker-summary-chars",
        type=int,
        default=240,
        help="Compact worker summary character limit for Arm 4.",
    )
    run_p.add_argument("--vllm-url", default="http://127.0.0.1:8000", help="OpenAI base URL.")
    run_p.add_argument("--router-url", default="http://127.0.0.1:47821", help="litemcp base URL.")
    run_p.add_argument("--mock", action="store_true", help="Use mock inference and router.")
    run_p.add_argument("--mock-router", action="store_true", help="Use mock router only.")
    run_p.add_argument("--top-k-experts", type=int, default=3, help="Router top-k experts.")
    run_p.add_argument("--top-k-tools", type=int, default=12, help="Router top-k tools.")
    run_p.add_argument("--threshold", type=float, default=0.25, help="Router activation threshold.")
    run_p.add_argument("--run-id", default="bench-run", help="Benchmark run identifier.")
    run_p.add_argument("--output-dir", required=True, help="Results output directory.")
    run_p.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    run_p.set_defaults(func=_cmd_run)

    report_p = subparsers.add_parser("report", help="Aggregate traces and emit scorecards.")
    report_p.add_argument("--traces", required=True, help="Path to traces.json or run directory.")
    report_p.add_argument("--output-dir", required=True, help="Directory for summary & report.")
    report_p.add_argument("--run-id", default="", help="Optional run ID override.")
    report_p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero if any arm regresses below baseline pass rate.",
    )
    report_p.add_argument(
        "--max-pass-rate-drop",
        type=float,
        default=0.0,
        help="Allowed pass-rate drop vs. Arm 1 before flagging regression.",
    )
    report_p.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    report_p.set_defaults(func=_cmd_report)

    rl_p = subparsers.add_parser(
        "rl-train", help="Run Stage-2 MT-GRPO orchestration RL over SFT LoRA."
    )
    rl_p.add_argument("--skills-dir", required=True, help="Root directory containing SKILL.md.")
    rl_p.add_argument("--evals", required=True, help="Path to JSON/JSONL eval suite.")
    rl_p.add_argument("--sft-adapter-dir", required=True, help="Stage-1 SFT adapter directory.")
    rl_p.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Base Hugging Face ID.")
    rl_p.add_argument("--revision", default=DEFAULT_REVISION, help="40-char commit SHA.")
    rl_p.add_argument("--is-local", action="store_true", help="Mark model ref as local.")
    rl_p.add_argument("--output-dir", required=True, help="RL adapter output directory.")
    rl_p.add_argument("--group-size", type=int, default=8, help="GRPO rollout group size.")
    rl_p.add_argument("--max-turns", type=int, default=4, help="Max multi-turn rollout steps.")
    rl_p.add_argument(
        "--max-completion-length",
        type=int,
        default=1024,
        help="Max token length for GRPO rollout completions.",
    )
    rl_p.add_argument(
        "--use-shaped-reward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use dense partial-check shaped reward instead of sparse binary reward.",
    )
    rl_p.add_argument(
        "--exploration-bonus-weight",
        type=float,
        default=0.25,
        help="Weight for non-redundant branch exploration bonus.",
    )
    rl_p.add_argument(
        "--redundant-retry-penalty",
        type=float,
        default=0.15,
        help="Penalty for duplicate failing branch retries.",
    )
    rl_p.add_argument(
        "--seal-replay-ratio", type=float, default=0.25, help="SEAL replay mix ratio."
    )
    rl_p.add_argument(
        "--num-steps", type=int, default=100, help="Number of GRPO optimization steps."
    )
    rl_p.add_argument("--seed", type=int, default=11, help="Deterministic RL seed.")
    rl_p.add_argument("--dry-run", action="store_true", help="Validate without GPU training.")
    rl_p.add_argument("--json", action="store_true", help="Emit JSON metadata to stdout.")
    rl_p.set_defaults(func=_cmd_rl_train)

    router_p = subparsers.add_parser(
        "train-router", help="Fine-tune an Orchestration LM router LoRA adapter."
    )
    router_p.add_argument("--skills-dir", required=True, help="Root directory containing SKILL.md.")
    router_p.add_argument("--evals", required=True, help="Path to JSON/JSONL eval suite.")
    router_p.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Base Hugging Face ID.")
    router_p.add_argument("--revision", default=DEFAULT_REVISION, help="40-char commit SHA.")
    router_p.add_argument("--is-local", action="store_true", help="Mark model ref as local.")
    router_p.add_argument("--output-dir", required=True, help="Router adapter output directory.")
    router_p.add_argument("--lora-r", type=int, default=8, help="Router LoRA rank r.")
    router_p.add_argument("--lora-alpha", type=int, default=16, help="Router LoRA scaling alpha.")
    router_p.add_argument("--epochs", type=int, default=3, help="Number of SFT epochs.")
    router_p.add_argument("--batch-size", type=int, default=4, help="SFT batch size.")
    router_p.add_argument(
        "--max-seq-length", type=int, default=512, help="Max sequence length for router SFT."
    )
    router_p.add_argument("--seed", type=int, default=11, help="Deterministic training seed.")
    router_p.add_argument("--dry-run", action="store_true", help="Validate without GPU training.")
    router_p.add_argument("--json", action="store_true", help="Emit JSON metadata to stdout.")
    router_p.set_defaults(func=_cmd_train_router)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        return int(args.func(args))
    except (SchemaValidationError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
