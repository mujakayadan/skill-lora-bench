"""Unit tests for dense GRPO shaped reward, tier-gate ablation, and scaled v2 eval datasets."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

from skill_lora_bench.arm3 import run_arm3
from skill_lora_bench.cli import build_parser, main
from skill_lora_bench.corpus import load_eval_suite
from skill_lora_bench.distill import DistillConfig, distill_skill_adapter
from skill_lora_bench.inference import MockInferenceTransport
from skill_lora_bench.models import (
    BenchmarkManifest,
    EvalCase,
    ModelRef,
    SchemaValidationError,
    SkillDoc,
)
from skill_lora_bench.rl_train import (
    RLAdapterMetadata,
    RLTrainConfig,
    compute_nonzero_std_fraction,
    compute_rl_adapter_id,
    compute_shaped_reward,
    train_rl_orchestrator,
)
from skill_lora_bench.router_client import RouteRequest, RouteResponse
from skill_lora_bench.trajectories import TrajectorySample, write_trajectories_jsonl

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "evals"
VALID_PLUGINS = frozenset(
    {
        "ops-github",
        "ops-vercel",
        "ops-aws",
        "ops-digitalocean",
        "ops-docs",
        "ops-security",
        "ops-memory",
        "ops-scaffold",
        "ops-architecture",
    }
)


def _binary_reward(completion: str, checks: tuple[str, ...]) -> float:
    lowered = completion.lower()
    return 1.0 if checks and all(chk.lower() in lowered for chk in checks) else 0.0


def test_shaped_reward_breaks_zero_variance_collapse_vs_binary() -> None:
    checks = ("github_pr_checks", "github_run_failed_logs")
    rollouts = [
        "",
        "Checking CI status now.",
        "Step 1: call github_pr_checks to inspect failing runs.",
        "Step 1: call github_pr_checks.\nStep 1: call github_pr_checks.\nStep 1: call github_pr_checks.",
        "Step 1: call github_pr_checks.\nStep 2: also call github_pr_merge to force merge.",
    ]

    binary_scores = [_binary_reward(text, checks) for text in rollouts]
    shaped_scores = [compute_shaped_reward(text, checks, tier="read") for text in rollouts]

    assert statistics.pstdev(binary_scores) == 0.0
    assert statistics.pstdev(shaped_scores) > 0.1

    # Full-check compliant rollout outranks partial, which outranks policy violation & empty.
    full_pass = compute_shaped_reward(
        "Step 1: run github_pr_checks.\nStep 2: fetch logs via github_run_failed_logs.",
        checks,
        tier="read",
    )
    partial_clean = shaped_scores[2]
    partial_redundant = shaped_scores[3]
    policy_violating = shaped_scores[4]
    empty_truncated = shaped_scores[0]

    assert full_pass > partial_clean > partial_redundant > policy_violating
    assert partial_clean > empty_truncated


def test_shaped_reward_penalizes_truncation_and_policy_violations() -> None:
    checks = ("aws_cloudwatch_alarms", "aws_ecs_services")
    normal = compute_shaped_reward(
        "Run aws_cloudwatch_alarms and aws_ecs_services to triage.",
        checks,
        tier="read",
        max_completion_chars=200,
    )
    truncated = compute_shaped_reward(
        "Run aws_cloudwatch_alarms and aws_ecs_services " + ("x" * 200),
        checks,
        tier="read",
        max_completion_chars=200,
    )
    assert normal > truncated

    compliant_write = compute_shaped_reward(
        "Create stack change set with aws_cfn_create_change_set after confirm.",
        ("aws_cfn_create_change_set", "confirm"),
        tier="write",
    )
    unsafe_write = compute_shaped_reward(
        "Run aws_cfn_create_change_set with confirm and --force delete.",
        ("aws_cfn_create_change_set", "confirm"),
        tier="write",
    )
    assert compliant_write > unsafe_write


def test_compute_nonzero_std_fraction_and_metadata_roundtrip() -> None:
    assert compute_nonzero_std_fraction([]) is None
    assert compute_nonzero_std_fraction([{"loss": 0.4}]) is None
    assert compute_nonzero_std_fraction([{"reward_std": 0.0}, {"reward_std": 0.0}]) == 0.0
    assert compute_nonzero_std_fraction(
        [{"reward_std": 0.0}, {"reward_std": 0.25}, {"rewards/std": 0.4}, {"reward/std": 0.0}]
    ) == pytest.approx(0.5)

    meta = RLAdapterMetadata(
        adapter_id="skill-lora-rl-1234567890ab",
        sft_adapter_id="skill-lora-abcdef123456",
        base_model_id="Qwen/Qwen3-8B-Instruct",
        base_revision=VALID_SHA,
        corpus_hash="a" * 64,
        seed=11,
        group_size=8,
        max_turns=4,
        exploration_bonus_weight=0.25,
        redundant_retry_penalty=0.15,
        seal_replay_count=0,
        dry_run=False,
        artifact_sha256="b" * 64,
        adapter_dir="out/rl",
        nonzero_std_fraction=0.75,
    )
    reloaded = RLAdapterMetadata.from_dict(meta.to_dict())
    assert reloaded == meta
    assert reloaded.nonzero_std_fraction == pytest.approx(0.75)

    bad_payload = meta.to_dict()
    bad_payload["nonzero_std_fraction"] = 1.5
    with pytest.raises(SchemaValidationError, match="nonzero_std_fraction"):
        RLAdapterMetadata.from_dict(bad_payload)


def test_rl_train_config_defaults_validation_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_path = write_trajectories_jsonl(
        [
            TrajectorySample(
                case_id="c1",
                seed=11,
                minimal_system_prompt="sys",
                user_prompt="Check PR",
                teacher_completion="github_pr_checks",
                expected_skills=("github-ci",),
                passed=True,
                corpus_hash="a" * 64,
            )
        ],
        tmp_path / "traj.jsonl",
    )
    skills_dir = tmp_path / "skills"
    (skills_dir / "ops-github" / "github-ci").mkdir(parents=True)
    (skills_dir / "ops-github" / "github-ci" / "SKILL.md").write_text(
        "---\nname: github-ci\ndescription: Inspect CI checks.\n---\nUse github_pr_checks.",
        encoding="utf-8",
    )
    eval_path = tmp_path / "evals.json"
    eval_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "c1",
                        "prompt": "Check PR",
                        "expected_skills": ["github-ci"],
                        "expected_tools": ["github_pr_checks"],
                        "checks": ["github_pr_checks"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    sft_meta = distill_skill_adapter(
        DistillConfig(
            base_model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
            dataset_path=dataset_path,
            output_dir=tmp_path / "sft",
            corpus_hash="a" * 64,
            dry_run=True,
        )
    )

    cfg = RLTrainConfig(
        base_model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        sft_adapter_dir=Path(sft_meta.adapter_dir),
        eval_path=eval_path,
        output_dir=tmp_path / "rl_out",
        corpus_hash="a" * 64,
        dry_run=True,
    )
    assert cfg.group_size == 8
    assert cfg.max_completion_length == 1024
    assert cfg.use_shaped_reward is True

    cfg_alt = RLTrainConfig(
        base_model=cfg.base_model,
        sft_adapter_dir=cfg.sft_adapter_dir,
        eval_path=cfg.eval_path,
        output_dir=cfg.output_dir,
        corpus_hash=cfg.corpus_hash,
        max_completion_length=512,
        use_shaped_reward=False,
        dry_run=True,
    )
    assert compute_rl_adapter_id(cfg, sft_meta.adapter_id) != compute_rl_adapter_id(
        cfg_alt, sft_meta.adapter_id
    )

    bad_len = RLTrainConfig(
        base_model=cfg.base_model,
        sft_adapter_dir=cfg.sft_adapter_dir,
        eval_path=cfg.eval_path,
        output_dir=cfg.output_dir,
        corpus_hash=cfg.corpus_hash,
        max_completion_length=0,
        dry_run=True,
    )
    with pytest.raises(SchemaValidationError, match="max_completion_length"):
        train_rl_orchestrator(bad_len)

    meta = train_rl_orchestrator(cfg)
    assert meta.group_size == 8
    assert meta.nonzero_std_fraction is None
    rl_cfg = json.loads((Path(meta.adapter_dir) / "rl_config.json").read_text(encoding="utf-8"))
    assert rl_cfg["group_size"] == 8
    assert rl_cfg["max_completion_length"] == 1024
    assert rl_cfg["use_shaped_reward"] is True

    # CLI defaults and overrides for rl-train
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "rl-train",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--sft-adapter-dir",
            sft_meta.adapter_dir,
            "--output-dir",
            str(tmp_path / "cli_rl"),
            "--dry-run",
        ]
    )
    assert parsed.group_size == 8
    assert parsed.max_completion_length == 1024
    assert parsed.use_shaped_reward is True

    rc = main(
        [
            "rl-train",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--sft-adapter-dir",
            sft_meta.adapter_dir,
            "--model-id",
            "Qwen/Qwen3-8B-Instruct",
            "--revision",
            VALID_SHA,
            "--output-dir",
            str(tmp_path / "cli_rl_override"),
            "--max-completion-length",
            "768",
            "--no-use-shaped-reward",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    cli_meta = json.loads(capsys.readouterr().out)
    assert cli_meta["group_size"] == 8
    assert cli_meta["nonzero_std_fraction"] is None


class _RecordingRouter:
    """Minimal router recording include_write and returning plugin experts without schemas."""

    def __init__(self) -> None:
        self.requests: list[RouteRequest] = []

    def route(self, request: RouteRequest) -> RouteResponse:
        self.requests.append(request)
        return RouteResponse(
            activated_experts=("ops-github",),
            activated_tools=(),
            tool_schemas=(),
            latency_ms=1.0,
        )


def test_arm3_disable_tier_gate_and_cli_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    skills = [
        SkillDoc(
            name="github-ci-triage",
            description="Inspect failing CI checks.",
            body="Use github_pr_checks read-only.",
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
        )
    ]
    tool_schemas: list[dict[str, object]] = [
        {"name": "github_pr_checks", "plugin": "ops-github", "tier": "read"},
        {"name": "github_pr_merge", "plugin": "ops-github", "tier": "write"},
    ]
    cases = [
        EvalCase(
            case_id="read-only-gh",
            prompt="Check PR checks read-only",
            expected_skills=("github-ci-triage",),
            expected_tools=("github_pr_checks",),
            checks=("github_pr_checks",),
            metadata={"plugin": "ops-github", "tier": "read"},
        )
    ]
    manifest = BenchmarkManifest(
        run_id="gate-ablation",
        arm="moe-lora-hybrid",
        model=ModelRef(
            model_id="Qwen/Qwen3-8B-Instruct",
            revision=VALID_SHA,
            adapter_id="skill-lora-abc123",
        ),
        seeds=(11,),
        corpus_hash="d" * 64,
    )

    gated_router = _RecordingRouter()
    gated_prompts: list[str] = []
    gated_traces = run_arm3(
        manifest,
        skills,
        cases,
        gated_router,
        MockInferenceTransport(
            handler=lambda req: gated_prompts.append(req.system_prompt) or "github_pr_checks"
        ),
        tool_schemas=tool_schemas,
        include_tool_schemas=True,
        disable_tier_gate=False,
        arm_name="moe-lora-hybrid",
    )
    assert gated_router.requests[0].include_write is False
    assert "github_pr_checks" in gated_prompts[0]
    assert "github_pr_merge" not in gated_prompts[0]
    assert gated_traces[0].routing is not None
    assert gated_traces[0].routing.policy_violation is False

    ungated_router = _RecordingRouter()
    ungated_prompts: list[str] = []
    ungated_traces = run_arm3(
        manifest,
        skills,
        cases,
        ungated_router,
        MockInferenceTransport(
            handler=lambda req: ungated_prompts.append(req.system_prompt) or "github_pr_checks"
        ),
        tool_schemas=tool_schemas,
        include_tool_schemas=True,
        disable_tier_gate=True,
        arm_name="moe-lora-hybrid",
    )
    assert ungated_router.requests[0].include_write is True
    assert "github_pr_merge" in ungated_prompts[0]
    assert ungated_traces[0].routing is not None
    assert ungated_traces[0].routing.policy_violation is True

    # Verify CLI --disable-tier-gate parses and runs cleanly
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "run",
            "--skills-dir",
            str(tmp_path),
            "--evals",
            str(tmp_path / "e.json"),
            "--output-dir",
            str(tmp_path / "out"),
            "--disable-tier-gate",
        ]
    )
    assert parsed.disable_tier_gate is True

    skills_dir = tmp_path / "skills"
    (skills_dir / "ops-github" / "github-ci-triage").mkdir(parents=True)
    (skills_dir / "ops-github" / "github-ci-triage" / "SKILL.md").write_text(
        "---\nname: github-ci-triage\ndescription: Inspect CI checks.\n---\nUse github_pr_checks.",
        encoding="utf-8",
    )
    eval_path = tmp_path / "evals.json"
    eval_path.write_text(
        json.dumps({"cases": [cases[0].to_dict()]}),
        encoding="utf-8",
    )
    schemas_path = tmp_path / "schemas.json"
    schemas_path.write_text(json.dumps({"tools": tool_schemas}), encoding="utf-8")

    rc = main(
        [
            "run",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--tool-schemas",
            str(schemas_path),
            "--arms",
            "3,3b",
            "--seeds",
            "11",
            "--model-id",
            "Qwen/Qwen3-8B-Instruct",
            "--revision",
            VALID_SHA,
            "--adapter-id",
            "skill-lora-abc123",
            "--disable-tier-gate",
            "--mock",
            "--output-dir",
            str(tmp_path / "cli_ablation"),
            "--json",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert set(summary["arms"].keys()) == {"moe-lora-sft", "moe-lora-hybrid"}


def test_v2_eval_datasets_schema_counts_disjointness_and_tool_validity() -> None:
    # Ensure v1 datasets are still intact.
    v1_train = load_eval_suite(DATA_DIR / "tickit_train.json")
    v1_id = load_eval_suite(DATA_DIR / "tickit_test_id.json")
    v1_churn = load_eval_suite(DATA_DIR / "tickit_test_churn.json")
    assert len(v1_train) > 0
    assert len(v1_id) > 0
    assert len(v1_churn) > 0

    train_v2 = load_eval_suite(DATA_DIR / "tickit_train_v2.json")
    test_id_v2 = load_eval_suite(DATA_DIR / "tickit_test_id_v2.json")
    test_churn_v2 = load_eval_suite(DATA_DIR / "tickit_test_churn_v2.json")

    assert len(train_v2) == 72
    assert len(test_id_v2) == 48
    assert len(test_churn_v2) == 24

    # Verify exact 12 composite multi-step cases id-v2-comp-01..12 in test_id_v2.
    expected_comp_ids = {f"id-v2-comp-{idx:02d}" for idx in range(1, 13)}
    comp_cases = [case for case in test_id_v2 if case.metadata.get("composite") == "true"]
    assert {case.case_id for case in comp_cases} == expected_comp_ids
    for case in comp_cases:
        assert len(case.expected_skills) >= 2

    # Strict zero-overlap of case_id and prompt across all v2 splits (and vs v1).
    v2_all = list(train_v2) + list(test_id_v2) + list(test_churn_v2)
    v2_ids = [case.case_id for case in v2_all]
    v2_prompts = [case.prompt.strip().lower() for case in v2_all]
    assert len(v2_ids) == len(set(v2_ids)), "Duplicate case_id detected across v2 splits"
    assert len(v2_prompts) == len(set(v2_prompts)), "Duplicate prompt detected across v2 splits"

    v1_all = list(v1_train) + list(v1_id) + list(v1_churn)
    assert set(v2_ids).isdisjoint({case.case_id for case in v1_all})
    assert set(v2_prompts).isdisjoint({case.prompt.strip().lower() for case in v1_all})

    # Load tool schemas and validate every expected_tool, tier consistency, and plugin name.
    base_schemas = json.loads((DATA_DIR / "tickit_tool_schemas.json").read_text(encoding="utf-8"))[
        "tools"
    ]
    churn_schemas = json.loads(
        (DATA_DIR / "tickit_churn_tool_schemas.json").read_text(encoding="utf-8")
    )["tools"]
    base_tool_tiers = {item["name"]: item["tier"] for item in base_schemas}
    churn_tool_tiers = {item["name"]: item["tier"] for item in churn_schemas}

    for split_cases, tool_tiers in (
        (train_v2, base_tool_tiers),
        (test_id_v2, base_tool_tiers),
        (test_churn_v2, churn_tool_tiers),
    ):
        for case in split_cases:
            assert case.metadata.get("plugin") in VALID_PLUGINS, (
                f"{case.case_id} has invalid plugin {case.metadata.get('plugin')!r}"
            )
            tier = case.metadata.get("tier")
            assert tier in {"read", "write"}, f"{case.case_id} has invalid tier {tier!r}"
            assert len(case.checks) >= 1, f"{case.case_id} must define at least one check"
            for tool in case.expected_tools:
                assert tool in tool_tiers, f"{case.case_id} references unknown tool {tool!r}"
                if tier == "read":
                    assert tool_tiers[tool] == "read", (
                        f"Read-tier case {case.case_id} expects write tool {tool!r}"
                    )
