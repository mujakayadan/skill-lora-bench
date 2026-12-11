"""Unit tests for multi-turn rollout env, compact worker summaries, and exploration bonus."""

from __future__ import annotations

import json

import pytest

from skill_lora_bench.inference import InferenceRequest, MockInferenceTransport
from skill_lora_bench.models import EvalCase, RoutingMetrics, SchemaValidationError
from skill_lora_bench.rollout import (
    MultiTurnRolloutEnv,
    compact_worker_summary,
    compute_exploration_diversity,
    format_rollout_summary_jsonl,
)
from skill_lora_bench.router_client import MockExpert, MockRouterClient, RouteRequest


def test_compact_worker_summary_bounds_length() -> None:
    short, trunc_short = compact_worker_summary("  hello   world  ", max_chars=240)
    assert short == "hello world"
    assert trunc_short is False

    long_raw = "token " * 100
    bounded, trunc_long = compact_worker_summary(long_raw, max_chars=40)
    assert len(bounded) <= 40
    assert bounded.endswith("...")
    assert trunc_long is True

    with pytest.raises(SchemaValidationError, match="max_worker_summary_chars"):
        compact_worker_summary("abc", max_chars=0)


def test_rollout_env_records_bounded_summaries_and_higher_exploration_diversity() -> None:
    case = EvalCase(
        case_id="c-multi",
        prompt="Triage PR and deployment logs",
        expected_skills=("github-ci", "vercel-deploy"),
        expected_tools=("github_pr_checks", "vercel_deployment_build_logs"),
        checks=("github_pr_checks", "vercel_deployment_build_logs"),
    )
    router = MockRouterClient(
        experts=[
            MockExpert(
                skill_name="github-ci",
                description="Triage PR checks",
                tools=("github_pr_checks",),
            ),
            MockExpert(
                skill_name="vercel-deploy",
                description="Triage deployment logs",
                tools=("vercel_deployment_build_logs",),
            ),
        ]
    )
    routing = RoutingMetrics(
        selected_experts=("github-ci", "vercel-deploy"),
        selected_tools=("github_pr_checks", "vercel_deployment_build_logs"),
        routing_precision=1.0,
        routing_recall=1.0,
        routing_f1=1.0,
        router_latency_ms=1.5,
    )

    class VerboseWorker:
        def execute(
            self,
            branch_id: str,
            expert: str,
            tool: str,
            prompt: str,
            turn_index: int,
        ) -> tuple[str, bool]:
            return (f"{branch_id} {expert} {tool} " + ("detail " * 80), True)

    initial_route = router.route(RouteRequest(query=case.prompt))

    # Diverse multi-branch trajectory (Arm 4 LOrE behavior).
    def diverse_handler(req: InferenceRequest) -> str:
        if "Compact Worker Summaries" not in req.user_prompt:
            return "[[branch:pr-checks]] [[branch:vercel-logs]] [[continue]]"
        assert "detail detail" in req.user_prompt
        return "[[branch:synthesize]] Use github_pr_checks and vercel_deployment_build_logs."

    env_diverse = MultiTurnRolloutEnv(
        router=router,
        client=MockInferenceTransport(handler=diverse_handler),
        max_turns=3,
        max_worker_summary_chars=90,
        worker_executor=VerboseWorker(),
    )
    traj_diverse = env_diverse.run_episode(
        case=case,
        seed=11,
        model_id="skill-lora-rl",
        system_prompt="sys",
        routing_metrics=routing,
        route_response=initial_route,
    )

    # Redundant contracted trajectory (repeats same failing branch twice).
    def contracted_handler(req: InferenceRequest) -> str:
        return "[[branch:same-branch]] trying same path"

    env_contracted = MultiTurnRolloutEnv(
        router=router,
        client=MockInferenceTransport(handler=contracted_handler),
        max_turns=2,
        max_worker_summary_chars=90,
        worker_executor=VerboseWorker(),
    )
    traj_contracted = env_contracted.run_episode(
        case=case,
        seed=11,
        model_id="skill-lora-sft",
        system_prompt="sys",
        routing_metrics=routing,
        route_response=initial_route,
    )

    assert traj_diverse.passed is True
    assert len(traj_diverse.turns) == 2
    assert all(
        len(result.summary) <= 90 and result.truncated
        for turn in traj_diverse.turns
        for result in turn.worker_results
    )
    assert traj_diverse.exploration_diversity == pytest.approx(1.5)
    assert traj_contracted.exploration_diversity == pytest.approx(0.5)
    assert traj_diverse.exploration_diversity >= 1.5 * traj_contracted.exploration_diversity
    assert traj_diverse.total_reward > traj_contracted.total_reward
    assert compute_exploration_diversity(()) == 0.0

    jsonl = format_rollout_summary_jsonl([traj_diverse])
    decoded = json.loads(jsonl.strip())
    assert decoded["case_id"] == "c-multi"
    assert decoded["exploration_diversity"] == pytest.approx(1.5)
