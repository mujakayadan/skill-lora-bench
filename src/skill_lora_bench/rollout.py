"""Multi-turn RL rollout environment with compact worker summaries and exploration metrics."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from skill_lora_bench.arm1 import evaluate_response
from skill_lora_bench.inference import InferenceRequest, InferenceTransport
from skill_lora_bench.models import (
    EvalCase,
    RoutingMetrics,
    SchemaValidationError,
    SkillDoc,
)
from skill_lora_bench.router_client import RouteRequest, RouteResponse, RouterTransport

_BRANCH_TOKEN_RE = re.compile(r"\[\[branch:([^\]]+)\]\]")


@dataclass(frozen=True)
class WorkerResult:
    """Bounded worker/tool execution result returned to an orchestrator turn."""

    branch_id: str
    expert: str
    tool: str
    summary: str
    valid: bool
    truncated: bool

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "branch_id": self.branch_id,
            "expert": self.expert,
            "tool": self.tool,
            "summary": self.summary,
            "valid": self.valid,
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class RolloutTurn:
    """Single turn of orchestrator branch proposals, worker results, and reward."""

    turn_index: int
    proposed_branches: tuple[str, ...]
    worker_results: tuple[WorkerResult, ...]
    turn_reward: float
    exploration_bonus: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "turn_index": self.turn_index,
            "proposed_branches": list(self.proposed_branches),
            "worker_results": [item.to_dict() for item in self.worker_results],
            "turn_reward": self.turn_reward,
            "exploration_bonus": self.exploration_bonus,
        }


@dataclass(frozen=True)
class RolloutTrajectory:
    """Completed multi-turn rollout trajectory for RL training or Arm 4 evaluation."""

    case_id: str
    seed: int
    turns: tuple[RolloutTurn, ...]
    final_answer: str
    passed: bool
    total_reward: float
    exploration_diversity: float
    total_input_tokens: int
    total_output_tokens: int
    total_ttft_ms: float
    total_latency_ms: float
    routing: RoutingMetrics

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "case_id": self.case_id,
            "seed": self.seed,
            "turns": [turn.to_dict() for turn in self.turns],
            "final_answer": self.final_answer,
            "passed": self.passed,
            "total_reward": self.total_reward,
            "exploration_diversity": self.exploration_diversity,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_ttft_ms": self.total_ttft_ms,
            "total_latency_ms": self.total_latency_ms,
            "routing": self.routing.to_dict(),
        }


class WorkerExecutor(Protocol):
    """Protocol for dispatching routed tool/sub-agent branches during multi-turn rollouts."""

    def execute(
        self,
        branch_id: str,
        expert: str,
        tool: str,
        prompt: str,
        turn_index: int,
    ) -> tuple[str, bool]:
        """Run a branch and return ``(raw_output, valid)``."""


class DefaultWorkerExecutor:
    """Deterministic worker executor producing bounded tool/expert diagnostics."""

    def execute(
        self,
        branch_id: str,
        expert: str,
        tool: str,
        prompt: str,
        turn_index: int,
    ) -> tuple[str, bool]:
        """Produce a deterministic worker summary for a branch/expert/tool pair."""
        target = tool or expert or branch_id
        snippet = " ".join(prompt.split())[:80]
        return (
            f"turn={turn_index} branch={branch_id} expert={expert} tool={target} "
            f"evidence={snippet}",
            bool(target.strip()),
        )


def compact_worker_summary(raw_output: str, max_chars: int = 240) -> tuple[str, bool]:
    """Normalize and bound a worker output to ``max_chars`` characters."""
    if max_chars <= 0:
        raise SchemaValidationError("max_worker_summary_chars", "must be > 0")
    normalized = " ".join(raw_output.split())
    if len(normalized) <= max_chars:
        return normalized, False
    if max_chars <= 3:
        return normalized[:max_chars], True
    return normalized[: max_chars - 3].rstrip() + "...", True


def compute_exploration_diversity(turns: Sequence[RolloutTurn]) -> float:
    """Compute unique valid branches explored per turn (higher indicates broader search)."""
    if not turns:
        return 0.0
    unique_valid = {
        result.branch_id
        for turn in turns
        for result in turn.worker_results
        if result.valid and result.branch_id.strip()
    }
    return len(unique_valid) / len(turns)


def score_turn_exploration(
    seen_branches: set[str],
    seen_failed_branches: set[str],
    worker_results: Sequence[WorkerResult],
    *,
    novel_bonus: float = 0.25,
    duplicate_penalty: float = 0.15,
) -> tuple[float, float]:
    """Compute per-turn exploration bonus and net turn reward while updating seen sets."""
    bonus = 0.0
    penalty = 0.0
    valid_novel = 0

    for result in worker_results:
        branch = result.branch_id
        if result.valid and branch not in seen_branches:
            seen_branches.add(branch)
            bonus += novel_bonus
            valid_novel += 1
        elif branch in seen_failed_branches or branch in seen_branches:
            penalty += duplicate_penalty

        if not result.valid:
            seen_failed_branches.add(branch)

    net_bonus = bonus - penalty
    turn_reward = (0.1 * valid_novel) + net_bonus
    return turn_reward, net_bonus


def _extract_proposed_branches(
    response_text: str,
    route_response: RouteResponse,
    turn_index: int,
) -> tuple[str, ...]:
    explicit = [match.strip() for match in _BRANCH_TOKEN_RE.findall(response_text) if match.strip()]
    if explicit:
        return tuple(explicit)

    candidates: list[str] = []
    for expert in route_response.activated_experts:
        if expert.strip() and expert not in candidates:
            candidates.append(f"{expert}:t{turn_index}")
    for tool in route_response.activated_tools:
        if tool.strip() and tool not in candidates:
            candidates.append(f"{tool}:t{turn_index}")
    if not candidates:
        candidates.append(f"default:t{turn_index}")
    return tuple(candidates)


def _select_tool_pair(
    branch_id: str,
    branch_idx: int,
    route_response: RouteResponse,
) -> tuple[str, str]:
    experts = route_response.activated_experts
    tools = route_response.activated_tools
    expert = experts[branch_idx % len(experts)] if experts else branch_id.split(":", maxsplit=1)[0]
    tool = tools[branch_idx % len(tools)] if tools else ""
    return expert, tool


class MultiTurnRolloutEnv:
    """Multi-turn orchestrator-worker rollout environment enforcing bounded summaries."""

    def __init__(
        self,
        router: RouterTransport,
        client: InferenceTransport,
        *,
        max_turns: int = 3,
        max_worker_summary_chars: int = 240,
        exploration_bonus_weight: float = 0.25,
        redundant_retry_penalty: float = 0.15,
        worker_executor: WorkerExecutor | None = None,
    ) -> None:
        if max_turns <= 0:
            raise SchemaValidationError("max_turns", "must be > 0")
        if max_worker_summary_chars <= 0:
            raise SchemaValidationError("max_worker_summary_chars", "must be > 0")
        self._router = router
        self._client = client
        self._max_turns = max_turns
        self._max_worker_summary_chars = max_worker_summary_chars
        self._novel_bonus = exploration_bonus_weight
        self._duplicate_penalty = redundant_retry_penalty
        self._worker_executor = worker_executor or DefaultWorkerExecutor()

    def run_episode(
        self,
        *,
        case: EvalCase,
        seed: int,
        model_id: str,
        system_prompt: str,
        routing_metrics: RoutingMetrics,
        route_response: RouteResponse,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        skills: Sequence[SkillDoc] = (),
    ) -> RolloutTrajectory:
        """Execute up to ``max_turns`` orchestration turns and collect a full trajectory."""
        del skills  # Routed skills are already folded into `system_prompt` or LoRA weights.
        turns: list[RolloutTurn] = []
        seen_branches: set[str] = set()
        seen_failed: set[str] = set()
        worker_history: list[str] = []

        total_in_tokens = 0
        total_out_tokens = 0
        first_ttft_ms = 0.0
        total_latency_ms = 0.0
        final_answer = ""
        passed = False

        for turn_index in range(self._max_turns):
            turn_prompt = case.prompt
            if worker_history:
                turn_prompt = f"{case.prompt}\n\n# Compact Worker Summaries\n" + "\n".join(
                    worker_history
                )
            response = self._client.complete(
                InferenceRequest(
                    model=model_id,
                    system_prompt=system_prompt,
                    user_prompt=turn_prompt,
                    seed=seed + turn_index,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            )
            total_in_tokens += response.input_tokens
            total_out_tokens += response.output_tokens
            if turn_index == 0:
                first_ttft_ms = response.ttft_ms
            total_latency_ms += response.total_latency_ms
            final_answer = response.text

            proposed = _extract_proposed_branches(response.text, route_response, turn_index)
            worker_results: list[WorkerResult] = []
            for idx, branch_id in enumerate(proposed):
                expert, tool = _select_tool_pair(branch_id, idx, route_response)
                raw_out, valid = self._worker_executor.execute(
                    branch_id=branch_id,
                    expert=expert,
                    tool=tool,
                    prompt=case.prompt,
                    turn_index=turn_index,
                )
                summary, truncated = compact_worker_summary(
                    raw_out,
                    max_chars=self._max_worker_summary_chars,
                )
                worker_results.append(
                    WorkerResult(
                        branch_id=branch_id,
                        expert=expert,
                        tool=tool,
                        summary=summary,
                        valid=valid,
                        truncated=truncated,
                    )
                )

            turn_reward, exploration_bonus = score_turn_exploration(
                seen_branches,
                seen_failed,
                worker_results,
                novel_bonus=self._novel_bonus,
                duplicate_penalty=self._duplicate_penalty,
            )
            turns.append(
                RolloutTurn(
                    turn_index=turn_index,
                    proposed_branches=proposed,
                    worker_results=tuple(worker_results),
                    turn_reward=turn_reward,
                    exploration_bonus=exploration_bonus,
                )
            )
            for item in worker_results:
                worker_history.append(f"- [{item.branch_id}] {item.summary}")

            passed = evaluate_response(case, final_answer)
            if passed and "[[continue]]" not in final_answer.lower():
                break

            # Allow dynamic route refresh on subsequent turns if not yet passing.
            if turn_index + 1 < self._max_turns:
                route_response = self._router.route(
                    RouteRequest(
                        query=f"{case.prompt} {' '.join(proposed)}",
                        active_experts=route_response.activated_experts,
                    )
                )

        diversity = compute_exploration_diversity(turns)
        outcome_reward = 1.0 if passed else 0.0
        total_reward = outcome_reward + sum(turn.turn_reward for turn in turns)

        return RolloutTrajectory(
            case_id=case.case_id,
            seed=seed,
            turns=tuple(turns),
            final_answer=final_answer,
            passed=passed,
            total_reward=total_reward,
            exploration_diversity=diversity,
            total_input_tokens=total_in_tokens,
            total_output_tokens=total_out_tokens,
            total_ttft_ms=first_ttft_ms,
            total_latency_ms=total_latency_ms,
            routing=routing_metrics,
        )


def format_rollout_summary_jsonl(trajectories: Sequence[RolloutTrajectory]) -> str:
    """Serialize rollout trajectories cleanly into deterministic JSONL."""
    return "\n".join(json.dumps(item.to_dict(), sort_keys=True) for item in trajectories) + (
        "\n" if trajectories else ""
    )
