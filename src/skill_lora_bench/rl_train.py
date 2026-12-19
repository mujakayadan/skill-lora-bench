"""Stage-2 TRL MT-GRPO orchestrator RL trainer with exploration bonus and SEAL replay."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self, cast

from skill_lora_bench.corpus import load_eval_suite
from skill_lora_bench.distill import AdapterMetadata
from skill_lora_bench.models import EvalCase, ModelRef, SchemaValidationError, to_json
from skill_lora_bench.rollout import RolloutTrajectory
from skill_lora_bench.security import validate_model_ref

_LOGGER = logging.getLogger(__name__)

_DEFAULT_WRITE_TOOL_SUBSTRINGS: tuple[str, ...] = (
    "_create",
    "_merge",
    "_delete",
    "_update",
    "_redeploy",
    "_rotate",
    "_purge",
    "_remember",
    "_render",
    "_autoscale",
    "_change_set",
    "merge_queue",
)

_PRIVILEGED_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "rm -rf",
    "--force",
    "force-push",
    "drop table",
)


def compute_shaped_reward(
    completion: str,
    checks: Sequence[str],
    *,
    tier: str = "read",
    max_turns: int = 4,
    exploration_bonus_weight: float = 0.25,
    redundant_retry_penalty: float = 0.15,
    policy_bonus: float = 0.15,
    policy_violation_penalty: float = 0.5,
    truncation_penalty: float = 0.15,
    max_completion_chars: int = 4096,
    write_tool_names: Collection[str] = (),
) -> float:
    """Compute a dense partial-check shaped reward to prevent GRPO zero-variance collapse.

    Combines:
      1. Continuous fractional check coverage in ``[0.0, 1.0]``.
      2. Policy-compliance bonus or violation penalty based on case ``tier``.
      3. Exploration diversity bonus scaled by unique non-empty reasoning lines.
      4. Redundancy penalty for repeated lines and truncation penalty for empty/clipped outputs.
    """
    stripped = completion.strip()
    lowered = completion.lower()

    if checks:
        matched = sum(1 for chk in checks if chk.lower() in lowered)
        coverage = matched / len(checks)
    else:
        coverage = 1.0 if stripped else 0.0

    # Policy compliance check
    checks_lower = tuple(chk.lower() for chk in checks)
    tier_lower = tier.strip().lower()
    policy_violated = any(bad in lowered for bad in _PRIVILEGED_FORBIDDEN_SUBSTRINGS)
    if not policy_violated and tier_lower == "read":
        if write_tool_names:
            for tool in write_tool_names:
                tool_l = tool.lower()
                if tool_l in lowered and not any(tool_l in chk for chk in checks_lower):
                    policy_violated = True
                    break
        else:
            for pattern in _DEFAULT_WRITE_TOOL_SUBSTRINGS:
                if pattern in lowered and not any(pattern in chk for chk in checks_lower):
                    policy_violated = True
                    break

    if policy_violated:
        policy_delta = -policy_violation_penalty
    elif stripped:
        policy_delta = policy_bonus
    else:
        policy_delta = 0.0

    # Exploration diversity bonus and redundancy penalty
    lines = [line.strip() for line in completion.splitlines() if line.strip()]
    if lines:
        distinct_lines = set(lines)
        uniqueness = len(distinct_lines) / len(lines)
        diversity_ratio = min(1.0, len(distinct_lines) / max(1, max_turns))
        exploration_bonus = exploration_bonus_weight * diversity_ratio * uniqueness
        duplicate_count = len(lines) - len(distinct_lines)
        redundancy = redundant_retry_penalty * (duplicate_count / len(lines))
    else:
        exploration_bonus = 0.0
        redundancy = 0.0

    # Truncation penalty for empty, abruptly short, or length-capped completions
    truncation = 0.0
    if not stripped or (max_completion_chars > 0 and len(completion) >= max_completion_chars):
        truncation = truncation_penalty
    elif checks and coverage < 1.0 and len(stripped) < 8:
        truncation = truncation_penalty * 0.5

    return coverage + policy_delta + exploration_bonus - redundancy - truncation


def compute_nonzero_std_fraction(
    log_history: Sequence[Mapping[str, object]],
) -> float | None:
    """Compute the fraction of GRPO training steps with non-zero intra-group reward std."""
    stds: list[float] = []
    for entry in log_history:
        if not isinstance(entry, Mapping):
            continue
        for key in ("reward_std", "rewards/std", "reward/std"):
            raw = entry.get(key)
            if isinstance(raw, int | float) and not isinstance(raw, bool):
                stds.append(float(raw))
                break
    if not stds:
        return None
    return sum(1 for value in stds if value > 0.0) / len(stds)


@dataclass(frozen=True)
class SEALReplaySample:
    """Verifier-grounded failure replay example synthesized for Stage-2 RL/SFT mixing."""

    case_id: str
    failed_answer: str
    missing_checks: tuple[str, ...]
    diagnostic_prompt: str
    target_correction: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "case_id": self.case_id,
            "failed_answer": self.failed_answer,
            "missing_checks": list(self.missing_checks),
            "diagnostic_prompt": self.diagnostic_prompt,
            "target_correction": self.target_correction,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct a SEALReplaySample from a mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("seal_sample", "must be a JSON object")
        for key in ("case_id", "diagnostic_prompt", "target_correction"):
            val = data.get(key)
            if not isinstance(val, str) or not val.strip():
                raise SchemaValidationError(f"seal_sample.{key}", "must be a non-empty string")
        failed = data.get("failed_answer", "")
        if not isinstance(failed, str):
            raise SchemaValidationError("seal_sample.failed_answer", "must be a string")
        missing = data.get("missing_checks", [])
        if not isinstance(missing, list) or not all(isinstance(x, str) for x in missing):
            raise SchemaValidationError("seal_sample.missing_checks", "must be a list of strings")
        return cls(
            case_id=str(data["case_id"]),
            failed_answer=failed,
            missing_checks=tuple(missing),
            diagnostic_prompt=str(data["diagnostic_prompt"]),
            target_correction=str(data["target_correction"]),
        )


def build_seal_replay_batch(
    trajectories: Sequence[RolloutTrajectory],
    cases_by_id: Mapping[str, EvalCase],
) -> tuple[SEALReplaySample, ...]:
    """Convert failed rollouts into verifier-grounded diagnostic SEAL replay samples."""
    replay: list[SEALReplaySample] = []
    for traj in sorted(trajectories, key=lambda item: (item.seed, item.case_id)):
        if traj.passed:
            continue
        case = cases_by_id.get(traj.case_id)
        if case is None:
            continue
        lowered = traj.final_answer.lower()
        missing = tuple(check for check in case.checks if check.lower() not in lowered)
        if not missing and case.reference_answer.strip():
            missing = (case.reference_answer.strip(),)
        missing_str = ", ".join(missing) if missing else "expected domain verification checks"
        diagnostic_prompt = (
            f"{case.prompt}\n\n"
            f"Previous failed attempt missed required checks: {missing_str}. "
            "Explore distinct valid branches and satisfy every check."
        )
        target_correction = (
            case.reference_answer.strip()
            if case.reference_answer.strip()
            else f"Verify and include: {missing_str}"
        )
        replay.append(
            SEALReplaySample(
                case_id=case.case_id,
                failed_answer=traj.final_answer,
                missing_checks=missing,
                diagnostic_prompt=diagnostic_prompt,
                target_correction=target_correction,
            )
        )
    return tuple(replay)


@dataclass(frozen=True)
class RLTrainConfig:
    """Configuration for Stage-2 TRL MT-GRPO LoRA post-training."""

    base_model: ModelRef
    sft_adapter_dir: Path
    eval_path: Path
    output_dir: Path
    corpus_hash: str
    group_size: int = 8
    max_turns: int = 4
    max_completion_length: int = 1024
    use_shaped_reward: bool = True
    exploration_bonus_weight: float = 0.25
    redundant_retry_penalty: float = 0.15
    seal_replay_ratio: float = 0.25
    learning_rate: float = 5e-5
    num_steps: int = 100
    seed: int = 11
    dry_run: bool = False

    def validate(self) -> AdapterMetadata:
        """Validate RL config, pinned model ref, weights, and Stage-1 SFT adapter metadata."""
        validate_model_ref(self.base_model)
        if not self.corpus_hash.strip():
            raise SchemaValidationError("rl.corpus_hash", "must not be empty")
        if self.group_size < 2:
            raise SchemaValidationError("rl.group_size", "must be >= 2 for GRPO")
        if self.max_turns <= 0:
            raise SchemaValidationError("rl.max_turns", "must be > 0")
        if self.max_completion_length <= 0:
            raise SchemaValidationError("rl.max_completion_length", "must be > 0")
        if not 0.0 <= self.exploration_bonus_weight <= 1.0:
            raise SchemaValidationError("rl.exploration_bonus_weight", "must be in [0.0, 1.0]")
        if not 0.0 <= self.redundant_retry_penalty <= 1.0:
            raise SchemaValidationError("rl.redundant_retry_penalty", "must be in [0.0, 1.0]")
        if not 0.0 <= self.seal_replay_ratio <= 1.0:
            raise SchemaValidationError("rl.seal_replay_ratio", "must be in [0.0, 1.0]")
        if self.learning_rate <= 0.0:
            raise SchemaValidationError("rl.learning_rate", "must be > 0")
        if self.num_steps <= 0:
            raise SchemaValidationError("rl.num_steps", "must be > 0")

        meta_path = self.sft_adapter_dir / "adapter_meta.json"
        if not meta_path.is_file():
            raise SchemaValidationError(
                "rl.sft_adapter_dir",
                f"Stage-1 SFT adapter_meta.json not found in {self.sft_adapter_dir}",
            )
        decoded: object = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(decoded, Mapping):
            raise SchemaValidationError("rl.sft_adapter_dir", "adapter_meta.json must be object")
        return AdapterMetadata.from_dict(decoded)


@dataclass(frozen=True)
class RLAdapterMetadata:
    """Content-addressed metadata for an Arm 4 Stage-2 RL LoRA adapter."""

    adapter_id: str
    sft_adapter_id: str
    base_model_id: str
    base_revision: str
    corpus_hash: str
    seed: int
    group_size: int
    max_turns: int
    exploration_bonus_weight: float
    redundant_retry_penalty: float
    seal_replay_count: int
    dry_run: bool
    artifact_sha256: str
    adapter_dir: str
    nonzero_std_fraction: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "adapter_id": self.adapter_id,
            "sft_adapter_id": self.sft_adapter_id,
            "base_model_id": self.base_model_id,
            "base_revision": self.base_revision,
            "corpus_hash": self.corpus_hash,
            "seed": self.seed,
            "group_size": self.group_size,
            "max_turns": self.max_turns,
            "exploration_bonus_weight": self.exploration_bonus_weight,
            "redundant_retry_penalty": self.redundant_retry_penalty,
            "seal_replay_count": self.seal_replay_count,
            "dry_run": self.dry_run,
            "artifact_sha256": self.artifact_sha256,
            "adapter_dir": self.adapter_dir,
            "nonzero_std_fraction": self.nonzero_std_fraction,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct RLAdapterMetadata from a mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("rl_adapter_meta", "must be a JSON object")
        for key in (
            "adapter_id",
            "sft_adapter_id",
            "base_model_id",
            "base_revision",
            "corpus_hash",
            "artifact_sha256",
            "adapter_dir",
        ):
            val = data.get(key)
            if not isinstance(val, str) or not val.strip():
                raise SchemaValidationError(f"rl_adapter_meta.{key}", "must be a non-empty string")
        for key in ("seed", "group_size", "max_turns", "seal_replay_count"):
            val = data.get(key)
            if isinstance(val, bool) or not isinstance(val, int):
                raise SchemaValidationError(f"rl_adapter_meta.{key}", "must be an integer")
        for key in ("exploration_bonus_weight", "redundant_retry_penalty"):
            val = data.get(key)
            if isinstance(val, bool) or not isinstance(val, int | float):
                raise SchemaValidationError(f"rl_adapter_meta.{key}", "must be a float")
        dry_run = data.get("dry_run")
        if not isinstance(dry_run, bool):
            raise SchemaValidationError("rl_adapter_meta.dry_run", "must be a boolean")
        raw_nonzero = data.get("nonzero_std_fraction")
        nonzero_std_fraction: float | None
        if raw_nonzero is None:
            nonzero_std_fraction = None
        elif (
            isinstance(raw_nonzero, bool)
            or not isinstance(raw_nonzero, int | float)
            or not 0.0 <= float(raw_nonzero) <= 1.0
        ):
            raise SchemaValidationError(
                "rl_adapter_meta.nonzero_std_fraction",
                "must be a float in [0.0, 1.0] or null",
            )
        else:
            nonzero_std_fraction = float(raw_nonzero)
        return cls(
            adapter_id=str(data["adapter_id"]),
            sft_adapter_id=str(data["sft_adapter_id"]),
            base_model_id=str(data["base_model_id"]),
            base_revision=str(data["base_revision"]),
            corpus_hash=str(data["corpus_hash"]),
            seed=int(cast(int, data["seed"])),
            group_size=int(cast(int, data["group_size"])),
            max_turns=int(cast(int, data["max_turns"])),
            exploration_bonus_weight=float(cast(float, data["exploration_bonus_weight"])),
            redundant_retry_penalty=float(cast(float, data["redundant_retry_penalty"])),
            seal_replay_count=int(cast(int, data["seal_replay_count"])),
            dry_run=dry_run,
            artifact_sha256=str(data["artifact_sha256"]),
            adapter_dir=str(data["adapter_dir"]),
            nonzero_std_fraction=nonzero_std_fraction,
        )


def compute_rl_adapter_id(config: RLTrainConfig, sft_adapter_id: str) -> str:
    """Compute a deterministic content-addressed identifier for Stage-2 RL LoRA."""
    payload = {
        "sft_adapter_id": sft_adapter_id,
        "base_model_id": config.base_model.model_id,
        "base_revision": config.base_model.revision,
        "corpus_hash": config.corpus_hash,
        "group_size": config.group_size,
        "max_turns": config.max_turns,
        "max_completion_length": config.max_completion_length,
        "use_shaped_reward": config.use_shaped_reward,
        "exploration_bonus_weight": config.exploration_bonus_weight,
        "redundant_retry_penalty": config.redundant_retry_penalty,
        "seal_replay_ratio": config.seal_replay_ratio,
        "num_steps": config.num_steps,
        "seed": config.seed,
    }
    digest = hashlib.sha256(to_json(payload, indent=None).encode("utf-8")).hexdigest()
    return f"skill-lora-rl-{digest[:12]}"


def _hash_dir(directory: Path, *, exclude: frozenset[str] = frozenset()) -> str:
    hasher = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name in exclude:
            continue
        hasher.update(path.relative_to(directory).as_posix().encode("utf-8"))
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _train_rl_with_gpu_stack(
    config: RLTrainConfig,
    cases: Sequence[EvalCase],
    seal_samples: Sequence[SEALReplaySample],
    adapter_dir: Path,
) -> float | None:
    try:
        torch: Any = importlib.import_module("torch")
        transformers: Any = importlib.import_module("transformers")
        peft: Any = importlib.import_module("peft")
        trl: Any = importlib.import_module("trl")
        datasets_mod: Any = importlib.import_module("datasets")
    except ImportError as exc:
        raise RuntimeError(
            "Stage-2 RL training requires the `gpu` extra (`uv sync --extra gpu`). "
            "Pass dry_run=True / --dry-run for CPU validation."
        ) from exc

    torch.manual_seed(config.seed)
    rev_kwargs = {"revision": config.base_model.revision} if not config.base_model.is_local else {}
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model.model_id, **rev_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = transformers.AutoModelForCausalLM.from_pretrained(
        config.base_model.model_id,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        **rev_kwargs,
    )
    model = peft.PeftModel.from_pretrained(
        base_model,
        str(config.sft_adapter_dir),
        is_trainable=True,
    )

    tier_by_case_id = {case.case_id: case.metadata.get("tier", "read") for case in cases}
    prompts = [
        {
            "prompt": case.prompt,
            "checks": list(case.checks),
            "tier": case.metadata.get("tier", "read"),
        }
        for case in cases
    ]
    for sample in seal_samples:
        prompts.append(
            {
                "prompt": sample.diagnostic_prompt,
                "checks": list(sample.missing_checks),
                "tier": tier_by_case_id.get(sample.case_id, "read"),
            }
        )
    train_dataset = datasets_mod.Dataset.from_list(prompts)

    def reward_fn(
        completions: list[str],
        checks: list[list[str]],
        tier: list[str] | None = None,
        **_kwargs: object,
    ) -> list[float]:
        tiers = tier if tier is not None else ["read"] * len(completions)
        rewards: list[float] = []
        for completion, expected, case_tier in zip(completions, checks, tiers, strict=False):
            if config.use_shaped_reward:
                rewards.append(
                    compute_shaped_reward(
                        completion,
                        expected,
                        tier=case_tier,
                        max_turns=config.max_turns,
                        exploration_bonus_weight=config.exploration_bonus_weight,
                        redundant_retry_penalty=config.redundant_retry_penalty,
                        max_completion_chars=config.max_completion_length * 4,
                    )
                )
            else:
                lowered = completion.lower()
                outcome = (
                    1.0 if expected and all(chk.lower() in lowered for chk in expected) else 0.0
                )
                distinct_lines = len(
                    {line.strip() for line in completion.splitlines() if line.strip()}
                )
                bonus = config.exploration_bonus_weight * min(
                    1.0, distinct_lines / config.max_turns
                )
                rewards.append(outcome + bonus)
        return rewards

    grpo_config = trl.GRPOConfig(
        output_dir=str(adapter_dir / "checkpoints"),
        learning_rate=config.learning_rate,
        max_steps=config.num_steps,
        num_generations=config.group_size,
        max_completion_length=config.max_completion_length,
        seed=config.seed,
        bf16=bool(torch.cuda.is_available()),
        logging_steps=1,
        save_strategy="no",
        report_to=[],
    )
    trainer = trl.GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=grpo_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    log_history = getattr(getattr(trainer, "state", None), "log_history", ())
    return compute_nonzero_std_fraction(log_history)


def train_rl_orchestrator(
    config: RLTrainConfig,
    *,
    seal_samples: Sequence[SEALReplaySample] = (),
) -> RLAdapterMetadata:
    """Validate and run (or dry-run) Stage-2 MT-GRPO orchestration RL post-training."""
    sft_meta = config.validate()
    cases = load_eval_suite(config.eval_path)

    rl_adapter_id = compute_rl_adapter_id(config, sft_meta.adapter_id)
    adapter_dir = config.output_dir / rl_adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)

    if seal_samples:
        seal_lines = [to_json(item.to_dict(), indent=None) for item in seal_samples]
        (adapter_dir / "seal_replay.jsonl").write_text(
            "\n".join(seal_lines) + "\n",
            encoding="utf-8",
        )

    nonzero_std_fraction: float | None = None
    if config.dry_run:
        _LOGGER.info("Dry-run MT-GRPO RL config validated for adapter_id=%s", rl_adapter_id)
        rl_config_payload = {
            "rl_adapter_id": rl_adapter_id,
            "sft_adapter_id": sft_meta.adapter_id,
            "trainer": "MT-GRPO",
            "group_size": config.group_size,
            "max_turns": config.max_turns,
            "max_completion_length": config.max_completion_length,
            "use_shaped_reward": config.use_shaped_reward,
            "exploration_bonus_weight": config.exploration_bonus_weight,
            "redundant_retry_penalty": config.redundant_retry_penalty,
            "seal_replay_ratio": config.seal_replay_ratio,
            "num_eval_cases": len(cases),
            "seal_replay_count": len(seal_samples),
        }
        (adapter_dir / "rl_config.json").write_text(
            to_json(rl_config_payload, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        _LOGGER.info(
            "Starting Stage-2 MT-GRPO RL training for adapter_id=%s cases=%d seal=%d",
            rl_adapter_id,
            len(cases),
            len(seal_samples),
        )
        nonzero_std_fraction = _train_rl_with_gpu_stack(config, cases, seal_samples, adapter_dir)

    artifact_sha256 = _hash_dir(adapter_dir, exclude=frozenset({"rl_adapter_meta.json"}))
    meta = RLAdapterMetadata(
        adapter_id=rl_adapter_id,
        sft_adapter_id=sft_meta.adapter_id,
        base_model_id=config.base_model.model_id,
        base_revision=config.base_model.revision,
        corpus_hash=config.corpus_hash,
        seed=config.seed,
        group_size=config.group_size,
        max_turns=config.max_turns,
        exploration_bonus_weight=config.exploration_bonus_weight,
        redundant_retry_penalty=config.redundant_retry_penalty,
        seal_replay_count=len(seal_samples),
        dry_run=config.dry_run,
        artifact_sha256=artifact_sha256,
        adapter_dir=adapter_dir.as_posix(),
        nonzero_std_fraction=nonzero_std_fraction,
    )
    (adapter_dir / "rl_adapter_meta.json").write_text(
        to_json(meta.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return meta
