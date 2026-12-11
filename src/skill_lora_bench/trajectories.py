"""Teacher trajectory generation and JSONL dataset serialization for context distillation."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from skill_lora_bench.arm1 import evaluate_response, format_system_prompt
from skill_lora_bench.inference import InferenceRequest, InferenceTransport
from skill_lora_bench.models import (
    BenchmarkManifest,
    EvalCase,
    SchemaValidationError,
    SkillDoc,
    to_json,
)
from skill_lora_bench.security import redact_text, validate_model_ref

DEFAULT_MINIMAL_SYSTEM_PROMPT = (
    "You are an engineering assistant. Respond accurately and concisely using baked skill habits "
    "and active tool schemas without requiring full skill manuals in context."
)
_LEAK_TOKEN_RE = re.compile(
    r"\b(?:Bearer\s+(?!\[REDACTED\])\S+|sk-[A-Za-z0-9._-]{3,}|hf_[A-Za-z0-9_-]{3,})"
)


@dataclass(frozen=True)
class TrajectorySample:
    """Single passing context-distillation training pair."""

    case_id: str
    seed: int
    minimal_system_prompt: str
    user_prompt: str
    teacher_completion: str
    expected_skills: tuple[str, ...]
    passed: bool
    corpus_hash: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "case_id": self.case_id,
            "seed": self.seed,
            "minimal_system_prompt": self.minimal_system_prompt,
            "user_prompt": self.user_prompt,
            "teacher_completion": self.teacher_completion,
            "expected_skills": list(self.expected_skills),
            "passed": self.passed,
            "corpus_hash": self.corpus_hash,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct a TrajectorySample from a mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("trajectory", "must be a JSON object")
        for key in (
            "case_id",
            "minimal_system_prompt",
            "user_prompt",
            "teacher_completion",
            "corpus_hash",
        ):
            val = data.get(key)
            if not isinstance(val, str) or not val.strip():
                raise SchemaValidationError(f"trajectory.{key}", "must be a non-empty string")
        seed = data.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SchemaValidationError("trajectory.seed", "must be an integer")
        passed = data.get("passed")
        if not isinstance(passed, bool):
            raise SchemaValidationError("trajectory.passed", "must be a boolean")
        raw_skills = data.get("expected_skills")
        if not isinstance(raw_skills, list) or not all(
            isinstance(item, str) and item.strip() for item in raw_skills
        ):
            raise SchemaValidationError(
                "trajectory.expected_skills", "must be a list of non-empty strings"
            )
        return cls(
            case_id=str(data["case_id"]),
            seed=seed,
            minimal_system_prompt=str(data["minimal_system_prompt"]),
            user_prompt=str(data["user_prompt"]),
            teacher_completion=str(data["teacher_completion"]),
            expected_skills=tuple(raw_skills),
            passed=passed,
            corpus_hash=str(data["corpus_hash"]),
        )


@dataclass(frozen=True)
class TrajectoryDataset:
    """Generated context-distillation dataset paired with corpus metadata."""

    corpus_hash: str
    teacher_model: str
    teacher_revision: str
    samples: tuple[TrajectorySample, ...]
    skipped_failed: int
    total_attempted: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary dictionary."""
        return {
            "corpus_hash": self.corpus_hash,
            "teacher_model": self.teacher_model,
            "teacher_revision": self.teacher_revision,
            "num_samples": len(self.samples),
            "skipped_failed": self.skipped_failed,
            "total_attempted": self.total_attempted,
        }


def _assert_clean_text(text: str, *, field: str, secrets: tuple[str, ...]) -> str:
    if any(secret in text for secret in secrets if secret):
        raise ValueError(f"Explicit secret detected in {field}")
    redacted = redact_text(text, secrets)
    if _LEAK_TOKEN_RE.search(redacted) is not None:
        raise ValueError(f"Secret token pattern remained unredacted in {field}")
    return redacted


def generate_teacher_trajectories(
    manifest: BenchmarkManifest,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    teacher: InferenceTransport,
    *,
    tool_schemas: Sequence[dict[str, object]] = (),
    minimal_system_prompt: str = DEFAULT_MINIMAL_SYSTEM_PROMPT,
    output_path: Path | None = None,
    secrets: Iterable[str] = (),
) -> TrajectoryDataset:
    """Generate passing prompt-stripped distillation pairs from full-skill teacher rollouts."""
    validate_model_ref(manifest.model)
    if not minimal_system_prompt.strip():
        raise SchemaValidationError("minimal_system_prompt", "must not be empty")

    secret_tuple = tuple(secret for secret in secrets if secret)
    teacher_system_prompt = format_system_prompt(skills, tool_schemas)
    samples: list[TrajectorySample] = []
    skipped_failed = 0
    total_attempted = 0

    for seed in manifest.seeds:
        for case in cases:
            total_attempted += 1
            response = teacher.complete(
                InferenceRequest(
                    model=manifest.model.model_id,
                    system_prompt=teacher_system_prompt,
                    user_prompt=case.prompt,
                    seed=seed,
                    temperature=manifest.temperature,
                    max_tokens=manifest.max_tokens,
                )
            )
            passed = evaluate_response(case, response.text)
            if not passed:
                skipped_failed += 1
                continue

            clean_prompt = _assert_clean_text(
                case.prompt,
                field="trajectory.user_prompt",
                secrets=secret_tuple,
            )
            clean_completion = _assert_clean_text(
                response.text,
                field="trajectory.teacher_completion",
                secrets=secret_tuple,
            )
            samples.append(
                TrajectorySample(
                    case_id=case.case_id,
                    seed=seed,
                    minimal_system_prompt=minimal_system_prompt,
                    user_prompt=clean_prompt,
                    teacher_completion=clean_completion,
                    expected_skills=case.expected_skills,
                    passed=True,
                    corpus_hash=manifest.corpus_hash,
                )
            )

    samples.sort(key=lambda item: (item.seed, item.case_id))
    ordered_samples = tuple(samples)

    if output_path is not None:
        write_trajectories_jsonl(ordered_samples, output_path)

    return TrajectoryDataset(
        corpus_hash=manifest.corpus_hash,
        teacher_model=manifest.model.model_id,
        teacher_revision=manifest.model.revision,
        samples=ordered_samples,
        skipped_failed=skipped_failed,
        total_attempted=total_attempted,
    )


def write_trajectories_jsonl(samples: Sequence[TrajectorySample], output_path: Path) -> Path:
    """Write trajectory samples as deterministic JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [to_json(sample.to_dict(), indent=None) for sample in samples]
    content = "\n".join(lines) + ("\n" if lines else "")
    output_path.write_text(content, encoding="utf-8")
    return output_path


def load_trajectories_jsonl(path: Path) -> tuple[TrajectorySample, ...]:
    """Load and validate trajectory samples from a JSONL file."""
    if not path.is_file():
        raise SchemaValidationError("dataset_path", f"trajectory file not found: {path}")

    samples: list[TrajectorySample] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            decoded: object = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(
                f"dataset_path[{line_no}]", f"invalid JSON: {exc.msg}"
            ) from exc
        if not isinstance(decoded, Mapping):
            raise SchemaValidationError(f"dataset_path[{line_no}]", "must be a JSON object")
        samples.append(TrajectorySample.from_dict(decoded))

    if not samples:
        raise SchemaValidationError("dataset_path", "must contain at least one trajectory sample")
    return tuple(samples)
