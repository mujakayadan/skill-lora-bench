"""Fast multi-label neural & linear classifier router with recall-calibrated thresholding."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self, cast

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
    ModelRef,
    RunTrace,
    SchemaValidationError,
    SkillDoc,
    to_json,
)
from skill_lora_bench.orch_router import (
    TierName,
    _extract_expected_plugins,
    _hash_directory,
    _normalize_tier,
    _schema_tool_name,
    filter_schemas_by_tier,
)
from skill_lora_bench.router_client import RouteRequest, RouteResponse, RouterTransport
from skill_lora_bench.security import validate_model_ref

_LOGGER = logging.getLogger(__name__)

ClassifierBackend = Literal["linear", "encoder"]
VALID_CLASSIFIER_BACKENDS: tuple[ClassifierBackend, ...] = ("linear", "encoder")
DEFAULT_ENCODER_MODEL_ID = "BAAI/bge-small-en-v1.5"
DEFAULT_CLF_ARM_NAME = "clf-lora-hybrid"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _extract_ngrams(
    text: str,
    *,
    word_ngram_range: tuple[int, int] = (1, 2),
    char_ngram_range: tuple[int, int] = (3, 5),
) -> Counter[str]:
    """Extract deterministic word and character n-gram counts from text."""
    lowered = text.lower()
    tokens = _TOKEN_RE.findall(lowered)
    counts: Counter[str] = Counter()

    w_min, w_max = word_ngram_range
    n_tokens = len(tokens)
    for n in range(max(1, w_min), max(w_min, w_max) + 1):
        if n > n_tokens:
            break
        for i in range(n_tokens - n + 1):
            gram = " ".join(tokens[i : i + n])
            counts[f"w:{gram}"] += 1

    c_min, c_max = char_ngram_range
    if c_min > 0 and c_max >= c_min and tokens:
        padded = f" {' '.join(tokens)} "
        n_chars = len(padded)
        for n in range(c_min, c_max + 1):
            if n > n_chars:
                break
            for i in range(n_chars - n + 1):
                counts[f"c:{padded[i : i + n]}"] += 1

    return counts


@dataclass(frozen=True)
class ClassifierTrainingSample:
    """Single multi-label classification sample extracted from an EvalCase."""

    case_id: str
    query: str
    expected_plugins: tuple[str, ...]
    required_tier: TierName = "read"
    is_composite: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "case_id": self.case_id,
            "query": self.query,
            "expected_plugins": list(self.expected_plugins),
            "required_tier": self.required_tier,
            "is_composite": self.is_composite,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct a ClassifierTrainingSample from a mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("classifier_sample", "must be a JSON object")
        for key in ("case_id", "query"):
            val = data.get(key)
            if not isinstance(val, str) or not val.strip():
                raise SchemaValidationError(
                    f"classifier_sample.{key}", "must be a non-empty string"
                )
        raw_plugins = data.get("expected_plugins")
        if not isinstance(raw_plugins, list) or not all(
            isinstance(item, str) and item.strip() for item in raw_plugins
        ):
            raise SchemaValidationError(
                "classifier_sample.expected_plugins", "must be a list of non-empty strings"
            )
        plugins = tuple(sorted({item.strip() for item in raw_plugins}))
        raw_composite = data.get("is_composite", len(plugins) > 1)
        if not isinstance(raw_composite, bool):
            raise SchemaValidationError("classifier_sample.is_composite", "must be a boolean")
        return cls(
            case_id=str(data["case_id"]),
            query=str(data["query"]),
            expected_plugins=plugins,
            required_tier=_normalize_tier(data.get("required_tier"), default="read"),
            is_composite=raw_composite,
        )


def build_classifier_training_samples(
    cases: Sequence[EvalCase],
    *,
    plugin_by_skill: Mapping[str, str] | None = None,
) -> list[ClassifierTrainingSample]:
    """Build deterministic multi-label plugin classification samples from EvalCase records."""
    samples: list[ClassifierTrainingSample] = []
    for case in cases:
        expected_plugins = _extract_expected_plugins(case, plugin_by_skill=plugin_by_skill)
        required_tier = _normalize_tier(case.metadata.get("tier"), default="read")
        is_composite = (
            len(expected_plugins) > 1
            or case.metadata.get("category", "").strip().lower() == "composite"
            or case.metadata.get("composite", "").strip().lower() == "true"
        )
        samples.append(
            ClassifierTrainingSample(
                case_id=case.case_id,
                query=case.prompt,
                expected_plugins=expected_plugins,
                required_tier=required_tier,
                is_composite=is_composite,
            )
        )
    return samples


@dataclass(frozen=True)
class ClassifierRouterConfig:
    """Configuration for training and calibrating a multi-label plugin classifier router."""

    backend: ClassifierBackend = "linear"
    encoder_model_id: str = DEFAULT_ENCODER_MODEL_ID
    encoder_revision: str | None = None
    is_local_encoder: bool = False
    min_plugins: int = 1
    max_plugins: int = 3
    target_recall: float = 0.95
    default_threshold: float = 0.35
    validation_fraction: float = 0.2
    seed: int = 11
    # Linear (TF-IDF + L2 OvR logistic regression) hyperparameters
    word_ngram_range: tuple[int, int] = (1, 2)
    char_ngram_range: tuple[int, int] = (3, 5)
    l2_reg: float = 1e-3
    learning_rate: float = 0.15
    epochs: int = 120
    max_features: int = 4096
    # Encoder (PyTorch + transformers BCEWithLogitsLoss) hyperparameters
    encoder_learning_rate: float = 3e-5
    encoder_epochs: int = 5
    encoder_batch_size: int = 8
    encoder_max_length: int = 256
    pos_weight: float = 2.0

    def validate(self) -> None:
        """Validate classifier router hyperparameters and backend settings."""
        if self.backend not in VALID_CLASSIFIER_BACKENDS:
            raise SchemaValidationError(
                "classifier_router.backend",
                f"must be one of: {', '.join(VALID_CLASSIFIER_BACKENDS)}",
            )
        if self.backend == "encoder":
            if not self.encoder_model_id.strip():
                raise SchemaValidationError(
                    "classifier_router.encoder_model_id", "must not be empty"
                )
            if self.encoder_revision is not None:
                validate_model_ref(
                    ModelRef(
                        model_id=self.encoder_model_id,
                        revision=self.encoder_revision,
                        is_local=self.is_local_encoder,
                    )
                )
        if self.min_plugins < 0:
            raise SchemaValidationError("classifier_router.min_plugins", "must be >= 0")
        if self.max_plugins <= 0:
            raise SchemaValidationError("classifier_router.max_plugins", "must be > 0")
        if self.min_plugins > self.max_plugins:
            raise SchemaValidationError("classifier_router.min_plugins", "must be <= max_plugins")
        if not 0.0 <= self.target_recall <= 1.0:
            raise SchemaValidationError("classifier_router.target_recall", "must be in [0.0, 1.0]")
        if not 0.0 <= self.default_threshold <= 1.0:
            raise SchemaValidationError(
                "classifier_router.default_threshold", "must be in [0.0, 1.0]"
            )
        if not 0.0 <= self.validation_fraction < 1.0:
            raise SchemaValidationError(
                "classifier_router.validation_fraction", "must be in [0.0, 1.0)"
            )
        if self.word_ngram_range[0] < 1 or self.word_ngram_range[1] < self.word_ngram_range[0]:
            raise SchemaValidationError(
                "classifier_router.word_ngram_range", "must satisfy 1 <= min <= max"
            )
        if self.char_ngram_range[0] < 0 or self.char_ngram_range[1] < self.char_ngram_range[0]:
            raise SchemaValidationError(
                "classifier_router.char_ngram_range", "must satisfy 0 <= min <= max"
            )
        if self.l2_reg < 0.0:
            raise SchemaValidationError("classifier_router.l2_reg", "must be >= 0.0")
        if self.learning_rate <= 0.0:
            raise SchemaValidationError("classifier_router.learning_rate", "must be > 0.0")
        if self.epochs <= 0:
            raise SchemaValidationError("classifier_router.epochs", "must be > 0")
        if self.max_features <= 0:
            raise SchemaValidationError("classifier_router.max_features", "must be > 0")
        if self.encoder_learning_rate <= 0.0:
            raise SchemaValidationError("classifier_router.encoder_learning_rate", "must be > 0.0")
        if self.encoder_epochs <= 0:
            raise SchemaValidationError("classifier_router.encoder_epochs", "must be > 0")
        if self.encoder_batch_size <= 0:
            raise SchemaValidationError("classifier_router.encoder_batch_size", "must be > 0")
        if self.encoder_max_length <= 0:
            raise SchemaValidationError("classifier_router.encoder_max_length", "must be > 0")
        if self.pos_weight <= 0.0:
            raise SchemaValidationError("classifier_router.pos_weight", "must be > 0.0")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "backend": self.backend,
            "encoder_model_id": self.encoder_model_id,
            "encoder_revision": self.encoder_revision,
            "is_local_encoder": self.is_local_encoder,
            "min_plugins": self.min_plugins,
            "max_plugins": self.max_plugins,
            "target_recall": self.target_recall,
            "default_threshold": self.default_threshold,
            "validation_fraction": self.validation_fraction,
            "seed": self.seed,
            "word_ngram_range": list(self.word_ngram_range),
            "char_ngram_range": list(self.char_ngram_range),
            "l2_reg": self.l2_reg,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "max_features": self.max_features,
            "encoder_learning_rate": self.encoder_learning_rate,
            "encoder_epochs": self.encoder_epochs,
            "encoder_batch_size": self.encoder_batch_size,
            "encoder_max_length": self.encoder_max_length,
            "pos_weight": self.pos_weight,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct ClassifierRouterConfig from a mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("classifier_config", "must be a JSON object")
        backend_raw = data.get("backend", "linear")
        if backend_raw not in VALID_CLASSIFIER_BACKENDS:
            raise SchemaValidationError(
                "classifier_config.backend",
                f"must be one of: {', '.join(VALID_CLASSIFIER_BACKENDS)}",
            )
        word_range_raw = data.get("word_ngram_range", [1, 2])
        char_range_raw = data.get("char_ngram_range", [3, 5])
        if (
            not isinstance(word_range_raw, list | tuple)
            or len(word_range_raw) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in word_range_raw)
        ):
            raise SchemaValidationError(
                "classifier_config.word_ngram_range", "must be a 2-element int sequence"
            )
        if (
            not isinstance(char_range_raw, list | tuple)
            or len(char_range_raw) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in char_range_raw)
        ):
            raise SchemaValidationError(
                "classifier_config.char_ngram_range", "must be a 2-element int sequence"
            )
        encoder_revision_raw = data.get("encoder_revision")
        encoder_revision = str(encoder_revision_raw) if encoder_revision_raw is not None else None
        cfg = cls(
            backend=cast(ClassifierBackend, backend_raw),
            encoder_model_id=str(data.get("encoder_model_id", DEFAULT_ENCODER_MODEL_ID)),
            encoder_revision=encoder_revision,
            is_local_encoder=bool(data.get("is_local_encoder", False)),
            min_plugins=int(cast(int, data.get("min_plugins", 1))),
            max_plugins=int(cast(int, data.get("max_plugins", 3))),
            target_recall=float(cast(float, data.get("target_recall", 0.95))),
            default_threshold=float(cast(float, data.get("default_threshold", 0.35))),
            validation_fraction=float(cast(float, data.get("validation_fraction", 0.2))),
            seed=int(cast(int, data.get("seed", 11))),
            word_ngram_range=(int(word_range_raw[0]), int(word_range_raw[1])),
            char_ngram_range=(int(char_range_raw[0]), int(char_range_raw[1])),
            l2_reg=float(cast(float, data.get("l2_reg", 1e-3))),
            learning_rate=float(cast(float, data.get("learning_rate", 0.15))),
            epochs=int(cast(int, data.get("epochs", 120))),
            max_features=int(cast(int, data.get("max_features", 4096))),
            encoder_learning_rate=float(cast(float, data.get("encoder_learning_rate", 3e-5))),
            encoder_epochs=int(cast(int, data.get("encoder_epochs", 5))),
            encoder_batch_size=int(cast(int, data.get("encoder_batch_size", 8))),
            encoder_max_length=int(cast(int, data.get("encoder_max_length", 256))),
            pos_weight=float(cast(float, data.get("pos_weight", 2.0))),
        )
        cfg.validate()
        return cfg


@dataclass(frozen=True)
class CalibrationResult:
    """Validation metrics recorded when calibrating the multi-label decision threshold."""

    threshold: float
    val_micro_recall: float
    val_micro_precision: float
    val_micro_f1: float
    val_composite_recall: float
    avg_selected_plugins: float
    num_val_samples: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "threshold": self.threshold,
            "val_micro_recall": self.val_micro_recall,
            "val_micro_precision": self.val_micro_precision,
            "val_micro_f1": self.val_micro_f1,
            "val_composite_recall": self.val_composite_recall,
            "avg_selected_plugins": self.avg_selected_plugins,
            "num_val_samples": self.num_val_samples,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct CalibrationResult from a mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("calibration", "must be a JSON object")
        return cls(
            threshold=float(cast(float, data["threshold"])),
            val_micro_recall=float(cast(float, data["val_micro_recall"])),
            val_micro_precision=float(cast(float, data["val_micro_precision"])),
            val_micro_f1=float(cast(float, data["val_micro_f1"])),
            val_composite_recall=float(cast(float, data["val_composite_recall"])),
            avg_selected_plugins=float(cast(float, data["avg_selected_plugins"])),
            num_val_samples=int(cast(int, data["num_val_samples"])),
        )


@dataclass(frozen=True)
class ClassifierRouterMeta:
    """Metadata and provenance for a trained multi-label classifier router artifact."""

    router_id: str
    backend: ClassifierBackend
    labels: tuple[str, ...]
    calibrated_threshold: float
    min_plugins: int
    max_plugins: int
    target_recall: float
    num_train_samples: int
    num_val_samples: int
    calibration: CalibrationResult
    encoder_model_id: str | None
    seed: int
    artifact_sha256: str
    artifact_dir: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "router_id": self.router_id,
            "backend": self.backend,
            "labels": list(self.labels),
            "calibrated_threshold": self.calibrated_threshold,
            "min_plugins": self.min_plugins,
            "max_plugins": self.max_plugins,
            "target_recall": self.target_recall,
            "num_train_samples": self.num_train_samples,
            "num_val_samples": self.num_val_samples,
            "calibration": self.calibration.to_dict(),
            "encoder_model_id": self.encoder_model_id,
            "seed": self.seed,
            "artifact_sha256": self.artifact_sha256,
            "artifact_dir": self.artifact_dir,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct ClassifierRouterMeta from a mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("classifier_meta", "must be a JSON object")
        backend_raw = data.get("backend")
        if backend_raw not in VALID_CLASSIFIER_BACKENDS:
            raise SchemaValidationError(
                "classifier_meta.backend",
                f"must be one of: {', '.join(VALID_CLASSIFIER_BACKENDS)}",
            )
        raw_labels = data.get("labels")
        if not isinstance(raw_labels, list) or not all(
            isinstance(item, str) and item.strip() for item in raw_labels
        ):
            raise SchemaValidationError(
                "classifier_meta.labels", "must be a list of non-empty strings"
            )
        raw_cal = data.get("calibration")
        if not isinstance(raw_cal, Mapping):
            raise SchemaValidationError("classifier_meta.calibration", "must be a JSON object")
        encoder_id = data.get("encoder_model_id")
        return cls(
            router_id=str(data["router_id"]),
            backend=cast(ClassifierBackend, backend_raw),
            labels=tuple(str(item) for item in raw_labels),
            calibrated_threshold=float(cast(float, data["calibrated_threshold"])),
            min_plugins=int(cast(int, data["min_plugins"])),
            max_plugins=int(cast(int, data["max_plugins"])),
            target_recall=float(cast(float, data["target_recall"])),
            num_train_samples=int(cast(int, data["num_train_samples"])),
            num_val_samples=int(cast(int, data["num_val_samples"])),
            calibration=CalibrationResult.from_dict(cast(Mapping[str, object], raw_cal)),
            encoder_model_id=str(encoder_id) if encoder_id is not None else None,
            seed=int(cast(int, data["seed"])),
            artifact_sha256=str(data["artifact_sha256"]),
            artifact_dir=str(data["artifact_dir"]),
        )


@dataclass(frozen=True)
class ClassifierRouteResponse(RouteResponse):
    """RouteResponse enriched with classifier probabilities and calibrated threshold telemetry."""

    selected_plugins: tuple[str, ...] = ()
    probabilities: dict[str, float] = field(default_factory=dict)
    router_latency_ms: float = 0.0
    threshold: float = 0.35
    used_safety_floor: bool = False


def select_plugins_from_probabilities(
    probabilities: Mapping[str, float],
    *,
    threshold: float,
    min_plugins: int = 1,
    max_plugins: int = 3,
    allowed_plugins: Collection[str] | None = None,
) -> tuple[tuple[str, ...], bool]:
    """Select plugins using calibrated threshold plus top-k safety floor and cap."""
    allowed_set = set(allowed_plugins) if allowed_plugins is not None else None
    ranked = [
        (float(prob), plugin)
        for plugin, prob in probabilities.items()
        if allowed_set is None or plugin in allowed_set
    ]
    ranked.sort(key=lambda item: (-item[0], item[1]))
    if not ranked or max_plugins <= 0:
        return (), False

    above = [plugin for prob, plugin in ranked if prob >= threshold]
    used_safety_floor = False
    effective_min = min(max(0, min_plugins), max_plugins, len(ranked))
    if len(above) < effective_min:
        used_safety_floor = True
        selected = [plugin for _, plugin in ranked[:effective_min]]
    else:
        selected = above[:max_plugins]
    return tuple(selected), used_safety_floor


def calibrate_threshold(
    val_probabilities: Sequence[Mapping[str, float]],
    val_samples: Sequence[ClassifierTrainingSample],
    *,
    target_recall: float = 0.95,
    min_plugins: int = 1,
    max_plugins: int = 3,
    default_threshold: float = 0.35,
) -> CalibrationResult:
    """Tune decision threshold on validation split to meet target recall with high precision."""
    if not val_probabilities or not val_samples:
        return CalibrationResult(
            threshold=default_threshold,
            val_micro_recall=0.0,
            val_micro_precision=0.0,
            val_micro_f1=0.0,
            val_composite_recall=0.0,
            avg_selected_plugins=0.0,
            num_val_samples=0,
        )
    if len(val_probabilities) != len(val_samples):
        raise ValueError("val_probabilities and val_samples must have the same length")

    # Build a deterministic candidate threshold grid combining uniform steps and observed probs.
    candidate_set: set[float] = {round(0.05 + 0.02 * i, 4) for i in range(46)}
    for probs in val_probabilities:
        for p in probs.values():
            clamped = round(min(0.95, max(0.05, float(p))), 4)
            candidate_set.add(clamped)
    candidates = sorted(candidate_set, reverse=True)

    evaluated: list[CalibrationResult] = []
    for threshold in candidates:
        tp = 0
        pred_total = 0
        truth_total = 0
        comp_tp = 0
        comp_truth_total = 0

        for probs, sample in zip(val_probabilities, val_samples, strict=True):
            selected, _ = select_plugins_from_probabilities(
                probs,
                threshold=threshold,
                min_plugins=min_plugins,
                max_plugins=max_plugins,
            )
            pred_set = set(selected)
            truth_set = set(sample.expected_plugins)
            hits = len(pred_set & truth_set)
            tp += hits
            pred_total += len(pred_set)
            truth_total += len(truth_set)
            if sample.is_composite or len(truth_set) > 1:
                comp_tp += hits
                comp_truth_total += len(truth_set)

        micro_recall = (tp / truth_total) if truth_total > 0 else 1.0
        micro_precision = (tp / pred_total) if pred_total > 0 else 1.0
        micro_f1 = (
            (2.0 * micro_precision * micro_recall / (micro_precision + micro_recall))
            if (micro_precision + micro_recall) > 0.0
            else 0.0
        )
        comp_recall = (comp_tp / comp_truth_total) if comp_truth_total > 0 else micro_recall
        avg_selected = pred_total / len(val_samples)

        evaluated.append(
            CalibrationResult(
                threshold=threshold,
                val_micro_recall=round(micro_recall, 6),
                val_micro_precision=round(micro_precision, 6),
                val_micro_f1=round(micro_f1, 6),
                val_composite_recall=round(comp_recall, 6),
                avg_selected_plugins=round(avg_selected, 4),
                num_val_samples=len(val_samples),
            )
        )

    feasible = [
        res
        for res in evaluated
        if res.val_micro_recall >= target_recall and res.val_composite_recall >= target_recall
    ]
    if feasible:
        # Maximize F1, then prefer lower average plugins and higher threshold (tighter gate).
        return max(
            feasible,
            key=lambda r: (r.val_micro_f1, -r.avg_selected_plugins, r.threshold),
        )

    # Fallback: maximize worst-case recall across overall/composite, then F1, then threshold.
    return max(
        evaluated,
        key=lambda r: (
            min(r.val_micro_recall, r.val_composite_recall),
            r.val_micro_f1,
            -r.avg_selected_plugins,
            r.threshold,
        ),
    )


def _deterministic_train_val_split(
    samples: Sequence[ClassifierTrainingSample],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[ClassifierTrainingSample], list[ClassifierTrainingSample]]:
    """Split samples deterministically while preserving composite and label-set coverage."""
    n_total = len(samples)
    if validation_fraction <= 0.0 or n_total < 5:
        return list(samples), list(samples)

    groups: dict[tuple[str, ...], list[ClassifierTrainingSample]] = {}
    for sample in samples:
        groups.setdefault(sample.expected_plugins, []).append(sample)

    train: list[ClassifierTrainingSample] = []
    val: list[ClassifierTrainingSample] = []
    for label_key in sorted(groups):
        bucket = sorted(
            groups[label_key],
            key=lambda s: hashlib.sha256(f"{seed}:{s.case_id}".encode()).hexdigest(),
        )
        if len(bucket) == 1:
            train.append(bucket[0])
            continue
        n_val = max(1, round(len(bucket) * validation_fraction))
        if n_val >= len(bucket):
            n_val = len(bucket) - 1
        val.extend(bucket[:n_val])
        train.extend(bucket[n_val:])

    if not val:
        return list(samples), list(samples)
    return train, val


class _LinearOvRBackend:
    """Pure-Python TF-IDF char/word n-gram + L2-regularized one-vs-rest logistic regression."""

    def __init__(
        self,
        *,
        labels: tuple[str, ...],
        vocab: dict[str, int],
        idf: list[float],
        weights: list[list[float]],
        biases: list[float],
        word_ngram_range: tuple[int, int],
        char_ngram_range: tuple[int, int],
    ) -> None:
        self.labels = labels
        self.vocab = vocab
        self.idf = idf
        self.weights = weights
        self.biases = biases
        self.word_ngram_range = word_ngram_range
        self.char_ngram_range = char_ngram_range

    def _vectorize(self, text: str) -> list[tuple[int, float]]:
        counts = _extract_ngrams(
            text,
            word_ngram_range=self.word_ngram_range,
            char_ngram_range=self.char_ngram_range,
        )
        vec: list[tuple[int, float]] = []
        norm_sq = 0.0
        vocab = self.vocab
        idf = self.idf
        for gram, count in counts.items():
            idx = vocab.get(gram)
            if idx is None:
                continue
            val = (1.0 + math.log(count)) * idf[idx]
            vec.append((idx, val))
            norm_sq += val * val
        if norm_sq <= 0.0:
            return []
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return [(idx, val * inv_norm) for idx, val in vec]

    def predict_probabilities(self, query: str) -> dict[str, float]:
        """Compute per-plugin probabilities for a single query."""
        vec = self._vectorize(query)
        result: dict[str, float] = {}
        for label, w, b in zip(self.labels, self.weights, self.biases, strict=True):
            logit = b
            for idx, val in vec:
                logit += w[idx] * val
            result[label] = _sigmoid(logit)
        return result

    @classmethod
    def fit(
        cls,
        samples: Sequence[ClassifierTrainingSample],
        labels: tuple[str, ...],
        config: ClassifierRouterConfig,
    ) -> _LinearOvRBackend:
        """Fit TF-IDF vocabulary and L2-regularized one-vs-rest logistic regression."""
        doc_counters = [
            _extract_ngrams(
                sample.query,
                word_ngram_range=config.word_ngram_range,
                char_ngram_range=config.char_ngram_range,
            )
            for sample in samples
        ]
        df: Counter[str] = Counter()
        for counts in doc_counters:
            for gram in counts:
                df[gram] += 1

        ranked_grams = sorted(df.items(), key=lambda item: (-item[1], item[0]))
        kept = ranked_grams[: config.max_features]
        vocab: dict[str, int] = {gram: idx for idx, (gram, _) in enumerate(kept)}
        n_docs = len(samples)
        idf = [math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for _, freq in kept]

        # Precompute L2-normalized sparse TF-IDF vectors for training samples.
        vectors: list[list[tuple[int, float]]] = []
        active_indices_set: set[int] = set()
        for counts in doc_counters:
            vec: list[tuple[int, float]] = []
            norm_sq = 0.0
            for gram, count in counts.items():
                idx = vocab.get(gram)
                if idx is None:
                    continue
                val = (1.0 + math.log(count)) * idf[idx]
                vec.append((idx, val))
                norm_sq += val * val
                active_indices_set.add(idx)
            if norm_sq > 0.0:
                inv_norm = 1.0 / math.sqrt(norm_sq)
                vectors.append([(idx, val * inv_norm) for idx, val in vec])
            else:
                vectors.append([])

        n_features = len(vocab)
        active_indices = sorted(active_indices_set)
        inv_n = 1.0 / max(1, n_docs)
        l2_reg = config.l2_reg
        lr = config.learning_rate
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8

        weights: list[list[float]] = []
        biases: list[float] = []

        for label in labels:
            y = [1.0 if label in sample.expected_plugins else 0.0 for sample in samples]
            pos_count = sum(y)
            prior = min(0.99, max(0.01, pos_count * inv_n))
            b = math.log(prior / (1.0 - prior))
            w = [0.0] * n_features

            # Deterministic full-batch Adam for fast, smooth convergence on sparse TF-IDF.
            m_w = [0.0] * n_features
            v_w = [0.0] * n_features
            m_b = 0.0
            v_b = 0.0

            for step in range(1, config.epochs + 1):
                grad_w: dict[int, float] = {}
                grad_b = 0.0
                for vec, target in zip(vectors, y, strict=True):
                    logit = b
                    for idx, val in vec:
                        logit += w[idx] * val
                    err = (_sigmoid(logit) - target) * inv_n
                    grad_b += err
                    for idx, val in vec:
                        grad_w[idx] = grad_w.get(idx, 0.0) + err * val

                b1_corr = 1.0 - beta1**step
                b2_corr = 1.0 - beta2**step

                m_b = beta1 * m_b + (1.0 - beta1) * grad_b
                v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)
                b -= lr * (m_b / b1_corr) / (math.sqrt(v_b / b2_corr) + eps)

                for idx in active_indices:
                    g = grad_w.get(idx, 0.0) + l2_reg * w[idx]
                    m_val = beta1 * m_w[idx] + (1.0 - beta1) * g
                    v_val = beta2 * v_w[idx] + (1.0 - beta2) * (g * g)
                    m_w[idx] = m_val
                    v_w[idx] = v_val
                    w[idx] -= lr * (m_val / b1_corr) / (math.sqrt(v_val / b2_corr) + eps)

            weights.append(w)
            biases.append(b)

        return cls(
            labels=labels,
            vocab=vocab,
            idf=idf,
            weights=weights,
            biases=biases,
            word_ngram_range=config.word_ngram_range,
            char_ngram_range=config.char_ngram_range,
        )

    def save(self, directory: Path) -> None:
        """Persist linear model weights and vocabulary as deterministic JSON."""
        payload: dict[str, object] = {
            "labels": list(self.labels),
            "vocab": self.vocab,
            "idf": [round(v, 8) for v in self.idf],
            "weights": [[round(v, 8) for v in row] for row in self.weights],
            "biases": [round(v, 8) for v in self.biases],
            "word_ngram_range": list(self.word_ngram_range),
            "char_ngram_range": list(self.char_ngram_range),
        }
        (directory / "linear_weights.json").write_text(
            json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> _LinearOvRBackend:
        """Load persisted linear model weights and vocabulary from directory."""
        raw = json.loads((directory / "linear_weights.json").read_text(encoding="utf-8"))
        return cls(
            labels=tuple(str(item) for item in raw["labels"]),
            vocab={str(k): int(v) for k, v in raw["vocab"].items()},
            idf=[float(v) for v in raw["idf"]],
            weights=[[float(v) for v in row] for row in raw["weights"]],
            biases=[float(v) for v in raw["biases"]],
            word_ngram_range=(int(raw["word_ngram_range"][0]), int(raw["word_ngram_range"][1])),
            char_ngram_range=(int(raw["char_ngram_range"][0]), int(raw["char_ngram_range"][1])),
        )


class _EncoderClassifierBackend:
    """Compact PyTorch/transformers multi-label encoder classifier (BGE / DeBERTa)."""

    def __init__(
        self,
        *,
        labels: tuple[str, ...],
        model: Any,
        tokenizer: Any,
        torch_mod: Any,
        device: str,
        max_length: int,
    ) -> None:
        self.labels = labels
        self._model = model
        self._tokenizer = tokenizer
        self._torch = torch_mod
        self._device = device
        self._max_length = max_length

    @staticmethod
    def _import_gpu_stack() -> tuple[Any, Any]:
        try:
            torch_mod: Any = importlib.import_module("torch")
            transformers_mod: Any = importlib.import_module("transformers")
        except ImportError as exc:
            raise RuntimeError(
                "Encoder classifier backend requires the `gpu` extra (`uv sync --extra gpu`). "
                "Use backend='linear' for zero-dependency CPU training and inference."
            ) from exc
        return torch_mod, transformers_mod

    @classmethod
    def fit(
        cls,
        samples: Sequence[ClassifierTrainingSample],
        labels: tuple[str, ...],
        config: ClassifierRouterConfig,
    ) -> _EncoderClassifierBackend:
        """Fine-tune a compact encoder with BCEWithLogitsLoss for multi-label routing."""
        torch_mod, transformers_mod = cls._import_gpu_stack()
        torch_mod.manual_seed(config.seed)
        device = "cuda" if torch_mod.cuda.is_available() else "cpu"

        hub_kwargs: dict[str, object] = {}
        if config.encoder_revision and not config.is_local_encoder:
            hub_kwargs["revision"] = config.encoder_revision

        tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
            config.encoder_model_id,
            **hub_kwargs,
        )
        label2id = {label: idx for idx, label in enumerate(labels)}
        id2label = {idx: label for idx, label in enumerate(labels)}
        model = transformers_mod.AutoModelForSequenceClassification.from_pretrained(
            config.encoder_model_id,
            num_labels=len(labels),
            problem_type="multi_label_classification",
            id2label=id2label,
            label2id=label2id,
            **hub_kwargs,
        )
        model.to(device)
        model.train()

        pos_weight_tensor = torch_mod.full(
            (len(labels),),
            float(config.pos_weight),
            dtype=torch_mod.float32,
            device=device,
        )
        loss_fn = torch_mod.nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        optimizer = torch_mod.optim.AdamW(model.parameters(), lr=config.encoder_learning_rate)

        texts = [sample.query for sample in samples]
        targets = [
            [1.0 if label in sample.expected_plugins else 0.0 for label in labels]
            for sample in samples
        ]

        n_samples = len(samples)
        batch_size = max(1, config.encoder_batch_size)
        for _epoch in range(config.encoder_epochs):
            for start in range(0, n_samples, batch_size):
                batch_texts = texts[start : start + batch_size]
                batch_targets = torch_mod.tensor(
                    targets[start : start + batch_size],
                    dtype=torch_mod.float32,
                    device=device,
                )
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=config.encoder_max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                optimizer.zero_grad()
                outputs = model(**encoded)
                loss = loss_fn(outputs.logits, batch_targets)
                loss.backward()
                optimizer.step()

        model.eval()
        return cls(
            labels=labels,
            model=model,
            tokenizer=tokenizer,
            torch_mod=torch_mod,
            device=device,
            max_length=config.encoder_max_length,
        )

    def predict_probabilities(self, query: str) -> dict[str, float]:
        """Run single-query forward pass and return sigmoid probabilities per plugin."""
        encoded = self._tokenizer(
            [query],
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self._device) for k, v in encoded.items()}
        with self._torch.no_grad():
            logits = self._model(**encoded).logits[0]
            probs = self._torch.sigmoid(logits).detach().cpu().tolist()
        return {label: float(prob) for label, prob in zip(self.labels, probs, strict=True)}

    def save(self, directory: Path) -> None:
        """Save encoder weights and tokenizer to directory/encoder."""
        encoder_dir = directory / "encoder"
        encoder_dir.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(encoder_dir))
        self._tokenizer.save_pretrained(str(encoder_dir))

    @classmethod
    def load(
        cls,
        directory: Path,
        *,
        labels: tuple[str, ...],
        max_length: int = 256,
    ) -> _EncoderClassifierBackend:
        """Load a fine-tuned encoder classifier from directory/encoder."""
        torch_mod, transformers_mod = cls._import_gpu_stack()
        encoder_dir = directory / "encoder"
        device = "cuda" if torch_mod.cuda.is_available() else "cpu"
        tokenizer = transformers_mod.AutoTokenizer.from_pretrained(str(encoder_dir))
        model = transformers_mod.AutoModelForSequenceClassification.from_pretrained(
            str(encoder_dir)
        )
        model.to(device)
        model.eval()
        return cls(
            labels=labels,
            model=model,
            tokenizer=tokenizer,
            torch_mod=torch_mod,
            device=device,
            max_length=max_length,
        )


class MultiLabelPluginClassifier:
    """Multi-label plugin classifier supporting linear (CPU) and encoder (GPU) backends."""

    def __init__(
        self,
        *,
        config: ClassifierRouterConfig,
        labels: tuple[str, ...],
        backend_impl: _LinearOvRBackend | _EncoderClassifierBackend,
        calibration: CalibrationResult,
    ) -> None:
        self._config = config
        self._labels = labels
        self._backend_impl = backend_impl
        self._calibration = calibration

    @property
    def config(self) -> ClassifierRouterConfig:
        """Return the classifier configuration."""
        return self._config

    @property
    def backend(self) -> ClassifierBackend:
        """Return the active classifier backend name."""
        return self._config.backend

    @property
    def labels(self) -> tuple[str, ...]:
        """Return the sorted plugin class labels."""
        return self._labels

    @property
    def calibration(self) -> CalibrationResult:
        """Return the validation threshold calibration metrics."""
        return self._calibration

    @property
    def calibrated_threshold(self) -> float:
        """Return the recall-calibrated probability threshold."""
        return self._calibration.threshold

    def predict_probabilities(self, query: str) -> dict[str, float]:
        """Return per-plugin activation probabilities for the given query."""
        return self._backend_impl.predict_probabilities(query)

    def predict(
        self,
        query: str,
        *,
        threshold: float | None = None,
        min_plugins: int | None = None,
        max_plugins: int | None = None,
        allowed_plugins: Collection[str] | None = None,
    ) -> tuple[tuple[str, ...], dict[str, float], float, bool]:
        """Predict selected plugins, probabilities, latency_ms, and safety-floor flag."""
        start = time.perf_counter()
        probs = self.predict_probabilities(query)
        eff_threshold = self.calibrated_threshold if threshold is None else threshold
        eff_min = self._config.min_plugins if min_plugins is None else min_plugins
        eff_max = self._config.max_plugins if max_plugins is None else max_plugins
        selected, used_floor = select_plugins_from_probabilities(
            probs,
            threshold=eff_threshold,
            min_plugins=eff_min,
            max_plugins=eff_max,
            allowed_plugins=allowed_plugins,
        )
        latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        return selected, probs, latency_ms, used_floor

    @classmethod
    def fit(
        cls,
        train_samples: Sequence[ClassifierTrainingSample],
        *,
        val_samples: Sequence[ClassifierTrainingSample] | None = None,
        config: ClassifierRouterConfig | None = None,
    ) -> MultiLabelPluginClassifier:
        """Train the classifier backend and calibrate its threshold on validation samples."""
        cfg = config if config is not None else ClassifierRouterConfig()
        cfg.validate()
        if not train_samples:
            raise SchemaValidationError(
                "classifier_router.samples", "must contain at least one training sample"
            )

        if val_samples is None:
            fit_samples, cal_samples = _deterministic_train_val_split(
                train_samples,
                validation_fraction=cfg.validation_fraction,
                seed=cfg.seed,
            )
        else:
            fit_samples = list(train_samples)
            cal_samples = list(val_samples) if val_samples else list(train_samples)

        label_set = {
            plugin
            for sample in (*fit_samples, *cal_samples)
            for plugin in sample.expected_plugins
            if plugin.strip()
        }
        if not label_set:
            raise SchemaValidationError(
                "classifier_router.labels", "training samples must define at least one plugin"
            )
        labels = tuple(sorted(label_set))

        backend_impl: _LinearOvRBackend | _EncoderClassifierBackend
        if cfg.backend == "linear":
            backend_impl = _LinearOvRBackend.fit(fit_samples, labels, cfg)
        else:
            backend_impl = _EncoderClassifierBackend.fit(fit_samples, labels, cfg)

        val_probs = [backend_impl.predict_probabilities(sample.query) for sample in cal_samples]
        calibration = calibrate_threshold(
            val_probs,
            cal_samples,
            target_recall=cfg.target_recall,
            min_plugins=cfg.min_plugins,
            max_plugins=cfg.max_plugins,
            default_threshold=cfg.default_threshold,
        )
        return cls(
            config=cfg,
            labels=labels,
            backend_impl=backend_impl,
            calibration=calibration,
        )

    def save(
        self,
        directory: Path,
        *,
        num_train_samples: int = 0,
    ) -> ClassifierRouterMeta:
        """Save weights, label map, config, and calibrated threshold to a local directory."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "classifier_config.json").write_text(
            to_json(self._config.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        label_map_payload: dict[str, object] = {
            "labels": list(self._labels),
            "label2id": {label: idx for idx, label in enumerate(self._labels)},
            "id2label": {str(idx): label for idx, label in enumerate(self._labels)},
        }
        (directory / "label_map.json").write_text(
            to_json(label_map_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        (directory / "calibration.json").write_text(
            to_json(self._calibration.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        self._backend_impl.save(directory)

        artifact_sha256 = _hash_directory(directory, exclude=frozenset({"classifier_meta.json"}))
        router_id = f"clf-{self._config.backend}-{artifact_sha256[:12]}"
        meta = ClassifierRouterMeta(
            router_id=router_id,
            backend=self._config.backend,
            labels=self._labels,
            calibrated_threshold=self._calibration.threshold,
            min_plugins=self._config.min_plugins,
            max_plugins=self._config.max_plugins,
            target_recall=self._config.target_recall,
            num_train_samples=num_train_samples,
            num_val_samples=self._calibration.num_val_samples,
            calibration=self._calibration,
            encoder_model_id=(
                self._config.encoder_model_id if self._config.backend == "encoder" else None
            ),
            seed=self._config.seed,
            artifact_sha256=artifact_sha256,
            artifact_dir=directory.as_posix(),
        )
        (directory / "classifier_meta.json").write_text(
            to_json(meta.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        return meta

    @classmethod
    def load(cls, directory: Path) -> MultiLabelPluginClassifier:
        """Load a saved multi-label plugin classifier from a local directory."""
        if not directory.is_dir():
            raise FileNotFoundError(f"Classifier router directory not found: {directory}")
        config_raw = json.loads((directory / "classifier_config.json").read_text(encoding="utf-8"))
        config = ClassifierRouterConfig.from_dict(config_raw)
        label_map_raw = json.loads((directory / "label_map.json").read_text(encoding="utf-8"))
        labels = tuple(str(item) for item in label_map_raw["labels"])
        calibration_raw = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
        calibration = CalibrationResult.from_dict(calibration_raw)

        backend_impl: _LinearOvRBackend | _EncoderClassifierBackend
        if config.backend == "linear":
            backend_impl = _LinearOvRBackend.load(directory)
        else:
            backend_impl = _EncoderClassifierBackend.load(
                directory,
                labels=labels,
                max_length=config.encoder_max_length,
            )
        return cls(
            config=config,
            labels=labels,
            backend_impl=backend_impl,
            calibration=calibration,
        )


def train_classifier_router(
    cases: Sequence[EvalCase],
    *,
    config: ClassifierRouterConfig | None = None,
    val_cases: Sequence[EvalCase] | None = None,
    plugin_by_skill: Mapping[str, str] | None = None,
    output_dir: Path | None = None,
) -> tuple[MultiLabelPluginClassifier, ClassifierRouterMeta | None]:
    """Train and recall-calibrate a MultiLabelPluginClassifier from EvalCase records."""
    train_samples = build_classifier_training_samples(cases, plugin_by_skill=plugin_by_skill)
    val_samples = (
        build_classifier_training_samples(val_cases, plugin_by_skill=plugin_by_skill)
        if val_cases is not None
        else None
    )
    classifier = MultiLabelPluginClassifier.fit(
        train_samples,
        val_samples=val_samples,
        config=config,
    )
    meta: ClassifierRouterMeta | None = None
    if output_dir is not None:
        meta = classifier.save(output_dir, num_train_samples=len(train_samples))
    return classifier, meta


class ClassifierRouterClient:
    """Drop-in fast multi-label classifier router implementing RouterTransport."""

    def __init__(
        self,
        classifier: MultiLabelPluginClassifier,
        *,
        skills: Sequence[SkillDoc] = (),
        tool_schemas: Sequence[dict[str, object]] = (),
        available_plugins: Sequence[str] | None = None,
        use_calibrated_threshold: bool = True,
    ) -> None:
        self._classifier = classifier
        self._skills = tuple(skills)
        self._tool_schemas = tuple(dict(schema) for schema in tool_schemas)
        self._use_calibrated_threshold = use_calibrated_threshold

        inferred_plugins: set[str] = set(classifier.labels)
        for skill in self._skills:
            if skill.plugin.strip():
                inferred_plugins.add(skill.plugin.strip())
        for schema in self._tool_schemas:
            plugin_val = schema.get("plugin")
            if isinstance(plugin_val, str) and plugin_val.strip():
                inferred_plugins.add(plugin_val.strip())
        if available_plugins is not None:
            inferred_plugins = {p.strip() for p in available_plugins if p.strip()}

        self._available_plugins: tuple[str, ...] = tuple(sorted(inferred_plugins))

    @classmethod
    def from_dir(
        cls,
        artifact_dir: Path,
        *,
        skills: Sequence[SkillDoc] = (),
        tool_schemas: Sequence[dict[str, object]] = (),
        available_plugins: Sequence[str] | None = None,
        use_calibrated_threshold: bool = True,
    ) -> ClassifierRouterClient:
        """Load a saved MultiLabelPluginClassifier and wrap it in ClassifierRouterClient."""
        classifier = MultiLabelPluginClassifier.load(artifact_dir)
        return cls(
            classifier,
            skills=skills,
            tool_schemas=tool_schemas,
            available_plugins=available_plugins,
            use_calibrated_threshold=use_calibrated_threshold,
        )

    @property
    def classifier(self) -> MultiLabelPluginClassifier:
        """Return the underlying MultiLabelPluginClassifier."""
        return self._classifier

    def _select_gated_schemas(
        self,
        activated_plugins: Sequence[str],
        *,
        include_write: bool,
        include_privileged: bool,
        top_k_tools: int,
    ) -> list[dict[str, object]]:
        if not activated_plugins or top_k_tools <= 0:
            return []
        plugin_set = set(activated_plugins)
        matched: list[dict[str, object]] = []
        for schema in self._tool_schemas:
            plugin_val = schema.get("plugin")
            if not isinstance(plugin_val, str) or not plugin_val.strip():
                continue
            plugin_name = plugin_val.strip()
            if plugin_name in plugin_set or any(
                expert.startswith(f"{plugin_name}-") for expert in plugin_set
            ):
                matched.append(schema)

        gated = filter_schemas_by_tier(
            matched,
            include_write=include_write,
            include_privileged=include_privileged,
        )
        return gated[:top_k_tools]

    def route(
        self,
        request: RouteRequest | str | None = None,
        *,
        query: str | None = None,
        top_k_experts: int | None = None,
        top_k_tools: int = 12,
        threshold: float | None = None,
        min_plugins: int | None = None,
        include_write: bool = False,
        include_privileged: bool = False,
    ) -> ClassifierRouteResponse:
        """Route a query or RouteRequest with exact perf_counter latency and tier gating."""
        if isinstance(request, RouteRequest):
            resolved_query = request.query
            resolved_max = request.top_k_experts if top_k_experts is None else top_k_experts
            resolved_tools = request.top_k_tools
            resolved_include_write = request.include_write
            resolved_include_priv = request.include_privileged
            if threshold is not None:
                resolved_threshold = threshold
            elif self._use_calibrated_threshold:
                resolved_threshold = self._classifier.calibrated_threshold
            else:
                resolved_threshold = request.threshold
        else:
            raw_query = request if isinstance(request, str) else query
            if raw_query is None:
                raise SchemaValidationError(
                    "route.query", "must provide either a RouteRequest or query string"
                )
            resolved_query = raw_query
            resolved_max = (
                self._classifier.config.max_plugins if top_k_experts is None else top_k_experts
            )
            resolved_tools = top_k_tools
            resolved_include_write = include_write
            resolved_include_priv = include_privileged
            resolved_threshold = (
                self._classifier.calibrated_threshold if threshold is None else threshold
            )

        selected_plugins, probabilities, latency_ms, used_floor = self._classifier.predict(
            resolved_query,
            threshold=resolved_threshold,
            min_plugins=min_plugins,
            max_plugins=resolved_max,
            allowed_plugins=self._available_plugins or None,
        )
        gated_schemas = self._select_gated_schemas(
            selected_plugins,
            include_write=resolved_include_write,
            include_privileged=resolved_include_priv,
            top_k_tools=resolved_tools,
        )
        activated_tools = tuple(
            name for schema in gated_schemas if (name := _schema_tool_name(schema)) is not None
        )
        rounded_latency = round(latency_ms, 4)

        return ClassifierRouteResponse(
            activated_experts=selected_plugins,
            activated_tools=activated_tools,
            tool_schemas=tuple(gated_schemas),
            latency_ms=rounded_latency,
            requires_write=resolved_include_write or resolved_include_priv,
            provider=f"clf-{self._classifier.backend}",
            selected_plugins=selected_plugins,
            probabilities=probabilities,
            router_latency_ms=rounded_latency,
            threshold=resolved_threshold,
            used_safety_floor=used_floor,
        )


def run_arm_classifier_hybrid(
    manifest: BenchmarkManifest,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    router: ClassifierRouterClient | RouterTransport,
    client: InferenceTransport,
    *,
    baked_skills: Collection[str] | None = None,
    tool_schemas: Sequence[dict[str, object]] = (),
    include_tool_schemas: bool = True,
    arm_name: str = DEFAULT_CLF_ARM_NAME,
    output_dir: Path | None = None,
) -> list[RunTrace]:
    """Execute ``clf-lora-hybrid``: fast classifier router + LoRA executor + tier gate."""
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
                    "(routed by multi-label classifier for hybrid Skill LoRA execution)."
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
                    arm=cast(ArmName, arm_name),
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
