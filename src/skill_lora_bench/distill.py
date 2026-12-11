"""PEFT LoRA context distiller and SHA-addressed adapter store."""

from __future__ import annotations

import hashlib
import importlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self, cast

from skill_lora_bench.models import ModelRef, SchemaValidationError, to_json
from skill_lora_bench.security import validate_model_ref
from skill_lora_bench.trajectories import TrajectorySample, load_trajectories_jsonl

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DistillConfig:
    """Configuration for context-distilling SkillDoc habits into a PEFT LoRA adapter."""

    base_model: ModelRef
    dataset_path: Path
    output_dir: Path
    corpus_hash: str
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 4
    max_seq_length: int = 2048
    seed: int = 11
    dry_run: bool = False

    def validate(self) -> None:
        """Validate model pinning, hyperparameters, and dataset path."""
        validate_model_ref(self.base_model)
        if not self.corpus_hash.strip():
            raise SchemaValidationError("distill.corpus_hash", "must not be empty")
        if self.lora_r <= 0:
            raise SchemaValidationError("distill.lora_r", "must be > 0")
        if self.lora_alpha <= 0:
            raise SchemaValidationError("distill.lora_alpha", "must be > 0")
        if self.lora_dropout < 0.0 or self.lora_dropout >= 1.0:
            raise SchemaValidationError("distill.lora_dropout", "must be in [0.0, 1.0)")
        if not self.target_modules or not all(m.strip() for m in self.target_modules):
            raise SchemaValidationError(
                "distill.target_modules", "must contain at least one module name"
            )
        if self.learning_rate <= 0.0:
            raise SchemaValidationError("distill.learning_rate", "must be > 0")
        if self.num_epochs <= 0:
            raise SchemaValidationError("distill.num_epochs", "must be > 0")
        if self.batch_size <= 0:
            raise SchemaValidationError("distill.batch_size", "must be > 0")
        if self.max_seq_length <= 0:
            raise SchemaValidationError("distill.max_seq_length", "must be > 0")

    def to_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-serializable configuration dictionary."""
        return {
            "base_model": self.base_model.to_dict(),
            "dataset_path": self.dataset_path.as_posix(),
            "output_dir": self.output_dir.as_posix(),
            "corpus_hash": self.corpus_hash,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": list(self.target_modules),
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "max_seq_length": self.max_seq_length,
            "seed": self.seed,
            "dry_run": self.dry_run,
        }


@dataclass(frozen=True)
class AdapterMetadata:
    """Content-addressed metadata for a context-distilled Skill LoRA adapter."""

    adapter_id: str
    base_model_id: str
    base_revision: str
    corpus_hash: str
    seed: int
    lora_r: int
    lora_alpha: int
    target_modules: tuple[str, ...]
    num_samples: int
    dry_run: bool
    artifact_sha256: str
    adapter_dir: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "adapter_id": self.adapter_id,
            "base_model_id": self.base_model_id,
            "base_revision": self.base_revision,
            "corpus_hash": self.corpus_hash,
            "seed": self.seed,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "target_modules": list(self.target_modules),
            "num_samples": self.num_samples,
            "dry_run": self.dry_run,
            "artifact_sha256": self.artifact_sha256,
            "adapter_dir": self.adapter_dir,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct AdapterMetadata from a mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("adapter_meta", "must be a JSON object")
        for key in (
            "adapter_id",
            "base_model_id",
            "base_revision",
            "corpus_hash",
            "artifact_sha256",
            "adapter_dir",
        ):
            val = data.get(key)
            if not isinstance(val, str) or not val.strip():
                raise SchemaValidationError(f"adapter_meta.{key}", "must be a non-empty string")
        for key in ("seed", "lora_r", "lora_alpha", "num_samples"):
            val = data.get(key)
            if isinstance(val, bool) or not isinstance(val, int):
                raise SchemaValidationError(f"adapter_meta.{key}", "must be an integer")
        dry_run = data.get("dry_run")
        if not isinstance(dry_run, bool):
            raise SchemaValidationError("adapter_meta.dry_run", "must be a boolean")
        raw_modules = data.get("target_modules")
        if not isinstance(raw_modules, list) or not all(
            isinstance(item, str) and item.strip() for item in raw_modules
        ):
            raise SchemaValidationError(
                "adapter_meta.target_modules", "must be a list of non-empty strings"
            )
        return cls(
            adapter_id=str(data["adapter_id"]),
            base_model_id=str(data["base_model_id"]),
            base_revision=str(data["base_revision"]),
            corpus_hash=str(data["corpus_hash"]),
            seed=int(cast(int, data["seed"])),
            lora_r=int(cast(int, data["lora_r"])),
            lora_alpha=int(cast(int, data["lora_alpha"])),
            target_modules=tuple(raw_modules),
            num_samples=int(cast(int, data["num_samples"])),
            dry_run=dry_run,
            artifact_sha256=str(data["artifact_sha256"]),
            adapter_dir=str(data["adapter_dir"]),
        )


def compute_adapter_id(config: DistillConfig) -> str:
    """Compute a deterministic content-addressed identifier for a LoRA config."""
    fingerprint_payload = {
        "base_model_id": config.base_model.model_id,
        "base_revision": config.base_model.revision,
        "corpus_hash": config.corpus_hash,
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "target_modules": list(config.target_modules),
        "learning_rate": config.learning_rate,
        "num_epochs": config.num_epochs,
        "seed": config.seed,
    }
    digest = hashlib.sha256(to_json(fingerprint_payload, indent=None).encode("utf-8")).hexdigest()
    return f"skill-lora-{digest[:12]}"


def _peft_adapter_config_payload(config: DistillConfig) -> dict[str, object]:
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": config.base_model.model_id,
        "revision": config.base_model.revision,
        "r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "target_modules": list(config.target_modules),
        "bias": "none",
        "inference_mode": True,
    }


def _hash_directory(directory: Path, *, exclude: frozenset[str] = frozenset()) -> str:
    hasher = hashlib.sha256()
    for file_path in sorted(directory.rglob("*")):
        if not file_path.is_file() or file_path.name in exclude:
            continue
        rel = file_path.relative_to(directory).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(file_path.read_bytes())
    return hasher.hexdigest()


def _format_training_example(sample: TrajectorySample) -> str:
    return (
        f"<|system|>\n{sample.minimal_system_prompt}\n"
        f"<|user|>\n{sample.user_prompt}\n"
        f"<|assistant|>\n{sample.teacher_completion}"
    )


def _train_with_gpu_stack(
    config: DistillConfig,
    samples: Sequence[TrajectorySample],
    adapter_dir: Path,
) -> None:
    try:
        torch: Any = importlib.import_module("torch")
        transformers: Any = importlib.import_module("transformers")
        peft: Any = importlib.import_module("peft")
        trl: Any = importlib.import_module("trl")
        datasets_mod: Any = importlib.import_module("datasets")
    except ImportError as exc:
        raise RuntimeError(
            "GPU distillation requires the `gpu` extra (`uv sync --extra gpu`). "
            "Pass dry_run=True / --dry-run for CPU validation."
        ) from exc

    torch.manual_seed(config.seed)
    load_kwargs: dict[str, object] = {
        "dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    if not config.base_model.is_local:
        load_kwargs["revision"] = config.base_model.revision

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.base_model.model_id,
        **({"revision": config.base_model.revision} if not config.base_model.is_local else {}),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = transformers.AutoModelForCausalLM.from_pretrained(
        config.base_model.model_id,
        **load_kwargs,
    )
    lora_config = peft.LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    train_dataset = datasets_mod.Dataset.from_list(
        [{"text": _format_training_example(sample)} for sample in samples]
    )
    sft_config = trl.SFTConfig(
        output_dir=str(adapter_dir / "checkpoints"),
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        max_length=config.max_seq_length,
        seed=config.seed,
        bf16=bool(torch.cuda.is_available()),
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        dataset_text_field="text",
    )
    trainer = trl.SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train()
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))


def distill_skill_adapter(config: DistillConfig) -> AdapterMetadata:
    """Run (or dry-run validate) context distillation and save SHA-addressed adapter metadata."""
    config.validate()
    samples = load_trajectories_jsonl(config.dataset_path)

    adapter_id = compute_adapter_id(config)
    adapter_dir = config.output_dir / adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)

    if config.dry_run:
        _LOGGER.info("Dry-run LoRA distillation validated for adapter_id=%s", adapter_id)
        (adapter_dir / "adapter_config.json").write_text(
            to_json(_peft_adapter_config_payload(config), indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        _LOGGER.info(
            "Starting LoRA distillation for adapter_id=%s samples=%d",
            adapter_id,
            len(samples),
        )
        _train_with_gpu_stack(config, samples, adapter_dir)

    artifact_sha256 = _hash_directory(adapter_dir, exclude=frozenset({"adapter_meta.json"}))
    metadata = AdapterMetadata(
        adapter_id=adapter_id,
        base_model_id=config.base_model.model_id,
        base_revision=config.base_model.revision,
        corpus_hash=config.corpus_hash,
        seed=config.seed,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        num_samples=len(samples),
        dry_run=config.dry_run,
        artifact_sha256=artifact_sha256,
        adapter_dir=adapter_dir.as_posix(),
    )
    (adapter_dir / "adapter_meta.json").write_text(
        to_json(metadata.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata
