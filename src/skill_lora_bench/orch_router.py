"""Orchestration LM router training, JSON prediction parsing, and policy-gated routing client."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self, cast

from skill_lora_bench.arm2 import _is_hook_tool_name, _schema_tool_name
from skill_lora_bench.corpus import load_eval_suite
from skill_lora_bench.inference import (
    InferenceClientError,
    InferenceRequest,
    InferenceTransport,
)
from skill_lora_bench.models import EvalCase, ModelRef, SchemaValidationError, SkillDoc, to_json
from skill_lora_bench.router_client import RouteRequest, RouteResponse
from skill_lora_bench.security import redact_text, validate_model_ref

_LOGGER = logging.getLogger(__name__)

TierName = Literal["read", "write", "privileged"]
VALID_TIERS: tuple[TierName, ...] = ("read", "write", "privileged")
_TIER_RANK: dict[TierName, int] = {"read": 0, "write": 1, "privileged": 2}
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

RouteDecision = RouteResponse

DEFAULT_ROUTER_SYSTEM_PROMPT = (
    "You are an MCP orchestration router. Classify the user request and respond with "
    'strict JSON only: {"plugins": ["<plugin>", ...], "tier": "read"|"write"|"privileged"}.'
)


def _normalize_tier(raw: object, *, default: TierName = "read") -> TierName:
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered == "read":
            return "read"
        if lowered == "write":
            return "write"
        if lowered == "privileged":
            return "privileged"
    return default


def _format_router_system_prompt(available_plugins: Sequence[str] | None = None) -> str:
    if not available_plugins:
        return DEFAULT_ROUTER_SYSTEM_PROMPT
    ordered = sorted({plugin.strip() for plugin in available_plugins if plugin.strip()})
    if not ordered:
        return DEFAULT_ROUTER_SYSTEM_PROMPT
    return f"{DEFAULT_ROUTER_SYSTEM_PROMPT}\nAvailable plugins: {', '.join(ordered)}."


def _extract_expected_plugins(
    case: EvalCase,
    plugin_by_skill: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    plugins: set[str] = set()
    for key in ("plugins", "plugin"):
        raw = case.metadata.get(key, "")
        if raw.strip():
            for part in raw.split(","):
                cleaned = part.strip()
                if cleaned:
                    plugins.add(cleaned)

    if plugin_by_skill:
        for skill_name in case.expected_skills:
            mapped = plugin_by_skill.get(skill_name)
            if mapped and mapped.strip():
                plugins.add(mapped.strip())

    if not plugins:
        for skill_name in case.expected_skills:
            cleaned = skill_name.strip()
            if cleaned:
                plugins.add(cleaned)

    return tuple(sorted(plugins))


@dataclass(frozen=True)
class RouterTrainingSample:
    """Deterministic prompt-to-JSON classification sample for Orchestration LM router SFT."""

    case_id: str
    system_prompt: str
    user_prompt: str
    target_json: str
    expected_plugins: tuple[str, ...]
    required_tier: TierName

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "case_id": self.case_id,
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "target_json": self.target_json,
            "expected_plugins": list(self.expected_plugins),
            "required_tier": self.required_tier,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct a RouterTrainingSample from a mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("router_sample", "must be a JSON object")
        for key in ("case_id", "system_prompt", "user_prompt", "target_json"):
            val = data.get(key)
            if not isinstance(val, str) or not val.strip():
                raise SchemaValidationError(f"router_sample.{key}", "must be a non-empty string")
        raw_plugins = data.get("expected_plugins")
        if not isinstance(raw_plugins, list) or not all(
            isinstance(item, str) and item.strip() for item in raw_plugins
        ):
            raise SchemaValidationError(
                "router_sample.expected_plugins", "must be a list of non-empty strings"
            )
        raw_tier = data.get("required_tier")
        if not isinstance(raw_tier, str) or raw_tier not in VALID_TIERS:
            raise SchemaValidationError(
                "router_sample.required_tier",
                f"must be one of: {', '.join(VALID_TIERS)}",
            )
        return cls(
            case_id=str(data["case_id"]),
            system_prompt=str(data["system_prompt"]),
            user_prompt=str(data["user_prompt"]),
            target_json=str(data["target_json"]),
            expected_plugins=tuple(sorted(str(item).strip() for item in raw_plugins)),
            required_tier=_normalize_tier(raw_tier),
        )


def build_router_training_samples(
    cases: Sequence[EvalCase],
    *,
    plugin_by_skill: Mapping[str, str] | None = None,
    available_plugins: Sequence[str] | None = None,
) -> list[RouterTrainingSample]:
    """Build deterministic JSON-classification prompt->target samples from EvalCase records."""
    system_prompt = _format_router_system_prompt(available_plugins)
    samples: list[RouterTrainingSample] = []
    for case in cases:
        expected_plugins = _extract_expected_plugins(case, plugin_by_skill=plugin_by_skill)
        required_tier = _normalize_tier(case.metadata.get("tier"), default="read")
        target_payload: dict[str, object] = {
            "plugins": list(expected_plugins),
            "tier": required_tier,
        }
        target_json = to_json(target_payload, indent=None)
        samples.append(
            RouterTrainingSample(
                case_id=case.case_id,
                system_prompt=system_prompt,
                user_prompt=case.prompt,
                target_json=target_json,
                expected_plugins=expected_plugins,
                required_tier=required_tier,
            )
        )
    return samples


@dataclass(frozen=True)
class OrchRouterTrainConfig:
    """Configuration for fine-tuning an Orchestration LM router LoRA adapter."""

    base_model: ModelRef
    eval_path: Path
    output_dir: Path
    corpus_hash: str
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 4
    max_seq_length: int = 512
    seed: int = 11
    dry_run: bool = False

    def validate(self) -> None:
        """Validate model pinning and router LoRA training hyperparameters."""
        validate_model_ref(self.base_model)
        if not self.corpus_hash.strip():
            raise SchemaValidationError("orch_router.corpus_hash", "must not be empty")
        if self.lora_r <= 0:
            raise SchemaValidationError("orch_router.lora_r", "must be > 0")
        if self.lora_alpha <= 0:
            raise SchemaValidationError("orch_router.lora_alpha", "must be > 0")
        if self.lora_dropout < 0.0 or self.lora_dropout >= 1.0:
            raise SchemaValidationError("orch_router.lora_dropout", "must be in [0.0, 1.0)")
        if not self.target_modules or not all(m.strip() for m in self.target_modules):
            raise SchemaValidationError(
                "orch_router.target_modules", "must contain at least one module name"
            )
        if self.learning_rate <= 0.0:
            raise SchemaValidationError("orch_router.learning_rate", "must be > 0")
        if self.num_epochs <= 0:
            raise SchemaValidationError("orch_router.num_epochs", "must be > 0")
        if self.batch_size <= 0:
            raise SchemaValidationError("orch_router.batch_size", "must be > 0")
        if self.max_seq_length <= 0:
            raise SchemaValidationError("orch_router.max_seq_length", "must be > 0")

    def to_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-serializable configuration dictionary."""
        return {
            "base_model": self.base_model.to_dict(),
            "eval_path": self.eval_path.as_posix(),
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
class OrchRouterMeta:
    """Content-addressed metadata for a trained Orchestration LM router LoRA adapter."""

    router_adapter_id: str
    base_model_id: str
    base_revision: str
    corpus_hash: str
    seed: int
    lora_r: int
    lora_alpha: int
    target_modules: tuple[str, ...]
    num_samples: int
    plugins: tuple[str, ...]
    dry_run: bool
    artifact_sha256: str
    adapter_dir: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "router_adapter_id": self.router_adapter_id,
            "base_model_id": self.base_model_id,
            "base_revision": self.base_revision,
            "corpus_hash": self.corpus_hash,
            "seed": self.seed,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "target_modules": list(self.target_modules),
            "num_samples": self.num_samples,
            "plugins": list(self.plugins),
            "dry_run": self.dry_run,
            "artifact_sha256": self.artifact_sha256,
            "adapter_dir": self.adapter_dir,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct OrchRouterMeta from a mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("router_meta", "must be a JSON object")
        for key in (
            "router_adapter_id",
            "base_model_id",
            "base_revision",
            "corpus_hash",
            "artifact_sha256",
            "adapter_dir",
        ):
            val = data.get(key)
            if not isinstance(val, str) or not val.strip():
                raise SchemaValidationError(f"router_meta.{key}", "must be a non-empty string")
        for key in ("seed", "lora_r", "lora_alpha", "num_samples"):
            val = data.get(key)
            if isinstance(val, bool) or not isinstance(val, int):
                raise SchemaValidationError(f"router_meta.{key}", "must be an integer")
        dry_run = data.get("dry_run")
        if not isinstance(dry_run, bool):
            raise SchemaValidationError("router_meta.dry_run", "must be a boolean")
        raw_modules = data.get("target_modules")
        if not isinstance(raw_modules, list) or not all(
            isinstance(item, str) and item.strip() for item in raw_modules
        ):
            raise SchemaValidationError(
                "router_meta.target_modules", "must be a list of non-empty strings"
            )
        raw_plugins = data.get("plugins")
        if not isinstance(raw_plugins, list) or not all(
            isinstance(item, str) and item.strip() for item in raw_plugins
        ):
            raise SchemaValidationError(
                "router_meta.plugins", "must be a list of non-empty strings"
            )
        return cls(
            router_adapter_id=str(data["router_adapter_id"]),
            base_model_id=str(data["base_model_id"]),
            base_revision=str(data["base_revision"]),
            corpus_hash=str(data["corpus_hash"]),
            seed=int(cast(int, data["seed"])),
            lora_r=int(cast(int, data["lora_r"])),
            lora_alpha=int(cast(int, data["lora_alpha"])),
            target_modules=tuple(raw_modules),
            num_samples=int(cast(int, data["num_samples"])),
            plugins=tuple(raw_plugins),
            dry_run=dry_run,
            artifact_sha256=str(data["artifact_sha256"]),
            adapter_dir=str(data["adapter_dir"]),
        )


def compute_router_adapter_id(config: OrchRouterTrainConfig) -> str:
    """Compute a deterministic content-addressed identifier for an Orchestration LM router."""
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
    return f"orch-router-{digest[:12]}"


def _peft_router_adapter_config_payload(config: OrchRouterTrainConfig) -> dict[str, object]:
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


def _format_router_sft_example(sample: RouterTrainingSample) -> str:
    return (
        f"<|system|>\n{sample.system_prompt}\n"
        f"<|user|>\n{sample.user_prompt}\n"
        f"<|assistant|>\n{sample.target_json}"
    )


def _train_router_with_gpu_stack(
    config: OrchRouterTrainConfig,
    samples: Sequence[RouterTrainingSample],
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
            "GPU router training requires the `gpu` extra (`uv sync --extra gpu`). "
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
        [{"text": _format_router_sft_example(sample)} for sample in samples]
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


def train_orch_router(
    config: OrchRouterTrainConfig,
    *,
    cases: Sequence[EvalCase] | None = None,
    plugin_by_skill: Mapping[str, str] | None = None,
) -> OrchRouterMeta:
    """Train (or dry-run validate) an Orchestration LM router LoRA adapter."""
    config.validate()
    resolved_cases = list(cases) if cases is not None else load_eval_suite(config.eval_path)
    if not resolved_cases:
        raise SchemaValidationError("orch_router.cases", "must contain at least one EvalCase")

    initial_samples = build_router_training_samples(
        resolved_cases,
        plugin_by_skill=plugin_by_skill,
    )
    plugins = tuple(
        sorted({plugin for sample in initial_samples for plugin in sample.expected_plugins})
    )
    samples = build_router_training_samples(
        resolved_cases,
        plugin_by_skill=plugin_by_skill,
        available_plugins=plugins,
    )

    router_adapter_id = compute_router_adapter_id(config)
    adapter_dir = config.output_dir / router_adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)

    samples_jsonl = "\n".join(to_json(sample.to_dict(), indent=None) for sample in samples) + "\n"
    (adapter_dir / "router_samples.jsonl").write_text(samples_jsonl, encoding="utf-8")

    if config.dry_run:
        _LOGGER.info(
            "Dry-run Orchestration LM router validated for router_adapter_id=%s",
            router_adapter_id,
        )
        (adapter_dir / "adapter_config.json").write_text(
            to_json(_peft_router_adapter_config_payload(config), indent=2) + "\n",
            encoding="utf-8",
        )
        manifest_payload: dict[str, object] = {
            "router_adapter_id": router_adapter_id,
            "config": config.to_dict(),
            "num_samples": len(samples),
            "plugins": list(plugins),
        }
        (adapter_dir / "router_manifest.json").write_text(
            to_json(manifest_payload, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        _LOGGER.info(
            "Starting Orchestration LM router training for router_adapter_id=%s samples=%d",
            router_adapter_id,
            len(samples),
        )
        _train_router_with_gpu_stack(config, samples, adapter_dir)

    artifact_sha256 = _hash_directory(adapter_dir, exclude=frozenset({"router_meta.json"}))
    meta = OrchRouterMeta(
        router_adapter_id=router_adapter_id,
        base_model_id=config.base_model.model_id,
        base_revision=config.base_model.revision,
        corpus_hash=config.corpus_hash,
        seed=config.seed,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        num_samples=len(samples),
        plugins=plugins,
        dry_run=config.dry_run,
        artifact_sha256=artifact_sha256,
        adapter_dir=adapter_dir.as_posix(),
    )
    (adapter_dir / "router_meta.json").write_text(
        to_json(meta.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return meta


@dataclass(frozen=True)
class ParsedRoutePrediction:
    """Safely parsed plugin/tier prediction from an Orchestration LM router."""

    plugins: tuple[str, ...]
    tier: TierName
    used_fallback: bool = False


def _extract_json_object(raw_text: str) -> Mapping[str, object] | None:
    stripped = raw_text.strip()
    if not stripped:
        return None

    candidates: list[str] = [stripped]
    fenced = _FENCE_RE.search(stripped)
    if fenced is not None:
        candidates.insert(0, fenced.group(1).strip())

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])

    for candidate in candidates:
        try:
            decoded: object = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, Mapping):
            return cast(Mapping[str, object], decoded)
    return None


def parse_router_prediction(
    raw_text: str,
    *,
    allowed_plugins: Collection[str] | None = None,
    max_plugins: int = 3,
) -> ParsedRoutePrediction | None:
    """Parse JSON plugin/tier prediction safely; return None if malformed or empty."""
    parsed = _extract_json_object(raw_text)
    if parsed is None:
        return None

    raw_plugins = parsed.get("plugins", parsed.get("experts"))
    if not isinstance(raw_plugins, list):
        return None

    allowed_set = set(allowed_plugins) if allowed_plugins else None
    deduped: list[str] = []
    seen: set[str] = set()
    limit = max(0, max_plugins)
    for item in raw_plugins:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if not cleaned or cleaned in seen:
            continue
        if allowed_set is not None and cleaned not in allowed_set:
            continue
        seen.add(cleaned)
        deduped.append(cleaned)
        if len(deduped) >= limit:
            break

    tier = _normalize_tier(parsed.get("tier"), default="read")
    return ParsedRoutePrediction(plugins=tuple(deduped), tier=tier, used_fallback=False)


def filter_schemas_by_tier(
    schemas: Sequence[Mapping[str, object]],
    *,
    include_write: bool = False,
    include_privileged: bool = False,
) -> list[dict[str, object]]:
    """Enforce hard tier-policy gating so unauthorized tool schemas never leak."""
    max_tier: TierName
    if include_privileged:
        max_tier = "privileged"
    elif include_write:
        max_tier = "write"
    else:
        max_tier = "read"
    max_rank = _TIER_RANK[max_tier]

    filtered: list[dict[str, object]] = []
    for schema in schemas:
        if _is_hook_tool_name(_schema_tool_name(schema)):
            continue
        raw_tier = schema.get("tier", "read")
        if not isinstance(raw_tier, str):
            continue
        lowered = raw_tier.strip().lower()
        if lowered not in _TIER_RANK:
            continue
        if _TIER_RANK[lowered] <= max_rank:
            filtered.append(dict(schema))
    return filtered


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class OrchRouterClient:
    """Orchestration LM router calling a vLLM/OpenAI-compatible InferenceTransport."""

    def __init__(
        self,
        inference_client: InferenceTransport,
        router_adapter_id: str,
        *,
        skills: Sequence[SkillDoc] = (),
        tool_schemas: Sequence[dict[str, object]] = (),
        available_plugins: Sequence[str] | None = None,
        fallback_plugins: Sequence[str] = (),
        seed: int = 11,
        temperature: float = 0.0,
        max_tokens: int = 128,
    ) -> None:
        if not router_adapter_id or not router_adapter_id.strip():
            raise SchemaValidationError(
                "router_adapter_id",
                "must be set to a non-empty Orchestration LM router adapter ID",
            )
        self._inference_client = inference_client
        self._router_adapter_id = router_adapter_id.strip()
        self._skills = tuple(skills)
        self._tool_schemas = tuple(dict(schema) for schema in tool_schemas)
        self._seed = seed
        self._temperature = temperature
        self._max_tokens = max_tokens

        inferred_plugins: set[str] = set()
        for skill in self._skills:
            if skill.plugin.strip():
                inferred_plugins.add(skill.plugin.strip())
        for schema in self._tool_schemas:
            plugin_val = schema.get("plugin")
            if isinstance(plugin_val, str) and plugin_val.strip():
                inferred_plugins.add(plugin_val.strip())
        if available_plugins is not None:
            inferred_plugins.update(p.strip() for p in available_plugins if p.strip())

        self._available_plugins: tuple[str, ...] = tuple(sorted(inferred_plugins))
        self._fallback_plugins: tuple[str, ...] = tuple(
            dict.fromkeys(p.strip() for p in fallback_plugins if p.strip())
        )
        self._system_prompt = _format_router_system_prompt(self._available_plugins)

    @property
    def router_adapter_id(self) -> str:
        """Return the configured router LoRA adapter identifier."""
        return self._router_adapter_id

    def _lexical_fallback(self, query: str, *, top_k_experts: int) -> tuple[str, ...]:
        limit = max(0, top_k_experts)
        if limit == 0:
            return ()

        query_tokens = _tokenize(query)
        plugin_docs: dict[str, set[str]] = {}
        for plugin in self._available_plugins:
            plugin_docs[plugin] = _tokenize(plugin)
        for skill in self._skills:
            plugin = skill.plugin.strip()
            if not plugin:
                continue
            tokens = plugin_docs.setdefault(plugin, set())
            tokens |= (
                _tokenize(skill.name)
                | _tokenize(skill.description)
                | _tokenize(" ".join(skill.tags))
            )
        for schema in self._tool_schemas:
            plugin_val = schema.get("plugin")
            if not isinstance(plugin_val, str) or not plugin_val.strip():
                continue
            plugin = plugin_val.strip()
            tokens = plugin_docs.setdefault(plugin, set())
            name = _schema_tool_name(schema)
            if name:
                tokens |= _tokenize(name)
            desc = schema.get("description")
            if isinstance(desc, str):
                tokens |= _tokenize(desc)

        scored: list[tuple[int, str]] = []
        if query_tokens:
            for plugin, tokens in plugin_docs.items():
                overlap = len(query_tokens & tokens)
                if overlap > 0:
                    scored.append((overlap, plugin))
        scored.sort(key=lambda item: (-item[0], item[1]))
        if scored:
            return tuple(plugin for _, plugin in scored[:limit])

        if self._fallback_plugins:
            return self._fallback_plugins[:limit]
        return self._available_plugins[:limit]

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

    def route(self, request: RouteRequest) -> RouteResponse:
        """Route a query using the Orchestration LM adapter with bounded fallback and tier gating."""
        inference_request = InferenceRequest(
            model=self._router_adapter_id,
            system_prompt=self._system_prompt,
            user_prompt=request.query,
            seed=self._seed,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )

        latency_ms = 0.0
        prediction: ParsedRoutePrediction | None = None
        try:
            response = self._inference_client.complete(inference_request)
            latency_ms = max(0.0, response.total_latency_ms)
            prediction = parse_router_prediction(
                response.text,
                allowed_plugins=self._available_plugins or None,
                max_plugins=request.top_k_experts,
            )
        except InferenceClientError as exc:
            _LOGGER.warning(
                "OrchRouterClient inference error (falling back): %s",
                redact_text(str(exc)),
            )

        if prediction is None or not prediction.plugins:
            fallback = self._lexical_fallback(
                request.query,
                top_k_experts=request.top_k_experts,
            )
            prediction = ParsedRoutePrediction(
                plugins=fallback,
                tier="read",
                used_fallback=True,
            )

        # Hard tier-policy gate: request policy strictly caps allowed tool tiers.
        gated_schemas = self._select_gated_schemas(
            prediction.plugins,
            include_write=request.include_write,
            include_privileged=request.include_privileged,
            top_k_tools=request.top_k_tools,
        )
        activated_tools = tuple(
            name for schema in gated_schemas if (name := _schema_tool_name(schema)) is not None
        )

        return RouteResponse(
            activated_experts=prediction.plugins,
            activated_tools=activated_tools,
            tool_schemas=tuple(gated_schemas),
            latency_ms=round(latency_ms, 3),
            requires_write=prediction.tier in {"write", "privileged"},
            provider="orch-lm-fallback" if prediction.used_fallback else "orch-lm",
        )
