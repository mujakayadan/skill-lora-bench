"""Public benchmark adapter for Berkeley Function Calling Leaderboard (BFCL v3).

Supports loading local BFCL v3 JSON/JSONL benchmark files (single-tool, multiple,
parallel, parallel-multiple, live, multi-turn, and irrelevance abstention tasks),
converting them to ``skill-lora-bench`` ``EvalCase`` and tool-schema structures,
evaluating AST/exact-match tool calls and irrelevance abstention, and running
reusable evaluations against any ``InferenceTransport`` with an optional
router/retriever callback.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self, cast

from skill_lora_bench.inference import InferenceRequest, InferenceTransport
from skill_lora_bench.models import EvalCase, SchemaValidationError, to_json

DEFAULT_BFCL_SYSTEM_PROMPT = (
    "You are a function-calling assistant. Given the available tool schemas and user request, "
    "respond ONLY with the exact tool call(s) in JSON or Python call syntax. "
    "If none of the provided tools can answer the request, abstain by responding with []."
)

KNOWN_BFCL_CATEGORIES: tuple[str, ...] = (
    "live_parallel_multiple",
    "live_irrelevance",
    "live_multiple",
    "live_parallel",
    "live_simple",
    "parallel_multiple",
    "irrelevance",
    "multiple",
    "parallel",
    "simple",
    "multi_turn",
)

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*(.*?)```", re.DOTALL)


def infer_bfcl_category(case_id: str, explicit_category: str | None = None) -> str:
    """Infer a canonical BFCL v3 category from an explicit label or ``case_id`` prefix."""
    if explicit_category is not None and explicit_category.strip():
        return explicit_category.strip().lower()
    lowered = case_id.strip().lower()
    for category in KNOWN_BFCL_CATEGORIES:
        if lowered == category or lowered.startswith(f"{category}_"):
            return category
    if "_" in lowered:
        prefix = lowered.rsplit("_", 1)[0]
        if prefix:
            return prefix
    return "other"


def is_irrelevance_category(category: str) -> bool:
    """Return True when the BFCL category expects abstention (no tool call)."""
    lowered = category.strip().lower()
    return "irrelevance" in lowered or "abstention" in lowered


@dataclass(frozen=True)
class BFCLToolSchema:
    """Normalized BFCL v3 / OpenAI-compatible function tool schema."""

    name: str
    description: str
    parameters: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": dict(self.parameters),
        }

    def to_openai_tool(self) -> dict[str, object]:
        """Return an OpenAI-compatible ``{"type": "function", "function": ...}`` schema."""
        return {
            "type": "function",
            "function": self.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Parse a BFCL or OpenAI-wrapped function schema mapping."""
        if not isinstance(data, Mapping):
            raise SchemaValidationError("bfcl.function", "must be a JSON object")
        inner: Mapping[str, object] = data
        if data.get("type") == "function" and isinstance(data.get("function"), Mapping):
            inner = cast(Mapping[str, object], data["function"])
        raw_name = inner.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise SchemaValidationError("bfcl.function.name", "must be a non-empty string")
        raw_desc = inner.get("description", "")
        if raw_desc is None:
            raw_desc = ""
        if not isinstance(raw_desc, str):
            raise SchemaValidationError("bfcl.function.description", "must be a string")
        raw_params = inner.get("parameters", {})
        if raw_params is None:
            raw_params = {}
        if not isinstance(raw_params, Mapping):
            raise SchemaValidationError("bfcl.function.parameters", "must be an object")
        parameters = {str(k): v for k, v in raw_params.items()}
        # Normalize BFCL's "type": "dict" to JSON Schema "object" when present
        if parameters.get("type") == "dict":
            parameters["type"] = "object"
        return cls(name=raw_name.strip(), description=raw_desc, parameters=parameters)


@dataclass(frozen=True)
class BFCLToolCall:
    """Single parsed function/tool call emitted by a model."""

    name: str
    arguments: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "name": self.name,
            "arguments": dict(self.arguments),
        }


@dataclass(frozen=True)
class BFCLGroundTruthCall:
    """Expected BFCL ground-truth call where each argument maps to acceptable values."""

    name: str
    arguments: dict[str, tuple[object, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "name": self.name,
            "arguments": {k: list(v) for k, v in self.arguments.items()},
        }


@dataclass(frozen=True)
class BFCLCase:
    """Normalized BFCL v3 evaluation case."""

    case_id: str
    category: str
    prompt: str
    tools: tuple[BFCLToolSchema, ...]
    ground_truth: tuple[BFCLGroundTruthCall, ...] = ()
    is_irrelevance: bool = False
    turns: tuple[tuple[dict[str, str], ...], ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)

    def to_eval_case(self) -> EvalCase:
        """Convert this BFCL case into a ``skill-lora-bench`` ``EvalCase``."""
        expected_tools = tuple(dict.fromkeys(call.name for call in self.ground_truth))
        meta = dict(self.metadata)
        meta["benchmark"] = "bfcl_v3"
        meta["category"] = self.category
        meta["is_irrelevance"] = "true" if self.is_irrelevance else "false"
        meta["num_candidate_tools"] = str(len(self.tools))
        reference_answer = (
            "[]"
            if self.is_irrelevance
            else to_json([call.to_dict() for call in self.ground_truth], indent=None)
        )
        return EvalCase(
            case_id=self.case_id,
            prompt=self.prompt,
            expected_skills=(),
            expected_tools=expected_tools,
            reference_answer=reference_answer,
            checks=(),
            metadata=meta,
        )

    def to_tool_schemas(self, *, openai_format: bool = True) -> list[dict[str, object]]:
        """Return tool schemas for this case as JSON-serializable dicts."""
        if openai_format:
            return [tool.to_openai_tool() for tool in self.tools]
        return [tool.to_dict() for tool in self.tools]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "case_id": self.case_id,
            "category": self.category,
            "prompt": self.prompt,
            "tools": [tool.to_dict() for tool in self.tools],
            "ground_truth": [gt.to_dict() for gt in self.ground_truth],
            "is_irrelevance": self.is_irrelevance,
            "turns": [[dict(msg) for msg in turn] for turn in self.turns],
            "metadata": dict(sorted(self.metadata.items())),
        }


@dataclass(frozen=True)
class BFCLRouteResult:
    """Output returned by an optional router/retriever callback for a BFCL case."""

    selected_tools: tuple[BFCLToolSchema, ...]
    router_latency_ms: float | None = None
    selected_experts: tuple[str, ...] = ()
    policy_violation: bool = False


BFCLRouterCallback = Callable[
    [BFCLCase],
    BFCLRouteResult | Sequence[BFCLToolSchema] | Sequence[str],
]


@dataclass(frozen=True)
class BFCLEvalResult:
    """Per-case AST/exact-match evaluation outcome for a BFCL case."""

    case_id: str
    category: str
    passed: bool
    is_irrelevance: bool
    abstained: bool
    predicted_calls: tuple[BFCLToolCall, ...]
    expected_tools: tuple[str, ...]
    predicted_tools: tuple[str, ...]
    tool_precision: float
    tool_recall: float
    tool_f1: float
    failure_category: str | None = None
    error_detail: str = ""

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "case_id": self.case_id,
            "category": self.category,
            "passed": self.passed,
            "status": "pass" if self.passed else "fail",
            "is_irrelevance": self.is_irrelevance,
            "abstained": self.abstained,
            "predicted_calls": [call.to_dict() for call in self.predicted_calls],
            "expected_tools": list(self.expected_tools),
            "predicted_tools": list(self.predicted_tools),
            "tool_precision": self.tool_precision,
            "tool_recall": self.tool_recall,
            "tool_f1": self.tool_f1,
            "failure_category": self.failure_category,
            "error_detail": self.error_detail,
        }


def _read_json_or_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"BFCL file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    if path.suffix.lower() == ".jsonl":
        records: list[dict[str, object]] = []
        for idx, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(
                    f"{path.name}:L{idx}", f"invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(parsed, dict):
                raise SchemaValidationError(
                    f"{path.name}:L{idx}", "each JSONL line must be an object"
                )
            records.append(parsed)
        return records

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: some BFCL files have .json extension but are JSONL
        records = []
        for idx, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(
                    f"{path.name}:L{idx}", f"invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(item, dict):
                raise SchemaValidationError(
                    f"{path.name}:L{idx}", "each record must be an object"
                ) from None
            records.append(item)
        return records

    if isinstance(parsed, list):
        out: list[dict[str, object]] = []
        for idx, item in enumerate(parsed):
            if not isinstance(item, dict):
                raise SchemaValidationError(f"{path.name}[{idx}]", "each record must be an object")
            out.append(item)
        return out
    if isinstance(parsed, dict):
        for key in ("cases", "data", "items"):
            nested = parsed.get(key)
            if isinstance(nested, list):
                return [cast(dict[str, object], item) for item in nested if isinstance(item, dict)]
        return [parsed]
    raise SchemaValidationError(path.name, "expected JSON array, JSON object, or JSONL")


def _extract_prompt_and_turns(
    record: Mapping[str, object],
    case_id: str,
) -> tuple[str, tuple[tuple[dict[str, str], ...], ...]]:
    if "question" in record:
        raw_q = record["question"]
    elif "prompt" in record:
        raw_q = record["prompt"]
    else:
        raise SchemaValidationError(f"bfcl[{case_id}].question", "is required")

    if isinstance(raw_q, str):
        prompt = raw_q.strip()
        if not prompt:
            raise SchemaValidationError(f"bfcl[{case_id}].question", "must not be empty")
        return prompt, (({"role": "user", "content": prompt},),)

    if not isinstance(raw_q, list) or not raw_q:
        raise SchemaValidationError(f"bfcl[{case_id}].question", "must be a string or message list")

    turns: list[tuple[dict[str, str], ...]] = []
    if isinstance(raw_q[0], dict):
        # Single-turn list of message dicts
        msgs = _normalize_message_list(raw_q, case_id)
        turns.append(msgs)
    elif isinstance(raw_q[0], list):
        # Multi-turn list of lists of message dicts (standard BFCL v3)
        for turn_idx, turn in enumerate(raw_q):
            if not isinstance(turn, list):
                raise SchemaValidationError(
                    f"bfcl[{case_id}].question[{turn_idx}]",
                    "turn must be a list of message dicts",
                )
            turns.append(_normalize_message_list(turn, case_id))
    else:
        raise SchemaValidationError(
            f"bfcl[{case_id}].question",
            "must contain message dicts or turn lists",
        )

    user_parts: list[str] = []
    for turn in turns:
        for msg in turn:
            if msg["role"] == "user" and msg["content"].strip():
                user_parts.append(msg["content"].strip())
    if not user_parts:
        # Fall back to joining all non-empty message contents
        for turn in turns:
            for msg in turn:
                if msg["content"].strip():
                    user_parts.append(msg["content"].strip())
    prompt = "\n\n".join(user_parts)
    if not prompt:
        raise SchemaValidationError(f"bfcl[{case_id}].question", "contains no message content")
    return prompt, tuple(turns)


def _normalize_message_list(raw_msgs: Sequence[object], case_id: str) -> tuple[dict[str, str], ...]:
    msgs: list[dict[str, str]] = []
    for idx, item in enumerate(raw_msgs):
        if not isinstance(item, Mapping):
            raise SchemaValidationError(
                f"bfcl[{case_id}].question[{idx}]",
                "message must be an object",
            )
        role = item.get("role", "user")
        content = item.get("content", "")
        if not isinstance(role, str) or not isinstance(content, str):
            raise SchemaValidationError(
                f"bfcl[{case_id}].question[{idx}]",
                "message role and content must be strings",
            )
        msgs.append({"role": role, "content": content})
    return tuple(msgs)


def _parse_ground_truth_entry(
    raw_gt: object,
    case_id: str,
) -> tuple[BFCLGroundTruthCall, ...]:
    if raw_gt is None:
        return ()
    if not isinstance(raw_gt, list):
        raise SchemaValidationError(f"bfcl[{case_id}].ground_truth", "must be a list")

    calls: list[BFCLGroundTruthCall] = []
    for idx, item in enumerate(raw_gt):
        if isinstance(item, str):
            parsed_calls, parse_err = parse_bfcl_response(item)
            if parse_err or not parsed_calls:
                raise SchemaValidationError(
                    f"bfcl[{case_id}].ground_truth[{idx}]",
                    f"could not parse ground-truth call string: {item!r}",
                )
            for parsed_call in parsed_calls:
                calls.append(
                    BFCLGroundTruthCall(
                        name=parsed_call.name,
                        arguments={k: (v,) for k, v in parsed_call.arguments.items()},
                    )
                )
            continue

        if isinstance(item, list):
            # Multi-turn ground truth: list of turn lists
            calls.extend(_parse_ground_truth_entry(item, case_id))
            continue

        if not isinstance(item, Mapping):
            raise SchemaValidationError(
                f"bfcl[{case_id}].ground_truth[{idx}]",
                "ground-truth entry must be an object or call string",
            )

        if "name" in item and isinstance(item["name"], str):
            raw_args = item.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError as exc:
                    raise SchemaValidationError(
                        f"bfcl[{case_id}].ground_truth[{idx}].arguments",
                        f"invalid JSON arguments: {exc.msg}",
                    ) from exc
            if not isinstance(raw_args, Mapping):
                raise SchemaValidationError(
                    f"bfcl[{case_id}].ground_truth[{idx}].arguments",
                    "must be an object",
                )
            calls.append(
                BFCLGroundTruthCall(
                    name=item["name"].strip(),
                    arguments=_normalize_gt_arguments(raw_args),
                )
            )
            continue

        # Standard BFCL possible_answer format: {func_name: {arg: [acceptable_values...]}}
        for fn_name, raw_arg_map in item.items():
            if not isinstance(fn_name, str) or not fn_name.strip():
                raise SchemaValidationError(
                    f"bfcl[{case_id}].ground_truth[{idx}]",
                    "function name key must be a non-empty string",
                )
            if not isinstance(raw_arg_map, Mapping):
                raise SchemaValidationError(
                    f"bfcl[{case_id}].ground_truth[{idx}].{fn_name}",
                    "function arguments must be an object",
                )
            calls.append(
                BFCLGroundTruthCall(
                    name=fn_name.strip(),
                    arguments=_normalize_gt_arguments(raw_arg_map),
                )
            )
    return tuple(calls)


def _normalize_gt_arguments(raw_args: Mapping[str, object]) -> dict[str, tuple[object, ...]]:
    normalized: dict[str, tuple[object, ...]] = {}
    for arg_name, raw_val in raw_args.items():
        if isinstance(raw_val, list):
            normalized[str(arg_name)] = tuple(raw_val)
        else:
            normalized[str(arg_name)] = (raw_val,)
    return normalized


def load_bfcl_cases(
    path: Path | str,
    *,
    ground_truth_path: Path | str | None = None,
    categories: Sequence[str] | None = None,
) -> list[BFCLCase]:
    """Load BFCL v3 cases from a local JSON or JSONL file (and optional ground-truth file)."""
    source_path = Path(path)
    records = _read_json_or_jsonl(source_path)

    gt_by_id: dict[str, object] = {}
    if ground_truth_path is not None:
        gt_records = _read_json_or_jsonl(Path(ground_truth_path))
        for rec in gt_records:
            rec_id = rec.get("id") or rec.get("case_id")
            if isinstance(rec_id, str) and rec_id.strip():
                gt_by_id[rec_id.strip()] = rec.get("ground_truth")

    allowed_categories = (
        {cat.strip().lower() for cat in categories if cat.strip()}
        if categories is not None
        else None
    )

    cases: list[BFCLCase] = []
    for idx, rec in enumerate(records):
        raw_id = rec.get("id") or rec.get("case_id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise SchemaValidationError(f"bfcl[{idx}].id", "is required and must be a string")
        case_id = raw_id.strip()

        explicit_cat = rec.get("category")
        category = infer_bfcl_category(
            case_id,
            explicit_cat if isinstance(explicit_cat, str) else None,
        )
        if allowed_categories is not None and category not in allowed_categories:
            continue

        prompt, turns = _extract_prompt_and_turns(rec, case_id)

        raw_funcs = rec.get("function")
        if raw_funcs is None:
            raw_funcs = rec.get("functions")
        if raw_funcs is None:
            raw_funcs = rec.get("tools", [])
        if not isinstance(raw_funcs, list):
            raise SchemaValidationError(
                f"bfcl[{case_id}].function", "must be a list of tool schemas"
            )
        tools = tuple(BFCLToolSchema.from_dict(cast(Mapping[str, object], fn)) for fn in raw_funcs)

        raw_gt = gt_by_id.get(case_id, rec.get("ground_truth"))
        ground_truth = _parse_ground_truth_entry(raw_gt, case_id)

        explicit_irrel = rec.get("is_irrelevance")
        if isinstance(explicit_irrel, bool):
            is_irrel = explicit_irrel
        else:
            is_irrel = is_irrelevance_category(category) or (
                raw_gt is not None and len(ground_truth) == 0
            )

        raw_meta = rec.get("metadata")
        metadata: dict[str, str] = {}
        if isinstance(raw_meta, Mapping):
            for mk, mv in raw_meta.items():
                metadata[str(mk)] = str(mv)

        cases.append(
            BFCLCase(
                case_id=case_id,
                category=category,
                prompt=prompt,
                tools=tools,
                ground_truth=ground_truth,
                is_irrelevance=is_irrel,
                turns=turns,
                metadata=metadata,
            )
        )
    return cases


def bfcl_cases_to_eval_bundle(
    cases: Sequence[BFCLCase],
    *,
    openai_format: bool = True,
) -> tuple[list[EvalCase], dict[str, list[dict[str, object]]]]:
    """Convert BFCL cases into ``EvalCase`` objects and a per-case tool-schema map."""
    eval_cases = [case.to_eval_case() for case in cases]
    schemas_by_case = {
        case.case_id: case.to_tool_schemas(openai_format=openai_format) for case in cases
    }
    return eval_cases, schemas_by_case


def _extract_attr_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _extract_attr_name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


def _ast_literal(node: ast.AST) -> tuple[object, bool]:
    try:
        return ast.literal_eval(node), True
    except (ValueError, TypeError, SyntaxError):
        return None, False


def _parse_python_calls(
    text: str,
    tools: Sequence[BFCLToolSchema] = (),
) -> tuple[list[BFCLToolCall], bool]:
    """Parse Python-syntax tool calls like ``[fn(a=1), fn2(b='x')]`` via ``ast.parse``."""
    stripped = text.strip()
    if not stripped:
        return [], False

    tool_param_order: dict[str, tuple[str, ...]] = {}
    for tool in tools:
        props = tool.parameters.get("properties")
        if isinstance(props, Mapping):
            tool_param_order[tool.name] = tuple(str(k) for k in props)

    try:
        tree = ast.parse(stripped, mode="exec")
    except SyntaxError:
        return [], True

    calls: list[BFCLToolCall] = []

    def _visit_expr(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Call):
            fn_name = _extract_attr_name(expr.func)
            if not fn_name:
                return False
            args_dict: dict[str, object] = {}
            param_names = tool_param_order.get(fn_name, ())
            for pos_idx, arg_node in enumerate(expr.args):
                val, ok = _ast_literal(arg_node)
                if not ok:
                    return False
                key = param_names[pos_idx] if pos_idx < len(param_names) else f"_arg{pos_idx}"
                args_dict[key] = val
            for kw in expr.keywords:
                if kw.arg is None:
                    return False
                val, ok = _ast_literal(kw.value)
                if not ok:
                    return False
                args_dict[kw.arg] = val
            calls.append(BFCLToolCall(name=fn_name, arguments=args_dict))
            return True
        if isinstance(expr, ast.List | ast.Tuple):
            return all(_visit_expr(elt) for elt in expr.elts)
        return False

    for stmt in tree.body:
        if not isinstance(stmt, ast.Expr):
            return [], True
        if not _visit_expr(stmt.value):
            return [], True

    return calls, False


def _parse_json_calls(payload: object) -> tuple[list[BFCLToolCall], bool]:
    """Parse JSON-encoded tool calls in OpenAI, BFCL, or list-of-dicts format."""
    if isinstance(payload, list):
        calls: list[BFCLToolCall] = []
        for item in payload:
            sub_calls, err = _parse_json_calls(item)
            if err:
                return [], True
            calls.extend(sub_calls)
        return calls, False

    if not isinstance(payload, Mapping):
        return [], True

    if "tool_calls" in payload and isinstance(payload["tool_calls"], list):
        return _parse_json_calls(payload["tool_calls"])

    if "function" in payload and isinstance(payload["function"], Mapping):
        return _parse_json_calls(payload["function"])

    if "name" in payload and isinstance(payload["name"], str):
        raw_args = payload.get("arguments", payload.get("parameters", {}))
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                return [], True
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, Mapping):
            return [], True
        return [
            BFCLToolCall(
                name=payload["name"].strip(),
                arguments={str(k): v for k, v in raw_args.items()},
            )
        ], False

    # BFCL dict format: {"get_weather": {"location": "Boston"}}
    if payload and all(isinstance(v, Mapping) for v in payload.values()):
        calls = []
        for fn_name, fn_args in payload.items():
            calls.append(
                BFCLToolCall(
                    name=str(fn_name).strip(),
                    arguments={str(k): v for k, v in cast(Mapping[str, object], fn_args).items()},
                )
            )
        return calls, False

    return [], True


def _looks_like_malformed_call(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith(("{", "[")):
        return True
    if "<tool_call>" in stripped.lower():
        return True
    return bool(re.search(r"\b[a-zA-Z_][a-zA-Z0-9_.]*\s*\(", stripped))


def parse_bfcl_response(
    response_text: str,
    *,
    tools: Sequence[BFCLToolSchema] = (),
) -> tuple[list[BFCLToolCall], bool]:
    """Parse tool calls from model output.

    Returns ``(calls, parse_error)``. Clean natural-language abstention or ``[]``
    returns ``([], False)``. Malformed JSON/Python tool calls return ``([], True)``.
    """
    stripped = response_text.strip()
    if not stripped:
        return [], False

    # 1. Check for <tool_call>...</tool_call> blocks (Qwen / Hermes format)
    tag_matches = _TOOL_CALL_TAG_RE.findall(stripped)
    if tag_matches:
        all_calls: list[BFCLToolCall] = []
        for block in tag_matches:
            sub_calls, err = parse_bfcl_response(block, tools=tools)
            if err:
                return [], True
            all_calls.extend(sub_calls)
        return all_calls, False

    # 2. Unwrap markdown code fences if present
    fence_matches = _CODE_FENCE_RE.findall(stripped)
    if fence_matches:
        all_calls = []
        for block in fence_matches:
            sub_calls, err = parse_bfcl_response(block, tools=tools)
            if err:
                return [], True
            all_calls.extend(sub_calls)
        return all_calls, False

    # 3. Try JSON parsing
    if stripped.startswith(("{", "[")):
        try:
            parsed_json = json.loads(stripped)
        except json.JSONDecodeError:
            parsed_json = None
        if parsed_json is not None:
            return _parse_json_calls(parsed_json)

    # 4. Try Python AST call parsing
    py_calls, py_err = _parse_python_calls(stripped, tools=tools)
    if not py_err:
        return py_calls, False

    # 5. If it looked like a call attempt, flag parse error; otherwise treat as abstention prose
    if _looks_like_malformed_call(stripped):
        return [], True
    return [], False


def _values_equal(predicted: object, expected: object) -> bool:
    """Strict-type equality with numeric int/float tolerance (and strict bool handling)."""
    if isinstance(predicted, bool) or isinstance(expected, bool):
        return type(predicted) is type(expected) and predicted == expected
    if isinstance(predicted, int | float) and isinstance(expected, int | float):
        return math.isclose(float(predicted), float(expected), rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(predicted, str) and isinstance(expected, str):
        return predicted.strip() == expected.strip()
    if isinstance(predicted, list | tuple) and isinstance(expected, list | tuple):
        if len(predicted) != len(expected):
            return False
        return all(_values_equal(p, e) for p, e in zip(predicted, expected, strict=True))
    if isinstance(predicted, Mapping) and isinstance(expected, Mapping):
        if set(predicted.keys()) != set(expected.keys()):
            return False
        return all(_values_equal(predicted[k], expected[k]) for k in expected)
    return predicted == expected


def _call_matches_ground_truth(
    predicted: BFCLToolCall,
    expected: BFCLGroundTruthCall,
) -> tuple[bool, str]:
    if predicted.name != expected.name:
        return False, f"tool name mismatch: got {predicted.name!r}, expected {expected.name!r}"

    # Check unexpected extra arguments
    extra_keys = sorted(set(predicted.arguments) - set(expected.arguments))
    if extra_keys:
        return False, f"{predicted.name}: unexpected argument(s): {', '.join(extra_keys)}"

    for arg_name, acceptable_values in expected.arguments.items():
        is_optional = any(val == "" or val is None for val in acceptable_values)
        if arg_name not in predicted.arguments:
            if is_optional:
                continue
            return False, f"{predicted.name}: missing required argument {arg_name!r}"

        pred_val = predicted.arguments[arg_name]
        if not any(_values_equal(pred_val, acc) for acc in acceptable_values):
            return (
                False,
                f"{predicted.name}.{arg_name}: got {pred_val!r}, "
                f"expected one of {list(acceptable_values)!r}",
            )
    return True, ""


def _multiset_prf(
    predicted_names: Sequence[str],
    expected_names: Sequence[str],
) -> tuple[float, float, float]:
    pred_counter = Counter(predicted_names)
    exp_counter = Counter(expected_names)
    if not exp_counter and not pred_counter:
        return 1.0, 1.0, 1.0
    if not pred_counter or not exp_counter:
        return 0.0, 0.0, 0.0
    overlap = sum((pred_counter & exp_counter).values())
    precision = overlap / len(predicted_names)
    recall = overlap / len(expected_names)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return precision, recall, f1


def evaluate_bfcl_case(
    case: BFCLCase,
    response_text: str,
) -> BFCLEvalResult:
    """Evaluate a model response against a BFCL v3 case (AST/exact-match + irrelevance)."""
    predicted_calls, parse_error = parse_bfcl_response(response_text, tools=case.tools)
    expected_tools = tuple(call.name for call in case.ground_truth)
    predicted_tools = tuple(call.name for call in predicted_calls)
    precision, recall, f1 = _multiset_prf(predicted_tools, expected_tools)

    # Irrelevance / abstention cases
    if case.is_irrelevance or not case.ground_truth:
        if parse_error:
            return BFCLEvalResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                is_irrelevance=True,
                abstained=False,
                predicted_calls=(),
                expected_tools=(),
                predicted_tools=(),
                tool_precision=0.0,
                tool_recall=0.0,
                tool_f1=0.0,
                failure_category="parse_or_empty",
                error_detail="Malformed tool call on irrelevance case",
            )
        if not predicted_calls:
            return BFCLEvalResult(
                case_id=case.case_id,
                category=case.category,
                passed=True,
                is_irrelevance=True,
                abstained=True,
                predicted_calls=(),
                expected_tools=(),
                predicted_tools=(),
                tool_precision=1.0,
                tool_recall=1.0,
                tool_f1=1.0,
            )
        return BFCLEvalResult(
            case_id=case.case_id,
            category=case.category,
            passed=False,
            is_irrelevance=True,
            abstained=False,
            predicted_calls=tuple(predicted_calls),
            expected_tools=(),
            predicted_tools=predicted_tools,
            tool_precision=0.0,
            tool_recall=0.0,
            tool_f1=0.0,
            failure_category="extra_tool",
            error_detail=(
                f"Expected abstention on irrelevance case, but called: {', '.join(predicted_tools)}"
            ),
        )

    # Non-irrelevance cases
    if parse_error:
        return BFCLEvalResult(
            case_id=case.case_id,
            category=case.category,
            passed=False,
            is_irrelevance=False,
            abstained=False,
            predicted_calls=(),
            expected_tools=expected_tools,
            predicted_tools=(),
            tool_precision=0.0,
            tool_recall=0.0,
            tool_f1=0.0,
            failure_category="parse_or_empty",
            error_detail="Failed to parse tool call syntax from model output",
        )

    if not predicted_calls:
        failure_cat = "parse_or_empty" if not response_text.strip() else "missing_tool"
        detail = (
            "Empty model response"
            if not response_text.strip()
            else f"No tool calls emitted; expected {', '.join(expected_tools)}"
        )
        return BFCLEvalResult(
            case_id=case.case_id,
            category=case.category,
            passed=False,
            is_irrelevance=False,
            abstained=True,
            predicted_calls=(),
            expected_tools=expected_tools,
            predicted_tools=(),
            tool_precision=0.0,
            tool_recall=0.0,
            tool_f1=0.0,
            failure_category=failure_cat,
            error_detail=detail,
        )

    pred_counter = Counter(predicted_tools)
    exp_counter = Counter(expected_tools)

    if pred_counter != exp_counter:
        unexpected_names = set(pred_counter) - set(exp_counter)
        missing_names = set(exp_counter) - set(pred_counter)
        if len(predicted_calls) > len(case.ground_truth) and not missing_names:
            failure_cat = "extra_tool"
            detail = (
                f"Extra tool call(s): predicted {list(predicted_tools)}, "
                f"expected {list(expected_tools)}"
            )
        elif unexpected_names and (
            len(predicted_calls) <= len(case.ground_truth) or bool(missing_names)
        ):
            failure_cat = "wrong_tool"
            detail = (
                f"Wrong tool(s) {sorted(unexpected_names)}: predicted {list(predicted_tools)}, "
                f"expected {list(expected_tools)}"
            )
        elif len(predicted_calls) < len(case.ground_truth):
            failure_cat = "missing_tool"
            detail = (
                f"Missing tool call(s): predicted {list(predicted_tools)}, "
                f"expected {list(expected_tools)}"
            )
        else:
            failure_cat = "extra_tool"
            detail = (
                f"Tool call multiplicity mismatch: predicted {list(predicted_tools)}, "
                f"expected {list(expected_tools)}"
            )
        return BFCLEvalResult(
            case_id=case.case_id,
            category=case.category,
            passed=False,
            is_irrelevance=False,
            abstained=False,
            predicted_calls=tuple(predicted_calls),
            expected_tools=expected_tools,
            predicted_tools=predicted_tools,
            tool_precision=precision,
            tool_recall=recall,
            tool_f1=f1,
            failure_category=failure_cat,
            error_detail=detail,
        )

    # Order-independent 1-to-1 matching between predicted calls and ground-truth calls
    unmatched_gt = list(range(len(case.ground_truth)))
    mismatch_reasons: list[str] = []
    for pred_call in predicted_calls:
        matched_idx: int | None = None
        last_reason = ""
        for gt_idx in unmatched_gt:
            gt_call = case.ground_truth[gt_idx]
            if gt_call.name != pred_call.name:
                continue
            ok, reason = _call_matches_ground_truth(pred_call, gt_call)
            if ok:
                matched_idx = gt_idx
                break
            last_reason = reason
        if matched_idx is not None:
            unmatched_gt.remove(matched_idx)
        else:
            mismatch_reasons.append(last_reason or f"{pred_call.name}: argument mismatch")

    if not unmatched_gt and not mismatch_reasons:
        return BFCLEvalResult(
            case_id=case.case_id,
            category=case.category,
            passed=True,
            is_irrelevance=False,
            abstained=False,
            predicted_calls=tuple(predicted_calls),
            expected_tools=expected_tools,
            predicted_tools=predicted_tools,
            tool_precision=precision,
            tool_recall=recall,
            tool_f1=f1,
        )

    return BFCLEvalResult(
        case_id=case.case_id,
        category=case.category,
        passed=False,
        is_irrelevance=False,
        abstained=False,
        predicted_calls=tuple(predicted_calls),
        expected_tools=expected_tools,
        predicted_tools=predicted_tools,
        tool_precision=precision,
        tool_recall=recall,
        tool_f1=f1,
        failure_category="bad_args",
        error_detail="; ".join(mismatch_reasons),
    )


def format_bfcl_system_prompt(
    tools: Sequence[BFCLToolSchema],
    *,
    header: str = DEFAULT_BFCL_SYSTEM_PROMPT,
) -> str:
    """Render a deterministic system prompt containing the active BFCL tool schemas."""
    if not tools:
        return f"{header}\n\n# Tool Schemas\n[]"
    schemas = [tool.to_openai_tool() for tool in tools]
    return f"{header}\n\n# Tool Schemas\n{to_json(schemas, indent=2)}"


def _resolve_router_output(
    case: BFCLCase,
    router: BFCLRouterCallback | None,
) -> tuple[tuple[BFCLToolSchema, ...], float, tuple[str, ...], bool]:
    if router is None:
        return case.tools, 0.0, (), False

    t0 = time.perf_counter()
    raw = router(case)
    elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)

    if isinstance(raw, BFCLRouteResult):
        latency = raw.router_latency_ms if raw.router_latency_ms is not None else elapsed_ms
        return raw.selected_tools, round(latency, 3), raw.selected_experts, raw.policy_violation

    tools_by_name = {tool.name: tool for tool in case.tools}
    selected: list[BFCLToolSchema] = []
    for item in raw:
        if isinstance(item, BFCLToolSchema):
            selected.append(item)
        elif isinstance(item, str) and item in tools_by_name:
            selected.append(tools_by_name[item])
    return tuple(selected), round(elapsed_ms, 3), (), False


def _summarize_trace_slice(traces: Sequence[Mapping[str, object]]) -> dict[str, object]:
    total = len(traces)
    if total == 0:
        return {
            "total": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "mean_tool_f1": 0.0,
            "mean_input_tokens": 0.0,
            "mean_output_tokens": 0.0,
            "mean_ttft_ms": 0.0,
            "mean_total_latency_ms": 0.0,
            "mean_router_latency_ms": 0.0,
        }
    passed = sum(1 for t in traces if bool(t["passed"]))
    irrel_traces = [t for t in traces if bool(t.get("is_irrelevance"))]
    summary: dict[str, object] = {
        "total": total,
        "passed": passed,
        "pass_rate": passed / total,
        "mean_tool_f1": statistics.mean(float(cast(Any, t["tool_f1"])) for t in traces),
        "mean_input_tokens": statistics.mean(float(cast(Any, t["input_tokens"])) for t in traces),
        "mean_output_tokens": statistics.mean(float(cast(Any, t["output_tokens"])) for t in traces),
        "mean_ttft_ms": statistics.mean(float(cast(Any, t["ttft_ms"])) for t in traces),
        "mean_total_latency_ms": statistics.mean(
            float(cast(Any, t["total_latency_ms"])) for t in traces
        ),
        "mean_router_latency_ms": statistics.mean(
            float(cast(Any, t["router_latency_ms"])) for t in traces
        ),
    }
    if irrel_traces:
        summary["irrelevance_abstention_rate"] = sum(
            1 for t in irrel_traces if bool(t.get("abstained"))
        ) / len(irrel_traces)
    return summary


def run_bfcl_eval(
    cases: Sequence[BFCLCase],
    client: InferenceTransport,
    *,
    model: str,
    seeds: Sequence[int] = (0,),
    arm: str = "full-prompt",
    run_id: str = "bfcl-eval",
    revision: str = "unknown",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    router: BFCLRouterCallback | None = None,
    system_prompt_header: str = DEFAULT_BFCL_SYSTEM_PROMPT,
    output_dir: Path | None = None,
) -> dict[str, object]:
    """Run BFCL v3 evaluation against any ``InferenceTransport`` and optional router.

    Returns a JSON-serializable dictionary with ``overall`` metrics, per-category
    breakdowns in ``categories``, and standard per-case trace dicts in ``traces``.
    """
    if not cases:
        raise SchemaValidationError("cases", "must contain at least one BFCLCase")
    if not seeds:
        raise SchemaValidationError("seeds", "must contain at least one seed")

    traces: list[dict[str, object]] = []
    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)

    for seed in seeds:
        for case in cases:
            selected_tools, router_latency_ms, selected_experts, policy_violation = (
                _resolve_router_output(case, router)
            )
            routed_tool_names = tuple(tool.name for tool in selected_tools)

            system_prompt = format_bfcl_system_prompt(
                selected_tools,
                header=system_prompt_header,
            )
            system_prompt_sha256 = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()

            request = InferenceRequest(
                model=model,
                system_prompt=system_prompt,
                user_prompt=case.prompt,
                seed=seed,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            response = client.complete(request)
            eval_res = evaluate_bfcl_case(case, response.text)

            failure_category = eval_res.failure_category
            error_detail = eval_res.error_detail
            passed = eval_res.passed

            # Attribute policy violations or router misses when a router is active
            routing_dict: dict[str, object] | None = None
            if router is not None:
                expected_set = set(eval_res.expected_tools)
                routed_set = set(routed_tool_names)
                if expected_set:
                    r_overlap = len(expected_set & routed_set)
                    r_prec = r_overlap / len(routed_set) if routed_set else 0.0
                    r_rec = r_overlap / len(expected_set)
                    r_f1 = (
                        (2.0 * r_prec * r_rec / (r_prec + r_rec)) if (r_prec + r_rec) > 0.0 else 0.0
                    )
                else:
                    r_prec = 1.0 if not routed_set else 0.0
                    r_rec = 1.0
                    r_f1 = 1.0 if not routed_set else 0.0
                routing_dict = {
                    "selected_experts": list(selected_experts),
                    "selected_tools": list(routed_tool_names),
                    "routing_precision": r_prec,
                    "routing_recall": r_rec,
                    "routing_f1": r_f1,
                    "router_latency_ms": router_latency_ms,
                    "policy_violation": policy_violation,
                }
                if policy_violation:
                    passed = False
                    failure_category = "policy_violation"
                    error_detail = "Router flagged a policy violation"
                elif not passed and expected_set and not expected_set.issubset(routed_set):
                    missing_routed = sorted(expected_set - routed_set)
                    failure_category = "router_miss"
                    error_detail = f"Router omitted required tool(s): {', '.join(missing_routed)}"

            trace: dict[str, object] = {
                "run_id": run_id,
                "arm": arm,
                "seed": seed,
                "case_id": case.case_id,
                "category": case.category,
                "model_id": model,
                "revision": revision,
                "passed": passed,
                "status": "pass" if passed else "fail",
                "is_irrelevance": eval_res.is_irrelevance,
                "abstained": eval_res.abstained,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "ttft_ms": response.ttft_ms,
                "total_latency_ms": response.total_latency_ms,
                "router_latency_ms": router_latency_ms,
                "tool_precision": eval_res.tool_precision,
                "tool_recall": eval_res.tool_recall,
                "tool_f1": eval_res.tool_f1,
                "expected_tools": list(eval_res.expected_tools),
                "predicted_tools": list(eval_res.predicted_tools),
                "routed_tools": list(routed_tool_names),
                "routing": routing_dict,
                "failure_category": failure_category,
                "error_detail": error_detail,
                "response_text": response.text,
                "system_prompt_sha256": system_prompt_sha256,
            }
            traces.append(trace)
            by_category[case.category].append(trace)

    category_breakdown = {
        cat: _summarize_trace_slice(by_category[cat]) for cat in sorted(by_category)
    }
    report: dict[str, object] = {
        "run_id": run_id,
        "arm": arm,
        "model": model,
        "seeds": list(seeds),
        "num_cases": len(cases),
        "num_traces": len(traces),
        "overall": _summarize_trace_slice(traces),
        "categories": category_breakdown,
        "traces": traces,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "bfcl_results.json").write_text(
            to_json(report, indent=2) + "\n",
            encoding="utf-8",
        )
        jsonl_lines = [to_json(trace, indent=None) for trace in traces]
        (output_dir / "bfcl_traces.jsonl").write_text(
            "\n".join(jsonl_lines) + "\n",
            encoding="utf-8",
        )

    return report
