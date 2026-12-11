"""Deterministic loaders for SKILL.md corpora and evaluation suites."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from skill_lora_bench.models import EvalCase, SchemaValidationError, SkillDoc


def _strip_matching_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _parse_inline_list(raw: str, field: str) -> tuple[str, ...]:
    inner = raw[1:-1].strip()
    if not inner:
        return ()
    items: list[str] = []
    for part in inner.split(","):
        cleaned = _strip_matching_quotes(part.strip()).strip()
        if not cleaned:
            raise SchemaValidationError(field, "list items must not be empty")
        items.append(cleaned)
    return tuple(items)


def _parse_frontmatter(
    content: str,
    relative_path: str,
) -> tuple[dict[str, str | tuple[str, ...]], str]:
    normalized = content.removeprefix("\ufeff").replace("\r\n", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].strip() != "---":
        raise SchemaValidationError(relative_path, "missing opening YAML frontmatter '---'")

    closing_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            closing_idx = idx
            break
    if closing_idx is None:
        raise SchemaValidationError(relative_path, "missing closing YAML frontmatter '---'")

    metadata: dict[str, str | tuple[str, ...]] = {}
    list_key: str | None = None
    list_items: list[str] = []
    block_key: str | None = None
    block_lines: list[str] = []

    def _flush_pending() -> None:
        nonlocal list_key, list_items, block_key, block_lines
        if list_key is not None:
            metadata[list_key] = tuple(list_items)
            list_key = None
            list_items = []
        if block_key is not None:
            metadata[block_key] = " ".join(block_lines).strip()
            block_key = None
            block_lines = []

    for raw_line in lines[1:closing_idx]:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if list_key is not None and stripped.startswith("- "):
            item = _strip_matching_quotes(stripped[2:].strip()).strip()
            if not item:
                raise SchemaValidationError(
                    f"{relative_path}.{list_key}", "list item must not be empty"
                )
            list_items.append(item)
            continue

        if block_key is not None and raw_line[:1].isspace():
            block_lines.append(stripped)
            continue

        _flush_pending()

        if ":" not in raw_line:
            raise SchemaValidationError(relative_path, f"malformed frontmatter line: {raw_line!r}")
        key_part, value_part = raw_line.split(":", 1)
        key = key_part.strip()
        if not key or " " in key:
            raise SchemaValidationError(relative_path, f"invalid frontmatter key: {key!r}")

        raw_value = value_part.strip()
        if raw_value in {"|", ">", "|-", ">-"}:
            block_key = key
            block_lines = []
        elif not raw_value:
            list_key = key
            list_items = []
        elif raw_value.startswith("[") and raw_value.endswith("]"):
            metadata[key] = _parse_inline_list(raw_value, f"{relative_path}.{key}")
        else:
            metadata[key] = _strip_matching_quotes(raw_value)

    _flush_pending()
    body = "\n".join(lines[closing_idx + 1 :]).strip()
    return metadata, body


def _derive_plugin(
    root: Path, relative: Path, frontmatter: Mapping[str, str | tuple[str, ...]]
) -> str:
    raw_plugin = frontmatter.get("plugin")
    if isinstance(raw_plugin, str):
        plugin = raw_plugin.strip()
        if not plugin:
            raise SchemaValidationError(
                f"{relative.as_posix()}.plugin", "must not be empty when provided"
            )
        return plugin
    if isinstance(raw_plugin, tuple):
        raise SchemaValidationError(f"{relative.as_posix()}.plugin", "must be a string")

    parts = relative.parts
    if len(parts) >= 2:
        return parts[0]
    return root.name or "default"


def _extract_required_text(
    frontmatter: Mapping[str, str | tuple[str, ...]],
    key: str,
    relative_path: str,
) -> str:
    value = frontmatter.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(f"{relative_path}.{key}", "must be a non-empty string")
    return value.strip()


def _extract_tags(
    frontmatter: Mapping[str, str | tuple[str, ...]],
    relative_path: str,
) -> tuple[str, ...]:
    raw_tags = frontmatter.get("tags")
    if raw_tags is None:
        return ()
    if isinstance(raw_tags, tuple):
        return raw_tags
    stripped = raw_tags.strip()
    if not stripped:
        return ()
    return tuple(part.strip() for part in stripped.split(",") if part.strip())


def load_skill_corpus(root: Path) -> tuple[SkillDoc, ...]:
    """Recursively load and validate SKILL.md files under root in deterministic order."""
    if not root.exists() or not root.is_dir():
        raise SchemaValidationError(
            "root", f"skill corpus root does not exist or is not a directory: {root}"
        )

    docs: list[SkillDoc] = []
    seen_names: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()

    for skill_file in sorted(root.rglob("SKILL.md")):
        if not skill_file.is_file():
            continue
        relative = skill_file.relative_to(root)
        relative_posix = relative.as_posix()
        raw_text = skill_file.read_text(encoding="utf-8")
        normalized_text = raw_text.replace("\r\n", "\n")
        content_sha256 = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()

        frontmatter, body = _parse_frontmatter(normalized_text, relative_posix)
        name = _extract_required_text(frontmatter, "name", relative_posix)
        description = _extract_required_text(frontmatter, "description", relative_posix)
        plugin = _derive_plugin(root, relative, frontmatter)
        tags = _extract_tags(frontmatter, relative_posix)

        if (plugin, name) in seen_pairs or name in seen_names:
            raise SchemaValidationError(
                f"{relative_posix}.name",
                f"duplicate skill name {name!r} (plugin {plugin!r})",
            )
        seen_names.add(name)
        seen_pairs.add((plugin, name))

        docs.append(
            SkillDoc(
                name=name,
                description=description,
                body=body,
                plugin=plugin,
                relative_path=relative_posix,
                content_sha256=content_sha256,
                tags=tags,
            )
        )

    docs.sort(key=lambda doc: (doc.plugin, doc.name, doc.relative_path))
    return tuple(docs)


def _parse_json_items(path: Path, raw_text: str) -> list[object]:
    if path.suffix.lower() == ".jsonl":
        items: list[object] = []
        for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                items.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(
                    f"line {line_no}", f"invalid JSONL line: {exc.msg}"
                ) from exc
        return items

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError("path", f"invalid JSON eval suite: {exc.msg}") from exc

    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        if "cases" not in parsed:
            raise SchemaValidationError("cases", "eval suite JSON object must contain 'cases'")
        raw_cases = parsed["cases"]
        if not isinstance(raw_cases, list):
            raise SchemaValidationError("cases", "must be a JSON array")
        return raw_cases
    raise SchemaValidationError(
        "path", "eval suite JSON must be an array or an object with 'cases'"
    )


def load_eval_suite(path: Path) -> tuple[EvalCase, ...]:
    """Load and validate .json or .jsonl evaluation fixtures sorted by case_id."""
    if not path.exists() or not path.is_file():
        raise SchemaValidationError("path", f"eval suite file does not exist: {path}")
    if path.suffix.lower() not in {".json", ".jsonl"}:
        raise SchemaValidationError(
            "path", f"eval suite must be a .json or .jsonl file, got {path.suffix!r}"
        )

    raw_text = path.read_text(encoding="utf-8")
    raw_items = _parse_json_items(path, raw_text)

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    for index, raw_item in enumerate(raw_items):
        if not isinstance(raw_item, Mapping):
            raise SchemaValidationError(f"cases[{index}]", "must be a JSON object")
        case = EvalCase.from_dict(raw_item)
        if case.case_id in seen_ids:
            raise SchemaValidationError(
                "case_id", f"duplicate evaluation case_id: {case.case_id!r}"
            )
        seen_ids.add(case.case_id)
        cases.append(case)

    cases.sort(key=lambda case: case.case_id)
    return tuple(cases)


def compute_corpus_hash(skills: Sequence[SkillDoc], cases: Sequence[EvalCase]) -> str:
    """Compute a deterministic SHA-256 hex digest over sorted skills and eval cases."""
    sorted_skills = sorted(
        skills,
        key=lambda skill: (skill.plugin, skill.name, skill.relative_path),
    )
    sorted_cases = sorted(cases, key=lambda case: case.case_id)
    payload = {
        "skills": [skill.to_dict() for skill in sorted_skills],
        "cases": [case.to_dict() for case in sorted_cases],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()
