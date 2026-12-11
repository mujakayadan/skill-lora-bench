"""Okapi BM25 skill & tool retrieval challenger baseline (``rag-bm25``)."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from skill_lora_bench.arm1 import evaluate_response, format_system_prompt, sha256_text, write_traces
from skill_lora_bench.arm2 import (
    _is_deterministic_hook_skill,
    _is_hook_tool_name,
    _schema_tool_name,
    _strip_litemcp_hooks_lines,
    compute_routing_metrics,
    has_policy_violation,
)
from skill_lora_bench.inference import InferenceRequest, InferenceTransport
from skill_lora_bench.models import (
    ArmName,
    BenchmarkManifest,
    EvalCase,
    RunTrace,
    SkillDoc,
)
from skill_lora_bench.security import validate_model_ref

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    normalized = text.replace("_", " ").replace("-", " ").lower()
    return _TOKEN_RE.findall(normalized)


class BM25Index:
    """In-memory Okapi BM25 retriever for skills and tool schemas without policy gating."""

    def __init__(
        self,
        documents: Sequence[tuple[str, str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._k1 = k1
        self._b = b
        self._doc_ids: list[str] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()

        for doc_id, text in documents:
            tokens = _tokenize(text)
            tf = Counter(tokens)
            self._doc_ids.append(doc_id)
            self._doc_tf.append(tf)
            self._doc_len.append(len(tokens))
            for term in tf:
                self._df[term] += 1

        num_docs = len(self._doc_ids)
        self._avg_dl = (sum(self._doc_len) / num_docs) if num_docs > 0 else 1.0
        self._idf: dict[str, float] = {}
        for term, freq in self._df.items():
            # Standard Robertson/Sparck Jones IDF with +1 smoothing.
            self._idf[term] = math.log(1.0 + (num_docs - freq + 0.5) / (freq + 0.5))

    def search(self, query: str, *, top_k: int) -> list[tuple[str, float]]:
        """Return top-k ``(doc_id, score)`` pairs sorted descending by BM25 score."""
        if top_k <= 0 or not self._doc_ids:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scored: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self._doc_ids):
            tf = self._doc_tf[idx]
            dl = self._doc_len[idx]
            score = 0.0
            for term in query_tokens:
                term_tf = tf.get(term, 0)
                if term_tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = term_tf + self._k1 * (1.0 - self._b + self._b * (dl / self._avg_dl))
                score += idf * ((term_tf * (self._k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((doc_id, score))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


def run_rag_bm25(
    manifest: BenchmarkManifest,
    skills: Sequence[SkillDoc],
    cases: Sequence[EvalCase],
    client: InferenceTransport,
    *,
    tool_schemas: Sequence[dict[str, object]] = (),
    output_dir: Path | None = None,
) -> list[RunTrace]:
    """Execute the pure BM25 RAG challenger baseline (no tier/policy gating)."""
    validate_model_ref(manifest.model)
    arm: ArmName = "rag-bm25"

    usable_skills = [skill for skill in skills if not _is_deterministic_hook_skill(skill)]
    skill_by_name = {skill.name: _strip_litemcp_hooks_lines(skill) for skill in usable_skills}
    skill_docs = [
        (
            skill.name,
            f"{skill.name} {skill.plugin} {skill.description} {' '.join(skill.tags)} {skill.body}",
        )
        for skill in usable_skills
    ]
    skill_index = BM25Index(skill_docs)

    usable_schemas: list[dict[str, object]] = []
    schema_by_name: dict[str, dict[str, object]] = {}
    schema_docs: list[tuple[str, str]] = []
    for schema in tool_schemas:
        name = _schema_tool_name(schema)
        if name is None or _is_hook_tool_name(name):
            continue
        usable_schemas.append(schema)
        schema_by_name[name] = schema
        desc = str(schema.get("description", ""))
        plugin = str(schema.get("plugin", ""))
        schema_docs.append((name, f"{name} {plugin} {desc}"))
    schema_index = BM25Index(schema_docs)

    traces: list[RunTrace] = []
    for seed in manifest.seeds:
        for case in cases:
            started = time.perf_counter()
            ranked_skills = skill_index.search(case.prompt, top_k=manifest.top_k_experts)
            ranked_tools = schema_index.search(case.prompt, top_k=manifest.top_k_tools)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

            selected_skill_names = [name for name, _ in ranked_skills]
            selected_tool_list = [name for name, _ in ranked_tools]
            selected_skills = [skill_by_name[name] for name in selected_skill_names]
            selected_schemas = [schema_by_name[name] for name in selected_tool_list]

            system_prompt = format_system_prompt(
                selected_skills,
                selected_schemas,
                header="Follow the retrieved skills and tool schemas below.",
            )
            system_prompt_sha256 = sha256_text(system_prompt)
            response = client.complete(
                InferenceRequest(
                    model=manifest.model.model_id,
                    system_prompt=system_prompt,
                    user_prompt=case.prompt,
                    seed=seed,
                    temperature=manifest.temperature,
                    max_tokens=manifest.max_tokens,
                )
            )
            routing_metrics = compute_routing_metrics(
                selected_experts=selected_skill_names,
                selected_tools=selected_tool_list,
                expected_skills=case.expected_skills,
                expected_tools=case.expected_tools,
                latency_ms=latency_ms,
                policy_violation=has_policy_violation(case, selected_schemas),
            )
            traces.append(
                RunTrace(
                    run_id=manifest.run_id,
                    arm=arm,
                    seed=seed,
                    case_id=case.case_id,
                    model_id=manifest.model.model_id,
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
