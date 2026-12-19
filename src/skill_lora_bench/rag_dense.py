"""Dense neural tool/skill retriever with SentenceTransformers and TF-IDF cosine fallback."""

from __future__ import annotations

import importlib
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from skill_lora_bench.arm2 import (
    _is_deterministic_hook_skill,
    _is_hook_tool_name,
    _schema_tool_name,
    _strip_litemcp_hooks_lines,
    compute_routing_metrics,
    has_policy_violation,
)
from skill_lora_bench.models import EvalCase, RoutingMetrics, SchemaValidationError, SkillDoc
from skill_lora_bench.orch_router import filter_schemas_by_tier
from skill_lora_bench.router_client import RouteRequest, RouteResponse

_LOGGER = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
RetrieverBackend = Literal["auto", "sentence-transformers", "tfidf"]


def _tokenize(text: str) -> list[str]:
    normalized = text.replace("_", " ").replace("-", " ").lower()
    return _TOKEN_RE.findall(normalized)


def _dot_product(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(vec_a, vec_b, strict=False))


def _l2_normalize(vec: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(val * val for val in vec))
    if norm <= 0.0:
        return tuple(0.0 for _ in vec)
    return tuple(val / norm for val in vec)


class TFIDFCosineIndex:
    """Deterministic in-memory TF-IDF + cosine similarity retriever for offline CPU execution."""

    def __init__(self, documents: Sequence[tuple[str, str]]) -> None:
        self._doc_ids: list[str] = []
        self._doc_texts: list[str] = []
        raw_tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for doc_id, text in documents:
            tokens = _tokenize(text)
            tf = Counter(tokens)
            self._doc_ids.append(doc_id)
            self._doc_texts.append(text)
            raw_tfs.append(tf)
            for term in tf:
                df[term] += 1

        num_docs = len(self._doc_ids)
        self._idf: dict[str, float] = {
            term: math.log((num_docs + 1.0) / (freq + 1.0)) + 1.0 for term, freq in df.items()
        }

        self._doc_vectors: list[dict[str, float]] = []
        for tf in raw_tfs:
            weights: dict[str, float] = {}
            sq_norm = 0.0
            for term, count in tf.items():
                w = (1.0 + math.log(count)) * self._idf[term]
                weights[term] = w
                sq_norm += w * w
            norm = math.sqrt(sq_norm)
            if norm > 0.0:
                weights = {term: val / norm for term, val in weights.items()}
            self._doc_vectors.append(weights)

    def search(self, query: str, *, top_k: int) -> list[tuple[str, float]]:
        """Return top-k ``(doc_id, cosine_score)`` pairs sorted descending by score."""
        if top_k <= 0 or not self._doc_ids:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        q_tf = Counter(query_tokens)
        q_vec: dict[str, float] = {}
        q_sq_norm = 0.0
        for term, count in q_tf.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            w = (1.0 + math.log(count)) * idf
            q_vec[term] = w
            q_sq_norm += w * w

        q_norm = math.sqrt(q_sq_norm)
        if q_norm <= 0.0:
            return []
        q_vec = {term: val / q_norm for term, val in q_vec.items()}

        scored: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self._doc_ids):
            doc_vec = self._doc_vectors[idx]
            if not doc_vec:
                continue
            score = sum(q_val * doc_vec.get(term, 0.0) for term, q_val in q_vec.items())
            if score > 0.0:
                scored.append((doc_id, round(score, 6)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


class SentenceTransformersIndex:
    """Dense neural embedding index backed by ``sentence_transformers`` with optional reranking."""

    def __init__(
        self,
        documents: Sequence[tuple[str, str]],
        *,
        encoder: Any,
        reranker: Any | None = None,
        rerank_candidates: int = 20,
    ) -> None:
        self._doc_ids: list[str] = [doc_id for doc_id, _ in documents]
        self._doc_texts: list[str] = [text for _, text in documents]
        self._encoder = encoder
        self._reranker = reranker
        self._rerank_candidates = max(1, rerank_candidates)
        self._doc_embeddings: list[tuple[float, ...]] = []

        if self._doc_texts:
            raw_embeddings = self._encode_texts(self._doc_texts)
            self._doc_embeddings = [_l2_normalize(vec) for vec in raw_embeddings]

    def _encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        encoded = self._encoder.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        raw = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
        return [[float(x) for x in row] for row in raw]

    def search(self, query: str, *, top_k: int) -> list[tuple[str, float]]:
        """Embed ``query`` and return top-k ``(doc_id, score)`` pairs with optional reranking."""
        if top_k <= 0 or not self._doc_ids or not query.strip():
            return []

        query_vec = _l2_normalize(self._encode_texts([query])[0])
        bi_scored: list[tuple[int, str, float]] = []
        for idx, doc_id in enumerate(self._doc_ids):
            score = _dot_product(query_vec, self._doc_embeddings[idx])
            bi_scored.append((idx, doc_id, float(score)))

        bi_scored.sort(key=lambda item: (-item[2], item[1]))

        if self._reranker is not None:
            pool_size = min(len(bi_scored), max(top_k, self._rerank_candidates))
            candidates = bi_scored[:pool_size]
            pairs = [(query, self._doc_texts[idx]) for idx, _, _ in candidates]
            raw_scores = self._reranker.predict(pairs)
            score_list = (
                [float(s) for s in raw_scores.tolist()]
                if hasattr(raw_scores, "tolist")
                else [float(s) for s in raw_scores]
            )
            reranked = [
                (doc_id, round(score, 6))
                for (_, doc_id, _), score in zip(candidates, score_list, strict=True)
            ]
            reranked.sort(key=lambda item: (-item[1], item[0]))
            return reranked[:top_k]

        return [(doc_id, round(score, 6)) for _, doc_id, score in bi_scored[:top_k]]


@dataclass(frozen=True)
class DenseRetrievalResult:
    """Result of a single dense retrieval query over skills and tool schemas."""

    selected_skills: tuple[str, ...]
    selected_tools: tuple[str, ...]
    skill_scores: tuple[tuple[str, float], ...]
    tool_scores: tuple[tuple[str, float], ...]
    router_latency_ms: float
    backend: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "selected_skills": list(self.selected_skills),
            "selected_tools": list(self.selected_tools),
            "skill_scores": [[name, score] for name, score in self.skill_scores],
            "tool_scores": [[name, score] for name, score in self.tool_scores],
            "router_latency_ms": self.router_latency_ms,
            "backend": self.backend,
        }


def _load_sentence_transformers_models(
    *,
    embedding_model: str,
    reranker_model: str | None,
    device: str | None,
) -> tuple[Any, Any | None]:
    st_mod: Any = importlib.import_module("sentence_transformers")
    encoder_kwargs: dict[str, object] = {}
    if device is not None:
        encoder_kwargs["device"] = device
    encoder = st_mod.SentenceTransformer(embedding_model, **encoder_kwargs)
    reranker = None
    if reranker_model is not None and reranker_model.strip():
        reranker = st_mod.CrossEncoder(reranker_model.strip(), **encoder_kwargs)
    return encoder, reranker


class DenseToolRetriever:
    """Dense neural skill & tool retriever with automatic TF-IDF + cosine fallback.

    Uses ``SentenceTransformers`` (default ``BAAI/bge-small-en-v1.5``) and optional
    ``CrossEncoder`` reranking (e.g. ``BAAI/bge-reranker-base``) when installed,
    automatically falling back to deterministic TF-IDF + cosine similarity when
    ``sentence-transformers`` is unavailable or ``backend="tfidf"`` is requested.
    """

    def __init__(
        self,
        skills: Sequence[SkillDoc] = (),
        tool_schemas: Sequence[dict[str, object]] = (),
        *,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model: str | None = None,
        backend: RetrieverBackend = "auto",
        rerank_candidates: int = 20,
        device: str | None = None,
    ) -> None:
        if backend not in {"auto", "sentence-transformers", "tfidf"}:
            raise SchemaValidationError(
                "backend",
                "must be one of: auto, sentence-transformers, tfidf",
            )
        if rerank_candidates <= 0:
            raise SchemaValidationError("rerank_candidates", "must be > 0")

        self._embedding_model = embedding_model
        self._reranker_model = reranker_model
        self._rerank_candidates = rerank_candidates

        usable_skills = [skill for skill in skills if not _is_deterministic_hook_skill(skill)]
        self._skill_by_name: dict[str, SkillDoc] = {
            skill.name: _strip_litemcp_hooks_lines(skill) for skill in usable_skills
        }
        self._plugin_by_skill: dict[str, str] = {
            skill.name: skill.plugin for skill in usable_skills
        }
        skill_docs: list[tuple[str, str]] = [
            (
                skill.name,
                f"{skill.name} {skill.plugin} {skill.description} {' '.join(skill.tags)} {skill.body}",
            )
            for skill in usable_skills
        ]

        self._schema_by_name: dict[str, dict[str, object]] = {}
        schema_docs: list[tuple[str, str]] = []
        for schema in tool_schemas:
            name = _schema_tool_name(schema)
            if name is None or _is_hook_tool_name(name):
                continue
            self._schema_by_name[name] = dict(schema)
            desc = str(schema.get("description", ""))
            plugin = str(schema.get("plugin", ""))
            schema_docs.append((name, f"{name} {plugin} {desc}"))

        self._skill_index: TFIDFCosineIndex | SentenceTransformersIndex
        self._tool_index: TFIDFCosineIndex | SentenceTransformersIndex

        if backend == "tfidf":
            self._backend = "tfidf"
            self._skill_index = TFIDFCosineIndex(skill_docs)
            self._tool_index = TFIDFCosineIndex(schema_docs)
        else:
            try:
                encoder, reranker = _load_sentence_transformers_models(
                    embedding_model=embedding_model,
                    reranker_model=reranker_model,
                    device=device,
                )
            except ImportError as exc:
                if backend == "sentence-transformers":
                    raise RuntimeError(
                        "sentence-transformers is required when backend='sentence-transformers'. "
                        "Install `sentence-transformers` or use backend='auto'/'tfidf'."
                    ) from exc
                _LOGGER.info(
                    "sentence-transformers not installed; falling back to deterministic TF-IDF cosine retriever."
                )
                self._backend = "tfidf"
                self._skill_index = TFIDFCosineIndex(skill_docs)
                self._tool_index = TFIDFCosineIndex(schema_docs)
            else:
                self._backend = (
                    "sentence-transformers+reranker"
                    if reranker is not None
                    else "sentence-transformers"
                )
                self._skill_index = SentenceTransformersIndex(
                    skill_docs,
                    encoder=encoder,
                    reranker=reranker,
                    rerank_candidates=rerank_candidates,
                )
                self._tool_index = SentenceTransformersIndex(
                    schema_docs,
                    encoder=encoder,
                    reranker=reranker,
                    rerank_candidates=rerank_candidates,
                )

    @property
    def backend(self) -> str:
        """Return the active retrieval backend identifier."""
        return self._backend

    @property
    def embedding_model(self) -> str:
        """Return the configured dense embedding model identifier."""
        return self._embedding_model

    @property
    def reranker_model(self) -> str | None:
        """Return the optional CrossEncoder reranker model identifier."""
        return self._reranker_model

    @property
    def plugin_by_skill(self) -> dict[str, str]:
        """Return a copy of the skill-name to plugin mapping."""
        return dict(self._plugin_by_skill)

    def get_skills(self, names: Sequence[str]) -> list[SkillDoc]:
        """Return indexed ``SkillDoc`` instances in the requested order."""
        return [self._skill_by_name[name] for name in names if name in self._skill_by_name]

    def get_schemas(self, names: Sequence[str]) -> list[dict[str, object]]:
        """Return indexed tool schema dicts in the requested order."""
        return [dict(self._schema_by_name[name]) for name in names if name in self._schema_by_name]

    def retrieve(
        self,
        query: str,
        *,
        top_k_skills: int = 3,
        top_k_tools: int = 12,
        include_write: bool = False,
        include_privileged: bool = False,
        apply_tier_gate: bool = True,
    ) -> DenseRetrievalResult:
        """Retrieve top-k skills and tools with exact wall-clock ``router_latency_ms``."""
        started = time.perf_counter()
        ranked_skills = self._skill_index.search(query, top_k=top_k_skills)

        # Search over full tool index when tier gating is enabled so filtered-out
        # higher-tier tools do not starve lower-tier allowed tools.
        tool_search_k = len(self._schema_by_name) if apply_tier_gate else top_k_tools
        raw_ranked_tools = self._tool_index.search(query, top_k=tool_search_k)

        if apply_tier_gate and raw_ranked_tools:
            allowed_schemas = filter_schemas_by_tier(
                [
                    self._schema_by_name[name]
                    for name, _ in raw_ranked_tools
                    if name in self._schema_by_name
                ],
                include_write=include_write,
                include_privileged=include_privileged,
            )
            allowed_names = {
                name
                for schema in allowed_schemas
                if (name := _schema_tool_name(schema)) is not None
            }
            ranked_tools = [
                (name, score) for name, score in raw_ranked_tools if name in allowed_names
            ][: max(0, top_k_tools)]
        else:
            ranked_tools = raw_ranked_tools[: max(0, top_k_tools)]

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        return DenseRetrievalResult(
            selected_skills=tuple(name for name, _ in ranked_skills),
            selected_tools=tuple(name for name, _ in ranked_tools),
            skill_scores=tuple(ranked_skills),
            tool_scores=tuple(ranked_tools),
            router_latency_ms=latency_ms,
            backend=self._backend,
        )

    def route(self, request: RouteRequest) -> RouteResponse:
        """Implement ``RouterTransport`` for interoperability with routed benchmark arms."""
        result = self.retrieve(
            request.query,
            top_k_skills=request.top_k_experts,
            top_k_tools=request.top_k_tools,
            include_write=request.include_write,
            include_privileged=request.include_privileged,
            apply_tier_gate=True,
        )
        selected_schemas = self.get_schemas(result.selected_tools)
        return RouteResponse(
            activated_experts=result.selected_skills,
            activated_tools=result.selected_tools,
            tool_schemas=tuple(selected_schemas),
            latency_ms=result.router_latency_ms,
            requires_write=request.include_write,
            provider=f"dense-{self._backend}",
        )

    def compute_routing_metrics(
        self,
        case: EvalCase,
        result: DenseRetrievalResult,
        *,
        selected_schemas: Sequence[Mapping[str, object]] | None = None,
    ) -> RoutingMetrics:
        """Compute routing precision/recall/F1 identical to ``arm5.py`` / ``arm2.py``."""
        schemas = (
            selected_schemas
            if selected_schemas is not None
            else self.get_schemas(result.selected_tools)
        )
        return compute_routing_metrics(
            selected_experts=result.selected_skills,
            selected_tools=result.selected_tools,
            expected_skills=case.expected_skills,
            expected_tools=case.expected_tools,
            latency_ms=result.router_latency_ms,
            plugin_by_skill=self._plugin_by_skill,
            policy_violation=has_policy_violation(case, schemas),
        )
