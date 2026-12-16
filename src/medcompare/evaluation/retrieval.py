from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from medcompare.embeddings.generator import EmbeddingGenerator


class EvaluationDataError(ValueError):
    """Raised when hand-labelled evaluation data does not meet the schema."""


@dataclass(frozen=True)
class RetrievalCase:
    """A US retrieval question and the chunks judged relevant to it."""

    case_id: str
    query: str
    relevant_chunk_ids: frozenset[str]
    notes: str | None = None
    filter_metadata: Mapping[str, str] = field(default_factory=dict)


def load_retrieval_cases(path: Path | str) -> list[RetrievalCase]:
    """Load hand-labelled retrieval cases from a JSONL file.

    Each line must contain ``case_id``, ``query``, and a non-empty list of
    ``relevant_chunk_ids``. Chunk IDs are the identifiers in US ``chunks.jsonl``.
    """
    cases: list[RetrievalCase] = []
    seen_ids: set[str] = set()
    source = Path(path)

    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise EvaluationDataError(
                    f"{source}:{line_number} is not valid JSON."
                ) from error
            if not isinstance(item, dict):
                raise EvaluationDataError(f"{source}:{line_number} must be an object.")

            case_id = item.get("case_id")
            query = item.get("query")
            relevant_chunk_ids = item.get("relevant_chunk_ids")
            filter_metadata = item.get("filter_metadata", {})
            if not isinstance(case_id, str) or not case_id.strip():
                raise EvaluationDataError(f"{source}:{line_number} needs a non-empty case_id.")
            if case_id in seen_ids:
                raise EvaluationDataError(f"{source}:{line_number} repeats case_id {case_id!r}.")
            if not isinstance(query, str) or not query.strip():
                raise EvaluationDataError(f"{source}:{line_number} needs a non-empty query.")
            if (
                not isinstance(relevant_chunk_ids, list)
                or not relevant_chunk_ids
                or not all(isinstance(chunk_id, str) and chunk_id for chunk_id in relevant_chunk_ids)
            ):
                raise EvaluationDataError(
                    f"{source}:{line_number} needs a non-empty relevant_chunk_ids list."
                )
            if not isinstance(filter_metadata, dict) or not all(
                isinstance(key, str) and key and isinstance(value, str) and value
                for key, value in filter_metadata.items()
            ):
                raise EvaluationDataError(
                    f"{source}:{line_number} has invalid filter_metadata."
                )

            seen_ids.add(case_id)
            cases.append(
                RetrievalCase(
                    case_id=case_id,
                    query=query,
                    relevant_chunk_ids=frozenset(relevant_chunk_ids),
                    notes=item.get("notes") if isinstance(item.get("notes"), str) else None,
                    filter_metadata=dict(filter_metadata),
                )
            )

    if not cases:
        raise EvaluationDataError(f"{source} does not contain any evaluation cases.")
    return cases


def _unique_ids(ids: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    return [item for item in ids if not (item in seen or seen.add(item))]


def evaluate_retrieval_rankings(
    cases: Sequence[RetrievalCase],
    rankings_by_case: Mapping[str, Sequence[str]],
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, Any]:
    """Calculate macro Precision@k and Recall@k from ranked chunk IDs.

    Precision@k uses ``k`` as its denominator, including when fewer than ``k``
    chunks are returned. This makes incomplete result sets visible in the score.
    """
    if not cases:
        raise ValueError("At least one retrieval case is required.")
    ks = sorted(set(k_values))
    if not ks or any(not isinstance(k, int) or k <= 0 for k in ks):
        raise ValueError("k_values must contain one or more positive integers.")

    per_case: list[dict[str, Any]] = []
    totals = {k: {"precision": 0.0, "recall": 0.0} for k in ks}
    for case in cases:
        ranked_ids = _unique_ids(rankings_by_case.get(case.case_id, []))
        metrics: dict[str, dict[str, float]] = {}
        for k in ks:
            hits = sum(chunk_id in case.relevant_chunk_ids for chunk_id in ranked_ids[:k])
            precision = hits / k
            recall = hits / len(case.relevant_chunk_ids)
            metrics[str(k)] = {"precision_at_k": precision, "recall_at_k": recall}
            totals[k]["precision"] += precision
            totals[k]["recall"] += recall
        per_case.append({"case_id": case.case_id, "metrics": metrics})

    case_count = len(cases)
    summary = {
        str(k): {
            "precision_at_k": totals[k]["precision"] / case_count,
            "recall_at_k": totals[k]["recall"] / case_count,
        }
        for k in ks
    }
    return {"case_count": case_count, "k_values": ks, "summary": summary, "per_case": per_case}


def validate_relevant_chunk_ids(
    cases: Sequence[RetrievalCase], chunks: Sequence[Mapping[str, Any]]
) -> None:
    """Ensure every hand-labelled relevant ID exists in the US corpus."""
    available_ids = {
        chunk_id
        for chunk in chunks
        if isinstance((chunk_id := chunk.get("chunk_id")), str) and chunk_id
    }
    missing_by_case = {
        case.case_id: sorted(case.relevant_chunk_ids - available_ids)
        for case in cases
        if case.relevant_chunk_ids - available_ids
    }
    if missing_by_case:
        details = "; ".join(
            f"{case_id}: {', '.join(chunk_ids)}"
            for case_id, chunk_ids in missing_by_case.items()
        )
        raise EvaluationDataError(
            "Hand-labelled relevant_chunk_ids are absent from the US corpus: " + details
        )


class EmbeddingRetriever:
    """In-memory cosine retriever used to compare embedding models fairly."""

    def __init__(
        self,
        chunks: Sequence[Mapping[str, Any]],
        generator: EmbeddingGenerator,
        batch_size: int = 32,
        embedding_cache_dir: Path | str | None = None,
        force_rebuild_cache: bool = False,
    ) -> None:
        if not chunks:
            raise EvaluationDataError("No US chunks were supplied for retrieval evaluation.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.ids: list[str] = []
        self.metadatas: list[Mapping[str, Any]] = []
        texts: list[str] = []
        for chunk in chunks:
            chunk_id = chunk.get("chunk_id")
            text = chunk.get("text")
            if not isinstance(chunk_id, str) or not chunk_id or not isinstance(text, str):
                raise EvaluationDataError("Every chunk needs a non-empty chunk_id and text.")
            self.ids.append(chunk_id)
            self.metadatas.append(chunk)
            texts.append(text)

        self.cache_path: Path | None = None
        self.cache_hit = False
        self.generator = generator
        if embedding_cache_dir is not None:
            self.cache_path = self._cache_path(
                embedding_cache_dir, generator.model_name, self.ids, texts
            )
        self.embeddings = self._load_or_create_embeddings(
            texts, batch_size, force_rebuild_cache
        )
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(self.ids):
            raise EvaluationDataError("Embedding generator returned an invalid corpus matrix.")
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings = self.embeddings / np.where(norms == 0, 1.0, norms)

    @staticmethod
    def _cache_path(
        cache_dir: Path | str,
        model_name: str,
        ids: Sequence[str],
        texts: Sequence[str],
    ) -> Path:
        """Return a cache path that changes with the model or corpus content."""
        digest = hashlib.sha256()
        digest.update(model_name.encode("utf-8"))
        digest.update(b"\0")
        for chunk_id, text in zip(ids, texts):
            digest.update(chunk_id.encode("utf-8"))
            digest.update(b"\0")
            digest.update(text.encode("utf-8"))
            digest.update(b"\0")
        model_digest = hashlib.sha256(model_name.encode("utf-8")).hexdigest()[:12]
        return Path(cache_dir) / f"{model_digest}_{digest.hexdigest()}.npz"

    def _load_or_create_embeddings(
        self,
        texts: Sequence[str],
        batch_size: int,
        force_rebuild_cache: bool,
    ) -> np.ndarray:
        if self.cache_path is not None and self.cache_path.exists() and not force_rebuild_cache:
            try:
                with np.load(self.cache_path, allow_pickle=False) as cached:
                    cached_ids = cached["ids"].tolist()
                    embeddings = np.asarray(cached["embeddings"], dtype=np.float32)
                if cached_ids == self.ids and embeddings.ndim == 2 and embeddings.shape[0] == len(self.ids):
                    self.cache_hit = True
                    return embeddings
            except (KeyError, OSError, ValueError):
                # A partial or obsolete cache is safely replaced below.
                pass

        embeddings = np.asarray(
            self.generator.embed_batch(texts, batch_size=batch_size), dtype=np.float32
        )
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                self.cache_path,
                ids=np.asarray(self.ids),
                embeddings=embeddings,
            )
        return embeddings

    def search_ids(
        self,
        query: str,
        top_k: int,
        filter_metadata: Mapping[str, str] | None = None,
    ) -> list[str]:
        """Return chunk IDs sorted by cosine similarity and optional metadata filter."""
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        query_vector = np.asarray(self.generator.embed_text(query), dtype=np.float32)
        if query_vector.ndim != 1 or query_vector.shape[0] != self.embeddings.shape[1]:
            raise EvaluationDataError("Query embedding dimension does not match corpus embeddings.")
        norm = np.linalg.norm(query_vector)
        if norm:
            query_vector = query_vector / norm
        scores = np.dot(self.embeddings, query_vector)
        matching_indices = np.array(
            [
                index
                for index, metadata in enumerate(self.metadatas)
                if not filter_metadata
                or all(metadata.get(key) == value for key, value in filter_metadata.items())
            ],
            dtype=int,
        )
        if matching_indices.size == 0:
            return []
        ranked_indices = matching_indices[np.argsort(-scores[matching_indices])[:top_k]]
        return [self.ids[index] for index in ranked_indices]


def load_us_chunks(path: Path | str) -> list[dict[str, Any]]:
    """Load US chunks only, rejecting a dataset that contains no US records."""
    chunks: list[dict[str, Any]] = []
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise EvaluationDataError(
                    f"{source}:{line_number} is not valid JSON."
                ) from error
            if isinstance(item, dict) and item.get("region", "US").upper() == "US":
                chunks.append(item)
    if not chunks:
        raise EvaluationDataError(f"{source} contains no US chunks.")
    return chunks
