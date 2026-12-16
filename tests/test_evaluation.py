import json

import pytest

from medcompare.evaluation.faithfulness import evaluate_faithfulness, load_faithfulness_cases
from medcompare.evaluation.retrieval import (
    EmbeddingRetriever,
    EvaluationDataError,
    RetrievalCase,
    evaluate_retrieval_rankings,
    load_retrieval_cases,
    validate_relevant_chunk_ids,
)


class _CountingEmbeddingGenerator:
    model_name = "test-model"

    def __init__(self, fail_on_batch: bool = False):
        self.fail_on_batch = fail_on_batch
        self.batch_calls = 0

    def embed_batch(self, texts, batch_size=32):
        self.batch_calls += 1
        if self.fail_on_batch:
            raise AssertionError("The embedding cache should have been used.")
        return [[float(len(text)), 1.0] for text in texts]

    def embed_text(self, text):
        return [float(len(text)), 1.0]


def test_retrieval_metrics_are_macro_averaged():
    cases = [
        RetrievalCase("one", "Question one", frozenset({"a", "c"})),
        RetrievalCase("two", "Question two", frozenset({"d"})),
    ]
    report = evaluate_retrieval_rankings(
        cases,
        {"one": ["a", "b"], "two": ["b", "d"]},
        k_values=[1, 2],
    )

    assert report["summary"]["1"] == {"precision_at_k": 0.5, "recall_at_k": 0.25}
    assert report["summary"]["2"] == {"precision_at_k": 0.5, "recall_at_k": 0.75}


def test_retrieval_cases_require_relevant_chunk_ids(tmp_path):
    source = tmp_path / "cases.jsonl"
    source.write_text(json.dumps({"case_id": "one", "query": "Question"}) + "\n", encoding="utf-8")

    with pytest.raises(EvaluationDataError):
        load_retrieval_cases(source)


def test_retrieval_cases_load_optional_metadata_filter(tmp_path):
    source = tmp_path / "cases.jsonl"
    source.write_text(
        json.dumps(
            {
                "case_id": "one",
                "query": "Question",
                "relevant_chunk_ids": ["c1"],
                "filter_metadata": {"brand_name": "Example product"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    case = load_retrieval_cases(source)[0]

    assert case.filter_metadata == {"brand_name": "Example product"}


def test_retrieval_cases_require_ids_from_the_evaluated_corpus():
    case = RetrievalCase("one", "Question", frozenset({"missing"}))

    with pytest.raises(EvaluationDataError, match="absent from the US corpus"):
        validate_relevant_chunk_ids([case], [{"chunk_id": "present"}])


def test_embedding_retriever_reuses_matching_corpus_cache(tmp_path):
    chunks = [
        {"chunk_id": "one", "text": "short", "brand_name": "A"},
        {"chunk_id": "two", "text": "longer", "brand_name": "B"},
    ]
    first_generator = _CountingEmbeddingGenerator()
    first = EmbeddingRetriever(chunks, first_generator, embedding_cache_dir=tmp_path)
    second_generator = _CountingEmbeddingGenerator(fail_on_batch=True)
    second = EmbeddingRetriever(chunks, second_generator, embedding_cache_dir=tmp_path)

    assert first.cache_hit is False
    assert first_generator.batch_calls == 1
    assert second.cache_hit is True
    assert second.search_ids("short", 1, {"brand_name": "A"}) == ["one"]


def test_faithfulness_metrics_are_claim_weighted(tmp_path):
    source = tmp_path / "faithfulness.jsonl"
    source.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "case_id": "one",
                        "claims": [
                            {"text": "Supported", "verdict": "supported", "evidence_chunk_ids": ["c1"]},
                            {"text": "Unsupported", "verdict": "unsupported", "evidence_chunk_ids": []},
                        ],
                    }
                ),
                json.dumps(
                    {
                        "case_id": "two",
                        "claims": [
                            {"text": "Contradicted", "verdict": "contradicted", "evidence_chunk_ids": ["c2"]}
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = evaluate_faithfulness(load_faithfulness_cases(source))

    assert report["faithfulness"] == pytest.approx(1 / 3)
    assert report["unsupported_rate"] == pytest.approx(1 / 3)
    assert report["contradiction_rate"] == pytest.approx(1 / 3)


def test_automated_faithfulness_judge_parses_and_validates_claims():
    from medcompare.evaluation.faithfulness import judge_answer_faithfulness

    class _StubJudgeLLM:
        def generate(self, _prompt: str, **_kwargs) -> str:
            return json.dumps(
                {
                    "claims": [
                        {
                            "text": "Ibuprofen relieves pain.",
                            "verdict": "supported",
                            "evidence_chunk_ids": ["c1", "invented_id"],
                        },
                        {
                            "text": "It cures all diseases.",
                            "verdict": "unsupported",
                            "evidence_chunk_ids": [],
                        },
                    ]
                }
            )

    case, checks = judge_answer_faithfulness(
        case_id="explain_ibuprofen",
        answer="Ibuprofen relieves pain. Always talk to your doctor or pharmacist.",
        sources=[{"chunk_id": "c1", "section": "indications", "text": "For mild pain."}],
        llm_client=_StubJudgeLLM(),
    )
    assert len(case.claims) == 2
    assert case.claims[0].evidence_chunk_ids == ("c1",)
    assert checks["has_safety_note"] is True
    assert checks["no_leaked_chunk_ids"] is True
