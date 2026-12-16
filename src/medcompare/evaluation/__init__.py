"""Evaluation utilities for MedCompare retrieval and answer quality."""

from .faithfulness import (
    FaithfulnessCase,
    evaluate_faithfulness,
    judge_answer_faithfulness,
    load_faithfulness_cases,
)
from .retrieval import (
    EmbeddingRetriever,
    RetrievalCase,
    evaluate_retrieval_rankings,
    load_retrieval_cases,
)

__all__ = [
    "EmbeddingRetriever",
    "FaithfulnessCase",
    "RetrievalCase",
    "evaluate_faithfulness",
    "evaluate_retrieval_rankings",
    "judge_answer_faithfulness",
    "load_faithfulness_cases",
    "load_retrieval_cases",
]
