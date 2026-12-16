"""Evaluate US answer faithfulness via manual annotations or automated LLM-as-judge."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from medcompare.config import get_settings
from medcompare.embeddings.generator import EmbeddingGenerator
from medcompare.evaluation.faithfulness import (
    evaluate_faithfulness,
    judge_answer_faithfulness,
    load_faithfulness_cases,
    validate_evidence_chunk_ids,
)
from medcompare.evaluation.retrieval import load_us_chunks
from medcompare.graph.builder import KnowledgeGraphBuilder
from medcompare.graph.query import GraphQueryEngine
from medcompare.rag.engine import RAGEngine
from medcompare.rag.llm_client import LLMClient
from medcompare.vector_store.pgvector_store import PgVectorStore
from medcompare.vector_store.store import LocalVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _run_auto_eval(drugs: list[str]) -> dict[str, object]:
    settings = get_settings()
    if os.getenv("PGVECTOR_HOST") and os.getenv("PGVECTOR_PASSWORD"):
        vector_store = PgVectorStore()
    else:
        vector_store = LocalVectorStore(settings.vector_store_dir)

    try:
        embed_gen = EmbeddingGenerator(model_name=settings.embedding_model_name)
        graph_engine = GraphQueryEngine(KnowledgeGraphBuilder())
        llm_client = LLMClient(api_key=settings.gemini_api_key, model_name=settings.llm_model_name)
        rag = RAGEngine(vector_store, embed_gen, graph_engine, llm_client)

        cases = []
        guardrails: dict[str, dict[str, bool]] = {}
        for drug in drugs:
            logger.info("Running RAG + LLM faithfulness judge for '%s'...", drug)
            rag_result = rag.explain(drug_name=drug)
            case, checks = judge_answer_faithfulness(
                case_id=f"explain_{drug.lower().replace(' ', '_')}",
                answer=rag_result["answer"],
                sources=rag_result["sources"],
                llm_client=llm_client,
            )
            cases.append(case)
            guardrails[case.case_id] = checks

        report = evaluate_faithfulness(cases)
        report["mode"] = "automated_llm_judge"
        report["guardrails"] = guardrails
        return report
    finally:
        if hasattr(vector_store, "close"):
            vector_store.close()


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate US answer faithfulness.")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Run end-to-end RAG + automated LLM-as-judge evaluation on sample drugs.",
    )
    parser.add_argument(
        "--drugs",
        nargs="+",
        default=["Ibuprofen", "Acetaminophen", "Aspirin"],
        help="Drugs to evaluate when --auto is enabled.",
    )
    parser.add_argument(
        "--cases",
        default=str(settings.data_dir / "evaluation" / "us" / "faithfulness_cases.jsonl"),
        help="Claim-level manual faithfulness annotations in JSONL format.",
    )
    parser.add_argument(
        "--output",
        default=str(settings.data_dir / "evaluation" / "us" / "results" / "faithfulness.json"),
        help="JSON report destination.",
    )
    parser.add_argument(
        "--chunks",
        default=str(settings.data_dir / "processed" / "us" / "chunks.jsonl"),
        help="US chunk source used to validate cited evidence IDs.",
    )
    args = parser.parse_args()

    if args.auto:
        report = _run_auto_eval(args.drugs)
    else:
        cases = load_faithfulness_cases(args.cases)
        chunks = load_us_chunks(args.chunks)
        validate_evidence_chunk_ids(cases, (chunk["chunk_id"] for chunk in chunks))
        report = evaluate_faithfulness(cases)
        report["mode"] = "manual_annotations"

    report.update({"region": "US", "created_at": datetime.now(timezone.utc).isoformat()})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    logger.info("Wrote faithfulness report to %s", output)


if __name__ == "__main__":
    main()
