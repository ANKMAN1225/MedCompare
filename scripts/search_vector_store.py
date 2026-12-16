import argparse
import json
import logging
from pathlib import Path

from medcompare.config import get_settings
from medcompare.embeddings.generator import EmbeddingGenerator
from medcompare.vector_store.store import LocalVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Query Phase 4 Vector Store.")
    parser.add_argument(
        "--query",
        required=True,
        help="Search query string (e.g., 'What are the side effects of Tylenol?')"
    )
    parser.add_argument(
        "--vector-dir",
        default=str(settings.vector_store_dir),
        help="Path to vector store directory."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top matches to return."
    )
    parser.add_argument(
        "--model",
        default=settings.embedding_model_name,
        help="Embedding model name to embed query."
    )
    parser.add_argument(
        "--brand",
        default=None,
        help="Optional brand_name metadata filter."
    )

    args = parser.parse_args()

    vector_store = LocalVectorStore(persist_dir=args.vector_dir)
    if vector_store.count() == 0:
        logger.error(f"Vector store at {args.vector_dir} is empty or missing.")
        return

    generator = EmbeddingGenerator(model_name=args.model)
    query_emb = generator.embed_text(args.query)

    filter_meta = {}
    if args.brand:
        filter_meta["brand_name"] = args.brand

    results = vector_store.search(
        query_embedding=query_emb,
        top_k=args.top_k,
        filter_metadata=filter_meta if filter_meta else None
    )

    print("\n--- Search Results ---")
    for idx, res in enumerate(results, 1):
        print(f"\n[{idx}] Score: {res['score']:.4f} | Chunk ID: {res['id']}")
        print(f"Metadata: {json.dumps(res['metadata'])}")
        print(f"Content snippet: {res['text'][:250]}...")


if __name__ == "__main__":
    main()
