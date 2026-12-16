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
    parser = argparse.ArgumentParser(description="Build Phase 4 Vector Index from cleaned drug label chunks.")
    parser.add_argument(
        "--input",
        default=str(settings.data_dir / "processed" / "us" / "chunks.jsonl"),
        help="Path to input chunks JSONL file."
    )
    parser.add_argument(
        "--output-dir",
        default=str(settings.vector_store_dir),
        help="Path to store vector index."
    )
    parser.add_argument(
        "--model",
        default=settings.embedding_model_name,
        help="Embedding model name to use."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding generation."
    )
    parser.add_argument(
        "--upsert-batch-size",
        type=int,
        default=1_000,
        help="Number of records written to ChromaDB per upsert (must stay below Chroma's limit).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of chunks for indexing."
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    logger.info(f"Building Vector Index from {input_path}")
    if not input_path.exists():
        logger.error(f"Input file does not exist: {input_path}")
        return

    generator = EmbeddingGenerator(model_name=args.model)
    vector_store = LocalVectorStore(persist_dir=output_dir)

    chunks = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f):
            if args.limit and line_num >= args.limit:
                break
            if line.strip():
                chunks.append(json.loads(line))

    logger.info(f"Loaded {len(chunks)} chunks to embed.")

    ids = []
    texts = []
    metadatas = []
    batch_texts = []

    for idx, item in enumerate(chunks):
        chunk_id = item.get("chunk_id", f"chunk_{idx}")
        text = item.get("text", item.get("content", ""))
        meta = {
            "canonical_id": item.get("canonical_id"),
            "brand_name": item.get("brand_name"),
            "generic_name": item.get("generic_name"),
            "section": item.get("section"),
        }
        ids.append(chunk_id)
        texts.append(text)
        metadatas.append(meta)

    # Process in batches
    total = len(texts)
    all_embeddings = []
    for i in range(0, total, args.batch_size):
        sub_texts = texts[i : i + args.batch_size]
        embs = generator.embed_batch(sub_texts)
        all_embeddings.extend(embs)
        logger.info(f"Embedded {min(i + args.batch_size, total)}/{total} chunks...")

    for i in range(0, total, args.upsert_batch_size):
        end = min(i + args.upsert_batch_size, total)
        vector_store.add_documents(
            ids=ids[i:end],
            texts=texts[i:end],
            embeddings=all_embeddings[i:end],
            metadatas=metadatas[i:end],
        )
        logger.info(f"Stored {end}/{total} chunks in ChromaDB...")

    vector_store.save()
    vector_store.close()
    logger.info(f"Successfully built vector index with {total} documents at {output_dir}")


if __name__ == "__main__":
    main()
