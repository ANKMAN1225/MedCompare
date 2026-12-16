import tempfile
from pathlib import Path
from medcompare.vector_store.store import LocalVectorStore
from medcompare.embeddings.generator import EmbeddingGenerator


def test_vector_store_add_and_search():
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = LocalVectorStore(persist_dir=tmp_dir)
        generator = EmbeddingGenerator(use_fallback_if_unavailable=True)

        texts = [
            "Tylenol causes liver injury at high doses.",
            "Ibuprofen causes stomach ulcers.",
            "Amoxicillin is an antibiotic used for bacterial infections."
        ]
        ids = ["c1", "c2", "c3"]
        embeddings = generator.embed_batch(texts)
        metadatas = [
            {"brand_name": "Tylenol", "generic_name": "acetaminophen"},
            {"brand_name": "Advill", "generic_name": "ibuprofen"},
            {"brand_name": "Amoxil", "generic_name": "amoxicillin"},
        ]

        store.add_documents(ids=ids, texts=texts, embeddings=embeddings, metadatas=metadatas)

        assert store.count() == 3

        # Query search
        q_emb = generator.embed_text("liver toxicity")
        results = store.search(query_embedding=q_emb, top_k=2)

        assert len(results) <= 2
        assert "id" in results[0]
        assert "score" in results[0]
        store.close()


def test_vector_store_metadata_filtering():
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = LocalVectorStore(persist_dir=tmp_dir)
        generator = EmbeddingGenerator(use_fallback_if_unavailable=True)

        texts = ["Text A", "Text B"]
        ids = ["1", "2"]
        embeddings = generator.embed_batch(texts)
        metadatas = [{"category": "A"}, {"category": "B"}]

        store.add_documents(ids=ids, texts=texts, embeddings=embeddings, metadatas=metadatas)

        q_emb = generator.embed_text("Text query")
        res = store.search(query_embedding=q_emb, top_k=5, filter_metadata={"category": "B"})

        assert len(res) == 1
        assert res[0]["id"] == "2"
        store.close()


def test_vector_store_multiple_metadata_filters():
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = LocalVectorStore(persist_dir=tmp_dir)
        try:
            store.add_documents(
                ids=["match", "wrong-section", "wrong-brand"],
                texts=["Matching label", "Different section", "Different brand"],
                embeddings=[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
                metadatas=[
                    {"brand_name": "Example", "section": "warnings"},
                    {"brand_name": "Example", "section": "dosage"},
                    {"brand_name": "Other", "section": "warnings"},
                ],
            )

            results = store.search(
                query_embedding=[1.0, 0.0],
                top_k=5,
                filter_metadata={"brand_name": "Example", "section": "warnings"},
            )

            assert [result["id"] for result in results] == ["match"]
        finally:
            store.close()


def test_vector_store_persistence():
    with tempfile.TemporaryDirectory() as tmp_dir:
        store1 = LocalVectorStore(persist_dir=tmp_dir)
        generator = EmbeddingGenerator(use_fallback_if_unavailable=True)

        store1.add_documents(
            ids=["doc1"],
            texts=["Persistent document text"],
            embeddings=generator.embed_batch(["Persistent document text"]),
            metadatas=[{"source": "test"}]
        )
        store1.save()
        store1.close()

        # Reload in fresh store instance
        store2 = LocalVectorStore(persist_dir=tmp_dir)
        assert store2.count() == 1
        assert store2.ids[0] == "doc1"
        assert store2.texts[0] == "Persistent document text"
        assert store2.metadatas[0] == {"source": "test"}
        store2.close()


def test_vector_store_upserts_and_ignores_null_metadata():
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = LocalVectorStore(persist_dir=tmp_dir)
        store.add_documents(
            ids=["doc1"],
            texts=["Original"],
            embeddings=[[1.0, 0.0]],
            metadatas=[{"source": "test", "optional": None}],
        )
        store.add_documents(
            ids=["doc1"],
            texts=["Updated"],
            embeddings=[[0.0, 1.0]],
            metadatas=[{"source": "updated"}],
        )

        assert store.count() == 1
        result = store.search(query_embedding=[0.0, 1.0], top_k=1)
        assert result[0]["text"] == "Updated"
        assert result[0]["metadata"] == {"source": "updated"}
        store.close()


def test_vector_store_batches_large_upsert():
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = LocalVectorStore(persist_dir=tmp_dir)
        try:
            total = 5_500
            for start in range(0, total, 1_000):
                end = min(start + 1_000, total)
                store.add_documents(
                    ids=[f"doc-{index}" for index in range(start, end)],
                    texts=[f"Document {index}" for index in range(start, end)],
                    embeddings=[[1.0, 0.0] for _ in range(start, end)],
                )

            assert store.count() == total
        finally:
            store.close()
