import pytest
from medcompare.embeddings.generator import EmbeddingGenerator


def test_embedding_generator_single_text():
    generator = EmbeddingGenerator(use_fallback_if_unavailable=True)
    text = "Do not consume alcohol while taking acetaminophen."
    emb = generator.embed_text(text)

    assert isinstance(emb, list)
    assert len(emb) == generator.embedding_dim
    assert all(isinstance(val, float) for val in emb)


def test_embedding_generator_batch():
    generator = EmbeddingGenerator(use_fallback_if_unavailable=True)
    texts = [
        "Acetaminophen is used for pain relief.",
        "Ibuprofen is a nonsteroidal anti-inflammatory drug.",
        "Aspirin may increase risk of bleeding."
    ]
    embs = generator.embed_batch(texts, batch_size=2)

    assert isinstance(embs, list)
    assert len(embs) == len(texts)
    for emb in embs:
        assert len(emb) == generator.embedding_dim


def test_embedding_generator_empty_batch():
    generator = EmbeddingGenerator(use_fallback_if_unavailable=True)
    embs = generator.embed_batch([])
    assert embs == []


def test_fallback_mock_embedding():
    # Force fallback mock
    generator = EmbeddingGenerator(model_name="non_existent_model_xyz", use_fallback_if_unavailable=True)
    assert generator.is_fallback is True

    emb1 = generator.embed_text("Sample text 1")
    emb2 = generator.embed_text("Sample text 1")
    emb3 = generator.embed_text("Sample text 2")

    # Deterministic output verification
    assert emb1 == emb2
    assert emb1 != emb3
