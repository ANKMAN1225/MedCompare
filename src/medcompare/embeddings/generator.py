from __future__ import annotations

import hashlib
import logging
from typing import Sequence

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generates dense vector embeddings for medical text chunks."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str | None = None,
        use_fallback_if_unavailable: bool = True,
    ):
        self.model_name = model_name
        self.device = device
        self.use_fallback_if_unavailable = use_fallback_if_unavailable
        self._model = None
        self._is_fallback = False
        self._embedding_dim = 384  # Default dimension for all-MiniLM-L6-v2

        self._load_model()

    def _load_model(self) -> None:
        """Load the configured model, or enable the deterministic fallback."""
        try:
            from sentence_transformers import SentenceTransformer

            if self.device is None:
                try:
                    import torch
                    if torch.cuda.is_available():
                        self.device = "cuda"
                        logger.info("CUDA GPU detected and enabled for EmbeddingGenerator.")
                except ImportError:
                    pass

            logger.info(f"Loading SentenceTransformer model: {self.model_name} on device: {self.device or 'cpu'}")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            if hasattr(self._model, "get_embedding_dimension"):
                self._embedding_dim = self._model.get_embedding_dimension()
            else:
                self._embedding_dim = self._model.get_sentence_embedding_dimension()
            self._is_fallback = False
        except Exception as e:
            if self.use_fallback_if_unavailable:
                logger.warning(
                    f"Could not load SentenceTransformer ('{self.model_name}'): {e}. "
                    "Falling back to lightweight deterministic mock embedding generator."
                )
                self._model = None
                self._is_fallback = True
            else:
                raise RuntimeError(
                    f"Failed to load embedding model '{self.model_name}': {e}"
                ) from e

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def is_fallback(self) -> bool:
        return self._is_fallback

    def embed_text(self, text: str) -> list[float]:
        """Generate embedding for a single text string."""
        return self.embed_batch([text])[0]

    def embed_batch(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> list[list[float]]:
        """Generate embeddings for a sequence of texts."""
        if not texts:
            return []

        if self._is_fallback or self._model is None:
            return [self._mock_embed(text) for text in texts]

        embeddings = self._model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return [vec.tolist() for vec in embeddings]

    def _mock_embed(self, text: str) -> list[float]:
        """Fallback deterministic pseudo-embedding for testing environment."""
        hash_bytes = hashlib.sha256(text.encode("utf-8")).digest()
        # Produce normalized float vector of length self._embedding_dim
        vec = []
        for i in range(self._embedding_dim):
            byte_val = hash_bytes[i % len(hash_bytes)]
            val = (byte_val / 255.0) * 2.0 - 1.0
            vec.append(val)
        norm = (sum(v * v for v in vec) ** 0.5) or 1.0
        return [v / norm for v in vec]
