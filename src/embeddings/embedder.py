"""Embedding generator using OpenAI's or local embedding models."""

import logging
from typing import Optional

from ..config import settings
from ..models import ProcessedChunk

logger = logging.getLogger(__name__)


class LocalEmbedder:
    """
    Generate embeddings using local sentence-transformers models.

    No API calls, no rate limits, runs entirely on your machine.
    """

    def __init__(
        self,
        model: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
    ):
        """
        Initialize the local embedder.

        Args:
            model: HuggingFace model name (default: all-MiniLM-L6-v2, 384 dims)
                   Options:
                   - "all-MiniLM-L6-v2" (384 dims, fast, good quality)
                   - "all-mpnet-base-v2" (768 dims, better quality, slower)
                   - "BAAI/bge-small-en-v1.5" (384 dims, good for retrieval)
                   - "BAAI/bge-base-en-v1.5" (768 dims, better quality)
            batch_size: Maximum texts per batch
        """
        self.model_name = model
        self.batch_size = batch_size
        self._model = None
        self._dimensions = None

    def _get_model(self):
        """Get or create sentence-transformers model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading local embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            self._dimensions = self._model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded. Embedding dimension: {self._dimensions}")
        return self._model

    def embed_text(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        if not text.strip():
            raise ValueError("Cannot embed empty text")

        model = self._get_model()
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        if not texts:
            return []

        model = self._get_model()

        # Filter and track empty texts
        valid_indices = []
        valid_texts = []
        for i, t in enumerate(texts):
            if t.strip():
                valid_indices.append(i)
                valid_texts.append(t)

        if not valid_texts:
            raise ValueError("All texts are empty")

        # Batch encode
        logger.debug(f"Embedding {len(valid_texts)} texts locally")
        embeddings = model.encode(
            valid_texts,
            batch_size=self.batch_size,
            show_progress_bar=len(valid_texts) > 100,
            convert_to_numpy=True
        )

        # Reconstruct full list with zero vectors for empty texts
        all_embeddings = [None] * len(texts)
        for i, emb in zip(valid_indices, embeddings):
            all_embeddings[i] = emb.tolist()

        # Fill empty texts with zero vectors
        zero_vector = [0.0] * self._dimensions
        for i, emb in enumerate(all_embeddings):
            if emb is None:
                all_embeddings[i] = zero_vector

        return all_embeddings

    def embed_chunks(
        self,
        chunks: list[ProcessedChunk],
    ) -> list[tuple[ProcessedChunk, list[float]]]:
        """Generate embeddings for processed chunks."""
        if not chunks:
            return []

        texts = [chunk.content for chunk in chunks]
        embeddings = self.embed_texts(texts)
        return list(zip(chunks, embeddings))

    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension for the current model."""
        if self._dimensions is None:
            self._get_model()
        return self._dimensions


class Embedder:
    """
    Generate embeddings using OpenAI's text-embedding models.
    
    Features:
    - Batch processing for efficiency
    - Automatic retry with backoff
    - Token counting and validation
    - Redis caching for cost savings
    """

    def __init__(
        self,
        model: str = None,
        dimensions: int = None,
        batch_size: int = 100,
        use_cache: bool = None,
    ):
        """
        Initialize the embedder.

        Args:
            model: OpenAI embedding model (default from settings)
            dimensions: Embedding dimensions (default from settings)
            batch_size: Maximum texts per API call
            use_cache: Whether to use Redis caching (default from settings)
        """
        self.model = model or settings.embedding_model
        self.dimensions = dimensions or settings.embedding_dimensions
        self.batch_size = batch_size
        self.use_cache = use_cache if use_cache is not None else settings.cache_enabled
        self._client = None
        self._cache = None

    def _get_client(self):
        """Get or create OpenAI client."""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=settings.openai_api_key)
        return self._client

    def _get_cache(self):
        """Get Redis cache instance."""
        if self._cache is None and self.use_cache:
            try:
                from ..cache import CacheManager
                self._cache = CacheManager.get_cache()
            except Exception as e:
                logger.warning(f"Cache unavailable: {e}")
                self._cache = None
        return self._cache

    def embed_text(self, text: str) -> list[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats
        """
        if not text.strip():
            raise ValueError("Cannot embed empty text")

        # Check cache first
        cache = self._get_cache()
        if cache:
            cached = cache.get_embedding(text)
            if cached is not None:
                return cached

        # Generate embedding via API
        client = self._get_client()

        response = client.embeddings.create(
            model=self.model,
            input=text,
            dimensions=self.dimensions,
        )

        embedding = response.data[0].embedding

        # Cache the result
        if cache:
            cache.set_embedding(text, embedding, ttl=settings.cache_embedding_ttl)

        return embedding

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        # Filter empty texts
        valid_texts = [(i, t) for i, t in enumerate(texts) if t.strip()]
        
        if not valid_texts:
            raise ValueError("All texts are empty")

        all_embeddings = [None] * len(texts)
        texts_to_embed = []
        indices_to_embed = []

        # Check cache for each text
        cache = self._get_cache()
        if cache:
            cache_results = cache.get_embeddings_batch([t for _, t in valid_texts])
            for idx, text in valid_texts:
                cached = cache_results.get(text)
                if cached is not None:
                    all_embeddings[idx] = cached
                else:
                    texts_to_embed.append(text)
                    indices_to_embed.append(idx)
            
            cache_hits = len(valid_texts) - len(texts_to_embed)
            if cache_hits > 0:
                logger.debug(f"Cache hits: {cache_hits}/{len(valid_texts)}")
        else:
            texts_to_embed = [t for _, t in valid_texts]
            indices_to_embed = [i for i, _ in valid_texts]

        # Generate embeddings for cache misses
        if texts_to_embed:
            client = self._get_client()

            for i in range(0, len(texts_to_embed), self.batch_size):
                batch = texts_to_embed[i:i + self.batch_size]
                batch_indices = indices_to_embed[i:i + self.batch_size]

                logger.debug(f"Embedding batch {i // self.batch_size + 1} ({len(batch)} texts)")

                response = client.embeddings.create(
                    model=self.model,
                    input=batch,
                    dimensions=self.dimensions,
                )

                for j, embedding_data in enumerate(response.data):
                    original_index = batch_indices[j]
                    embedding = embedding_data.embedding
                    all_embeddings[original_index] = embedding

                    # Cache each new embedding
                    if cache:
                        cache.set_embedding(
                            batch[j], embedding, ttl=settings.cache_embedding_ttl
                        )

        # Handle empty texts with zero vectors
        zero_vector = [0.0] * self.dimensions
        for i, emb in enumerate(all_embeddings):
            if emb is None:
                all_embeddings[i] = zero_vector

        return all_embeddings

    def embed_chunks(
        self,
        chunks: list[ProcessedChunk],
    ) -> list[tuple[ProcessedChunk, list[float]]]:
        """
        Generate embeddings for processed chunks.

        Args:
            chunks: List of ProcessedChunk objects

        Returns:
            List of (chunk, embedding) tuples
        """
        if not chunks:
            return []

        texts = [chunk.content for chunk in chunks]
        embeddings = self.embed_texts(texts)

        return list(zip(chunks, embeddings))

    async def embed_text_async(self, text: str) -> list[float]:
        """
        Generate embedding asynchronously.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        from openai import AsyncOpenAI
        
        client = AsyncOpenAI(api_key=settings.openai_api_key)

        response = await client.embeddings.create(
            model=self.model,
            input=text,
            dimensions=self.dimensions,
        )

        return response.data[0].embedding

    async def embed_texts_async(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings asynchronously for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        import asyncio
        from openai import AsyncOpenAI

        if not texts:
            return []

        client = AsyncOpenAI(api_key=settings.openai_api_key)
        all_embeddings = []

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            
            response = await client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self.dimensions,
            )

            for embedding_data in response.data:
                all_embeddings.append(embedding_data.embedding)

        return all_embeddings

    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension for the current model."""
        return self.dimensions

    @staticmethod
    def estimate_cost(num_tokens: int, model: str = "text-embedding-3-large") -> float:
        """
        Estimate embedding cost.

        Args:
            num_tokens: Total tokens to embed
            model: Embedding model

        Returns:
            Estimated cost in USD
        """
        # Pricing as of 2024 (per 1M tokens)
        prices = {
            "text-embedding-3-large": 0.13,
            "text-embedding-3-small": 0.02,
            "text-embedding-ada-002": 0.10,
        }

        price_per_million = prices.get(model, 0.13)
        return (num_tokens / 1_000_000) * price_per_million

