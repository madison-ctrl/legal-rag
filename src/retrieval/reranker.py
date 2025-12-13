"""Reranking module using Cohere for improved retrieval accuracy."""

import logging
from typing import Optional

from ..config import settings
from ..models import SearchResult

logger = logging.getLogger(__name__)


class Reranker:
    """
    Rerank search results using Cohere's rerank model.
    
    Improves precision by using a cross-encoder to score
    query-document relevance more accurately.
    """

    def __init__(
        self,
        model: str = "rerank-v3.5",
        top_n: int = 5,
    ):
        """
        Initialize reranker.

        Args:
            model: Cohere rerank model
            top_n: Number of results to return after reranking
        """
        self.model = model
        self.top_n = top_n
        self._client = None

    def _get_client(self):
        """Get or create Cohere client."""
        if self._client is None:
            import cohere
            self._client = cohere.Client(api_key=settings.cohere_api_key)
        return self._client

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_n: int = None,
    ) -> list[SearchResult]:
        """
        Rerank search results.

        Args:
            query: Original search query
            results: Search results to rerank
            top_n: Number of results to return

        Returns:
            Reranked results with updated scores
        """
        if not results:
            return []

        top_n = top_n or self.top_n

        # If fewer results than top_n, return all
        if len(results) <= top_n:
            return results

        try:
            client = self._get_client()

            # Prepare documents for reranking
            documents = [result.content for result in results]

            # Call Cohere rerank
            response = client.rerank(
                model=self.model,
                query=query,
                documents=documents,
                top_n=top_n,
                return_documents=False,
            )

            # Map reranked results
            reranked = []
            for item in response.results:
                original_result = results[item.index]
                # Update with rerank score
                original_result.rerank_score = item.relevance_score
                reranked.append(original_result)

            logger.debug(f"Reranked {len(results)} results to top {top_n}")
            return reranked

        except Exception as e:
            logger.warning(f"Reranking failed, returning original results: {e}")
            return results[:top_n]

    def rerank_with_context(
        self,
        query: str,
        results: list[SearchResult],
        case_context: str = "",
        top_n: int = None,
    ) -> list[SearchResult]:
        """
        Rerank with additional case context.

        Prepends case context to query for more relevant reranking.
        """
        if case_context:
            enhanced_query = f"Case context: {case_context}\n\nQuery: {query}"
        else:
            enhanced_query = query

        return self.rerank(enhanced_query, results, top_n)

    async def rerank_async(
        self,
        query: str,
        results: list[SearchResult],
        top_n: int = None,
    ) -> list[SearchResult]:
        """Async version of rerank."""
        import asyncio
        return await asyncio.to_thread(
            self.rerank, query, results, top_n
        )


class CrossEncoderReranker:
    """
    Alternative reranker using local cross-encoder model.
    
    Useful when:
    - Cohere API is unavailable
    - Cost is a concern
    - Privacy is paramount
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize cross-encoder reranker.

        Args:
            model_name: HuggingFace model name
        """
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        """Lazy load cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                logger.info(f"Loaded cross-encoder: {self.model_name}")
            except ImportError:
                logger.error(
                    "sentence-transformers not installed. "
                    "Install with: pip install sentence-transformers"
                )
                raise

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_n: int = 5,
    ) -> list[SearchResult]:
        """
        Rerank using cross-encoder.

        Args:
            query: Search query
            results: Results to rerank
            top_n: Number of results to return

        Returns:
            Reranked results
        """
        if not results:
            return []

        self._load_model()

        # Create query-document pairs
        pairs = [(query, result.content) for result in results]

        # Score pairs
        scores = self._model.predict(pairs)

        # Pair results with scores
        scored = list(zip(results, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        # Update scores and return top_n
        reranked = []
        for result, score in scored[:top_n]:
            result.rerank_score = float(score)
            reranked.append(result)

        return reranked

