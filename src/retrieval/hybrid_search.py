"""Hybrid search combining vector similarity and full-text search."""

import logging
from typing import Optional

from rank_bm25 import BM25Okapi

from ..config import settings
from ..embeddings import Embedder
from ..models import QueryFilters, SearchResult
from ..vectordb import QdrantClient

logger = logging.getLogger(__name__)


class HybridSearcher:
    """
    Hybrid search combining semantic (vector) and lexical (full-text) search.
    
    Uses Reciprocal Rank Fusion (RRF) to merge results from both methods.
    This provides better results for:
    - Exact term matching (legal terms, case names)
    - Semantic meaning (concepts, similar topics)
    
    By default, uses Qdrant's built-in full-text search for corpus-wide
    keyword matching. Falls back to BM25 on vector results if text index
    is unavailable.
    """

    def __init__(
        self,
        qdrant_client: Optional[QdrantClient] = None,
        embedder: Optional[Embedder] = None,
        vector_weight: float = 0.7,
        text_weight: float = 0.3,
        rrf_k: int = 60,
        use_qdrant_text_search: bool = True,
    ):
        """
        Initialize hybrid searcher.

        Args:
            qdrant_client: Qdrant client for vector search
            embedder: Embedder for query vectors
            vector_weight: Weight for vector search results (0-1)
            text_weight: Weight for text search results (0-1)
            rrf_k: RRF constant (higher = smoother fusion)
            use_qdrant_text_search: Use Qdrant's full-text search (recommended)
        """
        self.qdrant = qdrant_client or QdrantClient()
        self.embedder = embedder or Embedder()
        self.vector_weight = vector_weight
        self.text_weight = text_weight
        self.bm25_weight = text_weight  # Alias for backwards compatibility
        self.rrf_k = rrf_k
        self.use_qdrant_text_search = use_qdrant_text_search

    def search(
        self,
        query: str,
        filters: Optional[QueryFilters] = None,
        limit: int = 10,
        vector_limit: int = 50,
        text_limit: int = 50,
        use_hybrid: bool = True,
    ) -> list[SearchResult]:
        """
        Perform hybrid search.

        Args:
            query: Search query
            filters: Optional filters
            limit: Number of results to return
            vector_limit: Number of results from vector search
            text_limit: Number of results from text search
            use_hybrid: If False, use vector search only

        Returns:
            List of SearchResult ranked by hybrid score
        """
        # Get query embedding
        query_vector = self.embedder.embed_text(query)

        # Vector search
        vector_results = self.qdrant.search(
            query_vector=query_vector,
            filters=filters,
            limit=vector_limit,
        )

        if not use_hybrid or not vector_results:
            return vector_results[:limit]

        # Text search (either Qdrant full-text or fallback BM25)
        if self.use_qdrant_text_search:
            text_results = self._qdrant_text_search(query, filters, text_limit)
            # If Qdrant text search returns results, use them
            if text_results:
                logger.debug(f"Using Qdrant full-text search ({len(text_results)} results)")
            else:
                # Fall back to BM25 on vector results
                logger.debug("Falling back to BM25 on vector results")
                text_results = self._bm25_search(query, vector_results)
        else:
            text_results = self._bm25_search(query, vector_results)

        # Fuse results using RRF
        fused_results = self._reciprocal_rank_fusion(
            vector_results=vector_results,
            text_results=text_results,
        )

        return fused_results[:limit]

    def _qdrant_text_search(
        self,
        query: str,
        filters: Optional[QueryFilters],
        limit: int,
    ) -> list[SearchResult]:
        """
        Perform full-text search using Qdrant's text index.

        Args:
            query: Search query
            filters: Optional filters
            limit: Maximum results

        Returns:
            List of SearchResult from text search
        """
        try:
            return self.qdrant.search_text(
                query_text=query,
                filters=filters,
                limit=limit,
            )
        except Exception as e:
            logger.warning(f"Qdrant text search failed: {e}")
            return []

    def _bm25_search(
        self,
        query: str,
        candidates: list[SearchResult],
    ) -> list[SearchResult]:
        """
        Perform BM25 search on candidate documents (fallback method).

        Args:
            query: Search query
            candidates: Documents to search within

        Returns:
            Candidates sorted by BM25 score
        """
        if not candidates:
            return []

        # Tokenize documents
        tokenized_docs = [
            self._tokenize(result.content) for result in candidates
        ]

        # Build BM25 index
        bm25 = BM25Okapi(tokenized_docs)

        # Get BM25 scores
        query_tokens = self._tokenize(query)
        scores = bm25.get_scores(query_tokens)

        # Pair results with scores and sort
        scored_results = list(zip(candidates, scores))
        scored_results.sort(key=lambda x: x[1], reverse=True)

        return [result for result, _ in scored_results]

    def _tokenize(self, text: str) -> list[str]:
        """Simple tokenization for BM25."""
        # Convert to lowercase and split on non-alphanumeric
        import re
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens

    def _reciprocal_rank_fusion(
        self,
        vector_results: list[SearchResult],
        text_results: list[SearchResult],
    ) -> list[SearchResult]:
        """
        Fuse results using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank_i)) for each ranking system
        """
        scores = {}

        # Score from vector search
        for rank, result in enumerate(vector_results):
            chunk_id = result.chunk_id
            rrf_score = self.vector_weight / (self.rrf_k + rank + 1)
            scores[chunk_id] = scores.get(chunk_id, 0) + rrf_score

        # Score from text search
        for rank, result in enumerate(text_results):
            chunk_id = result.chunk_id
            rrf_score = self.text_weight / (self.rrf_k + rank + 1)
            scores[chunk_id] = scores.get(chunk_id, 0) + rrf_score

        # Create result lookup (prefer vector results as they have better metadata)
        result_lookup = {r.chunk_id: r for r in vector_results}
        for r in text_results:
            if r.chunk_id not in result_lookup:
                result_lookup[r.chunk_id] = r

        # Sort by fused score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        # Return results in order with updated scores
        fused_results = []
        for chunk_id in sorted_ids:
            if chunk_id in result_lookup:
                result = result_lookup[chunk_id]
                # Update score to RRF score
                result.score = scores[chunk_id]
                fused_results.append(result)

        return fused_results

    async def search_async(
        self,
        query: str,
        filters: Optional[QueryFilters] = None,
        limit: int = 10,
    ) -> list[SearchResult]:
        """Async version of search (useful for API endpoints)."""
        # For now, wrap sync version
        # Could be made truly async with async Qdrant client
        import asyncio
        return await asyncio.to_thread(
            self.search, query, filters, limit
        )


class MultiQuerySearcher(HybridSearcher):
    """
    Enhanced searcher that decomposes complex queries.
    
    Generates multiple sub-queries and merges results.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._llm_client = None

    def _get_llm_client(self):
        """Get OpenAI client for query expansion."""
        if self._llm_client is None:
            from openai import OpenAI
            self._llm_client = OpenAI(api_key=settings.openai_api_key)
        return self._llm_client

    def search_with_expansion(
        self,
        query: str,
        filters: Optional[QueryFilters] = None,
        limit: int = 10,
        num_sub_queries: int = 3,
    ) -> list[SearchResult]:
        """
        Search with query expansion.

        Generates sub-queries to capture different aspects of the query.
        """
        # Generate sub-queries
        sub_queries = self._generate_sub_queries(query, num_sub_queries)
        all_queries = [query] + sub_queries

        # Search with each query
        all_results = []
        seen_ids = set()

        for q in all_queries:
            results = self.search(q, filters=filters, limit=limit)
            for result in results:
                if result.chunk_id not in seen_ids:
                    all_results.append(result)
                    seen_ids.add(result.chunk_id)

        # Re-rank combined results
        # For now, sort by original score
        all_results.sort(key=lambda x: x.score, reverse=True)

        return all_results[:limit]

    def _generate_sub_queries(self, query: str, num_queries: int) -> list[str]:
        """Generate sub-queries using LLM."""
        try:
            client = self._get_llm_client()

            prompt = f"""Given this legal research query, generate {num_queries} alternative search queries that would help find relevant information. Each query should focus on a different aspect or use different terms.

Original query: {query}

Generate {num_queries} alternative queries, one per line:"""

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.7,
            )

            text = response.choices[0].message.content
            sub_queries = [q.strip() for q in text.strip().split('\n') if q.strip()]
            return sub_queries[:num_queries]

        except Exception as e:
            logger.warning(f"Query expansion failed: {e}")
            return []

