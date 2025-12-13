"""RAG chain orchestrating retrieval, reranking, and generation."""

import logging
import time
from typing import Optional

from ..config import settings
from ..embeddings import Embedder
from ..models import QueryFilters, RAGResponse, SearchResult
from ..vectordb import QdrantClient
from .hybrid_search import HybridSearcher
from .reranker import Reranker

logger = logging.getLogger(__name__)


class RAGChain:
    """
    Complete RAG pipeline for legal document Q&A.
    
    Flow:
    1. Check cache for previous response
    2. Hybrid search (vector + BM25)
    3. Reranking for precision
    4. LLM generation with citations
    5. Cache the response
    """

    def __init__(
        self,
        qdrant_client: Optional[QdrantClient] = None,
        embedder: Optional[Embedder] = None,
        reranker: Optional[Reranker] = None,
        default_provider: str = None,
        retrieval_limit: int = 20,
        rerank_top_n: int = 5,
        use_cache: bool = None,
    ):
        """
        Initialize RAG chain.

        Args:
            qdrant_client: Qdrant client
            embedder: Embedding generator
            reranker: Reranker instance
            default_provider: LLM provider ('openai' or 'anthropic')
            retrieval_limit: Number of results from initial search
            rerank_top_n: Number of results after reranking
            use_cache: Whether to cache query responses (default from settings)
        """
        self.searcher = HybridSearcher(
            qdrant_client=qdrant_client or QdrantClient(),
            embedder=embedder or Embedder(),
        )
        self.reranker = reranker or Reranker(top_n=rerank_top_n)
        self.default_provider = default_provider or settings.default_llm_provider
        self.retrieval_limit = retrieval_limit
        self.rerank_top_n = rerank_top_n
        self.use_cache = use_cache if use_cache is not None else settings.cache_enabled

        self._openai_client = None
        self._anthropic_client = None
        self._cache = None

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

    def _filters_to_dict(self, filters: Optional[QueryFilters]) -> Optional[dict]:
        """Convert QueryFilters to dict for cache key generation."""
        if filters is None:
            return None
        return filters.model_dump(mode="json", exclude_none=True)

    def _get_openai_client(self):
        """Get OpenAI client."""
        if self._openai_client is None:
            from openai import OpenAI
            self._openai_client = OpenAI(api_key=settings.openai_api_key)
        return self._openai_client

    def _get_anthropic_client(self):
        """Get Anthropic client."""
        if self._anthropic_client is None:
            from anthropic import Anthropic
            self._anthropic_client = Anthropic(api_key=settings.anthropic_api_key)
        return self._anthropic_client

    def query(
        self,
        question: str,
        filters: Optional[QueryFilters] = None,
        provider: str = None,
        include_sources: bool = True,
        system_prompt: str = None,
        use_cache: bool = None,
    ) -> RAGResponse:
        """
        Answer a question using RAG.

        Args:
            question: User's question
            filters: Optional filters for retrieval
            provider: LLM provider ('openai' or 'anthropic')
            include_sources: Whether to include source citations
            system_prompt: Custom system prompt
            use_cache: Override cache setting for this query

        Returns:
            RAGResponse with answer and sources
        """
        start_time = time.time()
        provider = provider or self.default_provider
        should_cache = use_cache if use_cache is not None else self.use_cache

        # Check cache first (only if no custom system prompt)
        cache = self._get_cache() if should_cache and system_prompt is None else None
        filters_dict = self._filters_to_dict(filters)
        
        if cache:
            cached = cache.get_query_response(question, filters_dict)
            if cached:
                logger.debug(f"Cache hit for query: {question[:50]}...")
                # Reconstruct RAGResponse from cached data
                return RAGResponse(
                    query=cached.get("query", question),
                    answer=cached.get("answer", ""),
                    sources=[],  # Don't cache sources to save space
                    model_used=cached.get("model_used", provider),
                    processing_time_seconds=0.0,  # Indicate cache hit
                    total_tokens=cached.get("total_tokens", 0),
                )

        # Step 1: Retrieve relevant documents
        search_results = self.searcher.search(
            query=question,
            filters=filters,
            limit=self.retrieval_limit,
        )

        if not search_results:
            return RAGResponse(
                query=question,
                answer="I couldn't find any relevant documents to answer this question. Please try rephrasing or adjusting your filters.",
                sources=[],
                model_used=provider,
                processing_time_seconds=time.time() - start_time,
            )

        # Step 2: Rerank for precision
        reranked_results = self.reranker.rerank(
            query=question,
            results=search_results,
            top_n=self.rerank_top_n,
        )

        # Step 3: Build context from top results
        context = self._build_context(reranked_results)

        # Step 4: Generate answer
        system = system_prompt or self._get_legal_system_prompt()
        answer, tokens = self._generate_answer(
            question=question,
            context=context,
            system_prompt=system,
            provider=provider,
        )

        processing_time = time.time() - start_time
        model_used = f"{provider}/{settings.openai_model if provider == 'openai' else settings.anthropic_model}"

        # Cache the response (only if no custom system prompt)
        if cache and system_prompt is None:
            cache.set_query_response(
                query=question,
                filters=filters_dict,
                response={
                    "query": question,
                    "answer": answer,
                    "model_used": model_used,
                    "total_tokens": tokens,
                },
                ttl=settings.cache_query_ttl,
            )

        return RAGResponse(
            query=question,
            answer=answer,
            sources=reranked_results if include_sources else [],
            model_used=model_used,
            processing_time_seconds=processing_time,
            total_tokens=tokens,
        )

    def _build_context(self, results: list[SearchResult]) -> str:
        """Build context string from search results."""
        context_parts = []

        for i, result in enumerate(results, 1):
            meta = result.metadata
            
            # Build source reference
            source_info = f"[Source {i}: {meta.filename}"
            if meta.page_number:
                source_info += f", Page {meta.page_number}"
            if meta.exhibit_number:
                source_info += f", {meta.exhibit_number}"
            source_info += "]"

            context_parts.append(f"{source_info}\n{result.content}")

        return "\n\n---\n\n".join(context_parts)

    def _get_legal_system_prompt(self) -> str:
        """Get system prompt optimized for legal Q&A."""
        return """You are a legal research assistant analyzing documents for cannabis social equity justice cases. Your role is to:

1. Provide accurate, factual answers based ONLY on the provided source documents
2. Always cite your sources using [Source N] format when making claims
3. If information is not in the provided sources, clearly state that
4. Use precise legal terminology when appropriate
5. Highlight key dates, names, and legal citations
6. Note any conflicting information between sources
7. Be objective and avoid speculation

When answering:
- Start with a direct answer to the question
- Support with evidence from sources
- Note any limitations or gaps in the available information
- Use bullet points for clarity when appropriate"""

    def _generate_answer(
        self,
        question: str,
        context: str,
        system_prompt: str,
        provider: str,
    ) -> tuple[str, int]:
        """
        Generate answer using specified LLM provider.

        Returns:
            Tuple of (answer_text, total_tokens)
        """
        user_message = f"""Based on the following source documents, please answer this question:

Question: {question}

Source Documents:
{context}

Please provide a comprehensive answer with citations to the sources."""

        if provider == "openai":
            return self._generate_with_openai(system_prompt, user_message)
        elif provider == "anthropic":
            return self._generate_with_anthropic(system_prompt, user_message)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def _generate_with_openai(
        self,
        system_prompt: str,
        user_message: str,
    ) -> tuple[str, int]:
        """Generate answer using OpenAI."""
        client = self._get_openai_client()

        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,  # Low temp for factual answers
            max_tokens=2000,
        )

        answer = response.choices[0].message.content
        tokens = response.usage.total_tokens

        return answer, tokens

    def _generate_with_anthropic(
        self,
        system_prompt: str,
        user_message: str,
    ) -> tuple[str, int]:
        """Generate answer using Anthropic Claude."""
        client = self._get_anthropic_client()

        response = client.messages.create(
            model=settings.anthropic_model,
            max_tokens=2000,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_message},
            ],
        )

        answer = response.content[0].text
        tokens = response.usage.input_tokens + response.usage.output_tokens

        return answer, tokens

    async def query_async(
        self,
        question: str,
        filters: Optional[QueryFilters] = None,
        provider: str = None,
    ) -> RAGResponse:
        """Async version of query."""
        import asyncio
        return await asyncio.to_thread(
            self.query, question, filters, provider
        )

    def query_stream(
        self,
        question: str,
        filters: Optional[QueryFilters] = None,
        provider: str = None,
    ):
        """
        Stream answer generation.
        
        Yields answer chunks as they're generated.
        """
        provider = provider or self.default_provider

        # Retrieve and rerank
        search_results = self.searcher.search(
            query=question,
            filters=filters,
            limit=self.retrieval_limit,
        )

        if not search_results:
            yield "I couldn't find any relevant documents."
            return

        reranked_results = self.reranker.rerank(
            query=question,
            results=search_results,
            top_n=self.rerank_top_n,
        )

        context = self._build_context(reranked_results)
        system = self._get_legal_system_prompt()

        user_message = f"""Based on the following source documents, please answer this question:

Question: {question}

Source Documents:
{context}"""

        if provider == "openai":
            client = self._get_openai_client()
            stream = client.chat.completions.create(
                model=settings.openai_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.1,
                stream=True,
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        elif provider == "anthropic":
            client = self._get_anthropic_client()
            with client.messages.stream(
                model=settings.anthropic_model,
                max_tokens=2000,
                system=system,
                messages=[{"role": "user", "content": user_message}],
            ) as stream:
                for text in stream.text_stream:
                    yield text

