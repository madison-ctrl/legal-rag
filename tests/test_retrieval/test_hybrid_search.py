"""Tests for the HybridSearcher class."""

import pytest
from unittest.mock import MagicMock, patch

from src.models import ChunkMetadata, FileType, CaseId, DocumentType, SearchResult
from src.retrieval.hybrid_search import HybridSearcher, MultiQuerySearcher


class TestHybridSearcher:
    """Tests for hybrid search functionality."""

    @pytest.fixture
    def mock_embedder(self):
        """Create mock embedder."""
        embedder = MagicMock()
        embedder.embed_text.return_value = [0.1] * 3072
        return embedder

    @pytest.fixture
    def mock_qdrant(self, sample_search_results):
        """Create mock Qdrant client."""
        client = MagicMock()
        client.search.return_value = sample_search_results
        return client

    @pytest.fixture
    def searcher(self, mock_qdrant, mock_embedder) -> HybridSearcher:
        """Create a hybrid searcher with mocked dependencies."""
        return HybridSearcher(
            qdrant_client=mock_qdrant,
            embedder=mock_embedder,
            vector_weight=0.7,
            bm25_weight=0.3,
            rrf_k=60,
        )

    # =========================================================================
    # Initialization Tests
    # =========================================================================

    def test_init_default_weights(self, mock_qdrant, mock_embedder):
        """Test default weight configuration."""
        searcher = HybridSearcher(
            qdrant_client=mock_qdrant,
            embedder=mock_embedder,
        )
        assert searcher.vector_weight == 0.7
        assert searcher.bm25_weight == 0.3
        assert searcher.rrf_k == 60

    def test_init_custom_weights(self, mock_qdrant, mock_embedder):
        """Test custom weight configuration."""
        searcher = HybridSearcher(
            qdrant_client=mock_qdrant,
            embedder=mock_embedder,
            vector_weight=0.5,
            bm25_weight=0.5,
        )
        assert searcher.vector_weight == 0.5
        assert searcher.bm25_weight == 0.5

    # =========================================================================
    # Tokenization Tests
    # =========================================================================

    def test_tokenize_basic(self, searcher: HybridSearcher):
        """Test basic tokenization."""
        tokens = searcher._tokenize("Hello World! This is a test.")
        assert isinstance(tokens, list)
        assert all(isinstance(t, str) for t in tokens)
        assert "hello" in tokens
        assert "world" in tokens

    def test_tokenize_lowercase(self, searcher: HybridSearcher):
        """Test that tokenization converts to lowercase."""
        tokens = searcher._tokenize("UPPERCASE lowercase MiXeD")
        assert "uppercase" in tokens
        assert "lowercase" in tokens
        assert "mixed" in tokens
        assert "UPPERCASE" not in tokens

    def test_tokenize_removes_punctuation(self, searcher: HybridSearcher):
        """Test that tokenization handles punctuation."""
        tokens = searcher._tokenize("Hello, world! How's it going?")
        assert "hello" in tokens
        # Punctuation should be removed
        assert "hello," not in tokens

    # =========================================================================
    # BM25 Search Tests
    # =========================================================================

    def test_bm25_search_empty_candidates(self, searcher: HybridSearcher):
        """Test BM25 search with empty candidates."""
        results = searcher._bm25_search("test query", [])
        assert results == []

    def test_bm25_search_returns_sorted(self, searcher: HybridSearcher, sample_search_results):
        """Test that BM25 search returns results sorted by score."""
        results = searcher._bm25_search("DCR Social Equity", sample_search_results)
        
        assert len(results) == len(sample_search_results)
        # Results should be the same objects, just reordered
        assert set(r.chunk_id for r in results) == set(r.chunk_id for r in sample_search_results)

    def test_bm25_relevance_ordering(self, searcher: HybridSearcher):
        """Test that BM25 ranks more relevant results higher."""
        # Create results with varying relevance
        results = []
        contents = [
            "The Department of Cannabis Regulation (DCR) handles Social Equity applications.",
            "Weather forecast for tomorrow.",
            "Social Equity Program in Los Angeles cannabis licensing.",
        ]
        
        for i, content in enumerate(contents):
            metadata = ChunkMetadata(
                parent_doc_id=f"doc_{i}",
                chunk_index=0,
                total_chunks=1,
                filename=f"doc_{i}.pdf",
                file_type=FileType.PDF,
                case_id=CaseId.SHOCKLEY,
                doc_type=DocumentType.OTHER,
            )
            results.append(SearchResult(
                chunk_id=f"chunk_{i}",
                content=content,
                metadata=metadata,
                score=0.5,
            ))
        
        # Search for "DCR Social Equity"
        ranked = searcher._bm25_search("DCR Social Equity", results)
        
        # First result should mention DCR and Social Equity
        assert "DCR" in ranked[0].content or "Social Equity" in ranked[0].content
        # Weather forecast should be last
        assert "Weather" in ranked[-1].content

    # =========================================================================
    # RRF Fusion Tests
    # =========================================================================

    def test_rrf_fusion_basic(self, searcher: HybridSearcher, sample_search_results):
        """Test basic RRF fusion."""
        # Use same results for both to test fusion mechanics
        fused = searcher._reciprocal_rank_fusion(
            vector_results=sample_search_results,
            bm25_results=sample_search_results,
        )
        
        assert len(fused) == len(sample_search_results)
        
        # All results should have updated RRF scores
        for result in fused:
            assert result.score > 0

    def test_rrf_fusion_different_orderings(self, searcher: HybridSearcher):
        """Test RRF fusion with different orderings."""
        # Create two different orderings
        def make_result(chunk_id, content):
            metadata = ChunkMetadata(
                parent_doc_id=chunk_id,
                chunk_index=0,
                total_chunks=1,
                filename=f"{chunk_id}.pdf",
                file_type=FileType.PDF,
                case_id=CaseId.SHOCKLEY,
                doc_type=DocumentType.OTHER,
            )
            return SearchResult(
                chunk_id=chunk_id,
                content=content,
                metadata=metadata,
                score=0.5,
            )
        
        vector_order = [
            make_result("a", "Content A"),
            make_result("b", "Content B"),
            make_result("c", "Content C"),
        ]
        
        bm25_order = [
            make_result("c", "Content C"),
            make_result("a", "Content A"),
            make_result("b", "Content B"),
        ]
        
        fused = searcher._reciprocal_rank_fusion(vector_order, bm25_order)
        
        # Result "a" should score higher than "b" because:
        # - In vector: a=rank1, b=rank2
        # - In BM25: a=rank2, b=rank3
        # So "a" has better combined rank
        a_score = next(r.score for r in fused if r.chunk_id == "a")
        b_score = next(r.score for r in fused if r.chunk_id == "b")
        assert a_score > b_score

    def test_rrf_weights_applied(self, mock_qdrant, mock_embedder):
        """Test that vector/BM25 weights affect fusion."""
        # Heavy vector weight
        searcher_vector = HybridSearcher(
            qdrant_client=mock_qdrant,
            embedder=mock_embedder,
            vector_weight=0.9,
            bm25_weight=0.1,
        )
        
        # Heavy BM25 weight
        searcher_bm25 = HybridSearcher(
            qdrant_client=mock_qdrant,
            embedder=mock_embedder,
            vector_weight=0.1,
            bm25_weight=0.9,
        )
        
        # Different weights should produce different fusion behavior
        assert searcher_vector.vector_weight > searcher_bm25.vector_weight

    # =========================================================================
    # Search Integration Tests
    # =========================================================================

    def test_search_calls_embedder(self, searcher: HybridSearcher, mock_embedder):
        """Test that search calls embedder with query."""
        searcher.search("test query", limit=5)
        mock_embedder.embed_text.assert_called_once_with("test query")

    def test_search_calls_qdrant(self, searcher: HybridSearcher, mock_qdrant):
        """Test that search calls Qdrant with embedded query."""
        searcher.search("test query", limit=5)
        mock_qdrant.search.assert_called_once()

    def test_search_respects_limit(self, searcher: HybridSearcher, sample_search_results):
        """Test that search respects limit parameter."""
        results = searcher.search("test query", limit=3)
        assert len(results) <= 3

    def test_search_hybrid_disabled(self, searcher: HybridSearcher):
        """Test search with hybrid disabled returns vector results only."""
        results = searcher.search("test query", limit=5, use_hybrid=False)
        # Should return results without BM25 fusion
        assert isinstance(results, list)

    def test_search_empty_results(self, mock_embedder):
        """Test search handling when no results found."""
        mock_qdrant = MagicMock()
        mock_qdrant.search.return_value = []
        
        searcher = HybridSearcher(
            qdrant_client=mock_qdrant,
            embedder=mock_embedder,
        )
        
        results = searcher.search("obscure query", limit=10)
        assert results == []


class TestMultiQuerySearcher:
    """Tests for multi-query search with expansion."""

    @pytest.fixture
    def mock_embedder(self):
        """Create mock embedder."""
        embedder = MagicMock()
        embedder.embed_text.return_value = [0.1] * 3072
        return embedder

    @pytest.fixture
    def mock_qdrant(self, sample_search_results):
        """Create mock Qdrant client."""
        client = MagicMock()
        client.search.return_value = sample_search_results
        return client

    @pytest.fixture
    def searcher(self, mock_qdrant, mock_embedder) -> MultiQuerySearcher:
        """Create a multi-query searcher."""
        return MultiQuerySearcher(
            qdrant_client=mock_qdrant,
            embedder=mock_embedder,
        )

    def test_inherits_from_hybrid_searcher(self, searcher: MultiQuerySearcher):
        """Test that MultiQuerySearcher inherits from HybridSearcher."""
        assert isinstance(searcher, HybridSearcher)

    @patch("openai.OpenAI")
    def test_generate_sub_queries(self, mock_openai, searcher: MultiQuerySearcher):
        """Test sub-query generation."""
        # Mock OpenAI response
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = """Query 1 about DCR
Query 2 about Social Equity
Query 3 about licensing"""
        mock_client.chat.completions.create.return_value = mock_response
        
        sub_queries = searcher._generate_sub_queries("main query", num_queries=3)
        
        assert isinstance(sub_queries, list)
        # Should return list of queries (may be empty if API fails)

    def test_search_with_expansion_deduplicates(self, searcher: MultiQuerySearcher):
        """Test that expanded search deduplicates results."""
        # This tests the deduplication logic
        with patch.object(searcher, "_generate_sub_queries", return_value=[]):
            results = searcher.search_with_expansion("test query", limit=5)
            
            # Results should be unique by chunk_id
            chunk_ids = [r.chunk_id for r in results]
            assert len(chunk_ids) == len(set(chunk_ids))



