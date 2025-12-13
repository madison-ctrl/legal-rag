"""Tests for the Reranker classes."""

import pytest
from unittest.mock import MagicMock, patch

from src.models import ChunkMetadata, FileType, CaseId, DocumentType, SearchResult
from src.retrieval.reranker import Reranker, CrossEncoderReranker


class TestReranker:
    """Tests for Cohere-based reranking."""

    @pytest.fixture
    def mock_cohere_client(self):
        """Create mock Cohere client."""
        with patch("cohere.Client") as mock:
            client = MagicMock()
            mock.return_value = client
            yield client

    @pytest.fixture
    def reranker(self) -> Reranker:
        """Create a reranker instance."""
        return Reranker(model="rerank-v3.5", top_n=5)

    @pytest.fixture
    def sample_results(self) -> list[SearchResult]:
        """Create sample search results for reranking."""
        results = []
        contents = [
            "The DCR processed Social Equity applications slowly.",
            "Weather forecast shows rain tomorrow.",
            "Social Equity Program faced significant delays in LA.",
            "The cannabis licensing process requires verification.",
            "City Council discussed budget allocations.",
            "DCR denied multiple applications without explanation.",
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
                score=0.9 - (i * 0.1),
            ))
        
        return results

    # =========================================================================
    # Initialization Tests
    # =========================================================================

    def test_init_default_model(self):
        """Test default model configuration."""
        reranker = Reranker()
        assert reranker.model == "rerank-v3.5"
        assert reranker.top_n == 5

    def test_init_custom_settings(self):
        """Test custom configuration."""
        reranker = Reranker(model="rerank-english-v2.0", top_n=10)
        assert reranker.model == "rerank-english-v2.0"
        assert reranker.top_n == 10

    # =========================================================================
    # Basic Reranking Tests
    # =========================================================================

    def test_rerank_empty_results(self, reranker: Reranker):
        """Test reranking empty results."""
        results = reranker.rerank("test query", [])
        assert results == []

    def test_rerank_fewer_than_top_n(self, reranker: Reranker, sample_results):
        """Test reranking when results fewer than top_n."""
        few_results = sample_results[:3]
        
        # Should return all results without calling Cohere
        results = reranker.rerank("test query", few_results)
        assert len(results) == 3

    def test_rerank_calls_cohere(self, reranker: Reranker, sample_results, mock_cohere_client):
        """Test that rerank calls Cohere API."""
        # Setup mock response
        mock_response = MagicMock()
        mock_response.results = [
            MagicMock(index=2, relevance_score=0.95),
            MagicMock(index=0, relevance_score=0.85),
            MagicMock(index=5, relevance_score=0.75),
            MagicMock(index=3, relevance_score=0.65),
            MagicMock(index=1, relevance_score=0.55),
        ]
        mock_cohere_client.rerank.return_value = mock_response
        
        results = reranker.rerank("DCR Social Equity delays", sample_results)
        
        # Should have called Cohere
        mock_cohere_client.rerank.assert_called_once()
        
        # Should return top_n results
        assert len(results) == 5

    def test_rerank_respects_top_n_param(self, reranker: Reranker, sample_results, mock_cohere_client):
        """Test that top_n parameter overrides default."""
        mock_response = MagicMock()
        mock_response.results = [
            MagicMock(index=0, relevance_score=0.9),
            MagicMock(index=1, relevance_score=0.8),
            MagicMock(index=2, relevance_score=0.7),
        ]
        mock_cohere_client.rerank.return_value = mock_response
        
        results = reranker.rerank("test query", sample_results, top_n=3)
        
        # Should respect the passed top_n
        assert len(results) == 3

    def test_rerank_updates_scores(self, reranker: Reranker, sample_results, mock_cohere_client):
        """Test that reranking updates result scores."""
        mock_response = MagicMock()
        mock_response.results = [
            MagicMock(index=0, relevance_score=0.95),
            MagicMock(index=1, relevance_score=0.85),
        ]
        mock_cohere_client.rerank.return_value = mock_response
        
        results = reranker.rerank("test query", sample_results[:3], top_n=2)
        
        # Results should have rerank_score set
        for result in results:
            assert result.rerank_score is not None
            assert result.rerank_score > 0

    def test_rerank_preserves_order(self, reranker: Reranker, sample_results, mock_cohere_client):
        """Test that results are returned in Cohere's ranking order."""
        # Cohere returns indices 2, 0, 1 (reversed from original)
        mock_response = MagicMock()
        mock_response.results = [
            MagicMock(index=2, relevance_score=0.95),
            MagicMock(index=0, relevance_score=0.85),
            MagicMock(index=1, relevance_score=0.75),
        ]
        mock_cohere_client.rerank.return_value = mock_response
        
        original_order = [sample_results[0].chunk_id, sample_results[1].chunk_id, sample_results[2].chunk_id]
        results = reranker.rerank("test query", sample_results[:3], top_n=3)
        
        # First result should be index 2 from original
        assert results[0].chunk_id == sample_results[2].chunk_id

    def test_rerank_fallback_on_error(self, reranker: Reranker, sample_results, mock_cohere_client):
        """Test that reranking falls back gracefully on API error."""
        mock_cohere_client.rerank.side_effect = Exception("API Error")
        
        results = reranker.rerank("test query", sample_results)
        
        # Should return top_n of original results
        assert len(results) == 5
        # Should be the first 5 of original (fallback behavior)
        assert results[0].chunk_id == sample_results[0].chunk_id

    # =========================================================================
    # Context-Enhanced Reranking Tests
    # =========================================================================

    def test_rerank_with_context(self, reranker: Reranker, sample_results, mock_cohere_client):
        """Test reranking with case context."""
        mock_response = MagicMock()
        mock_response.results = [
            MagicMock(index=0, relevance_score=0.9),
        ]
        mock_cohere_client.rerank.return_value = mock_response
        
        results = reranker.rerank_with_context(
            query="What were the delays?",
            results=sample_results[:2],
            case_context="Shockley v. City of Los Angeles - Social Equity case",
            top_n=1,
        )
        
        # Should have called rerank with enhanced query
        call_args = mock_cohere_client.rerank.call_args
        query_arg = call_args.kwargs.get("query") or call_args[1].get("query")
        assert "Shockley" in query_arg or "Social Equity" in query_arg

    def test_rerank_with_empty_context(self, reranker: Reranker, sample_results, mock_cohere_client):
        """Test reranking with empty context falls back to regular rerank."""
        mock_response = MagicMock()
        mock_response.results = [
            MagicMock(index=0, relevance_score=0.9),
        ]
        mock_cohere_client.rerank.return_value = mock_response
        
        results = reranker.rerank_with_context(
            query="test query",
            results=sample_results[:2],
            case_context="",
            top_n=1,
        )
        
        assert len(results) == 1


class TestCrossEncoderReranker:
    """Tests for local cross-encoder reranking."""

    @pytest.fixture
    def reranker(self) -> CrossEncoderReranker:
        """Create a cross-encoder reranker."""
        return CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

    @pytest.fixture
    def sample_results(self) -> list[SearchResult]:
        """Create sample search results."""
        results = []
        contents = [
            "The DCR processed Social Equity applications slowly.",
            "Weather forecast shows rain tomorrow.",
            "Social Equity Program faced significant delays.",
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
        
        return results

    def test_init_model_name(self, reranker: CrossEncoderReranker):
        """Test model name is set correctly."""
        assert reranker.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def test_rerank_empty_results(self, reranker: CrossEncoderReranker):
        """Test reranking empty results."""
        results = reranker.rerank("test query", [])
        assert results == []

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_loads_model_lazily(self, mock_cross_encoder, reranker: CrossEncoderReranker, sample_results):
        """Test that model is loaded lazily."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.9, 0.1, 0.5]
        mock_cross_encoder.return_value = mock_model
        
        # Model should not be loaded yet
        assert reranker._model is None
        
        # Reranking should load the model
        results = reranker.rerank("DCR delays", sample_results)
        
        # Model should be loaded now
        mock_cross_encoder.assert_called_once()

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_orders_by_score(self, mock_cross_encoder, reranker: CrossEncoderReranker, sample_results):
        """Test that results are ordered by cross-encoder score."""
        mock_model = MagicMock()
        # Scores: [0.3, 0.9, 0.6] - index 1 should be first
        mock_model.predict.return_value = [0.3, 0.9, 0.6]
        mock_cross_encoder.return_value = mock_model
        
        results = reranker.rerank("test query", sample_results, top_n=3)
        
        # Should be ordered by score (highest first)
        assert results[0].rerank_score == 0.9
        assert results[1].rerank_score == 0.6
        assert results[2].rerank_score == 0.3

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_respects_top_n(self, mock_cross_encoder, reranker: CrossEncoderReranker, sample_results):
        """Test that top_n limits results."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.5, 0.9, 0.7]
        mock_cross_encoder.return_value = mock_model
        
        results = reranker.rerank("test query", sample_results, top_n=2)
        
        assert len(results) == 2

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_updates_rerank_score(self, mock_cross_encoder, reranker: CrossEncoderReranker, sample_results):
        """Test that rerank_score is set on results."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.5, 0.9, 0.7]
        mock_cross_encoder.return_value = mock_model
        
        results = reranker.rerank("test query", sample_results, top_n=3)
        
        for result in results:
            assert result.rerank_score is not None
            assert isinstance(result.rerank_score, float)



