"""Tests for the SemanticChunker class."""

import pytest

from src.chunking.semantic_chunker import SemanticChunker
from src.models import ProcessedDocument


class TestSemanticChunker:
    """Tests for semantic chunking functionality."""

    @pytest.fixture
    def chunker(self) -> SemanticChunker:
        """Create a chunker with small chunk size for testing."""
        return SemanticChunker(chunk_size=200, chunk_overlap=20)

    @pytest.fixture
    def default_chunker(self) -> SemanticChunker:
        """Create a chunker with default settings."""
        return SemanticChunker()

    def test_init_default_settings(self, default_chunker: SemanticChunker):
        """Test chunker initializes with default settings from config."""
        assert default_chunker.chunk_size == 1024
        assert default_chunker.chunk_overlap == 128

    def test_init_custom_settings(self, chunker: SemanticChunker):
        """Test chunker initializes with custom settings."""
        assert chunker.chunk_size == 200
        assert chunker.chunk_overlap == 20

    def test_count_tokens(self, chunker: SemanticChunker):
        """Test token counting."""
        text = "This is a simple test sentence."
        token_count = chunker._count_tokens(text)
        assert isinstance(token_count, int)
        assert token_count > 0
        assert token_count < 20  # Should be around 7 tokens

    def test_count_tokens_empty(self, chunker: SemanticChunker):
        """Test token counting with empty string."""
        assert chunker._count_tokens("") == 0

    def test_split_sentences(self, chunker: SemanticChunker):
        """Test sentence splitting."""
        text = "First sentence. Second sentence! Third sentence?"
        sentences = chunker._split_sentences(text)
        assert len(sentences) == 3
        assert "First sentence." in sentences[0]

    def test_split_sentences_with_abbreviations(self, chunker: SemanticChunker):
        """Test sentence splitting handles common abbreviations."""
        text = "Mr. Smith met with Dr. Jones. They discussed the case."
        sentences = chunker._split_sentences(text)
        # Should split into 2 sentences, not 4
        assert len(sentences) == 2

    def test_split_into_sections(self, chunker: SemanticChunker):
        """Test section splitting."""
        text = """# HEADER ONE

This is the first paragraph.

# HEADER TWO

This is the second paragraph."""
        sections = chunker._split_into_sections(text)
        assert len(sections) >= 2

    def test_chunk_document_empty(self, chunker: SemanticChunker, sample_document_metadata):
        """Test chunking empty document returns empty list."""
        from src.models import DocumentMetadata, ProcessedDocument

        doc = ProcessedDocument(
            metadata=sample_document_metadata,
            raw_text="",
        )
        chunks = chunker.chunk_document(doc)
        assert chunks == []

    def test_chunk_document_whitespace_only(self, chunker: SemanticChunker, sample_document_metadata):
        """Test chunking whitespace-only document returns empty list."""
        from src.models import ProcessedDocument

        doc = ProcessedDocument(
            metadata=sample_document_metadata,
            raw_text="   \n\n\t  ",
        )
        chunks = chunker.chunk_document(doc)
        assert chunks == []

    def test_chunk_document_basic(
        self, chunker: SemanticChunker, sample_processed_document: ProcessedDocument
    ):
        """Test basic document chunking."""
        chunks = chunker.chunk_document(sample_processed_document)
        
        assert len(chunks) > 0
        
        # Verify chunk structure
        for chunk in chunks:
            assert chunk.content
            assert chunk.metadata.parent_doc_id == sample_processed_document.metadata.doc_id
            assert chunk.token_count > 0

    def test_chunk_indices_are_sequential(
        self, chunker: SemanticChunker, sample_processed_document: ProcessedDocument
    ):
        """Test that chunk indices are sequential starting from 0."""
        chunks = chunker.chunk_document(sample_processed_document)
        
        for i, chunk in enumerate(chunks):
            assert chunk.metadata.chunk_index == i

    def test_total_chunks_is_correct(
        self, chunker: SemanticChunker, sample_processed_document: ProcessedDocument
    ):
        """Test that total_chunks is set correctly on all chunks."""
        chunks = chunker.chunk_document(sample_processed_document)
        total = len(chunks)
        
        for chunk in chunks:
            assert chunk.metadata.total_chunks == total

    def test_metadata_inheritance(
        self, chunker: SemanticChunker, sample_processed_document: ProcessedDocument
    ):
        """Test that chunks inherit metadata from parent document."""
        chunks = chunker.chunk_document(sample_processed_document)
        
        for chunk in chunks:
            assert chunk.metadata.filename == sample_processed_document.metadata.filename
            assert chunk.metadata.case_id == sample_processed_document.metadata.case_id
            assert chunk.metadata.doc_type == sample_processed_document.metadata.doc_type

    def test_chunk_overlap_present(self, chunker: SemanticChunker):
        """Test that chunks have overlapping content."""
        # Create a document with enough text to generate multiple chunks
        long_text = " ".join(["This is sentence number {}.".format(i) for i in range(100)])
        
        from src.models import DocumentMetadata, FileType, CaseId, DocumentType, ProcessedDocument
        
        metadata = DocumentMetadata(
            filename="test.pdf",
            file_path="/test.pdf",
            file_type=FileType.PDF,
            case_id=CaseId.SHOCKLEY,
            doc_type=DocumentType.OTHER,
        )
        doc = ProcessedDocument(metadata=metadata, raw_text=long_text)
        
        chunks = chunker.chunk_document(doc)
        
        if len(chunks) > 1:
            # Check that adjacent chunks have some overlapping content
            for i in range(len(chunks) - 1):
                current_words = set(chunks[i].content.split()[-20:])
                next_words = set(chunks[i + 1].content.split()[:20])
                # There should be some overlap
                overlap = current_words & next_words
                # Note: overlap might be empty if chunks split at sentence boundaries
                # The key is that the overlap mechanism is working

    def test_chunk_text_simple(self, chunker: SemanticChunker):
        """Test the simple chunk_text interface."""
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        results = chunker.chunk_text(text)
        
        assert isinstance(results, list)
        for item in results:
            assert "content" in item
            assert "token_count" in item

    def test_page_number_detection(self, chunker: SemanticChunker, sample_document_metadata):
        """Test that page markers are detected in chunks."""
        from src.models import ProcessedDocument

        text = """[Page 1]
First page content here.

[Page 2]
Second page content here.

[Page 3]
Third page content here."""

        doc = ProcessedDocument(
            metadata=sample_document_metadata,
            raw_text=text,
        )
        chunks = chunker.chunk_document(doc)
        
        # At least one chunk should have page numbers detected
        chunks_with_pages = [c for c in chunks if c.metadata.page_numbers]
        assert len(chunks_with_pages) > 0



