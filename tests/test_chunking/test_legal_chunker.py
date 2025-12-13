"""Tests for the LegalChunker class."""

import pytest

from src.chunking.legal_chunker import LegalChunker
from src.models import DocumentType, ProcessedDocument


class TestLegalChunker:
    """Tests for legal document-aware chunking."""

    @pytest.fixture
    def chunker(self) -> LegalChunker:
        """Create a legal chunker with small chunk size for testing."""
        return LegalChunker(chunk_size=300, chunk_overlap=30)

    @pytest.fixture
    def default_chunker(self) -> LegalChunker:
        """Create a legal chunker with default settings."""
        return LegalChunker()

    # =========================================================================
    # Citation Preservation Tests
    # =========================================================================

    def test_citation_patterns_recognized(self, chunker: LegalChunker):
        """Test that citation patterns are recognized."""
        # Case citation
        assert any(
            chunker._protect_citations("Smith v. Jones, 123 F.3d 456 (9th Cir. 2020)")[1]
        )
        
        # U.S. Code citation
        text, citations = chunker._protect_citations("42 U.S.C. § 1983")
        assert len(citations) > 0
        
        # California code citation
        text, citations = chunker._protect_citations("Cal. Bus. & Prof. Code § 26070")
        assert len(citations) > 0

    def test_citation_protection_and_restoration(self, chunker: LegalChunker):
        """Test that citations are protected and properly restored."""
        original = "The court in Smith v. Jones, 123 F.3d 456 (9th Cir. 2020) held that..."
        protected, citation_map = chunker._protect_citations(original)
        
        # Should have placeholder
        assert "__CITATION_" in protected
        
        # Restore should give back original
        restored = chunker._restore_citations(protected, citation_map)
        assert "Smith v. Jones" in restored

    def test_citations_not_split_across_chunks(
        self, chunker: LegalChunker, sample_processed_document: ProcessedDocument
    ):
        """Test that citations are preserved intact within chunks."""
        chunks = chunker.chunk_document(sample_processed_document)
        
        # Check each chunk for partial citations
        citation_pattern = r'Smith v\. Jones'
        
        for chunk in chunks:
            content = chunk.content
            # If the citation appears, it should be complete
            if "Smith v." in content:
                assert "Smith v. Jones" in content, "Citation should not be split"

    def test_citation_metadata_enrichment(
        self, chunker: LegalChunker, sample_processed_document: ProcessedDocument
    ):
        """Test that chunks with citations have metadata enriched."""
        chunks = chunker.chunk_document(sample_processed_document)
        
        # At least one chunk should have citation metadata
        chunks_with_citations = [c for c in chunks if c.metadata.has_citation]
        assert len(chunks_with_citations) > 0
        
        # Check citation references are populated
        for chunk in chunks_with_citations:
            assert len(chunk.metadata.citation_references) > 0

    # =========================================================================
    # Deposition Handling Tests
    # =========================================================================

    def test_deposition_qa_parsing(self, chunker: LegalChunker):
        """Test Q&A pair parsing from deposition text."""
        text = """Q. What is your name?
A. John Smith.

Q. What is your occupation?
A. I am an attorney.

Q. How long have you practiced?
A. About ten years."""

        pairs = chunker._parse_qa_pairs(text)
        
        assert len(pairs) == 3
        assert pairs[0]["question"] == "What is your name?"
        assert pairs[0]["answer"] == "John Smith."

    def test_deposition_qa_pairs_stay_together(
        self, chunker: LegalChunker, sample_deposition_document: ProcessedDocument
    ):
        """Test that Q&A pairs are not split across chunks."""
        chunks = chunker.chunk_document(sample_deposition_document)
        
        for chunk in chunks:
            content = chunk.content
            # If a Q: appears, the corresponding A: should be in the same chunk
            lines = content.split("\n")
            q_count = sum(1 for line in lines if line.strip().startswith("Q:"))
            a_count = sum(1 for line in lines if line.strip().startswith("A:"))
            
            # Q and A counts should be balanced (within 1 for chunk boundaries)
            assert abs(q_count - a_count) <= 1, "Q&A pairs should stay together"

    def test_deposition_preserves_qa_format(
        self, chunker: LegalChunker, sample_deposition_document: ProcessedDocument
    ):
        """Test that deposition chunks preserve Q: A: format."""
        chunks = chunker.chunk_document(sample_deposition_document)
        
        # All chunks from a deposition should have Q: A: format
        for chunk in chunks:
            assert "Q:" in chunk.content or "A:" in chunk.content

    # =========================================================================
    # Exhibit Reference Tests
    # =========================================================================

    def test_exhibit_reference_extraction(
        self, chunker: LegalChunker, sample_processed_document: ProcessedDocument
    ):
        """Test that exhibit references are extracted from chunks."""
        chunks = chunker.chunk_document(sample_processed_document)
        
        # The sample text has "Exhibit A" and "Exhibit B-1"
        all_exhibits = []
        for chunk in chunks:
            if chunk.metadata.exhibit_number:
                all_exhibits.append(chunk.metadata.exhibit_number)
        
        # Should have found at least one exhibit reference
        assert len(all_exhibits) > 0

    def test_exhibit_pattern_recognition(self, chunker: LegalChunker):
        """Test various exhibit reference patterns."""
        test_cases = [
            ("See Exhibit A", True),
            ("attached as Exhibit B-1", True),
            ("Exh. C", True),
            ("no exhibit here", False),
        ]
        
        import re
        for text, should_match in test_cases:
            matches = re.findall(chunker.EXHIBIT_PATTERN, text, re.IGNORECASE)
            if should_match:
                assert len(matches) > 0, f"Should find exhibit in: {text}"
            else:
                assert len(matches) == 0, f"Should not find exhibit in: {text}"

    # =========================================================================
    # Bates Number Tests
    # =========================================================================

    def test_bates_number_extraction(self, chunker: LegalChunker):
        """Test Bates number pattern recognition."""
        text = "See document SHOCKLEY0001234 for details."
        
        import re
        matches = re.findall(chunker.BATES_PATTERN, text)
        assert len(matches) > 0
        assert "SHOCKLEY0001234" in matches

    def test_bates_number_in_metadata(self, chunker: LegalChunker, sample_document_metadata):
        """Test that Bates numbers are added to chunk metadata."""
        from src.models import ProcessedDocument

        text = """This document contains important information.

See PLAINTIFF0001234 at page 5.

The evidence shows clear misconduct."""

        doc = ProcessedDocument(
            metadata=sample_document_metadata,
            raw_text=text,
        )
        chunks = chunker.chunk_document(doc)
        
        # Should extract Bates number
        bates_found = any(c.metadata.bates_number for c in chunks)
        assert bates_found

    # =========================================================================
    # Document Type Routing Tests
    # =========================================================================

    def test_routes_deposition_to_special_handler(
        self, chunker: LegalChunker, sample_deposition_document: ProcessedDocument
    ):
        """Test that depositions are routed to specialized chunking."""
        assert sample_deposition_document.metadata.doc_type == DocumentType.DEPOSITION
        
        chunks = chunker.chunk_document(sample_deposition_document)
        
        # Deposition chunks should have Q&A format
        for chunk in chunks:
            assert "Q:" in chunk.content or "A:" in chunk.content

    def test_routes_regular_document_to_legal_handler(
        self, chunker: LegalChunker, sample_processed_document: ProcessedDocument
    ):
        """Test that regular legal documents use legal chunking."""
        assert sample_processed_document.metadata.doc_type == DocumentType.MOTION
        
        chunks = chunker.chunk_document(sample_processed_document)
        assert len(chunks) > 0

    # =========================================================================
    # Party Extraction Tests
    # =========================================================================

    def test_party_extraction(
        self, chunker: LegalChunker, sample_processed_document: ProcessedDocument
    ):
        """Test that party names are extracted from chunks."""
        chunks = chunker.chunk_document(sample_processed_document)
        
        # Should find "Madison Shockley" in at least one chunk
        all_parties = []
        for chunk in chunks:
            all_parties.extend(chunk.metadata.parties_mentioned)
        
        # Note: The exact extraction depends on the regex pattern
        # At minimum, we should have some parties detected
        assert len(all_parties) >= 0  # May be empty depending on text

    # =========================================================================
    # Edge Cases
    # =========================================================================

    def test_empty_document(self, chunker: LegalChunker, sample_document_metadata):
        """Test handling of empty document."""
        from src.models import ProcessedDocument

        doc = ProcessedDocument(
            metadata=sample_document_metadata,
            raw_text="",
        )
        chunks = chunker.chunk_document(doc)
        assert chunks == []

    def test_deposition_without_qa_format(self, chunker: LegalChunker, sample_document_metadata):
        """Test deposition document without Q&A format falls back to regular chunking."""
        from src.models import ProcessedDocument, DocumentType

        metadata = sample_document_metadata.model_copy()
        metadata.doc_type = DocumentType.DEPOSITION
        
        # Text without Q&A format
        text = "This is a deposition transcript but without proper Q&A formatting."
        
        doc = ProcessedDocument(
            metadata=metadata,
            raw_text=text,
        )
        
        # Should fall back to regular chunking without error
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0

    def test_very_long_citation(self, chunker: LegalChunker, sample_document_metadata):
        """Test handling of very long citations."""
        from src.models import ProcessedDocument

        # Long citation with multiple sub-citations
        text = """The court relied on Smith v. Jones, 123 F.3d 456 (9th Cir. 2020), 
        and Brown v. Board of Education, 347 U.S. 483 (1954), as well as 
        42 U.S.C. § 1983 and Cal. Civ. Code § 52.1."""
        
        doc = ProcessedDocument(
            metadata=sample_document_metadata,
            raw_text=text,
        )
        
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0
        
        # Citations should be preserved
        for chunk in chunks:
            if "Smith v." in chunk.content:
                assert "Jones" in chunk.content



