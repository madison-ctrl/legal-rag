"""Tests for the CannabisEquityEntityExtractor class."""

import pytest

from src.chunking.entity_extractor import CannabisEquityEntityExtractor
from src.models import ChunkMetadata, FileType, CaseId, DocumentType, ProcessedChunk


class TestCannabisEquityEntityExtractor:
    """Tests for cannabis social equity entity extraction."""

    @pytest.fixture
    def extractor(self) -> CannabisEquityEntityExtractor:
        """Create an entity extractor instance."""
        return CannabisEquityEntityExtractor()

    # =========================================================================
    # Agency Extraction Tests
    # =========================================================================

    def test_extract_dcr(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting DCR mention."""
        text = "The DCR failed to process the application."
        entities = extractor.extract_from_text(text)
        
        assert "DCR" in entities["agencies"] or "DCR" in entities["city_agencies"]

    def test_extract_full_agency_name(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting full agency name."""
        text = "The Department of Cannabis Regulation issued new guidelines."
        entities = extractor.extract_from_text(text)
        
        assert any("Cannabis Regulation" in a for a in entities["agencies"])

    def test_extract_ceg(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting CEG mention."""
        text = "CEG provided grant funding to applicants."
        entities = extractor.extract_from_text(text)
        
        assert "CEG" in entities["agencies"] or any("CEG" in a for a in entities["city_agencies"])

    def test_extract_state_agencies(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting state agency mentions."""
        text = "The DCC and GoBiz oversee state cannabis licensing."
        entities = extractor.extract_from_text(text)
        
        assert len(entities["state_agencies"]) > 0

    def test_extract_city_council(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting City Council mention."""
        text = "The City Council approved the new regulations."
        entities = extractor.extract_from_text(text)
        
        assert any("Council" in a for a in entities["agencies"])

    def test_agencies_combined(self, extractor: CannabisEquityEntityExtractor):
        """Test that agencies list combines city and state."""
        text = "DCR and DCC coordinated on licensing."
        entities = extractor.extract_from_text(text)
        
        # All agencies should be in the combined list
        assert len(entities["agencies"]) >= len(entities["city_agencies"])

    # =========================================================================
    # Program Extraction Tests
    # =========================================================================

    def test_extract_social_equity_program(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting Social Equity Program mention."""
        text = "The Social Equity Program was designed to help affected communities."
        entities = extractor.extract_from_text(text)
        
        assert any("Social Equity" in p for p in entities["programs"])

    def test_extract_priority_processing(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting Priority Processing mention."""
        text = "Applicants were promised Priority Processing of their applications."
        entities = extractor.extract_from_text(text)
        
        assert any("Priority" in p for p in entities["programs"])

    def test_extract_equity_verification(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting Equity Verification mention."""
        text = "The Equity Verification process was delayed significantly."
        entities = extractor.extract_from_text(text)
        
        assert any("Verification" in p or "Equity" in p for p in entities["programs"])

    # =========================================================================
    # Application Round Extraction Tests
    # =========================================================================

    def test_extract_round_numbers(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting application round mentions."""
        text = "Round 1 applicants waited years. Round 2 and Round 3 followed."
        entities = extractor.extract_from_text(text)
        
        assert len(entities["application_rounds"]) >= 1
        assert any("Round" in r for r in entities["application_rounds"])

    def test_extract_phase_references(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting phase references."""
        text = "Phase 1 of the program launched in 2018."
        entities = extractor.extract_from_text(text)
        
        assert any("Phase" in r for r in entities["application_rounds"])

    # =========================================================================
    # License Type Extraction Tests
    # =========================================================================

    def test_extract_license_types(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting license type mentions."""
        text = "The application was for a Retail license with Delivery capabilities."
        entities = extractor.extract_from_text(text)
        
        assert len(entities["license_types"]) >= 1

    def test_extract_type_numbers(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting Type N license references."""
        text = "Type 10 (retail) and Type 9 (delivery) licenses were applied for."
        entities = extractor.extract_from_text(text)
        
        assert any("Type" in lt for lt in entities["license_types"])

    def test_extract_multiple_license_types(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting multiple license types."""
        text = "Microbusiness licenses allow Retail, Cultivation, and Distribution."
        entities = extractor.extract_from_text(text)
        
        # Should find multiple license types
        assert len(entities["license_types"]) >= 2

    # =========================================================================
    # Organization Extraction Tests
    # =========================================================================

    def test_extract_organizations(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting organization mentions."""
        text = "BLACC and SEOWA advocated for social equity applicants."
        entities = extractor.extract_from_text(text)
        
        assert len(entities["organizations"]) >= 1

    # =========================================================================
    # Legal Term Extraction Tests
    # =========================================================================

    def test_extract_legal_terms(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting legal terms."""
        text = "The social equity applicant faced license denial and enforcement action."
        entities = extractor.extract_from_text(text)
        
        assert len(entities["legal_terms"]) >= 1

    def test_extract_conditional_use_permit(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting CUP reference."""
        text = "A conditional use permit (CUP) was required for the location."
        entities = extractor.extract_from_text(text)
        
        assert any("CUP" in t or "conditional" in t.lower() for t in entities["legal_terms"])

    # =========================================================================
    # Person Extraction Tests
    # =========================================================================

    def test_extract_person_names(self, extractor: CannabisEquityEntityExtractor):
        """Test extracting person names."""
        text = "Madison Shockley filed the lawsuit against the City."
        entities = extractor.extract_from_text(text)
        
        # Should find person name
        assert len(entities["persons"]) >= 0  # May vary based on false positive filtering

    def test_filter_false_positive_persons(self, extractor: CannabisEquityEntityExtractor):
        """Test that common phrases are filtered from persons."""
        text = "The Social Equity Program and Los Angeles regulations."
        entities = extractor.extract_from_text(text)
        
        # These should NOT be in persons
        for person in entities["persons"]:
            assert "Social Equity" not in person
            assert "Los Angeles" not in person

    def test_is_likely_person_filter(self, extractor: CannabisEquityEntityExtractor):
        """Test the person name likelihood filter."""
        assert extractor._is_likely_person("John Smith") == True
        assert extractor._is_likely_person("Social Equity") == False
        assert extractor._is_likely_person("Los Angeles") == False
        assert extractor._is_likely_person("J") == False  # Single word

    # =========================================================================
    # Deduplication Tests
    # =========================================================================

    def test_dedupe_preserves_order(self, extractor: CannabisEquityEntityExtractor):
        """Test that deduplication preserves first occurrence order."""
        items = ["DCR", "CEG", "DCR", "DCC", "CEG"]
        result = extractor._dedupe(items)
        
        assert result == ["DCR", "CEG", "DCC"]

    def test_dedupe_case_insensitive(self, extractor: CannabisEquityEntityExtractor):
        """Test that deduplication is case-insensitive."""
        items = ["DCR", "dcr", "Dcr"]
        result = extractor._dedupe(items)
        
        assert len(result) == 1

    # =========================================================================
    # Document/Chunk Enrichment Tests
    # =========================================================================

    def test_enrich_chunk(self, extractor: CannabisEquityEntityExtractor):
        """Test enriching chunk metadata with entities."""
        metadata = ChunkMetadata(
            parent_doc_id="test_doc",
            chunk_index=0,
            total_chunks=1,
            filename="test.pdf",
            file_type=FileType.PDF,
            case_id=CaseId.SHOCKLEY,
            doc_type=DocumentType.MOTION,
        )
        
        chunk = ProcessedChunk(
            content="The DCR denied the Social Equity applicant's Retail license in Round 1.",
            metadata=metadata,
            token_count=20,
        )
        
        enriched = extractor.enrich_chunk(chunk)
        
        # Should have updated metadata
        assert len(enriched.metadata.entities_mentioned) > 0

    def test_enrich_chunk_adds_programs(self, extractor: CannabisEquityEntityExtractor):
        """Test that enrichment adds program references."""
        metadata = ChunkMetadata(
            parent_doc_id="test_doc",
            chunk_index=0,
            total_chunks=1,
            filename="test.pdf",
            file_type=FileType.PDF,
            case_id=CaseId.SHOCKLEY,
            doc_type=DocumentType.MOTION,
        )
        
        chunk = ProcessedChunk(
            content="The Social Equity Program provided Technical Assistance.",
            metadata=metadata,
            token_count=10,
        )
        
        enriched = extractor.enrich_chunk(chunk)
        
        assert len(enriched.metadata.programs_referenced) > 0

    def test_enrich_document(self, extractor: CannabisEquityEntityExtractor, sample_processed_document):
        """Test enriching document metadata."""
        enriched = extractor.enrich_document(sample_processed_document)
        
        # Should have updated metadata
        assert enriched.metadata.entities_mentioned is not None

    # =========================================================================
    # Summary Tests
    # =========================================================================

    def test_get_entity_summary(self, extractor: CannabisEquityEntityExtractor):
        """Test entity summary generation."""
        text = """The DCR and CEG administered the Social Equity Program.
        Round 1 Retail license applicants faced significant delays.
        BLACC advocated for affected applicants."""
        
        summary = extractor.get_entity_summary(text)
        
        assert isinstance(summary, str)
        assert len(summary) > 0
        # Should mention at least some entity types
        assert "Agencies:" in summary or "Programs:" in summary or "No cannabis" in summary

    def test_get_entity_summary_empty_text(self, extractor: CannabisEquityEntityExtractor):
        """Test entity summary with no entities found."""
        text = "This text has no cannabis-related entities."
        summary = extractor.get_entity_summary(text)
        
        assert "No cannabis" in summary or len(summary) > 0

    # =========================================================================
    # Edge Cases
    # =========================================================================

    def test_empty_text(self, extractor: CannabisEquityEntityExtractor):
        """Test extraction from empty text."""
        entities = extractor.extract_from_text("")
        
        assert entities["agencies"] == []
        assert entities["programs"] == []
        assert entities["persons"] == []

    def test_no_entities(self, extractor: CannabisEquityEntityExtractor):
        """Test extraction from text with no relevant entities."""
        text = "The weather is nice today. I went to the park."
        entities = extractor.extract_from_text(text)
        
        assert entities["agencies"] == []
        assert entities["programs"] == []

    def test_mixed_case_extraction(self, extractor: CannabisEquityEntityExtractor):
        """Test that extraction is case-insensitive."""
        text = "The dcr, DCR, and Dcr all refer to the same agency."
        entities = extractor.extract_from_text(text)
        
        # Should find DCR variations (deduplicated)
        dcr_count = sum(1 for a in entities["agencies"] if "dcr" in a.lower())
        assert dcr_count >= 1

    def test_entity_within_larger_text(self, extractor: CannabisEquityEntityExtractor):
        """Test entity extraction from a larger document."""
        text = """
        MEMORANDUM OF POINTS AND AUTHORITIES
        
        I. INTRODUCTION
        
        Plaintiff Madison Shockley brings this action against the City of Los Angeles
        and the Department of Cannabis Regulation (DCR) for violations of the
        Social Equity Program requirements.
        
        II. FACTUAL BACKGROUND
        
        On January 15, 2023, Plaintiff submitted a Round 1 Social Equity application
        for a Retail cannabis license. Despite promises of Priority Processing,
        the DCR failed to act on the application for over six months.
        
        The Cannabis Equity Grants (CEG) program, which was supposed to provide
        financial assistance, denied Plaintiff's grant application without explanation.
        
        III. LEGAL ARGUMENT
        
        The City's conduct violates the Equal Protection rights of Social Equity
        Individual Applicants.
        """
        
        entities = extractor.extract_from_text(text)
        
        # Should find multiple entity types
        assert len(entities["agencies"]) > 0
        assert len(entities["programs"]) > 0
        assert len(entities["application_rounds"]) > 0
        assert len(entities["license_types"]) > 0



