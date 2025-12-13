"""Shared pytest fixtures for Legal RAG tests."""

import pytest
from datetime import date
from unittest.mock import MagicMock, patch

from src.models import (
    CaseId,
    ChunkMetadata,
    Confidentiality,
    DocumentMetadata,
    DocumentType,
    FileType,
    ProcessedChunk,
    ProcessedDocument,
    SearchResult,
)


# =============================================================================
# Sample Document Fixtures
# =============================================================================


@pytest.fixture
def sample_legal_text() -> str:
    """Sample legal document text with citations."""
    return """MOTION FOR SUMMARY JUDGMENT

I. INTRODUCTION

Plaintiff Madison Shockley brings this motion for summary judgment against the City of Los Angeles pursuant to Fed. R. Civ. P. 56(a).

II. STATEMENT OF FACTS

1. On January 15, 2023, Plaintiff submitted a Social Equity application to the Department of Cannabis Regulation (DCR).

2. The DCR failed to process the application within the statutory timeframe. See Cal. Bus. & Prof. Code § 26070.

3. In Smith v. Jones, 123 F.3d 456 (9th Cir. 2020), the court held that unreasonable delays constitute a denial of due process.

III. LEGAL ARGUMENT

The City's conduct violates 42 U.S.C. § 1983 and the Equal Protection Clause of the Fourteenth Amendment.

See Exhibit A for the complete application timeline.
See Exhibit B-1 for correspondence with DCR.

[Page 1]

IV. CONCLUSION

For the foregoing reasons, Plaintiff respectfully requests that this Court grant summary judgment.

DATED: March 15, 2024

_______________________
Attorney for Plaintiff
"""


@pytest.fixture
def sample_deposition_text() -> str:
    """Sample deposition transcript with Q&A format."""
    return """DEPOSITION OF JANE DOE
Case No. 2024-CV-12345
March 10, 2024

Q. Please state your name for the record.
A. My name is Jane Doe.

Q. What is your position with the Department of Cannabis Regulation?
A. I am a Senior Program Manager responsible for processing Social Equity applications.

Q. How long have you held this position?
A. Approximately three years, since January 2021.

Q. Are you familiar with the Plaintiff's application?
A. Yes, I reviewed it as part of the verification process.

Q. What was the result of your review?
A. The application was placed in a pending status due to incomplete documentation regarding residency verification.

Q. Did you communicate this to the Plaintiff?
A. I believe a letter was sent, but I don't recall the specific date.

Q. Can you refer to Exhibit C for the timeline?
A. Yes, looking at Exhibit C, the letter was sent on February 28, 2023.
"""


@pytest.fixture
def sample_declaration_text() -> str:
    """Sample declaration with numbered paragraphs."""
    return """DECLARATION OF MADISON SHOCKLEY

I, Madison Shockley, declare under penalty of perjury under the laws of the State of California as follows:

1. I am the Plaintiff in this action. I have personal knowledge of the facts set forth in this declaration, and if called as a witness, I could and would testify competently thereto.

2. On or about December 1, 2022, I began preparing my Social Equity application for a retail cannabis license in the City of Los Angeles.

3. I submitted my completed application to the Department of Cannabis Regulation (DCR) on January 15, 2023. A true and correct copy of the application is attached hereto as Exhibit A.

4. Despite multiple follow-up inquiries, I did not receive any substantive response from DCR for over six months.

5. On July 20, 2023, I received a letter stating that my application was "under review." See Exhibit B.

6. As of the date of this declaration, my application remains pending without resolution.

7. The delay has caused me significant financial harm, including but not limited to:
   a. Loss of potential business revenue;
   b. Continued payment of rent for a commercial property I cannot use;
   c. Legal fees incurred in pursuing this matter.

I declare under penalty of perjury under the laws of the State of California that the foregoing is true and correct.

Executed on March 1, 2024, at Los Angeles, California.

_______________________
Madison Shockley
"""


@pytest.fixture
def sample_document_metadata() -> DocumentMetadata:
    """Sample document metadata."""
    return DocumentMetadata(
        filename="motion_summary_judgment.pdf",
        file_path="/data/raw/shockley/motion_summary_judgment.pdf",
        file_type=FileType.PDF,
        case_id=CaseId.SHOCKLEY,
        case_name="Shockley v. City of Los Angeles",
        doc_type=DocumentType.MOTION,
        document_date=date(2024, 3, 15),
        parties_mentioned=["Madison Shockley", "City of Los Angeles"],
        page_count=10,
        confidentiality=Confidentiality.PUBLIC,
    )


@pytest.fixture
def sample_processed_document(
    sample_legal_text: str, sample_document_metadata: DocumentMetadata
) -> ProcessedDocument:
    """Sample processed document for testing."""
    return ProcessedDocument(
        metadata=sample_document_metadata,
        raw_text=sample_legal_text,
        processing_time_seconds=1.5,
    )


@pytest.fixture
def sample_deposition_document(sample_deposition_text: str) -> ProcessedDocument:
    """Sample deposition document for testing."""
    metadata = DocumentMetadata(
        filename="doe_deposition.pdf",
        file_path="/data/raw/shockley/doe_deposition.pdf",
        file_type=FileType.PDF,
        case_id=CaseId.SHOCKLEY,
        case_name="Shockley v. City of Los Angeles",
        doc_type=DocumentType.DEPOSITION,
        document_date=date(2024, 3, 10),
        confidentiality=Confidentiality.PUBLIC,
    )
    return ProcessedDocument(
        metadata=metadata,
        raw_text=sample_deposition_text,
        processing_time_seconds=1.0,
    )


@pytest.fixture
def sample_declaration_document(sample_declaration_text: str) -> ProcessedDocument:
    """Sample declaration document for testing."""
    metadata = DocumentMetadata(
        filename="shockley_declaration.pdf",
        file_path="/data/raw/shockley/shockley_declaration.pdf",
        file_type=FileType.PDF,
        case_id=CaseId.SHOCKLEY,
        case_name="Shockley v. City of Los Angeles",
        doc_type=DocumentType.DECLARATION,
        document_date=date(2024, 3, 1),
        confidentiality=Confidentiality.PUBLIC,
    )
    return ProcessedDocument(
        metadata=metadata,
        raw_text=sample_declaration_text,
        processing_time_seconds=0.8,
    )


# =============================================================================
# Search Result Fixtures
# =============================================================================


@pytest.fixture
def sample_search_results() -> list[SearchResult]:
    """Sample search results for testing hybrid search and reranking."""
    results = []
    for i in range(10):
        metadata = ChunkMetadata(
            parent_doc_id=f"doc_{i}",
            chunk_index=0,
            total_chunks=1,
            filename=f"document_{i}.pdf",
            file_type=FileType.PDF,
            case_id=CaseId.SHOCKLEY,
            doc_type=DocumentType.MOTION,
        )
        result = SearchResult(
            chunk_id=f"chunk_{i}",
            content=f"This is sample content for chunk {i}. It mentions the DCR and Social Equity Program.",
            metadata=metadata,
            score=0.9 - (i * 0.05),  # Decreasing scores
        )
        results.append(result)
    return results


# =============================================================================
# Mock Fixtures
# =============================================================================


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing embeddings."""
    with patch("openai.OpenAI") as mock:
        client = MagicMock()
        mock.return_value = client
        
        # Mock embedding response
        embedding_response = MagicMock()
        embedding_response.data = [MagicMock(embedding=[0.1] * 3072)]
        client.embeddings.create.return_value = embedding_response
        
        yield client


@pytest.fixture
def mock_cohere_client():
    """Mock Cohere client for testing reranking."""
    with patch("cohere.Client") as mock:
        client = MagicMock()
        mock.return_value = client
        
        # Mock rerank response
        rerank_response = MagicMock()
        rerank_response.results = [
            MagicMock(index=2, relevance_score=0.95),
            MagicMock(index=0, relevance_score=0.85),
            MagicMock(index=1, relevance_score=0.75),
        ]
        client.rerank.return_value = rerank_response
        
        yield client


@pytest.fixture
def mock_qdrant_client():
    """Mock Qdrant client for testing vector operations."""
    with patch("qdrant_client.QdrantClient") as mock:
        client = MagicMock()
        mock.return_value = client
        
        # Mock collection info
        client.get_collections.return_value = MagicMock(collections=[])
        
        yield client



