"""Data models for the Cannabis Social Equity Evidence RAG system."""

from datetime import date, datetime
from enum import Enum
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class FileType(str, Enum):
    """Supported file types."""

    PDF = "pdf"
    VIDEO = "video"
    AUDIO = "audio"
    IMAGE = "image"
    DOCUMENT = "document"
    CHART = "chart"
    EMAIL = "email"


class DocumentCategory(str, Enum):
    """High-level document categories."""

    LEGAL_FILING = "legal_filing"
    GOVERNMENT_REPORT = "government_report"
    AGENCY_COMMUNICATION = "agency_communication"
    DECLARATION = "declaration"
    CORRESPONDENCE = "correspondence"
    MEETING_RECORD = "meeting_record"
    FINANCIAL = "financial"
    CONTRACT = "contract"
    MEDIA = "media"
    EVIDENCE = "evidence"
    OTHER = "other"


class DocumentType(str, Enum):
    """Comprehensive document type classifications."""

    # Legal Filings
    COMPLAINT = "complaint"
    MOTION = "motion"
    RULING = "ruling"
    DEPOSITION = "deposition"
    EXHIBIT = "exhibit"
    TRANSCRIPT = "transcript"
    BRIEF = "brief"
    DECLARATION = "declaration"
    AFFIDAVIT = "affidavit"
    SUBPOENA = "subpoena"

    # Government Reports
    ANNUAL_REPORT = "annual_report"
    AUDIT_REPORT = "audit_report"
    BUDGET_REPORT = "budget_report"
    GRANT_AGREEMENT = "grant_agreement"
    PROGRAM_DOCUMENT = "program_document"
    POLICY_DOCUMENT = "policy_document"
    STAFF_REPORT = "staff_report"

    # Agency Communications
    NEWSLETTER = "newsletter"
    BULLETIN = "bulletin"
    PRESS_RELEASE = "press_release"
    CPRA_RESPONSE = "cpra_response"
    FOIA_RELEASE = "foia_release"
    PUBLIC_NOTICE = "public_notice"

    # Declarations & Statements
    SWORN_STATEMENT = "sworn_statement"
    WITNESS_STATEMENT = "witness_statement"
    EXPERT_DECLARATION = "expert_declaration"

    # Correspondence
    EMAIL = "email"
    LETTER = "letter"
    MEMO = "memo"
    NOTICE = "notice"
    DEMAND_LETTER = "demand_letter"

    # Meeting Records
    MEETING_MINUTES = "meeting_minutes"
    HEARING_TRANSCRIPT = "hearing_transcript"
    COUNCIL_RECORD = "council_record"
    COMMISSION_RECORD = "commission_record"

    # Financial Documents
    INVOICE = "invoice"
    RECEIPT = "receipt"
    FINANCIAL_STATEMENT = "financial_statement"
    TAX_DOCUMENT = "tax_document"
    BANK_RECORD = "bank_record"

    # Contracts & Agreements
    CONTRACT = "contract"
    AGREEMENT = "agreement"
    LICENSE = "license"
    PERMIT = "permit"
    LEASE = "lease"

    # Media & News
    NEWS_ARTICLE = "news_article"
    SOCIAL_MEDIA_POST = "social_media_post"
    PRESS_COVERAGE = "press_coverage"
    BLOG_POST = "blog_post"

    # Evidence
    PHOTOGRAPH = "photograph"
    VIDEO_EVIDENCE = "video_evidence"
    AUDIO_EVIDENCE = "audio_evidence"
    SCREENSHOT = "screenshot"
    CHART = "chart"
    DIAGRAM = "diagram"

    # Other
    REPORT = "report"
    EVIDENCE = "evidence"
    OTHER = "other"


# Mapping from DocumentType to DocumentCategory
DOCUMENT_TYPE_CATEGORIES = {
    # Legal Filings
    DocumentType.COMPLAINT: DocumentCategory.LEGAL_FILING,
    DocumentType.MOTION: DocumentCategory.LEGAL_FILING,
    DocumentType.RULING: DocumentCategory.LEGAL_FILING,
    DocumentType.DEPOSITION: DocumentCategory.LEGAL_FILING,
    DocumentType.EXHIBIT: DocumentCategory.LEGAL_FILING,
    DocumentType.TRANSCRIPT: DocumentCategory.LEGAL_FILING,
    DocumentType.BRIEF: DocumentCategory.LEGAL_FILING,
    DocumentType.DECLARATION: DocumentCategory.DECLARATION,
    DocumentType.AFFIDAVIT: DocumentCategory.DECLARATION,
    DocumentType.SUBPOENA: DocumentCategory.LEGAL_FILING,

    # Government Reports
    DocumentType.ANNUAL_REPORT: DocumentCategory.GOVERNMENT_REPORT,
    DocumentType.AUDIT_REPORT: DocumentCategory.GOVERNMENT_REPORT,
    DocumentType.BUDGET_REPORT: DocumentCategory.GOVERNMENT_REPORT,
    DocumentType.GRANT_AGREEMENT: DocumentCategory.GOVERNMENT_REPORT,
    DocumentType.PROGRAM_DOCUMENT: DocumentCategory.GOVERNMENT_REPORT,
    DocumentType.POLICY_DOCUMENT: DocumentCategory.GOVERNMENT_REPORT,
    DocumentType.STAFF_REPORT: DocumentCategory.GOVERNMENT_REPORT,

    # Agency Communications
    DocumentType.NEWSLETTER: DocumentCategory.AGENCY_COMMUNICATION,
    DocumentType.BULLETIN: DocumentCategory.AGENCY_COMMUNICATION,
    DocumentType.PRESS_RELEASE: DocumentCategory.AGENCY_COMMUNICATION,
    DocumentType.CPRA_RESPONSE: DocumentCategory.AGENCY_COMMUNICATION,
    DocumentType.FOIA_RELEASE: DocumentCategory.AGENCY_COMMUNICATION,
    DocumentType.PUBLIC_NOTICE: DocumentCategory.AGENCY_COMMUNICATION,

    # Declarations
    DocumentType.SWORN_STATEMENT: DocumentCategory.DECLARATION,
    DocumentType.WITNESS_STATEMENT: DocumentCategory.DECLARATION,
    DocumentType.EXPERT_DECLARATION: DocumentCategory.DECLARATION,

    # Correspondence
    DocumentType.EMAIL: DocumentCategory.CORRESPONDENCE,
    DocumentType.LETTER: DocumentCategory.CORRESPONDENCE,
    DocumentType.MEMO: DocumentCategory.CORRESPONDENCE,
    DocumentType.NOTICE: DocumentCategory.CORRESPONDENCE,
    DocumentType.DEMAND_LETTER: DocumentCategory.CORRESPONDENCE,

    # Meeting Records
    DocumentType.MEETING_MINUTES: DocumentCategory.MEETING_RECORD,
    DocumentType.HEARING_TRANSCRIPT: DocumentCategory.MEETING_RECORD,
    DocumentType.COUNCIL_RECORD: DocumentCategory.MEETING_RECORD,
    DocumentType.COMMISSION_RECORD: DocumentCategory.MEETING_RECORD,

    # Financial
    DocumentType.INVOICE: DocumentCategory.FINANCIAL,
    DocumentType.RECEIPT: DocumentCategory.FINANCIAL,
    DocumentType.FINANCIAL_STATEMENT: DocumentCategory.FINANCIAL,
    DocumentType.TAX_DOCUMENT: DocumentCategory.FINANCIAL,
    DocumentType.BANK_RECORD: DocumentCategory.FINANCIAL,

    # Contracts
    DocumentType.CONTRACT: DocumentCategory.CONTRACT,
    DocumentType.AGREEMENT: DocumentCategory.CONTRACT,
    DocumentType.LICENSE: DocumentCategory.CONTRACT,
    DocumentType.PERMIT: DocumentCategory.CONTRACT,
    DocumentType.LEASE: DocumentCategory.CONTRACT,

    # Media
    DocumentType.NEWS_ARTICLE: DocumentCategory.MEDIA,
    DocumentType.SOCIAL_MEDIA_POST: DocumentCategory.MEDIA,
    DocumentType.PRESS_COVERAGE: DocumentCategory.MEDIA,
    DocumentType.BLOG_POST: DocumentCategory.MEDIA,

    # Evidence
    DocumentType.PHOTOGRAPH: DocumentCategory.EVIDENCE,
    DocumentType.VIDEO_EVIDENCE: DocumentCategory.EVIDENCE,
    DocumentType.AUDIO_EVIDENCE: DocumentCategory.EVIDENCE,
    DocumentType.SCREENSHOT: DocumentCategory.EVIDENCE,
    DocumentType.CHART: DocumentCategory.EVIDENCE,
    DocumentType.DIAGRAM: DocumentCategory.EVIDENCE,

    # Other
    DocumentType.REPORT: DocumentCategory.OTHER,
    DocumentType.EVIDENCE: DocumentCategory.EVIDENCE,
    DocumentType.OTHER: DocumentCategory.OTHER,
}


def get_document_category(doc_type: DocumentType) -> DocumentCategory:
    """Get the category for a document type."""
    return DOCUMENT_TYPE_CATEGORIES.get(doc_type, DocumentCategory.OTHER)


class CaseId(str, Enum):
    """Case identifiers for the three related cannabis social equity cases."""

    SHOCKLEY = "shockley"
    KIKA_KEITH = "kika_keith"
    CLASS_ACTION = "class_action"


# Case descriptions and metadata
CASE_INFO = {
    CaseId.SHOCKLEY: {
        "name": "Shockley v. City of Los Angeles",
        "description": "Individual social equity applicant case",
        "key_parties": ["Madison Shockley", "City of Los Angeles", "DCR"],
    },
    CaseId.KIKA_KEITH: {
        "name": "Kika Keith Case",
        "description": "Cross-complaint case related to cannabis social equity",
        "key_parties": ["Kika Keith"],
    },
    CaseId.CLASS_ACTION: {
        "name": "Social Equity Class Action",
        "description": "Class action on behalf of social equity applicants",
        "key_parties": ["Social Equity Applicants", "City of Los Angeles"],
    },
}


class Confidentiality(str, Enum):
    """Document confidentiality levels."""

    PUBLIC = "public"
    CONFIDENTIAL = "confidential"
    PRIVILEGED = "privileged"
    ATTORNEY_CLIENT = "attorney_client"
    WORK_PRODUCT = "work_product"


class EvidenceCategory(str, Enum):
    """Categories for evidence classification."""

    DOCUMENTARY = "documentary"
    PHOTOGRAPHIC = "photographic"
    VIDEO = "video"
    AUDIO = "audio"
    FINANCIAL = "financial"
    DIGITAL = "digital"
    TESTIMONIAL = "testimonial"
    DEMONSTRATIVE = "demonstrative"


class DocumentMetadata(BaseModel):
    """Comprehensive metadata for all document types."""

    # Identity
    doc_id: str = Field(default_factory=lambda: str(uuid4()))
    filename: str
    file_path: str
    file_type: FileType

    # Case Information
    case_id: CaseId
    case_name: str = ""

    # Document Classification
    doc_type: DocumentType = DocumentType.OTHER
    doc_category: Optional[DocumentCategory] = None

    # Temporal
    document_date: Optional[date] = None
    ingestion_date: datetime = Field(default_factory=datetime.utcnow)

    # Legal Context
    parties_mentioned: list[str] = Field(default_factory=list)
    exhibit_number: Optional[str] = None
    bates_number: Optional[str] = None

    # Content Location (varies by file type)
    page_number: Optional[int] = None
    page_count: Optional[int] = None
    timestamp_start: Optional[float] = None  # For audio/video (seconds)
    timestamp_end: Optional[float] = None
    duration_seconds: Optional[float] = None

    # Government Document Fields
    agency_source: Optional[str] = None  # "DCR", "CEG", "City Council"
    report_period: Optional[str] = None  # "FY 2023-24", "Q1 2024"
    programs_referenced: list[str] = Field(default_factory=list)

    # Correspondence Fields
    sender: Optional[str] = None
    recipients: list[str] = Field(default_factory=list)
    cc_recipients: list[str] = Field(default_factory=list)
    subject_line: Optional[str] = None
    email_thread_id: Optional[str] = None

    # Declaration Fields
    declarant_name: Optional[str] = None
    declaration_date: Optional[date] = None
    notarized: bool = False

    # Evidence Fields
    evidence_category: Optional[EvidenceCategory] = None
    chain_of_custody: Optional[str] = None
    authentication_status: Optional[str] = None

    # Classification
    confidentiality: Confidentiality = Confidentiality.PUBLIC
    tags: list[str] = Field(default_factory=list)

    # Cannabis Social Equity Specific
    entities_mentioned: list[str] = Field(default_factory=list)  # Agencies, orgs
    license_types_mentioned: list[str] = Field(default_factory=list)
    application_rounds: list[str] = Field(default_factory=list)  # Round 1, 2, 3

    # Processing metadata
    processed: bool = False
    processing_errors: list[str] = Field(default_factory=list)

    def __init__(self, **data):
        super().__init__(**data)
        # Auto-set category from doc_type if not provided
        if self.doc_category is None and self.doc_type:
            self.doc_category = get_document_category(self.doc_type)


class ChunkMetadata(BaseModel):
    """Metadata for document chunks stored in the vector database."""

    # Chunk Identity
    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    parent_doc_id: str
    chunk_index: int
    total_chunks: int

    # Inherited from parent document
    filename: str
    file_type: FileType
    case_id: CaseId
    case_name: str = ""
    doc_type: DocumentType = DocumentType.OTHER
    doc_category: Optional[DocumentCategory] = None
    document_date: Optional[date] = None

    # Location within document
    page_number: Optional[int] = None
    page_numbers: list[int] = Field(default_factory=list)
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None

    # Legal context
    parties_mentioned: list[str] = Field(default_factory=list)
    exhibit_number: Optional[str] = None
    bates_number: Optional[str] = None

    # Chunk-specific
    section_title: Optional[str] = None
    has_citation: bool = False
    citation_references: list[str] = Field(default_factory=list)

    # Government Document Fields
    agency_source: Optional[str] = None
    report_period: Optional[str] = None
    programs_referenced: list[str] = Field(default_factory=list)

    # Correspondence Fields
    sender: Optional[str] = None
    recipients: list[str] = Field(default_factory=list)
    subject_line: Optional[str] = None
    email_thread_id: Optional[str] = None

    # Declaration Fields
    declarant_name: Optional[str] = None
    paragraph_number: Optional[int] = None
    notarized: bool = False

    # Evidence Fields
    evidence_category: Optional[EvidenceCategory] = None

    # Cannabis Social Equity Specific
    entities_mentioned: list[str] = Field(default_factory=list)
    license_types_mentioned: list[str] = Field(default_factory=list)
    application_rounds: list[str] = Field(default_factory=list)

    # Classification
    confidentiality: Confidentiality = Confidentiality.PUBLIC
    tags: list[str] = Field(default_factory=list)

    # Content type within chunk
    content_type: Literal[
        "text", "image_description", "transcript", "table", 
        "chart", "email_body", "email_header", "declaration_paragraph"
    ] = "text"


class ProcessedChunk(BaseModel):
    """A processed chunk ready for embedding and storage."""

    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    content: str
    metadata: ChunkMetadata
    token_count: int = 0


class ProcessedDocument(BaseModel):
    """Result of document processing."""

    metadata: DocumentMetadata
    chunks: list[ProcessedChunk] = Field(default_factory=list)
    raw_text: str = ""
    extracted_images: list[str] = Field(default_factory=list)
    tables: list[dict] = Field(default_factory=list)
    processing_time_seconds: float = 0.0


class SearchResult(BaseModel):
    """A single search result from the RAG system."""

    chunk_id: str
    content: str
    metadata: ChunkMetadata
    score: float
    rerank_score: Optional[float] = None


class RAGResponse(BaseModel):
    """Complete response from the RAG system."""

    query: str
    answer: str
    sources: list[SearchResult]
    model_used: str
    processing_time_seconds: float
    total_tokens: int = 0


class QueryFilters(BaseModel):
    """Filters for RAG queries."""

    case_ids: Optional[list[CaseId]] = None
    doc_types: Optional[list[DocumentType]] = None
    doc_categories: Optional[list[DocumentCategory]] = None
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    confidentiality: Optional[list[Confidentiality]] = None
    tags: Optional[list[str]] = None
    exhibit_numbers: Optional[list[str]] = None
    agencies: Optional[list[str]] = None
    entities: Optional[list[str]] = None
    programs: Optional[list[str]] = None
