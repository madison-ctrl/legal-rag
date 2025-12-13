"""Configuration settings for the Cannabis Social Equity RAG system."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI Configuration
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_model: str = Field(default="gpt-4o", description="OpenAI model for generation")

    # Anthropic Configuration
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    anthropic_model: str = Field(
        default="claude-3-5-sonnet-20241022", description="Anthropic model for generation"
    )

    # Cohere Configuration (for reranking)
    cohere_api_key: str = Field(default="", description="Cohere API key for reranking")

    # Qdrant Configuration
    qdrant_host: str = Field(default="localhost", description="Qdrant host")
    qdrant_port: int = Field(default=6333, description="Qdrant port")
    qdrant_api_key: str | None = Field(default=None, description="Qdrant API key (optional)")
    qdrant_collection_name: str = Field(
        default="cannabis_equity_docs", description="Qdrant collection name"
    )

    # Embedding Configuration
    embedding_model: str = Field(
        default="text-embedding-3-large", description="OpenAI embedding model"
    )
    embedding_dimensions: int = Field(default=3072, description="Embedding vector dimensions")

    # LLM Configuration
    default_llm_provider: Literal["openai", "anthropic"] = Field(
        default="openai", description="Default LLM provider"
    )

    # Chunking Configuration
    chunk_size: int = Field(default=1024, description="Target chunk size in tokens")
    chunk_overlap: int = Field(default=128, description="Overlap between chunks in tokens")

    # Processing Configuration
    max_workers: int = Field(default=4, description="Max parallel workers for processing")

    # Whisper Configuration
    whisper_model: str = Field(default="large-v3", description="Whisper model for transcription")

    # Application Paths
    data_dir: Path = Field(default=Path("./data"), description="Data directory")
    cache_dir: Path = Field(default=Path("./cache"), description="Cache directory")

    # Logging
    log_level: str = Field(default="INFO", description="Logging level")

    # Redis Configuration (for caching)
    redis_host: str = Field(default="localhost", description="Redis host")
    redis_port: int = Field(default=6379, description="Redis port")
    redis_db: int = Field(default=0, description="Redis database number")
    redis_password: str | None = Field(default=None, description="Redis password (optional)")
    cache_enabled: bool = Field(default=True, description="Enable caching")
    cache_embedding_ttl: int = Field(default=86400, description="Embedding cache TTL in seconds (24h)")
    cache_query_ttl: int = Field(default=3600, description="Query cache TTL in seconds (1h)")

    # Authentication Configuration
    api_keys: str | None = Field(
        default=None,
        description="Comma-separated list of valid API keys (empty = auth disabled)"
    )

    # Neo4j Configuration (for Knowledge Graph)
    neo4j_uri: str = Field(default="bolt://localhost:7687", description="Neo4j Bolt URI")
    neo4j_user: str = Field(default="neo4j", description="Neo4j username")
    neo4j_password: str = Field(default="legalrag2024", description="Neo4j password")
    neo4j_database: str = Field(default="neo4j", description="Neo4j database name")

    @property
    def raw_data_dir(self) -> Path:
        """Directory for raw documents."""
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        """Directory for processed documents."""
        return self.data_dir / "processed"

    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Create case subdirectories with new names
        for case_id in CASE_IDS:
            (self.raw_data_dir / case_id).mkdir(parents=True, exist_ok=True)


# =============================================================================
# Case Configuration
# =============================================================================

CASE_IDS = ["shockley", "kika_keith", "class_action"]

CASE_DESCRIPTIONS = {
    "shockley": {
        "name": "Shockley v. City of Los Angeles",
        "description": "Individual social equity applicant case challenging DCR/CEG administration",
        "key_parties": ["Madison Shockley", "City of Los Angeles", "DCR", "CEG"],
    },
    "kika_keith": {
        "name": "Kika Keith Case", 
        "description": "Cross-complaint case related to cannabis social equity program",
        "key_parties": ["Kika Keith"],
    },
    "class_action": {
        "name": "Social Equity Class Action",
        "description": "Class action on behalf of social equity applicants against City of LA",
        "key_parties": ["Social Equity Applicants", "City of Los Angeles", "DCR"],
    },
}


# =============================================================================
# Cannabis Social Equity Entities
# =============================================================================

# LA City Agencies and Departments
AGENCIES = [
    "DCR",  # Department of Cannabis Regulation
    "Department of Cannabis Regulation",
    "CEG",  # Cannabis Equity Grants
    "Cannabis Equity Grants",
    "LA City Attorney",
    "City Attorney's Office",
    "City Council",
    "LA City Council",
    "CAO",  # City Administrative Officer
    "City Administrative Officer",
    "Mayor's Office",
    "City Clerk",
    "Planning Department",
    "Building and Safety",
    "LAPD",
    "City Controller",
]

# State/Federal Agencies
STATE_AGENCIES = [
    "GoBiz",
    "Governor's Office of Business and Economic Development",
    "DCC",  # Department of Cannabis Control
    "Department of Cannabis Control",
    "BCC",  # Bureau of Cannabis Control (predecessor)
    "CalCannabis",
    "CDPH",  # CA Dept of Public Health
    "California Department of Tax and Fee Administration",
    "CDTFA",
]

# Cannabis Social Equity Programs
PROGRAMS = [
    "Social Equity Program",
    "LA Social Equity Program",
    "Cannabis Social Equity Program",
    "Priority Processing",
    "Equity Assessment",
    "Technical Assistance Program",
    "Equity Verification",
    "Social Equity Individual Applicant",
    "Social Equity Business",
]

# Application Rounds
APPLICATION_ROUNDS = [
    "Round 1",
    "Round 2", 
    "Round 3",
    "Phase 1",
    "Phase 2",
    "Phase 3",
    "Priority Applicant",
    "Non-Priority Applicant",
]

# License Types
LICENSE_TYPES = [
    "Retail",
    "Delivery",
    "Distribution",
    "Manufacturing",
    "Cultivation",
    "Microbusiness",
    "Testing Laboratory",
    "Type 10",  # Retail
    "Type 9",   # Delivery
    "Type 11",  # Distribution
    "Type 6",   # Manufacturing
    "Type 1",   # Cultivation
    "Type 12",  # Microbusiness
]

# Key Organizations
ORGANIZATIONS = [
    "BLACC",
    "Black and Latino Cannabis Association",
    "Social Equity Owners and Workers Association",
    "SEOWA",
    "United Cannabis Business Association",
    "UCBA",
    "Los Angeles Cannabis Association",
    "Equity First Alliance",
    "Cannabis Regulators of Color Coalition",
]

# Key Legal Terms
LEGAL_TERMS = [
    "social equity applicant",
    "priority applicant",
    "equity verification",
    "eligibility determination",
    "verification denial",
    "enforcement action",
    "compliance",
    "license denial",
    "temporary approval",
    "annual license",
    "conditional use permit",
    "CUP",
    "public convenience or necessity",
    "PCN",
    "sensitive use",
    "buffer zone",
    "undue concentration",
]

# All entities combined for extraction
ALL_ENTITIES = AGENCIES + STATE_AGENCIES + PROGRAMS + ORGANIZATIONS


# =============================================================================
# Document Types and Extensions
# =============================================================================

# Supported file extensions by category
SUPPORTED_EXTENSIONS = {
    "pdf": [".pdf"],
    "video": [".mp4", ".mov", ".avi", ".mkv", ".webm"],
    "audio": [".mp3", ".wav", ".m4a", ".flac", ".ogg"],
    "image": [".jpg", ".jpeg", ".png", ".gif", ".webp", ".tiff", ".bmp"],
    "document": [".docx", ".doc", ".txt", ".rtf"],
    "email": [".eml", ".msg"],
}

# All supported extensions flattened
ALL_SUPPORTED_EXTENSIONS = [ext for exts in SUPPORTED_EXTENSIONS.values() for ext in exts]


# =============================================================================
# Document Type Hints (for auto-detection from filenames)
# =============================================================================

DOCUMENT_TYPE_HINTS = {
    # Legal Filings
    "complaint": ["complaint", "amended complaint"],
    "motion": ["motion", "mtn", "memorandum"],
    "ruling": ["order", "ruling", "judgment", "decision"],
    "deposition": ["deposition", "depo"],
    "declaration": ["declaration", "decl"],
    "affidavit": ["affidavit"],
    "exhibit": ["exhibit", "exh", "ex."],
    
    # Government Reports
    "annual_report": ["annual report", "annual"],
    "audit_report": ["audit", "determination"],
    "budget_report": ["budget", "financial status"],
    "grant_agreement": ["grant agreement", "grant"],
    
    # Agency Communications
    "newsletter": ["newsletter", "bulletin", "news"],
    "cpra_response": ["cpra", "public records"],
    
    # Correspondence
    "email": ["email", "mail", "re:"],
    "letter": ["letter", "correspondence"],
    "memo": ["memo", "memorandum"],
    
    # Meeting Records
    "meeting_minutes": ["minutes", "meeting"],
    "hearing_transcript": ["hearing", "transcript"],
    
    # Evidence
    "photograph": ["photo", "img", "image"],
}


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()


# Global settings instance
settings = get_settings()
