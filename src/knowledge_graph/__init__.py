"""Knowledge Graph module for entity-relationship extraction and storage."""

from .client import Neo4jClient
from .extractor import KnowledgeGraphExtractor, BatchExtractor
from .resolver import EntityResolver
from .schema import (
    Agency,
    ApplicationRound,
    Case,
    Document,
    EntityBase,
    EntityType,
    ExtractionResult,
    LegalClaim,
    LicenseType,
    Location,
    Organization,
    Person,
    Program,
    Relationship,
    RelationshipType,
)

__all__ = [
    # Client
    "Neo4jClient",
    # Extractor
    "KnowledgeGraphExtractor",
    "BatchExtractor",
    # Resolver
    "EntityResolver",
    # Entity types
    "EntityBase",
    "EntityType",
    "Person",
    "Organization",
    "Agency",
    "Program",
    "Case",
    "Document",
    "LicenseType",
    "Location",
    "ApplicationRound",
    "LegalClaim",
    # Relationships
    "Relationship",
    "RelationshipType",
    "ExtractionResult",
]

