"""Schema definitions for Knowledge Graph entities and relationships."""

from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# =============================================================================
# Enums
# =============================================================================


class EntityType(str, Enum):
    """Types of entities in the knowledge graph."""

    PERSON = "Person"
    ORGANIZATION = "Organization"
    AGENCY = "Agency"
    PROGRAM = "Program"
    CASE = "Case"
    DOCUMENT = "Document"
    LICENSE_TYPE = "LicenseType"
    LOCATION = "Location"
    APPLICATION_ROUND = "ApplicationRound"
    LEGAL_CLAIM = "LegalClaim"


class RelationshipType(str, Enum):
    """Types of relationships between entities."""

    # Legal actions
    FILED_AGAINST = "FILED_AGAINST"
    FILED_BY = "FILED_BY"
    REPRESENTS = "REPRESENTS"
    ALLEGES = "ALLEGES"
    RULED_ON = "RULED_ON"
    RELATED_TO = "RELATED_TO"

    # Employment/affiliation
    WORKS_FOR = "WORKS_FOR"
    MEMBER_OF = "MEMBER_OF"
    LEADS = "LEADS"

    # Program relationships
    MANAGES = "MANAGES"
    APPLIED_TO = "APPLIED_TO"
    PARTICIPATED_IN = "PARTICIPATED_IN"
    LICENSED_BY = "LICENSED_BY"

    # Document relationships
    MENTIONED_IN = "MENTIONED_IN"
    AUTHORED = "AUTHORED"
    FILED_IN = "FILED_IN"
    REFERENCES = "REFERENCES"

    # Location relationships
    LOCATED_IN = "LOCATED_IN"
    OPERATES_IN = "OPERATES_IN"

    # General
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    PRECEDED_BY = "PRECEDED_BY"
    SUCCEEDED_BY = "SUCCEEDED_BY"


class PersonRole(str, Enum):
    """Roles a person can have in the legal context."""

    PLAINTIFF = "plaintiff"
    DEFENDANT = "defendant"
    WITNESS = "witness"
    ATTORNEY = "attorney"
    JUDGE = "judge"
    OFFICIAL = "official"
    APPLICANT = "applicant"
    EXPERT = "expert"
    OTHER = "other"


class AgencyLevel(str, Enum):
    """Government level for agencies."""

    CITY = "city"
    COUNTY = "county"
    STATE = "state"
    FEDERAL = "federal"


class CaseStatus(str, Enum):
    """Status of a legal case."""

    ACTIVE = "active"
    PENDING = "pending"
    SETTLED = "settled"
    DISMISSED = "dismissed"
    CLOSED = "closed"


# =============================================================================
# Base Entity Model
# =============================================================================


class EntityBase(BaseModel):
    """Base model for all knowledge graph entities."""

    id: Optional[str] = Field(default=None, description="Unique identifier in Neo4j")
    name: str = Field(..., description="Primary name of the entity")
    aliases: list[str] = Field(default_factory=list, description="Alternative names/spellings")
    entity_type: EntityType = Field(..., description="Type of entity")
    properties: dict[str, Any] = Field(default_factory=dict, description="Additional properties")
    source_doc_ids: list[str] = Field(
        default_factory=list, description="Document IDs where this entity was found"
    )
    confidence: float = Field(default=1.0, description="Extraction confidence score")
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    def to_neo4j_properties(self) -> dict[str, Any]:
        """Convert to Neo4j-compatible properties dict."""
        props = {
            "name": self.name,
            "aliases": self.aliases,
            "source_doc_ids": self.source_doc_ids,
            "confidence": self.confidence,
        }
        props.update(self.properties)
        if self.created_at:
            props["created_at"] = self.created_at.isoformat()
        if self.updated_at:
            props["updated_at"] = self.updated_at.isoformat()
        return {k: v for k, v in props.items() if v is not None}


# =============================================================================
# Entity Types
# =============================================================================


class Person(EntityBase):
    """A person entity (plaintiff, defendant, witness, attorney, official)."""

    entity_type: EntityType = EntityType.PERSON
    role: Optional[PersonRole] = Field(default=None, description="Role in legal context")
    title: Optional[str] = Field(default=None, description="Professional title")
    organization: Optional[str] = Field(default=None, description="Affiliated organization")

    def to_neo4j_properties(self) -> dict[str, Any]:
        props = super().to_neo4j_properties()
        if self.role:
            props["role"] = self.role.value
        if self.title:
            props["title"] = self.title
        if self.organization:
            props["organization"] = self.organization
        return props


class Organization(EntityBase):
    """An organization entity (company, advocacy group, association)."""

    entity_type: EntityType = EntityType.ORGANIZATION
    org_type: Optional[str] = Field(default=None, description="Type: advocacy, business, nonprofit")
    founded_date: Optional[date] = None

    def to_neo4j_properties(self) -> dict[str, Any]:
        props = super().to_neo4j_properties()
        if self.org_type:
            props["org_type"] = self.org_type
        if self.founded_date:
            props["founded_date"] = self.founded_date.isoformat()
        return props


class Agency(EntityBase):
    """A government agency entity."""

    entity_type: EntityType = EntityType.AGENCY
    abbreviation: Optional[str] = Field(default=None, description="Agency abbreviation (DCR, DCC)")
    level: AgencyLevel = Field(default=AgencyLevel.CITY, description="Government level")
    parent_agency: Optional[str] = Field(default=None, description="Parent agency name")

    def to_neo4j_properties(self) -> dict[str, Any]:
        props = super().to_neo4j_properties()
        if self.abbreviation:
            props["abbreviation"] = self.abbreviation
        props["level"] = self.level.value
        if self.parent_agency:
            props["parent_agency"] = self.parent_agency
        return props


class Program(EntityBase):
    """A government program entity (Social Equity Program, etc.)."""

    entity_type: EntityType = EntityType.PROGRAM
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    status: Optional[str] = Field(default=None, description="active, suspended, ended")
    administering_agency: Optional[str] = None

    def to_neo4j_properties(self) -> dict[str, Any]:
        props = super().to_neo4j_properties()
        if self.start_date:
            props["start_date"] = self.start_date.isoformat()
        if self.end_date:
            props["end_date"] = self.end_date.isoformat()
        if self.status:
            props["status"] = self.status
        if self.administering_agency:
            props["administering_agency"] = self.administering_agency
        return props


class Case(EntityBase):
    """A legal case entity."""

    entity_type: EntityType = EntityType.CASE
    case_number: Optional[str] = Field(default=None, description="Official case number")
    court: Optional[str] = Field(default=None, description="Court name")
    filed_date: Optional[date] = None
    status: CaseStatus = Field(default=CaseStatus.ACTIVE)
    case_type: Optional[str] = Field(default=None, description="civil, criminal, administrative")

    def to_neo4j_properties(self) -> dict[str, Any]:
        props = super().to_neo4j_properties()
        if self.case_number:
            props["case_number"] = self.case_number
        if self.court:
            props["court"] = self.court
        if self.filed_date:
            props["filed_date"] = self.filed_date.isoformat()
        props["status"] = self.status.value
        if self.case_type:
            props["case_type"] = self.case_type
        return props


class Document(EntityBase):
    """A document entity (for tracking document provenance in graph)."""

    entity_type: EntityType = EntityType.DOCUMENT
    doc_id: str = Field(..., description="Internal document ID")
    filename: str = Field(..., description="Original filename")
    doc_type: Optional[str] = Field(default=None, description="Document type")
    case_id: Optional[str] = Field(default=None, description="Associated case ID")
    filed_date: Optional[date] = None

    def to_neo4j_properties(self) -> dict[str, Any]:
        props = super().to_neo4j_properties()
        props["doc_id"] = self.doc_id
        props["filename"] = self.filename
        if self.doc_type:
            props["doc_type"] = self.doc_type
        if self.case_id:
            props["case_id"] = self.case_id
        if self.filed_date:
            props["filed_date"] = self.filed_date.isoformat()
        return props


class LicenseType(EntityBase):
    """A cannabis license type entity."""

    entity_type: EntityType = EntityType.LICENSE_TYPE
    type_code: Optional[str] = Field(default=None, description="License type code (Type 10)")
    category: Optional[str] = Field(default=None, description="retail, delivery, cultivation, etc.")

    def to_neo4j_properties(self) -> dict[str, Any]:
        props = super().to_neo4j_properties()
        if self.type_code:
            props["type_code"] = self.type_code
        if self.category:
            props["category"] = self.category
        return props


class Location(EntityBase):
    """A location entity."""

    entity_type: EntityType = EntityType.LOCATION
    location_type: Optional[str] = Field(default=None, description="city, state, address, district")
    address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None

    def to_neo4j_properties(self) -> dict[str, Any]:
        props = super().to_neo4j_properties()
        if self.location_type:
            props["location_type"] = self.location_type
        if self.address:
            props["address"] = self.address
        if self.city:
            props["city"] = self.city
        if self.state:
            props["state"] = self.state
        return props


class ApplicationRound(EntityBase):
    """An application round entity (Round 1, 2, 3)."""

    entity_type: EntityType = EntityType.APPLICATION_ROUND
    round_number: Optional[int] = None
    open_date: Optional[date] = None
    close_date: Optional[date] = None
    total_applicants: Optional[int] = None

    def to_neo4j_properties(self) -> dict[str, Any]:
        props = super().to_neo4j_properties()
        if self.round_number:
            props["round_number"] = self.round_number
        if self.open_date:
            props["open_date"] = self.open_date.isoformat()
        if self.close_date:
            props["close_date"] = self.close_date.isoformat()
        if self.total_applicants:
            props["total_applicants"] = self.total_applicants
        return props


class LegalClaim(EntityBase):
    """A legal claim entity (due process, equal protection, etc.)."""

    entity_type: EntityType = EntityType.LEGAL_CLAIM
    claim_type: str = Field(..., description="Type of legal claim")
    description: Optional[str] = None
    statute: Optional[str] = Field(default=None, description="Relevant statute or law")

    def to_neo4j_properties(self) -> dict[str, Any]:
        props = super().to_neo4j_properties()
        props["claim_type"] = self.claim_type
        if self.description:
            props["description"] = self.description
        if self.statute:
            props["statute"] = self.statute
        return props


# =============================================================================
# Relationship Model
# =============================================================================


class Relationship(BaseModel):
    """A relationship between two entities."""

    from_entity: str = Field(..., description="Name of source entity")
    from_type: EntityType = Field(..., description="Type of source entity")
    to_entity: str = Field(..., description="Name of target entity")
    to_type: EntityType = Field(..., description="Type of target entity")
    relationship_type: RelationshipType = Field(..., description="Type of relationship")
    properties: dict[str, Any] = Field(default_factory=dict, description="Relationship properties")
    confidence: float = Field(default=1.0, description="Extraction confidence")
    source_doc_id: Optional[str] = Field(default=None, description="Document where found")
    context: Optional[str] = Field(default=None, description="Text context for the relationship")

    def to_neo4j_properties(self) -> dict[str, Any]:
        """Convert to Neo4j-compatible properties dict."""
        props = {
            "confidence": self.confidence,
        }
        if self.source_doc_id:
            props["source_doc_id"] = self.source_doc_id
        if self.context:
            props["context"] = self.context[:500]  # Limit context length
        props.update(self.properties)
        return {k: v for k, v in props.items() if v is not None}


# =============================================================================
# Extraction Result Model
# =============================================================================


class ExtractionResult(BaseModel):
    """Result of entity/relationship extraction from a document chunk."""

    entities: list[EntityBase] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    source_chunk_id: Optional[str] = None
    source_doc_id: Optional[str] = None


# =============================================================================
# Factory Functions
# =============================================================================


def create_entity(entity_type: EntityType, **kwargs) -> EntityBase:
    """Factory function to create entity of correct type."""
    entity_classes = {
        EntityType.PERSON: Person,
        EntityType.ORGANIZATION: Organization,
        EntityType.AGENCY: Agency,
        EntityType.PROGRAM: Program,
        EntityType.CASE: Case,
        EntityType.DOCUMENT: Document,
        EntityType.LICENSE_TYPE: LicenseType,
        EntityType.LOCATION: Location,
        EntityType.APPLICATION_ROUND: ApplicationRound,
        EntityType.LEGAL_CLAIM: LegalClaim,
    }
    entity_class = entity_classes.get(entity_type, EntityBase)
    return entity_class(**kwargs)



