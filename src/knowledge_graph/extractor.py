"""LLM-powered entity and relationship extraction for Knowledge Graph."""

import json
import logging
from typing import Optional

from anthropic import Anthropic
from openai import OpenAI

from ..config import settings
from ..models import ProcessedChunk, ProcessedDocument
from .prompts import (
    ENTITY_RELATIONSHIP_EXTRACTION_PROMPT,
    RELATIONSHIP_QUESTION_PROMPT,
    CYPHER_GENERATION_PROMPT,
)
from .schema import (
    EntityBase,
    EntityType,
    ExtractionResult,
    Person,
    Organization,
    Agency,
    Program,
    Case,
    LicenseType,
    LegalClaim,
    Location,
    ApplicationRound,
    Relationship,
    RelationshipType,
    PersonRole,
    AgencyLevel,
)

logger = logging.getLogger(__name__)


class KnowledgeGraphExtractor:
    """
    Extract entities and relationships from text using LLMs.
    
    Uses GPT-4o or Claude for structured extraction with JSON output.
    """

    def __init__(
        self,
        provider: str = None,
        model: str = None,
    ):
        """
        Initialize extractor.
        
        Args:
            provider: 'openai' or 'anthropic' (default from settings)
            model: Model name (default from settings)
        """
        self.provider = provider or settings.default_llm_provider
        self.model = model or (
            settings.openai_model if self.provider == "openai" 
            else settings.anthropic_model
        )
        self._openai_client = None
        self._anthropic_client = None

    def _get_openai_client(self) -> OpenAI:
        """Get or create OpenAI client."""
        if self._openai_client is None:
            self._openai_client = OpenAI(api_key=settings.openai_api_key)
        return self._openai_client

    def _get_anthropic_client(self) -> Anthropic:
        """Get or create Anthropic client."""
        if self._anthropic_client is None:
            self._anthropic_client = Anthropic(api_key=settings.anthropic_api_key)
        return self._anthropic_client

    def _call_llm(self, prompt: str, max_tokens: int = 4096) -> str:
        """
        Call LLM with prompt and return response.
        
        Args:
            prompt: The prompt to send
            max_tokens: Maximum response tokens
            
        Returns:
            LLM response text
        """
        try:
            if self.provider == "openai":
                client = self._get_openai_client()
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a precise legal document analyst. Always respond with valid JSON only."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=max_tokens,
                    temperature=0.1,  # Low temperature for consistent extraction
                    response_format={"type": "json_object"},
                )
                return response.choices[0].message.content
            else:
                client = self._get_anthropic_client()
                response = client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    system="You are a precise legal document analyst. Always respond with valid JSON only, no markdown formatting.",
                )
                return response.content[0].text
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise

    def extract_from_chunk(
        self,
        chunk: ProcessedChunk,
        case_id: str = None,
    ) -> ExtractionResult:
        """
        Extract entities and relationships from a document chunk.
        
        Args:
            chunk: ProcessedChunk to analyze
            case_id: Case identifier for context
            
        Returns:
            ExtractionResult with entities and relationships
        """
        # Build prompt with context
        prompt = ENTITY_RELATIONSHIP_EXTRACTION_PROMPT.format(
            case_id=case_id or chunk.metadata.case_id or "unknown",
            doc_type=chunk.metadata.doc_type or "unknown",
            filename=chunk.metadata.filename or "unknown",
            chunk_text=chunk.content[:8000],  # Limit text length
        )

        try:
            response_text = self._call_llm(prompt)
            result = self._parse_extraction_response(response_text)
            result.source_chunk_id = chunk.chunk_id
            result.source_doc_id = chunk.metadata.parent_doc_id
            
            logger.info(
                f"Extracted {len(result.entities)} entities, "
                f"{len(result.relationships)} relationships from chunk"
            )
            return result
            
        except Exception as e:
            logger.error(f"Extraction failed for chunk {chunk.chunk_id}: {e}")
            return ExtractionResult(
                source_chunk_id=chunk.chunk_id,
                source_doc_id=chunk.metadata.parent_doc_id,
            )

    def extract_from_text(
        self,
        text: str,
        case_id: str = "unknown",
        doc_type: str = "unknown",
        filename: str = "unknown",
        doc_id: str = None,
    ) -> ExtractionResult:
        """
        Extract entities and relationships from raw text.
        
        Args:
            text: Text to analyze
            case_id: Case identifier
            doc_type: Document type
            filename: Source filename
            doc_id: Document ID for provenance
            
        Returns:
            ExtractionResult with entities and relationships
        """
        prompt = ENTITY_RELATIONSHIP_EXTRACTION_PROMPT.format(
            case_id=case_id,
            doc_type=doc_type,
            filename=filename,
            chunk_text=text[:8000],
        )

        try:
            response_text = self._call_llm(prompt)
            result = self._parse_extraction_response(response_text)
            result.source_doc_id = doc_id
            return result
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return ExtractionResult(source_doc_id=doc_id)

    def _parse_extraction_response(self, response_text: str) -> ExtractionResult:
        """
        Parse LLM response into structured ExtractionResult.
        
        Args:
            response_text: JSON response from LLM
            
        Returns:
            ExtractionResult with parsed entities and relationships
        """
        try:
            # Clean up response if needed
            response_text = response_text.strip()
            if response_text.startswith("```"):
                # Remove markdown code blocks
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
            
            data = json.loads(response_text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}")
            logger.debug(f"Response was: {response_text[:500]}")
            return ExtractionResult()

        entities = []
        relationships = []

        # Parse entities
        for entity_data in data.get("entities", []):
            try:
                entity = self._create_entity(entity_data)
                if entity:
                    entities.append(entity)
            except Exception as e:
                logger.warning(f"Failed to parse entity: {e}")

        # Parse relationships
        for rel_data in data.get("relationships", []):
            try:
                relationship = self._create_relationship(rel_data)
                if relationship:
                    relationships.append(relationship)
            except Exception as e:
                logger.warning(f"Failed to parse relationship: {e}")

        return ExtractionResult(entities=entities, relationships=relationships)

    def _create_entity(self, data: dict) -> Optional[EntityBase]:
        """Create typed entity from dict data."""
        entity_type_str = data.get("type", "").upper()
        name = data.get("name", "").strip()
        
        if not name:
            return None

        # Map string type to EntityType enum
        type_mapping = {
            "PERSON": EntityType.PERSON,
            "ORGANIZATION": EntityType.ORGANIZATION,
            "AGENCY": EntityType.AGENCY,
            "PROGRAM": EntityType.PROGRAM,
            "CASE": EntityType.CASE,
            "LICENSETYPE": EntityType.LICENSE_TYPE,
            "LICENSE_TYPE": EntityType.LICENSE_TYPE,
            "LEGALCLAIM": EntityType.LEGAL_CLAIM,
            "LEGAL_CLAIM": EntityType.LEGAL_CLAIM,
            "LOCATION": EntityType.LOCATION,
            "APPLICATIONROUND": EntityType.APPLICATION_ROUND,
            "APPLICATION_ROUND": EntityType.APPLICATION_ROUND,
        }
        
        entity_type = type_mapping.get(entity_type_str)
        if not entity_type:
            logger.warning(f"Unknown entity type: {entity_type_str}")
            return None

        aliases = data.get("aliases", [])
        if isinstance(aliases, str):
            aliases = [aliases]

        # Create specific entity type
        if entity_type == EntityType.PERSON:
            role_str = data.get("role", "").lower()
            role = None
            for r in PersonRole:
                if r.value == role_str:
                    role = r
                    break
            
            return Person(
                name=name,
                aliases=aliases,
                role=role,
                title=data.get("title"),
                organization=data.get("organization"),
                confidence=data.get("confidence", 1.0),
            )
        
        elif entity_type == EntityType.AGENCY:
            level_str = data.get("level", "city").lower()
            level = AgencyLevel.CITY
            for l in AgencyLevel:
                if l.value == level_str:
                    level = l
                    break
            
            return Agency(
                name=name,
                aliases=aliases,
                abbreviation=data.get("abbreviation"),
                level=level,
                confidence=data.get("confidence", 1.0),
            )
        
        elif entity_type == EntityType.ORGANIZATION:
            return Organization(
                name=name,
                aliases=aliases,
                org_type=data.get("org_type"),
                confidence=data.get("confidence", 1.0),
            )
        
        elif entity_type == EntityType.PROGRAM:
            return Program(
                name=name,
                aliases=aliases,
                status=data.get("status"),
                administering_agency=data.get("administering_agency"),
                confidence=data.get("confidence", 1.0),
            )
        
        elif entity_type == EntityType.CASE:
            return Case(
                name=name,
                aliases=aliases,
                case_number=data.get("case_number"),
                court=data.get("court"),
                case_type=data.get("case_type"),
                confidence=data.get("confidence", 1.0),
            )
        
        elif entity_type == EntityType.LICENSE_TYPE:
            return LicenseType(
                name=name,
                aliases=aliases,
                type_code=data.get("type_code"),
                category=data.get("category"),
                confidence=data.get("confidence", 1.0),
            )
        
        elif entity_type == EntityType.LEGAL_CLAIM:
            return LegalClaim(
                name=name,
                aliases=aliases,
                claim_type=data.get("claim_type", name),
                description=data.get("description"),
                statute=data.get("statute"),
                confidence=data.get("confidence", 1.0),
            )
        
        elif entity_type == EntityType.LOCATION:
            return Location(
                name=name,
                aliases=aliases,
                location_type=data.get("location_type"),
                city=data.get("city"),
                state=data.get("state"),
                confidence=data.get("confidence", 1.0),
            )
        
        elif entity_type == EntityType.APPLICATION_ROUND:
            return ApplicationRound(
                name=name,
                aliases=aliases,
                round_number=data.get("round_number"),
                confidence=data.get("confidence", 1.0),
            )
        
        return None

    def _create_relationship(self, data: dict) -> Optional[Relationship]:
        """Create relationship from dict data."""
        from_entity = data.get("from_entity", "").strip()
        to_entity = data.get("to_entity", "").strip()
        rel_type_str = data.get("type", "").upper()
        
        if not from_entity or not to_entity:
            return None

        # Map relationship type
        try:
            rel_type = RelationshipType(rel_type_str)
        except ValueError:
            logger.warning(f"Unknown relationship type: {rel_type_str}")
            rel_type = RelationshipType.RELATED_TO

        # Map entity types
        from_type_str = data.get("from_type", "Person").upper()
        to_type_str = data.get("to_type", "Person").upper()
        
        type_mapping = {
            "PERSON": EntityType.PERSON,
            "ORGANIZATION": EntityType.ORGANIZATION,
            "AGENCY": EntityType.AGENCY,
            "PROGRAM": EntityType.PROGRAM,
            "CASE": EntityType.CASE,
            "DOCUMENT": EntityType.DOCUMENT,
            "LICENSETYPE": EntityType.LICENSE_TYPE,
            "LICENSE_TYPE": EntityType.LICENSE_TYPE,
            "LEGALCLAIM": EntityType.LEGAL_CLAIM,
            "LEGAL_CLAIM": EntityType.LEGAL_CLAIM,
            "LOCATION": EntityType.LOCATION,
            "APPLICATIONROUND": EntityType.APPLICATION_ROUND,
            "APPLICATION_ROUND": EntityType.APPLICATION_ROUND,
        }
        
        from_type = type_mapping.get(from_type_str, EntityType.PERSON)
        to_type = type_mapping.get(to_type_str, EntityType.PERSON)

        return Relationship(
            from_entity=from_entity,
            from_type=from_type,
            to_entity=to_entity,
            to_type=to_type,
            relationship_type=rel_type,
            properties=data.get("properties", {}),
            context=data.get("context"),
            confidence=data.get("confidence", 1.0),
        )

    def is_relationship_question(self, question: str) -> dict:
        """
        Determine if a question is best answered via knowledge graph.
        
        Args:
            question: User's question
            
        Returns:
            Dict with is_relationship_question, entities_mentioned, etc.
        """
        prompt = RELATIONSHIP_QUESTION_PROMPT.format(question=question)
        
        try:
            response = self._call_llm(prompt, max_tokens=500)
            return json.loads(response)
        except Exception as e:
            logger.error(f"Failed to analyze question: {e}")
            return {
                "is_relationship_question": False,
                "entities_mentioned": [],
                "likely_relationship_types": [],
                "suggested_cypher": None,
            }

    def generate_cypher(self, question: str) -> Optional[str]:
        """
        Generate Cypher query to answer a relationship question.
        
        Args:
            question: User's question
            
        Returns:
            Cypher query string or None
        """
        prompt = CYPHER_GENERATION_PROMPT.format(question=question)
        
        try:
            response = self._call_llm(prompt, max_tokens=500)
            # Clean up response
            cypher = response.strip()
            if cypher.startswith("```"):
                cypher = cypher.split("```")[1]
                if cypher.startswith("cypher"):
                    cypher = cypher[6:]
            return cypher.strip()
        except Exception as e:
            logger.error(f"Failed to generate Cypher: {e}")
            return None


class BatchExtractor:
    """
    Batch extraction for processing multiple chunks efficiently.
    """

    def __init__(self, extractor: KnowledgeGraphExtractor = None):
        """Initialize with optional extractor instance."""
        self.extractor = extractor or KnowledgeGraphExtractor()

    def extract_from_document(
        self,
        document: ProcessedDocument,
        chunks: list[ProcessedChunk],
    ) -> list[ExtractionResult]:
        """
        Extract entities and relationships from all chunks of a document.
        
        Args:
            document: Source document
            chunks: List of chunks from the document
            
        Returns:
            List of ExtractionResults, one per chunk
        """
        results = []
        case_id = document.metadata.case_id
        
        logger.info(f"Extracting from {len(chunks)} chunks of {document.metadata.filename}")
        
        for i, chunk in enumerate(chunks):
            logger.debug(f"Processing chunk {i+1}/{len(chunks)}")
            result = self.extractor.extract_from_chunk(chunk, case_id=case_id)
            results.append(result)
        
        total_entities = sum(len(r.entities) for r in results)
        total_rels = sum(len(r.relationships) for r in results)
        logger.info(
            f"Extraction complete: {total_entities} entities, "
            f"{total_rels} relationships from {document.metadata.filename}"
        )
        
        return results



