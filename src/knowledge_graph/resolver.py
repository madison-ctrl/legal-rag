"""Entity resolution for deduplicating and linking entities across documents."""

import json
import logging
from typing import Optional

from ..config import settings, AGENCIES, STATE_AGENCIES, PROGRAMS, ORGANIZATIONS
from ..embeddings import Embedder
from .schema import EntityBase, EntityType, ExtractionResult, Relationship

logger = logging.getLogger(__name__)


# =============================================================================
# Known Entity Aliases
# =============================================================================

# Mapping from alias to canonical name
ENTITY_ALIASES = {
    # City Agencies
    "dcr": "Department of Cannabis Regulation",
    "department of cannabis regulation": "Department of Cannabis Regulation",
    "la dcr": "Department of Cannabis Regulation",
    "ceg": "Cannabis Equity Grants",
    "cannabis equity grants": "Cannabis Equity Grants",
    "city attorney": "LA City Attorney",
    "la city attorney": "LA City Attorney",
    "city attorney's office": "LA City Attorney",
    "city council": "LA City Council",
    "la city council": "LA City Council",
    "cao": "City Administrative Officer",
    "city administrative officer": "City Administrative Officer",
    
    # State Agencies
    "dcc": "Department of Cannabis Control",
    "department of cannabis control": "Department of Cannabis Control",
    "bcc": "Bureau of Cannabis Control",
    "bureau of cannabis control": "Bureau of Cannabis Control",
    "gobiz": "Governor's Office of Business and Economic Development",
    
    # Programs
    "social equity program": "LA Social Equity Program",
    "la social equity program": "LA Social Equity Program",
    "cannabis social equity program": "LA Social Equity Program",
    "sep": "LA Social Equity Program",
    "priority processing": "Priority Processing Program",
    
    # Organizations
    "blacc": "Black and Latino Cannabis Association",
    "black and latino cannabis association": "Black and Latino Cannabis Association",
    "seowa": "Social Equity Owners and Workers Association",
    "social equity owners and workers association": "Social Equity Owners and Workers Association",
    "ucba": "United Cannabis Business Association",
    
    # Locations
    "la": "Los Angeles",
    "los angeles": "Los Angeles",
    "city of la": "City of Los Angeles",
    "city of los angeles": "City of Los Angeles",
    "california": "California",
    "ca": "California",
}

# Entity type hints based on known entities
KNOWN_ENTITY_TYPES = {
    "Department of Cannabis Regulation": EntityType.AGENCY,
    "Cannabis Equity Grants": EntityType.AGENCY,
    "LA City Attorney": EntityType.AGENCY,
    "LA City Council": EntityType.AGENCY,
    "City Administrative Officer": EntityType.AGENCY,
    "Department of Cannabis Control": EntityType.AGENCY,
    "Bureau of Cannabis Control": EntityType.AGENCY,
    "Governor's Office of Business and Economic Development": EntityType.AGENCY,
    "LA Social Equity Program": EntityType.PROGRAM,
    "Priority Processing Program": EntityType.PROGRAM,
    "Black and Latino Cannabis Association": EntityType.ORGANIZATION,
    "Social Equity Owners and Workers Association": EntityType.ORGANIZATION,
    "United Cannabis Business Association": EntityType.ORGANIZATION,
    "Los Angeles": EntityType.LOCATION,
    "City of Los Angeles": EntityType.AGENCY,  # In legal context, this is a government entity
    "California": EntityType.LOCATION,
}


class EntityResolver:
    """
    Resolve and deduplicate entities using multiple strategies:
    
    1. Exact match on canonical name
    2. Alias matching from known mappings
    3. Embedding similarity for fuzzy matching
    4. LLM confirmation for ambiguous cases
    """

    def __init__(
        self,
        embedder: Embedder = None,
        similarity_threshold: float = 0.92,
        use_llm_confirmation: bool = False,
    ):
        """
        Initialize resolver.
        
        Args:
            embedder: Embedder for computing similarity (optional)
            similarity_threshold: Threshold for embedding-based matching
            use_llm_confirmation: Whether to use LLM for ambiguous cases
        """
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.use_llm_confirmation = use_llm_confirmation
        
        # Build reverse alias map
        self.alias_to_canonical = {k.lower(): v for k, v in ENTITY_ALIASES.items()}
        
        # Cache for resolved entities
        self._resolution_cache: dict[str, str] = {}
        
        # Cache for entity embeddings
        self._embedding_cache: dict[str, list[float]] = {}

    def resolve_entity_name(self, name: str) -> str:
        """
        Resolve an entity name to its canonical form.
        
        Args:
            name: Entity name to resolve
            
        Returns:
            Canonical name
        """
        if not name:
            return name
            
        # Check cache first
        cache_key = name.lower().strip()
        if cache_key in self._resolution_cache:
            return self._resolution_cache[cache_key]
        
        # Step 1: Check exact alias match
        canonical = self.alias_to_canonical.get(cache_key)
        if canonical:
            self._resolution_cache[cache_key] = canonical
            return canonical
        
        # Step 2: Check if it's already canonical
        if name in KNOWN_ENTITY_TYPES:
            self._resolution_cache[cache_key] = name
            return name
        
        # Step 3: Fuzzy matching on known entities (without embeddings)
        # Check for substring matches
        for alias, canonical in self.alias_to_canonical.items():
            if alias in cache_key or cache_key in alias:
                # Strong substring match
                if len(alias) > 3 and len(cache_key) > 3:
                    self._resolution_cache[cache_key] = canonical
                    return canonical
        
        # No match found, return original (properly cased)
        self._resolution_cache[cache_key] = name
        return name

    def resolve_entity(self, entity: EntityBase) -> EntityBase:
        """
        Resolve an entity, updating its name to canonical form.
        
        Args:
            entity: Entity to resolve
            
        Returns:
            Entity with resolved name and updated aliases
        """
        original_name = entity.name
        canonical_name = self.resolve_entity_name(original_name)
        
        if canonical_name != original_name:
            # Add original name to aliases if not already there
            if original_name.lower() not in [a.lower() for a in entity.aliases]:
                entity.aliases.append(original_name)
            entity.name = canonical_name
            logger.debug(f"Resolved entity: {original_name} -> {canonical_name}")
        
        # Also resolve any known aliases
        for alias in list(entity.aliases):
            resolved_alias = self.resolve_entity_name(alias)
            if resolved_alias == canonical_name:
                # Remove redundant alias
                entity.aliases = [a for a in entity.aliases if a.lower() != alias.lower()]
        
        # Update entity type if we have a known type
        if canonical_name in KNOWN_ENTITY_TYPES:
            known_type = KNOWN_ENTITY_TYPES[canonical_name]
            if entity.entity_type != known_type:
                logger.debug(
                    f"Correcting entity type for {canonical_name}: "
                    f"{entity.entity_type} -> {known_type}"
                )
                entity.entity_type = known_type
        
        return entity

    def resolve_relationship(self, relationship: Relationship) -> Relationship:
        """
        Resolve entity names in a relationship.
        
        Args:
            relationship: Relationship to resolve
            
        Returns:
            Relationship with resolved entity names
        """
        relationship.from_entity = self.resolve_entity_name(relationship.from_entity)
        relationship.to_entity = self.resolve_entity_name(relationship.to_entity)
        
        # Update entity types if known
        if relationship.from_entity in KNOWN_ENTITY_TYPES:
            relationship.from_type = KNOWN_ENTITY_TYPES[relationship.from_entity]
        if relationship.to_entity in KNOWN_ENTITY_TYPES:
            relationship.to_type = KNOWN_ENTITY_TYPES[relationship.to_entity]
        
        return relationship

    def resolve_extraction_result(self, result: ExtractionResult) -> ExtractionResult:
        """
        Resolve all entities and relationships in an extraction result.
        
        Args:
            result: ExtractionResult to resolve
            
        Returns:
            Resolved ExtractionResult
        """
        # Resolve entities
        resolved_entities = []
        entity_name_map = {}  # Track name changes for relationship updates
        
        for entity in result.entities:
            original_name = entity.name
            resolved = self.resolve_entity(entity)
            resolved_entities.append(resolved)
            if resolved.name != original_name:
                entity_name_map[original_name] = resolved.name
        
        # Resolve relationships
        resolved_relationships = []
        for rel in result.relationships:
            # Update entity names if they were resolved
            if rel.from_entity in entity_name_map:
                rel.from_entity = entity_name_map[rel.from_entity]
            if rel.to_entity in entity_name_map:
                rel.to_entity = entity_name_map[rel.to_entity]
            
            resolved = self.resolve_relationship(rel)
            resolved_relationships.append(resolved)
        
        # Deduplicate entities by canonical name
        unique_entities = {}
        for entity in resolved_entities:
            key = (entity.name.lower(), entity.entity_type)
            if key in unique_entities:
                # Merge aliases
                existing = unique_entities[key]
                for alias in entity.aliases:
                    if alias.lower() not in [a.lower() for a in existing.aliases]:
                        existing.aliases.append(alias)
                # Keep higher confidence
                existing.confidence = max(existing.confidence, entity.confidence)
            else:
                unique_entities[key] = entity
        
        return ExtractionResult(
            entities=list(unique_entities.values()),
            relationships=resolved_relationships,
            source_chunk_id=result.source_chunk_id,
            source_doc_id=result.source_doc_id,
        )

    def find_similar_entities(
        self,
        entity_name: str,
        candidates: list[str],
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """
        Find similar entities using embedding similarity.
        
        Args:
            entity_name: Entity to match
            candidates: List of candidate entity names
            top_k: Number of top matches to return
            
        Returns:
            List of (candidate_name, similarity_score) tuples
        """
        if not self.embedder or not candidates:
            return []
        
        try:
            # Get embedding for query entity
            if entity_name not in self._embedding_cache:
                self._embedding_cache[entity_name] = self.embedder.embed_text(entity_name)
            query_embedding = self._embedding_cache[entity_name]
            
            # Get embeddings for candidates
            candidate_embeddings = []
            for candidate in candidates:
                if candidate not in self._embedding_cache:
                    self._embedding_cache[candidate] = self.embedder.embed_text(candidate)
                candidate_embeddings.append(self._embedding_cache[candidate])
            
            # Compute similarities
            import numpy as np
            query_vec = np.array(query_embedding)
            similarities = []
            for i, cand_vec in enumerate(candidate_embeddings):
                cand_vec = np.array(cand_vec)
                sim = np.dot(query_vec, cand_vec) / (
                    np.linalg.norm(query_vec) * np.linalg.norm(cand_vec)
                )
                similarities.append((candidates[i], float(sim)))
            
            # Sort by similarity and filter by threshold
            similarities.sort(key=lambda x: x[1], reverse=True)
            return [
                (name, score) for name, score in similarities[:top_k]
                if score >= self.similarity_threshold
            ]
            
        except Exception as e:
            logger.error(f"Similarity computation failed: {e}")
            return []

    def merge_extraction_results(
        self,
        results: list[ExtractionResult],
    ) -> ExtractionResult:
        """
        Merge multiple extraction results, deduplicating entities.
        
        Args:
            results: List of ExtractionResults to merge
            
        Returns:
            Merged ExtractionResult
        """
        all_entities = {}
        all_relationships = []
        source_doc_ids = set()
        
        for result in results:
            # Resolve first
            resolved = self.resolve_extraction_result(result)
            
            if resolved.source_doc_id:
                source_doc_ids.add(resolved.source_doc_id)
            
            # Merge entities
            for entity in resolved.entities:
                key = (entity.name.lower(), entity.entity_type)
                if key in all_entities:
                    existing = all_entities[key]
                    # Merge aliases
                    for alias in entity.aliases:
                        if alias.lower() not in [a.lower() for a in existing.aliases]:
                            existing.aliases.append(alias)
                    # Merge source doc IDs
                    for doc_id in entity.source_doc_ids:
                        if doc_id not in existing.source_doc_ids:
                            existing.source_doc_ids.append(doc_id)
                    # Keep higher confidence
                    existing.confidence = max(existing.confidence, entity.confidence)
                else:
                    all_entities[key] = entity
            
            # Add relationships (will be deduplicated by Neo4j MERGE)
            all_relationships.extend(resolved.relationships)
        
        return ExtractionResult(
            entities=list(all_entities.values()),
            relationships=all_relationships,
            source_doc_id=list(source_doc_ids)[0] if len(source_doc_ids) == 1 else None,
        )

    def add_alias(self, alias: str, canonical: str) -> None:
        """
        Add a new alias mapping.
        
        Args:
            alias: The alias to add
            canonical: The canonical name it maps to
        """
        self.alias_to_canonical[alias.lower()] = canonical
        logger.info(f"Added alias: {alias} -> {canonical}")

    def get_canonical_name(self, name: str) -> Optional[str]:
        """
        Get canonical name for an alias, if it exists.
        
        Args:
            name: Name to look up
            
        Returns:
            Canonical name or None
        """
        return self.alias_to_canonical.get(name.lower())



