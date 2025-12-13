"""Neo4j client wrapper for Knowledge Graph operations."""

import logging
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Generator, Optional

from neo4j import GraphDatabase, Driver, Session
from neo4j.exceptions import ServiceUnavailable, AuthError

from ..config import settings
from .schema import (
    EntityBase,
    EntityType,
    Relationship,
    RelationshipType,
    ExtractionResult,
    create_entity,
)

logger = logging.getLogger(__name__)


class Neo4jClient:
    """
    Client for interacting with Neo4j knowledge graph.
    
    Handles:
    - Connection management
    - Entity CRUD operations
    - Relationship management
    - Graph queries
    """

    def __init__(
        self,
        uri: str = None,
        user: str = None,
        password: str = None,
        database: str = None,
    ):
        """
        Initialize Neo4j client.
        
        Args:
            uri: Neo4j Bolt URI (default from settings)
            user: Neo4j username (default from settings)
            password: Neo4j password (default from settings)
            database: Neo4j database name (default from settings)
        """
        self.uri = uri or settings.neo4j_uri
        self.user = user or settings.neo4j_user
        self.password = password or settings.neo4j_password
        self.database = database or settings.neo4j_database
        self._driver: Optional[Driver] = None

    def _get_driver(self) -> Driver:
        """Get or create Neo4j driver."""
        if self._driver is None:
            try:
                self._driver = GraphDatabase.driver(
                    self.uri,
                    auth=(self.user, self.password),
                )
                # Verify connectivity
                self._driver.verify_connectivity()
                logger.info(f"Connected to Neo4j at {self.uri}")
            except (ServiceUnavailable, AuthError) as e:
                logger.error(f"Failed to connect to Neo4j: {e}")
                raise
        return self._driver

    @contextmanager
    def _session(self) -> Generator[Session, None, None]:
        """Context manager for Neo4j sessions."""
        driver = self._get_driver()
        session = driver.session(database=self.database)
        try:
            yield session
        finally:
            session.close()

    def close(self):
        """Close the Neo4j driver."""
        if self._driver:
            self._driver.close()
            self._driver = None
            logger.info("Neo4j connection closed")

    def ping(self) -> bool:
        """Test connection to Neo4j."""
        try:
            driver = self._get_driver()
            driver.verify_connectivity()
            return True
        except Exception as e:
            logger.error(f"Neo4j ping failed: {e}")
            return False

    # =========================================================================
    # Schema Management
    # =========================================================================

    def setup_schema(self) -> None:
        """Create indexes and constraints for optimal performance."""
        with self._session() as session:
            # Create uniqueness constraints for entity names
            constraints = [
                "CREATE CONSTRAINT person_name IF NOT EXISTS FOR (n:Person) REQUIRE n.name IS UNIQUE",
                "CREATE CONSTRAINT org_name IF NOT EXISTS FOR (n:Organization) REQUIRE n.name IS UNIQUE",
                "CREATE CONSTRAINT agency_name IF NOT EXISTS FOR (n:Agency) REQUIRE n.name IS UNIQUE",
                "CREATE CONSTRAINT program_name IF NOT EXISTS FOR (n:Program) REQUIRE n.name IS UNIQUE",
                "CREATE CONSTRAINT case_name IF NOT EXISTS FOR (n:Case) REQUIRE n.name IS UNIQUE",
                "CREATE CONSTRAINT document_doc_id IF NOT EXISTS FOR (n:Document) REQUIRE n.doc_id IS UNIQUE",
                "CREATE CONSTRAINT license_name IF NOT EXISTS FOR (n:LicenseType) REQUIRE n.name IS UNIQUE",
                "CREATE CONSTRAINT location_name IF NOT EXISTS FOR (n:Location) REQUIRE n.name IS UNIQUE",
                "CREATE CONSTRAINT round_name IF NOT EXISTS FOR (n:ApplicationRound) REQUIRE n.name IS UNIQUE",
                "CREATE CONSTRAINT claim_name IF NOT EXISTS FOR (n:LegalClaim) REQUIRE n.name IS UNIQUE",
            ]
            
            # Create indexes for common query patterns
            indexes = [
                "CREATE INDEX person_role IF NOT EXISTS FOR (n:Person) ON (n.role)",
                "CREATE INDEX agency_level IF NOT EXISTS FOR (n:Agency) ON (n.level)",
                "CREATE INDEX agency_abbrev IF NOT EXISTS FOR (n:Agency) ON (n.abbreviation)",
                "CREATE INDEX case_status IF NOT EXISTS FOR (n:Case) ON (n.status)",
                "CREATE INDEX case_number IF NOT EXISTS FOR (n:Case) ON (n.case_number)",
                "CREATE INDEX document_case IF NOT EXISTS FOR (n:Document) ON (n.case_id)",
                # Full-text search index for entity names
                "CREATE FULLTEXT INDEX entity_names IF NOT EXISTS FOR (n:Person|Organization|Agency|Program|Case) ON EACH [n.name, n.aliases]",
            ]

            for constraint in constraints:
                try:
                    session.run(constraint)
                except Exception as e:
                    logger.debug(f"Constraint may already exist: {e}")

            for index in indexes:
                try:
                    session.run(index)
                except Exception as e:
                    logger.debug(f"Index may already exist: {e}")

            logger.info("Neo4j schema setup complete")

    def clear_graph(self) -> int:
        """
        Delete all nodes and relationships. Use with caution!
        
        Returns:
            Number of nodes deleted
        """
        with self._session() as session:
            result = session.run("MATCH (n) DETACH DELETE n RETURN count(n) as count")
            count = result.single()["count"]
            logger.warning(f"Cleared graph: {count} nodes deleted")
            return count

    # =========================================================================
    # Entity Operations
    # =========================================================================

    def create_or_update_entity(self, entity: EntityBase) -> str:
        """
        Create or update an entity node.
        
        Args:
            entity: Entity to create/update
            
        Returns:
            Node ID of created/updated entity
        """
        label = entity.entity_type.value
        properties = entity.to_neo4j_properties()
        properties["updated_at"] = datetime.utcnow().isoformat()

        with self._session() as session:
            # MERGE on name to avoid duplicates
            query = f"""
            MERGE (n:{label} {{name: $name}})
            ON CREATE SET n += $props, n.created_at = datetime()
            ON MATCH SET n += $props
            RETURN elementId(n) as id
            """
            result = session.run(
                query,
                name=entity.name,
                props=properties,
            )
            node_id = result.single()["id"]
            logger.debug(f"Created/updated {label}: {entity.name}")
            return node_id

    def get_entity(
        self,
        name: str,
        entity_type: Optional[EntityType] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Get an entity by name.
        
        Args:
            name: Entity name
            entity_type: Optional type filter
            
        Returns:
            Entity properties dict or None
        """
        with self._session() as session:
            if entity_type:
                query = f"""
                MATCH (n:{entity_type.value} {{name: $name}})
                RETURN n, labels(n) as labels
                """
            else:
                query = """
                MATCH (n {name: $name})
                RETURN n, labels(n) as labels
                """
            result = session.run(query, name=name)
            record = result.single()
            if record:
                node_props = dict(record["n"])
                node_props["labels"] = record["labels"]
                return node_props
            return None

    def find_entities(
        self,
        entity_type: Optional[EntityType] = None,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """
        Find entities matching criteria.
        
        Args:
            entity_type: Filter by entity type
            filters: Property filters
            limit: Maximum results
            
        Returns:
            List of entity property dicts
        """
        with self._session() as session:
            label = f":{entity_type.value}" if entity_type else ""
            where_clause = ""
            params = {"limit": limit}

            if filters:
                conditions = []
                for key, value in filters.items():
                    param_name = f"filter_{key}"
                    conditions.append(f"n.{key} = ${param_name}")
                    params[param_name] = value
                if conditions:
                    where_clause = "WHERE " + " AND ".join(conditions)

            query = f"""
            MATCH (n{label})
            {where_clause}
            RETURN n, labels(n) as labels
            LIMIT $limit
            """
            result = session.run(query, **params)
            entities = []
            for record in result:
                props = dict(record["n"])
                props["labels"] = record["labels"]
                entities.append(props)
            return entities

    def search_entities(self, search_term: str, limit: int = 20) -> list[dict[str, Any]]:
        """
        Full-text search for entities by name.
        
        Args:
            search_term: Search query
            limit: Maximum results
            
        Returns:
            List of matching entities with scores
        """
        with self._session() as session:
            query = """
            CALL db.index.fulltext.queryNodes("entity_names", $search_term)
            YIELD node, score
            RETURN node, labels(node) as labels, score
            ORDER BY score DESC
            LIMIT $limit
            """
            result = session.run(query, search_term=search_term, limit=limit)
            entities = []
            for record in result:
                props = dict(record["node"])
                props["labels"] = record["labels"]
                props["search_score"] = record["score"]
                entities.append(props)
            return entities

    def delete_entity(self, name: str, entity_type: Optional[EntityType] = None) -> bool:
        """
        Delete an entity and its relationships.
        
        Args:
            name: Entity name
            entity_type: Optional type filter
            
        Returns:
            True if deleted, False if not found
        """
        with self._session() as session:
            if entity_type:
                query = f"""
                MATCH (n:{entity_type.value} {{name: $name}})
                DETACH DELETE n
                RETURN count(n) as deleted
                """
            else:
                query = """
                MATCH (n {name: $name})
                DETACH DELETE n
                RETURN count(n) as deleted
                """
            result = session.run(query, name=name)
            deleted = result.single()["deleted"]
            return deleted > 0

    # =========================================================================
    # Relationship Operations
    # =========================================================================

    def create_relationship(self, relationship: Relationship) -> bool:
        """
        Create a relationship between two entities.
        
        Args:
            relationship: Relationship to create
            
        Returns:
            True if created successfully
        """
        from_label = relationship.from_type.value
        to_label = relationship.to_type.value
        rel_type = relationship.relationship_type.value
        properties = relationship.to_neo4j_properties()

        with self._session() as session:
            query = f"""
            MATCH (a:{from_label} {{name: $from_name}})
            MATCH (b:{to_label} {{name: $to_name}})
            MERGE (a)-[r:{rel_type}]->(b)
            SET r += $props
            RETURN type(r) as rel_type
            """
            result = session.run(
                query,
                from_name=relationship.from_entity,
                to_name=relationship.to_entity,
                props=properties,
            )
            record = result.single()
            if record:
                logger.debug(
                    f"Created relationship: {relationship.from_entity} "
                    f"-[{rel_type}]-> {relationship.to_entity}"
                )
                return True
            logger.warning(
                f"Could not create relationship - entities not found: "
                f"{relationship.from_entity} or {relationship.to_entity}"
            )
            return False

    def get_relationships(
        self,
        entity_name: str,
        direction: str = "both",
        relationship_type: Optional[RelationshipType] = None,
    ) -> list[dict[str, Any]]:
        """
        Get relationships for an entity.
        
        Args:
            entity_name: Entity name
            direction: 'outgoing', 'incoming', or 'both'
            relationship_type: Optional filter by type
            
        Returns:
            List of relationship dicts with connected entities
        """
        with self._session() as session:
            rel_filter = f":{relationship_type.value}" if relationship_type else ""

            if direction == "outgoing":
                pattern = f"(n)-[r{rel_filter}]->(m)"
            elif direction == "incoming":
                pattern = f"(n)<-[r{rel_filter}]-(m)"
            else:
                pattern = f"(n)-[r{rel_filter}]-(m)"

            query = f"""
            MATCH {pattern}
            WHERE n.name = $name
            RETURN type(r) as rel_type, properties(r) as rel_props,
                   m.name as other_name, labels(m) as other_labels,
                   CASE WHEN startNode(r) = n THEN 'outgoing' ELSE 'incoming' END as direction
            """
            result = session.run(query, name=entity_name)
            relationships = []
            for record in result:
                relationships.append({
                    "type": record["rel_type"],
                    "properties": dict(record["rel_props"]) if record["rel_props"] else {},
                    "other_entity": record["other_name"],
                    "other_labels": record["other_labels"],
                    "direction": record["direction"],
                })
            return relationships

    # =========================================================================
    # Graph Queries
    # =========================================================================

    def find_path(
        self,
        from_entity: str,
        to_entity: str,
        max_depth: int = 4,
    ) -> list[dict[str, Any]]:
        """
        Find shortest path between two entities.
        
        Args:
            from_entity: Source entity name
            to_entity: Target entity name
            max_depth: Maximum path length
            
        Returns:
            List of nodes and relationships in path
        """
        with self._session() as session:
            query = f"""
            MATCH path = shortestPath(
                (a {{name: $from_name}})-[*1..{max_depth}]-(b {{name: $to_name}})
            )
            RETURN [node in nodes(path) | {{name: node.name, labels: labels(node)}}] as nodes,
                   [rel in relationships(path) | {{type: type(rel), props: properties(rel)}}] as relationships
            """
            result = session.run(query, from_name=from_entity, to_name=to_entity)
            record = result.single()
            if record:
                return {
                    "nodes": record["nodes"],
                    "relationships": record["relationships"],
                }
            return None

    def get_entity_neighborhood(
        self,
        entity_name: str,
        depth: int = 1,
        limit: int = 50,
    ) -> dict[str, Any]:
        """
        Get entity and its neighborhood (connected nodes).
        
        Args:
            entity_name: Central entity name
            depth: How many hops to traverse
            limit: Maximum connected nodes
            
        Returns:
            Dict with center node and connected nodes/relationships
        """
        with self._session() as session:
            query = f"""
            MATCH (center {{name: $name}})
            OPTIONAL MATCH path = (center)-[*1..{depth}]-(connected)
            WITH center, collect(DISTINCT connected)[0..{limit}] as connected_nodes,
                 collect(DISTINCT relationships(path)) as all_rels
            RETURN center,
                   labels(center) as center_labels,
                   [n in connected_nodes | {{name: n.name, labels: labels(n), props: properties(n)}}] as neighbors,
                   reduce(acc = [], rels in all_rels | acc + [r in rels | {{type: type(r), from: startNode(r).name, to: endNode(r).name}}]) as relationships
            """
            result = session.run(query, name=entity_name)
            record = result.single()
            if record:
                return {
                    "center": {
                        "name": record["center"]["name"],
                        "labels": record["center_labels"],
                        "properties": dict(record["center"]),
                    },
                    "neighbors": record["neighbors"],
                    "relationships": list({
                        (r["type"], r["from"], r["to"]) 
                        for r in record["relationships"] if r
                    }),
                }
            return None

    def execute_cypher(
        self,
        query: str,
        params: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """
        Execute arbitrary Cypher query.
        
        Args:
            query: Cypher query string
            params: Query parameters
            
        Returns:
            List of result records as dicts
        """
        with self._session() as session:
            result = session.run(query, **(params or {}))
            return [dict(record) for record in result]

    # =========================================================================
    # Batch Operations
    # =========================================================================

    def store_extraction_result(self, result: ExtractionResult) -> dict[str, int]:
        """
        Store entities and relationships from an extraction result.
        
        Args:
            result: ExtractionResult containing entities and relationships
            
        Returns:
            Dict with counts of created entities and relationships
        """
        entities_created = 0
        relationships_created = 0

        # Create entities first
        for entity in result.entities:
            # Add source document tracking
            if result.source_doc_id and result.source_doc_id not in entity.source_doc_ids:
                entity.source_doc_ids.append(result.source_doc_id)
            self.create_or_update_entity(entity)
            entities_created += 1

        # Then create relationships
        for relationship in result.relationships:
            if result.source_doc_id:
                relationship.source_doc_id = result.source_doc_id
            if self.create_relationship(relationship):
                relationships_created += 1

        logger.info(
            f"Stored extraction: {entities_created} entities, "
            f"{relationships_created} relationships"
        )
        return {
            "entities_created": entities_created,
            "relationships_created": relationships_created,
        }

    def link_chunk_to_entities(
        self,
        chunk_id: str,
        doc_id: str,
        entity_names: list[str],
    ) -> int:
        """
        Create MENTIONED_IN relationships from entities to a document.
        
        Args:
            chunk_id: Chunk identifier
            doc_id: Document identifier
            entity_names: Names of entities mentioned in the chunk
            
        Returns:
            Number of relationships created
        """
        created = 0
        with self._session() as session:
            for entity_name in entity_names:
                query = """
                MATCH (e {name: $entity_name})
                MERGE (d:Document {doc_id: $doc_id})
                MERGE (e)-[r:MENTIONED_IN]->(d)
                SET r.chunk_ids = CASE 
                    WHEN r.chunk_ids IS NULL THEN [$chunk_id]
                    WHEN NOT $chunk_id IN r.chunk_ids THEN r.chunk_ids + $chunk_id
                    ELSE r.chunk_ids
                END
                RETURN count(r) as count
                """
                result = session.run(
                    query,
                    entity_name=entity_name,
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                )
                if result.single()["count"] > 0:
                    created += 1
        return created

    # =========================================================================
    # Statistics
    # =========================================================================

    def get_stats(self) -> dict[str, Any]:
        """
        Get graph statistics.
        
        Returns:
            Dict with node/relationship counts by type
        """
        with self._session() as session:
            # Node counts by label
            node_query = """
            MATCH (n)
            RETURN labels(n)[0] as label, count(n) as count
            ORDER BY count DESC
            """
            node_result = session.run(node_query)
            node_counts = {record["label"]: record["count"] for record in node_result}

            # Relationship counts by type
            rel_query = """
            MATCH ()-[r]->()
            RETURN type(r) as type, count(r) as count
            ORDER BY count DESC
            """
            rel_result = session.run(rel_query)
            rel_counts = {record["type"]: record["count"] for record in rel_result}

            # Total counts
            total_query = """
            MATCH (n)
            OPTIONAL MATCH ()-[r]->()
            RETURN count(DISTINCT n) as total_nodes, count(DISTINCT r) as total_relationships
            """
            total_result = session.run(total_query)
            totals = total_result.single()

            return {
                "total_nodes": totals["total_nodes"],
                "total_relationships": totals["total_relationships"],
                "nodes_by_type": node_counts,
                "relationships_by_type": rel_counts,
            }



