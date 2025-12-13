"""Graph-enhanced RAG chain with knowledge graph integration."""

import logging
import time
from typing import Optional

from ..config import settings
from ..embeddings import Embedder
from ..knowledge_graph import (
    KnowledgeGraphExtractor,
    Neo4jClient,
)
from ..knowledge_graph.prompts import GRAPH_CONTEXT_SUMMARY_PROMPT
from ..models import QueryFilters, RAGResponse, SearchResult
from ..vectordb import QdrantClient
from .rag_chain import RAGChain

logger = logging.getLogger(__name__)


class GraphRAGChain(RAGChain):
    """
    RAG chain enhanced with Knowledge Graph context.
    
    Extends the base RAGChain with:
    1. Detection of relationship questions
    2. Knowledge graph queries for entity context
    3. Combined vector + graph retrieval
    4. Graph-aware answer generation
    """

    def __init__(
        self,
        qdrant_client: Optional[QdrantClient] = None,
        embedder: Optional[Embedder] = None,
        neo4j_client: Optional[Neo4jClient] = None,
        enable_graph: bool = True,
        graph_context_depth: int = 2,
        **kwargs,
    ):
        """
        Initialize Graph-enhanced RAG chain.
        
        Args:
            qdrant_client: Qdrant client for vector search
            embedder: Embedding generator
            neo4j_client: Neo4j client for graph queries
            enable_graph: Whether to use graph enhancement
            graph_context_depth: How many hops to traverse in graph
            **kwargs: Additional arguments for base RAGChain
        """
        super().__init__(
            qdrant_client=qdrant_client,
            embedder=embedder,
            **kwargs,
        )
        
        self.enable_graph = enable_graph
        self.graph_context_depth = graph_context_depth
        
        if enable_graph:
            self.neo4j = neo4j_client or Neo4jClient()
            self.kg_extractor = KnowledgeGraphExtractor()
        else:
            self.neo4j = None
            self.kg_extractor = None

    def query(
        self,
        question: str,
        filters: Optional[QueryFilters] = None,
        provider: str = None,
        include_sources: bool = True,
        system_prompt: str = None,
        use_cache: bool = None,
        use_graph: bool = None,
    ) -> RAGResponse:
        """
        Answer a question using graph-enhanced RAG.
        
        Args:
            question: User's question
            filters: Optional filters for retrieval
            provider: LLM provider
            include_sources: Include source citations
            system_prompt: Custom system prompt
            use_cache: Override cache setting
            use_graph: Override graph enhancement (default: self.enable_graph)
            
        Returns:
            RAGResponse with answer, sources, and graph context
        """
        start_time = time.time()
        provider = provider or self.default_provider
        should_use_graph = use_graph if use_graph is not None else self.enable_graph
        
        # Check if this is a relationship question that benefits from graph
        is_relationship_q = False
        graph_context = None
        
        if should_use_graph and self.neo4j:
            try:
                # Analyze question type
                analysis = self.kg_extractor.is_relationship_question(question)
                is_relationship_q = analysis.get("is_relationship_question", False)
                entities_mentioned = analysis.get("entities_mentioned", [])
                
                if is_relationship_q or entities_mentioned:
                    # Get graph context
                    graph_context = self._get_graph_context(
                        question=question,
                        entities=entities_mentioned,
                        analysis=analysis,
                    )
                    logger.info(f"Graph context retrieved for: {question[:50]}...")
                    
            except Exception as e:
                logger.warning(f"Graph enhancement failed: {e}")
                graph_context = None
        
        # Standard RAG retrieval
        search_results = self.searcher.search(
            query=question,
            filters=filters,
            limit=self.retrieval_limit,
        )
        
        if not search_results and not graph_context:
            return RAGResponse(
                query=question,
                answer="I couldn't find any relevant documents or knowledge graph data to answer this question.",
                sources=[],
                model_used=provider,
                processing_time_seconds=time.time() - start_time,
            )
        
        # Rerank if we have search results
        reranked_results = []
        if search_results:
            reranked_results = self.reranker.rerank(
                query=question,
                results=search_results,
                top_n=self.rerank_top_n,
            )
        
        # Build combined context
        context = self._build_combined_context(
            vector_results=reranked_results,
            graph_context=graph_context,
        )
        
        # Generate answer with graph-aware prompt
        system = system_prompt or self._get_graph_aware_system_prompt(
            has_graph_context=bool(graph_context)
        )
        
        answer, tokens = self._generate_answer(
            question=question,
            context=context,
            system_prompt=system,
            provider=provider,
        )
        
        processing_time = time.time() - start_time
        model_used = f"{provider}/{settings.openai_model if provider == 'openai' else settings.anthropic_model}"
        
        return RAGResponse(
            query=question,
            answer=answer,
            sources=reranked_results if include_sources else [],
            model_used=model_used,
            processing_time_seconds=processing_time,
            total_tokens=tokens,
        )

    def _get_graph_context(
        self,
        question: str,
        entities: list[str],
        analysis: dict,
    ) -> Optional[dict]:
        """
        Get relevant context from knowledge graph.
        
        Args:
            question: User's question
            entities: Entities mentioned in question
            analysis: Question analysis from extractor
            
        Returns:
            Dict with graph context or None
        """
        graph_data = {
            "entities": [],
            "relationships": [],
            "paths": [],
        }
        
        # Search for mentioned entities in graph
        for entity_name in entities[:5]:  # Limit to avoid too many queries
            try:
                # Try exact match first
                entity = self.neo4j.get_entity(entity_name)
                if entity:
                    graph_data["entities"].append(entity)
                    
                    # Get relationships for this entity
                    relationships = self.neo4j.get_relationships(
                        entity_name,
                        direction="both",
                    )
                    graph_data["relationships"].extend(relationships[:10])
                else:
                    # Try search
                    matches = self.neo4j.search_entities(entity_name, limit=3)
                    for match in matches:
                        if match.get("search_score", 0) > 1.0:  # Good match
                            graph_data["entities"].append(match)
                            
            except Exception as e:
                logger.debug(f"Graph query failed for {entity_name}: {e}")
                continue
        
        # If we have two entities, try to find path between them
        if len(entities) >= 2:
            try:
                path = self.neo4j.find_path(
                    from_entity=entities[0],
                    to_entity=entities[1],
                    max_depth=self.graph_context_depth,
                )
                if path:
                    graph_data["paths"].append(path)
            except Exception as e:
                logger.debug(f"Path finding failed: {e}")
        
        # Get neighborhood for primary entity
        if entities and not graph_data["relationships"]:
            try:
                neighborhood = self.neo4j.get_entity_neighborhood(
                    entities[0],
                    depth=self.graph_context_depth,
                    limit=20,
                )
                if neighborhood:
                    graph_data["neighborhood"] = neighborhood
            except Exception as e:
                logger.debug(f"Neighborhood query failed: {e}")
        
        # Return None if no useful data found
        if not any(graph_data.values()):
            return None
            
        return graph_data

    def _build_combined_context(
        self,
        vector_results: list[SearchResult],
        graph_context: Optional[dict],
    ) -> str:
        """Build combined context from vector and graph results."""
        context_parts = []
        
        # Add graph context first (if available)
        if graph_context:
            graph_section = self._format_graph_context(graph_context)
            if graph_section:
                context_parts.append(f"=== KNOWLEDGE GRAPH CONTEXT ===\n{graph_section}")
        
        # Add vector search results
        if vector_results:
            vector_section = self._build_context(vector_results)
            context_parts.append(f"=== DOCUMENT SOURCES ===\n{vector_section}")
        
        return "\n\n".join(context_parts)

    def _format_graph_context(self, graph_data: dict) -> str:
        """Format graph context for inclusion in prompt."""
        parts = []
        
        # Format entities
        if graph_data.get("entities"):
            entity_lines = []
            for entity in graph_data["entities"][:10]:
                labels = entity.get("labels", [])
                name = entity.get("name", "Unknown")
                props = {k: v for k, v in entity.items() 
                        if k not in ["labels", "name", "search_score", "aliases", "source_doc_ids"]}
                
                line = f"- {name} ({', '.join(labels)})"
                if props:
                    prop_str = ", ".join(f"{k}: {v}" for k, v in list(props.items())[:3])
                    line += f" - {prop_str}"
                entity_lines.append(line)
            
            if entity_lines:
                parts.append("Entities:\n" + "\n".join(entity_lines))
        
        # Format relationships
        if graph_data.get("relationships"):
            rel_lines = []
            seen = set()
            for rel in graph_data["relationships"][:15]:
                rel_type = rel.get("type", "RELATED_TO")
                other = rel.get("other_entity", "?")
                direction = rel.get("direction", "related")
                
                # Avoid duplicates
                key = (rel_type, other, direction)
                if key in seen:
                    continue
                seen.add(key)
                
                if direction == "outgoing":
                    rel_lines.append(f"  --[{rel_type}]--> {other}")
                else:
                    rel_lines.append(f"  <--[{rel_type}]-- {other}")
            
            if rel_lines:
                parts.append("Relationships:\n" + "\n".join(rel_lines))
        
        # Format paths
        if graph_data.get("paths"):
            for path in graph_data["paths"][:2]:
                nodes = path.get("nodes", [])
                if nodes:
                    path_str = " -> ".join(n.get("name", "?") for n in nodes)
                    parts.append(f"Connection Path: {path_str}")
        
        # Format neighborhood
        if graph_data.get("neighborhood"):
            nb = graph_data["neighborhood"]
            center = nb.get("center", {}).get("name", "?")
            neighbors = nb.get("neighbors", [])
            if neighbors:
                neighbor_names = [n.get("name", "?") for n in neighbors[:10]]
                parts.append(f"Related to {center}: {', '.join(neighbor_names)}")
        
        return "\n\n".join(parts) if parts else ""

    def _get_graph_aware_system_prompt(self, has_graph_context: bool) -> str:
        """Get system prompt that accounts for graph context."""
        base_prompt = self._get_legal_system_prompt()
        
        if has_graph_context:
            graph_instructions = """

IMPORTANT: You have been provided with KNOWLEDGE GRAPH CONTEXT showing entity relationships.
- Use this to understand connections between people, organizations, and events
- Reference relationship information when relevant to the question
- The graph shows verified relationships extracted from documents
- Combine graph insights with document evidence for complete answers"""
            return base_prompt + graph_instructions
        
        return base_prompt

    def query_graph_only(
        self,
        question: str,
        provider: str = None,
    ) -> RAGResponse:
        """
        Answer using only knowledge graph (no vector search).
        
        Useful for pure relationship queries.
        """
        start_time = time.time()
        provider = provider or self.default_provider
        
        if not self.neo4j:
            return RAGResponse(
                query=question,
                answer="Knowledge graph is not enabled.",
                sources=[],
                model_used=provider,
                processing_time_seconds=time.time() - start_time,
            )
        
        try:
            # Analyze question
            analysis = self.kg_extractor.is_relationship_question(question)
            entities = analysis.get("entities_mentioned", [])
            
            # Try to generate and execute Cypher query
            cypher = analysis.get("suggested_cypher")
            if not cypher:
                cypher = self.kg_extractor.generate_cypher(question)
            
            graph_results = None
            if cypher:
                try:
                    graph_results = self.neo4j.execute_cypher(cypher)
                except Exception as e:
                    logger.warning(f"Cypher execution failed: {e}")
            
            # Fall back to entity neighborhood queries
            if not graph_results and entities:
                graph_context = self._get_graph_context(question, entities, analysis)
            else:
                graph_context = {"cypher_results": graph_results} if graph_results else None
            
            if not graph_context:
                return RAGResponse(
                    query=question,
                    answer="No relevant information found in the knowledge graph.",
                    sources=[],
                    model_used=provider,
                    processing_time_seconds=time.time() - start_time,
                )
            
            # Generate answer from graph context
            context = self._format_graph_context(graph_context)
            if graph_results:
                context = f"Query Results:\n{graph_results}\n\n{context}"
            
            system = self._get_graph_only_system_prompt()
            answer, tokens = self._generate_answer(
                question=question,
                context=context,
                system_prompt=system,
                provider=provider,
            )
            
            return RAGResponse(
                query=question,
                answer=answer,
                sources=[],  # No document sources for graph-only
                model_used=f"{provider}/{settings.openai_model if provider == 'openai' else settings.anthropic_model}",
                processing_time_seconds=time.time() - start_time,
                total_tokens=tokens,
            )
            
        except Exception as e:
            logger.error(f"Graph-only query failed: {e}")
            return RAGResponse(
                query=question,
                answer=f"Error querying knowledge graph: {str(e)}",
                sources=[],
                model_used=provider,
                processing_time_seconds=time.time() - start_time,
            )

    def _get_graph_only_system_prompt(self) -> str:
        """System prompt for graph-only queries."""
        return """You are a legal research assistant with access to a knowledge graph of entities and relationships from cannabis social equity litigation.

Based on the knowledge graph data provided, answer the user's question about relationships, connections, and entity information.

Guidelines:
1. Base your answer ONLY on the graph data provided
2. Clearly state relationships and connections found
3. If the graph doesn't contain the requested information, say so
4. Be precise about entity roles and relationship types
5. Mention if paths or indirect connections were found"""

    def get_entity_info(self, entity_name: str) -> Optional[dict]:
        """
        Get information about a specific entity from the graph.
        
        Args:
            entity_name: Name of entity to look up
            
        Returns:
            Dict with entity info and relationships, or None
        """
        if not self.neo4j:
            return None
            
        entity = self.neo4j.get_entity(entity_name)
        if not entity:
            # Try search
            matches = self.neo4j.search_entities(entity_name, limit=1)
            if matches:
                entity = matches[0]
        
        if not entity:
            return None
        
        # Get relationships
        relationships = self.neo4j.get_relationships(entity.get("name", entity_name))
        
        return {
            "entity": entity,
            "relationships": relationships,
        }

    def find_connection(
        self,
        entity_a: str,
        entity_b: str,
    ) -> Optional[dict]:
        """
        Find connection path between two entities.
        
        Args:
            entity_a: First entity name
            entity_b: Second entity name
            
        Returns:
            Path information or None
        """
        if not self.neo4j:
            return None
            
        return self.neo4j.find_path(entity_a, entity_b, max_depth=4)



