"""FastAPI REST API for the Legal RAG system."""

import logging
from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..auth import get_api_key_dependency
from ..config import settings
from ..models import CaseId, DocumentType, QueryFilters, RAGResponse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Legal RAG API",
    description="Multi-modal RAG system for legal document analysis",
    version="0.1.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# API Key dependency for protected routes
async def require_api_key(api_key: str = Depends(get_api_key_dependency)):
    """Dependency that requires API key authentication."""
    return api_key


# Request/Response models
class QueryRequest(BaseModel):
    """Request model for RAG queries."""
    
    question: str = Field(..., description="Question to ask")
    case_ids: Optional[list[str]] = Field(None, description="Filter by case IDs")
    doc_types: Optional[list[str]] = Field(None, description="Filter by document types")
    provider: Optional[str] = Field(None, description="LLM provider (openai/anthropic)")
    include_sources: bool = Field(True, description="Include source citations")


class SearchRequest(BaseModel):
    """Request model for search."""
    
    query: str = Field(..., description="Search query")
    case_ids: Optional[list[str]] = Field(None, description="Filter by case IDs")
    doc_types: Optional[list[str]] = Field(None, description="Filter by document types")
    limit: int = Field(10, ge=1, le=100, description="Number of results")


class SearchResultResponse(BaseModel):
    """Single search result."""
    
    chunk_id: str
    content: str
    filename: str
    page_number: Optional[int]
    case_id: str
    doc_type: str
    score: float
    rerank_score: Optional[float]


class SearchResponse(BaseModel):
    """Response model for search."""
    
    results: list[SearchResultResponse]
    total: int


class IngestRequest(BaseModel):
    """Request model for document ingestion."""
    
    case_id: str = Field(..., description="Case identifier")
    doc_type: Optional[str] = Field(None, description="Document type")
    case_name: str = Field("", description="Case name")


class IngestResponse(BaseModel):
    """Response model for ingestion."""
    
    success: bool
    filename: str
    chunks_created: int
    doc_id: str


class StatusResponse(BaseModel):
    """System status response."""
    
    qdrant_connected: bool
    collection_exists: bool
    total_chunks: int
    openai_configured: bool
    anthropic_configured: bool
    cohere_configured: bool


# Endpoints
@app.get("/")
async def root():
    """API root."""
    return {
        "name": "Legal RAG API",
        "version": "0.1.0",
        "docs": "/docs",
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    from ..vectordb import QdrantClient
    
    client = QdrantClient()
    qdrant_ok = client.health_check()
    
    return {
        "status": "healthy" if qdrant_ok else "degraded",
        "qdrant": "connected" if qdrant_ok else "disconnected",
    }


@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get system status."""
    from ..vectordb import CollectionManager, QdrantClient
    
    client = QdrantClient()
    qdrant_connected = client.health_check()
    
    collection_exists = False
    total_chunks = 0
    
    if qdrant_connected:
        manager = CollectionManager(client)
        collection_exists = manager.collection_exists()
        if collection_exists:
            stats = manager.get_stats()
            total_chunks = stats.get("total_chunks", 0)
    
    return StatusResponse(
        qdrant_connected=qdrant_connected,
        collection_exists=collection_exists,
        total_chunks=total_chunks,
        openai_configured=bool(settings.openai_api_key),
        anthropic_configured=bool(settings.anthropic_api_key),
        cohere_configured=bool(settings.cohere_api_key),
    )


@app.post("/query", response_model=RAGResponse)
async def query_rag(
    request: QueryRequest,
    api_key: str = Depends(require_api_key),
):
    """
    Query the RAG system.
    
    Returns an answer with source citations.
    
    Requires API key authentication (X-API-Key header or api_key query param).
    """
    from ..retrieval import RAGChain
    
    # Build filters
    filters = None
    if request.case_ids or request.doc_types:
        filters = QueryFilters(
            case_ids=[CaseId(c) for c in request.case_ids] if request.case_ids else None,
            doc_types=[DocumentType(d) for d in request.doc_types] if request.doc_types else None,
        )
    
    try:
        chain = RAGChain()
        response = chain.query(
            question=request.question,
            filters=filters,
            provider=request.provider,
            include_sources=request.include_sources,
        )
        return response
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream")
async def query_stream(
    request: QueryRequest,
    api_key: str = Depends(require_api_key),
):
    """
    Query with streaming response.
    
    Returns answer chunks as they're generated.
    
    Requires API key authentication.
    """
    from ..retrieval import RAGChain
    
    filters = None
    if request.case_ids or request.doc_types:
        filters = QueryFilters(
            case_ids=[CaseId(c) for c in request.case_ids] if request.case_ids else None,
            doc_types=[DocumentType(d) for d in request.doc_types] if request.doc_types else None,
        )
    
    chain = RAGChain()
    
    def generate():
        for chunk in chain.query_stream(
            question=request.question,
            filters=filters,
            provider=request.provider,
        ):
            yield chunk
    
    return StreamingResponse(generate(), media_type="text/plain")


@app.post("/search", response_model=SearchResponse)
async def search_documents(
    request: SearchRequest,
    api_key: str = Depends(require_api_key),
):
    """
    Search documents without generating an answer.
    
    Returns ranked document chunks.
    
    Requires API key authentication.
    """
    from ..retrieval import HybridSearcher
    
    filters = None
    if request.case_ids or request.doc_types:
        filters = QueryFilters(
            case_ids=[CaseId(c) for c in request.case_ids] if request.case_ids else None,
            doc_types=[DocumentType(d) for d in request.doc_types] if request.doc_types else None,
        )
    
    try:
        searcher = HybridSearcher()
        results = searcher.search(
            query=request.query,
            filters=filters,
            limit=request.limit,
        )
        
        response_results = [
            SearchResultResponse(
                chunk_id=r.chunk_id,
                content=r.content,
                filename=r.metadata.filename,
                page_number=r.metadata.page_number,
                case_id=str(r.metadata.case_id),
                doc_type=str(r.metadata.doc_type),
                score=r.score,
                rerank_score=r.rerank_score,
            )
            for r in results
        ]
        
        return SearchResponse(results=response_results, total=len(response_results))
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    case_id: str = Query(..., description="Case identifier"),
    doc_type: Optional[str] = Query(None, description="Document type"),
    case_name: str = Query("", description="Case name"),
    api_key: str = Depends(require_api_key),
):
    """
    Ingest a document into the RAG system.
    
    Supports PDF, images, audio, and video files.
    
    Requires API key authentication.
    """
    from ..chunking import LegalChunker, MetadataExtractor
    from ..embeddings import Embedder
    from ..ingestion import IngestionPipeline
    from ..vectordb import QdrantClient
    
    # Validate case_id
    try:
        case = CaseId(case_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid case_id")
    
    dtype = None
    if doc_type:
        try:
            dtype = DocumentType(doc_type)
        except ValueError:
            pass  # Will auto-detect
    
    # Save uploaded file temporarily
    temp_dir = settings.cache_dir / "uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / file.filename
    
    try:
        # Write file
        content = await file.read()
        temp_path.write_bytes(content)
        
        # Process
        pipeline = IngestionPipeline()
        processed = pipeline.process(
            file_path=temp_path,
            case_id=case,
            doc_type=dtype,
            case_name=case_name,
        )
        
        # Extract metadata
        extractor = MetadataExtractor()
        processed = extractor.extract_all(processed)
        
        # Chunk
        chunker = LegalChunker()
        chunks = chunker.chunk_document(processed)
        
        # Embed
        embedder = Embedder()
        embedded = embedder.embed_chunks(chunks)
        
        # Store
        client = QdrantClient()
        client.create_collection()
        client.insert_chunks(embedded)
        
        return IngestResponse(
            success=True,
            filename=file.filename,
            chunks_created=len(chunks),
            doc_id=processed.metadata.doc_id,
        )
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup temp file
        if temp_path.exists():
            temp_path.unlink()


@app.delete("/documents/{doc_id}")
async def delete_document(
    doc_id: str,
    api_key: str = Depends(require_api_key),
):
    """Delete a document and all its chunks. Requires API key authentication."""
    from ..vectordb import QdrantClient
    
    try:
        client = QdrantClient()
        deleted = client.delete_by_doc_id(doc_id)
        return {"success": True, "chunks_deleted": deleted}
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cases")
async def list_cases():
    """List available cases."""
    return {
        "cases": [
            {"id": "case_1", "name": "Case 1"},
            {"id": "case_2", "name": "Case 2"},
            {"id": "case_3", "name": "Case 3"},
        ]
    }


@app.get("/doc-types")
async def list_doc_types():
    """List available document types."""
    return {
        "doc_types": [dt.value for dt in DocumentType]
    }


# =============================================================================
# Knowledge Graph Endpoints
# =============================================================================


class GraphQueryRequest(BaseModel):
    """Request model for graph-enhanced queries."""
    
    question: str = Field(..., description="Question to ask")
    case_ids: Optional[list[str]] = Field(None, description="Filter by case IDs")
    provider: Optional[str] = Field(None, description="LLM provider")
    graph_only: bool = Field(False, description="Use only knowledge graph (no vector search)")
    include_sources: bool = Field(True, description="Include source citations")


class EntityResponse(BaseModel):
    """Response for entity lookup."""
    
    name: str
    labels: list[str]
    properties: dict
    relationships: list[dict]


class PathResponse(BaseModel):
    """Response for path finding."""
    
    found: bool
    nodes: list[dict]
    relationships: list[dict]


class GraphStatsResponse(BaseModel):
    """Response for graph statistics."""
    
    connected: bool
    total_nodes: int
    total_relationships: int
    nodes_by_type: dict
    relationships_by_type: dict


@app.get("/graph/status", response_model=GraphStatsResponse)
async def graph_status():
    """Get knowledge graph status and statistics."""
    from ..knowledge_graph import Neo4jClient
    
    try:
        client = Neo4jClient()
        connected = client.ping()
        
        if not connected:
            return GraphStatsResponse(
                connected=False,
                total_nodes=0,
                total_relationships=0,
                nodes_by_type={},
                relationships_by_type={},
            )
        
        stats = client.get_stats()
        client.close()
        
        return GraphStatsResponse(
            connected=True,
            total_nodes=stats.get("total_nodes", 0),
            total_relationships=stats.get("total_relationships", 0),
            nodes_by_type=stats.get("nodes_by_type", {}),
            relationships_by_type=stats.get("relationships_by_type", {}),
        )
    except Exception as e:
        logger.error(f"Graph status check failed: {e}")
        return GraphStatsResponse(
            connected=False,
            total_nodes=0,
            total_relationships=0,
            nodes_by_type={},
            relationships_by_type={"error": str(e)},
        )


@app.get("/graph/entity/{entity_name}", response_model=EntityResponse)
async def get_graph_entity(
    entity_name: str,
    api_key: str = Depends(require_api_key),
):
    """
    Get entity information and relationships from knowledge graph.
    
    Requires API key authentication.
    """
    from ..knowledge_graph import Neo4jClient
    
    try:
        client = Neo4jClient()
        
        if not client.ping():
            raise HTTPException(status_code=503, detail="Knowledge graph not connected")
        
        # Get entity
        entity = client.get_entity(entity_name)
        
        if not entity:
            # Try search
            matches = client.search_entities(entity_name, limit=1)
            if matches:
                entity = matches[0]
            else:
                client.close()
                raise HTTPException(status_code=404, detail=f"Entity not found: {entity_name}")
        
        # Get relationships
        relationships = client.get_relationships(entity.get("name", entity_name))
        client.close()
        
        return EntityResponse(
            name=entity.get("name", entity_name),
            labels=entity.get("labels", []),
            properties={k: v for k, v in entity.items() if k not in ["name", "labels"]},
            relationships=relationships,
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Entity lookup failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/search")
async def search_graph_entities(
    q: str = Query(..., description="Search query"),
    limit: int = Query(10, ge=1, le=50, description="Number of results"),
    api_key: str = Depends(require_api_key),
):
    """
    Search for entities in the knowledge graph.
    
    Requires API key authentication.
    """
    from ..knowledge_graph import Neo4jClient
    
    try:
        client = Neo4jClient()
        
        if not client.ping():
            raise HTTPException(status_code=503, detail="Knowledge graph not connected")
        
        results = client.search_entities(q, limit=limit)
        client.close()
        
        return {
            "query": q,
            "results": [
                {
                    "name": r.get("name"),
                    "labels": r.get("labels", []),
                    "score": r.get("search_score", 0),
                }
                for r in results
            ],
            "total": len(results),
        }
        
    except Exception as e:
        logger.error(f"Graph search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/path", response_model=PathResponse)
async def find_graph_path(
    from_entity: str = Query(..., description="Source entity name"),
    to_entity: str = Query(..., description="Target entity name"),
    max_depth: int = Query(4, ge=1, le=10, description="Maximum path length"),
    api_key: str = Depends(require_api_key),
):
    """
    Find connection path between two entities.
    
    Requires API key authentication.
    """
    from ..knowledge_graph import Neo4jClient
    
    try:
        client = Neo4jClient()
        
        if not client.ping():
            raise HTTPException(status_code=503, detail="Knowledge graph not connected")
        
        path = client.find_path(from_entity, to_entity, max_depth=max_depth)
        client.close()
        
        if not path:
            return PathResponse(found=False, nodes=[], relationships=[])
        
        return PathResponse(
            found=True,
            nodes=path.get("nodes", []),
            relationships=path.get("relationships", []),
        )
        
    except Exception as e:
        logger.error(f"Path finding failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/graph/query", response_model=RAGResponse)
async def query_with_graph(
    request: GraphQueryRequest,
    api_key: str = Depends(require_api_key),
):
    """
    Query using knowledge graph context.
    
    Combines vector search with knowledge graph relationships for enhanced answers.
    
    Requires API key authentication.
    """
    from ..retrieval import GraphRAGChain
    
    # Build filters
    filters = None
    if request.case_ids:
        filters = QueryFilters(
            case_ids=[CaseId(c) for c in request.case_ids],
        )
    
    try:
        chain = GraphRAGChain(enable_graph=True)
        
        if request.graph_only:
            response = chain.query_graph_only(
                question=request.question,
                provider=request.provider,
            )
        else:
            response = chain.query(
                question=request.question,
                filters=filters,
                provider=request.provider,
                include_sources=request.include_sources,
                use_graph=True,
            )
        
        return response
        
    except Exception as e:
        logger.error(f"Graph query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/neighborhood/{entity_name}")
async def get_entity_neighborhood(
    entity_name: str,
    depth: int = Query(1, ge=1, le=3, description="Traversal depth"),
    limit: int = Query(50, ge=1, le=100, description="Max connected nodes"),
    api_key: str = Depends(require_api_key),
):
    """
    Get entity and its neighborhood (connected nodes).
    
    Requires API key authentication.
    """
    from ..knowledge_graph import Neo4jClient
    
    try:
        client = Neo4jClient()
        
        if not client.ping():
            raise HTTPException(status_code=503, detail="Knowledge graph not connected")
        
        neighborhood = client.get_entity_neighborhood(entity_name, depth=depth, limit=limit)
        client.close()
        
        if not neighborhood:
            raise HTTPException(status_code=404, detail=f"Entity not found: {entity_name}")
        
        return neighborhood
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Neighborhood query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

