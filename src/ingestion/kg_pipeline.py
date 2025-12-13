"""Knowledge Graph-enhanced ingestion pipeline."""

import logging
from pathlib import Path
from typing import Optional

from ..chunking import LegalChunker, SemanticChunker
from ..config import settings
from ..embeddings import Embedder
from ..knowledge_graph import (
    KnowledgeGraphExtractor,
    EntityResolver,
    Neo4jClient,
    ExtractionResult,
)
from ..models import CaseId, DocumentType, ProcessedChunk, ProcessedDocument
from ..vectordb import QdrantClient
from .pipeline import IngestionPipeline

logger = logging.getLogger(__name__)


class KGIngestionPipeline:
    """
    Ingestion pipeline with integrated Knowledge Graph extraction.
    
    Processes documents through:
    1. Document processing (text extraction)
    2. Chunking (semantic/legal)
    3. Embedding and vector storage (Qdrant)
    4. Entity/relationship extraction (LLM-powered)
    5. Knowledge graph storage (Neo4j)
    """

    def __init__(
        self,
        enable_kg: bool = True,
        kg_provider: str = None,
        chunk_size: int = None,
        use_legal_chunker: bool = True,
    ):
        """
        Initialize the KG-enhanced pipeline.
        
        Args:
            enable_kg: Whether to extract and store knowledge graph
            kg_provider: LLM provider for KG extraction ('openai' or 'anthropic')
            chunk_size: Chunk size in tokens
            use_legal_chunker: Whether to use legal-aware chunker
        """
        # Core pipeline
        self.pipeline = IngestionPipeline()
        
        # Chunking
        chunk_size = chunk_size or settings.chunk_size
        if use_legal_chunker:
            self.chunker = LegalChunker(
                chunk_size=chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
        else:
            self.chunker = SemanticChunker(
                chunk_size=chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
        
        # Embeddings and vector storage
        self.embedder = Embedder()
        self.qdrant = QdrantClient()
        
        # Knowledge Graph components
        self.enable_kg = enable_kg
        if enable_kg:
            self.kg_extractor = KnowledgeGraphExtractor(provider=kg_provider)
            self.resolver = EntityResolver()
            self.neo4j = Neo4jClient()
        else:
            self.kg_extractor = None
            self.resolver = None
            self.neo4j = None

    def ingest(
        self,
        file_path: Path | str,
        case_id: CaseId,
        doc_type: Optional[DocumentType] = None,
        case_name: str = "",
        extract_kg: bool = None,
        **metadata_overrides,
    ) -> dict:
        """
        Ingest a document with full processing including KG extraction.
        
        Args:
            file_path: Path to document
            case_id: Case identifier
            doc_type: Document type (auto-detected if not provided)
            case_name: Case name
            extract_kg: Override for KG extraction (uses self.enable_kg if None)
            **metadata_overrides: Additional metadata
            
        Returns:
            Dict with processing results and statistics
        """
        file_path = Path(file_path)
        extract_kg = extract_kg if extract_kg is not None else self.enable_kg
        
        logger.info(f"Ingesting document: {file_path.name}")
        
        result = {
            "file": str(file_path),
            "case_id": case_id,
            "chunks_created": 0,
            "entities_extracted": 0,
            "relationships_extracted": 0,
            "success": False,
        }
        
        try:
            # Step 1: Process document
            document = self.pipeline.process(
                file_path=file_path,
                case_id=case_id,
                doc_type=doc_type,
                case_name=case_name,
                **metadata_overrides,
            )
            result["doc_id"] = document.metadata.doc_id
            logger.info(f"Document processed: {document.metadata.doc_id}")
            
            # Step 2: Chunk document
            chunks = self.chunker.chunk_document(document)
            result["chunks_created"] = len(chunks)
            logger.info(f"Created {len(chunks)} chunks")
            
            # Step 3: Generate embeddings and store in Qdrant
            self._store_chunks_in_qdrant(chunks)
            logger.info(f"Stored {len(chunks)} chunks in Qdrant")
            
            # Step 4: Extract and store knowledge graph (if enabled)
            if extract_kg and self.kg_extractor:
                kg_stats = self._extract_and_store_kg(document, chunks)
                result["entities_extracted"] = kg_stats["entities"]
                result["relationships_extracted"] = kg_stats["relationships"]
                logger.info(
                    f"KG extraction: {kg_stats['entities']} entities, "
                    f"{kg_stats['relationships']} relationships"
                )
            
            result["success"] = True
            
        except Exception as e:
            logger.error(f"Ingestion failed for {file_path}: {e}")
            result["error"] = str(e)
            raise
        
        return result

    def _store_chunks_in_qdrant(self, chunks: list[ProcessedChunk]) -> None:
        """Embed and store chunks in Qdrant."""
        if not chunks:
            return
        
        # Generate embeddings
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)
        
        # Store in Qdrant
        self.qdrant.upsert_chunks(chunks, embeddings)

    def _extract_and_store_kg(
        self,
        document: ProcessedDocument,
        chunks: list[ProcessedChunk],
    ) -> dict:
        """
        Extract entities/relationships from chunks and store in Neo4j.
        
        Returns:
            Stats dict with entity and relationship counts
        """
        all_results: list[ExtractionResult] = []
        
        # Extract from each chunk
        for chunk in chunks:
            try:
                extraction = self.kg_extractor.extract_from_chunk(
                    chunk,
                    case_id=document.metadata.case_id,
                )
                if extraction.entities or extraction.relationships:
                    all_results.append(extraction)
            except Exception as e:
                logger.warning(f"KG extraction failed for chunk {chunk.chunk_id}: {e}")
                continue
        
        if not all_results:
            return {"entities": 0, "relationships": 0}
        
        # Merge and resolve all extractions
        merged = self.resolver.merge_extraction_results(all_results)
        
        # Store in Neo4j
        stats = self.neo4j.store_extraction_result(merged)
        
        # Link entities to document chunks
        for chunk in chunks:
            entity_names = [
                e.name for e in merged.entities
                if chunk.chunk_id in (e.source_doc_ids or [])
            ]
            if entity_names:
                self.neo4j.link_chunk_to_entities(
                    chunk_id=chunk.chunk_id,
                    doc_id=document.metadata.doc_id,
                    entity_names=entity_names,
                )
        
        return {
            "entities": stats["entities_created"],
            "relationships": stats["relationships_created"],
        }

    def ingest_directory(
        self,
        directory: Path | str,
        case_id: CaseId,
        case_name: str = "",
        recursive: bool = True,
        skip_errors: bool = True,
        extract_kg: bool = None,
    ) -> dict:
        """
        Ingest all documents in a directory.
        
        Args:
            directory: Directory path
            case_id: Case identifier
            case_name: Case name
            recursive: Process subdirectories
            skip_errors: Continue on individual file errors
            extract_kg: Override for KG extraction
            
        Returns:
            Summary dict with statistics
        """
        directory = Path(directory)
        extract_kg = extract_kg if extract_kg is not None else self.enable_kg
        
        # Get supported files
        files = []
        for ext in self.pipeline.get_supported_extensions():
            if recursive:
                files.extend(directory.rglob(f"*{ext}"))
            else:
                files.extend(directory.glob(f"*{ext}"))
        
        logger.info(f"Found {len(files)} documents to ingest")
        
        summary = {
            "total_files": len(files),
            "successful": 0,
            "failed": 0,
            "total_chunks": 0,
            "total_entities": 0,
            "total_relationships": 0,
            "errors": [],
        }
        
        for file_path in files:
            try:
                result = self.ingest(
                    file_path=file_path,
                    case_id=case_id,
                    case_name=case_name,
                    extract_kg=extract_kg,
                )
                if result["success"]:
                    summary["successful"] += 1
                    summary["total_chunks"] += result["chunks_created"]
                    summary["total_entities"] += result["entities_extracted"]
                    summary["total_relationships"] += result["relationships_extracted"]
                else:
                    summary["failed"] += 1
                    summary["errors"].append({
                        "file": str(file_path),
                        "error": result.get("error", "Unknown error"),
                    })
            except Exception as e:
                summary["failed"] += 1
                summary["errors"].append({
                    "file": str(file_path),
                    "error": str(e),
                })
                if not skip_errors:
                    raise
        
        logger.info(
            f"Ingestion complete: {summary['successful']}/{summary['total_files']} files, "
            f"{summary['total_chunks']} chunks, {summary['total_entities']} entities"
        )
        
        return summary

    def setup_databases(self) -> None:
        """Initialize database schemas (Qdrant collection, Neo4j indexes)."""
        # Ensure Qdrant collection exists
        self.qdrant.create_collection()
        logger.info("Qdrant collection ready")
        
        # Setup Neo4j schema if KG enabled
        if self.enable_kg and self.neo4j:
            self.neo4j.setup_schema()
            logger.info("Neo4j schema ready")

    def get_stats(self) -> dict:
        """Get statistics from both databases."""
        stats = {
            "qdrant": {},
            "neo4j": {},
        }
        
        try:
            stats["qdrant"] = self.qdrant.get_collection_info()
        except Exception as e:
            stats["qdrant"]["error"] = str(e)
        
        if self.enable_kg and self.neo4j:
            try:
                stats["neo4j"] = self.neo4j.get_stats()
            except Exception as e:
                stats["neo4j"]["error"] = str(e)
        
        return stats

    def close(self) -> None:
        """Close database connections."""
        if self.neo4j:
            self.neo4j.close()



