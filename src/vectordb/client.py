"""Qdrant vector database client wrapper."""

import logging
from typing import Any, Optional

from qdrant_client import QdrantClient as _QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams

from ..config import settings
from ..models import (
    CaseId,
    ChunkMetadata,
    Confidentiality,
    DocumentType,
    ProcessedChunk,
    QueryFilters,
    SearchResult,
)

logger = logging.getLogger(__name__)


class QdrantClient:
    """
    Wrapper around Qdrant client with legal document-specific features.
    
    Provides:
    - Collection management
    - Document insertion with metadata
    - Filtered search
    - Hybrid search support
    """

    def __init__(
        self,
        host: str = None,
        port: int = None,
        api_key: str = None,
        collection_name: str = None,
    ):
        """
        Initialize Qdrant client.

        Args:
            host: Qdrant host (default from settings)
            port: Qdrant port (default from settings)
            api_key: Qdrant API key (optional, for cloud)
            collection_name: Default collection name
        """
        self.host = host or settings.qdrant_host
        self.port = port or settings.qdrant_port
        self.api_key = api_key or settings.qdrant_api_key
        self.collection_name = collection_name or settings.qdrant_collection_name
        
        self._client = None

    def _get_client(self) -> _QdrantClient:
        """Get or create Qdrant client."""
        if self._client is None:
            # Use url= instead of host= to ensure HTTP is used for local connections
            url = f"http://{self.host}:{self.port}"
            if self.api_key:
                self._client = _QdrantClient(
                    url=url,
                    api_key=self.api_key,
                )
            else:
                self._client = _QdrantClient(url=url)
            logger.info(f"Connected to Qdrant at {self.host}:{self.port}")
        return self._client

    def create_collection(
        self,
        collection_name: str = None,
        vector_size: int = None,
        distance: Distance = Distance.COSINE,
        on_disk: bool = False,
    ) -> bool:
        """
        Create a new collection if it doesn't exist.

        Args:
            collection_name: Collection name (default: from settings)
            vector_size: Vector dimension (default: from settings)
            distance: Distance metric
            on_disk: Store vectors on disk (for large collections)

        Returns:
            True if collection was created, False if already exists
        """
        collection_name = collection_name or self.collection_name
        vector_size = vector_size or settings.embedding_dimensions
        client = self._get_client()

        # Check if collection exists
        collections = client.get_collections().collections
        if any(c.name == collection_name for c in collections):
            logger.info(f"Collection '{collection_name}' already exists")
            return False

        # Create collection
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=distance,
                on_disk=on_disk,
            ),
        )

        # Create payload indexes for common filter fields
        self._create_payload_indexes(collection_name)

        logger.info(f"Created collection '{collection_name}' with {vector_size}D vectors")
        return True

    def _create_payload_indexes(self, collection_name: str):
        """Create indexes on payload fields for efficient filtering."""
        client = self._get_client()

        # Index fields we commonly filter on
        indexed_fields = [
            ("case_id", models.PayloadSchemaType.KEYWORD),
            ("doc_type", models.PayloadSchemaType.KEYWORD),
            ("doc_category", models.PayloadSchemaType.KEYWORD),
            ("confidentiality", models.PayloadSchemaType.KEYWORD),
            ("parent_doc_id", models.PayloadSchemaType.KEYWORD),
            ("filename", models.PayloadSchemaType.KEYWORD),
            ("has_citation", models.PayloadSchemaType.BOOL),
            # New fields for cannabis social equity
            ("agency_source", models.PayloadSchemaType.KEYWORD),
            ("declarant_name", models.PayloadSchemaType.KEYWORD),
            ("sender", models.PayloadSchemaType.KEYWORD),
        ]

        for field_name, field_type in indexed_fields:
            try:
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                )
            except Exception as e:
                logger.debug(f"Index creation for {field_name}: {e}")

        # Create full-text index on content field for hybrid search
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name="content",
                field_schema=models.TextIndexParams(
                    type="text",
                    tokenizer=models.TokenizerType.WORD,
                    min_token_len=2,
                    max_token_len=20,
                    lowercase=True,
                ),
            )
            logger.info(f"Created full-text index on 'content' field")
        except Exception as e:
            logger.debug(f"Text index creation for content: {e}")

    def delete_collection(self, collection_name: str = None) -> bool:
        """Delete a collection."""
        collection_name = collection_name or self.collection_name
        client = self._get_client()
        
        try:
            client.delete_collection(collection_name)
            logger.info(f"Deleted collection '{collection_name}'")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return False

    def insert_chunks(
        self,
        chunks: list[tuple[ProcessedChunk, list[float]]],
        collection_name: str = None,
        batch_size: int = 100,
    ) -> int:
        """
        Insert chunks with embeddings into the collection.

        Args:
            chunks: List of (chunk, embedding) tuples
            collection_name: Target collection
            batch_size: Points per upsert call

        Returns:
            Number of points inserted
        """
        collection_name = collection_name or self.collection_name
        client = self._get_client()

        points = []
        for chunk, embedding in chunks:
            # Convert metadata to dict for payload
            payload = self._metadata_to_payload(chunk.metadata)
            payload["content"] = chunk.content
            payload["token_count"] = chunk.token_count

            point = models.PointStruct(
                id=chunk.chunk_id,
                vector=embedding,
                payload=payload,
            )
            points.append(point)

        # Upsert in batches
        total_inserted = 0
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            client.upsert(
                collection_name=collection_name,
                points=batch,
            )
            total_inserted += len(batch)
            logger.debug(f"Inserted batch {i // batch_size + 1}: {len(batch)} points")

        logger.info(f"Inserted {total_inserted} chunks into '{collection_name}'")
        return total_inserted

    def _metadata_to_payload(self, metadata: ChunkMetadata) -> dict:
        """Convert ChunkMetadata to Qdrant payload dict."""
        payload = metadata.model_dump(mode="json")
        
        # Convert enums to strings
        if payload.get("case_id"):
            payload["case_id"] = str(payload["case_id"])
        if payload.get("doc_type"):
            payload["doc_type"] = str(payload["doc_type"])
        if payload.get("file_type"):
            payload["file_type"] = str(payload["file_type"])
        if payload.get("confidentiality"):
            payload["confidentiality"] = str(payload["confidentiality"])
            
        return payload

    def search(
        self,
        query_vector: list[float],
        filters: Optional[QueryFilters] = None,
        limit: int = 10,
        collection_name: str = None,
        score_threshold: float = None,
    ) -> list[SearchResult]:
        """
        Search for similar chunks with optional filtering.

        Args:
            query_vector: Query embedding
            filters: Optional filters to apply
            limit: Maximum results to return
            collection_name: Collection to search
            score_threshold: Minimum similarity score

        Returns:
            List of SearchResult objects
        """
        collection_name = collection_name or self.collection_name
        client = self._get_client()

        # Build Qdrant filter from QueryFilters
        qdrant_filter = self._build_filter(filters) if filters else None

        # Use query_points (new API in qdrant-client 1.7+)
        results = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=qdrant_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )

        return [self._point_to_search_result(point) for point in results.points]

    def search_text(
        self,
        query_text: str,
        filters: Optional[QueryFilters] = None,
        limit: int = 50,
        collection_name: str = None,
    ) -> list[SearchResult]:
        """
        Full-text search on the content field.

        Uses Qdrant's built-in text index for corpus-wide keyword search.
        This is faster and more accurate than building BM25 on-the-fly.

        Args:
            query_text: Text query for full-text search
            filters: Optional filters to apply
            limit: Maximum results to return
            collection_name: Collection to search

        Returns:
            List of SearchResult objects sorted by text match relevance
        """
        collection_name = collection_name or self.collection_name
        client = self._get_client()

        # Build text match condition
        text_condition = models.FieldCondition(
            key="content",
            match=models.MatchText(text=query_text),
        )

        # Combine with other filters if provided
        if filters:
            base_filter = self._build_filter(filters)
            if base_filter and base_filter.must:
                combined_conditions = base_filter.must + [text_condition]
            else:
                combined_conditions = [text_condition]
        else:
            combined_conditions = [text_condition]

        qdrant_filter = models.Filter(must=combined_conditions)

        try:
            # Use scroll to get text search results (no vector query needed)
            results, _ = client.scroll(
                collection_name=collection_name,
                scroll_filter=qdrant_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )

            # Convert to SearchResult objects
            search_results = []
            for i, point in enumerate(results):
                result = self._point_to_search_result(point)
                # Assign a pseudo-score based on position (text search doesn't have scores)
                result.score = 1.0 - (i * 0.01)  # Decreasing score by position
                search_results.append(result)

            logger.debug(f"Text search found {len(search_results)} results for: {query_text[:50]}...")
            return search_results

        except Exception as e:
            logger.warning(f"Text search failed: {e}. Returning empty results.")
            return []

    def _build_filter(self, filters: QueryFilters) -> models.Filter:
        """Build Qdrant filter from QueryFilters."""
        conditions = []

        if filters.case_ids:
            # Use .value to get the string value, not the enum repr
            conditions.append(
                models.FieldCondition(
                    key="case_id",
                    match=models.MatchAny(any=[c.value for c in filters.case_ids]),
                )
            )

        if filters.doc_types:
            # Use .value to get the string value, not the enum repr
            conditions.append(
                models.FieldCondition(
                    key="doc_type",
                    match=models.MatchAny(any=[d.value for d in filters.doc_types]),
                )
            )

        if filters.confidentiality:
            # Use .value to get the string value, not the enum repr
            conditions.append(
                models.FieldCondition(
                    key="confidentiality",
                    match=models.MatchAny(any=[c.value for c in filters.confidentiality]),
                )
            )

        if filters.tags:
            # Any tag matches
            for tag in filters.tags:
                conditions.append(
                    models.FieldCondition(
                        key="tags",
                        match=models.MatchValue(value=tag),
                    )
                )

        if filters.exhibit_numbers:
            conditions.append(
                models.FieldCondition(
                    key="exhibit_number",
                    match=models.MatchAny(any=filters.exhibit_numbers),
                )
            )

        if not conditions:
            return None

        return models.Filter(must=conditions)

    def _point_to_search_result(self, point) -> SearchResult:
        """Convert Qdrant point to SearchResult."""
        payload = point.payload

        # Reconstruct ChunkMetadata from payload
        metadata = ChunkMetadata(
            chunk_id=str(point.id),
            parent_doc_id=payload.get("parent_doc_id", ""),
            chunk_index=payload.get("chunk_index", 0),
            total_chunks=payload.get("total_chunks", 0),
            filename=payload.get("filename", ""),
            file_type=payload.get("file_type", "pdf"),
            case_id=payload.get("case_id", "case_1"),
            case_name=payload.get("case_name", ""),
            doc_type=payload.get("doc_type", "other"),
            document_date=payload.get("document_date"),
            page_number=payload.get("page_number"),
            page_numbers=payload.get("page_numbers", []),
            timestamp_start=payload.get("timestamp_start"),
            timestamp_end=payload.get("timestamp_end"),
            parties_mentioned=payload.get("parties_mentioned", []),
            exhibit_number=payload.get("exhibit_number"),
            bates_number=payload.get("bates_number"),
            section_title=payload.get("section_title"),
            has_citation=payload.get("has_citation", False),
            citation_references=payload.get("citation_references", []),
            confidentiality=payload.get("confidentiality", "public"),
            tags=payload.get("tags", []),
            content_type=payload.get("content_type", "text"),
        )

        return SearchResult(
            chunk_id=str(point.id),
            content=payload.get("content", ""),
            metadata=metadata,
            score=point.score,
        )

    def get_collection_info(self, collection_name: str = None) -> dict:
        """Get collection statistics."""
        collection_name = collection_name or self.collection_name
        client = self._get_client()

        info = client.get_collection(collection_name)

        # Handle different vector config formats
        vector_size = None
        if hasattr(info.config.params.vectors, 'size'):
            vector_size = info.config.params.vectors.size
        elif isinstance(info.config.params.vectors, dict):
            # Named vectors format
            first_vector = next(iter(info.config.params.vectors.values()), None)
            if first_vector and hasattr(first_vector, 'size'):
                vector_size = first_vector.size

        return {
            "name": collection_name,
            "points_count": info.points_count,
            "indexed_vectors_count": getattr(info, 'indexed_vectors_count', info.points_count),
            "status": info.status,
            "vector_size": vector_size,
        }

    def delete_by_doc_id(
        self,
        doc_id: str,
        collection_name: str = None,
    ) -> int:
        """
        Delete all chunks belonging to a document.

        Args:
            doc_id: Parent document ID
            collection_name: Collection name

        Returns:
            Number of points deleted
        """
        collection_name = collection_name or self.collection_name
        client = self._get_client()

        # Get count before deletion
        count_before = client.count(
            collection_name=collection_name,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="parent_doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            ),
        ).count

        # Delete points
        client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="parent_doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
        )

        logger.info(f"Deleted {count_before} chunks for document {doc_id}")
        return count_before

    def health_check(self) -> bool:
        """Check if Qdrant is reachable."""
        try:
            client = self._get_client()
            client.get_collections()
            return True
        except Exception as e:
            logger.error(f"Qdrant health check failed: {e}")
            return False

