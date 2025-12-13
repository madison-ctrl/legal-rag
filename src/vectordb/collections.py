"""Collection management utilities for Qdrant."""

import logging
from typing import Optional

from qdrant_client.http.models import Distance

from ..config import settings
from .client import QdrantClient

logger = logging.getLogger(__name__)


class CollectionManager:
    """
    Manage Qdrant collections for the legal RAG system.
    
    Provides utilities for:
    - Creating standard collections
    - Backing up collections
    - Collection statistics
    """

    def __init__(self, client: Optional[QdrantClient] = None):
        """
        Initialize collection manager.

        Args:
            client: QdrantClient instance (creates new if not provided)
        """
        self.client = client or QdrantClient()

    def setup_legal_collection(
        self,
        collection_name: str = None,
        recreate: bool = False,
    ) -> str:
        """
        Set up the main legal documents collection.

        Args:
            collection_name: Name for the collection
            recreate: Delete and recreate if exists

        Returns:
            Collection name
        """
        collection_name = collection_name or settings.qdrant_collection_name

        if recreate:
            self.client.delete_collection(collection_name)

        self.client.create_collection(
            collection_name=collection_name,
            vector_size=settings.embedding_dimensions,
            distance=Distance.COSINE,
        )

        return collection_name

    def get_stats(self, collection_name: str = None) -> dict:
        """
        Get detailed statistics for a collection.

        Args:
            collection_name: Collection to analyze

        Returns:
            Dict with collection statistics
        """
        collection_name = collection_name or settings.qdrant_collection_name
        
        info = self.client.get_collection_info(collection_name)
        
        # Could add more detailed stats by querying
        return {
            "collection_name": info["name"],
            "total_chunks": info["points_count"],
            "vector_dimensions": info["vector_size"],
            "status": info["status"],
        }

    def list_collections(self) -> list[str]:
        """List all collections."""
        qdrant = self.client._get_client()
        collections = qdrant.get_collections().collections
        return [c.name for c in collections]

    def collection_exists(self, collection_name: str = None) -> bool:
        """Check if collection exists."""
        collection_name = collection_name or settings.qdrant_collection_name
        return collection_name in self.list_collections()

