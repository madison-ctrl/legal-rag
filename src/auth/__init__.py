"""Authentication module for the Legal RAG system."""

from .api_keys import (
    APIKeyAuth,
    validate_api_key,
    get_api_key_dependency,
)

__all__ = ["APIKeyAuth", "validate_api_key", "get_api_key_dependency"]



