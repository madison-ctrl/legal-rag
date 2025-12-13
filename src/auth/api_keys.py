"""API key authentication for the Legal RAG system."""

import logging
import secrets
from typing import Optional

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader, APIKeyQuery

from ..config import settings

logger = logging.getLogger(__name__)


# FastAPI security schemes
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
api_key_query = APIKeyQuery(name="api_key", auto_error=False)


class APIKeyAuth:
    """
    API key authentication handler.
    
    Supports:
    - Header-based auth: X-API-Key header
    - Query param auth: ?api_key=xxx
    - Environment-based key storage
    """

    def __init__(self, api_keys: Optional[list[str]] = None):
        """
        Initialize API key authenticator.

        Args:
            api_keys: List of valid API keys (default from settings)
        """
        if api_keys:
            self.api_keys = set(api_keys)
        else:
            # Load from settings (comma-separated)
            keys_str = settings.api_keys or ""
            self.api_keys = set(
                k.strip() for k in keys_str.split(",") if k.strip()
            )

    def is_enabled(self) -> bool:
        """Check if API key auth is enabled (at least one key configured)."""
        return len(self.api_keys) > 0

    def validate(self, api_key: Optional[str]) -> bool:
        """
        Validate an API key.

        Args:
            api_key: Key to validate

        Returns:
            True if valid, False otherwise
        """
        if not self.is_enabled():
            # Auth disabled - allow all requests
            return True

        if not api_key:
            return False

        # Use constant-time comparison to prevent timing attacks
        return any(
            secrets.compare_digest(api_key, valid_key)
            for valid_key in self.api_keys
        )

    def require_key(self, api_key: Optional[str]) -> None:
        """
        Require a valid API key, raise HTTPException if invalid.

        Args:
            api_key: Key to validate

        Raises:
            HTTPException: If key is missing or invalid
        """
        if not self.is_enabled():
            return

        if not api_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="API key required. Provide via X-API-Key header or api_key query param.",
                headers={"WWW-Authenticate": "ApiKey"},
            )

        if not self.validate(api_key):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid API key",
            )

    @staticmethod
    def generate_key(length: int = 32) -> str:
        """
        Generate a new random API key.

        Args:
            length: Key length in characters

        Returns:
            New API key
        """
        return secrets.token_urlsafe(length)


# Global auth instance
_auth: Optional[APIKeyAuth] = None


def get_auth() -> APIKeyAuth:
    """Get the global API key auth instance."""
    global _auth
    if _auth is None:
        _auth = APIKeyAuth()
    return _auth


def validate_api_key(api_key: Optional[str]) -> bool:
    """
    Validate an API key using the global auth instance.

    Args:
        api_key: Key to validate

    Returns:
        True if valid or auth disabled, False otherwise
    """
    return get_auth().validate(api_key)


async def get_api_key_dependency(
    header_key: Optional[str] = Security(api_key_header),
    query_key: Optional[str] = Security(api_key_query),
) -> Optional[str]:
    """
    FastAPI dependency for API key authentication.

    Checks both header and query parameter for API key.
    If auth is disabled, returns None and allows the request.

    Usage:
        @app.get("/protected")
        async def protected_route(api_key: str = Depends(get_api_key_dependency)):
            ...
    """
    auth = get_auth()

    if not auth.is_enabled():
        # Auth disabled
        return None

    # Check header first, then query param
    api_key = header_key or query_key

    auth.require_key(api_key)

    return api_key


def get_optional_api_key_dependency(
    header_key: Optional[str] = Security(api_key_header),
    query_key: Optional[str] = Security(api_key_query),
) -> Optional[str]:
    """
    FastAPI dependency that accepts but doesn't require an API key.

    Useful for endpoints that work differently for authenticated users.
    """
    return header_key or query_key


# Streamlit authentication helper
def check_streamlit_password(password: str) -> bool:
    """
    Check if the password is valid for Streamlit access.

    Uses the first API key as the Streamlit password.

    Args:
        password: Password to check

    Returns:
        True if valid
    """
    auth = get_auth()

    if not auth.is_enabled():
        return True

    return auth.validate(password)


def streamlit_login_required() -> bool:
    """
    Check if Streamlit login is required.

    Returns:
        True if API keys are configured (login required)
    """
    return get_auth().is_enabled()



