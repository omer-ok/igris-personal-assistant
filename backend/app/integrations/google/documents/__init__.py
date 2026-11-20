"""Read-only Google Docs and Drive metadata integration boundary."""

from app.integrations.google.documents.client import DocumentApiClient, DocumentClientLimits
from app.integrations.google.documents.service import DocumentService

__all__ = ["DocumentApiClient", "DocumentClientLimits", "DocumentService"]
