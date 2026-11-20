"""Read-only Gmail integration behind server-owned OAuth and MCP boundaries."""

from app.integrations.google.gmail.client import GmailApiClient, GmailApiError, GmailClientLimits
from app.integrations.google.gmail.service import GmailService, GmailServiceError

__all__ = [
    "GmailApiClient",
    "GmailApiError",
    "GmailClientLimits",
    "GmailService",
    "GmailServiceError",
]
