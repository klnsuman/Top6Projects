"""Enterprise Search System — production-style RAG over Slack, Jira, Confluence and email."""
from .config import Settings
from .pipeline import SearchEngine

__all__ = ["Settings", "SearchEngine"]
