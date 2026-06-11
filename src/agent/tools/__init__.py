"""Tool adapters used by Member 2's Agentic RAG workflow."""

from src.agent.tools.legal_retrieval_tool import (
    LegalRetrievalAdapter,
    QueryEngineProtocol,
    normalize_legal_result,
)
from src.agent.tools.web_scraper_tool import WebScraperTool, extract_readable_text
from src.agent.tools.web_search_tool import DuckDuckGoSearchTool, normalize_search_result

__all__ = [
    "DuckDuckGoSearchTool",
    "LegalRetrievalAdapter",
    "QueryEngineProtocol",
    "WebScraperTool",
    "extract_readable_text",
    "normalize_legal_result",
    "normalize_search_result",
]
