"""Adapter for Member 1's future legal retrieval tool."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol


class QueryEngineProtocol(Protocol):
    """Minimal interface expected from Member 1's QueryEngineTool."""

    def query(self, question: str, top_k: int = 3) -> Any:
        """Return legal retrieval results."""


@dataclass
class LegalRetrievalAdapter:
    """Normalize Member 1 legal retrieval results for Member 2."""

    query_engine: QueryEngineProtocol | None = None
    mock_results: list[dict[str, Any]] | None = None
    top_k: int = 3

    def retrieve(self, question: str) -> list[dict[str, str]]:
        """Retrieve and normalize legal basis."""

        if self.mock_results is not None:
            raw_results = self.mock_results
        elif self.query_engine is not None:
            raw_results = _query_with_optional_top_k(
                self.query_engine, question, self.top_k
            )
        else:
            raw_results = []

        results = _coerce_retrieval_results(raw_results)
        return [normalize_legal_result(item) for item in results[: self.top_k]]


def normalize_legal_result(item: dict[str, Any]) -> dict[str, str]:
    """Normalize one legal retrieval result to the agreed JSON shape."""

    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    source_node = item.get("node") or item.get("source_node")
    if source_node is not None:
        node_metadata = getattr(source_node, "metadata", None)
        if isinstance(node_metadata, dict):
            metadata = {**node_metadata, **metadata}
        node_text = getattr(source_node, "text", None) or getattr(
            source_node, "get_content", lambda: ""
        )()
        item = {**item, "text": item.get("text") or node_text}

    excerpt = str(
        item.get("excerpt")
        or item.get("text")
        or item.get("content")
        or item.get("response")
        or ""
    )

    return {
        "document_name": str(
            item.get("document_name")
            or item.get("document")
            or item.get("title")
            or metadata.get("title")
            or metadata.get("document_name")
            or metadata.get("so_ky_hieu")
            or ""
        ),
        "article": str(
            item.get("article")
            or item.get("clause")
            or metadata.get("article")
            or _extract_article(excerpt)
            or ""
        ),
        "effective_status": str(
            item.get("effective_status")
            or item.get("status")
            or metadata.get("tinh_trang_hieu_luc")
            or ""
        ),
        "excerpt": excerpt,
        "source": str(
            item.get("source")
            or item.get("url")
            or metadata.get("source")
            or metadata.get("url")
            or metadata.get("so_ky_hieu")
            or ""
        ),
    }


def _query_with_optional_top_k(
    query_engine: QueryEngineProtocol, question: str, top_k: int
) -> Any:
    try:
        return query_engine.query(question, top_k=top_k)
    except TypeError:
        return query_engine.query(question)


def _coerce_retrieval_results(raw_results: Any) -> list[dict[str, Any]]:
    if raw_results is None:
        return []
    if isinstance(raw_results, list):
        return [
            item if isinstance(item, dict) else _object_to_result(item)
            for item in raw_results
        ]
    if isinstance(raw_results, tuple):
        return [
            item if isinstance(item, dict) else _object_to_result(item)
            for item in raw_results
        ]
    source_nodes = getattr(raw_results, "source_nodes", None)
    if source_nodes:
        return [_object_to_result(node) for node in source_nodes]
    if isinstance(raw_results, dict):
        return [raw_results]
    return [{"response": str(raw_results)}]


def _object_to_result(value: Any) -> dict[str, Any]:
    metadata = getattr(value, "metadata", None)
    node = getattr(value, "node", None)
    if metadata is None and node is not None:
        metadata = getattr(node, "metadata", None)
    text = getattr(value, "text", None) or getattr(value, "content", None)
    if text is None and node is not None:
        text = getattr(node, "text", None)
    if text is None and hasattr(value, "get_content"):
        text = value.get_content()
    if text is None and node is not None and hasattr(node, "get_content"):
        text = node.get_content()
    return {
        "text": text or str(value),
        "metadata": metadata if isinstance(metadata, dict) else {},
        "node": node,
    }


def _extract_article(text: str) -> str:
    match = re.search(r"\b(Điều|ĐIỀU)\s+(\d+[a-zA-Z]?)", text)
    if not match:
        return ""
    return f"Điều {match.group(2)}"
