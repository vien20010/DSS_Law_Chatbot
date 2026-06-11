"""DuckDuckGo search tool interface for practical references."""

from __future__ import annotations

import html
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable


SearchProvider = Callable[[str, int], list[dict[str, Any]]]


@dataclass
class DuckDuckGoSearchTool:
    """DuckDuckGo HTML search adapter."""

    max_results: int = 5
    provider: SearchProvider | None = None
    last_error: str = field(default="", init=False)
    last_warning: str = field(default="", init=False)

    def search(self, query: str, max_results: int | None = None) -> list[dict[str, str]]:
        """Search the web and return normalized practical-reference results."""

        self.last_error = ""
        self.last_warning = ""
        query = " ".join(str(query or "").split())
        if not query:
            return []

        limit = max_results or self.max_results
        try:
            raw_results = (
                self.provider(query, limit)
                if self.provider is not None
                else self._search_with_ddgs(query, limit)
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return []

        return [normalize_search_result(item) for item in raw_results[:limit]]

    def _search_with_ddgs(self, query: str, limit: int) -> list[dict[str, Any]]:
        try:
            from ddgs import DDGS

            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=limit, region="vn-vi"))
                if results:
                    return results
                self.last_warning = "DDGS returned no results; used DuckDuckGo Lite."
        except Exception as exc:
            self.last_warning = (
                f"DDGS unavailable ({type(exc).__name__}: {exc}); "
                "used DuckDuckGo Lite."
            )

        return self._search_duckduckgo_lite(query, limit)

    def _search_duckduckgo_lite(self, query: str, limit: int) -> list[dict[str, Any]]:
        params = urllib.parse.urlencode({"q": query})
        url = f"https://lite.duckduckgo.com/lite/?{params}"
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=10) as response:
            body = response.read().decode("utf-8", errors="replace")
        return _parse_duckduckgo_html(body, limit)

    def _search_duckduckgo_html(self, query: str, limit: int) -> list[dict[str, Any]]:
        """Backward-compatible alias for older callers/tests."""

        return self._search_duckduckgo_lite(query, limit)


def normalize_search_result(item: dict[str, Any]) -> dict[str, str]:
    """Normalize one web search result to the practical-reference shape."""

    return {
        "title": _clean_text(item.get("title") or ""),
        "url": _clean_url(str(item.get("href") or item.get("url") or "")),
        "summary": _clean_text(item.get("body") or item.get("summary") or ""),
    }


def _parse_duckduckgo_html(body: str, limit: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    anchors = list(
        re.finditer(
            r"<a\b(?=[^>]*\bclass=[\"'][^\"']*\b(?:result__a|result-link)\b)"
            r"(?=[^>]*\bhref=[\"']([^\"']+)[\"'])[^>]*>(.*?)</a>",
            body,
            flags=re.DOTALL,
        )
    )
    snippet_pattern = re.compile(
        r"<(?:a|td)\b(?=[^>]*\bclass=[\"'][^\"']*"
        r"\b(?:result__snippet|result-snippet)\b)[^>]*>(.*?)</(?:a|td)>",
        flags=re.DOTALL,
    )

    for index, match in enumerate(anchors[:limit]):
        next_start = (
            anchors[index + 1].start() if index + 1 < len(anchors) else len(body)
        )
        block = body[match.end() : next_start]
        snippet = snippet_pattern.search(block)
        results.append(
            {
                "title": _clean_text(match.group(2)),
                "url": _clean_url(match.group(1)),
                "summary": _clean_text(snippet.group(1) if snippet else ""),
            }
        )
    return results


def _clean_text(value: Any) -> str:
    text = re.sub(r"<[^>]+>", "", str(value))
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_url(url: str) -> str:
    url = html.unescape(url)
    if url.startswith("//"):
        url = f"https:{url}"
    parsed = urllib.parse.urlparse(url)
    query = urllib.parse.parse_qs(parsed.query)
    if "uddg" in query:
        return query["uddg"][0]
    return url
