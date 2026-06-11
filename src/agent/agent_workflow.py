"""Main Agentic RAG workflow using project tools and LlamaIndex wrappers."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agent.config import load_config
from src.agent.llm_client import LLMClient, LLMClientError
from src.agent.schemas.output_schema import (
    fallback_response,
    normalize_agent_response,
)
from src.agent.tools.legal_retrieval_tool import LegalRetrievalAdapter
from src.agent.tools.web_scraper_tool import WebScraperTool
from src.agent.tools.web_search_tool import DuckDuckGoSearchTool


PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system_prompt.md"
REACT_PROMPT_PATH = (
    Path(__file__).resolve().parent / "prompts" / "react_system_prompt.md"
)


DEMO_MODE_LIMITATION = (
    "Demo mode: no official legal basis was retrieved because legal "
    "retrieval was disabled. Web references are practical context "
    "only and must not be treated as official law."
)


def answer_labor_law_question(
    question: str,
    *,
    query_engine: Any = None,
    llm_client: Any = None,
    legal_retrieval_adapter: LegalRetrievalAdapter | None = None,
    web_search_tool: DuckDuckGoSearchTool | None = None,
    web_scraper_tool: WebScraperTool | None = None,
    require_legal_basis: bool = True,
) -> dict[str, Any]:
    """Answer a Vietnamese labor-law question with frontend-safe JSON."""

    question = str(question or "").strip()
    if not question:
        return fallback_response("", "No user question was provided.")

    config = load_config()
    legal_tool = legal_retrieval_adapter or LegalRetrievalAdapter(
        query_engine=query_engine,
        top_k=3,
    )
    search_tool = web_search_tool or DuckDuckGoSearchTool(
        max_results=config.web_search_max_results
    )
    scraper_tool = web_scraper_tool or WebScraperTool(
        timeout_seconds=config.scraper_timeout_seconds,
        max_chars=config.scraper_max_chars,
    )

    try:
        legal_basis = legal_tool.retrieve(question)
    except Exception as exc:
        return fallback_response(question, f"Legal retrieval failed: {exc}")

    if not legal_basis and require_legal_basis:
        response = fallback_response(
            question,
            "No legal basis was retrieved from the official legal retrieval tool.",
        )
        response["limitations"] += (
            " The answer was not generated because the legal conclusion must be "
            "grounded in retrieved legal basis."
        )
        return response

    practical_references = _collect_practical_references(
        question,
        search_tool=search_tool,
        scraper_tool=scraper_tool,
        max_results=config.web_search_max_results,
    )

    try:
        build_llamaindex_tools(
            query_engine=query_engine,
            search_tool=search_tool,
            scraper_tool=scraper_tool,
        )
    except Exception:
        pass

    client = llm_client or LLMClient(config)
    messages = _build_messages(
        question=question,
        legal_basis=legal_basis,
        practical_references=practical_references,
        require_legal_basis=require_legal_basis,
    )

    try:
        llm_text = client.complete(
            messages,
            json_mode=True,
            max_tokens=config.llm_max_tokens,
        )
        print(f"\n[LLM Raw Response]\n{llm_text}\n")
        parsed = _parse_json_object(llm_text)
    except (LLMClientError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return fallback_response(question, f"LLM generation failed: {exc}")

    normalized = normalize_agent_response(parsed)
    normalized["legal_basis"] = legal_basis
    normalized["practical_references"] = _merge_practical_references(
        normalized.get("practical_references", []),
        practical_references,
    )
    if not legal_basis and not require_legal_basis:
        normalized["limitations"] = _append_limitation(
            normalized.get("limitations", ""),
            DEMO_MODE_LIMITATION,
        )
    return normalize_agent_response(normalized)


def _collect_practical_references(
    question: str,
    *,
    search_tool: DuckDuckGoSearchTool,
    scraper_tool: WebScraperTool,
    max_results: int,
) -> list[dict[str, str]]:
    search_query = f"{question} tranh chấp lao động Việt Nam thực tế"
    results = search_tool.search(search_query, max_results=max_results)
    references: list[dict[str, str]] = []

    for result in results[:max_results]:
        reference = {
            "title": result.get("title", ""),
            "url": result.get("url", ""),
            "summary": result.get("summary", ""),
        }
        if reference["url"]:
            scraped = scraper_tool.scrape(reference["url"])
            if scraped.get("status") == "success":
                reference["title"] = reference["title"] or scraped.get("title", "")
                reference["summary"] = (
                    scraped.get("content_excerpt") or reference["summary"]
                )
        references.append(reference)

    return references


def _build_messages(
    *,
    question: str,
    legal_basis: list[dict[str, str]],
    practical_references: list[dict[str, str]],
    require_legal_basis: bool,
) -> list[dict[str, str]]:
    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    user_payload = {
        "question": question,
        "legal_basis_from_retrieval_tool": legal_basis,
        "practical_references_from_web_tools": practical_references,
        "instruction": (
            "Return one valid JSON object only. Use legal_basis exactly from "
            "legal_basis_from_retrieval_tool. Web references may only support "
            "practical_references."
        ),
    }
    if not require_legal_basis and not legal_basis:
        user_payload["instruction"] += (
            " Legal retrieval is disabled for this demo, so legal_basis must be "
            "an empty array. Do not present web references as official legal law."
        )
    return [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False),
        },
    ]


def _parse_json_object(value: str) -> dict[str, Any]:
    value = str(value or "").strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", value, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("LLM response was not a JSON object.")
    return parsed


def _merge_practical_references(
    generated: list[dict[str, Any]],
    collected: list[dict[str, str]],
) -> list[dict[str, Any]]:
    if generated:
        return generated
    return collected



# =====================================================================================
# =====================================================================================
# =====================================================================================
def answer_labor_law_question_react(
    question: str,
    *,
    query_engine: Any = None,
    llm: Any = None,
    legal_retrieval_adapter: LegalRetrievalAdapter | None = None,
    web_search_tool: DuckDuckGoSearchTool | None = None,
    web_scraper_tool: WebScraperTool | None = None,
    require_legal_basis: bool = True,
) -> dict[str, Any]:
    """Answer with a stateless LlamaIndex ReActAgent and normalized JSON output."""

    question = str(question or "").strip()
    if not question:
        return fallback_response("", "No user question was provided.")

    config = load_config()
    legal_tool = legal_retrieval_adapter or LegalRetrievalAdapter(
        query_engine=query_engine,
        top_k=3,
    )
    search_tool = web_search_tool or DuckDuckGoSearchTool(
        max_results=config.web_search_max_results
    )
    scraper_tool = web_scraper_tool or WebScraperTool(
        timeout_seconds=config.scraper_timeout_seconds,
        max_chars=config.scraper_max_chars,
    )


    components = _load_llamaindex_react_components()

    try:
        react_llm = llm or components.OpenAILike(
            model=config.model,
            api_key=config.api_key,
            api_base=config.base_url,
            temperature=config.llm_temperature,
            max_tokens=config.llm_max_tokens,
            is_chat_model=True,
        )
        
        tools = build_llamaindex_react_tools(
            query_engine=query_engine,
            legal_retrieval_adapter=legal_tool,
            search_tool=search_tool,
            scraper_tool=scraper_tool,
            components=components,
        )
        agent = components.ReActAgent(
            tools=tools,
            llm=react_llm,
            system_prompt=_build_react_system_prompt(
                require_legal_basis=require_legal_basis
            ),
        )
        agent_result = _run_react_agent(
            agent,
            _build_react_user_message(
                question=question,
                require_legal_basis=require_legal_basis,
            ),
        )
        parsed = _parse_json_object(_agent_result_to_text(agent_result))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return fallback_response(question, f"ReActAgent returned invalid JSON: {exc}")
    except Exception as exc:
        return fallback_response(question, f"ReActAgent workflow failed: {exc}")

    normalized = normalize_agent_response(parsed)
    if not normalized.get("legal_basis") and require_legal_basis:
        response = fallback_response(
            question,
            "No legal basis was retrieved from the ReAct legal retrieval tools.",
        )
        response["limitations"] += (
            " The answer was not generated because the legal conclusion must be "
            "grounded in retrieved legal basis."
        )
        return response

    if not normalized.get("legal_basis") and not require_legal_basis:
        normalized["limitations"] = _append_limitation(
            normalized.get("limitations", ""),
            DEMO_MODE_LIMITATION,
        )
    return normalize_agent_response(normalized)


@dataclass(frozen=True)
class _LlamaIndexReactComponents:
    FunctionTool: Any
    QueryEngineTool: Any
    ToolMetadata: Any
    ReActAgent: Any
    OpenAILike: Any


def _load_llamaindex_react_components() -> _LlamaIndexReactComponents:
    try:
        from llama_index.core.agent.workflow import ReActAgent
        from llama_index.core.tools import FunctionTool, QueryEngineTool, ToolMetadata
        from llama_index.llms.openai_like import OpenAILike
    except Exception as exc:
        raise ImportError(str(exc)) from exc

    return _LlamaIndexReactComponents(
        FunctionTool=FunctionTool,
        QueryEngineTool=QueryEngineTool,
        ToolMetadata=ToolMetadata,
        ReActAgent=ReActAgent,
        OpenAILike=OpenAILike,
    )


def build_llamaindex_react_tools(
    *,
    query_engine: Any,
    legal_retrieval_adapter: LegalRetrievalAdapter,
    search_tool: DuckDuckGoSearchTool,
    scraper_tool: WebScraperTool,
    components: _LlamaIndexReactComponents | None = None,
) -> list[Any]:
    """Build LlamaIndex tools for the optional ReActAgent workflow."""

    components = components or _load_llamaindex_react_components()
    tools: list[Any] = []

    if query_engine is not None:
        tools.append(
            components.QueryEngineTool(
                query_engine=query_engine,
                metadata=components.ToolMetadata(
                    name="vietnamese_labor_law_db",
                    description=(
                        "Tra cứu cơ sở dữ liệu pháp luật lao động Việt Nam chính "
                        "thống. Công cụ này là nguồn chính thức cho căn cứ pháp lý."
                    ),
                ),
            )
        )

    def retrieve_structured_legal_basis(query: str) -> str:
        """Return normalized legal_basis JSON from the official retrieval adapter."""

        results = legal_retrieval_adapter.retrieve(query)
        return json.dumps(results, ensure_ascii=False)

    tools.append(
        components.FunctionTool.from_defaults(
            fn=retrieve_structured_legal_basis,
            name="retrieve_structured_legal_basis",
            description=(
                "Tra cứu căn cứ pháp lý chính thức và trả về JSON legal_basis "
                "đã chuẩn hóa. Phải dùng công cụ này cho kết luận pháp lý."
            ),
        )
    )
    tools.append(
        components.FunctionTool.from_defaults(
            fn=search_tool.search,
            name="search_web_practical_references",
            description=(
                "Tìm bài viết, ví dụ thực tế hoặc nguồn tham khảo thực tiễn. "
                "Không dùng kết quả này làm căn cứ pháp lý chính thức."
            ),
        )
    )
    tools.append(
        components.FunctionTool.from_defaults(
            fn=scraper_tool.scrape,
            name="scrape_practical_reference",
            description=(
                "Đọc nội dung một URL thực tiễn đã tìm được. Không dùng nội dung "
                "này để tạo trích dẫn pháp luật chính thức."
            ),
        )
    )
    return tools


def build_llamaindex_tools(
    *,
    query_engine: Any,
    search_tool: DuckDuckGoSearchTool,
    scraper_tool: WebScraperTool,
) -> list[Any]:
    """Build LlamaIndex tool wrappers when LlamaIndex is installed.

    The returned tools are intentionally optional: tests and offline notebooks can
    use the plain Python workflow, while production can pass these tools to a
    LlamaIndex workflow agent such as ReActAgent.
    """

    try:
        from llama_index.core.tools import FunctionTool, QueryEngineTool, ToolMetadata
    except Exception:
        return []

    tools: list[Any] = []
    if query_engine is not None:
        tools.append(
            QueryEngineTool(
                query_engine=query_engine,
                metadata=ToolMetadata(
                    name="vietnamese_labor_law_db",
                    description=(
                        "Tra cứu cơ sở dữ liệu pháp luật lao động Việt Nam chính "
                        "thống. Công cụ này là nguồn duy nhất cho legal_basis."
                    ),
                ),
            )
        )

    tools.append(
        FunctionTool.from_defaults(
            fn=search_tool.search,
            name="search_web_practical_references",
            description=(
                "Tìm bài viết, ví dụ thực tế hoặc nguồn tham khảo thực tiễn. "
                "Không dùng kết quả này làm căn cứ pháp lý chính thức."
            ),
        )
    )
    tools.append(
        FunctionTool.from_defaults(
            fn=scraper_tool.scrape,
            name="scrape_practical_reference",
            description=(
                "Đọc nội dung một URL thực tiễn đã tìm được. Không dùng nội dung "
                "này để tạo trích dẫn pháp luật chính thức."
            ),
        )
    )
    return tools


def _build_react_system_prompt(*, require_legal_basis: bool) -> str:
    legal_basis_rule = (
        "Nếu không tìm được legal_basis từ công cụ pháp lý, hãy trả về JSON với "
        "legal_basis rỗng và limitations giải thích rằng không đủ căn cứ pháp lý."
        if require_legal_basis
        else "Nếu không tìm được legal_basis, vẫn trả lời ở chế độ demo nhưng "
        "phải nêu rõ hạn chế trong limitations."
    )
    prompt = REACT_PROMPT_PATH.read_text(encoding="utf-8")
    return prompt.format(legal_basis_rule=legal_basis_rule)


def _build_react_user_message(*, question: str, require_legal_basis: bool) -> str:
    instruction = (
        "Hãy dùng công cụ pháp lý để lấy legal_basis trước, sau đó có thể dùng "
        "web tools để lấy nguồn thực tiễn hỗ trợ. Trả về JSON hợp lệ theo schema."
    )
    if not require_legal_basis:
        instruction += (
            " Chế độ demo đang bật: nếu legal_basis rỗng, không được trình bày web "
            "references như căn cứ pháp lý chính thức."
        )
    return json.dumps(
        {
            "question": question,
            "instruction": instruction,
        },
        ensure_ascii=False,
    )


def _run_react_agent(agent: Any, user_message: str) -> Any:
    result = agent.run(user_message)
    if inspect.isawaitable(result):
        return _run_coroutine_sync(result)
    return result


def _run_coroutine_sync(awaitable: Any) -> Any:
    result: dict[str, Any] = {}
    error: dict[str, BaseException] = {}

    def runner() -> None:
        try:
            result["value"] = asyncio.run(awaitable)
        except BaseException as exc:  # pragma: no cover - re-raised below
            error["value"] = exc

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join()
    if "value" in error:
        raise error["value"]
    return result.get("value")


def _agent_result_to_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    response = getattr(result, "response", None)
    if response is not None:
        return str(response)
    return str(result)



def _append_limitation(current: str, addition: str) -> str:
    current = str(current or "").strip()
    if not current:
        return addition
    if addition in current:
        return current
    return f"{current} {addition}"
