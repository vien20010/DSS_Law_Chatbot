import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.agent import agent_workflow
from src.agent.agent_workflow import (
    _LlamaIndexReactComponents,
    answer_labor_law_question_react,
    build_llamaindex_react_tools,
)
from src.agent.tools.legal_retrieval_tool import LegalRetrievalAdapter
from src.agent.tools.web_scraper_tool import WebScraperTool
from src.agent.tools.web_search_tool import DuckDuckGoSearchTool


VALID_RESPONSE = {
    "case_summary": "Người lao động hỏi về nghỉ phép năm.",
    "legal_issues": ["Quyền nghỉ hằng năm"],
    "legal_basis": [
        {
            "document_name": "Bộ luật Lao động",
            "article": "Điều 113",
            "effective_status": "Còn hiệu lực",
            "excerpt": "Người lao động được nghỉ hằng năm.",
            "source": "Bộ luật Lao động 2019",
        }
    ],
    "practical_references": [
        {
            "title": "Hướng dẫn nghỉ phép năm",
            "url": "https://example.com/nghi-phep",
            "summary": "Ví dụ thực tiễn về nghỉ phép năm.",
        }
    ],
    "recommendations": [
        {
            "option": "Kiểm tra hợp đồng và thâm niên",
            "when_to_use": "Khi muốn tính số ngày phép.",
            "suggested_steps": ["Đối chiếu hợp đồng", "Tra cứu ngày làm việc"],
        }
    ],
    "limitations": "Thông tin chỉ hỗ trợ ra quyết định.",
}


class DummyFunctionTool:
    @classmethod
    def from_defaults(cls, *, fn, name, description):
        return {
            "kind": "function",
            "fn": fn,
            "name": name,
            "description": description,
        }


class DummyQueryEngineTool:
    def __init__(self, *, query_engine, metadata):
        self.query_engine = query_engine
        self.metadata = metadata


class DummyToolMetadata:
    def __init__(self, *, name, description):
        self.name = name
        self.description = description


class DummyOpenAILike:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class DummyReActAgent:
    response_text = json.dumps(VALID_RESPONSE, ensure_ascii=False)
    created = []

    def __init__(self, *, tools, llm, system_prompt):
        self.tools = tools
        self.llm = llm
        self.system_prompt = system_prompt
        self.__class__.created.append(self)

    def run(self, user_message):
        self.user_message = user_message
        return SimpleNamespace(response=self.response_text)


def dummy_components():
    return _LlamaIndexReactComponents(
        FunctionTool=DummyFunctionTool,
        QueryEngineTool=DummyQueryEngineTool,
        ToolMetadata=DummyToolMetadata,
        ReActAgent=DummyReActAgent,
        OpenAILike=DummyOpenAILike,
    )


class ReActWorkflowTest(unittest.TestCase):
    def setUp(self):
        DummyReActAgent.response_text = json.dumps(VALID_RESPONSE, ensure_ascii=False)
        DummyReActAgent.created = []

    def test_empty_question_returns_fallback(self):
        response = answer_labor_law_question_react("   ")

        self.assertEqual(response["case_summary"], "No user question was provided.")
        self.assertEqual(response["legal_basis"], [])

    def test_missing_llamaindex_dependency_returns_fallback(self):
        with patch.object(
            agent_workflow,
            "_load_llamaindex_react_components",
            side_effect=ImportError("No module named 'llama_index'"),
        ):
            response = answer_labor_law_question_react("Nghỉ phép năm thế nào?")

        self.assertIn("LlamaIndex ReAct dependencies are unavailable", response["limitations"])

    def test_mocked_react_agent_valid_json_is_normalized(self):
        with patch.object(
            agent_workflow,
            "_load_llamaindex_react_components",
            return_value=dummy_components(),
        ):
            response = answer_labor_law_question_react(
                "Nghỉ phép năm thế nào?",
                llm=object(),
                legal_retrieval_adapter=LegalRetrievalAdapter(mock_results=[]),
                web_search_tool=DuckDuckGoSearchTool(provider=lambda q, n: []),
                web_scraper_tool=WebScraperTool(),
            )

        self.assertEqual(response["case_summary"], VALID_RESPONSE["case_summary"])
        self.assertEqual(response["legal_basis"][0]["article"], "Điều 113")
        self.assertEqual(response["recommendations"][0]["suggested_steps"][0], "Đối chiếu hợp đồng")

    def test_invalid_react_json_returns_fallback(self):
        DummyReActAgent.response_text = "not json"
        with patch.object(
            agent_workflow,
            "_load_llamaindex_react_components",
            return_value=dummy_components(),
        ):
            response = answer_labor_law_question_react(
                "Nghỉ phép năm thế nào?",
                llm=object(),
            )

        self.assertIn("ReActAgent returned invalid JSON", response["limitations"])

    def test_require_legal_basis_rejects_empty_legal_basis(self):
        payload = {**VALID_RESPONSE, "legal_basis": []}
        DummyReActAgent.response_text = json.dumps(payload, ensure_ascii=False)
        with patch.object(
            agent_workflow,
            "_load_llamaindex_react_components",
            return_value=dummy_components(),
        ):
            response = answer_labor_law_question_react(
                "Nghỉ phép năm thế nào?",
                llm=object(),
                require_legal_basis=True,
            )

        self.assertEqual(response["legal_basis"], [])
        self.assertIn("No legal basis was retrieved", response["limitations"])

    def test_demo_mode_allows_empty_legal_basis_with_limitation(self):
        payload = {**VALID_RESPONSE, "legal_basis": []}
        DummyReActAgent.response_text = json.dumps(payload, ensure_ascii=False)
        with patch.object(
            agent_workflow,
            "_load_llamaindex_react_components",
            return_value=dummy_components(),
        ):
            response = answer_labor_law_question_react(
                "Nghỉ phép năm thế nào?",
                llm=object(),
                require_legal_basis=False,
            )

        self.assertEqual(response["legal_basis"], [])
        self.assertIn("Demo mode", response["limitations"])

    def test_react_tools_include_both_legal_tools_when_query_engine_exists(self):
        tools = build_llamaindex_react_tools(
            query_engine=object(),
            legal_retrieval_adapter=LegalRetrievalAdapter(
                mock_results=[{"document_name": "Doc", "article": "Điều 1"}]
            ),
            search_tool=DuckDuckGoSearchTool(provider=lambda q, n: []),
            scraper_tool=WebScraperTool(),
            components=dummy_components(),
        )

        names = [
            tool.metadata.name if isinstance(tool, DummyQueryEngineTool) else tool["name"]
            for tool in tools
        ]
        self.assertEqual(names[0], "vietnamese_labor_law_db")
        self.assertIn("retrieve_structured_legal_basis", names)
        self.assertIn("search_web_practical_references", names)
        self.assertIn("scrape_practical_reference", names)

    def test_react_tools_include_only_structured_legal_tool_without_query_engine(self):
        tools = build_llamaindex_react_tools(
            query_engine=None,
            legal_retrieval_adapter=LegalRetrievalAdapter(mock_results=[]),
            search_tool=DuckDuckGoSearchTool(provider=lambda q, n: []),
            scraper_tool=WebScraperTool(),
            components=dummy_components(),
        )

        names = [tool["name"] for tool in tools]
        self.assertNotIn("vietnamese_labor_law_db", names)
        self.assertEqual(names[0], "retrieve_structured_legal_basis")


if __name__ == "__main__":
    unittest.main()
