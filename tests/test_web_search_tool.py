import unittest

from src.agent.tools.web_search_tool import (
    DuckDuckGoSearchTool,
    _parse_duckduckgo_html,
)


class DuckDuckGoSearchToolTest(unittest.TestCase):
    def test_parse_lite_results(self):
        body = """
        <tr>
          <td>
            <a rel="nofollow"
               href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Farticle&amp;rut=abc"
               class='result-link'>Example <b>Title</b></a>
          </td>
        </tr>
        <tr>
          <td class='result-snippet'>
            Short <b>summary</b> text.
          </td>
        </tr>
        """

        self.assertEqual(
            _parse_duckduckgo_html(body, 1),
            [
                {
                    "title": "Example Title",
                    "url": "https://example.com/article",
                    "summary": "Short summary text.",
                }
            ],
        )

    def test_parse_legacy_html_results(self):
        body = """
        <a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.org">
          Legacy Title
        </a>
        <a class="result__snippet">Legacy summary.</a>
        """

        self.assertEqual(
            _parse_duckduckgo_html(body, 1),
            [
                {
                    "title": "Legacy Title",
                    "url": "https://example.org",
                    "summary": "Legacy summary.",
                }
            ],
        )

    def test_search_records_provider_errors(self):
        def broken_provider(query, limit):
            raise RuntimeError("search backend unavailable")

        tool = DuckDuckGoSearchTool(provider=broken_provider)

        self.assertEqual(tool.search("nghi phep nam"), [])
        self.assertEqual(
            tool.last_error,
            "RuntimeError: search backend unavailable",
        )
        self.assertEqual(tool.last_warning, "")


if __name__ == "__main__":
    unittest.main()
