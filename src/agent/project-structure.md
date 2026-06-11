# Agent Directory Project Structure

The `src/agent/` directory implements Member 2's Agentic RAG layer for the Vietnamese labor-law decision support system. Its job is to coordinate legal retrieval, optional web evidence gathering, LLM reasoning, and frontend-safe JSON output.

This directory is designed around an Agentic RAG workflow using:

- `LLMClient` as the project-local LLM gateway.
- LlamaIndex tool/agent concepts for wrapping the legal RAG query engine and external tools.
- A strict output schema so the frontend can render the answer safely.

## High-Level Responsibility

The Agent layer should not own document ingestion, vector indexing, or UI rendering. It sits between those layers:

1. Receives a user labor-law question.
2. Retrieves official legal basis from Member 1's retrieval pipeline.
3. Uses web search and scraping only for practical references or real-world examples.
4. Sends the gathered evidence to the LLM with the system prompt.
5. Parses, normalizes, and returns a JSON object for Member 3's frontend.

The legal conclusion must always be grounded in retrieved legal basis. Web sources are supporting practical references only and must not be treated as official law.

## Directory Tree

```text
src/agent/
├── __init__.py
├── agent_workflow.py
├── config.py
├── llm_client.py
├── project-structure.md
├── prompts/
│   └── system_prompt.md
├── schemas/
│   └── output_schema.py
├── tools/
│   ├── __init__.py
│   ├── legal_retrieval_tool.py
│   ├── web_scraper_tool.py
│   └── web_search_tool.py
├── notebooks/
│   └── agent-workflow.ipynb
└── backup/
    ├── legal_agent.py
    └── llm_test.py
```

## File-Level Implementation Details

### `__init__.py`

Package entry point for the Agent module.

Expected public API:

```python
from src.agent.agent_workflow import answer_labor_law_question
```

The frontend or application service layer should import from `src.agent` instead of reaching into internal files directly. This keeps the external API stable even if the internal workflow changes.

### `agent_workflow.py`

Main orchestration file for the Agentic RAG workflow.

This file should implement `answer_labor_law_question(...)`, the main function exported by `__init__.py`.

Recommended responsibility:

1. Load runtime config with `load_config()`.
2. Build or receive an `LLMClient`.
3. Build or receive a legal retrieval adapter.
4. Retrieve official legal basis first.
5. Search the web for practical references when helpful.
6. Scrape selected web pages if more context is needed.
7. Construct messages using `prompts/system_prompt.md`.
8. Call `LLMClient.complete(..., json_mode=True)`.
9. Parse the LLM response as JSON.
10. Validate and normalize with `schemas/output_schema.py`.
11. Return a frontend-safe dictionary.

Recommended function shape:

```python
def answer_labor_law_question(
    question: str,
    *,
    query_engine=None,
    llm_client=None,
) -> dict:
    ...
```

The optional parameters make the workflow easier to test. Production can pass the real LlamaIndex query engine, while tests can pass mock tools.

The workflow should catch tool and LLM failures and return `fallback_response(...)` instead of raising raw exceptions to the UI.

### `config.py`

Central runtime configuration for Agent tools.

Current responsibilities:

- Locate the project root.
- Load local `.env` values.
- Read environment variables.
- Provide `load_config()` for the rest of the Agent layer.

Configuration values used by the Agent layer:

- `API_KEY`: credential for the LLM endpoint.
- `BASE_URL`: chat completion API base URL.
- `MODEL`: model name passed to the LLM provider.
- `LLM_TEMPERATURE`: deterministic reasoning control.
- `LLM_MAX_TOKENS`: maximum LLM output size.
- `WEB_SEARCH_MAX_RESULTS`: number of web search results to consider.
- `SCRAPER_TIMEOUT_SECONDS`: timeout for page fetching.
- `SCRAPER_MAX_CHARS`: maximum scraped text included in the agent context.

Implementation note: `AgentConfig` should define dataclass fields matching the values returned by `load_config()`.

### `llm_client.py`

Small project-local LLM client.

This module isolates the rest of the Agent code from provider-specific HTTP details.

Main classes:

- `LLMClient`: sends chat completion requests to the configured endpoint.
- `LLMClientError`: raised when the request fails or the response is malformed.

`LLMClient.complete(...)` accepts:

- `messages`: chat messages in OpenAI-compatible format.
- `json_mode`: when `True`, requests a JSON object response.
- `max_tokens`: optional per-call override.

The rest of the Agent should call this interface instead of directly using `urllib`, `requests`, OpenRouter, Gemini, or another provider. If the project later switches models, only this file should need significant provider-specific changes.

### `prompts/system_prompt.md`

System prompt for the Agentic RAG coordinator.

The prompt enforces the core legal-safety rules:

- Use retrieved legal basis before legal conclusions.
- Do not invent laws, articles, clauses, dates, or citations.
- Treat web sources as practical references only.
- Separate legal basis, practical references, and recommendations.
- Return valid JSON with the agreed top-level fields.
- Always include a decision-support limitation.

`agent_workflow.py` should load this file at runtime and use it as the system message for the LLM call.

### `schemas/output_schema.py`

Validation and normalization utilities for the final Agent output.

The frontend-facing JSON contract is:

```json
{
  "case_summary": "",
  "legal_issues": [],
  "legal_basis": [],
  "practical_references": [],
  "recommendations": [],
  "limitations": ""
}
```

Important helpers:

- `fallback_response(question, reason)`: creates a safe response when retrieval, parsing, or LLM generation fails.
- `normalize_agent_response(value)`: fills missing fields and normalizes nested list items.
- `is_valid_agent_response(value)`: checks whether a value can be used safely as Agent output.

Nested object shapes:

`legal_basis` item:

```json
{
  "document_name": "",
  "article": "",
  "effective_status": "",
  "excerpt": "",
  "source": ""
}
```

`practical_references` item:

```json
{
  "title": "",
  "url": "",
  "summary": ""
}
```

`recommendations` item:

```json
{
  "option": "",
  "when_to_use": "",
  "suggested_steps": []
}
```

### `tools/__init__.py`

Package marker for Agent tool adapters.

This file can later re-export stable tool classes if other modules need simple imports, for example:

```python
from src.agent.tools import LegalRetrievalAdapter, WebScraperTool
```

### `tools/legal_retrieval_tool.py`

Adapter between Member 1's legal retrieval pipeline and Member 2's Agent workflow.

Main components:

- `QueryEngineProtocol`: minimal interface expected from a retrieval query engine.
- `LegalRetrievalAdapter`: calls the query engine and normalizes results.
- `normalize_legal_result(...)`: maps retrieval metadata into the Agent JSON shape.

Expected query engine behavior:

```python
query_engine.query(question: str, top_k: int = 3) -> list[dict]
```

The adapter supports:

- Real retrieval through `query_engine`.
- Mock retrieval through `mock_results` for tests and notebooks.
- Configurable `top_k`.

This is the only Agent tool allowed to provide official legal basis. The workflow must populate `legal_basis` only from this adapter.

### `tools/web_search_tool.py`

DuckDuckGo search adapter for practical references.

Its purpose is to find web articles, case studies, or practical examples related to the legal issue. These results help the Agent explain real-world application, but they must not be used as official legal authority.

Expected responsibilities:

- Accept a concise search query and result limit.
- Call a search provider.
- Normalize search results into dictionaries containing title, URL, and summary/body.
- Fail gracefully by returning an empty list or structured error result.

Recommended output shape:

```json
{
  "title": "",
  "url": "",
  "summary": ""
}
```

This module is currently a placeholder interface and should be completed before production use.

### `tools/web_scraper_tool.py`

Fetches and extracts readable text from practical-reference URLs.

Main class:

- `WebScraperTool`

Key behavior:

- Accepts only `http` and `https` URLs.
- Fetches HTML with a browser-like user agent.
- Removes noisy tags such as script, style, nav, header, and footer.
- Extracts the page title and readable text.
- Truncates text to `max_chars`.
- Returns a structured success or failure dictionary.

Successful result shape:

```json
{
  "title": "",
  "url": "",
  "content_excerpt": "",
  "status": "success"
}
```

Failed result shape:

```json
{
  "title": "",
  "url": "",
  "content_excerpt": "",
  "status": "failed",
  "error": ""
}
```

The Agent should use scraped text only to summarize practical references, not to create legal citations.

### `notebooks/agent-workflow.ipynb`

Experiment notebook for validating the Agent workflow.

Recommended use:

- Try the end-to-end Agentic RAG flow with mock retrieval.
- Test prompts and JSON output shape.
- Inspect tool outputs before wiring them into the app.
- Demonstrate Member 2 progress during development.

Notebook code should eventually be moved into tested Python modules once stable.

### `backup/`

Reference implementations from earlier experiments.

`backup/legal_agent.py` contains an older LlamaIndex `ReActAgent` implementation using:

- `LegalRAG`
- `QueryEngineTool`
- `FunctionTool`
- DuckDuckGo search
- web scraping
- a stateful LlamaIndex workflow context

`backup/llm_test.py` contains an older standalone LLM smoke test.

These files are useful as design references, but production code should live in the main Agent modules above.

## Agentic RAG Flow

Recommended production flow:

```text
User question
    ↓
answer_labor_law_question()
    ↓
LegalRetrievalAdapter.retrieve()
    ↓
Official legal_basis results
    ↓
DuckDuckGoSearchTool search for practical references
    ↓
WebScraperTool scrape selected URLs
    ↓
LLMClient.complete(json_mode=True)
    ↓
JSON parse
    ↓
normalize_agent_response()
    ↓
Frontend-safe response
```

## LlamaIndex Integration

The Agent directory is intended to work with LlamaIndex in two places.

First, Member 1's retrieval pipeline can expose a LlamaIndex query engine or `QueryEngineTool`. The Agent should depend only on the minimal `query(question, top_k)` behavior through `QueryEngineProtocol`, keeping this layer decoupled from the exact retrieval implementation.

Second, the full Agent can be upgraded to a LlamaIndex workflow agent, such as `ReActAgent`, by wrapping:

- Legal retrieval as a `QueryEngineTool`.
- Web search as a `FunctionTool`.
- Web scraping as a `FunctionTool`.

Even if a LlamaIndex `ReActAgent` is used internally, the public output should still pass through `schemas/output_schema.py` before reaching the frontend.

## Output Contract for the Frontend

The final response must be a Python dictionary that can be serialized to JSON with these top-level fields:

- `case_summary`
- `legal_issues`
- `legal_basis`
- `practical_references`
- `recommendations`
- `limitations`

The frontend should not need to repair missing fields. That is why `normalize_agent_response(...)` should be the final step before returning.

## Error Handling Rules

The Agent should avoid leaking raw exceptions to the frontend.

Recommended behavior:

- Missing API key or LLM failure: return `fallback_response(...)`.
- Legal retrieval returns no results: continue with a limitation explaining weak retrieval.
- Web search fails: continue with legal basis only.
- Web scraping fails for one URL: skip or include a failed practical reference only if useful.
- LLM returns invalid JSON: return `fallback_response(...)`.

## Testing Strategy

Recommended focused tests:

- `normalize_legal_result(...)` maps different retrieval field names correctly.
- `WebScraperTool.scrape(...)` rejects invalid URLs.
- `extract_readable_text(...)` removes noisy HTML and extracts title/text.
- `normalize_agent_response(...)` fills missing fields.
- `answer_labor_law_question(...)` works with `MockLLMClient` and mock legal results.
- LLM invalid JSON produces `fallback_response(...)`.

Tests should use mock search providers, mock fetchers, mock retrieval results, and `x` so they do not require network access.
