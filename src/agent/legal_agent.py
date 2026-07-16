import threading
from llama_index.core.tools import ToolOutput
from typing import Any
from src.retrieval.baseline_rag import LegalRAG
from llama_index.core.workflow import Context
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.tools import ToolMetadata, FunctionTool
from ddgs import DDGS
from dotenv import load_dotenv
from bs4 import BeautifulSoup
import asyncio
import requests
import sys
import warnings
import os
# Suppress all warnings before any other imports
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BASE_DIR)

# Suppress Pydantic warnings specifically
os.environ["PYDANTIC_DISABLE_V2_MIGRATION_WARNINGS"] = "1"
warnings.filterwarnings("ignore", module="inspect")


load_dotenv()

# Define Web Search Tool


def search_web(query: str) -> str:
    """
    Tìm kiếm thông tin trực tiếp trên internet bằng DuckDuckGo.
    Dùng khi cần tìm kiếm các tin tức, sự kiện, bài báo thực tế, án lệ hoặc các tranh chấp lao động gần đây.
    LƯU Ý DÀNH CHO BẠN: Hãy sử dụng từ khóa NGẮN GỌN (ví dụ: 'án lệ tranh chấp lao động 2024', 'đình công công ty Pouchen', 'xử phạt vi phạm hợp đồng lao động'). Đừng tìm cả câu dài.
    """
    try:
        query_with_site = f"{query} site:tuoitre.vn"
        print(
            f"\n[Agent Tool - Web Search] Đang tìm kiếm từ khóa: '{query_with_site}'...")
        with DDGS() as ddgs:
            # Lấy 3 kết quả từ báo Tuổi Trẻ để đảm bảo chất lượng tin tức thực tế và giảm tải token
            results = list(ddgs.text(query_with_site,
                           max_results=3, region='vn-vi'))
            if not results:
                print(
                    "[Agent Tool - Web Search] CẢNH BÁO: Không tìm thấy kết quả nào!")
                return "Không tìm thấy kết quả nào trên báo Tuổi Trẻ."

            print(
                f"[Agent Tool - Web Search] Tìm thấy {len(results)} kết quả từ Tuổi Trẻ.")
            formatted_results = []
            for idx, r in enumerate(results):
                formatted_results.append(
                    f"[{idx+1}] Tiêu đề: {r.get('title', '')}\nURL: {r.get('href', '')}\nTóm tắt: {r.get('body', '')}\n"
                )
            return "\n".join(formatted_results)
    except Exception as e:
        print(f"[Agent Tool - Web Search] LỖI: {e}")
        return f"Lỗi khi tìm kiếm web: {e}"

# Define Web Scraper Tool


def scrape_web_page(url: str) -> str:
    """
    Tải và đọc nội dung chi tiết dạng văn bản từ một URL cụ thể trên internet.
    Dùng sau khi tìm kiếm web và cần đọc chi tiết một bài viết để trích xuất thông tin kỹ hơn.
    """
    try:
        print(f"[Agent Tool] Đang cào dữ liệu từ URL: {url}...")
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')

        # Remove unwanted tags
        for element in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            element.decompose()

        text = soup.get_text(separator="\n", strip=True)

        # Limit to prevent context blowout (first 1000 words)
        words = text.split()
        if len(words) > 1000:
            text = " ".join(words[:1000]) + \
                "\n[Nội dung đã bị cắt ngắn do quá dài...]"
        return text
    except Exception as e:
        return f"Lỗi khi tải trang web {url}: {e}"


class _CustomLawTool(FunctionTool):
    """FunctionTool that accepts any input type and reuses an existing LegalRAG instance."""

    def __init__(self, rag_instance, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rag = rag_instance

    def _resolve_input(self, query_str: Any) -> str:
        if hasattr(query_str, "content"):
            return query_str.content
        if hasattr(query_str, "text"):
            return query_str.text
        if not isinstance(query_str, str):
            return str(query_str)
        return query_str

    def call(self, *args: Any, **kwargs: Any) -> ToolOutput:
        input_val = (
            kwargs.get("input_str")
            or kwargs.get("input")
            or (args[0] if args else "")
        )
        query_str = self._resolve_input(input_val)
        if not query_str:
            raw_output = ""
        else:
            result = self._rag.query_engine.query(str(query_str))
            raw_output = str(result) if result else ""
        return ToolOutput(
            content=raw_output,
            tool_name=self.metadata.name,
            raw_input={"input": str(input_val)},
            raw_output=raw_output,
        )


class LegalAgent:
    def __init__(self):
        print("Initializing LegalAgent...")

        # Initialize the underlying RAG system
        self.rag = LegalRAG()

        # 1. Custom tool that flexibly handles ChatMessage inputs and reuses pre-loaded RAG
        self.rag_tool = _CustomLawTool(
            rag_instance=self.rag,
            fn=lambda x: "",
            metadata=ToolMetadata(
                name="vietnamese_labor_law_db",
                description=(
                    "Hữu ích cho việc tra cứu Luật Lao động Việt Nam chính thống từ cơ sở dữ liệu nội bộ. "
                    "Hãy luôn ưu tiên tra cứu cơ sở dữ liệu này trước tiên cho mọi câu hỏi về luật pháp."
                ),
            ),
        )

        # 2. Convert custom python functions to LlamaIndex tools
        self.web_search_tool = FunctionTool.from_defaults(fn=search_web)
        self.web_scrape_tool = FunctionTool.from_defaults(fn=scrape_web_page)

        # Create a dedicated event loop and thread for async operations
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self.loop.run_forever, daemon=True)
        self._thread.start()

        # Initialize the stateful workflow agent inside the dedicated loop
        future = asyncio.run_coroutine_threadsafe(
            self._init_async(), self.loop)
        future.result()  # Wait for initialization to finish

    async def _init_async(self):

        if os.getenv("LEGAL_AGENT", "GoogleGenAI") == "GoogleGenAI":
            # Option A: use Gemini directly instead.
            llm = GoogleGenAI(model="gemini-3.1-flash-lite")
        else:
            # Option B: use an OpenAI-compatible local gateway.
            llm = OpenAILike(
                model=os.getenv("OPENAI_LIKE_MODEL", "cx/gpt-5.4-mini"),
                api_base=os.getenv("OPENAI_LIKE_API_BASE", "http://localhost:20128/v1"),
                api_key=os.getenv("OPENAI_LIKE_API_KEY", ""),
                is_chat_model=True,
                is_function_calling_model=False,
                context_window=int(os.getenv("OPENAI_LIKE_CONTEXT_WINDOW", "128000")),
            )

        
        system_prompt = (
            "Bạn là trợ lý AI chuyên gia hỗ trợ ra quyết định về Luật Lao động Việt Nam.\n"
            "Nhiệm vụ của bạn là giải quyết các thắc mắc/tình huống pháp lý bằng cách kết hợp chặt chẽ giữa Luật và Thực tế.\n\n"
            "QUY TRÌNH SUY NGHĨ VÀ SỬ DỤNG CÔNG CỤ (BẮT BUỘC TUÂN THỦ 100%):\n"
            "Đối với MỌI câu hỏi từ người dùng, bạn PHẢI thực hiện đầy đủ và tuần tự các bước sau:\n"
            "Bước 1: Tra cứu cơ sở dữ liệu luật nội bộ bằng công cụ `vietnamese_labor_law_db` để tìm ra các Điều khoản luật chính xác làm căn cứ pháp lý.\n"
            "Bước 2: Sử dụng công cụ `search_web` tìm kiếm các bài viết, tin tức, án lệ, hoặc vụ việc thực tế liên quan đến các quy định luật đã tìm được ở Bước 1. Điều này giúp kiểm chứng cách luật pháp được áp dụng trong thực tiễn tại Việt Nam.\n"
            "Bước 3: Nếu phát hiện các đường link (URL) bài viết hữu ích từ kết quả tìm kiếm ở Bước 2, bạn có thể gọi công cụ `scrape_web_page` để đọc chi tiết và lấy thêm thông tin kiểm chứng.\n\n"
            "CẤU TRÚC PHẢN HỒI BẮT BUỘC (PHẢI TRÌNH BÀY ĐÚNG 3 KHỐI SAU, KHÔNG ĐƯỢC THIẾU):\n\n"
            "### ⚖️ CƠ SỞ PHÁP LÝ (Legal Basis)\n"
            "[Phần này trình bày rõ các Điều, Khoản của Luật Lao động trích xuất từ `vietnamese_labor_law_db` liên quan đến câu hỏi. Nêu rõ số văn bản và tình trạng hiệu lực nếu có.]\n\n"
            "### 💡 KHUYẾN NGHỊ & LỜI KHUYÊN (Recommendation)\n"
            "[Đưa ra lời khuyên hành động thực tế, cụ thể, dễ hiểu cho người lao động hoặc người sử dụng lao động dựa trên cơ sở pháp lý trên.]\n\n"
            "### 🔗 KIỂM CHỨNG THỰC TẾ (Verification / Case Study)\n"
            "[Trích dẫn các vụ việc tranh chấp, bài báo, tin tức thực tế hoặc hướng dẫn áp dụng thực tế từ kết quả `search_web` / `scrape_web_page`. Bắt buộc phải đính kèm URL link nguồn cụ thể để người dùng kiểm chứng. Nếu không tìm thấy case cụ thể, hãy nêu hướng dẫn áp dụng thực tiễn của cơ quan chức năng hoặc báo chí.]\n\n"
            "Chú ý: Trả lời hoàn toàn bằng tiếng Việt, lịch sự, chính xác và chuyên nghiệp."
        )

        self.agent = ReActAgent(
            tools=[self.rag_tool, self.web_search_tool, self.web_scrape_tool],
            llm=llm,
            system_prompt=system_prompt
        )
        # Initialize context to store chat history (persists across messages)
        self.ctx = Context(self.agent)
        print("LegalAgent initialized successfully!")

    def chat(self, user_message: str):
        """
        Send a message to the agent and get a response synchronously.
        Routes the task to the dedicated asyncio thread.
        """
        future = asyncio.run_coroutine_threadsafe(
            self._chat_async(user_message), self.loop)
        return future.result()

    async def _chat_async(self, user_message: str):
        handler = self.agent.run(user_message, ctx=self.ctx)
        result = await handler
        return result


def load_agent():
    return LegalAgent()


if __name__ == "__main__":
    # Test standalone agent
    try:
        agent = LegalAgent()

        # Test 1: Query requiring DB search
        print("\n=== TEST 1: Direct Law Query ===")
        response = agent.chat("Nghỉ phép năm được tính thế nào?")
        print(f"Agent Response:\n{response}\n")

        # Test 2: Query requiring Web Search (multisource)
        print("\n=== TEST 2: Multi-source / Real-world Query ===")
        response = agent.chat(
            "Vụ việc đình công hoặc tranh chấp lao động nổi bật gần đây ở Việt Nam là gì?")
        print(f"Agent Response:\n{response}\n")

    except Exception as e:
        print(f"Error initializing or running agent: {e}")
