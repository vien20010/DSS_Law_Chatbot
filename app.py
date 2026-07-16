from src.ui.response_parser import parse_agent_response, extract_urls, strip_section_header
from src.agent.legal_agent import load_agent
import streamlit as st
import sys
import os
import re

sys.path.append(os.path.abspath("."))


# Clean up assistant response by removing any leading "assistant:" prefix and extra whitespace
def clean_assistant_response(text) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r"^\s*assistant\s*:\s*", "", text, flags=re.IGNORECASE).strip()

@st.cache_resource
def load_legal_agent():
    try:
        return load_agent()
    except Exception as e:
        st.error(f"Lỗi khởi tạo Agent: {e}")
        return None


SECTION_CONFIG = {
    "legal_basis": {
        "emoji": "⚖️",
        "title": "Cơ sở pháp lý",
        "subtitle": "Legal Basis",
        "color": "#1E88E5",
    },
    "recommendation": {
        "emoji": "💡",
        "title": "Khuyến nghị & Lời khuyên",
        "subtitle": "Recommendation",
        "color": "#2E7D32",
    },
    "verification": {
        "emoji": "🔗",
        "title": "Kiểm chứng thực tế",
        "subtitle": "Verification / Case Study",
        "color": "#E65100",
    },
}


def render_section_block(key: str, content: str):
    config = SECTION_CONFIG[key]
    body = strip_section_header(content) if content else ""
    with st.container():
        st.markdown(
            f"<div style='border-left: 5px solid {config['color']}; "
            f"padding: 0.75rem 1rem; margin: 0.5rem 0; border-radius: 4px; "
            f"background-color: {config['color']}08;'>"
            f"<h4 style='margin: 0 0 0.25rem 0; color: {config['color']};'>"
            f"{config['emoji']} {config['title']}</h4>"
            f"<small style='color: #888;'>{config['subtitle']}</small>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if body:
            st.markdown(body)
            urls = extract_urls(content)
            for url in urls:
                st.markdown(f"🔗 [{url}]({url})")
        else:
            st.info(f"Không có dữ liệu cho phần {config['title']}.")


def extract_thought_traces_from_state(response) -> list[dict]:
    state = getattr(response, "state", None)
    if not state:
        return []
    conversation = getattr(state, "conversation", None)
    if not conversation:
        return []
    messages = getattr(conversation, "messages", [])
    traces = []
    for msg in messages:
        role = str(getattr(msg, "role", ""))
        content = getattr(msg, "content", "")
        additional_kwargs = getattr(msg, "additional_kwargs", {}) or {}
        tool_calls = additional_kwargs.get("tool_calls") or []
        if tool_calls:
            for tc in tool_calls:
                if hasattr(tc, "tool_name"):
                    traces.append({
                        "tool": tc.tool_name,
                        "input": str(getattr(tc, "tool_kwargs", {})),
                        "output": "",
                    })
        if "tool" in role:
            tool_name = additional_kwargs.get(
                "name", "") or additional_kwargs.get("tool_name", "")
            traces.append({
                "tool": tool_name or "Tool",
                "input": "",
                "output": str(content)[:500],
            })
    return traces


def render_thought_process(response):
    traces = extract_thought_traces_from_state(response)
    if not traces:
        tool_outputs = getattr(response, "tool_outputs", None)
        if tool_outputs:
            traces = [
                {
                    "tool": getattr(to, "tool_name", "Tool"),
                    "input": str(getattr(to, "raw_input", "")),
                    "output": str(getattr(to, "raw_output", ""))[:500],
                }
                for to in tool_outputs
            ]
    if traces:
        with st.expander("🧠 Nhật ký suy nghĩ & Công cụ đã sử dụng", expanded=False):
            for tc in traces:
                st.markdown(f"**{tc['tool']}**")
                if tc["input"]:
                    st.markdown(f"*Input:* `{tc['input']}`")
                if tc["output"]:
                    st.code(tc["output"], language="text")
                st.divider()


def render_all_blocks(parsed: dict):
    for key in ["legal_basis", "recommendation", "verification"]:
        render_section_block(key, parsed.get(key, ""))


def sidebar():
    with st.sidebar:
        st.markdown("### ⚖️ DSS Law Chatbot")
        st.markdown("---")
        st.markdown(
            """
**Kiến trúc:** Agentic RAG  
**Model:** Gemini 3.1 Flash Lite  
**Vector DB:** ChromaDB (local)  
**Nguồn luật:** Luật Lao động Việt Nam  
**Nguồn tin tức:** Tuổi Trẻ Online  
"""
        )
        st.markdown("---")
        st.markdown("**Quy trình xử lý:**")
        st.markdown(
            """
1. 🔍 Tra cứu luật nội bộ  
2. 🌐 Tìm kiếm tin tức thực tế  
3. 📖 Đọc chi tiết bài báo  
4. 💬 Tổng hợp câu trả lời  
"""
        )

        if st.button("🗑️ Xóa lịch sử chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def main():
    st.set_page_config(
        page_title="Vietnamese Labor Law AI Agent",
        page_icon="⚖️",
        layout="wide",
    )

    sidebar()

    st.title("⚖️ Trợ lý Luật Lao động Việt Nam")
    st.markdown(
        "Tôi là AI Agent chuyên gia về Luật Lao động. Tôi tra cứu **cơ sở dữ liệu luật nội bộ** "
        "và tìm kiếm **tin tức thực tế** để đưa ra câu trả lời chính xác, có căn cứ pháp lý."
    )

    agent_wrapper = load_legal_agent()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant" and "parsed" in message:
                render_all_blocks(message["parsed"])
            else:
                st.markdown(message["content"])

    if prompt := st.chat_input("Nhập câu hỏi của bạn về Luật Lao động hoặc vụ việc thực tế..."):
        st.chat_message("user").markdown(prompt)

        parsed = {"legal_basis": "", "recommendation": "", "verification": ""}
        with st.chat_message("assistant"):
            if agent_wrapper is None:
                st.error(
                    "Hệ thống Agent chưa được khởi tạo. Vui lòng kiểm tra GOOGLE_API_KEY trong file .env")
                response_text = "Lỗi kết nối Agent."
            else:
                response = None
                with st.status("Agent đang xử lý...", expanded=True) as status:
                    st.write("🧠 Đang suy nghĩ và truy vấn thông tin...")
                    try:
                        response = agent_wrapper.chat(prompt)
                        raw_text = getattr(
                            response, "response", str(response))
                        response_text = str(
                            raw_text) if not isinstance(raw_text, str) else raw_text
                        status.update(label="✅ Hoàn thành!", state="complete")
                    except Exception as e:
                        st.error(f"Lỗi khi gọi Agent: {e}")
                        response_text = f"Xin lỗi, đã xảy ra lỗi: {e}"
                        status.update(label="❌ Thất bại", state="error")

                try:
                    parsed = parse_agent_response(response_text)
                    all_empty = all(
                        not v.strip() for v in parsed.values())
                    if all_empty:
                        st.markdown(response_text)
                    else:
                        render_all_blocks(parsed)
                    if response:
                        render_thought_process(response)
                except Exception as e:
                    st.error(f"Lỗi hiển thị kết quả: {e}")
                    st.markdown(response_text)

        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.messages.append(
            {"role": "assistant", "content": response_text, "parsed": parsed}
        )


if __name__ == "__main__":
    main()
