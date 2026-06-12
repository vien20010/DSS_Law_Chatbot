import streamlit as st
import sys
import os
import re

# Add src to Python path so we can import our modules
sys.path.append(os.path.abspath("."))
from src.agent.legal_agent import load_agent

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

def main():
    st.set_page_config(page_title="Vietnamese Labor Law AI Agent", page_icon="⚖️", layout="wide")
    
    st.title("⚖️ Trợ lý Luật Lao động Việt Nam (Multi-source Agent)")
    st.markdown("Tôi là trợ lý AI Agent. Tôi có thể tra cứu Cơ sở dữ liệu Luật Lao động nội bộ và tìm kiếm tin tức, sự kiện thực tế trên Internet để giải đáp thắc mắc của bạn.")
    
    # Initialize Agent
    agent_wrapper = load_legal_agent()
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("Nhập câu hỏi của bạn về Luật Lao động hoặc vụ việc thực tế..."):
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Display assistant response in chat message container
        with st.chat_message("assistant"):
            if agent_wrapper is None:
                st.error("Hệ thống Agent chưa được khởi tạo thành công. Vui lòng kiểm tra lại cấu hình.")
                response_text = "Lỗi kết nối Agent."
            else:
                with st.spinner('Agent đang suy nghĩ và truy vấn thông tin...'):
                    # Query the Agent
                    response = agent_wrapper.chat(prompt)
                    raw_response_text = getattr(response, "response", response)
                    response_text = clean_assistant_response(raw_response_text)
                    st.markdown(response_text)
                    
                    # Display tool sources/thoughts if any
                    if hasattr(response, 'sources') and response.sources:
                        with st.expander("Nhật ký suy nghĩ & Công cụ đã sử dụng"):
                            for source in response.sources:
                                tool_name = source.tool_name
                                tool_input = source.raw_input
                                st.markdown(f"- **Công cụ:** `{tool_name}`")
                                st.markdown(f"  *Đầu vào:* `{tool_input}`")
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response_text})

if __name__ == "__main__":
    main()
