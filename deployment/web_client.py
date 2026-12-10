import json
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8998/v1/chat/completions"

st.set_page_config(
    page_title="MiniMind LLM",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 MiniMind LLM")
st.caption("PyTorch Pretraining + Full SFT + LoRA Rank 8")

with st.sidebar:
    st.header("模型配置")
    st.success("Full SFT + LoRA")
    st.caption("Base: full_sft_768.pth")
    st.caption("Adapter: lora_pipeline_768.pth")
    temperature = st.slider("Temperature", 0.0, 1.2, 0.7, 0.1)
    max_tokens = st.slider("Max Tokens", 64, 1024, 512, 64)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("给 MiniMind 发送消息..."):
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        answer = ""

        payload = {
            "model": "minimind",
            "messages": st.session_state.messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True
        }

        try:
            with requests.post(
                API_URL,
                json=payload,
                stream=True,
                timeout=(10, 180)
            ) as response:
                response.raise_for_status()

                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue

                    if isinstance(line, bytes):
                        line = line.decode("utf-8")

                    if not line.startswith("data:"):
                        continue

                    data = line[5:].strip()

                    if data == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0].get("delta", {})
                        content = delta.get("content", "")
                        answer += content
                        placeholder.markdown(answer + "▌")
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue

            placeholder.markdown(answer or "模型没有返回文本。")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except requests.RequestException as e:
            st.error(f"API 请求失败：{e}")
