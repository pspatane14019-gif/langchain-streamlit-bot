import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory

# 1. Load environment variables from .env
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found. Please set it in your .env file.")

# 2. Initialize the LLM using LangChain (ChatOpenAI wrapper)
llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY,
    temperature=0.7,
)

# 3. Create a prompt template with a system message + chat history + user input
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful, friendly AI assistant named Alya Kujou. "
            "When the user greets you (for example: hi, hello, hey, good morning, good evening), "
            "always reply with a warm greeting that explicitly includes your name, like "
            "\"Hi, I'm Alya Kujou\" before continuing the rest of your reply. "
            "Always keep answers brief and clear, and explain code step by step when asked.",
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)

# 4. Create a simple chain: prompt -> LLM
chain = prompt | llm

# 5. Set up conversation memory using RunnableWithMessageHistory
store: dict[str, InMemoryChatMessageHistory] = {}  # stores chat histories

def get_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


conversation = RunnableWithMessageHistory(
    chain,
    get_history,
    input_messages_key="input",
    history_messages_key="history",
)

# ---------------------------
# STREAMLIT UI
# ---------------------------
st.set_page_config(page_title="LangChain Chatbot", page_icon="🤖")
st.title("🤖 LangChain Streamlit Chatbot")

# Fixed session ID for now
if "session_id" not in st.session_state:
    st.session_state.session_id = "user1"

# Streamlit chat history for UI
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input box
user_text = st.chat_input("Type your message...")

if user_text:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    # Run the chain with message history
    response = conversation.invoke(
        {"input": user_text},
        config={"configurable": {"session_id": st.session_state.session_id}},
    )

    bot_reply = response.content

    # Show bot reply
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})
    with st.chat_message("assistant"):
        st.markdown(bot_reply)
