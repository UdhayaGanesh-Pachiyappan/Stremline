
import os
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_tavily import TavilySearch

# Load environment variables
load_dotenv()

groq_key = os.getenv("GRK_API_KEY")
tavily_key = os.getenv("TAVILY_API_KEY")

tavily_key = os.getenv("TAVILY_API_KEY")

print("Tavily key loaded:", bool(tavily_key))
print("Tavily key length:", len(tavily_key) if tavily_key else 0)

# Streamlit page configuration
st.set_page_config(
    page_title="Udhay AI Web Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Udhay AI Web Chatbot")
st.caption("Powered by Groq, LangChain and Tavily")

# Check API keys
if not groq_key:
    st.error("GRK_API_KEY is missing in .env")
    st.stop()

# Initialize Groq model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.1,
    api_key=groq_key
)

parser = StrOutputParser()

# Sidebar
with st.sidebar:
    st.header("Settings")

    use_search = st.toggle(
        "Search web for latest information",
        value=True
    )

    st.write("Model: GPT-OSS 20B")
    st.write("Provider: Groq")

    if use_search:
        st.success("Web search enabled")
    else:
        st.info("Using model knowledge only")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# Initialize conversation
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_input = st.chat_input("Ask me anything...")

if user_input:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Search web if enabled
    web_context = ""
    sources = []

    if use_search and tavily_key:

        try:
            is_news = any(
                word in user_input.lower()
                for word in ["news", "latest", "today", "recent", "breaking"]
            )

            search_tool = TavilySearch(
                max_results=5,
                topic="news" if is_news else "general",
                time_range="day" if is_news else None
            )

            with st.spinner("Searching the web..."):
                search_result = search_tool.invoke({
                    "query": user_input
                })

            for i, item in enumerate(
                search_result.get("results", []), start=1
            ):
                title = item.get("title", "")
                url = item.get("url", "")
                content = item.get("content", "")

                web_context += (
                    f"\nSource [{i}]: {title}\n"
                    f"URL: {url}\n"
                    f"Information: {content}\n"
                )

                sources.append({
                    "title": title,
                    "url": url
                })

        except Exception as e:
            st.warning(f"Web search failed: {e}")

    elif use_search and not tavily_key:
        st.warning("TAVILY_API_KEY missing. Answering without web search.")

    # Build conversation history
    history = []

    for message in st.session_state.messages[:-1]:
        role = "human" if message["role"] == "user" else "ai"
        history.append((role, message["content"]))

    # Prompt template
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a helpful AI assistant.

            Answer accurately and concisely.

            When web search results are provided:
            - Use them for current information.
            - Prefer recent and relevant information.
            - Do not invent facts.
            - Include source references such as [1], [2].
            - If information is insufficient, say so.

            Web search results:
            {web_context}
            """
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}")
    ])

    # Create LangChain chain
    chain = prompt | llm | parser

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Generating response..."):

            try:
                response = st.write_stream(
                    chain.stream({
                        "history": history,
                        "question": user_input,
                        "web_context": web_context
                    })
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

                # Display source links
                if sources:
                    with st.expander("🌐 Web sources"):
                        for source in sources:
                            st.markdown(
                                f"- [{source['title']}]({source['url']})"
                            )

            except Exception as e:
                st.error(f"Error generating response: {e}")
