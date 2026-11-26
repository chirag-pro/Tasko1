
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq


# =====================================
# 1. STREAMLIT PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Tasko",
    page_icon="🤖",
    layout="centered"
)


# =====================================
# 2. LOAD API KEY
# =====================================

# Load local .env file
BASE_DIR = Path(__file__).resolve().parent

load_dotenv(
    dotenv_path=BASE_DIR / ".env",
    override=True
)

api_key = os.getenv("GROQ_API_KEY")

# Load Streamlit Cloud Secrets if available
try:
    cloud_key = st.secrets.get("GROQ_API_KEY")
    if cloud_key:
        api_key = cloud_key
except Exception:
    pass


# Check API key
if not api_key:
    st.error("Groq API key not found!")

    st.info(
        "Please configure GROQ_API_KEY "
        "in your .env file or Streamlit Secrets."
    )

    st.stop()


# =====================================
# 3. INITIALIZE GROQ MODEL
# =====================================

try:

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=api_key,
        temperature=0.7,
        max_retries=2
    )

except Exception as e:

    st.error(f"Model initialization error: {e}")
    st.stop()


# =====================================
# 4. APPLICATION HEADER
# =====================================

st.title("🤖Tasko")

st.caption(
    "Your personal AI assistant powered by LangChain and Groq."
)

st.divider()


# =====================================
# 5. SESSION STATE
# =====================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# =====================================
# 6. SIDEBAR
# =====================================

with st.sidebar:

    st.title("🤖Tasko")

    st.write("Your personal AI assistant")

    st.divider()

    st.subheader("Model Information")

    st.write("**Provider:** Groq")

    st.write("**Model:** GPT-OSS 120B")

    st.write("**Framework:** LangChain")

    st.write("**UI:** Streamlit")

    st.divider()

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# =====================================
# 7. DISPLAY PREVIOUS CHAT
# =====================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =====================================
# 8. USER INPUT
# =====================================

query = st.chat_input("Ask anything...")


if query:

    # Save user message

    st.session_state.messages.append({

        "role": "user",

        "content": query

    })

    # Display user message

    with st.chat_message("user"):

        st.markdown(query)


    # =================================
    # 9. PREPARE CHAT HISTORY
    # =================================

    chat_history = [

        (
            "system",
            "You areTasko, a helpful AI assistant. "
            "Answer clearly and accurately. "
            "Use simple English and practical examples."
        )

    ]

    # Send recent conversation to model

    for message in st.session_state.messages[-20:]:

        if message["role"] == "user":

            chat_history.append(
                ("human", message["content"])
            )

        else:

            chat_history.append(
                ("assistant", message["content"])
            )


    # =================================
    # 10. GENERATE AI RESPONSE
    # =================================

    try:

        with st.chat_message("assistant"):

            with st.spinner("Tasko is thinking..."):

                response = llm.invoke(chat_history)

                answer = response.content

                st.markdown(answer)


        # Save AI response

        st.session_state.messages.append({

            "role": "assistant",

            "content": answer

        })


    except Exception as e:

        error_message = str(e).lower()

        if "401" in error_message or "invalid_api_key" in error_message:

            st.error(
                "Invalid Groq API key. "
                "Please check your API key."
            )

        elif "429" in error_message:

            st.error(
                "Groq API rate limit reached. "
                "Please try again later."
            )

        else:

            st.error(f"Something went wrong: {e}")
