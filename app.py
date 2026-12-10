import streamlit as st

from query import stream_answer_from_llm

st.set_page_config(page_title="German Legal RAG", page_icon="⚖️", layout="centered")

# Sidebar with clear chat button
with st.sidebar:
    st.title("⚖️ Legal Assistant")
    st.caption(
        "Hybrid Search (Dense + BM25) + Cross-Encoder Reranking over German Federal Law."
    )
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("German Law AI Assistant")
st.caption(
    "Ask questions in any language (German is prefered). Follow-up questions are supported."
)


# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input box pinned to the bottom
if prompt := st.chat_input("Ask a legal question"):
    # Collect previous user questions BEFORE appending the current one
    previous_user_questions = [
        m["content"] for m in st.session_state.messages if m["role"] == "user"
    ]

    # Display and store user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and stream assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching German statutes & reranking..."):
            token_gen, sources, rewritten = stream_answer_from_llm(
                query_text=prompt,
                history=previous_user_questions,
            )

        # Real-time streaming output
        full_answer = st.write_stream(token_gen)

        # Expandable block with exact legal sources & search queries
        if len(sources):
            with st.expander("📚 Sources & Search Details"):
                st.markdown(f"**Detected language:** `{rewritten.detected_language}`")
                st.markdown(
                    f"**Primary German query:** `{rewritten.primary_german_query}`"
                )
                st.markdown("**Generated search queries:**")
                for q in rewritten.search_queries:
                    st.markdown(f"- `{q}`")

                st.divider()
                for idx, src in enumerate(sources, start=1):
                    p = src.payload or {}
                    law = (
                        p.get("amtabk")
                        or p.get("book_code")
                        or p.get("kurzue")
                        or "Statute"
                    )
                    sec = p.get("section") or ""
                    title = p.get("title") or ""
                    st.markdown(
                        f"**{idx}. {law} {sec}** — *{title}* (Rerank score: `{src.score:.2f}`)"
                    )
                    st.caption(
                        p.get("text", "")[:500]
                        + ("..." if len(p.get("text", "")) > 500 else "")
                    )

    # Save assistant reply to session history
    st.session_state.messages.append({"role": "assistant", "content": full_answer})
