
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    extract_text_from_pdf,
    create_chunks,
    create_vector_store,
    retrieve_documents,
    generate_answer
)

load_dotenv()

st.set_page_config(
    page_title="PDF RAG AI Agent",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Intelligent PDF RAG Agent")
st.write("Upload multiple PDFs and chat with your documents.")

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()
# PDF upload
uploaded_files = st.file_uploader(
    "Upload your PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

# Process uploaded PDFs
if uploaded_files:
    st.write("### Uploaded Documents")

    for file in uploaded_files:
        st.write("📄", file.name)

    if st.button("Process PDFs"):

        all_chunks = []

        with st.spinner("Processing your PDFs..."):

            for file in uploaded_files:
                if file.name not in st.session_state.processed_files:
                    file.seek(0)

                    pages = extract_text_from_pdf(file)
                    chunks = create_chunks(pages, file.name)

                    all_chunks.extend(chunks)

                    st.session_state.processed_files.add(file.name)

                

            if all_chunks:
                if st.session_state.vector_store is None:

                    st.session_state.vector_store = create_vector_store(
                        all_chunks
                    )

                else:

                    st.session_state.vector_store.add_documents(
                        all_chunks
                    )
                
                

                st.success(
                    f"Successfully processed {len(uploaded_files)} PDFs!"
                )

            else:
                st.error("No readable text found in the uploaded PDFs.")

# Chat interface
st.subheader("💬 Chat with your PDFs")

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

# Ask questions
question = st.chat_input("Ask something about your PDFs...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    if st.session_state.vector_store is None:

        st.warning("Please upload and process your PDFs first.")

    else:

        with st.chat_message("assistant"):

            with st.spinner("Searching PDFs and generating answer..."):

                relevant_documents = retrieve_documents(
                    st.session_state.vector_store,
                    question
                )
                # Get previous conversation history
                chat_history = ""

                for message in st.session_state.messages[:-1]:
                    chat_history += (
                        f"{message['role']}: "
                        f"{message['content']}\n"
                    )

                # Generate answer using chat history
                answer = generate_answer(
                    question,
                    relevant_documents,
                    chat_history
                )

                

                st.write(answer)

                st.write("### 📚 Sources")

                for doc in relevant_documents:
                    st.caption(
                        f"{doc.metadata['source']} "
                        f"- Page {doc.metadata['page']}"
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })
