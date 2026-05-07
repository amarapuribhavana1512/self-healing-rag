import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from nodes import load_vectorstore, load_embeddings
from rag_graph import run_rag_graph

load_dotenv()

st.set_page_config(
    page_title="Self-Healing RAG",
    page_icon="🔄",
    layout="wide"
)

st.title("🔄 Self-Healing RAG Pipeline")
st.markdown("### RAG that critiques itself and retries!")

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("Settings")
    max_retries = st.slider("Max Retries", 1, 3, 2)
    st.divider()
    st.write("**How it works:**")
    st.write("1. RETRIEVE - Search docs")
    st.write("2. GENERATE - Create answer")
    st.write("3. CRITIQUE - Check quality")
    st.write("4. Good? Return. Bad? Retry!")

col1, col2 = st.columns([1, 2])

with col1:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose PDF", type=["pdf"])

    if uploaded_file:
        st.success(f"File: {uploaded_file.name}")

        if not st.session_state.pdf_processed:
            if st.button("Process PDF", type="primary"):
                with st.spinner("Processing..."):
                    try:
                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix=".pdf"
                        ) as tmp:
                            tmp.write(uploaded_file.getvalue())
                            tmp_path = tmp.name

                        st.info("Reading PDF...")
                        loader = PyPDFLoader(tmp_path)
                        documents = loader.load()
                        st.success(f"Read {len(documents)} pages!")

                        st.info("Splitting chunks...")
                        splitter = RecursiveCharacterTextSplitter(
                            chunk_size=1000,
                            chunk_overlap=200
                        )
                        chunks = splitter.split_documents(documents)
                        st.success(f"Created {len(chunks)} chunks!")

                        st.info("Creating embeddings...")
                        embeddings = load_embeddings()

                        st.info("Storing in FAISS...")
                        vectorstore = FAISS.from_documents(
                            documents=chunks,
                            embedding=embeddings
                        )

                        load_vectorstore(vectorstore)
                        st.session_state.pdf_processed = True
                        os.unlink(tmp_path)
                        st.success("Ready! Ask questions!")

                    except Exception as e:
                        st.error(f"Error: {str(e)}")

    if st.session_state.pdf_processed:
        st.success("Document ready!")
        if st.button("Upload New PDF"):
            st.session_state.pdf_processed = False
            st.session_state.chat_history = []
            st.rerun()

with col2:
    st.header("Self-Healing Chat")

    if not st.session_state.pdf_processed:
        st.info("Upload and process a PDF first!")
    else:
        for chat in st.session_state.chat_history:
            st.chat_message("user").write(chat["question"])
            with st.chat_message("assistant"):
                st.write(chat["answer"])
                with st.expander("View Self-Healing Journey"):
                    for step in chat["steps"]:
                        st.write(step)
                    if chat.get("retries", 0) > 0:
                        st.warning(f"System retried {chat['retries']} time(s)")
                    else:
                        st.success("Answer approved on first attempt!")

        question = st.chat_input("Ask anything about your document...")

        if question:
            st.chat_message("user").write(question)
            with st.spinner("Self-Healing RAG is working..."):
                try:
                    result = run_rag_graph(
                        question=question,
                        max_retries=max_retries
                    )

                    with st.chat_message("assistant"):
                        st.write(result["final_answer"])
                        with st.expander("View Self-Healing Journey", expanded=True):
                            for step in result["steps"]:
                                st.write(step)
                            retries = result["retry_count"]
                            if retries > 0:
                                st.warning(f"System retried {retries} time(s)")
                            else:
                                st.success("Answer approved on first attempt!")
                            if result.get("critique"):
                                st.info(f"Critic verdict:\n{result['critique']}")

                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": result["final_answer"],
                        "steps": result["steps"],
                        "retries": result["retry_count"]
                    })

                except Exception as e:
                    st.error(f"Error: {str(e)}")