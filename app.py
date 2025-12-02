import os
import tempfile
from rag_p import RAGProcessor
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama
import streamlit as st
from data_loader import DataLoader

llm = ChatOllama(model="llama3")
embeddings = OllamaEmbeddings(model="llama3")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

# App title
st.set_page_config(page_title="RAG Document QA App", layout="wide")
st.title("Document Question Answering with RAG")

# Initialize RAG Processor
if "rag" not in st.session_state:
    st.session_state.rag = RAGProcessor(llm, embeddings, text_splitter)

# Sidebar for file upload
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a file", type=["pdf", "txt", "docx", "csv"])

    if uploaded_file is not None:
        suffix = os.path.splitext(uploaded_file.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        try:
            with st.spinner("Processing document..."):
                st.session_state.rag.process_file(tmp_file_path)
            st.success("Document processed and added to vector store.")
        except Exception as e:
            st.error(f"Error processing document: {e}")
        finally:
            os.unlink(tmp_file_path)

# Main interface for question answering
st.subheader("Ask a Question")
question = st.text_input("Enter your question here:")

if question:
    with st.spinner("Getting answer..."):
        answer = st.session_state.rag.query(question)
    st.write("**Answer:**")
    st.markdown(answer)