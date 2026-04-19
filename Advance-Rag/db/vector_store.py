from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.embeddings import get_embeddings

def load_documents():
    paths = [
        "data/documents/book1.pdf",
        "data/documents/book2.pdf",
    ]

    docs = []
    for path in paths:
        docs.extend(PyPDFLoader(path).load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    return splitter.split_documents(docs)

def build_vector_store():
    docs = load_documents()
    embeddings = get_embeddings()

    return FAISS.from_documents(docs, embeddings)