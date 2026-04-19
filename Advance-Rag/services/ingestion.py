from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever


def build_retrievers():

    docs = (
        PyPDFLoader("./data/documents/book1.pdf").load()
        + PyPDFLoader("./data/documents/book2.pdf").load()
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(docs)

    # Dense (FAISS)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    vector_db = FAISS.from_documents(chunks, embeddings)
    dense_retriever = vector_db.as_retriever(search_kwargs={"k": 5})

    # Sparse (BM25)
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 5

    return dense_retriever, bm25