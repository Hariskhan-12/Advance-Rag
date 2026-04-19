from app.db.vector_store import build_vector_store, load_documents
from app.services.retrieval import HybridRetriever
from app.services.reranker import SimpleReranker
from app.services.generator import generate_answer
from app.graph.rag_graph import build_graph

class RAGService:

    def __init__(self):
        self.vector_store = build_vector_store()
        self.documents = load_documents()

        self.retriever = HybridRetriever(self.vector_store, self.documents)
        self.reranker = SimpleReranker()

        self.graph = build_graph(
            self.retriever,
            self.reranker,
            generate_answer
        )

    def query(self, question: str):
        result = self.graph.invoke({
            "question": question
        })

        return result