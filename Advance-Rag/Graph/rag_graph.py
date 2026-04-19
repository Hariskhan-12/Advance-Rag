from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_core.documents import Document

class RAGState(TypedDict):
    question: str
    docs: List[Document]
    final_docs: List[Document]
    answer: str


def build_graph(retriever, reranker, generator):

    def retrieve(state: RAGState):
        docs = retriever.hybrid_search(state["question"])
        return {"docs": docs}

    def rerank(state: RAGState):
        final_docs = reranker.rerank(state["question"], state["docs"])
        return {"final_docs": final_docs}

    def generate(state: RAGState):
        answer = generator(state["question"], state["final_docs"])
        return {"answer": answer}

    g = StateGraph(RAGState)

    g.add_node("retrieve", retrieve)
    g.add_node("rerank", rerank)
    g.add_node("generate", generate)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "generate")
    g.add_edge("generate", END)

    return g.compile()