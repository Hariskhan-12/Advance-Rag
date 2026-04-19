from rank_bm25 import BM25Okapi
import numpy as np

class HybridRetriever:

    def __init__(self, vector_store, documents):
        self.vector_store = vector_store
        self.documents = documents

        self.corpus = [doc.page_content.split() for doc in documents]
        self.bm25 = BM25Okapi(self.corpus)

    def dense_search(self, query, k=5):
        return self.vector_store.similarity_search(query, k=k)

    def sparse_search(self, query, k=5):
        scores = self.bm25.get_scores(query.split())
        top_idx = np.argsort(scores)[::-1][:k]
        return [self.documents[i] for i in top_idx]

    def hybrid_search(self, query, k=5):
        dense_docs = self.dense_search(query, k)
        sparse_docs = self.sparse_search(query, k)

        # merge + deduplicate
        seen = set()
        results = []

        for doc in dense_docs + sparse_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                results.append(doc)

        return results[:k]