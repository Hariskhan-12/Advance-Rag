from app.core.embeddings import get_embeddings
import numpy as np

class SimpleReranker:

    def __init__(self):
        self.embed = get_embeddings()

    def rerank(self, query, docs):
        q_emb = self.embed.embed_query(query)

        scored = []
        for doc in docs:
            d_emb = self.embed.embed_query(doc.page_content[:500])
            score = np.dot(q_emb, d_emb)
            scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        return [doc for doc, _ in scored[:5]]