def hybrid_merge(dense_docs, sparse_docs, k=6):
    seen = set()
    results = []

    for doc in dense_docs + sparse_docs:
        key = doc.page_content[:100]

        if key not in seen:
            seen.add(key)
            results.append(doc)

        if len(results) >= k:
            break

    return results