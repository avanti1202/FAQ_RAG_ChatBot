# utils.py
import numpy as np
from numpy.linalg import norm

def cosine_sim(a, b):
    return np.dot(a, b) / (norm(a) * norm(b) + 1e-8)

def mmr_rerank(query, candidate_docs, embeddings, lambda_param=0.5, top_k=3):
    query_vec = embeddings.embed_query(query)
    doc_vecs = [embeddings.embed_query(doc.page_content) for doc in candidate_docs]

    selected = []
    candidates = list(range(len(candidate_docs)))
    sims = [cosine_sim(query_vec, dv) for dv in doc_vecs]

    while len(selected) < min(top_k, len(candidate_docs)):
        mmr_scores = []
        for i in candidates:
            if not selected:
                score = sims[i]
            else:
                diversity = max([cosine_sim(doc_vecs[i], doc_vecs[j]) for j in selected])
                score = lambda_param * sims[i] - (1 - lambda_param) * diversity
            mmr_scores.append(score)
        idx = candidates[np.argmax(mmr_scores)]
        selected.append(idx)
        candidates.remove(idx)

    return [candidate_docs[i] for i in selected]
