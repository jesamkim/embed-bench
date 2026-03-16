"""STS and Retrieval scoring metrics."""

import numpy as np
from scipy import stats


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.sum(a_norm * b_norm, axis=1)


def cosine_similarity_matrix(queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    q_norm = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    d_norm = docs / np.linalg.norm(docs, axis=1, keepdims=True)
    return q_norm @ d_norm.T


def score_sts(embeddings_a, embeddings_b, gold_scores):
    pred_scores = cosine_similarity(embeddings_a, embeddings_b)
    gold = np.array(gold_scores)
    spearman = stats.spearmanr(pred_scores, gold)
    pearson = stats.pearsonr(pred_scores, gold)
    return {
        "spearman_correlation": round(float(spearman.statistic), 4),
        "spearman_pvalue": float(spearman.pvalue),
        "pearson_correlation": round(float(pearson.statistic), 4),
        "pearson_pvalue": float(pearson.pvalue),
        "num_pairs": len(gold_scores),
    }


def _ndcg_at_k(relevances, k):
    rel = relevances[:k]
    dcg = np.sum(rel / np.log2(np.arange(2, len(rel) + 2)))
    ideal = np.sort(relevances)[::-1][:k]
    idcg = np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2)))
    return float(dcg / idcg) if idcg > 0 else 0.0


def _mrr_at_k(relevances, k):
    for i, rel in enumerate(relevances[:k]):
        if rel > 0:
            return 1.0 / (i + 1)
    return 0.0


def _recall_at_k(relevances, k, total_relevant):
    if total_relevant == 0:
        return 0.0
    return float(np.sum(relevances[:k] > 0)) / total_relevant


def score_retrieval(query_embeddings, doc_embeddings, relevance_map, k=10):
    sim_matrix = cosine_similarity_matrix(query_embeddings, doc_embeddings)
    ranked_indices = np.argsort(-sim_matrix, axis=1)

    ndcg_scores = []
    mrr_scores = []
    recall_scores = []

    for i, relevant_docs in enumerate(relevance_map):
        relevant_set = set(relevant_docs)
        ranked = ranked_indices[i]
        relevances = np.array([1.0 if int(idx) in relevant_set else 0.0 for idx in ranked])
        ndcg_scores.append(_ndcg_at_k(relevances, k))
        mrr_scores.append(_mrr_at_k(relevances, k))
        recall_scores.append(_recall_at_k(relevances, k, len(relevant_set)))

    return {
        f"ndcg@{k}": round(float(np.mean(ndcg_scores)), 4),
        f"mrr@{k}": round(float(np.mean(mrr_scores)), 4),
        f"recall@{k}": round(float(np.mean(recall_scores)), 4),
        "num_queries": len(relevance_map),
        "num_docs": doc_embeddings.shape[0],
    }
