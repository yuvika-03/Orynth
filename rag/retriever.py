
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_CANDIDATE_COUNT = 20

_reranker = None


def tokenize(text):
    """Tokenize text while preserving technical terms and acronyms."""
    return text.lower().split()

def build_bm25_index(chunk_records):
    """Build the BM25 index once for a document."""
    tokenized_corpus = [
        tokenize(record.get("text", ""))
        for record in chunk_records
    ]

    return BM25Okapi(tokenized_corpus)

def load_reranker():
    """Load the Cross-Encoder once and reuse it across questions."""
    global _reranker

    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)

    return _reranker


def retrieve_relevant_chunks(
    question,
    embedding_model,
    faiss_index,
    chunk_records,
    top_k=5,
    bm25_index=None,
):
    """
    Hybrid retrieval:
    1. FAISS dense semantic retrieval
    2. BM25 sparse keyword retrieval
    3. Reciprocal Rank Fusion
    4. Cross-Encoder reranking
    """

    if not chunk_records:
        return []

    actual_k = min(top_k, len(chunk_records))
    candidate_k = min(
        len(chunk_records),
        max(actual_k * 4, RERANKER_CANDIDATE_COUNT),
    )

    # 1. Dense retrieval
    question_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    dense_k = min(len(chunk_records), max(candidate_k, 10))

    similarities, dense_indices = faiss_index.search(
        question_vector,
        dense_k,
    )

    dense_results = {}

    for rank, index in enumerate(dense_indices[0], start=1):
        if 0 <= index < len(chunk_records):
            dense_results[int(index)] = {
                "rank": rank,
                "similarity": float(similarities[0][rank - 1]),
            }

    # 2. BM25 retrieval
    if bm25_index is None:
        bm25_index = build_bm25_index(chunk_records)

    tokenized_question = tokenize(question)
    bm25_scores = bm25_index.get_scores(tokenized_question)
    bm25_k = min(len(chunk_records), candidate_k)
    bm25_indices = np.argsort(bm25_scores)[::-1][:bm25_k]
    bm25_results = {}

    for rank, index in enumerate(bm25_indices, start=1):
        bm25_results[int(index)] = {
            "rank": rank,
            "score": float(bm25_scores[index]),
        }

    # 3. Reciprocal Rank Fusion
    rrf_scores = {}
    rrf_constant = 60

    for index, result in dense_results.items():
        rrf_scores[index] = (
            rrf_scores.get(index, 0.0)
            + 1.0 / (rrf_constant + result["rank"])
        )

    for index, result in bm25_results.items():
        rrf_scores[index] = (
            rrf_scores.get(index, 0.0)
            + 1.0 / (rrf_constant + result["rank"])
        )

    candidate_indices = sorted(
        rrf_scores,
        key=lambda index: rrf_scores[index],
        reverse=True,
    )[:candidate_k]

    # 4. Cross-Encoder reranking
    reranker = load_reranker()

    pairs = [
        (question, chunk_records[index].get("text", ""))
        for index in candidate_indices
    ]

    rerank_scores = reranker.predict(
        pairs,
        show_progress_bar=False,
    )

    reranked = sorted(
        zip(candidate_indices, rerank_scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:actual_k]

    # 5. Build final records
    retrieved_records = []

    for rank, (index, rerank_score) in enumerate(reranked, start=1):
        record = chunk_records[index].copy()

        dense_info = dense_results.get(index, {})
        bm25_info = bm25_results.get(index, {})

        record["rank"] = rank
        record["similarity"] = dense_info.get("similarity", 0.0)
        record["dense_similarity"] = dense_info.get("similarity")
        record["bm25_score"] = bm25_info.get("score", 0.0)
        record["rrf_score"] = rrf_scores[index]
        record["rerank_score"] = float(rerank_score)

        retrieved_records.append(record)

    return retrieved_records
