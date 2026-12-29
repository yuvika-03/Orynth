
import re

import numpy as np
from rank_bm25 import BM25Okapi


# Preserve technical terms, acronyms, numbers, and common compound terms.
TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:[._+-][a-z0-9]+)*",
    re.IGNORECASE,
)


def tokenize(text):
    """
    Normalize text for BM25 keyword retrieval.

    Preserves technical terms such as:
    PI-DAUNet, TV-IRLS, 30x30, 421-measurement,
    F1-score, and U-Net.
    """
    if not text:
        return []

    return TOKEN_PATTERN.findall(text.lower())

def build_bm25_index(chunk_records):
    """Build a BM25 index once for a document's chunk corpus."""
    tokenized_corpus = [
        tokenize(record.get("text", ""))
        for record in chunk_records
    ]

    if not tokenized_corpus:
        return None

    return BM25Okapi(tokenized_corpus)

def retrieve_relevant_chunks(
    question,
    embedding_model,
    faiss_index,
    chunk_records,
    top_k=5,
    candidate_multiplier=3,
    min_candidates=15,
    rrf_constant=60,
    bm25_index=None,
):
    """
    Hybrid retrieval using:
    1. FAISS dense semantic search
    2. BM25 keyword search
    3. Reciprocal Rank Fusion

    Returns top-ranked chunk records while preserving
    compatibility with the existing generator and UI.
    """

    if not chunk_records:
        return []

    actual_k = min(top_k, len(chunk_records))

    # Retrieve a broader pool before final ranking.
    candidate_k = min(
        len(chunk_records),
        max(actual_k * candidate_multiplier, min_candidates),
    )

    # -------------------------------------------------
    # 1. DENSE RETRIEVAL - FAISS
    # -------------------------------------------------

    question_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    similarities, dense_indices = faiss_index.search(
        question_vector,
        candidate_k,
    )

    dense_results = {}

    for rank, index in enumerate(dense_indices[0], start=1):
        if index < 0 or index >= len(chunk_records):
            continue

        dense_results[int(index)] = {
            "rank": rank,
            "similarity": float(similarities[0][rank - 1]),
        }

    # -------------------------------------------------
    # 2. SPARSE RETRIEVAL - BM25
    # -------------------------------------------------
   
    if bm25_index is None:
        bm25_index = build_bm25_index(chunk_records)

    if bm25_index is None:
        bm25_scores = np.zeros(len(chunk_records))
    else:
        tokenized_question = tokenize(question)
        bm25_scores = bm25_index.get_scores(tokenized_question)

    bm25_indices = np.argsort(bm25_scores)[::-1][:candidate_k]

    bm25_results = {}

    for rank, index in enumerate(bm25_indices, start=1):
        bm25_results[int(index)] = {
            "rank": rank,
            "score": float(bm25_scores[index]),
        }
    # -------------------------------------------------
    # 3. RECIPROCAL RANK FUSION
    # -------------------------------------------------

    rrf_scores = {}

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

    ranked_indices = sorted(
        rrf_scores.keys(),
        key=lambda index: rrf_scores[index],
        reverse=True,
    )[:actual_k]

    # -------------------------------------------------
    # 4. BUILD FINAL RECORDS
    # -------------------------------------------------

    retrieved_records = []

    for rank, index in enumerate(ranked_indices, start=1):
        record = chunk_records[index].copy()

        dense_info = dense_results.get(index, {})
        bm25_info = bm25_results.get(index, {})

        record["rank"] = rank

        # Preserve compatibility with the current UI.
        record["similarity"] = dense_info.get("similarity", 0.0)
        record["dense_similarity"] = dense_info.get("similarity")
        record["bm25_score"] = bm25_info.get("score", 0.0)
        record["rrf_score"] = rrf_scores[index]

        retrieved_records.append(record)

    return retrieved_records
