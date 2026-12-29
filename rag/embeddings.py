
import numpy as np
from sentence_transformers import SentenceTransformer


def load_embedding_model(model_name="all-MiniLM-L6-v2"):
    """
    Load the SentenceTransformer embedding model.
    """
    return SentenceTransformer(model_name)


def create_embeddings(
    chunk_records,
    embedding_model,
    batch_size=32
):
    """
    Generate normalized embeddings in batches.

    Returns:
        vectors: float32 NumPy matrix
        successful_records: matching chunk metadata and text
    """

    successful_records = []

    for record in chunk_records:
        text = record.get("text", "")

        if not isinstance(text, str):
            text = str(text)

        text = text.replace("\x00", "")
        text = " ".join(text.split())

        if not text.strip():
            continue

        updated_record = record.copy()
        updated_record["text"] = text

        successful_records.append(updated_record)

    if not successful_records:
        raise ValueError("No valid text chunks were found.")

    texts = [
        record["text"]
        for record in successful_records
    ]

    vectors = embedding_model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    vectors = np.asarray(
        vectors,
        dtype=np.float32
    )

    if vectors.ndim != 2:
        raise ValueError(
            f"Expected 2D embeddings, got shape {vectors.shape}"
        )

    if vectors.shape[0] != len(successful_records):
        raise ValueError(
            "Embedding count does not match chunk count."
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            "Embeddings contain NaN or infinite values."
        )

    return vectors, successful_records
