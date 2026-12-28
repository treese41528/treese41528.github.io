"""
STAT 418 · Chapter 6.2 — Embeddings & Feature Extraction
Script 01: Generating embeddings on your own machine (single, batch, what the model reads).

Backs the §6.2 "Generating embeddings" slide. Demonstrates:
  - embedder.encode(text)            -> one dense vector (a NumPy array),
  - embedder.encode([t1, t2, ...])   -> one row per text, processed in batches,
  - the two properties that matter in practice: the model reads at most 512
    tokens per text (anything longer is dropped without warning), and its
    vectors have length 1.

Embeddings are computed locally with a small open-weight model
(BAAI/bge-small-en-v1.5: 384 dimensions, 33 million parameters). GenAI Studio's
API has no embeddings endpoint, so nothing here needs an API key; after the
one-time download of the model weights (about 130 MB) nothing needs a network
connection either.

Unlike chat, embeddings are deterministic for a given text + model. The dimension
is a property of the model, so check embedding.shape when you switch models.

Prereqs: pip install -r ../requirements.txt
Run:     python 01_generate.py
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def single(embedder: SentenceTransformer) -> None:
    print("--- single embedding ---")
    embedding = embedder.encode(
        "Statistical significance measures the probability of observing data "
        "this extreme under the null hypothesis."
    )
    print(f"Type: {type(embedding).__name__}")
    print(f"Shape: {embedding.shape}")
    print(f"First 5 values: {embedding[:5].round(4)}")


def batch(embedder: SentenceTransformer) -> np.ndarray:
    print("\n--- batch embedding (one call, one row per text) ---")
    texts = [
        "The mean is sensitive to outliers.",
        "The median is robust to extreme values.",
        "Bootstrap resampling estimates the sampling distribution.",
        "Neural networks learn hierarchical representations.",
        "The recipe calls for two cups of flour.",
    ]
    embeddings = embedder.encode(texts)
    print(f"Number of embeddings: {len(embeddings)}")
    print(f"Each has {embeddings.shape[1]} dimensions")
    return embeddings


def what_the_model_reads(embedder: SentenceTransformer, embeddings: np.ndarray) -> None:
    print("\n--- what the model reads ---")
    print(f"Reads at most {embedder.max_seq_length} tokens per text")
    print(f"Length (norm) of each vector: {np.linalg.norm(embeddings, axis=1).round(3)}")

    # Text past the limit is dropped without warning, so the embedding of a long
    # document reflects only its beginning. This is why long documents are
    # chunked before they are embedded (Section 6.3).
    sentence = "The bootstrap resamples the data with replacement. "
    long_doc = sentence * 400           # far past the limit
    first_part = sentence * 80          # already past the limit
    same = np.allclose(embedder.encode(long_doc), embedder.encode(first_part), atol=1e-4)
    print(f"Long document and its first part get the same embedding: {same}")


def main() -> None:
    embedder = SentenceTransformer(EMBED_MODEL)
    single(embedder)
    embeddings = batch(embedder)
    what_the_model_reads(embedder, embeddings)


if __name__ == "__main__":
    main()
