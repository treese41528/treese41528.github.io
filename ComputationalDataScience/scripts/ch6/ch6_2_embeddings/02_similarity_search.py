"""
STAT 418 · Chapter 6.2 — Embeddings & Feature Extraction
Script 02: Similarity search — cosine similarity, a pairwise similarity matrix,
and nearest-neighbor retrieval (the core idea behind RAG, §6.5).

Demonstrates: cosine similarity from its definition, the shortcut that a dot
product is enough when vectors have length 1, ranking a word list against one
word, a pairwise similarity matrix (E @ E.T), and ranking a corpus against a
query.

Embeddings are computed locally with BAAI/bge-small-en-v1.5 (see 01_generate.py);
no API key is needed.

Prereqs / run: see 01_generate.py.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def cosine_sim(a, b) -> float:
    """Cosine of the angle between two vectors: dot(a, b) / (|a| |b|)."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def pairwise_examples(embedder: SentenceTransformer) -> None:
    print("--- cosine similarity ---")
    e1 = embedder.encode("The mean is sensitive to outliers.")
    e2 = embedder.encode("The average is affected by extreme values.")
    e3 = embedder.encode("The recipe calls for two cups of flour.")
    print(f"mean vs. average: {cosine_sim(e1, e2):.4f}   (from the definition)")
    print(f"mean vs. recipe:  {cosine_sim(e1, e3):.4f}   (from the definition)")
    # These vectors have length 1, so the dot product alone gives the same number.
    print(f"mean vs. average: {float(e1 @ e2):.4f}   (dot product only)")


def word_ranking(embedder: SentenceTransformer) -> None:
    """Rank a small vocabulary by similarity to one word. Read the ORDER, not the
    values: unrelated words score about 0.5 with this model, not 0. The order is
    a signal, not a guarantee - compare the two anchors below."""
    words = {"cat": "animal", "dog": "animal", "fish": "animal",
             "apple": "fruit", "banana": "fruit", "grape": "fruit",
             "mean": "stat", "median": "stat", "variance": "stat"}
    names = list(words)
    E = embedder.encode(names)
    for anchor in ("dog", "cat"):
        print(f"\n--- rank words by cosine similarity to '{anchor}' ---")
        sims = E @ E[names.index(anchor)]
        for i in np.argsort(sims)[::-1]:
            if names[i] != anchor:
                print(f"  {sims[i]:.2f}  {names[i]:<9} ({words[names[i]]})")


def similarity_matrix(embedder: SentenceTransformer) -> None:
    print("\n--- pairwise similarity matrix ---")
    texts = ["machine learning", "deep learning", "neural network",
             "linear regression", "banana split", "ice cream"]
    E = embedder.encode(texts)          # (6, 384), one unit-length row per text
    sim = E @ E.T                       # all pairwise dot products = cosine similarities
    for label, row in zip(texts, np.round(sim, 2)):
        print(f"  {label:>18}  {row}")


def nearest_neighbor(embedder: SentenceTransformer) -> None:
    print("\n--- nearest-neighbor search ---")
    corpus = [
        "The bootstrap resamples data with replacement to estimate variability.",
        "Cross-validation partitions data into training and test folds.",
        "Bayesian inference updates prior beliefs with observed data.",
        "Neural networks learn features through gradient descent.",
        "Photosynthesis converts sunlight into chemical energy.",
        "The permutation test shuffles labels to build a null distribution.",
    ]
    corpus_embeddings = embedder.encode(corpus)
    query = "How do I estimate uncertainty in my statistic?"
    query_embedding = embedder.encode(query)
    similarities = corpus_embeddings @ query_embedding      # one cosine per document
    print(f"Query: {query}")
    print("Ranked by similarity (the top 3 are what a retriever with k=3 would return):")
    for rank, idx in enumerate(np.argsort(similarities)[::-1], start=1):
        print(f"  {rank}. [{similarities[idx]:.4f}] {corpus[idx]}")


def main() -> None:
    embedder = SentenceTransformer(EMBED_MODEL)
    pairwise_examples(embedder)
    word_ranking(embedder)
    similarity_matrix(embedder)
    nearest_neighbor(embedder)


if __name__ == "__main__":
    main()
