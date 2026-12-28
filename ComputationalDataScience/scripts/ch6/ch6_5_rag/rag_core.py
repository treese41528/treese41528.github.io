"""
STAT 418 · Chapter 6.5 — Retrieval-Augmented Generation
Shared RAG building blocks: chunking, retrieval, prompt construction, and a
minimal SimpleRAG pipeline, plus a small sample corpus. Imported by
02_manual_rag.py and 03_rag_evaluation.py (run those; this module is a library).

Indexing and retrieval run on your own machine with the local embedding model
from Section 6.2 (BAAI/bge-small-en-v1.5). Only the final generation step calls
GenAI Studio.
"""
from __future__ import annotations

import numpy as np

from genai_studio.agents import RateLimiter

EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # local embedding model (retrieval)
CHAT_MODEL = "gemma3:12b"                # GenAI Studio chat model (generation)

# GenAI Studio allows 20 requests per minute and may return a null reply
# instead of an HTTP error when that is exceeded; pace every gateway call through the
# SDK's RateLimiter. This one limiter is shared by the scripts that import this
# module (02, 03) so all their gateway calls are paced by a single limiter per
# process. Embedding is local and is not rate-limited.
RPM = 20
limiter = RateLimiter(RPM)


def load_embedder(model: str = EMBED_MODEL):
    """Load the local embedding model (downloads about 130 MB on first use)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model)


def chunk_document(text: str, chunk_size: int = 200, overlap: int = 30) -> list:
    """Chunk a document into overlapping word segments (see Section 6.3)."""
    words = text.split()
    chunks, step = [], chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks


def retrieve(query, chunk_matrix, all_chunks, chunk_sources, embedder, top_k=3) -> list:
    """Retrieve the top-k chunks most similar to the query embedding."""
    query_embedding = embedder.encode(query)
    # Unit-length vectors, so each dot product is a cosine similarity
    sims = chunk_matrix @ query_embedding
    ranked = np.argsort(sims)[::-1][:top_k]
    return [{"chunk": all_chunks[i], "source": chunk_sources[i],
             "similarity": float(sims[i])} for i in ranked]


def build_rag_prompt(query: str, retrieved_chunks: list) -> str:
    """Construct a prompt that grounds the answer in the retrieved context."""
    context = "\n\n".join(f"[Source: {r['source']}]\n{r['chunk']}" for r in retrieved_chunks)
    return f"""Answer the following question based ONLY on the provided context.
If the context does not contain the answer, say "I cannot answer this based on
the provided documents."

### Context ###
{context}
### End Context ###

Question: {query}

Answer:"""


class SimpleRAG:
    """Minimal RAG pipeline: local embeddings for retrieval, GenAI Studio for generation."""

    def __init__(self, ai, embedder):
        self.ai = ai
        self.embedder = embedder
        self.chunks = []
        self.sources = []
        self.embeddings = None

    def add_document(self, text, source="unknown", chunk_size=100, overlap=15):
        new_chunks = chunk_document(text, chunk_size, overlap)
        self.chunks.extend(new_chunks)
        self.sources.extend([source] * len(new_chunks))

    def build_index(self):
        """Embed all chunks: one unit-length row per chunk."""
        self.embeddings = self.embedder.encode(self.chunks)
        return self.embeddings.shape

    def retrieve_chunks(self, question, top_k=3):
        """Retrieve the top-k chunks only (no generation) - for retrieval-quality eval."""
        return retrieve(question, self.embeddings, self.chunks, self.sources,
                        self.embedder, top_k)

    def query(self, question, top_k=3):
        retrieved = self.retrieve_chunks(question, top_k)
        limiter.acquire()
        answer = self.ai.chat(build_rag_prompt(question, retrieved), model=CHAT_MODEL)
        return {"answer": answer, "sources": retrieved}


# Sample corpus reused by the demo and evaluation scripts (the same three
# documents as Section 6.5 of the book).
DOCUMENTS = {
    "bootstrap.txt": (
        "The bootstrap is a resampling method introduced by Bradley Efron "
        "in 1979. It estimates the sampling distribution of a statistic by "
        "repeatedly drawing samples with replacement from the observed data. "
        "Given n observations, a bootstrap sample draws n values with "
        "replacement, computes the statistic, and repeats B times. The "
        "resulting B estimates approximate the sampling distribution. "
        "Bootstrap confidence intervals can be constructed using the "
        "percentile method, the basic method, or the bias-corrected and "
        "accelerated (BCa) method. The bootstrap is distribution-free—it "
        "makes no assumptions about the population distribution."
    ),
    "bayesian.txt": (
        "Bayesian inference treats parameters as random variables with "
        "prior distributions that are updated via Bayes' theorem after "
        "observing data. The prior encodes what we believe before seeing "
        "data; the likelihood describes how probable the data is given "
        "the parameters; and the posterior combines both. Markov Chain "
        "Monte Carlo (MCMC) methods, particularly Metropolis-Hastings "
        "and Hamiltonian Monte Carlo (HMC), are used to sample from "
        "posterior distributions when analytical solutions are unavailable. "
        "Bayesian credible intervals have a direct probability "
        "interpretation, unlike frequentist confidence intervals."
    ),
    "cross_validation.txt": (
        "Cross-validation estimates out-of-sample prediction error by "
        "partitioning data into training and validation folds. In k-fold "
        "cross-validation, the data is split into k equally-sized folds. "
        "The model is trained on k-1 folds and evaluated on the held-out "
        "fold, rotating through all k folds. The average error across "
        "folds estimates generalization performance. Leave-one-out "
        "cross-validation (LOOCV) is the special case where k equals n. "
        "Stratified k-fold ensures class proportions are maintained in "
        "each fold, which is important for imbalanced datasets."
    ),
}
