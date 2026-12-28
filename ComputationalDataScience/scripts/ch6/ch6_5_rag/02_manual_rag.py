"""
STAT 418 · Chapter 6.5 — Retrieval-Augmented Generation
Script 02: Manual RAG from scratch — chunk, embed, retrieve, generate.

Builds the RAG pipeline by hand so the mechanics are visible: chunk documents
(Section 6.3), embed the chunks (Section 6.2), embed the query, retrieve the
top-k by cosine similarity, and generate a grounded answer. The SimpleRAG class
(in rag_core.py) packages these steps; we also show how chunk size shifts which
sources are retrieved.

Indexing and retrieval run on your own machine with the local embedding model
from Section 6.2; only the generation step calls GenAI Studio (gemma3:12b), so
the script makes two gateway requests in total.

Prereqs / run: see ../ch6_1_foundations/01_first_chat.py. (numpy,
sentence-transformers; rag_core.py sibling file.)
"""
from __future__ import annotations

import os
import sys

from genai_studio import GenAIStudio
from rag_core import (CHAT_MODEL, DOCUMENTS, SimpleRAG, build_rag_prompt, chunk_document,
                      limiter, load_embedder, retrieve)


def make_client():
    if not os.environ.get("GENAI_STUDIO_API_KEY"):
        sys.exit("GENAI_STUDIO_API_KEY is not set - see ../ch6_1_foundations/01_first_chat.py.")
    ai = GenAIStudio()
    ai.select_model(CHAT_MODEL)
    return ai


def main():
    ai = make_client()
    embedder = load_embedder()

    # --- The pipeline, one step at a time ---
    all_chunks, chunk_sources = [], []
    for name, content in DOCUMENTS.items():
        for ch in chunk_document(content, chunk_size=50, overlap=10):
            all_chunks.append(ch)
            chunk_sources.append(name)
    chunk_matrix = embedder.encode(all_chunks)          # one unit-length row per chunk
    print(f"Indexed {len(all_chunks)} chunks, matrix shape {chunk_matrix.shape}")

    query = "How do I construct a confidence interval without assumptions?"
    retrieved = retrieve(query, chunk_matrix, all_chunks, chunk_sources, embedder, top_k=3)
    print(f"\nQuery: {query}\nRetrieved top-3:")
    for r in retrieved:
        print(f"  [{r['similarity']:.4f}] [{r['source']}] {r['chunk'][:62]}...")

    try:
        limiter.acquire()
        answer = ai.chat(build_rag_prompt(query, retrieved), model=CHAT_MODEL)
        print(f"\nGrounded answer:\n  {answer[:300]}")
    except Exception as exc:
        print(f"\nGrounded answer: [call dropped: {exc}]")

    # --- Same thing via the SimpleRAG class (same chunking, so the same 6-chunk index) ---
    rag = SimpleRAG(ai, embedder)
    for name, content in DOCUMENTS.items():
        rag.add_document(content, source=name, chunk_size=50, overlap=10)
    shape = rag.build_index()
    print(f"\nSimpleRAG indexed {len(rag.chunks)} chunks ({shape[1]} dimensions)")
    try:
        result = rag.query("What is MCMC used for?")
        print(f"SimpleRAG answer:\n  {result['answer'][:220]}")
        print(f"  sources used: {[r['source'] for r in result['sources']]}")
    except Exception as exc:
        print(f"SimpleRAG answer: [call dropped: {exc}]")

    # --- Chunk size shifts retrieval focus ---
    print("\nChunk-size effect (query: how the bootstrap builds CIs):")
    q = "How does the bootstrap construct confidence intervals?"
    for cs in [30, 75, 150]:
        rt = SimpleRAG(ai, embedder)
        for name, content in DOCUMENTS.items():
            rt.add_document(content, source=name, chunk_size=cs)
        rt.build_index()
        hits = rt.retrieve_chunks(q, top_k=3)  # retrieval only - no generation needed
        sims = [r["similarity"] for r in hits]
        print(f"  size={cs:3d}: {len(rt.chunks)} chunks, top sim {max(sims):.4f}, "
              f"sources={[r['source'] for r in hits]}")


if __name__ == "__main__":
    main()
