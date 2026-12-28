"""
STAT 418 · Chapter 6 — shared loader for the real reviews corpus.

`reviews.jsonl` is 9,000 real Amazon product reviews (6 modern categories,
balanced across 1-5 stars) — see DATA_CARD.md for provenance and terms. The
canonical copy is hosted on the course Supabase bucket; this loader fetches it
(caching locally) so any Chapter 6 script can pull the same data with one call:

    from _data.loader import load_reviews, balanced_sample
    reviews = load_reviews()
    train = balanced_sample(reviews, per_class=200)   # 200 pos / 200 neu / 200 neg

`sentiment` is derived from the real star rating (1-2 negative, 3 neutral,
4-5 positive); `rating` is the real 1-5 star value.

Embeddings are computed on your own machine with a small open-weight model
(GenAI Studio's API has no embeddings endpoint). The Section 6.2 scripts that
work on the whole corpus share one cached matrix:

    from _data.loader import load_reviews, load_review_embeddings
    reviews = load_reviews()
    X = load_review_embeddings(reviews)               # (9000, 384), row i = reviews[i]

The first call embeds all 9,000 reviews (about two minutes on a laptop CPU) and
saves the matrix under fixtures/; later calls load it in a fraction of a second.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

CORPUS_URL = ("https://pqyjaywwccbnqpwgeiuv.supabase.co/storage/v1/object/public/"
              "STAT%20418%20Images/Data/Chapter6/reviews.jsonl")
_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reviews.jsonl")

SENTIMENTS = ("positive", "neutral", "negative")

# The local embedding model used throughout Chapter 6: 384 dimensions, 33 million
# parameters, about 130 MB to download once, runs on a laptop CPU.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
_EMB_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "fixtures", "embeddings_bge-small_full.npy")


def load_reviews(url: str = CORPUS_URL, cache: str = _CACHE) -> list[dict]:
    """Return the corpus as a list of dicts. Uses the local cache if present,
    otherwise downloads from the course Supabase bucket and caches it."""
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        print(f"Downloading reviews corpus -> {cache}")
        urllib.request.urlretrieve(url, cache)
    with open(cache, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def balanced_sample(reviews: list[dict], per_class: int,
                    key: str = "sentiment", classes=SENTIMENTS, seed: int = 42) -> list[dict]:
    """Reproducible class-balanced sample: `per_class` rows from each class."""
    import random
    rng = random.Random(seed)
    out: list[dict] = []
    for c in classes:
        pool = [r for r in reviews if r[key] == c]
        out += rng.sample(pool, min(per_class, len(pool)))
    rng.shuffle(out)
    return out


def stratified_by_rating(reviews: list[dict], per_rating: int, seed: int = 42) -> list[dict]:
    """Reproducible sample balanced across the real 1-5 star ratings."""
    import random
    rng = random.Random(seed)
    out: list[dict] = []
    for star in (1, 2, 3, 4, 5):
        pool = [r for r in reviews if r["rating"] == star]
        out += rng.sample(pool, min(per_rating, len(pool)))
    rng.shuffle(out)
    return out


def load_embedder(model: str = EMBED_MODEL):
    """Load the local embedding model (the weights download on first use, then
    load from a local cache). Returns a sentence_transformers.SentenceTransformer."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("sentence-transformers is not installed - run: pip install sentence-transformers")
    return SentenceTransformer(model)


def load_review_embeddings(reviews: list[dict] | None = None, cache: str = _EMB_CACHE):
    """Return the corpus embeddings as a (n_reviews, 384) NumPy array whose row i
    belongs to reviews[i]. Computed with the local model on first use (about two
    minutes on a laptop CPU), then cached; no API key and no network service."""
    import numpy as np
    if reviews is None:
        reviews = load_reviews()
    if os.path.exists(cache):
        X = np.load(cache)
        if len(X) == len(reviews):
            return X
    print(f"Embedding {len(reviews)} reviews with {EMBED_MODEL} (one time; cached afterwards) ...")
    X = load_embedder().encode([r["text"] for r in reviews], batch_size=64,
                               show_progress_bar=True)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.save(cache, X)
    return X


if __name__ == "__main__":
    revs = load_reviews()
    import collections
    print(f"Loaded {len(revs)} reviews")
    print("by sentiment:", dict(collections.Counter(r["sentiment"] for r in revs)))
    print("by rating:", dict(sorted(collections.Counter(r["rating"] for r in revs).items())))
