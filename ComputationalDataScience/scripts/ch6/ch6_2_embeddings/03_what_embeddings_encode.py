"""
STAT 418 · Chapter 6.2 — Embeddings & Feature Extraction
Script 03: What does an embedding encode?

An embedding is not a black box. Run PCA on the 384-d vectors, then measure how
strongly each principal component is associated with metadata we ALREADY know —
review length, sentiment (derived from the star rating), and product category —
to read off what each direction stores.

What you will see with this model and corpus: sentiment sits on PC1, product
category on PC2 and PC3 (with weaker traces on PC6 and PC8), and review length
on PC7. Which property lands on which component is a fact about the model and
the corpus, not a law: a principal component is a direction of high variance,
and variance is not meaning, so decode the components before you interpret a
PCA plot. Category is spread over several components, so no two of them
separate all six categories; a supervised model that uses the whole vector does
better. That is why we feed embeddings to supervised models, not 2-D pictures
(the next scripts, 04 and 05).

Data: the shared Chapter 6 corpus (9,000 real Amazon reviews, 6 modern
categories balanced across 1-5 stars — see _data/DATA_CARD.md). Embeddings are
computed locally with BAAI/bge-small-en-v1.5 and cached on first use (about two
minutes on a laptop CPU); no API key is needed.

Prereqs / run: see 01_generate.py. (Also needs scikit-learn.)
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_data"))
from loader import EMBED_MODEL, load_review_embeddings, load_reviews  # noqa: E402

N_COMPONENTS = 10
SEED = 42

SENT_SCORE = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}


def correlation_ratio(values: np.ndarray, groups: np.ndarray) -> float:
    """η — strength of association between a continuous value and a categorical
    grouping: sqrt(between-group SS / total SS). 0 = no association, 1 = perfect."""
    grand = values.mean()
    ss_between = sum((groups == g).sum() * (values[groups == g].mean() - grand) ** 2
                     for g in np.unique(groups))
    ss_total = ((values - grand) ** 2).sum()
    return float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else 0.0


def main() -> None:
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    reviews = load_reviews()
    X = load_review_embeddings(reviews)                       # (9000, 384)
    category = np.array([r["category"] for r in reviews])
    sentiment = np.array([r["sentiment"] for r in reviews])
    length = np.array([len(r["text"].split()) for r in reviews], dtype=float)
    sent_score = np.array([SENT_SCORE[s] for s in sentiment])
    cats = sorted(set(category))
    print(f"{len(reviews)} real reviews, {len(cats)} categories, "
          f"embeddings {X.shape} from {EMBED_MODEL}")

    pca = PCA(n_components=N_COMPONENTS, random_state=SEED)
    scores = pca.fit_transform(X)

    # --- Decode each PC: associate it with length, sentiment, and category ---
    print(f"\nWhat each of the first {N_COMPONENTS} PCs encodes")
    print("  (|Pearson r| with length & signed sentiment; η with category):")
    print(f"  {'PC':>4} {'var%':>6} {'|r| length':>11} {'|r| sent':>9} {'η category':>11}   strongest")
    for i in range(N_COMPONENTS):
        pc = scores[:, i]
        r_len = abs(np.corrcoef(pc, length)[0, 1])
        r_sent = abs(np.corrcoef(pc, sent_score)[0, 1])
        eta_cat = correlation_ratio(pc, category)
        var = pca.explained_variance_ratio_[i] * 100
        tag = max((("length", r_len), ("sentiment", r_sent), ("category", eta_cat)),
                  key=lambda t: t[1])[0]
        print(f"  PC{i + 1:>2} {var:>5.1f}% {r_len:>11.2f} {r_sent:>9.2f} {eta_cat:>11.2f}   <- {tag}")
    print(f"  The first {N_COMPONENTS} PCs hold "
          f"{pca.explained_variance_ratio_.sum() * 100:.0f}% of the variance.")

    # --- Spread out, not absent: a SUPERVISED model uses the whole vector ---
    print("\nA supervised model reads each property off the full 384-d vector:")
    lda_acc = cross_val_score(
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        X, category, cv=5).mean()
    print(f"  category  : LDA 5-fold accuracy {lda_acc:.2f}   (chance {1 / len(cats):.2f})")
    mask = sentiment != "neutral"                       # binary pos-vs-neg is the clean signal
    bin_acc = cross_val_score(
        LogisticRegression(max_iter=1000, random_state=SEED),
        X[mask], sentiment[mask], cv=5).mean()
    print(f"  sentiment : logistic pos-vs-neg accuracy {bin_acc:.2f}   (chance 0.50)")

    print("\nTakeaway: one 384-d vector stores sentiment, category, and length along different "
          "directions, and you can find out which is which. Which property lands on which "
          "component depends on the model and the corpus, so decode before you interpret - "
          "and feed embeddings to supervised models, not 2-D pictures (see scripts 04-05).")


if __name__ == "__main__":
    main()
