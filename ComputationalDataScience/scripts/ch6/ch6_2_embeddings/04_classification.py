"""
STAT 418 · Chapter 6.2 — Embeddings & Feature Extraction
Script 04: Classification on embeddings — turn text classification into a
standard supervised-learning problem.

Once texts are embedded, any classifier from the earlier chapters applies. Here
we take the embeddings of REAL labeled product reviews (the shared Chapter 6
corpus — 9,000 real Amazon reviews, see _data/DATA_CARD.md), evaluate a
logistic-regression sentiment classifier with cross-validation (Chapter 4), then
fit on a training split and read off the predicted probabilities for held-out
reviews — useful raw material for deciding which predictions to trust and which
to route to a human.

The classifier is a binomial GLM with a logit link (Section 3.5): positive vs.
negative reviews (gold sentiment derived from the real star rating: 4-5 =
positive, 1-2 = negative; the 3-star reviews are left out of training). The
embeddings are deterministic, so the accuracy reproduces on re-run: about 0.93
on all 7,200 positive and negative reviews.

Embeddings are computed locally with BAAI/bge-small-en-v1.5 and cached on first
use (about two minutes on a laptop CPU); no API key is needed.

Prereqs / run: see 01_generate.py. (Also needs scikit-learn.)
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_data"))
from loader import EMBED_MODEL, load_review_embeddings, load_reviews  # noqa: E402

SEED = 42


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, train_test_split

    reviews = load_reviews()
    X = load_review_embeddings(reviews)                       # (9000, 384)
    sentiment = np.array([r["sentiment"] for r in reviews])
    rating = np.array([r["rating"] for r in reviews])

    # Binary sentiment: positive vs. negative (drop the 3-star neutral middle for
    # a clean two-class problem).
    posneg = np.where(sentiment != "neutral")[0]
    y = (sentiment[posneg] == "positive").astype(int)
    print(f"{len(posneg)} positive and negative reviews, embeddings from {EMBED_MODEL}")

    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    scores = cross_val_score(clf, X[posneg], y, cv=5, scoring="accuracy")
    print(f"5-fold cross-validated accuracy (n={len(y)}): {scores.mean():.3f} +/- {scores.std():.3f}")

    # Hold out 20% of the reviews, fit on the rest, and look at individual predictions.
    train, test = train_test_split(posneg, test_size=0.2, stratify=y, random_state=SEED)
    y_train = (sentiment[train] == "positive").astype(int)
    y_test = (sentiment[test] == "positive").astype(int)
    clf.fit(X[train], y_train)
    print(f"Fit on {len(train)} reviews; accuracy on the {len(test)} held-out reviews: "
          f"{clf.score(X[test], y_test):.3f}")

    # Three reviews the model has never seen: a clear positive (5 stars), a clear
    # negative (1 star), and an ambiguous 3-star review (3-star reviews are never
    # in the training set) — a confident vs. an uncertain predicted probability.
    held_out = sorted(test)
    picks = [next(i for i in held_out if rating[i] == 5),
             next(i for i in held_out if rating[i] == 1),
             int(np.where(rating == 3)[0][0])]
    probas = clf.predict_proba(X[picks])            # the GLM's fitted mean, sigma(X beta)
    print("\nPredicted probabilities for held-out reviews:")
    for i, prob in zip(picks, probas):
        pred = int(prob[1] >= 0.5)
        label = "positive" if pred == 1 else "negative"
        print(f"  [{label} (p={prob[pred]:.3f})] ({rating[i]}★) {reviews[i]['text'][:80]}")


if __name__ == "__main__":
    main()
