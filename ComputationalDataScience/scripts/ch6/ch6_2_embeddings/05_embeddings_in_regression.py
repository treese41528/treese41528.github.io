"""
STAT 418 · Chapter 6.2 — Embeddings & Feature Extraction
Script 05: Embeddings as covariates in a regression — plus bootstrap CIs.

The deepest tie to the earlier course: reduce the 384-d embedding to a few
principal components, use them (with structured features like review length) as
covariates in a linear model predicting the REAL star rating, then quantify
coefficient uncertainty with the Chapter 4 bootstrap.

Data: the shared Chapter 6 corpus (9,000 real Amazon reviews, balanced across
the 1-5 star ratings — see _data/DATA_CARD.md), so n >> p (n = 9,000, p = 6) and
R^2 is an honest fit, not the inflated value a tiny sample produces.

What to look for: PC1 (the component script 03 ties to sentiment) carries the
model. With n this large almost every interval excludes zero, including review
length, whose effect is a few hundredths of a star — statistically significant
and negligible. Read the effect size, not just the star.

The last step answers "why reduce to 5 components at all?" by comparing
in-sample and cross-validated R^2 for 5 components and for all 384 dimensions.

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
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    reviews = load_reviews()
    X = load_review_embeddings(reviews)                       # (9000, 384)
    ratings = np.array([r["rating"] for r in reviews])        # 1-5 stars
    review_length = np.array([len(r["text"].split()) for r in reviews])

    # Reduce to 5 PCs, add a structured feature (review length), then standardize
    # so the coefficients are comparable (effect per one standard deviation).
    pcs = PCA(n_components=5, random_state=SEED).fit_transform(X)
    Z = StandardScaler().fit_transform(np.column_stack([pcs, review_length]))
    feature_names = [f"PC{i + 1}" for i in range(5)] + ["review_length"]

    model = LinearRegression().fit(Z, ratings)
    print(f"Predicting star rating from embedding PCs ({EMBED_MODEL}; "
          f"n={len(ratings)}, p={Z.shape[1]}; standardized betas):")
    for name, coef in zip(feature_names, model.coef_):
        print(f"  {name:>15}: {coef:+.3f}")
    print(f"  {'intercept':>15}: {model.intercept_:+.3f}")
    print(f"\n  R^2: {model.score(Z, ratings):.3f}")

    # --- Bootstrap CIs on the coefficients (Chapter 4) ---
    rng = np.random.default_rng(SEED)  # seeded for reproducibility
    n_bootstrap = 1000
    n = len(ratings)
    coef_bootstrap = np.zeros((n_bootstrap, Z.shape[1]))
    for b in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        coef_bootstrap[b] = LinearRegression().fit(Z[idx], ratings[idx]).coef_

    print("\n95% Bootstrap Confidence Intervals:")
    for i, name in enumerate(feature_names):
        ci_low = np.percentile(coef_bootstrap[:, i], 2.5)
        ci_high = np.percentile(coef_bootstrap[:, i], 97.5)
        point = np.mean(coef_bootstrap[:, i])
        sig = "***" if ci_low > 0 or ci_high < 0 else ""
        print(f"  {name:>15}: {point:+.3f}  [{ci_low:+.3f}, {ci_high:+.3f}] {sig}")

    # --- Why reduce at all? In-sample vs. cross-validated R^2 ---
    # PCA sits inside the pipeline, so each fold learns its components from the
    # training reviews only.
    full = np.column_stack([X, review_length])               # 384 embedding columns + length
    emb_cols = list(range(X.shape[1]))
    reduced = make_pipeline(
        ColumnTransformer([("pca", PCA(n_components=5, random_state=SEED), emb_cols)],
                          remainder="passthrough"),
        StandardScaler(), LinearRegression())
    everything = make_pipeline(StandardScaler(), LinearRegression())
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    print("\nWhy reduce? R^2 in-sample vs. 5-fold cross-validated:")
    for label, est in [("5 PCs + length", reduced), ("all 384 dims + length", everything)]:
        in_sample = est.fit(full, ratings).score(full, ratings)
        out_of_sample = cross_val_score(est, full, ratings, cv=cv, scoring="r2").mean()
        print(f"  {label:>22}: in-sample {in_sample:.3f}   cross-validated {out_of_sample:.3f}")

if __name__ == "__main__":
    main()
