"""
STAT 418 · Chapter 6 — fixtures for the Section 6.2 figures, built from LOCAL embeddings.

Embeds the full reviews corpus (9,000 real Amazon reviews) with a small open-weight
embedding model that runs on a laptop CPU (BAAI/bge-small-en-v1.5, 384 dimensions),
then writes the three small fixtures that Website/generate_figures_part4.py reads to
draw the Section 6.2 data figures:

    fixtures/pc_concept_map_bge.npz        Figure 6.2.4  (what each principal component encodes)
    fixtures/category_viz_bge.npz          Figure 6.2.5  (category: raw PCs vs. supervised LDA)
    fixtures/pc300_bootstrap_ci_bge.npz    Figure 6.2.7  (bootstrap CIs for 300 PC coefficients)

No network service is involved apart from the one-time download of the model weights.
Everything here is deterministic: the same corpus and model give the same fixtures
(up to floating-point noise in the last digits across machines).

The embeddings themselves are cached next to the fixtures as
fixtures/embeddings_bge-small_full.npy (about 14 MB) so a re-run takes seconds.

Run:  python scripts/ch6/_data/build_local_embedding_fixtures.py
Needs: numpy, scikit-learn, sentence-transformers
"""
import json
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DATA = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(DATA, "fixtures")
EMB_PATH = os.path.join(FIX, "embeddings_bge-small_full.npy")


def load_reviews():
    """Read the committed corpus (one JSON object per line)."""
    with open(os.path.join(DATA, "reviews.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def embed_corpus(texts):
    """Return the (n, 384) embedding matrix, computing and caching it on first use."""
    if os.path.exists(EMB_PATH):
        return np.load(EMB_PATH)
    from sentence_transformers import SentenceTransformer   # imported here so a cached run needs no model
    embedder = SentenceTransformer(EMBED_MODEL)
    X = embedder.encode(texts, batch_size=64, show_progress_bar=True)
    np.save(EMB_PATH, X)
    return X


def eta(values, groups):
    """Correlation ratio: how much of the spread in `values` the group means explain (0 to 1)."""
    grand = values.mean()
    between = sum((groups == g).sum() * (values[groups == g].mean() - grand) ** 2
                  for g in np.unique(groups))
    return float(np.sqrt(between / ((values - grand) ** 2).sum()))


def concept_map(X, length, sentiment, category):
    """|association| of each of the first 10 PCs with length, sentiment and category."""
    scores = PCA(n_components=10, random_state=42).fit_transform(X)
    M = np.zeros((10, 3))
    for k in range(10):
        pc = scores[:, k]
        M[k] = [abs(np.corrcoef(pc, length)[0, 1]),
                abs(np.corrcoef(pc, sentiment)[0, 1]),
                eta(pc, category)]
    np.savez(os.path.join(FIX, "pc_concept_map_bge.npz"),
             M=M, cols=np.array(["Length", "Sentiment", "Category"]))
    return scores, M


def category_viz(X, scores, category, n_points=3000, seed=42):
    """A sample of points on the two strongest category PCs and on the first two LDA axes."""
    eta_by_pc = [eta(scores[:, k], category) for k in range(10)]
    a, b = np.argsort(eta_by_pc)[::-1][:2]                  # the two PCs that carry category most
    a, b = sorted((int(a), int(b)))
    lda = LinearDiscriminantAnalysis(solver="svd").fit(X, category)
    ld = lda.transform(X)[:, :2]
    idx = np.random.default_rng(seed).choice(len(X), size=n_points, replace=False)
    np.savez(os.path.join(FIX, "category_viz_bge.npz"),
             pc_a=scores[idx, a], pc_b=scores[idx, b], ld=ld[idx], cat=category[idx],
             order=np.unique(category), pc_index=np.array([a + 1, b + 1]),
             pc_eta=np.array([eta_by_pc[a], eta_by_pc[b]]))
    return a + 1, b + 1


def bootstrap_300(X, ratings, n_boot=400, seed=42):
    """rating ~ 300 standardized PCs; percentile bootstrap CI for every coefficient."""
    Z = StandardScaler().fit_transform(PCA(n_components=300, random_state=42).fit_transform(X))
    rng = np.random.default_rng(seed)
    n = len(ratings)
    coefs = np.zeros((n_boot, Z.shape[1]))
    for b in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        coefs[b] = LinearRegression().fit(Z[idx], ratings[idx]).coef_
    pt = LinearRegression().fit(Z, ratings).coef_
    lo, hi = np.percentile(coefs, [2.5, 97.5], axis=0)
    np.savez(os.path.join(FIX, "pc300_bootstrap_ci_bge.npz"), pt=pt, lo=lo, hi=hi)
    return pt, lo, hi


def main():
    os.makedirs(FIX, exist_ok=True)
    reviews = load_reviews()
    X = embed_corpus([r["text"] for r in reviews])
    length = np.array([len(r["text"].split()) for r in reviews])
    sentiment = np.array([{"positive": 1, "neutral": 0, "negative": -1}[r["sentiment"]] for r in reviews])
    category = np.array([r["category"] for r in reviews])
    ratings = np.array([r["rating"] for r in reviews])
    print(f"embeddings: {X.shape} from {EMBED_MODEL}")

    scores, M = concept_map(X, length, sentiment, category)
    print("PC   length  sentiment  category")
    for k in range(10):
        print(f"PC{k+1:<2}  {M[k, 0]:.2f}    {M[k, 1]:.2f}       {M[k, 2]:.2f}")

    a, b = category_viz(X, scores, category)
    print(f"category figure uses PC{a} and PC{b}")

    pt, lo, hi = bootstrap_300(X, ratings)
    sig = (lo > 0) | (hi < 0)
    print(f"300-PC bootstrap: {int(sig.sum())} of 300 intervals exclude zero; "
          f"largest |coefficient| {np.abs(pt).max():.2f}, median |coefficient| {np.median(np.abs(pt)):.3f}")


if __name__ == "__main__":
    main()
