"""Top-k selection, rank fusion and evaluation metrics."""
import numpy as np


def top_k(scores, k):
    """Indices of the k best scores, best first. Ties go to the lower index so runs are repeatable."""
    best = np.arange(len(scores))
    if k < len(scores):  # sorting all of them would take longer than comparing the vectors
        best = np.flatnonzero(scores >= np.partition(scores, -k)[-k]) if k else best[:0]
    return best[np.lexsort((best, -scores[best]))[:k]]


def weighted_rrf(rankings, weights, k=60):
    """Reciprocal Rank Fusion. It uses ranks only, so BM25 and cosine scores never need a common scale."""
    fused = {}
    for ranking, w in zip(rankings, weights):
        for rank, doc in enumerate(ranking, start=1):
            fused[int(doc)] = fused.get(int(doc), 0.0) + w / (k + rank)
    return sorted(fused, key=lambda d: (-fused[d], d))


def ndcg(ranked, rels, k=10):
    """Linear gain, as in trec_eval, so numbers can be compared with published BEIR scores."""
    dcg = sum(rels.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sum(r / np.log2(i + 2) for i, r in enumerate(sorted(rels.values(), reverse=True)[:k]))
    return float(dcg / ideal) if ideal else 0.0


def recall(ranked, rels, k):
    return len(set(ranked[:k]) & set(rels)) / len(rels) if rels else 0.0


def reciprocal_rank(ranked, rels, k=10):
    return next((1.0 / (i + 1) for i, d in enumerate(ranked[:k]) if d in rels), 0.0)


def paired_bootstrap(a, b, n=10_000, seed=0):
    """Mean of b - a with a 95% interval, resampling queries. An interval above 0 means b is reliably better."""
    diff = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(diff.mean()), "ci95": [float(lo), float(hi)]}
