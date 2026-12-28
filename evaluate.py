"""Search quality on SciFact: 5,183 scientific abstracts and 300 test claims.

All settings are picked on training claims. The test claims are used only for the final table and to leave out training
claims that nearly repeat them.

    python evaluate.py      # about 25 minutes on a laptop CPU the first time; vectors and scores are cached
"""
import itertools
import json
from pathlib import Path

import numpy as np

from searchforge.bm25 import BM25
from searchforge.data import data_dir, load
from searchforge.neural import Encoder, Reranker
from searchforge.ranking import ndcg, paired_bootstrap, recall, reciprocal_rank, top_k, weighted_rrf

ADAPTER, DEPTH, RERANK_TOP = "adapters/retriever.npz", 100, 30
BM25_DEFAULTS = (0.9, 0.4)  # with these and equal weights the page, the API and demo.py run; nobody tuned them


def mean_ndcg(runs, rels):
    return float(np.mean([ndcg(runs[q], rels[q]) for q in rels]))


def main():
    data = load()
    texts, claims, rels = data.texts, data.queries, data.rels
    dev, test = list(rels["dev"]), list(rels["test"])

    print("1. keyword search", flush=True)
    bm25 = BM25()
    for i, t in enumerate(texts):
        bm25.add(i, t)
    known = {**rels["fit"], **rels["dev"]}  # BM25 learned nothing from the fit claims, so both sets may be used here
    grid = {}
    for bm25.k1, bm25.b in itertools.product((0.6, 0.9, 1.2, 1.6, 2.0), (0.3, 0.4, 0.6, 0.75, 0.9)):
        grid[bm25.k1, bm25.b] = mean_ndcg({q: [s for _, s in bm25.search(claims[q], 10)] for q in known}, known)
    bm25.k1, bm25.b = max(grid, key=grid.get)
    lexical = {q: [s for _, s in bm25.search(claims[q], DEPTH)] for q in dev + test}
    bm25.k1, bm25.b, chosen = *BM25_DEFAULTS, {"k1": bm25.k1, "b": bm25.b, "claims_used": len(known)}
    untuned = {q: [s for _, s in bm25.search(claims[q], DEPTH)] for q in dev + test}

    print("2. vectors", flush=True)
    dense, weight, runs = {}, {}, {"bm25": lexical}
    for name, adapter in (("base", None), ("fine-tuned", ADAPTER)):
        enc = Encoder(adapter)
        docs, qs = enc.encode_cached(texts), enc.encode([claims[q] for q in dev + test])
        dense[name] = {q: top_k(docs @ v, DEPTH).tolist() for q, v in zip(dev + test, qs)}
        # the encoder was trained on the fit claims, so only dev claims say something about new questions
        by_weight = {w / 10: mean_ndcg({q: weighted_rrf((lexical[q], dense[name][q]), (w / 10, 1 - w / 10)) for q in dev}, rels["dev"])
                     for w in range(11)}
        weight[name] = max(by_weight, key=by_weight.get)
        runs[f"vectors, {name}"] = dense[name]
        runs[f"hybrid, {name}"] = {q: weighted_rrf((lexical[q], dense[name][q]), (weight[name], 1 - weight[name])) for q in dev + test}

    print("3. reranking", flush=True)
    first = runs["hybrid, fine-tuned"]
    cache = data_dir() / "rerank_scores.json"
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    reranker, reranked = Reranker(), {}
    for q in dev + test:
        head = first[q][:RERANK_TOP]
        missing = [d for d in head if f"{q}/{d}" not in saved]
        if missing:
            saved.update({f"{q}/{d}": float(s) for d, s in zip(missing, reranker.scores(claims[q], [texts[d] for d in missing]))})
        scores = np.array([saved[f"{q}/{d}"] for d in head])
        reranked[q] = [head[i] for i in top_k(scores, len(head))] + first[q][RERANK_TOP:]
    cache.write_text(json.dumps(saved))
    runs["hybrid, fine-tuned + reranker"] = reranked
    runs["hybrid, fine-tuned, default settings"] = {q: weighted_rrf((untuned[q], dense["fine-tuned"][q]), (0.5, 0.5)) for q in dev + test}

    per_claim = {name: [ndcg(run[q], rels["test"][q]) for q in test] for name, run in runs.items()}
    table = {name: {"ndcg@10": float(np.mean(per_claim[name])),
                    "mrr@10": float(np.mean([reciprocal_rank(run[q], rels["test"][q]) for q in test])),
                    "recall@10": float(np.mean([recall(run[q], rels["test"][q], 10) for q in test])),
                    "recall@100": float(np.mean([recall(run[q], rels["test"][q], 100) for q in test])),
                    "dev_ndcg@10": mean_ndcg({q: run[q] for q in dev}, rels["dev"])} for name, run in runs.items()}
    pairs = [("vectors, base", "vectors, fine-tuned"), ("bm25", "hybrid, base"), ("vectors, base", "hybrid, base"), ("bm25", "hybrid, fine-tuned"), ("vectors, fine-tuned", "hybrid, fine-tuned"),
             ("hybrid, base", "hybrid, fine-tuned"), ("hybrid, fine-tuned", "hybrid, fine-tuned + reranker"),
             ("hybrid, fine-tuned", "hybrid, fine-tuned, default settings")]
    # a tuned model can also just remember the papers that it was trained on
    trained_on = {d for r in rels["fit"].values() for d in r}
    by_paper = {}
    for name, seen in (("was the answer to a training claim", True), ("was not", False)):
        part = [i for i, q in enumerate(test) if bool(trained_on & rels["test"][q].keys()) == seen]
        by_paper[name] = {"claims": len(part), "vectors, fine-tuned vs vectors, base": paired_bootstrap(*([per_claim[n][i] for i in part] for n in ("vectors, base", "vectors, fine-tuned")))}
    out = {"test_claims": len(test), "documents": len(texts), "bm25": chosen,
           "keyword_weight": weight, "rerank_top": RERANK_TOP, "results": table,
           "differences_ndcg@10": {f"{b} vs {a}": paired_bootstrap(per_claim[a], per_claim[b]) for a, b in pairs},
           "the right paper": by_paper,
           "per_claim_ndcg@10": {k: [round(x, 4) for x in v] for k, v in per_claim.items()}}
    Path("results").mkdir(exist_ok=True)
    Path("results/quality.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name, r in table.items():
        print(f"{name:38}" + "  ".join(f"{k} {v:.4f}" for k, v in r.items()))
    for name, r in out["differences_ndcg@10"].items():
        print(f"{name}: {r['diff']:+.4f}, 95% interval {r['ci95'][0]:+.4f} to {r['ci95'][1]:+.4f}")


if __name__ == "__main__":
    main()
