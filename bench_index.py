"""Speed and recall of the index structures, on real sentence vectors.

    python bench_index.py      # about 15 minutes on a laptop CPU the first time; close other programs for stable times
"""
import json
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from searchforge.data import load
from searchforge.engine import SearchEngine, scan_is_faster
from searchforge.hnsw import HNSW
from searchforge.neural import Encoder, Reranker
from searchforge.pq import ProductQuantizer
from searchforge.ranking import top_k

K = 10
DEPTH, EF = 100, 200  # what the database asks the graph for in every search, see SearchEngine.search


def measure(search, queries, truth):
    """Median and 95th percentile time of a query, and the share of the true nearest neighbours it finds."""
    search(queries[0])
    times, hits = [], 0
    for q, right in zip(queries, truth):
        start = time.perf_counter()
        found = search(q)
        times.append((time.perf_counter() - start) * 1000)
        hits += len(set(found) & set(right))
    return {f"recall@{len(truth[0])}": hits / sum(len(t) for t in truth), "ms_median": float(np.median(times)), "ms_p95": float(np.percentile(times, 95))}


def whole_engine(data):
    """From the text of a question to the answer, and how long a restart takes."""
    folder = Path(tempfile.mkdtemp())
    full = Encoder("adapters/retriever.npz")
    vectors = full.encode_cached(data.texts)
    lookup = dict(zip(data.texts, vectors))
    db = SearchEngine(folder, lambda texts: [lookup[t] if t in lookup else full.encode([t])[0] for t in texts])
    start = time.time()
    docs = [{"id": i, "text": t} for i, t in zip(data.ids, data.texts)]
    for i in range(0, len(docs), 100):
        db.upsert(docs[i:i + 100])
    e = {"documents": len(docs), "insert_per_second_without_embedding": round(len(docs) / (time.time() - start))}
    claims = [data.queries[q] for q in data.rels["test"]]
    db.rerank = Reranker().scores
    for name, mode, reread, n in (("keyword", "keyword", 0, 300), ("vector", "vector", 0, 300), ("hybrid", "hybrid", 0, 300), ("hybrid + reranker", "hybrid", 30, 50)):
        r = measure(lambda q: [h["id"] for h in db.search(q, mode=mode, rerank_top=reread)], claims[:n], [[0]] * n)
        e[name] = {k: r[k] for k in ("ms_median", "ms_p95")}
    db.close()
    for name in ("restart_from_log_seconds", "restart_from_checkpoint_seconds"):
        start = time.time()
        db = SearchEngine(folder, lambda texts: [lookup[t] for t in texts])
        e[name] = round(time.time() - start, 2)
        db.checkpoint()
        db.close()
    shutil.rmtree(folder)
    return e


def main():
    data = load()
    sentences = list(dict.fromkeys(s for a in data.abstracts for s in re.split(r"(?<=[.!?])\s+", a) if 30 <= len(s) <= 400))
    enc = Encoder(max_length=64)
    x = enc.encode_cached(sentences)
    queries = enc.encode([data.queries[q] for q in data.rels["test"]])
    truth = [top_k(x @ q, K).tolist() for q in queries]
    out = {"vectors": len(x), "dimensions": x.shape[1], "queries": len(queries)}
    print(out, flush=True)

    out["exact scan"] = {**measure(lambda q: top_k(x @ q, K).tolist(), queries, truth), "comparisons": len(x)}
    print("exact", out["exact scan"], flush=True)

    start, index = time.time(), HNSW(x.shape[1])
    for v in x:
        index.add(v)
    out["hnsw_build_seconds"] = round(time.time() - start, 1)
    out["hnsw"] = {}
    for ef in (10, 20, 40, 80, 160, 320):
        index.comparisons = 0
        r = measure(lambda q: [s for _, s in index.search(q, K, ef)], queries, truth)
        out["hnsw"][ef] = {**r, "comparisons": index.comparisons / (len(queries) + 1)}
        print("hnsw ef", ef, out["hnsw"][ef], flush=True)

    start = time.time()
    pq = ProductQuantizer(x.shape[1], m=48).train(x[np.random.default_rng(0).choice(len(x), 10_000, replace=False)])
    codes = pq.encode(x)
    out["pq"] = {"train_and_encode_seconds": round(time.time() - start, 1), "bytes_per_vector": codes.shape[1], "original_bytes": x.shape[1] * 4}

    def compressed(q, candidates):
        found = np.argpartition(-pq.scores(q, codes), candidates)[:candidates]
        return found[top_k(x[found] @ q, K)].tolist()  # look at the few best candidates again with full precision
    out["pq"]["codes only"] = measure(lambda q: top_k(pq.scores(q, codes), K).tolist(), queries, truth)
    for c in (50, 200):
        out["pq"][f"best {c} checked exactly"] = measure(lambda q: compressed(q, c), queries, truth)
    print("pq", out["pq"], flush=True)

    rng, out["filter"] = np.random.default_rng(0), {}
    for share in (0.9, 0.75, 0.5, 0.25, 0.1, 0.01):
        allowed = set(np.flatnonzero(rng.random(len(x)) < share).tolist())
        rows = np.array(sorted(allowed))
        right = [rows[top_k(x[rows] @ q, DEPTH)].tolist() for q in queries]
        out["filter"][share] = {
            "documents": len(allowed),
            "graph": measure(lambda q: [s for _, s in index.search(q, DEPTH, EF, allowed)], queries, right),
            "scan": measure(lambda q: [s for _, s in index.exact(q, DEPTH, allowed)], queries, right),
            "planner_picks": "scan" if scan_is_faster(len(allowed), len(x)) else "graph"}
        print("filter", share, out["filter"][share], flush=True)

    out["engine"] = whole_engine(data)
    print("engine", out["engine"], flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/index.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
