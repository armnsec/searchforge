"""Each building block on its own. No model download is needed for these tests."""
import math

import numpy as np
import pytest

from searchforge.bm25 import BM25, stem, tokenize
from searchforge.hnsw import HNSW
from searchforge.pq import ProductQuantizer
from searchforge.ranking import ndcg, paired_bootstrap, recall, reciprocal_rank, top_k, weighted_rrf


def unit(n, dim=32, seed=0, clusters=20):
    """Clustered unit vectors, closer to real embeddings than plain noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(clusters, dim))[rng.integers(0, clusters, n)] + 0.6 * rng.normal(size=(n, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def filled(texts, **kw):
    bm = BM25(**kw)
    for i, t in enumerate(texts):
        bm.add(i, t)
    return bm


# ---------- BM25 ----------

def test_bm25_matches_the_formula_by_hand():
    hits = dict((s, v) for v, s in filled(["apple banana", "apple apple cherry"], k1=1.2, b=0.75).search("apple", 5))
    idf = math.log(1 + 0.5 / 2.5)
    assert math.isclose(hits[1], idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 2.5)))


def test_bm25_remove_equals_never_added():
    texts = ["cats sleep", "dogs chase cats", "markets fell"]
    bm = filled(texts + ["cats cats cats"])
    bm.search("cats", 5)  # fills the array cache, which remove() must clear
    bm.remove(3)
    assert bm.search("cat", 5) == filled(texts).search("cat", 5)
    assert bm.search("", 5) == bm.search("zebra", 5) == []


def test_stemmer_leaves_non_plurals():
    assert [stem(w) for w in ("cells", "studies", "virus", "mass", "diseases")] == ["cell", "study", "virus", "mass", "disease"]
    assert tokenize("The IL-6 Cells") == ["il", "6", "cell"]


# ---------- HNSW ----------

@pytest.fixture(scope="module")
def graph():
    x = unit(2000)
    index = HNSW(32, m=8, ef_construction=60)
    for v in x:
        index.add(v)
    return index, x


def test_hnsw_finds_the_true_neighbours_with_few_comparisons(graph):
    index, x = graph
    queries, before, hits = unit(50, seed=1), index.comparisons, 0
    for q in queries:
        truth = set(np.argsort(-(x @ q))[:10].tolist())
        hits += len(truth & {n for _, n in index.search(q, 10, ef=80)})
    assert hits / 500 >= 0.95
    assert (index.comparisons - before) / 50 < 1000  # brute force needs 2000


def test_hnsw_links_stay_within_limits(graph):
    index, _ = graph
    for node, levels in enumerate(index.links):
        for lv, links in enumerate(levels):
            assert len(links) <= (16 if lv == 0 else 8)
            assert len(set(links)) == len(links) and node not in links
            assert all(len(index.links[n]) > lv for n in links)


def test_hnsw_filter_and_deletes_are_respected(graph):
    index, x = graph
    q, even = x[7], set(range(0, 2000, 2))
    index.deleted = {0, 2, 4}
    found = [n for _, n in index.search(q, 10, ef=100, allowed=even)]
    index.deleted = set()
    assert len(found) == 10 and set(found) <= even - {0, 2, 4}


def test_hnsw_save_and_load_gives_the_same_answers(graph, tmp_path):
    index, x = graph
    index.save(tmp_path / "g.npz")
    with np.load(tmp_path / "g.npz") as data:
        copy = HNSW.load(data)
    assert all(copy.search(q, 5) == index.search(q, 5) for q in x[:20])


def test_hnsw_empty_and_single():
    index = HNSW(32)
    assert index.search(unit(1)[0], 3) == []
    index.add(unit(1)[0])
    assert [n for _, n in index.search(unit(1)[0], 3)] == [0]


# ---------- product quantization ----------

def test_pq_is_small_and_keeps_the_order_roughly():
    x = unit(3000)
    pq = ProductQuantizer(32, m=8).train(x)
    codes = pq.encode(x)
    assert codes.nbytes * 16 == x.nbytes
    assert np.linalg.norm(x - pq.decode(codes), axis=1).mean() < 0.5
    assert np.allclose(pq.scores(x[0], codes), pq.decode(codes) @ x[0], atol=1e-4)  # table lookup = real dot product
    truth = set(np.argsort(-(x @ x[5]))[:10].tolist())
    assert len(truth & set(np.argsort(-pq.scores(x[5], codes))[:100].tolist())) >= 9


def test_pq_rejects_bad_input():
    with pytest.raises(ValueError):
        ProductQuantizer(30, m=8)
    with pytest.raises(ValueError):
        ProductQuantizer(32, m=8).train(unit(100))


# ---------- ranking and metrics ----------

def test_metrics_known_values():
    assert ndcg([1, 2, 3], {1: 1}) == 1.0
    assert math.isclose(ndcg([9, 1], {1: 1}), 1 / math.log2(3))
    assert ndcg([9], {1: 1}) == 0.0
    assert recall([1, 5], {1: 1, 2: 1}, 10) == 0.5
    assert reciprocal_rank([7, 8, 1], {1: 1}) == 1 / 3


def test_fusion_rewards_agreement_and_weights():
    assert weighted_rrf([[1, 2], [2, 3]], (0.5, 0.5))[0] == 2
    assert weighted_rrf([[1], [2]], (0.9, 0.1)) == [1, 2]
    assert top_k(np.array([1.0, 2.0, 2.0]), 2).tolist() == [1, 2]


def test_bootstrap_detects_real_and_null_effects():
    a = np.random.default_rng(1).random(300)
    assert paired_bootstrap(a, a + 0.1)["ci95"][0] > 0
    assert paired_bootstrap(a, a)["diff"] == 0
