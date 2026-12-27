"""The whole database, with a tiny fake embedding model so the tests run anywhere in seconds."""
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from searchforge.api import create_app
from searchforge.bm25 import tokenize
from searchforge.engine import SearchEngine, matches
from searchforge.log import CorruptLog, InUse

DOCS = [{"id": f"d{i}", "text": t, "meta": {"year": 2010 + i, "lang": "en"}} for i, t in enumerate(
    ["cats sleep all day", "dogs chase cats", "markets fell sharply", "rain is expected", "vaccines train immunity"])]


def embed(texts):
    """Hashed bag of words: texts that share words get similar vectors."""
    out = np.full((len(texts), 64), 1e-3, np.float32)
    for row, t in zip(out, texts):
        for w in tokenize(t):
            row[zlib.crc32(w.encode()) % 64] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def ids(engine, query, **kw):
    return [r["id"] for r in engine.search(query, **kw)]


@pytest.fixture
def engine(tmp_path):
    e = SearchEngine(tmp_path / "db", embed)
    e.upsert(DOCS)
    yield e
    e.close()


def test_search_modes_and_explanation(engine):
    for mode in ("hybrid", "keyword", "vector"):
        assert set(ids(engine, "cats", k=2, mode=mode)) == {"d0", "d1"}
    top = engine.search("vaccines immunity", k=1)[0]
    assert (top["id"], top["keyword_rank"], top["vector_rank"]) == ("d4", 1, 1)


def test_update_and_delete(engine):
    engine.upsert([{"id": "d0", "text": "horses run fast"}])
    assert engine.delete("d1") and not engine.delete("d1")
    assert ids(engine, "cats", mode="keyword") == []
    assert ids(engine, "horses", k=1) == ["d0"]
    assert engine.stats()["documents"] == 4


def test_filters(engine):
    assert ids(engine, "cats", where={"year": {"gte": 2011}})[0] == "d1"
    assert "d0" not in ids(engine, "cats", where={"year": {"gte": 2011}})
    assert ids(engine, "cats", where={"lang": "fr"}) == []
    assert not matches({"year": "x"}, {"year": {"gt": 3}}) and matches({"a": 1}, {"a": {"in": [1, 2]}})
    with pytest.raises(ValueError):
        engine.search("cats", where={"year": {"regex": ".*"}})


def test_reranker_has_the_last_word(tmp_path):
    e = SearchEngine(tmp_path, embed, rerank=lambda q, ts: np.array([len(t) for t in ts], float))
    e.upsert(DOCS)
    assert e.search("cats", k=1)[0]["id"] == max(DOCS, key=lambda d: len(d["text"]))["id"]
    assert e.search("cats", k=1, rerank_top=0)[0]["rerank_score"] is None  # switched off for this search
    e.close()


@pytest.mark.parametrize("step", ["nothing", "checkpoint", "compact"])
def test_everything_survives_a_restart(engine, step):
    engine.delete("d2")
    if step != "nothing":
        getattr(engine, step)()
    engine.upsert([{"id": "new", "text": "whales sing songs"}])  # written after the checkpoint
    before = [engine.search(q, k=5) for q in ("cats", "whales", "markets fell")]
    engine.close()
    again = SearchEngine(engine.path, embed)
    assert [again.search(q, k=5) for q in ("cats", "whales", "markets fell")] == before
    assert len(again.graph) == len(again.docs)
    again.close()


@pytest.mark.parametrize("rest", [b"", bytes(700)], ids=["cut off", "filled with zeros"])
def test_crash_at_any_byte_keeps_every_confirmed_document(tmp_path, rest):
    """Cut the log at every possible position, as if power failed there. Nothing before the cut may be lost.

    After a power cut the file can also have its new length already, with zeros where the data never arrived.
    """
    e = SearchEngine(tmp_path / "db", embed)
    log, sizes = tmp_path / "db" / "data.log", []
    for d in DOCS[:3]:
        e.upsert([d])
        sizes.append(log.stat().st_size)
    e.close()
    whole = log.read_bytes()
    start = len(whole) - (sizes[2] - sizes[0])
    for cut in range(start, len(whole) + 1):
        log.write_bytes(whole[:cut] + rest)
        e = SearchEngine(tmp_path / "db", embed)
        assert set(e.slot_of) == {f"d{i}" for i in range(sum(s <= cut for s in sizes))}
        e.upsert([DOCS[4]])  # still writable, and the torn tail did not poison the file
        e.close()
        e = SearchEngine(tmp_path / "db", embed)
        assert "d4" in e.slot_of
        e.close()


def test_damage_in_the_middle_is_reported_not_hidden(tmp_path):
    e = SearchEngine(tmp_path / "db", embed)
    e.upsert(DOCS[:1])
    log = tmp_path / "db" / "data.log"
    size = log.stat().st_size
    e.upsert(DOCS[1:3])
    e.close()
    whole = log.read_bytes()
    for at in range(size, size + 40):  # length, checksum and text of the second document
        damaged = whole[:at] + bytes([whole[at] ^ 0xFF]) + whole[at + 1:]
        log.write_bytes(damaged)
        with pytest.raises(CorruptLog):
            SearchEngine(tmp_path / "db", embed)
        assert log.read_bytes() == damaged  # and nothing is thrown away


def test_vectors_of_another_model_are_refused_before_they_are_stored(engine):
    engine.embed = lambda texts: np.ones((len(texts), 8), np.float32)
    with pytest.raises(ValueError):
        engine.upsert([{"id": "x", "text": "too short a vector"}])
    engine.close()
    again = SearchEngine(engine.path, embed)
    assert set(again.slot_of) == {d["id"] for d in DOCS}
    again.close()


class FullDisk:
    """Takes only a part of each record, like a disk that runs full."""

    def __init__(self, file):
        self.file, self.space = file, [10, 60, 30]

    def write(self, blob):
        return self.file.write(blob[:self.space.pop()])

    def __getattr__(self, name):
        return getattr(self.file, name)


def test_full_disk_does_not_poison_the_log(engine):
    real, engine.log.file = engine.log.file, FullDisk(engine.log.file)
    for _ in range(3):
        with pytest.raises(OSError):
            engine.upsert([{"id": "big", "text": "does not fit"}])
    engine.log.file = real
    engine.upsert([{"id": "later", "text": "whales sing songs"}])
    engine.close()
    again = SearchEngine(engine.path, embed)
    assert set(again.slot_of) == {d["id"] for d in DOCS} | {"later"}
    again.close()


def test_second_program_is_refused(engine):
    with pytest.raises(InUse):
        SearchEngine(engine.path, embed)
    engine.upsert(DOCS)  # the first one is not disturbed
    engine.close()
    SearchEngine(engine.path, embed).close()


def test_broken_or_foreign_graph_file_is_rebuilt(engine):
    engine.checkpoint()
    engine.close()
    (engine.path / "graph.npz").write_bytes(b"not a graph")
    again = SearchEngine(engine.path, embed)
    assert ids(again, "cats", k=2, mode="vector") and len(again.graph) == 5
    again.close()


def test_compact_shrinks_the_log(engine):
    for _ in range(5):
        engine.upsert(DOCS)
    big = engine.stats()["log_bytes"]
    engine.compact()
    assert engine.stats()["log_bytes"] < big / 3 and engine.stats()["deleted_not_compacted"] == 0


def test_http_api(engine):
    c = TestClient(create_app(engine))
    assert c.post("/docs-batch", json=[{"id": "a/b", "text": "zebras graze"}]).json() == {"stored": 1}
    assert c.post("/search", json={"query": "zebras", "k": 1}).json()["results"][0]["id"] == "a/b"
    engine.rerank = lambda q, ts: np.ones(len(ts))
    assert [c.post("/search", json={"query": "cats", "rerank": on}).json()["results"][0]["rerank_score"] for on in (False, True)] == [None, 1.0]
    assert c.post("/search", json={"query": "x", "where": {"year": {"bad": 1}}}).status_code == 422
    assert c.post("/search", json={"query": ""}).status_code == 422
    assert c.delete("/documents/nope").status_code == 404 and c.delete("/documents/a/b").status_code == 200
    assert "<title>SearchForge" in c.get("/").text
