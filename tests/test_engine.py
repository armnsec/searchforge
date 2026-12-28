"""The whole database, with a tiny fake embedding model so the tests run anywhere in seconds."""
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from searchforge.api import create_app
from searchforge.bm25 import tokenize
from searchforge.engine import Interrupted, SearchEngine, matches
from searchforge.log import CorruptLog, InUse, Log
from searchforge.ranking import top_k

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
    for field in ("year", "a field that no document has"):
        with pytest.raises(ValueError):
            engine.search("cats", where={field: {"regex": ".*"}})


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
    for cut in range(len(whole) + 1):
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


class BrokenDisk(FullDisk):
    """Cannot even take back the half-written record."""

    def truncate(self, size):
        raise OSError("the disk is gone")


def test_memory_and_disk_never_differ_silently(engine, monkeypatch):
    """An error of the disk means "nothing happened" only when the log says so too."""
    real = engine.log.file
    engine.log.file = BrokenDisk(real)
    with pytest.raises(OSError):
        engine.upsert([{"id": "new", "text": "whales sing songs"}])
    engine.log.file = real
    with pytest.raises(Interrupted):  # a record behind the broken one would make the whole log unreadable
        engine.upsert(DOCS)
    engine.close()

    again = SearchEngine(engine.path, embed)
    assert len(again.slot_of) == 5

    def too_late(*args):
        raise TimeoutError  # belongs to OSError, but comes from a timer of the caller, after the record was saved
    monkeypatch.setattr(again.bm25, "add", too_late)
    with pytest.raises(TimeoutError):
        again.upsert([{"id": "new", "text": "whales sing songs"}])
    with pytest.raises(Interrupted):
        again.search("cats")
    again.close()
    again = SearchEngine(engine.path, embed)
    assert ids(again, "whales", k=1, mode="vector") == ["new"]
    again.close()


def test_a_closed_database_stays_closed(engine):
    engine.close()
    for use in (engine.compact, lambda: engine.upsert(DOCS), lambda: engine.delete("d0")):
        with pytest.raises(ValueError):
            use()
    assert engine.log.file.closed
    SearchEngine(engine.path, embed).close()


def test_a_failed_start_can_be_repeated(engine, monkeypatch):
    engine.close()
    monkeypatch.setattr("searchforge.log.sync_folder", lambda folder: 1 / 0)
    with pytest.raises(ZeroDivisionError) as kept:  # keeping the error keeps every variable of the failed start alive
        SearchEngine(engine.path, embed)
    monkeypatch.undo()
    SearchEngine(engine.path, embed).close()
    assert kept


def test_second_program_is_refused(engine):
    with pytest.raises(InUse):
        SearchEngine(engine.path, embed)
    engine.upsert(DOCS)  # the first one is not disturbed
    engine.close()
    SearchEngine(engine.path, embed).close()


def test_broken_graph_file_is_rebuilt(engine):
    engine.checkpoint()
    engine.close()
    file = engine.path / "graph.npz"
    whole = file.read_bytes()
    end = len(whole) - 22  # the zip directory: damage here raises many different errors
    for damaged in [b"not a graph", *(whole[:at] + bytes([whole[at] ^ 0xFF]) + whole[at + 1:] for at in range(end - 120, len(whole), 3))]:
        file.write_bytes(damaged)
        again = SearchEngine(engine.path, embed)
        assert set(ids(again, "cats", k=2, mode="vector")) == {"d0", "d1"} and len(again.graph) == 5
        again.close()


def test_damage_that_shortens_an_array_is_noticed(tmp_path):
    e = SearchEngine(tmp_path / "db", embed)
    e.upsert([{"id": i, "text": f"word{i} word{i // 7}"} for i in range(600)])
    e.checkpoint()
    e.close()
    file = tmp_path / "db" / "graph.npz"
    good = file.read_bytes()
    assert good.count(b"'shape': (600,)") >= 1
    file.write_bytes(good.replace(b"'shape': (600,)", b"'shape': (400,)"))
    e = SearchEngine(tmp_path / "db", embed)
    assert ids(e, "word555 word79", k=1, mode="vector") == [555] and len(e.graph) == 600
    assert e.delete(np.int64(555)) and not e.delete(np.int64(555)) and e.stats()["documents"] == 599
    e.close()


def test_a_graph_of_a_newer_log_is_not_used(engine):
    """An old copy of data.log is put back beside a newer graph. New documents must not get the vectors of the lost ones."""
    log = engine.path / "data.log"
    old = log.read_bytes()
    engine.upsert([{"id": "lost 1", "text": "whales sing songs"}, {"id": "lost 2", "text": "horses run fast"}])
    engine.checkpoint()
    engine.close()
    log.write_bytes(old)
    with pytest.warns(UserWarning, match="confirmed are missing"):
        again = SearchEngine(engine.path, embed)
    again.upsert([{"id": "new 1", "text": "zebras graze"}, {"id": "new 2", "text": "owls hunt mice"}])
    again.close()  # without a checkpoint: now both have the same length, only the vectors tell them apart
    again = SearchEngine(engine.path, embed)
    assert [ids(again, q, k=1, mode="vector") for q in ("zebras graze", "owls hunt mice")] == [["new 1"], ["new 2"]]
    again.close()


@pytest.mark.parametrize("where", [(Log, "append", "after"), (Log, "replace", "after"), (SearchEngine, "_apply", "before")], ids=["append", "replace", "memory"])
def test_ctrl_c_in_the_middle_of_a_change_loses_nothing(engine, monkeypatch, where):
    owner, name, when = where
    real, calls = getattr(owner, name), []

    def stopped(*args):
        calls.append(1)
        if when == "after":
            real(*args)
        if when == "after" or len(calls) == 3:
            raise KeyboardInterrupt
        real(*args)
    monkeypatch.setattr(owner, name, stopped)
    with pytest.raises(KeyboardInterrupt):
        engine.upsert([{"id": "new", "text": "whales sing songs"}]) if name == "append" else engine.compact()
    monkeypatch.undo()
    for use in (engine.checkpoint, engine.compact, lambda: engine.search("cats"), lambda: engine.upsert(DOCS), lambda: engine.delete("d0")):
        with pytest.raises(Interrupted):  # going on would write the half-finished state to disk
            use()
    engine.close()
    again = SearchEngine(engine.path, embed)
    assert set(again.slot_of) >= {d["id"] for d in DOCS} and len(again.graph) == len(again.docs)
    assert [ids(again, d["text"], k=1, mode="vector") for d in DOCS] == [[d["id"]] for d in DOCS]
    again.close()


@pytest.mark.parametrize("bad", [{"id": ("book", 1)}, {"id": None}, {"text": None}, {"text": "half an emoji \ud83d"}, {"meta": {"score": float("nan")}},
                                 {"meta": {"\ud83d": 1}}, {"meta": ["a list"]}, {"meta": {"deep": eval("[" * 60 + "]" * 60)}},
                                 {"meta": {"deep": eval("(" * 60 + "1" + ",)" * 60)}}], ids=str)
def test_what_cannot_be_read_again_is_not_stored(engine, bad):
    with pytest.raises(ValueError):
        engine.upsert([{"id": "good", "text": "whales sing songs"}, {"id": "x", "text": "some text", **bad}])
    assert set(engine.slot_of) == {d["id"] for d in DOCS}  # not even the good one: a batch is checked before anything is written
    engine.close()
    SearchEngine(engine.path, embed).close()


def test_a_vector_with_nan_is_refused(engine):
    engine.embed = lambda texts: np.full((len(texts), 64), np.nan, np.float32)
    with pytest.raises(ValueError):
        engine.upsert(DOCS)
    engine.embed = embed
    assert set(ids(engine, "cats", k=2, mode="vector")) == {"d0", "d1"}


def test_changing_a_dict_later_does_not_change_the_database(engine):
    meta = {}
    for meta["year"] in (1, 2, 3):
        engine.upsert([{"id": f"y{meta['year']}", "text": "whales sing songs", "meta": meta}])
    assert ids(engine, "whales", where={"year": 1}) == ["y1"]
    engine.search("whales", k=1, where={"year": 1})[0]["meta"]["year"] = 99
    assert ids(engine, "whales", where={"year": 1}) == ["y1"]


def test_one_list_alone_keeps_its_order_and_length(engine):
    engine.upsert([{"id": f"n{i}", "text": "cats " * (i % 7 + 1) + "and " + "other words " * (i % 5)} for i in range(150)])
    for mode, rank in (("keyword", "keyword_rank"), ("vector", "vector_rank")):
        for engine.lexical_weight in (0, 0.5, 1):
            assert [h[rank] for h in engine.search("cats", k=140, mode=mode)] == list(range(1, 141))


def test_top_k_is_the_same_as_sorting_everything():
    rng = np.random.default_rng(0)
    for n in (1, 5, 300):
        scores = rng.integers(0, 6, n).astype(float)  # many equal values
        for k in (0, 1, 3, 299, 300, 500):
            assert top_k(scores, k).tolist() == sorted(range(n), key=lambda i: (-scores[i], i))[:k]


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
    empty = c.post("/search", json={"query": ""})
    assert empty.status_code == 422 and {"type", "loc", "msg"} == empty.json()["detail"][0].keys()  # what /openapi.json promises
    assert c.post("/search", content='{"query": "x", "where": {"year": {"\\ud83d": 1}}}', headers={"content-type": "application/json"}).status_code == 422
    for bad in ('"text": "t", "meta": {"score": NaN}', '"text": "t", "meta": {"score": 1e999}', '"text": "t", "meta": {"a": "\\ud83d"}', '"text": "\\ud83d"',
                '"text": "t", "meta": {"a": ' + "[" * 1500 + "]" * 1500 + "}"):
        assert c.post("/docs-batch", content='[{"id": "bad", ' + bad + "}]", headers={"content-type": "application/json"}).status_code == 422
    assert c.post("/search", content='{"query": "\\ud83d"}', headers={"content-type": "application/json"}).status_code == 422
    assert c.post("/search", json={"query": "cats"}).status_code == 200
    assert c.delete("/documents/nope").status_code == 404 and c.delete("/documents/a/b").status_code == 200
    assert "<title>SearchForge" in c.get("/").text
