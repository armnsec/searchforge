"""The database: durable storage + keyword index + vector index + fusion + reranking."""
import json
import operator
import threading
import uuid
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .hnsw import HNSW
from .log import Log, pack
from .ranking import top_k, weighted_rrf

OPS = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "lte": operator.le, "gt": operator.gt,
       "gte": operator.ge, "in": lambda a, b: a in b}


def matches(meta, where):
    """where = {"lang": "en", "year": {"gte": 2015, "lt": 2020}}. A missing field never matches."""
    for field, cond in where.items():
        if field not in meta:
            return False
        for op, value in (cond if isinstance(cond, dict) else {"eq": cond}).items():
            try:
                if not OPS[op](meta[field], value):
                    return False
            except TypeError:  # e.g. text compared with a number
                return False
    return True


def scan_is_faster(allowed, total):
    """Planner. A scan compares every allowed document. The graph walks past more documents that it may not return the stricter the
    filter is: its time grows with total / allowed. On the laptop of bench_index.py both take equally long at allowed² = 7000 * total."""
    return allowed ** 2 < 7000 * total


def nested(x, levels):
    """Is x a list or dict with more than this many levels?"""
    inner = x.values() if isinstance(x, dict) else x if isinstance(x, (list, tuple)) else ()
    return levels < 0 or any(nested(v, levels - 1) for v in inner)


def checked(doc):
    """The record of a document exactly as it will be read from disk again. Whatever cannot be stored or sent back is refused here,
    before it is in the log. It is a copy, so the caller can go on using the same dict."""
    record = {"op": "put", "id": doc["id"], "text": doc["text"], "meta": doc.get("meta") or {}}
    if not (isinstance(record["id"], (str, int)) and isinstance(record["text"], str) and isinstance(record["meta"], dict)):
        raise ValueError("a document needs an id (text or whole number), a text, and as meta a dict or nothing")
    if nested(record["meta"], 20):
        raise ValueError("meta may have at most 20 levels")
    return json.loads(json.dumps(record, ensure_ascii=False, allow_nan=False).encode())


class Interrupted(Exception):
    """A change was stopped halfway, for example with Ctrl-C. Memory and disk may differ, so this object refuses to go on.
    Nothing that was confirmed is lost: close it and open the database again."""


class SearchEngine:
    """embed(texts) -> unit vectors. rerank(query, texts) -> scores. Both are plain functions, easy to swap."""

    def __init__(self, path, embed, rerank=None, lexical_weight=0.5, k1=0.9, b=0.4):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.embed, self.rerank, self.lexical_weight = embed, rerank, lexical_weight
        self.bm25_params = (k1, b)
        self.lock, self.halfway = threading.RLock(), False
        self._reset()
        self.log = Log(self.path / "data.log")
        try:
            if self.log.records:
                self.generation = self.log.records[0][0]["generation"]
                self._load_graph([v for _, v in self.log.records if v is not None])
                for record, vector in self.log.records[1:]:
                    self._apply(record, vector)
            else:
                self.generation = uuid.uuid4().hex
                self.log.append(pack({"generation": self.generation}))
        except BaseException:
            self.log.close()
            raise
        self.log.records = None

    @contextmanager
    def _ready(self):
        with self.lock:
            if self.halfway:
                raise Interrupted("an earlier change was interrupted, close the database and open it again")
            yield

    @contextmanager
    def _both(self):
        """Log and memory change together. Whatever stops us in between leaves them different, except an error of the disk after which the
        log is as long as before: then nothing has happened."""
        size = self.log.size()
        self.halfway = True
        try:
            yield
        except OSError:
            self.halfway = self.log.file.closed or self.log.size() != size
            raise
        self.halfway = False

    def _reset(self):
        self.docs, self.slot_of = [], {}  # docs[slot] = (id, text, meta) or None when deleted
        self.bm25, self.graph = BM25(*self.bm25_params), None

    def _load_graph(self, vectors):
        """Reuse the saved graph only if it holds the vectors of this very log; otherwise it is rebuilt from the log."""
        try:
            with np.load(self.path / "graph.npz") as data:
                if str(data["generation"]) != self.generation:
                    return
                if data.zip.testzip():  # numpy alone overlooks damage that makes an array shorter
                    return
                graph = HNSW.load(data)
        except Exception:  # missing or damaged in any way: it is only a shortcut, the log has everything
            return
        n = len(graph)
        if n > len(vectors):
            warnings.warn(f"{self.path}: the log holds {len(vectors)} stored versions of documents, but the saved graph {n}. Documents that were confirmed are missing.")
        elif np.array_equal(graph.vectors[:n], np.stack(vectors[:n]), equal_nan=True):
            self.graph = graph

    def _apply(self, record, vector):
        """The only place that changes state. Live writes and crash recovery both come through here."""
        old = self.slot_of.pop(record["id"], None)
        if old is not None:
            self.docs[old] = None
            self.bm25.remove(old)
            self.graph.deleted.add(old)
        if record["op"] == "put":
            slot = len(self.docs)
            self.docs.append((record["id"], record["text"], record["meta"]))
            self.slot_of[record["id"]] = slot
            self.bm25.add(slot, record["text"])
            if self.graph is None:
                self.graph = HNSW(len(vector))
            if slot >= len(self.graph):  # already there when the graph came from a checkpoint
                self.graph.add(vector)

    def upsert(self, docs):
        """docs = [{"id", "text", "meta"?}]. Returns once every document is safely on disk."""
        if not docs:
            return
        records = [checked(d) for d in docs]
        vectors = np.asarray(self.embed([r["text"] for r in records]), np.float32)
        with self._ready():
            size = vectors.shape[1] if self.graph is None else self.graph.vectors.shape[1]
            if vectors.shape != (len(docs), size):  # check before the log: a stored record must always be readable
                raise ValueError(f"expected {len(docs)} vectors of length {size}, got {vectors.shape}. Was the database filled with another model?")
            if not np.isfinite(vectors).all():
                raise ValueError("a vector contains NaN or infinity")
            for record, v in zip(records, vectors):
                with self._both():
                    self.log.append(pack(record, v))
                    self._apply(record, v)

    def delete(self, doc_id):
        with self._ready():
            if doc_id not in self.slot_of:
                return False
            record = {"op": "del", "id": self.docs[self.slot_of[doc_id]][0]}  # as it is stored: np.int64(1) finds 1, but is not JSON
            with self._both():
                self.log.append(pack(record))
                self._apply(record, None)
            return True

    def _nearest(self, q, k, allowed):
        if allowed is not None and scan_is_faster(len(allowed), len(self.slot_of)):
            return self.graph.exact(q, k, allowed)
        return self.graph.search(q, k, ef=max(2 * k, 64), allowed=allowed)

    def search(self, query, k=10, where=None, mode="hybrid", depth=100, rerank_top=30):
        """rerank_top: how many hits the slow model reads, 0 leaves it out."""
        if mode not in ("hybrid", "keyword", "vector"):
            raise ValueError("mode must be hybrid, keyword or vector")
        for op in (op for cond in (where or {}).values() if isinstance(cond, dict) for op in cond):
            if op not in OPS:
                raise ValueError(f"unknown filter operator {op!r}, use one of {sorted(OPS)}")
        depth = max(depth, k)
        reread = self.rerank and rerank_top > 0
        q = self.embed([query])[0] if mode != "keyword" else None
        with self._ready():
            if not self.slot_of:
                return []
            allowed = None
            if where:
                # shortcut: checks every document's metadata, add per-field indexes beyond ~100k documents
                allowed = {s for s in self.slot_of.values() if matches(self.docs[s][2], where)}
            lexical = [s for _, s in self.bm25.search(query, depth, allowed)] if mode != "vector" else []
            nearest = [s for _, s in self._nearest(q, depth, allowed)] if mode != "keyword" else []
            w = self.lexical_weight if mode == "hybrid" else 0.5  # a single list counts, whatever its weight is
            order = weighted_rrf((lexical, nearest), (w, 1 - w))
            hits = [(s, *self.docs[s]) for s in order[:max(k, rerank_top) if reread else k]]
        scores = None
        if reread and hits:  # the slow model runs outside the lock, so writers are not blocked
            scores = self.rerank(query, [h[2] for h in hits])
            best = top_k(scores, len(hits))
            hits, scores = [hits[i] for i in best], [float(scores[i]) for i in best]
        rank = [{s: i for i, s in enumerate(r, 1)} for r in (lexical, nearest)]
        return [{"id": i, "text": t, "meta": json.loads(json.dumps(m)), "keyword_rank": rank[0].get(s), "vector_rank": rank[1].get(s),
                 "rerank_score": scores[n] if scores else None} for n, (s, i, t, m) in enumerate(hits[:k])]

    def checkpoint(self):
        """Save the graph so the next start does not have to rebuild it."""
        with self._ready():
            if self.graph is None:
                return
            tmp = self.path / "graph.tmp"
            with open(tmp, "wb") as f:
                self.graph.save(f, generation=self.generation)
            tmp.replace(self.path / "graph.npz")

    def compact(self):
        """Drop deleted and overwritten documents from disk and memory."""
        with self._ready():
            live = [(self.docs[s], self.graph.vectors[s].copy()) for s in sorted(self.slot_of.values())]
            generation = uuid.uuid4().hex  # an old graph.npz no longer matches, even if we crash right here
            records = [({"op": "put", "id": i, "text": t, "meta": m}, v) for (i, t, m), v in live]
            blobs = [pack({"generation": generation})] + [pack(r, v) for r, v in records]
            with self._both():
                self.log.replace(blobs)
                self.generation = generation
                self._reset()
                for record, vector in records:
                    self._apply(record, vector)
            self.checkpoint()

    def stats(self):
        with self._ready():
            return {"documents": len(self.slot_of), "deleted_not_compacted": len(self.docs) - len(self.slot_of),
                    "terms": len(self.bm25.postings), "log_bytes": (self.path / "data.log").stat().st_size}

    def close(self):
        with self.lock:
            self.log.close()
